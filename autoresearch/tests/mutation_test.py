#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Automated mutation test suite for the FSR 4 verification harnesses.

Injects real shader bugs into temporary copies of the Lite kernels (never
modifies tracked files) and checks that `eval.py` (chain mutants) and
`verify_dll.py` (end-to-end DLL mutants) actually reject them under the
`EXACT` / `INEXACT` / `APPROXIMATE` accuracy tiers. Also calibrates that
benign 1-LSB noise is killed by EXACT but accepted by INEXACT/APPROXIMATE.

Exit codes: 0 = all expectations passed; 1 = expectation mismatch; 2 = usage
or setup error.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve()
PUBLIC_ROOT = HERE.parents[2]
EVAL_PY = PUBLIC_ROOT / "autoresearch" / "eval.py"
VERIFY_PY = PUBLIC_ROOT / "provider" / "scripts" / "verify_dll.py"
BUILD_PY = PUBLIC_ROOT / "provider" / "scripts" / "build_412_lite_dll.py"
BASE_TEMPLATE = PUBLIC_ROOT / "autoresearch" / "tracks" / "lite_1080_exact" / "chain.template.json"
SHADERS_ROOT = PUBLIC_ROOT / "provider" / "shaders"

TRACKS = ("EXACT", "INEXACT", "APPROXIMATE")
TIERS = ("exact", "inexact", "approximate")
TIER_TO_TRACK = {"exact": "EXACT", "inexact": "INEXACT", "approximate": "APPROXIMATE"}


@dataclass
class Mutant:
    name: str
    kind: str  # "chain" | "dll"
    shader: str  # path relative to provider/shaders
    pix: str | None  # FFX pass override (DLL mutants only)
    mutate: Callable[[str], str]
    expect: dict[str, str | None]  # TRACK -> "KILL" | "PASS" | None


def _rep1(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"mutation {label}: anchor matched {count} times (want 1)")
    return text.replace(old, new)


def _rep_all(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count < 1:
        raise RuntimeError(f"mutation {label}: anchor not found")
    return text.replace(old, new)


# ---------------------------------------------------------------------------
# Chain mutant transforms (Lite pass1..3)
# ---------------------------------------------------------------------------

def m_benign_lsb_rounding(t: str) -> str:
    old = ("            ScratchBuffer.Store4(LITE_OFF_S2 + plane_off, "
           "uint4(out_w[0], out_w[1], out_w[2], out_w[3]));")
    new = ("            uint bh = (ox * 73856093u) ^ (oy * 19349663u);\n"
           "            if ((bh % 31u) == 0u) out_w[0] ^= 1u;\n" + old)
    return _rep1(t, old, new, "benign_lsb_rounding")


def m_dc_bias_plus3(t: str) -> str:
    old = ("                int4 q = int4(\n"
           "                    rq_even_s((s4.x << sk_sh) + c[0], 8u),\n"
           "                    rq_even_s((s4.y << sk_sh) + c[1], 8u),\n"
           "                    rq_even_s((s4.z << sk_sh) + c[2], 8u),\n"
           "                    rq_even_s((s4.w << sk_sh) + c[3], 8u)\n"
           "                );")
    new = old.replace(", 8u)", ", 8u) + 3")
    return _rep1(t, old, new, "dc_bias_plus3")


def m_spatial_shift_1px(t: str) -> str:
    old = "uint in_addr = (y + ky) * LITE_STRIDE_16 + (x + kx) * 16u;"
    new = "uint in_addr = (y + ky) * LITE_STRIDE_16 + (x + 1u + kx) * 16u;"
    return _rep1(t, old, new, "spatial_shift_1px")


def m_border_row_zero(t: str) -> str:
    old = ("            ScratchBuffer.Store4(LITE_OFF_S2 + plane_off, "
           "uint4(out_w[0], out_w[1], out_w[2], out_w[3]));")
    new = ("            if (oy >= 540u * LITE_K - 2u) {\n"
           "                ScratchBuffer.Store4(LITE_OFF_S2 + plane_off, uint4(0u, 0u, 0u, 0u));\n"
           "            } else {\n"
           "                ScratchBuffer.Store4(LITE_OFF_S2 + plane_off, "
           "uint4(out_w[0], out_w[1], out_w[2], out_w[3]));\n"
           "            }")
    return _rep1(t, old, new, "border_row_zero")


def m_channel_drop(t: str) -> str:
    old = "    ScratchBuffer.Store4(center_off, uint4(out_lo[0], out_lo[1], out_lo[2], out_lo[3]));"
    new = "    ScratchBuffer.Store4(center_off, uint4(0u, out_lo[1], out_lo[2], out_lo[3]));"
    return _rep1(t, old, new, "channel_drop")


def m_requant_shift_off1(t: str) -> str:
    return _rep_all(t, "LITE_UP ? 8u : 7u", "LITE_UP ? 9u : 8u", "requant_shift_off1")


# ---------------------------------------------------------------------------
# End-to-end DLL mutant transforms (Lite POST / PRE)
# ---------------------------------------------------------------------------

def m_post_nan_corner(t: str) -> str:
    old = "        final_color = clamp(final_color, 0.0f, 64000.0f);"
    new = (old + "\n        if (tid.x == 0u && tid.y == 0u)\n"
                 "            final_color = float3(asfloat(0x7FC00000u), 0.0f, 0.0f);")
    return _rep1(t, old, new, "post_nan_corner")


def m_post_odd_height_drop(t: str) -> str:
    old = "    bool active = (ix < w2 && iy < h2);"
    new = "    bool active = (ix < w2);"
    return _rep1(t, old, new, "post_odd_height_drop")


def m_post_nativeaa_tile_bug(t: str) -> str:
    old = "    bool useTile = (nx <= (int)OPT_TILE && ny <= (int)OPT_TILE);"
    new = "    bool useTile = true;"
    return _rep1(t, old, new, "post_nativeaa_tile_bug")


def m_post_gain_bias_5pct(t: str) -> str:
    old = "        final_color = clamp(final_color, 0.0f, 64000.0f);"
    new = old + "\n        final_color *= 1.05f;"
    return _rep1(t, old, new, "post_gain_bias_5pct")


def m_post_colorspace_ignore(t: str) -> str:
    apply_new = (
        "float3 ApplyMuLawLite(float3 x, float exposure)\n"
        "{\n"
        "    return max(0.1174f * log(1.0f + 150.0f * x * exposure), 0.0f);\n"
        "}"
    )
    remove_new = (
        "float3 RemoveMuLawLite(float3 x)\n"
        "{\n"
        "    return max((exp(8.51788f * x) - 1.0f) * 0.006666666828095913f, 0.0f);\n"
        "}"
    )
    t2, n_apply = re.subn(
        r"float3 ApplyMuLawLite\(float3 x, float exposure\)\s*\{.*?\n\}",
        apply_new, t, count=1, flags=re.S,
    )
    if n_apply != 1:
        raise RuntimeError("mutation post_colorspace_ignore: ApplyMuLawLite not found")
    t3, n_remove = re.subn(
        r"float3 RemoveMuLawLite\(float3 x\)\s*\{.*?\n\}",
        remove_new, t2, count=1, flags=re.S,
    )
    if n_remove != 1:
        raise RuntimeError("mutation post_colorspace_ignore: RemoveMuLawLite not found")
    return t3


def m_pre_temporal_history_break(t: str) -> str:
    old = "    rw_reprojected_color[dtid.xy] = DATA_TYPE3(history);"
    new = "    rw_reprojected_color[dtid.xy] = DATA_TYPE3(0.0f, 0.0f, 0.0f);"
    return _rep1(t, old, new, "pre_temporal_history_break")


ALL_KILL = {"EXACT": "KILL", "INEXACT": "KILL", "APPROXIMATE": "KILL"}

CHAIN_MUTANTS: list[Mutant] = [
    Mutant("benign_lsb_rounding", "chain", "reimpl412_lite/lite_pass3.hlsl", None,
           m_benign_lsb_rounding,
           {"EXACT": "KILL", "INEXACT": "PASS", "APPROXIMATE": "PASS"}),
    Mutant("dc_bias_plus3", "chain", "reimpl412_lite/lite_pass3.hlsl", None,
           m_dc_bias_plus3, dict(ALL_KILL)),
    Mutant("spatial_shift_1px", "chain", "reimpl412_lite/lite_pass1.hlsl", None,
           m_spatial_shift_1px, dict(ALL_KILL)),
    Mutant("border_row_zero", "chain", "reimpl412_lite/lite_pass3.hlsl", None,
           m_border_row_zero,
           {"EXACT": "KILL", "INEXACT": "KILL", "APPROXIMATE": None}),
    Mutant("channel_drop", "chain", "reimpl412_lite/lite_pass2.hlsl", None,
           m_channel_drop, dict(ALL_KILL)),
    Mutant("requant_shift_off1", "chain", "reimpl412_lite/lite_pass1.hlsl", None,
           m_requant_shift_off1, dict(ALL_KILL)),
]

DLL_MUTANTS: list[Mutant] = [
    Mutant("post_nan_corner", "dll", "reimpl412_lite/lite_postpass.hlsl",
           "FFX_FSR4_PASS_26", m_post_nan_corner, dict(ALL_KILL)),
    Mutant("post_odd_height_drop", "dll", "reimpl412_lite/lite_postpass.hlsl",
           "FFX_FSR4_PASS_26", m_post_odd_height_drop,
           {"EXACT": "KILL", "INEXACT": "KILL", "APPROXIMATE": None}),
    Mutant("post_nativeaa_tile_bug", "dll", "reimpl412_lite/lite_postpass.hlsl",
           "FFX_FSR4_PASS_26", m_post_nativeaa_tile_bug,
           {"EXACT": "KILL", "INEXACT": "KILL", "APPROXIMATE": None}),
    Mutant("post_gain_bias_5pct", "dll", "reimpl412_lite/lite_postpass.hlsl",
           "FFX_FSR4_PASS_26", m_post_gain_bias_5pct,
           {"EXACT": "KILL", "INEXACT": "KILL", "APPROXIMATE": None}),
    Mutant("post_colorspace_ignore", "dll", "reimpl412_lite/lite_postpass.hlsl",
           "FFX_FSR4_PASS_26", m_post_colorspace_ignore, dict(ALL_KILL)),
    Mutant("pre_temporal_history_break", "dll", "reimpl411/pre_rev_411.hlsl",
           "FFX_FSR4_PASS_0", m_pre_temporal_history_break, dict(ALL_KILL)),
]


def _last_json(stdout: str) -> dict | None:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return data
    return None


def _write_mirror(mut_dir: Path, mutant: Mutant) -> Path:
    """Copy provider/shaders into mut_dir and apply the mutation; return shader path."""
    shader_root = mut_dir / "provider" / "shaders"
    shutil.copytree(SHADERS_ROOT, shader_root)
    shader_path = shader_root / mutant.shader
    if not shader_path.is_file():
        raise RuntimeError(f"shader not found for mutation: {mutant.shader}")
    text = shader_path.read_text(encoding="utf8")
    shader_path.write_text(mutant.mutate(text), encoding="utf8")
    return shader_path


def run_chain_mutant(mutant: Mutant, args: argparse.Namespace, tmp_root: Path) -> dict[str, dict]:
    mut_dir = tmp_root / f"chain_{mutant.name}"
    _write_mirror(mut_dir, mutant)
    tpl = json.loads(BASE_TEMPLATE.read_text(encoding="utf8"))
    for pass_entry in tpl["passes"]:
        rel = pass_entry["hlsl"]
        if not rel.startswith("provider/"):
            raise RuntimeError(f"unexpected template hlsl path: {rel}")
        pass_entry["hlsl"] = str((mut_dir / rel).resolve())
    tpl_path = mut_dir / "chain.template.json"
    tpl_path.write_text(json.dumps(tpl, indent=2), encoding="utf8")

    results: dict[str, dict] = {}
    for track in TRACKS:
        cmd = [
            sys.executable, str(EVAL_PY),
            "--baseline", str(BASE_TEMPLATE),
            "--candidate", str(tpl_path),
            "--fixtures-dir", str(args.fixtures_dir),
            "--all-fixtures", "--correctness-only",
            "--track", track,
            "--chain-bench", str(args.chain_bench),
        ]
        if args.adapter:
            cmd += ["--adapter", args.adapter]
        if args.dxc:
            cmd += ["--dxc", args.dxc]
        if args.vega_fix:
            cmd += ["--vega-fix"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        data = _last_json(proc.stdout)
        if data is None:
            observed = "ERROR"
        else:
            verdict = data.get("verdict")
            if verdict == "REJECT_INCORRECT":
                observed = "KILL"
            elif verdict == "PASS_CORRECTNESS_ONLY":
                observed = "PASS"
            else:
                observed = str(verdict or "ERROR")
        expected = mutant.expect.get(track)
        results[track] = {
            "observed": observed,
            "expected": expected,
            "ok": (expected is None or observed == expected),
        }
    return results


def _build_dll(mutant: Mutant, args: argparse.Namespace, tmp_root: Path) -> Path:
    mut_dir = tmp_root / f"dll_{mutant.name}"
    shader_path = _write_mirror(mut_dir, mutant)
    build_dir = mut_dir / "build"
    gen_dir = mut_dir / "gen"
    cmd = [
        sys.executable, str(BUILD_PY),
        "--target", "vega-fix" if args.vega_fix else "generic",
        "--dll", str(args.dll),
        "--ffx-sdk-root", str(args.ffx_sdk_root),
        "--build-dir", str(build_dir),
        "--gen-dir", str(gen_dir),
        "--override-shader", f"{mutant.pix}={shader_path.resolve().as_posix()}",
        "--jobs", str(args.jobs),
    ]
    if args.dxc:
        cmd += ["--dxc", args.dxc]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stdout + proc.stderr)[-2000:]
        raise RuntimeError(f"build failed for {mutant.name} (rc={proc.returncode}):\n{tail}")
    dlls = sorted(build_dir.rglob("*fidelityfx_upscaler_dx12.dll"))
    if not dlls:
        raise RuntimeError(f"built DLL not found for {mutant.name} under {build_dir}")
    return dlls[0]


def run_dll_mutant(mutant: Mutant, args: argparse.Namespace, tmp_root: Path) -> dict[str, dict]:
    dll = _build_dll(mutant, args, tmp_root)
    results: dict[str, dict] = {}
    for tier in TIERS:
        report_path = tmp_root / f"report_{mutant.name}_{tier}.json"
        cmd = [
            sys.executable, str(VERIFY_PY),
            "--dll", str(dll),
            "--ref", str(args.ref_dll),
            "--tier", tier,
            "--skip-timings",
            "--json-out", str(report_path),
        ]
        if args.oracle:
            cmd += ["--oracle", str(args.oracle)]
        if args.adapter:
            cmd += ["--adapter", args.adapter]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            observed = "PASS"
        elif proc.returncode == 1:
            observed = "KILL"
        else:
            observed = "ERROR"
        track = TIER_TO_TRACK[tier]
        expected = mutant.expect.get(track)
        results[track] = {
            "observed": observed,
            "expected": expected,
            "ok": (expected is None or observed == expected),
        }
    return results


def print_table(rows: list[dict]) -> None:
    header = f"{'Mutant':<26} {'EXACT':<8} {'INEXACT':<8} {'APPROXIMATE':<12} Status"
    print(header)
    print("-" * len(header))
    for row in rows:
        cells = []
        for track in TRACKS:
            entry = row["results"][track]
            cells.append(entry["observed"])
        status = "OK" if row["ok"] else "FAIL"
        print(f"{row['name']:<26} {cells[0]:<8} {cells[1]:<8} {cells[2]:<12} {status}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("chain", "dll", "all"), default="chain")
    ap.add_argument("--fixtures-dir", type=Path)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--dxc", default=None)
    ap.add_argument("--chain-bench", type=Path,
                    default=PUBLIC_ROOT / "autoresearch/chain_bench/build/Release/chain_bench.exe")
    ap.add_argument("--dll", type=Path, help="official 4.1.2 Lite DLL (needed for dll/all)")
    ap.add_argument("--ref-dll", type=Path, help="reference DLL for verify_dll.py (needed for dll/all)")
    ap.add_argument("--ffx-sdk-root", type=Path, help="FidelityFX-SDK checkout (needed for dll/all)")
    ap.add_argument("--oracle", type=Path, default=None)
    ap.add_argument("--vega-fix", action="store_true")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--check-anchors", action="store_true",
                    help="CPU-only dry-run: verify every mutant anchor patches cleanly (and compiles if --dxc is given)")
    args = ap.parse_args(argv)

    if args.check_anchors:
        check_mutants: list[Mutant] = []
        if args.mode in ("chain", "all"):
            check_mutants += CHAIN_MUTANTS
        if args.mode in ("dll", "all"):
            check_mutants += DLL_MUTANTS
        if not BASE_TEMPLATE.is_file():
            print(f"[FAIL] missing base template: {BASE_TEMPLATE}", file=sys.stderr)
            return 1
        failures = 0
        with tempfile.TemporaryDirectory(prefix="fsr4_anchor_check_") as tmp:
            tmp_root = Path(tmp)
            for mutant in check_mutants:
                src_path = SHADERS_ROOT / mutant.shader
                if not src_path.is_file():
                    print(f"[FAIL] {mutant.name}: missing shader {mutant.shader}", file=sys.stderr)
                    failures += 1
                    continue
                try:
                    orig = src_path.read_text(encoding="utf8")
                    patched = mutant.mutate(orig)
                    if patched == orig:
                        raise RuntimeError("patch produced identical output")
                    out_shader = _write_mirror(tmp_root / mutant.name, mutant)
                    if not out_shader.is_file():
                        raise RuntimeError("mirror shader not written")
                    print(f"[OK] {mutant.kind:<5} {mutant.name:<26} ({mutant.shader})")
                except Exception as exc:  # noqa: BLE001
                    print(f"[FAIL] {mutant.name}: {exc}", file=sys.stderr)
                    failures += 1
        print(f"anchor check: {'PASS' if failures == 0 else 'FAIL'} "
              f"({len(check_mutants) - failures}/{len(check_mutants)} mutants)")
        return 0 if failures == 0 else 1

    if args.mode in ("chain", "all"):
        if not args.fixtures_dir:
            ap.error("--fixtures-dir is required for chain/all mode")
        if not args.chain_bench.is_file():
            ap.error(f"chain_bench executable not found: {args.chain_bench}")
    if args.mode in ("dll", "all"):
        for flag, value in (("--dll", args.dll), ("--ref-dll", args.ref_dll),
                            ("--ffx-sdk-root", args.ffx_sdk_root)):
            if not value:
                ap.error(f"{flag} is required for dll/all mode")
        for flag, value in (("--dll", args.dll), ("--ref-dll", args.ref_dll)):
            if not value.is_file():
                ap.error(f"{flag} not found: {value}")
        if not args.ffx_sdk_root.is_dir():
            ap.error(f"--ffx-sdk-root not found: {args.ffx_sdk_root}")

    mutants: list[Mutant] = []
    if args.mode in ("chain", "all"):
        mutants += CHAIN_MUTANTS
    if args.mode in ("dll", "all"):
        mutants += DLL_MUTANTS

    rows: list[dict] = []
    try:
        with tempfile.TemporaryDirectory(prefix="fsr4_mutation_") as tmp:
            tmp_root = Path(tmp)
            for mutant in mutants:
                try:
                    if mutant.kind == "chain":
                        results = run_chain_mutant(mutant, args, tmp_root)
                    else:
                        results = run_dll_mutant(mutant, args, tmp_root)
                except Exception as exc:  # noqa: BLE001
                    print(f"[error] {mutant.name}: {exc}", file=sys.stderr)
                    results = {
                        track: {"observed": "ERROR", "expected": mutant.expect.get(track),
                                "ok": False}
                        for track in TRACKS
                    }
                row = {
                    "name": mutant.name,
                    "kind": mutant.kind,
                    "results": results,
                    "ok": all(entry["ok"] for entry in results.values()),
                }
                rows.append(row)
    except Exception as exc:  # noqa: BLE001
        print(f"[fatal] {exc}", file=sys.stderr)
        return 2

    print()
    print_table(rows)
    all_ok = all(row["ok"] for row in rows)
    print()
    print(f"mutation suite: {'PASS' if all_ok else 'FAIL'} "
          f"({sum(1 for r in rows if r['ok'])}/{len(rows)} mutants)")

    if args.json_out:
        report = {
            "schema": "fsr4_mutation_test_v1",
            "mode": args.mode,
            "all_ok": all_ok,
            "mutants": rows,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        print(f"report: {args.json_out.name}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
