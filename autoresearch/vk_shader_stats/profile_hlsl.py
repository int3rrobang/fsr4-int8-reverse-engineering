#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile an HLSL compute shader to SPIR-V via dxc and dump live driver stats."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve()
PUBLIC_ROOT = HERE.parents[2]
sys.path.insert(0, str(PUBLIC_ROOT / "provider" / "scripts"))
import dxc_cache  # noqa: E402


def _find_exe(explicit: Path | None) -> Path:
    if explicit:
        return explicit
    ext = ".exe" if os.name == "nt" else ""
    for cand in (
        HERE.parent / f"build/Release/vk_shader_stats{ext}",
        HERE.parent / f"build/vk_shader_stats{ext}",
        PUBLIC_ROOT / f".tools/vk_shader_stats/vk_shader_stats{ext}",
        PUBLIC_ROOT / f".tools/fsr4-tools/vk_shader_stats{ext}",
    ):
        if cand.is_file():
            return cand
    return HERE.parent / f"build/Release/vk_shader_stats{ext}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hlsl", type=Path, help="Path to HLSL compute shader")
    ap.add_argument("-E", "--entry", default="main")
    ap.add_argument("-T", "--profile", default="cs_6_6")
    ap.add_argument("-D", "--define", action="append", default=[])
    ap.add_argument("-I", "--include-dir", action="append", default=[])
    ap.add_argument("--enable-16bit-types", action="store_true")
    ap.add_argument("--hv", "--hlsl-version", dest="hv", default=None, help="HLSL version (e.g. 2021)")
    ap.add_argument("--spv-env", default="vulkan1.3")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--dump-ir", type=Path, default=None)
    ap.add_argument("--dxc", default=None)
    ap.add_argument("--exe", type=Path, default=None)
    args = ap.parse_args()

    dxc = dxc_cache.find_dxc(args.dxc)
    if not dxc:
        raise SystemExit("dxc not found; run autoresearch/bootstrap.py --install or pass --dxc")
    exe = _find_exe(args.exe)
    if not exe.is_file():
        raise SystemExit(
            f"vk_shader_stats binary not found at {exe}. Run:\n"
            "  python autoresearch/bootstrap.py --install\n"
            "or build from source:\n"
            "  cmake -S autoresearch/vk_shader_stats -B autoresearch/vk_shader_stats/build -A x64\n"
            "  cmake --build autoresearch/vk_shader_stats/build --config Release"
        )

    with tempfile.TemporaryDirectory(prefix="vk_shader_stats_") as td:
        spv = Path(td) / "shader.spv"
        dxc_cmd = [
            dxc,
            str(args.hlsl),
            "-spirv",
            f"-fspv-target-env={args.spv_env}",
            "-T", args.profile,
            "-E", args.entry,
            "-O3",
            "-fvk-u-shift", "0", "0",
            "-fvk-t-shift", "32", "0",
            "-fvk-b-shift", "64", "0",
            "-fvk-s-shift", "96", "0",
            "-Fo", str(spv),
        ]
        if args.enable_16bit_types:
            dxc_cmd.append("-enable-16bit-types")
        if args.hv:
            dxc_cmd += ["-HV", args.hv]
        for d in args.define:
            dxc_cmd.append(f"-D{d}")
        for inc in args.include_dir:
            dxc_cmd += ["-I", inc]
        dxc_cmd += ["-I", str(PUBLIC_ROOT / "provider" / "shaders")]

        comp = subprocess.run(dxc_cmd, capture_output=True, text=True)
        if comp.returncode != 0:
            sys.stderr.write(comp.stderr or comp.stdout)
            return comp.returncode

        run_cmd = [str(exe), "--spv", str(spv), "--entry", args.entry]
        if args.adapter:
            run_cmd += ["--adapter", args.adapter]
        if args.dump_ir:
            args.dump_ir.mkdir(parents=True, exist_ok=True)
            run_cmd += ["--dump-ir", str(args.dump_ir)]

        return subprocess.run(run_cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
