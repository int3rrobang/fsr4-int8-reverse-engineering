#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Helpers for the FSR 4.1.2 Lite 1080p POST autoresearch track.

Compiles HLSL variants with DXC, audits the DXBC for the Vega dot4 driver bug,
and runs post_bench.exe under the shared GPU benchmark lock.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUBLIC_ROOT = HERE.parents[2]
REPO_ROOT = PUBLIC_ROOT.parent
DXC_DEFAULT = r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe"
POST_BENCH = HERE / "post_bench" / "build" / "Release" / "post_bench.exe"
DXBC_DIR = HERE / "post_bench" / "build" / "dxbc"
LOCK_PATH = REPO_ROOT / "bench" / ".gpu-benchmark.lock"

sys.path.insert(0, str(PUBLIC_ROOT / "provider" / "scripts"))
import vega_dot4_dyn_dxil  # noqa: E402

BASE_FLAGS = [
    "-T", "cs_6_6",
    "-E", "fsr4_model_v07_fp8_no_scale_postpass",
    "-O3",
    "-enable-16bit-types",
    "-DLITE_K=1",
    "-DLITE_UP=0",
    "-DFFX_MLSR_COLORSPACE=0",
    "-DFSR4_VEGA_DOT4_DYN=1",
    "-I", str(PUBLIC_ROOT / "provider" / "shaders"),
    "-I", str(PUBLIC_ROOT / "provider" / "shaders" / "reimpl411"),
]


class FileLock:
    def __init__(self, path: Path, timeout_s: float = 1800.0):
        self.path = path
        self.timeout_s = timeout_s
        self.f = None

    def __enter__(self):
        import msvcrt
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = self.path.open("a+b")
        deadline = time.monotonic() + self.timeout_s
        while True:
            self.f.seek(0)
            try:
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
                return self
            except OSError:
                if time.monotonic() >= deadline:
                    self.f.close()
                    raise TimeoutError(f"timed out waiting for {self.path}")
                time.sleep(0.25)

    def __exit__(self, *_):
        import msvcrt
        self.f.seek(0)
        msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
        self.f.close()


def compile_shader(src: Path, out: Path, defines: list[str] | None = None,
                   dxc: str = DXC_DEFAULT, extra: list[str] | None = None) -> dict:
    """Compile + audit one variant. Returns the audit dict."""
    out.parent.mkdir(parents=True, exist_ok=True)
    args = [dxc] + BASE_FLAGS
    for d in defines or []:
        args.append("-D" + d)
    for e in extra or []:
        args.append(e)
    args += ["-Fo", str(out), str(src)]
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"DXC failed for {src} {defines}:\n{proc.stderr}")
    dump = subprocess.run([dxc, "-dumpbin", str(out)], capture_output=True, text=True)
    if dump.returncode != 0:
        raise RuntimeError(f"dxc -dumpbin failed: {dump.stderr}")
    audit = vega_dot4_dyn_dxil.audit_ir(dump.stdout)
    audit["size"] = out.stat().st_size
    return audit


def run_bench(args: list[str], timeout_s: int = 900) -> dict:
    cmd = [str(POST_BENCH)] + args
    with FileLock(LOCK_PATH):
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"post_bench failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"post_bench non-JSON: {proc.stdout[-2000:]}") from exc
