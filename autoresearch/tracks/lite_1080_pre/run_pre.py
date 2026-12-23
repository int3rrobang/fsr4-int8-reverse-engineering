#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile a PRE shader candidate with DXC and run pre_bench under the GPU lock."""
from __future__ import annotations

import argparse
import hashlib
import json
import msvcrt
import os
import subprocess
import sys
import time
from pathlib import Path

TRACK = Path(__file__).resolve().parent
PUBLIC = TRACK.parents[2]
REPO = PUBLIC.parent
DXC_DEFAULT = r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe"
BENCH_DEFAULT = TRACK / "pre_bench" / "build" / "Release" / "pre_bench.exe"
PRE_DIR_DEFAULT = REPO / "bench" / "inputs" / "411_quality_p4" / "fixture"
T18_DEFAULT = Path(r"D:\fsr_work\fixtures\lite_1080\t18_lite_std.bin")
LOCK_DEFAULT = REPO / "bench" / ".gpu-benchmark.lock"

ENTRY = "fsr4_model_v07_fp8_no_scale_prepass"
DEFINES = [
    "FFX_MLSR_AUTOEXPOSURE_ENABLED=1",
    "FFX_MLSR_COLORSPACE=0",
    "FFX_MLSR_DEPTH_INVERTED=1",
    "FFX_MLSR_JITTERED_MOTION_VECTORS=0",
    "FFX_MLSR_LOW_RES_MV=1",
    "FFX_MLSR_RESOLUTION=0",
]


class GpuLock:
    def __init__(self, path: Path, timeout_s: float = 900.0):
        self.path = path
        self.timeout_s = timeout_s
        self.fh = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = self.path.open("a+b")
        deadline = time.monotonic() + self.timeout_s
        while True:
            self.fh.seek(0)
            try:
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_NBLCK, 1)
                return self
            except OSError:
                if time.monotonic() >= deadline:
                    self.fh.close()
                    raise TimeoutError(f"timed out waiting for {self.path}")
                time.sleep(0.25)

    def __exit__(self, *_exc):
        try:
            self.fh.seek(0)
            msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            self.fh.close()


def compile_shader(dxc: str, src: Path, out: Path, extra_defines: list[str]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        dxc, "-T", "cs_6_6", "-E", ENTRY, "-O3", "-HV", "2021", "-enable-16bit-types",
        *[f"-D{d}" for d in DEFINES],
        *[f"-D{d}" for d in extra_defines],
        "-I", str(PUBLIC / "provider" / "shaders" / "reimpl411"),
        "-I", str(REPO / "FidelityFX-SDK_WithFSR4_int8" / "Kits" / "FidelityFX" / "upscalers" / "fsr4" / "dx12"),
        "-Fo", str(out), str(src),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"dxc failed for {src}:\n{proc.stdout}\n{proc.stderr}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shader-a", type=Path, required=True)
    ap.add_argument("--shader-b", type=Path)
    ap.add_argument("--defines-a", default="")
    ap.add_argument("--defines-b", default="")
    ap.add_argument("--dispatch-a", default="120,68,1")
    ap.add_argument("--dispatch-b", default="120,68,1")
    ap.add_argument("--dxc", default=DXC_DEFAULT)
    ap.add_argument("--bench", type=Path, default=BENCH_DEFAULT)
    ap.add_argument("--pre-dir", type=Path, default=PRE_DIR_DEFAULT)
    ap.add_argument("--t18", type=Path, default=T18_DEFAULT)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--pairs", type=int, default=5)
    ap.add_argument("--stable-power", action="store_true")
    ap.add_argument("--correctness-only", action="store_true")
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--note", default="")
    ap.add_argument("--no-lock", action="store_true", help="only for unlocked boost-clock runs")
    args = ap.parse_args()

    build_dir = TRACK / "build_dxbc"
    da = build_dir / "a.dxbc"
    compile_shader(args.dxc, args.shader_a.resolve(), da, [d for d in args.defines_a.split(",") if d])
    db = None
    if args.shader_b:
        db = build_dir / "b.dxbc"
        compile_shader(args.dxc, args.shader_b.resolve(), db, [d for d in args.defines_b.split(",") if d])

    cmd = [
        str(args.bench.resolve()),
        "--dxbc-a", str(da), "--dispatch-a", args.dispatch_a,
        "--pre-dir", str(args.pre_dir.resolve()),
        "--t18", str(args.t18.resolve()),
        "--warmup", str(args.warmup), "--iters", str(args.iters), "--pairs", str(args.pairs),
    ]
    if db is not None:
        cmd += ["--dxbc-b", str(db), "--dispatch-b", args.dispatch_b]
    if args.stable_power:
        cmd.append("--stable-power")
    if args.correctness_only:
        cmd.append("--correctness-only")
    if args.json_out:
        cmd += ["--json-out", str(args.json_out.resolve())]

    if args.no_lock:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    else:
        with GpuLock(LOCK_DEFAULT):
            proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        return proc.returncode
    result = json.loads(proc.stdout)
    record = {
        "shader_a": str(args.shader_a),
        "shader_b": str(args.shader_b) if args.shader_b else None,
        "defines_a": args.defines_a,
        "defines_b": args.defines_b,
        "dispatch_a": args.dispatch_a,
        "dispatch_b": args.dispatch_b,
        "a_sha256": sha256(da),
        "b_sha256": sha256(db) if db else None,
        "note": args.note,
        "stable_power": args.stable_power,
        "unlocked": args.no_lock,
        "result": result,
    }
    print(json.dumps(record, indent=2))
    if args.json_out:
        args.json_out.resolve().write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
