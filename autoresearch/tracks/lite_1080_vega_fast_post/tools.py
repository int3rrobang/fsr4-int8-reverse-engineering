#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile + lock-guarded benchmark helper for the vega_fast_post track.

All paths are supplied via CLI arguments (no machine-specific paths are baked in).

Subcommands:
  compile  Compile one HLSL kernel with DXC and print a JSON summary.
  bench    Run post_bench.exe under the shared GPU benchmark lock.

Example:
  python tools.py compile --dxc <dxc.exe> --src lite_postpass_fast.hlsl \
      --out fast.dxbc --include <repo>/provider/shaders \
      --define LITE_K=1 --define LITE_UP=0 --define FFX_MLSR_COLORSPACE=0

  python tools.py bench --bench <post_bench.exe> \
      --lock <bench>/.gpu-benchmark.lock \
      -- --dxbc-a a.dxbc --dxbc-b b.dxbc --post-dir <fixture_post> \
         --u11 <u11_after_pass3_full.bin> --t18-a <t18_a.bin> --t18-b <t18_b.bin> \
         --dispatch-a 60,34,1 --dispatch-b 60,34,1 \
         --warmup 3 --iters 10 --pairs 5 --stable-power
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ENTRY = "fsr4_model_v07_fp8_no_scale_postpass"
PROFILE = "cs_6_6"


class FileLock:
    """Cross-process exclusive lock compatible with the bench lock."""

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


def compile_shader(src: Path, out: Path, includes: list[Path], defines: list[str],
                   dxc: str, entry: str = ENTRY, profile: str = PROFILE) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    args = [dxc, "-T", profile, "-E", entry, "-O3", "-enable-16bit-types"]
    for inc in includes:
        args += ["-I", str(inc)]
    for d in defines:
        args.append("-D" + d)
    args += ["-Fo", str(out), str(src)]
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"DXC failed for {src} {defines}:\n{proc.stderr}")
    return {"dxbc": str(out), "size": out.stat().st_size, "defines": defines}


def run_bench(bench: Path, lock: Path, bench_args: list[str], timeout_s: int = 900) -> dict:
    cmd = [str(bench)] + bench_args
    with FileLock(lock):
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"post_bench failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"post_bench non-JSON: {proc.stdout[-2000:]}") from exc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("compile")
    pc.add_argument("--dxc", default="dxc")
    pc.add_argument("--src", type=Path, required=True)
    pc.add_argument("--out", type=Path, required=True)
    pc.add_argument("--include", type=Path, action="append", default=[])
    pc.add_argument("--define", action="append", default=[])
    pc.add_argument("--entry", default=ENTRY)
    pc.add_argument("--profile", default=PROFILE)

    pb = sub.add_parser("bench")
    pb.add_argument("--bench", type=Path, required=True)
    pb.add_argument("--lock", type=Path, required=True)
    pb.add_argument("bench_args", nargs=argparse.REMAINDER)

    args = ap.parse_args()
    if args.cmd == "compile":
        res = compile_shader(args.src, args.out, args.include, args.define,
                             args.dxc, args.entry, args.profile)
        print(json.dumps(res))
        return 0
    bench_args = args.bench_args
    if bench_args and bench_args[0] == "--":
        bench_args = bench_args[1:]
    res = run_bench(args.bench, args.lock, bench_args)
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
