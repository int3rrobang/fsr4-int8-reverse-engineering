#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile a PRE shader candidate with DXC, run pre_bench under the GPU lock,
and gate u3 RGB PSNR + u11 int8 PSNR against a reference shader.

All external tool paths (DXC, pre_bench, fixture, t18) are CLI arguments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import msvcrt
import subprocess
import sys
import time
from pathlib import Path

TRACK = Path(__file__).resolve().parent
REPO = TRACK.parents[2]

ENTRY = "fsr4_model_v07_fp8_no_scale_prepass"
DEFINES = [
    "FFX_MLSR_AUTOEXPOSURE_ENABLED=1",
    "FFX_MLSR_COLORSPACE=0",
    "FFX_MLSR_DEPTH_INVERTED=1",
    "FFX_MLSR_JITTERED_MOTION_VECTORS=0",
    "FFX_MLSR_LOW_RES_MV=1",
    "FFX_MLSR_RESOLUTION=0",
]

U11_BYTES = 8342464
U3_BYTES = 1920 * 1080 * 8


class GpuLock:
    def __init__(self, path: Path, timeout_s: float = 1800.0):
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


def compile_shader(dxc: str, src: Path, out: Path, extra_defines: list[str],
                   include_dirs: list[Path]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        dxc, "-T", "cs_6_6", "-E", ENTRY, "-O3", "-HV", "2021", "-enable-16bit-types",
        *[f"-D{d}" for d in DEFINES],
        *[f"-D{d}" for d in extra_defines],
    ]
    for inc in include_dirs:
        cmd += ["-I", str(inc)]
    cmd += ["-Fo", str(out), str(src)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"dxc failed for {src}:\n{proc.stdout}\n{proc.stderr}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_bench(cmd: list[str], lock_path: Path, no_lock: bool) -> dict:
    if no_lock:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    else:
        with GpuLock(lock_path):
            proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"pre_bench failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return json.loads(proc.stdout)


def psnr_u11(ref_path: Path, cand_path: Path) -> dict:
    import numpy as np

    ref_b = np.frombuffer(ref_path.read_bytes(), dtype=np.uint8)
    cand_b = np.frombuffer(cand_path.read_bytes(), dtype=np.uint8)
    ref_i = ref_b.view(np.int8).astype(np.int16)
    cand_i = cand_b.view(np.int8).astype(np.int16)
    diff = cand_i - ref_i
    mse = float(np.mean(diff.astype(np.float64) ** 2))
    rmse = mse ** 0.5
    return {
        "bytes": int(ref_i.size),
        "mismatch_bytes": int(np.count_nonzero(diff)),
        "psnr_db": 999.0 if rmse == 0 else float(20.0 * np.log10(255.0 / rmse)),
        "rmse": rmse,
        "bias": float(np.mean(diff)),
        "mean_abs": float(np.mean(np.abs(diff))),
        "max_abs": int(np.abs(diff).max()),
        "nonfinite": 0,
    }


def psnr_u3(ref_path: Path, cand_path: Path) -> dict:
    import numpy as np

    ref_raw = ref_path.read_bytes()
    cand_raw = cand_path.read_bytes()
    ref_h = np.frombuffer(ref_raw, dtype=np.uint16)
    cand_h = np.frombuffer(cand_raw, dtype=np.uint16)
    r = ref_h.view(np.float16).astype(np.float32).reshape(-1, 4)[:, :3]
    c = cand_h.view(np.float16).astype(np.float32).reshape(-1, 4)[:, :3]
    nonfinite = int(np.count_nonzero(~np.isfinite(c))) + int(np.count_nonzero(~np.isfinite(r)))
    finite_mask = np.isfinite(r) & np.isfinite(c)
    peak = float(np.max(np.abs(r[finite_mask]))) if finite_mask.any() else 1.0
    if peak <= 0:
        peak = 1.0
    d = np.where(finite_mask, c - r, peak)
    mse = float(np.mean(d.astype(np.float64) ** 2))
    rmse = mse ** 0.5
    return {
        "samples": int(r.size),
        "mismatch_bytes": int(np.count_nonzero(ref_h != cand_h) * 2),
        "psnr_db": 999.0 if rmse == 0 else float(10.0 * np.log10((peak * peak) / mse)),
        "psnr_db_peak1": 999.0 if rmse == 0 else float(10.0 * np.log10(1.0 / mse)),
        "peak": peak,
        "rmse": rmse,
        "bias": float(np.mean(d)),
        "mean_abs": float(np.mean(np.abs(d))),
        "max_abs": float(np.max(np.abs(d))) if finite_mask.any() else float("nan"),
        "nonfinite": nonfinite,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shader", type=Path, required=True)
    ap.add_argument("--ref-shader", type=Path, required=True)
    ap.add_argument("--defines", default="")
    ap.add_argument("--ref-defines", default="")
    ap.add_argument("--dispatch", default="120,68,1")
    ap.add_argument("--dxc", required=True)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--pre-dir", type=Path, required=True)
    ap.add_argument("--t18", type=Path, required=True)
    ap.add_argument("--include", action="append", type=Path, default=[])
    ap.add_argument("--lock", type=Path, default=None,
                    help="default: <pre-dir>/../../.gpu-benchmark.lock")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--pairs", type=int, default=5)
    ap.add_argument("--stable-power", action="store_true")
    ap.add_argument("--correctness-only", action="store_true")
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--dump-dir", type=Path, default=TRACK / "build_dxbc" / "dumps")
    ap.add_argument("--force-ref-dump", action="store_true")
    ap.add_argument("--no-lock", action="store_true", help="unlocked boost-clock runs only")
    ap.add_argument("--note", default="")
    ap.add_argument("--min-u3-psnr", type=float, default=48.0)
    ap.add_argument("--min-u11-psnr", type=float, default=46.0)
    ap.add_argument("--max-bias", type=float, default=0.05)
    args = ap.parse_args()

    lock_path = args.lock if args.lock is not None else (args.pre_dir.resolve().parents[2] / ".gpu-benchmark.lock")
    includes = args.include if args.include else [
        REPO / "provider" / "shaders" / "reimpl411",
        REPO / "provider" / "shaders" / "sdk_shim",
    ]

    build_dir = TRACK / "build_dxbc"
    da = build_dir / "cand.dxbc"
    dr = build_dir / "ref.dxbc"
    compile_shader(args.dxc, args.shader.resolve(), da, [d for d in args.defines.split(",") if d], includes)
    compile_shader(args.dxc, args.ref_shader.resolve(), dr, [d for d in args.ref_defines.split(",") if d], includes)

    dump_dir = args.dump_dir.resolve()
    dump_dir.mkdir(parents=True, exist_ok=True)
    ref_prefix = dump_dir / "ref"
    cand_prefix = dump_dir / "cand"
    ref_u11 = Path(str(ref_prefix) + "_u11.bin")
    ref_u3 = Path(str(ref_prefix) + "_u3.bin")
    cand_u11 = Path(str(cand_prefix) + "_u11.bin")
    cand_u3 = Path(str(cand_prefix) + "_u3.bin")

    base = [
        str(args.bench.resolve()),
        "--pre-dir", str(args.pre_dir.resolve()),
        "--t18", str(args.t18.resolve()),
    ]
    if args.force_ref_dump or not (ref_u11.exists() and ref_u3.exists()):
        r = run_bench(base + ["--dxbc-a", str(dr), "--dispatch-a", args.dispatch,
                              "--correctness-only", "--dump-prefix", str(ref_prefix)],
                      lock_path, args.no_lock)
        if r["correctness"]["a_u11_fnv1a"] == "0000000000000000":
            raise RuntimeError("reference dump produced zero hash")

    cmd = base + [
        "--dxbc-a", str(da), "--dispatch-a", args.dispatch,
        "--dxbc-b", str(dr), "--dispatch-b", args.dispatch,
        "--warmup", str(args.warmup), "--iters", str(args.iters), "--pairs", str(args.pairs),
        "--dump-prefix", str(cand_prefix),
    ]
    if args.stable_power:
        cmd.append("--stable-power")
    if args.correctness_only:
        cmd.append("--correctness-only")
    result = run_bench(cmd, lock_path, args.no_lock)

    u11 = psnr_u11(ref_u11, cand_u11)
    u3 = psnr_u3(ref_u3, cand_u3)
    metrics = {"u11": u11, "u3": u3}
    gate = {
        "u3_psnr_ok": u3["psnr_db"] >= args.min_u3_psnr,
        "u11_psnr_ok": u11["psnr_db"] >= args.min_u11_psnr,
        "u3_finite": u3["nonfinite"] == 0,
        "u11_finite": True,
        "bias_ok": abs(u3["bias"]) <= args.max_bias and abs(u11["bias"]) <= args.max_bias,
    }
    gate["pass"] = all(gate.values())

    record = {
        "shader": str(args.shader),
        "ref_shader": str(args.ref_shader),
        "defines": args.defines,
        "ref_defines": args.ref_defines,
        "dispatch": args.dispatch,
        "a_sha256": sha256(da),
        "ref_sha256": sha256(dr),
        "note": args.note,
        "stable_power": args.stable_power,
        "unlocked": args.no_lock,
        "metrics": metrics,
        "gate": gate,
        "result": result,
    }
    print(json.dumps(record, indent=2))
    if args.json_out:
        args.json_out.resolve().write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    return 0 if gate["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
