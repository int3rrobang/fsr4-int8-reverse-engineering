#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Drive ffx_oracle.exe across a fixed GPU verification matrix.

Runs 14 synthetic correctness cases (and two per-pass GPU timing legs) against
an FFX-compatible upscaler provider DLL, optionally comparing every frame
against a reference DLL under the `exact` / `inexact` / `approximate` accuracy
tier. Prints a human-readable table and can emit a privacy-free JSON report
(basenames only, no local paths) suitable for attaching to a pull request or
issue.

Exit codes: 0 = all checks passed; 1 = verification failure; 2 = setup error.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
PUBLIC_ROOT = HERE.parent.parent
HOST_DIR = HERE.parent / "host"

SCHEMA = "fsr4_gpu_verify_v1"

# name, render, output, frames, extra oracle args
CASES: list[tuple[str, str, str, int, list[str]]] = [
    ("std_1080_q", "1280x720", "1920x1080", 2, []),
    ("up_1080", "640x360", "1920x1080", 2, []),
    ("std_720_q", "853x480", "1280x720", 2, []),
    ("up_720", "427x240", "1280x720", 2, []),
    ("std_1055_q", "1280x703", "1920x1055", 2, []),
    ("std_1080_naa", "1920x1080", "1920x1080", 2, []),
    ("std_2160_q", "1706x960", "2560x1440", 2, []),
    ("drs_1080", "1280x720", "1920x1080", 2, ["--drs"]),
    ("ae_1080", "1280x720", "1920x1080", 2, ["--ae"]),
    ("cs_nonlin", "1280x720", "1920x1080", 1, ["--colorspace", "1"]),
    ("cs_srgb", "1280x720", "1920x1080", 1, ["--colorspace", "2"]),
    ("cs_pq", "1280x720", "1920x1080", 1, ["--colorspace", "3"]),
    ("std_1080_rcas", "1280x720", "1920x1080", 2, ["--sharpen", "0.8"]),
    ("temporal_mv_1080", "1280x720", "1920x1080", 16, ["--mv", "4.5,-2.25"]),
]

# name, render, output, frames
TIMING_LEGS: list[tuple[str, str, str, int]] = [
    ("1080p_q", "1280x720", "1920x1080", 3),
    ("720p_q", "853x480", "1280x720", 3),
]


class FileLock:
    """Cross-process retry lock (msvcrt.locking on Windows, flock elsewhere)."""

    def __init__(self, path: Path, timeout_s: float = 600.0):
        self.path = path
        self.timeout_s = timeout_s
        self.file = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a+b")
        if os.name == "nt":
            import msvcrt

            deadline = time.monotonic() + self.timeout_s
            while True:
                self.file.seek(0)
                try:
                    msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        self.file.close()
                        raise TimeoutError(
                            f"timed out waiting for lock after {self.timeout_s}s"
                        )
                    time.sleep(0.25)
        else:
            import fcntl

            fcntl.flock(self.file.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *_exc):
        if os.name == "nt":
            import msvcrt

            self.file.seek(0)
            msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)
        self.file.close()


def _runner_path(p: str | Path) -> str:
    """Translate an absolute POSIX path to Wine's Z:\\ mapping."""
    if os.name == "nt":
        return str(p)
    return "Z:" + os.path.abspath(str(p)).replace("/", "\\")


def _runner_prefix(runner: str | None) -> list[str]:
    if runner:
        return shlex.split(runner)
    if os.name != "nt":
        wine = shutil.which("wine") or shutil.which("wine64")
        if wine:
            return [wine]
    return []


def find_oracle(explicit: str | None, dll: Path) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"oracle executable not found: {p.name}")
        return p
    next_to_dll = dll.resolve().parent / "ffx_oracle.exe"
    if next_to_dll.is_file():
        return next_to_dll
    patterns = [
        str(HOST_DIR / "build*" / "Release" / "ffx_oracle.exe"),
        str(HOST_DIR / "build*" / "ffx_oracle.exe"),
    ]
    candidates: list[Path] = []
    for pat in patterns:
        candidates.extend(Path(p) for p in glob.glob(pat) if Path(p).is_file())
    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]
    raise FileNotFoundError("ffx_oracle.exe not found (use --oracle)")


def run_oracle(
    oracle: Path,
    dll: Path,
    render: str,
    output: str,
    frames: int,
    extra: list[str],
    ref: Path | None,
    adapter: str | None,
    report_diff: bool = False,
    runner: list[str] | None = None,
    warp: bool = False,
) -> dict[str, Any]:
    if runner:
        oracle_s = _runner_path(oracle)
        dll_s = _runner_path(dll)
        ref_s = _runner_path(ref) if ref is not None else None
    else:
        oracle_s = str(oracle)
        dll_s = str(dll)
        ref_s = str(ref) if ref is not None else None
    cmd = [
        oracle_s,
        "--dll",
        dll_s,
        "--render",
        render,
        "--output",
        output,
        "--frames",
        str(frames),
        "--json",
    ]
    if ref_s is not None:
        cmd += ["--ref", ref_s]
    if adapter:
        cmd += ["--adapter", adapter]
    if warp:
        cmd.append("--warp")
    if report_diff:
        cmd.append("--report-diff")
    cmd += extra
    if runner:
        cmd = list(runner) + cmd
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=900,
        )
    except subprocess.TimeoutExpired:
        return {"exit_code": -1, "data": None, "error": "oracle timed out"}
    except OSError as exc:
        return {"exit_code": -1, "data": None, "error": f"oracle launch failed: {exc.strerror}"}
    data = None
    error = None
    stdout = proc.stdout.strip()
    if stdout:
        try:
            data = json.loads(stdout)
        except json.JSONDecodeError:
            error = "invalid JSON from oracle"
    else:
        error = "empty oracle output"
    if error is None and not isinstance(data, dict):
        error = "unexpected oracle output"
    if error is None and data.get("schema") != "ffx_oracle_v1":
        error = "unsupported oracle schema"
    return {"exit_code": proc.returncode, "data": data, "error": error}


_REF_METRIC_KEYS = (
    "mismatch_bytes", "max_abs_diff", "rmse", "psnr_db", "signed_bias",
    "p999_abs_diff", "q_corr", "q_resid", "border_max_abs_diff",
)


def summarize_case(name: str, render: str, output: str, frames: int,
                   extra: list[str], run: dict[str, Any],
                   tier: str = "exact") -> dict[str, Any]:
    data = run.get("data")
    exit_code = run["exit_code"]
    error = run.get("error")
    if data is None:
        result: dict[str, Any] = {
            "name": name,
            "render": render,
            "output": output,
            "frames": frames,
            "flags": list(extra),
            "passed": False,
            "exit_code": exit_code,
            "fnv": [],
            "badexp": [],
            "removed": [],
            "nz_ratio": [],
            "d_temp": [],
            "exact": False,
            "tier": tier,
            "error": error or f"oracle exit code {exit_code}",
        }
        for key in _REF_METRIC_KEYS:
            result[key] = []
        return result
    frame_list = data.get("frames") or []
    ref = data.get("ref")
    ref_frames = (ref or {}).get("frames") or []
    have_ref = ref is not None
    exact = True
    if have_ref:
        exact = all(bool(f.get("exact")) for f in ref_frames) and len(ref_frames) == len(frame_list)

    hard_ok = (
        exit_code == 0
        and bool(data.get("ok"))
        and len(frame_list) == frames
        and all(
            f.get("rc") == 0 and f.get("removed") == 0 and f.get("badexp") == 0
            for f in frame_list
        )
    )

    tier_ok = True
    tier_error: str | None = None
    if tier == "exact":
        if not exact:
            tier_ok = False
            tier_error = "reference mismatch"
    elif not have_ref or len(ref_frames) != len(frame_list):
        tier_ok = False
        tier_error = f"{tier} tier requires --ref with matching frames"
    else:
        for f in ref_frames:
            psnr = f.get("psnr_db")
            bias = f.get("signed_bias")
            q_corr = f.get("q_corr")
            if tier == "inexact":
                if psnr is None or psnr < 48.0:
                    tier_ok, tier_error = False, "psnr_db < 48.0"
                elif bias is None or abs(bias) > 0.005:
                    tier_ok, tier_error = False, "|signed_bias| > 0.005"
                elif q_corr is None or q_corr < 0.9999:
                    tier_ok, tier_error = False, "q_corr < 0.9999"
                elif f.get("p999_abs_diff") is None or f["p999_abs_diff"] > 0.02:
                    tier_ok, tier_error = False, "p999_abs_diff > 0.02"
                elif f.get("border_max_abs_diff") is None or f["border_max_abs_diff"] > 0.05:
                    tier_ok, tier_error = False, "border_max_abs_diff > 0.05"
            else:  # approximate
                if psnr is None or psnr < 38.0:
                    tier_ok, tier_error = False, "psnr_db < 38.0"
                elif bias is None or abs(bias) > 0.02:
                    tier_ok, tier_error = False, "|signed_bias| > 0.02"
                elif q_corr is None or q_corr < 0.995:
                    tier_ok, tier_error = False, "q_corr < 0.995"
                elif f.get("q_resid") is None or f["q_resid"] > 0.03:
                    tier_ok, tier_error = False, "q_resid > 0.03"
                elif f.get("border_max_abs_diff") is None or f["border_max_abs_diff"] > 0.10:
                    tier_ok, tier_error = False, "border_max_abs_diff > 0.10"
            if not tier_ok:
                break
        if tier_ok and name == "temporal_mv_1080":
            rmse = [f.get("rmse") for f in ref_frames]
            if len(rmse) >= 2 and isinstance(rmse[1], (int, float)) and isinstance(rmse[-1], (int, float)):
                factor = 1.5 if tier == "inexact" else 2.0
                floor = 1e-4 if tier == "inexact" else 5e-4
                if rmse[-1] > max(factor * rmse[1], floor):
                    tier_ok = False
                    tier_error = "temporal error amplification"
            else:
                tier_ok = False
                tier_error = "temporal metrics missing"

    passed = hard_ok and tier_ok
    result = {
        "name": name,
        "render": render,
        "output": output,
        "frames": frames,
        "flags": list(extra),
        "passed": passed,
        "exit_code": exit_code,
        "fnv": [f.get("fnv") for f in frame_list],
        "badexp": [f.get("badexp") for f in frame_list],
        "removed": [f.get("removed") for f in frame_list],
        "nz_ratio": [f.get("nz_ratio") for f in frame_list],
        "d_temp": [f.get("d_temp") for f in frame_list],
        "exact": exact,
        "tier": tier,
        "error": error if error else tier_error,
    }
    for key in _REF_METRIC_KEYS:
        result[key] = [f.get(key) for f in ref_frames]
    return result


def summarize_timing(name: str, render: str, output: str, frames: int,
                     run: dict[str, Any]) -> dict[str, Any]:
    data = run.get("data")
    exit_code = run["exit_code"]
    if data is None:
        return {
            "name": name,
            "render": render,
            "output": output,
            "frames": frames,
            "passed": False,
            "exit_code": exit_code,
            "passes_ms": [],
            "total_ms": None,
            "error": run.get("error") or f"oracle exit code {exit_code}",
        }
    frame_list = data.get("frames") or []
    passes_us: list[float] = []
    if frame_list:
        passes_us = [float(v) for v in (frame_list[-1].get("passes_us") or [])]
    passes_ms = [v / 1000.0 for v in passes_us]
    passed = exit_code == 0 and bool(data.get("ok")) and len(frame_list) == frames
    return {
        "name": name,
        "render": render,
        "output": output,
        "frames": frames,
        "passed": passed,
        "exit_code": exit_code,
        "passes_ms": [round(v, 4) for v in passes_ms],
        "total_ms": round(sum(passes_ms), 4) if passes_ms else None,
        "error": None,
    }


def summarize_metrics(cases: list[dict[str, Any]]) -> dict[str, Any]:
    psnrs = [v for c in cases for v in c.get("psnr_db", []) if isinstance(v, (int, float))]
    absdiffs = [v for c in cases for v in c.get("max_abs_diff", []) if isinstance(v, (int, float))]
    biases = [abs(v) for c in cases for v in c.get("signed_bias", []) if isinstance(v, (int, float))]
    qcorrs = [v for c in cases for v in c.get("q_corr", []) if isinstance(v, (int, float))]
    growth: float | None = None
    temporal = next((c for c in cases if c["name"] == "temporal_mv_1080"), None)
    if temporal is not None:
        rmse = temporal.get("rmse") or []
        if (len(rmse) >= 2 and isinstance(rmse[1], (int, float))
                and isinstance(rmse[-1], (int, float))):
            growth = rmse[-1] / max(rmse[1], 1e-9)
    return {
        "min_psnr_db": min(psnrs) if psnrs else None,
        "max_abs_diff": max(absdiffs) if absdiffs else None,
        "max_signed_bias": max(biases) if biases else None,
        "min_q_corr": min(qcorrs) if qcorrs else None,
        "temporal_growth_ratio": growth,
    }


def print_table(adapter: str, provider_version: str, dll_name: str,
                cases: list[dict[str, Any]], timings: list[dict[str, Any]],
                ref_name: str | None, have_ref: bool,
                tier: str = "exact") -> None:
    print("== FSR4 provider GPU verification ==")
    print(f"adapter:  {adapter or '(unknown)'}")
    print(f"provider: {dll_name}  version={provider_version or '(unknown)'}")
    print(f"tier:     {tier}")
    if have_ref:
        print(f"reference: {ref_name}")
    print()
    header = f"{'case':<14} {'geometry':<27} {'frames':>6}  {'result':<6} {'fnv[0]':<17} {'badexp':>6} {'removed':>7}"
    if have_ref:
        header += f"  {'ref':<10} {'mismatch':>8}"
    print(header)
    print("-" * len(header))
    for c in cases:
        geom = f"{c['render']} -> {c['output']}"
        result = "PASS" if c["passed"] else "FAIL"
        fnv0 = c["fnv"][0] if c["fnv"] else "-"
        badexp = sum(int(v or 0) for v in c["badexp"])
        removed = any(int(v or 0) != 0 for v in c["removed"])
        row = f"{c['name']:<14} {geom:<27} {c['frames']:>6}  {result:<6} {fnv0:<17} {badexp:>6} {'yes' if removed else 'no':>7}"
        if have_ref:
            mism = sum(int(v or 0) for v in c["mismatch_bytes"])
            if tier == "exact":
                row += f"  {'exact' if c['exact'] else 'DIFF':<10} {mism:>8}"
            else:
                psnrs = [v for v in c.get("psnr_db", []) if isinstance(v, (int, float))]
                tag = f"{min(psnrs):.1f}dB" if psnrs else "-"
                row += f"  {tag:<10} {mism:>8}"
        print(row)
        if c.get("error"):
            print(f"    error: {c['error']}")
    if timings:
        print()
        print("per-pass GPU timings (last frame, ms):")
        for t in timings:
            if t["passes_ms"]:
                per_pass = " ".join(f"p{i}={v:.3f}" for i, v in enumerate(t["passes_ms"]))
                print(f"  {t['name']:<8} total={t['total_ms']:.3f}ms  {per_pass}")
            else:
                status = "ok" if t["passed"] else "FAIL"
                detail = f" ({t['error']})" if t.get("error") else " (no timestamps)"
                print(f"  {t['name']:<8} {status}{detail}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify an FFX-compatible upscaler provider DLL on synthetic GPU inputs."
    )
    parser.add_argument("--dll", required=True, help="provider DLL to test")
    parser.add_argument("--ref", default=None, help="reference provider DLL for byte comparison")
    parser.add_argument("--oracle", default=None, help="path to ffx_oracle.exe (auto-located if omitted)")
    parser.add_argument("--adapter", default=None, help="adapter description substring")
    parser.add_argument("--warp", action="store_true", help="run on Microsoft WARP software D3D12 adapter")
    parser.add_argument("--cases", default=None, help="comma-separated subset of matrix case names to run")
    parser.add_argument(
        "--runner",
        default=None,
        help="command prefix to invoke Windows binaries under Wine/Proton (e.g. wine or \"proton run\")",
    )
    parser.add_argument(
        "--lock-file",
        default=None,
        help="cross-process GPU lock file (default: autoresearch/.gpu.lock)",
    )
    parser.add_argument("--skip-timings", action="store_true", help="run the correctness matrix only")
    parser.add_argument("--tier", choices=("exact", "inexact", "approximate"), default="exact",
                        help="accuracy tier gate (default: exact)")
    parser.add_argument("--json-out", default=None, help="write a privacy-free JSON report")
    args = parser.parse_args(argv)

    dll = Path(args.dll)
    if not dll.is_file():
        print(f"[fatal] provider DLL not found: {dll.name}", file=sys.stderr)
        return 2
    ref = Path(args.ref) if args.ref else None
    if ref is not None and not ref.is_file():
        print(f"[fatal] reference DLL not found: {ref.name}", file=sys.stderr)
        return 2
    try:
        oracle = find_oracle(args.oracle, dll)
    except FileNotFoundError as exc:
        print(f"[fatal] {exc}", file=sys.stderr)
        return 2
    runner = _runner_prefix(args.runner) or None

    lock_path = (
        Path(args.lock_file)
        if args.lock_file
        else PUBLIC_ROOT / "autoresearch" / ".gpu.lock"
    )

    cases: list[dict[str, Any]] = []
    timings: list[dict[str, Any]] = []
    adapter = ""
    provider_version = ""
    provider_version_id: int | None = None
    ref_version: str | None = None

    try:
        with FileLock(lock_path):
            selected_cases = CASES
            if args.cases:
                wanted = [s.strip() for s in args.cases.split(",") if s.strip()]
                known = {c[0] for c in CASES}
                unknown = [w for w in wanted if w not in known]
                if unknown:
                    print(f"[fatal] unknown --cases: {', '.join(unknown)}", file=sys.stderr)
                    return 2
                selected_cases = [c for c in CASES if c[0] in set(wanted)]
            for name, render, output, frames, extra in selected_cases:
                run = run_oracle(oracle, dll, render, output, frames, extra, ref,
                                 args.adapter, report_diff=args.tier != "exact", runner=runner,
                                 warp=args.warp)
                case = summarize_case(name, render, output, frames, extra, run, tier=args.tier)
                cases.append(case)
                data = run.get("data")
                if isinstance(data, dict):
                    if not adapter and data.get("adapter"):
                        adapter = str(data["adapter"])
                    if not provider_version and data.get("provider_version"):
                        provider_version = str(data["provider_version"])
                    if provider_version_id is None and data.get("provider_version_id") is not None:
                        provider_version_id = int(data["provider_version_id"])
                    ref_info = data.get("ref")
                    if ref is not None and ref_version is None and isinstance(ref_info, dict):
                        if ref_info.get("provider_version"):
                            ref_version = str(ref_info["provider_version"])

            if not args.skip_timings:
                for name, render, output, frames in TIMING_LEGS:
                    run = run_oracle(
                        oracle, dll, render, output, frames, ["--stages"], ref, args.adapter,
                        report_diff=args.tier != "exact", runner=runner, warp=args.warp,
                    )
                    timings.append(summarize_timing(name, render, output, frames, run))
                    data = run.get("data")
                    if isinstance(data, dict):
                        if not adapter and data.get("adapter"):
                            adapter = str(data["adapter"])
                        if not provider_version and data.get("provider_version"):
                            provider_version = str(data["provider_version"])
                        if provider_version_id is None and data.get("provider_version_id") is not None:
                            provider_version_id = int(data["provider_version_id"])
    except TimeoutError as exc:
        print(f"[fatal] {exc}", file=sys.stderr)
        return 2

    matrix_ok = all(c["passed"] for c in cases) and len(cases) == len(selected_cases)
    timings_ok = all(t["passed"] for t in timings)
    all_passed = matrix_ok and timings_ok

    print_table(
        adapter,
        provider_version,
        dll.name,
        cases,
        timings,
        ref.name if ref is not None else None,
        ref is not None,
        tier=args.tier,
    )
    if args.tier == "approximate":
        print()
        print("NOTE: approximate targets additionally require visual side-by-side / "
              "real-scene verification (P4) in PRs.")
    print()
    print(f"matrix: {sum(1 for c in cases if c['passed'])}/{len(cases)} passed")
    if timings:
        print(f"timings: {sum(1 for t in timings if t['passed'])}/{len(timings)} passed")
    print(f"overall: {'PASS' if all_passed else 'FAIL'}")

    if args.json_out:
        report = {
            "schema": SCHEMA,
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "adapter": adapter,
            "provider": {
                "dll": dll.name,
                "version": provider_version,
                "version_id": provider_version_id,
            },
            "ref": (
                {"dll": ref.name, "version": ref_version}
                if ref is not None
                else None
            ),
            "tier": args.tier,
            "all_passed": all_passed,
            "matrix_passed": matrix_ok,
            "timings_passed": timings_ok,
            "summary": summarize_metrics(cases),
            "cases": cases,
            "timings": {t["name"]: t for t in timings},
        }
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        print(f"report: {out_path.name}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
