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
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve()
PUBLIC_ROOT = HERE.parent.parent
HOST_DIR = HERE.parent / "host"

SCHEMA = "fsr4_gpu_verify_v1"
REPORT_SCHEMA_VERSION = 1


def compute_suite_hash(cases: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 over the ordered benchmark case list.

    Canonical payload is the JSON list of `{name, render, output, frames,
    flags}` objects in case order (keys sorted, compact separators), matching
    `validate_report.compute_suite_hash` and `run_report.ps1`.
    """
    canon = [
        {
            "name": c.get("name"),
            "render": c.get("render"),
            "output": c.get("output"),
            "frames": c.get("frames"),
            "flags": list(c.get("flags") or []),
        }
        for c in cases
        if isinstance(c, dict)
    ]
    payload = json.dumps(canon, sort_keys=True, separators=(",", ":")).encode("utf8")
    return hashlib.sha256(payload).hexdigest()


def _default_git_sha() -> str:
    env = os.environ.get("GITHUB_SHA")
    if env:
        return env
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PUBLIC_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def _default_release_tag() -> str | None:
    ref_name = os.environ.get("GITHUB_REF_NAME")
    ref_type = os.environ.get("GITHUB_REF_TYPE")
    if ref_name and (ref_type == "tag" or ref_name.startswith("v")):
        return ref_name
    return None


def _parse_dxc_version(banner: str | None) -> str | None:
    """Extract the a.b.c.d version from `dxc --version` output."""
    if not banner:
        return None
    m = re.search(r"\b(\d+\.\d+\.\d+\.\d+)\b", banner)
    return m.group(1) if m else banner.splitlines()[0].strip()


def collect_environment(dxc: str | None = None, runner: str | None = None,
                        warp: bool = False) -> dict[str, Any]:
    """Privacy-free host environment metadata for the JSON report."""
    dxc_version: str | None = None
    try:
        import dxc_cache  # same directory; optional when imported standalone
        dxc_path = dxc_cache.find_dxc(dxc)
        if dxc_path:
            dxc_version = _parse_dxc_version(dxc_cache.dxc_version_id(dxc_path))
    except Exception:  # noqa: BLE001 - metadata must never fail a run
        dxc_version = None
    return {
        "os": f"{platform.system()} {platform.release()}".strip(),
        "os_version": platform.version(),
        "runtime": runner or ("warp" if warp else "native"),
        "dxc_version": dxc_version,
    }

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

SUITE_CHOICES = ("legacy", "dev", "heldout", "real", "all")
DEFAULT_CLIPS_REL = Path("downloads") / "vega_fast_v3_clips"
DEFAULT_FLIP_REL = Path("downloads") / "flip_pkg"


def dev_cases() -> list[tuple[str, str, str, int, list[str]]]:
    out: list[tuple[str, str, str, int, list[str]]] = []
    for i in range(6):
        extra = ["--archetype", str(i), "--seed", "0"]
        if i == 3:
            extra += ["--sharpen", "0.8"]
        elif i == 4:
            extra += ["--colorspace", "3"]
        out.append((f"dev_{i}", "1280x720", "1920x1080", 8, extra))
    return out


def heldout_cases() -> list[tuple[str, str, str, int, list[str]]]:
    return [
        (f"heldout_{seed}", "1280x720", "1920x1080", 8,
         ["--archetype", "random", "--seed", str(seed)])
        for seed in range(101, 111)
    ]


def real_cases(clips_dir: Path, runner: bool = False) -> list[tuple[str, str, str, int, list[str]]]:
    out: list[tuple[str, str, str, int, list[str]]] = []
    for i in range(4):
        clip = clips_dir / f"clip{i}"
        path = _runner_path(clip) if runner else str(clip)
        out.append((f"real_{i}", "1280x720", "1920x1080", 8, ["--clip-dir", path]))
    return out


def suite_cases(suite: str, clips_dir: Path, runner: bool = False) -> list[tuple[str, str, str, int, list[str]]]:
    if suite == "legacy":
        return list(CASES)
    if suite == "dev":
        return dev_cases()
    if suite == "heldout":
        return heldout_cases()
    if suite == "real":
        return real_cases(clips_dir, runner)
    return list(CASES) + dev_cases() + heldout_cases() + real_cases(clips_dir, runner)


def load_flip_evaluator(flip_pkg: str | None):
    try:
        import flip_evaluator  # type: ignore
        return flip_evaluator
    except ImportError:
        pass
    candidates: list[Path] = []
    if flip_pkg:
        candidates.append(Path(flip_pkg))
    env_dir = os.environ.get("FLIP_PKG_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(PUBLIC_ROOT.parent / DEFAULT_FLIP_REL)
    for cand in candidates:
        if cand.is_dir():
            sys.path.insert(0, str(cand))
            try:
                import flip_evaluator  # type: ignore
                return flip_evaluator
            except ImportError:
                sys.path.pop(0)
    return None


def _decode_r11g11b10_component(bits: np.ndarray, m: int) -> np.ndarray:
    exp = bits >> np.uint32(m)
    mant = bits & np.uint32((1 << m) - 1)
    scale = np.float32(1.0 / (1 << m))
    out = np.zeros(bits.shape, dtype=np.float32)
    sub = exp == 0
    norm = (exp != 0) & (exp != 31)
    if np.any(sub):
        out[sub] = (mant[sub].astype(np.float32) * scale) * np.float32(2.0 ** -14)
    if np.any(norm):
        frac = np.float32(1.0) + mant[norm].astype(np.float32) * scale
        out[norm] = np.ldexp(frac, exp[norm].astype(np.int32) - 15).astype(np.float32)
    return out


def decode_r11g11b10(buf: bytes, ow: int, oh: int) -> np.ndarray:
    arr = np.frombuffer(buf, dtype="<u4")
    if arr.size < ow * oh:
        raise ValueError("short frame buffer")
    arr = arr[: ow * oh].reshape(oh, ow).astype(np.uint32)
    r = _decode_r11g11b10_component(arr & np.uint32(0x7FF), 6)
    g = _decode_r11g11b10_component((arr >> np.uint32(11)) & np.uint32(0x7FF), 6)
    b = _decode_r11g11b10_component((arr >> np.uint32(22)) & np.uint32(0x3FF), 5)
    return np.stack([r, g, b], axis=-1).astype(np.float32)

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
    stable_power: bool = False,
    warmup: int = 0,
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
    if stable_power:
        cmd.append("--stable-power")
    if warmup > 0:
        cmd += ["--warmup", str(warmup)]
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
    "border_p99_rel", "border_p99_mulaw", "border_rmse", "interior_rmse",
    "border_max_rel", "nan_inf_count",
)


def summarize_case(name: str, render: str, output: str, frames: int,
                   extra: list[str], run: dict[str, Any],
                   tier: str = "exact",
                   flip_means: list[float] | None = None,
                   flip_p99s: list[float] | None = None,
                   flip_error: str | None = None) -> dict[str, Any]:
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
            "flip_mean": list(flip_means) if flip_means is not None else [],
            "flip_p99": list(flip_p99s) if flip_p99s is not None else [],
            "sanity_passed": False,
            "target_passed": False,
            "sanity_error": error or f"oracle exit code {exit_code}",
            "target_error": None,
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

    sanity_ok = True
    sanity_error: str | None = None
    target_ok = True
    target_error: str | None = None
    if tier == "exact":
        if not exact:
            sanity_ok, sanity_error = False, "reference mismatch"
            target_ok, target_error = False, "reference mismatch"
    elif not have_ref or len(ref_frames) != len(frame_list):
        msg = f"{tier} tier requires --ref with matching frames"
        sanity_ok, sanity_error = False, msg
        target_ok, target_error = False, msg
    else:
        for f in ref_frames:
            psnr = f.get("psnr_db")
            bias = f.get("signed_bias")
            q_corr = f.get("q_corr")
            if tier == "inexact":
                if psnr is None or psnr < 48.0:
                    sanity_ok, sanity_error = False, "psnr_db < 48.0"
                elif bias is None or abs(bias) > 0.005:
                    sanity_ok, sanity_error = False, "|signed_bias| > 0.005"
                elif q_corr is None or q_corr < 0.9999:
                    sanity_ok, sanity_error = False, "q_corr < 0.9999"
                elif f.get("p999_abs_diff") is None or f["p999_abs_diff"] > 0.02:
                    sanity_ok, sanity_error = False, "p999_abs_diff > 0.02"
                elif f.get("border_max_abs_diff") is None or f["border_max_abs_diff"] > 0.05:
                    sanity_ok, sanity_error = False, "border_max_abs_diff > 0.05"
            else:  # approximate
                if psnr is None or psnr < 38.0:
                    sanity_ok, sanity_error = False, "psnr_db < 38.0"
                elif bias is None or abs(bias) > 0.02:
                    sanity_ok, sanity_error = False, "|signed_bias| > 0.02"
                elif q_corr is None or q_corr < 0.995:
                    sanity_ok, sanity_error = False, "q_corr < 0.995"
                elif f.get("q_resid") is None or f["q_resid"] > 0.03:
                    sanity_ok, sanity_error = False, "q_resid > 0.03"
                elif (
                    f.get("border_rmse") is None
                    or f.get("interior_rmse") is None
                    or f["border_rmse"] > max(2.5 * f["interior_rmse"], 0.015)
                ):
                    sanity_ok, sanity_error = False, "border_rmse > max(2.5*interior_rmse, 0.015)"
                elif f.get("border_max_rel") is None or f["border_max_rel"] > 0.75:
                    sanity_ok, sanity_error = False, "border_max_rel > 0.75"
                elif f.get("nan_inf_count") is None or f["nan_inf_count"] != 0:
                    sanity_ok, sanity_error = False, "nan_inf_count != 0"
                if target_ok and (f.get("border_p99_rel") is None or f["border_p99_rel"] > 0.04):
                    target_ok, target_error = False, "border_p99_rel > 0.04"
            if not sanity_ok:
                break
        if sanity_ok and tier == "inexact":
            pass
        if sanity_ok and tier == "inexact" and name == "temporal_mv_1080":
            rmse = [f.get("rmse") for f in ref_frames]
            if len(rmse) >= 2 and isinstance(rmse[1], (int, float)) and isinstance(rmse[-1], (int, float)):
                if rmse[-1] > max(1.5 * rmse[1], 1e-4):
                    sanity_ok, sanity_error = False, "temporal error amplification"
            else:
                sanity_ok, sanity_error = False, "temporal metrics missing"
        elif sanity_ok and tier == "approximate" and frames >= 4:
            rmse = [f.get("rmse") for f in ref_frames]
            if len(rmse) >= 2 and isinstance(rmse[1], (int, float)) and isinstance(rmse[-1], (int, float)):
                if rmse[-1] > max(2.0 * rmse[1], 5e-4):
                    sanity_ok, sanity_error = False, "temporal error amplification"
            else:
                sanity_ok, sanity_error = False, "temporal metrics missing"
    if sanity_ok and flip_error:
        sanity_ok, sanity_error = False, flip_error
    if flip_means is not None:
        if sanity_ok and len(flip_means) >= 2 and flip_means[-1] > max(2.0 * flip_means[1], 0.005):
            sanity_ok, sanity_error = False, "HDR-FLIP temporal growth"
        if target_ok and any(m > 0.035 for m in flip_means):
            target_ok, target_error = False, "HDR-FLIP mean > 0.035"
        if target_ok and flip_p99s is not None and any(p > 0.12 for p in flip_p99s):
            target_ok, target_error = False, "HDR-FLIP p99 > 0.12"

    sanity_ok = sanity_ok and hard_ok
    passed = sanity_ok and target_ok
    tier_error = sanity_error or target_error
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
        "flip_mean": list(flip_means) if flip_means is not None else [],
        "flip_p99": list(flip_p99s) if flip_p99s is not None else [],
        "sanity_passed": sanity_ok,
        "target_passed": target_ok,
        "sanity_error": sanity_error,
        "target_error": target_error,
        "error": error if error else tier_error,
    }
    for key in _REF_METRIC_KEYS:
        result[key] = [f.get(key) for f in ref_frames]
    return result


def _num_list(vals: Any) -> list[float]:
    return [float(v) for v in (vals or []) if isinstance(v, (int, float))]


def regression_check(case: dict[str, Any], base: dict[str, Any]) -> tuple[bool, str | None]:
    """No-regression verdict against a recorded baseline case."""
    if base.get("passed") and not case.get("sanity_passed"):
        return False, "baseline passed, candidate fails sanity"
    c_psnr = _num_list(case.get("psnr_db"))
    b_psnr = _num_list(base.get("psnr_db"))
    if c_psnr and b_psnr and min(c_psnr) < min(b_psnr) - 0.25:
        return False, f"psnr_db {min(c_psnr):.2f} < baseline {min(b_psnr):.2f} - 0.25"
    for key, rel, abs_tol in (
        ("border_p99_rel", 1.15, 0.002),
        ("flip_mean", 1.15, 0.002),
        ("flip_p99", 1.15, 0.005),
        ("border_rmse", 1.25, 0.002),
    ):
        c = _num_list(case.get(key))
        b = _num_list(base.get(key))
        if c and b and max(c) > rel * max(b) + abs_tol:
            return False, f"{key} {max(c):.4g} > {rel}x baseline {max(b):.4g} + {abs_tol}"
    return True, None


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
    bp99s = [v for c in cases for v in c.get("border_p99_rel", []) if isinstance(v, (int, float))]
    brmse = [v for c in cases for v in c.get("border_rmse", []) if isinstance(v, (int, float))]
    flip_means = [v for c in cases for v in c.get("flip_mean", []) if isinstance(v, (int, float))]
    flip_p99s = [v for c in cases for v in c.get("flip_p99", []) if isinstance(v, (int, float))]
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
        "max_border_p99_rel": max(bp99s) if bp99s else None,
        "max_border_rmse": max(brmse) if brmse else None,
        "max_flip_mean": max(flip_means) if flip_means else None,
        "max_flip_p99": max(flip_p99s) if flip_p99s else None,
        "temporal_growth_ratio": growth,
    }


def print_table(adapter: str, provider_version: str, dll_name: str,
                cases: list[dict[str, Any]], timings: list[dict[str, Any]],
                ref_name: str | None, have_ref: bool,
                tier: str = "exact", pci_id: str = "",
                driver_version: str = "") -> None:
    print("== FSR4 provider GPU verification ==")
    print(f"adapter:  {adapter or '(unknown)'}")
    if pci_id or driver_version:
        print(f"pci_id:   {pci_id or '(unknown)'}  driver: {driver_version or '(unknown)'}")
    print(f"provider: {dll_name}  version={provider_version or '(unknown)'}")
    print(f"tier:     {tier}")
    if have_ref:
        print(f"reference: {ref_name}")
    print()
    have_flip = any(c.get("flip_mean") for c in cases)
    header = f"{'case':<14} {'geometry':<27} {'frames':>6}  {'result':<6} {'fnv[0]':<17} {'badexp':>6} {'removed':>7}"
    if have_flip:
        header += f"  {'flip_mean':>9} {'flip_p99':>8}"
    if have_ref:
        if tier == "approximate":
            header += f"  {'min_psnr':>8} {'b99_rel':>8} {'b_rmse':>8} {'ratio':>6}"
        else:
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
        if have_flip:
            fmeans = [v for v in c.get("flip_mean", []) if isinstance(v, (int, float))]
            fp99s = [v for v in c.get("flip_p99", []) if isinstance(v, (int, float))]
            fm = f"{max(fmeans):.4f}" if fmeans else "-"
            fp = f"{max(fp99s):.4f}" if fp99s else "-"
            row += f"  {fm:>9} {fp:>8}"
        if have_ref:
            mism = sum(int(v or 0) for v in c["mismatch_bytes"])
            if tier == "exact":
                row += f"  {'exact' if c['exact'] else 'DIFF':<10} {mism:>8}"
            elif tier == "inexact":
                psnrs = [v for v in c.get("psnr_db", []) if isinstance(v, (int, float))]
                tag = f"{min(psnrs):.1f}dB" if psnrs else "-"
                row += f"  {tag:<10} {mism:>8}"
            else:
                psnrs = [v for v in c.get("psnr_db", []) if isinstance(v, (int, float))]
                bp99s = [v for v in c.get("border_p99_rel", []) if isinstance(v, (int, float))]
                brm = [v for v in c.get("border_rmse", []) if isinstance(v, (int, float))]
                ratios = [
                    b / max(2.5 * i, 0.015)
                    for b, i in zip(c.get("border_rmse", []), c.get("interior_rmse", []))
                    if isinstance(b, (int, float)) and isinstance(i, (int, float))
                ]
                psnr_s = f"{min(psnrs):.2f}" if psnrs else "-"
                bp_s = f"{max(bp99s):.4f}" if bp99s else "-"
                br_s = f"{max(brm):.4f}" if brm else "-"
                r_s = f"{max(ratios):.2f}" if ratios else "-"
                row += f"  {psnr_s:>8} {bp_s:>8} {br_s:>8} {r_s:>6}"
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
    parser.add_argument("--dxc", default=None,
                        help="path to dxc for the report's dxc_version metadata (default: auto-detect)")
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
    parser.add_argument("--target", default=None,
                        help="target id recorded in the report (default: provider version)")
    parser.add_argument("--stable-power", action="store_true",
                        help="request SetStablePowerState(TRUE) in ffx_oracle (needs Windows Developer Mode; warns if unavailable)")
    parser.add_argument("--warmup-frames", type=int, default=0,
                        help="unmeasured warmup dispatches per oracle case (default 0)")
    parser.add_argument("--git-sha", default=None,
                        help="git SHA recorded in the report (default: $GITHUB_SHA or git rev-parse --short HEAD)")
    parser.add_argument("--release-tag", default=None,
                        help="release tag recorded in the report (default: $GITHUB_REF_NAME when it is a tag)")
    parser.add_argument("--suite", choices=SUITE_CHOICES, default="legacy",
                        help="case suite to run (default: legacy)")
    parser.add_argument("--clips-dir", default=None,
                        help="directory containing clip0..clip3 for the real suite "
                             "(default: $FSR411_CLIPS_DIR or downloads/vega_fast_v3_clips)")
    parser.add_argument("--flip-pkg", default=None,
                        help="directory containing flip_evaluator.py for the real suite")
    parser.add_argument("--baseline", default=None,
                        help="baseline verify JSON for the no-regression gate (per-case metric envelope)")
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
    clips_dir = (
        Path(args.clips_dir)
        if args.clips_dir
        else Path(os.environ["FSR411_CLIPS_DIR"])
        if os.environ.get("FSR411_CLIPS_DIR")
        else PUBLIC_ROOT.parent / DEFAULT_CLIPS_REL
    )
    selected_cases = suite_cases(args.suite, clips_dir, runner=bool(runner))
    has_real = any(name.startswith("real_") for name, *_ in selected_cases)
    flip_mod = load_flip_evaluator(args.flip_pkg) if has_real else None
    clips_ok = clips_dir.is_dir()

    lock_path = (
        Path(args.lock_file)
        if args.lock_file
        else PUBLIC_ROOT / "autoresearch" / ".gpu.lock"
    )

    cases: list[dict[str, Any]] = []
    timings: list[dict[str, Any]] = []
    adapter = ""
    pci_id = ""
    driver_version = ""
    provider_version = ""
    provider_version_id: int | None = None
    ref_version: str | None = None
    vram_mb = 0
    uma = False
    stable_power_active = False
    warmup_frames = max(0, int(args.warmup_frames))
    env_info = collect_environment(
        args.dxc, " ".join(runner) if runner else None, args.warp
    )

    try:
        with FileLock(lock_path):
            if args.cases:
                wanted = [s.strip() for s in args.cases.split(",") if s.strip()]
                known = {c[0] for c in selected_cases}
                unknown = [w for w in wanted if w not in known]
                if unknown:
                    print(f"[fatal] unknown --cases: {', '.join(unknown)}", file=sys.stderr)
                    return 2
                selected_cases = [c for c in selected_cases if c[0] in set(wanted)]
            for name, render, output, frames, extra in selected_cases:
                is_real = name.startswith("real_")
                if is_real and not clips_ok:
                    run = {"exit_code": -1, "data": None, "error": "clips dir not found"}
                    cases.append(summarize_case(name, render, output, frames, extra, run,
                                                tier=args.tier))
                    continue
                if is_real and flip_mod is None:
                    run = {"exit_code": -1, "data": None,
                           "error": "flip_evaluator not available"}
                    cases.append(summarize_case(name, render, output, frames, extra, run,
                                                tier=args.tier))
                    continue
                flip_means: list[float] | None = None
                flip_p99s: list[float] | None = None
                flip_error: str | None = None
                if is_real:
                    tmpdir = tempfile.mkdtemp(prefix="fsr4_flip_")
                    try:
                        dump_arg = _runner_path(tmpdir) if runner else tmpdir
                        run = run_oracle(
                            oracle, dll, render, output, frames,
                            list(extra) + ["--dump-dir", dump_arg], ref,
                            args.adapter, report_diff=args.tier != "exact", runner=runner,
                            warp=args.warp, stable_power=args.stable_power,
                            warmup=warmup_frames,
                        )
                        if run.get("data") is not None:
                            ow, oh = (int(v) for v in output.split("x"))
                            means: list[float] = []
                            p99s: list[float] = []
                            try:
                                for fi in range(frames):
                                    primary_p = Path(tmpdir) / f"primary_f{fi:02d}.bin"
                                    ref_p = Path(tmpdir) / f"ref_f{fi:02d}.bin"
                                    if not primary_p.is_file() or not ref_p.is_file():
                                        raise FileNotFoundError("dumped frame missing")
                                    test_rgb = decode_r11g11b10(primary_p.read_bytes(), ow, oh)
                                    ref_rgb = decode_r11g11b10(ref_p.read_bytes(), ow, oh)
                                    err_map, mean_err, _params = flip_mod.evaluate(
                                        ref_rgb, test_rgb, "HDR",
                                        applyMagma=False,
                                    )
                                    means.append(float(mean_err))
                                    p99s.append(float(np.percentile(err_map, 99)))
                                flip_means, flip_p99s = means, p99s
                            except Exception as exc:
                                flip_error = f"HDR-FLIP evaluation failed: {exc}"
                    finally:
                        shutil.rmtree(tmpdir, ignore_errors=True)
                else:
                    run = run_oracle(oracle, dll, render, output, frames, extra, ref,
                                     args.adapter, report_diff=args.tier != "exact", runner=runner,
                                     warp=args.warp, stable_power=args.stable_power,
                                     warmup=warmup_frames)
                case = summarize_case(
                    name, render, output, frames, extra, run, tier=args.tier,
                    flip_means=flip_means, flip_p99s=flip_p99s, flip_error=flip_error,
                )
                cases.append(case)
                data = run.get("data")
                if isinstance(data, dict):
                    if not adapter and data.get("adapter"):
                        adapter = str(data["adapter"])
                    if not pci_id and data.get("pci_id"):
                        pci_id = str(data["pci_id"])
                    if not driver_version and data.get("driver_version"):
                        driver_version = str(data["driver_version"])
                    if not provider_version and data.get("provider_version"):
                        provider_version = str(data["provider_version"])
                    if provider_version_id is None and data.get("provider_version_id") is not None:
                        provider_version_id = int(data["provider_version_id"])
                    if data.get("vram_mb") is not None:
                        vram_mb = max(vram_mb, int(data.get("vram_mb") or 0))
                    if data.get("uma"):
                        uma = True
                    if data.get("stable_power_active"):
                        stable_power_active = True
                    if data.get("warmup_frames") is not None:
                        warmup_frames = int(data["warmup_frames"])
                    ref_info = data.get("ref")
                    if ref is not None and ref_version is None and isinstance(ref_info, dict):
                        if ref_info.get("provider_version"):
                            ref_version = str(ref_info["provider_version"])

            if not args.skip_timings:
                for name, render, output, frames in TIMING_LEGS:
                    run = run_oracle(
                        oracle, dll, render, output, frames, ["--stages"], ref, args.adapter,
                        report_diff=args.tier != "exact", runner=runner, warp=args.warp,
                        stable_power=args.stable_power, warmup=warmup_frames,
                    )
                    timings.append(summarize_timing(name, render, output, frames, run))
                    data = run.get("data")
                    if isinstance(data, dict):
                        if not adapter and data.get("adapter"):
                            adapter = str(data["adapter"])
                        if not pci_id and data.get("pci_id"):
                            pci_id = str(data["pci_id"])
                        if not driver_version and data.get("driver_version"):
                            driver_version = str(data["driver_version"])
                        if not provider_version and data.get("provider_version"):
                            provider_version = str(data["provider_version"])
                        if provider_version_id is None and data.get("provider_version_id") is not None:
                            provider_version_id = int(data["provider_version_id"])
    except TimeoutError as exc:
        print(f"[fatal] {exc}", file=sys.stderr)
        return 2

    if args.stable_power and not stable_power_active:
        print(
            "[warn] --stable-power requested but unavailable (Developer Mode off?); "
            "clocks unlocked, expect higher variance",
            file=sys.stderr,
        )

    baseline_cases: dict[str, Any] = {}
    if args.baseline:
        try:
            base_doc = json.loads(Path(args.baseline).read_text(encoding="utf8"))
            for bc in base_doc.get("cases", []):
                if isinstance(bc, dict) and bc.get("name"):
                    baseline_cases[str(bc["name"])] = bc
        except Exception as exc:
            print(f"[fatal] baseline JSON unreadable: {exc}", file=sys.stderr)
            return 2
    if baseline_cases:
        for c in cases:
            bc = baseline_cases.get(c["name"])
            if bc is None:
                c["regression_passed"] = True
                c["regression_error"] = None
                c["passed"] = bool(c.get("sanity_passed"))
            else:
                ok, rerr = regression_check(c, bc)
                c["regression_passed"] = ok
                c["regression_error"] = rerr
                c["passed"] = bool(c.get("sanity_passed")) and ok
        target_ok = all(bool(c.get("target_passed")) for c in cases)
        regression_ok = all(bool(c.get("regression_passed")) for c in cases)
        matrix_ok = all(c["passed"] for c in cases) and len(cases) == len(selected_cases)
        timings_ok = all(t["passed"] for t in timings)
        all_passed = matrix_ok and timings_ok
    else:
        target_ok = all(bool(c.get("target_passed")) for c in cases)
        regression_ok = None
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
        pci_id=pci_id,
        driver_version=driver_version,
    )
    if args.tier == "approximate":
        print()
        print("NOTE: approximate targets additionally require visual side-by-side / "
              "real-scene verification (P4) in PRs.")
    print()
    print(f"matrix: {sum(1 for c in cases if c['passed'])}/{len(cases)} passed")
    print(f"target (absolute bar): {sum(1 for c in cases if c.get('target_passed'))}/{len(cases)} passed")
    if regression_ok is not None:
        print(f"no-regression vs baseline: {sum(1 for c in cases if c.get('regression_passed'))}/{len(cases)} passed")
    if timings:
        print(f"timings: {sum(1 for t in timings if t['passed'])}/{len(timings)} passed")
    print(f"overall: {'PASS' if all_passed else 'FAIL'}")

    if args.json_out:
        # measured_frames = total frames actually measured (readback) across the
        # correctness cases; warmup_frames = per-case unmeasured warmup count.
        measured_frames = sum(len(c.get("fnv") or []) for c in cases)
        git_sha = args.git_sha if args.git_sha is not None else _default_git_sha()
        release_tag = (
            args.release_tag if args.release_tag is not None else _default_release_tag()
        )
        report = {
            "report_schema_version": REPORT_SCHEMA_VERSION,
            "schema": SCHEMA,
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_sha": git_sha,
            "release_tag": release_tag,
            "target_id": args.target or provider_version or "",
            "adapter": adapter,
            "pci_id": pci_id,
            "driver_version": driver_version,
            "vram_mb": vram_mb,
            "uma": uma,
            "stable_power_active": stable_power_active,
            "warmup_frames": warmup_frames,
            "measured_frames": measured_frames,
            "suite_hash": compute_suite_hash(cases),
            "environment": env_info,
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
            "suite": args.suite,
            "tier": args.tier,
            "all_passed": all_passed,
            "matrix_passed": matrix_ok,
            "timings_passed": timings_ok,
            "target_passed": target_ok,
            "regression_passed": regression_ok,
            "baseline": Path(args.baseline).name if args.baseline else None,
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
