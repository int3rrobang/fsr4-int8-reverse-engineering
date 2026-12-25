#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Validate a verify_dll.py JSON report (`fsr4_gpu_verify_v1`) for PR submission.

Checks:
  1. Schema & required top-level fields (`fsr4_gpu_verify_v1`).
  2. All 14 canonical matrix cases present and passing (`all_passed == True`).
  3. Privacy hygiene: no absolute local paths (Windows drive letters, `/home/`, `/Users/`).
  4. Optional `--target <name>`: verifies `report["tier"]` matches the target's
     declared `accuracy_tier` in `target.json` (or builtin target metadata).
  5. Optional `--baseline <generic_report.json>`: computes 1080p_q and 720p_q
     speedups and enforces the >=5% speedup policy for `approximate` targets.
  6. Optional `--markdown`: prints a clean PR-ready Markdown summary table.

Exit codes: 0 = valid; 1 = validation failure; 2 = usage / I/O error.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
PROVIDER_DIR = HERE.parent.parent
SHADERS_DIR = PROVIDER_DIR / "shaders"

EXPECTED_SCHEMA = "fsr4_gpu_verify_v1"
VALID_TIERS = ("exact", "inexact", "approximate")
TIER_STRICTNESS = {"exact": 0, "inexact": 1, "approximate": 2}
EXPECTED_CASES = (
    "std_1080_q",
    "up_1080",
    "std_720_q",
    "up_720",
    "std_1055_q",
    "std_1080_naa",
    "std_2160_q",
    "drs_1080",
    "ae_1080",
    "cs_nonlin",
    "cs_srgb",
    "cs_pq",
    "std_1080_rcas",
    "temporal_mv_1080",
)

LEAK_PATTERNS = (
    re.compile(r"[A-Za-z]:\\"),
    re.compile(r"/home/[^/\s\"']+"),
    re.compile(r"/Users/[^/\s\"']+"),
)

BUILTIN_TIERS = {
    "generic": "exact",
    "vega-fix": "exact",
    "vega-fp16": "approximate",
}


def resolve_target_tier(target_name: str, targets_root: Path = SHADERS_DIR / "targets") -> str:
    if target_name in BUILTIN_TIERS:
        return BUILTIN_TIERS[target_name]
    if targets_root.is_dir():
        for cfg in sorted(targets_root.glob("*/target.json")):
            data = json.loads(cfg.read_text(encoding="utf8"))
            names = {data.get("name")} | set(data.get("aliases", []))
            if target_name in names:
                tier = data.get("accuracy_tier", "exact")
                if tier not in VALID_TIERS:
                    raise ValueError(f"target {target_name!r} has invalid accuracy_tier {tier!r}")
                return tier
    raise ValueError(f"unknown target {target_name!r}")


def _find_leaks(obj: Any, path: str = "$") -> list[str]:
    leaks: list[str] = []
    if isinstance(obj, str):
        for pat in LEAK_PATTERNS:
            if pat.search(obj):
                leaks.append(f"local path pattern in {path}: {obj!r}")
                break
    elif isinstance(obj, dict):
        for k, v in obj.items():
            leaks.extend(_find_leaks(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            leaks.extend(_find_leaks(v, f"{path}[{i}]"))
    return leaks


def compute_speedups(report: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    cand_t = report.get("timings") or {}
    base_t = baseline.get("timings") or {}
    for leg in ("1080p_q", "720p_q"):
        c_ms = (cand_t.get(leg) or {}).get("total_ms")
        b_ms = (base_t.get(leg) or {}).get("total_ms")
        if isinstance(c_ms, (int, float)) and isinstance(b_ms, (int, float)) and c_ms > 0 and b_ms > 0:
            out[leg] = ((b_ms - c_ms) / b_ms) * 100.0
    return out


def validate_report(
    report: dict[str, Any],
    *,
    expected_tier: str | None = None,
    baseline: dict[str, Any] | None = None,
    allow_partial_cases: bool = False,
) -> tuple[bool, list[str], dict[str, float]]:
    errors: list[str] = []
    if not isinstance(report, dict):
        return False, ["report root must be a JSON object"], {}

    if report.get("schema") != EXPECTED_SCHEMA:
        errors.append(f"unexpected schema: {report.get('schema')!r} (want {EXPECTED_SCHEMA!r})")

    tier = report.get("tier")
    if tier not in VALID_TIERS:
        errors.append(f"invalid tier: {tier!r} (want one of {VALID_TIERS})")

    if expected_tier is not None and tier in VALID_TIERS:
        # A stricter report (e.g. exact) satisfies a looser target, never vice versa.
        if TIER_STRICTNESS[tier] > TIER_STRICTNESS[expected_tier]:
            errors.append(
                f"report tier {tier!r} is looser than target accuracy_tier {expected_tier!r}"
            )

    if not report.get("adapter"):
        errors.append("missing or empty 'adapter' field")

    if not report.get("all_passed"):
        errors.append("report 'all_passed' is not true")
    if not report.get("matrix_passed"):
        errors.append("report 'matrix_passed' is not true")

    cases = report.get("cases")
    if not isinstance(cases, list) or not cases:
        errors.append("report 'cases' must be a non-empty list")
    else:
        seen = {c.get("name") for c in cases if isinstance(c, dict)}
        if not allow_partial_cases:
            missing = [c for c in EXPECTED_CASES if c not in seen]
            if missing:
                errors.append(f"missing required matrix cases: {', '.join(missing)}")
        failed = [c.get("name", "<unnamed>") for c in cases if not isinstance(c, dict) or not c.get("passed")]
        if failed:
            errors.append(f"failing matrix cases: {', '.join(failed)}")
        if tier in ("inexact", "approximate") and report.get("ref") is None:
            errors.append(f"{tier} tier report must include a reference DLL (--ref)")

    errors.extend(_find_leaks(report))

    speedups: dict[str, float] = {}
    if baseline is not None:
        speedups = compute_speedups(report, baseline)
        if tier == "approximate":
            if not speedups:
                errors.append("approximate tier requires timing legs in both report and --baseline")
            elif max(speedups.values()) < 5.0:
                best = max(speedups.values())
                errors.append(
                    f"approximate tier requires >= 5.0% speedup over baseline (best observed: {best:.2f}%)"
                )

    return len(errors) == 0, errors, speedups


def format_markdown(report: dict[str, Any], speedups: dict[str, float] | None = None) -> str:
    adapter = report.get("adapter") or "(unknown)"
    tier = report.get("tier") or "(unknown)"
    provider = (report.get("provider") or {}).get("dll") or "(unknown)"
    ref_dll = (report.get("ref") or {}).get("dll") if report.get("ref") else "none"
    cases = report.get("cases") or []
    passed = sum(1 for c in cases if isinstance(c, dict) and c.get("passed"))
    summary = report.get("summary") or {}
    timings = report.get("timings") or {}
    env = report.get("environment") or {}
    pci_id = report.get("pci_id") or env.get("pci_id") or "—"
    driver_version = report.get("driver_version") or env.get("driver_version") or "—"
    os_name = env.get("os") or "—"
    runtime = env.get("runtime")
    os_runtime = f"{os_name} ({runtime})" if runtime and runtime != "native" else os_name
    dxc_version = env.get("dxc_version") or "—"

    def _fmt(val: Any, suffix: str = "", digits: int = 2) -> str:
        if isinstance(val, (int, float)):
            return f"{val:.{digits}f}{suffix}"
        return "—"

    t1080 = (timings.get("1080p_q") or {}).get("total_ms")
    t720 = (timings.get("720p_q") or {}).get("total_ms")
    s1080 = f" ({speedups['1080p_q']:+.1f}%)" if speedups and "1080p_q" in speedups else ""
    s720 = f" ({speedups['720p_q']:+.1f}%)" if speedups and "720p_q" in speedups else ""

    lines = [
        "| Field | Value |",
        "| --- | --- |",
        f"| Adapter | `{adapter}` |",
        f"| PCI ID | `{pci_id}` |",
        f"| Driver | `{driver_version}` |",
        f"| OS / Runtime | `{os_runtime}` |",
        f"| DXC | `{dxc_version}` |",
        f"| Provider / Ref | `{provider}` vs `{ref_dll}` |",
        f"| Accuracy Tier | `{tier}` |",
        f"| Matrix | **{passed}/{len(cases)} PASS** |",
        f"| Min PSNR / Max Abs Diff | {_fmt(summary.get('min_psnr_db'), ' dB')} / {_fmt(summary.get('max_abs_diff'), '', 4)} |",
        f"| 1080p Quality | {_fmt(t1080, ' ms', 3)}{s1080} |",
        f"| 720p Quality | {_fmt(t720, ' ms', 3)}{s720} |",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report", type=Path, help="Path to verify_dll.py JSON report")
    ap.add_argument("--target", default=None, help="Target name to cross-check accuracy_tier against")
    ap.add_argument("--baseline", type=Path, default=None, help="Optional baseline report for speedup check")
    ap.add_argument("--allow-partial-cases", action="store_true", help="Allow subset of 14 matrix cases")
    ap.add_argument("--markdown", action="store_true", help="Print PR-ready Markdown summary table")
    args = ap.parse_args(argv)

    try:
        report = json.loads(args.report.read_text(encoding="utf8"))
    except Exception as exc:  # noqa: BLE001
        print(f"[fatal] cannot read report: {exc}", file=sys.stderr)
        return 2

    baseline = None
    if args.baseline:
        try:
            baseline = json.loads(args.baseline.read_text(encoding="utf8"))
        except Exception as exc:  # noqa: BLE001
            print(f"[fatal] cannot read baseline: {exc}", file=sys.stderr)
            return 2

    expected_tier = None
    if args.target:
        try:
            expected_tier = resolve_target_tier(args.target)
        except Exception as exc:  # noqa: BLE001
            print(f"[fatal] {exc}", file=sys.stderr)
            return 2

    ok, errors, speedups = validate_report(
        report,
        expected_tier=expected_tier,
        baseline=baseline,
        allow_partial_cases=args.allow_partial_cases,
    )
    if not ok:
        print(f"REPORT VALIDATION FAILED ({args.report.name}):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    if args.markdown:
        print(format_markdown(report, speedups))
    else:
        print(f"REPORT VALID ({args.report.name}): tier={report.get('tier')} adapter={report.get('adapter')}")
        for leg, pct in speedups.items():
            print(f"  speedup {leg}: {pct:+.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
