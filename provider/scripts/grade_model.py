#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Objective worst-axis floor grader for FSR 4.1.2 Lite targets & checkpoints.

Implements the Table 1 Fidelity Ladder defined in `docs/QUALITY_RUBRIC.md`.
A model earns a grade (S, A, B+, B, C, D) only if it clears EVERY measured
floor for that grade; weighted averages are intentionally avoided so high
static PSNR cannot hide motion blur or idle shimmer.

If an axis is not supplied, the grader does not penalize the missing axis, but
marks `provisional = True` and records `missing_axes` so incomplete reports
cannot silently claim a full grade.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


GRADE_ORDER: tuple[str, ...] = ("S", "A", "B+", "B", "C", "D")
GRADE_RANK: dict[str, int] = {g: i for i, g in enumerate(GRADE_ORDER)}


@dataclass(frozen=True)
class AxisRule:
    name: str
    direction: str  # "min" (observed >= thr) | "max" (observed <= thr) | "bool"
    thresholds: dict[str, float | bool]  # grade -> threshold for grades S..C


# Single source of truth matching `docs/QUALITY_RUBRIC.md` Table 1.
AXIS_RULES: tuple[AxisRule, ...] = (
    AxisRule("exact", "bool", {"S": True}),
    AxisRule("legacy_passed", "min", {"S": 14, "A": 13, "B+": 12, "B": 12}),
    AxisRule("motion_hf_ratio", "min", {"S": 0.995, "A": 0.95, "B+": 0.95, "B": 0.92, "C": 0.75}),
    AxisRule("idle_shim", "max", {"S": 0.00025, "A": 0.00035, "B+": 0.00040, "B": 0.00075, "C": 0.00150}),
    AxisRule("real_flip_max", "max", {"S": 0.001, "A": 0.06, "B+": 0.16, "B": 0.20, "C": 0.28}),
    AxisRule("fvvdp_jod_min", "min", {"S": 9.99, "A": 9.70, "B+": 9.10, "B": 8.80, "C": 8.00}),
    AxisRule("t_mae_ratio", "max", {"S": 1.005, "A": 1.10, "B+": 1.15, "B": 1.35, "C": 2.00}),
    AxisRule("real0_flip_di", "max", {"S": 0.001, "A": 0.08, "B+": 0.20, "B": 0.30, "C": 0.45}),
)


def _passes_threshold(value: Any, direction: str, threshold: float | bool) -> bool:
    if direction == "bool":
        return bool(value) is bool(threshold)
    v = float(value)
    t = float(threshold)
    if direction == "min":
        return v >= t
    if direction == "max":
        return v <= t
    raise ValueError(f"Unknown direction: {direction!r}")


def _axis_grade(rule: AxisRule, value: Any) -> str:
    """Return the highest grade cleared by `value` on `rule`."""
    for grade in GRADE_ORDER[:-1]:  # S, A, B+, B, C
        thr = rule.thresholds.get(grade)
        if thr is None:
            return grade
        if _passes_threshold(value, rule.direction, thr):
            return grade
    return "D"


def _format_req(rule: AxisRule, grade: str) -> str:
    thr = rule.thresholds[grade]
    if rule.direction == "bool":
        return f"== {thr}"
    op = ">=" if rule.direction == "min" else "<="
    return f"{op} {thr}"


def grade_metrics(metrics: dict[str, Any], telemetry: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute the objective floor grade and limiting axes from a metric dict.

    Supported keys in `metrics`:
      Hard gates (any failure forces grade "D"):
        - `badexp` (int, default 0; must be 0)
        - `nan_inf` (int, default 0; must be 0)
        - `removed` (bool, default False; must be False)
      Graded axes (omit or set None if unmeasured):
        - `exact` (bool)
        - `legacy_passed` (int, out of 14)
        - `motion_hf_ratio` (float, candidate hf_mean / ref_fp32 hf_mean)
        - `idle_shim` (float, static-camera Halton-jitter probe shimmer)
        - `real_flip_max` (float, worst-clip HDR-FLIP mean vs fp32-exact)
        - `fvvdp_jod_min` (float, worst-clip FovVideoVDP JOD vs fp32-exact)
        - `t_mae_ratio` (float, mean warped t_mae / ref_fp32 t_mae)
        - `real0_flip_di` (float, real_0 disocclusion-masked HDR-FLIP vs fp32-exact)
      Optional metadata carried into the summary:
        - `gpu_ms` (float)
        - `wall_ms` (float)
    """
    hard_failures: list[str] = []
    if int(metrics.get("badexp", 0) or 0) > 0:
        hard_failures.append(f"badexp={metrics['badexp']} > 0")
    if int(metrics.get("nan_inf", 0) or 0) > 0:
        hard_failures.append(f"nan_inf={metrics['nan_inf']} > 0")
    if bool(metrics.get("removed", False)):
        hard_failures.append("device_removed=True")

    axis_grades: dict[str, str] = {}
    missing_axes: list[str] = []

    for rule in AXIS_RULES:
        val = metrics.get(rule.name)
        if val is None:
            missing_axes.append(rule.name)
            continue
        axis_grades[rule.name] = _axis_grade(rule, val)

    if hard_failures:
        overall = "D"
    elif not axis_grades:
        overall = "D"
        hard_failures.append("no_metrics_provided")
    else:
        overall = max(axis_grades.values(), key=lambda g: GRADE_RANK[g])

    # Determine which axes prevented reaching the next higher grade.
    limiting_axes: list[dict[str, Any]] = []
    if hard_failures:
        for reason in hard_failures:
            limiting_axes.append({"axis": "hard_gate", "detail": reason})
    elif overall != "S":
        next_grade = GRADE_ORDER[GRADE_RANK[overall] - 1]
        for rule in AXIS_RULES:
            if rule.name not in axis_grades:
                continue
            if GRADE_RANK[axis_grades[rule.name]] >= GRADE_RANK[overall]:
                if next_grade in rule.thresholds:
                    val = metrics[rule.name]
                    if not _passes_threshold(val, rule.direction, rule.thresholds[next_grade]):
                        limiting_axes.append({
                            "axis": rule.name,
                            "observed": val,
                            "required_for": next_grade,
                            "requirement": _format_req(rule, next_grade),
                        })

    # A grade is provisional if any axis that has a threshold at `overall` was unmeasured
    # (except `exact`, which only gates S).
    provisional_missing = [
        rule.name
        for rule in AXIS_RULES
        if rule.name in missing_axes and overall in rule.thresholds
    ]
    provisional = bool(provisional_missing) and not hard_failures

    parts = [overall + (" (provisional)" if provisional else "")]
    if metrics.get("fvvdp_jod_min") is not None:
        parts.append(f"{float(metrics['fvvdp_jod_min']):.2f} JOD")
    ms = metrics.get("gpu_ms") if metrics.get("gpu_ms") is not None else metrics.get("wall_ms")
    ms_str = f" @ {float(ms):.2f} ms" if ms is not None else ""
    summary = " · ".join(parts) + ms_str
    if limiting_axes:
        def _fmt_obs(v: Any) -> str:
            if isinstance(v, float):
                return f"{v:.5g}"
            return str(v)

        lim_desc = ", ".join(
            f"{x['axis']}={_fmt_obs(x['observed'])} (need {x['requirement']} for {x['required_for']})"
            if "observed" in x else x["detail"]
            for x in limiting_axes
        )
        summary += f" [capped by {lim_desc}]"

    result = {
        "schema": "fsr4_quality_grade_v1",
        "grade": overall,
        "provisional": provisional,
        "provisional_missing_axes": provisional_missing,
        "missing_axes": missing_axes,
        "hard_failures": hard_failures,
        "axis_grades": axis_grades,
        "limiting_axes": limiting_axes,
        "gpu_ms": metrics.get("gpu_ms"),
        "wall_ms": metrics.get("wall_ms"),
        "summary": summary,
    }
    if telemetry:
        result["telemetry"] = dict(telemetry)
    return result


def extract_from_verify_report(report: dict[str, Any], ref_t_mae: float | None = None) -> dict[str, Any]:
    """Extract rubric inputs from a `verify_dll.py` JSON report."""
    out: dict[str, Any] = {"badexp": 0, "nan_inf": 0, "removed": False}
    cases = report.get("cases") or []
    legacy_names = {
        "std_1080_q", "up_1080", "std_720_q", "up_720", "std_1055_q",
        "std_1080_naa", "std_2160_q", "drs_1080", "ae_1080", "cs_nonlin",
        "cs_srgb", "cs_pq", "std_1080_rcas", "temporal_mv_1080",
    }

    legacy_seen = 0
    legacy_passed = 0
    all_exact = bool(cases)
    real_flips: list[float] = []
    jods: list[float] = []
    t_maes: list[float] = []

    for c in cases:
        if not isinstance(c, dict):
            continue
        name = str(c.get("name", ""))
        out["badexp"] += sum(int(x or 0) for x in (c.get("badexp") or []))
        if any(bool(x) for x in (c.get("removed") or [])):
            out["removed"] = True
        for rf in (c.get("ref_frames") or []):
            if isinstance(rf, dict):
                out["nan_inf"] += int(rf.get("nan_inf_count") or 0)
        if not bool(c.get("exact", False)):
            all_exact = False
        if name in legacy_names:
            legacy_seen += 1
            if bool(c.get("sanity_passed", c.get("passed", False))):
                legacy_passed += 1
        if name.startswith("real_"):
            fm = [float(x) for x in (c.get("flip_mean") or []) if x is not None]
            if fm:
                real_flips.append(max(fm))
            if name == "real_0":
                fdi = [float(x) for x in (c.get("flip_disocc") or []) if x is not None]
                if fdi:
                    out["real0_flip_di"] = max(fdi)
            jod = c.get("fvvdp_jod")
            if jod is not None:
                jods.append(float(jod))
            tm = [float(x) for x in (c.get("t_mae") or []) if x is not None]
            if tm:
                t_maes.append(sum(tm) / len(tm))

    if cases:
        out["exact"] = all_exact
    if legacy_seen:
        out["legacy_passed"] = legacy_passed
    if real_flips:
        out["real_flip_max"] = max(real_flips)
    if jods:
        out["fvvdp_jod_min"] = min(jods)
    if t_maes and ref_t_mae and ref_t_mae > 0.0:
        out["t_mae_ratio"] = (sum(t_maes) / len(t_maes)) / float(ref_t_mae)

    timings = report.get("timings")
    timing_items = list(timings.values()) if isinstance(timings, dict) else (timings or [])
    for t in timing_items:
        if isinstance(t, dict) and str(t.get("name", "")).endswith("1080p_q"):
            if t.get("total_ms") is not None:
                out["gpu_ms"] = float(t["total_ms"])
            elif t.get("median_total_ms") is not None:
                out["gpu_ms"] = float(t["median_total_ms"])
            break
    return out


def extract_from_motion_report(report: dict[str, Any], leg: str, ref_leg: str = "ref_fp32") -> dict[str, Any]:
    """Extract `motion_hf_ratio` from a synced panning `motion_metrics.json`."""
    legs = report.get("legs") or {}
    if leg not in legs:
        raise KeyError(f"Motion leg {leg!r} not found (have: {sorted(legs)})")
    if ref_leg not in legs:
        raise KeyError(f"Reference motion leg {ref_leg!r} not found (have: {sorted(legs)})")
    hf = float(legs[leg]["hf_mean"])
    ref_hf = float(legs[ref_leg]["hf_mean"])
    if ref_hf <= 0.0:
        raise ValueError(f"Invalid ref_hf={ref_hf}")
    return {"motion_hf_ratio": hf / ref_hf}


def _parse_ratio(case: dict[str, Any]) -> float | None:
    try:
        rw, rh = (float(v) for v in str(case["render"]).split("x"))
        ow, oh = (float(v) for v in str(case["output"]).split("x"))
    except (KeyError, ValueError):
        return None
    if rw <= 0.0 or rh <= 0.0:
        return None
    return ow / rw


def extract_from_ood_report(report: dict[str, Any], leg: str) -> dict[str, Any]:
    """Extract telemetry-only OOD outlier metrics for `leg` (never graded)."""
    cases = report.get("cases") or {}
    found = False
    out: dict[str, Any] = {}
    perf_p99: list[float] = []
    all_p99: list[float] = []
    alt_p99: list[float] = []
    t_mae_p99: list[float] = []
    for cname, case in cases.items():
        if not isinstance(case, dict):
            continue
        legs = case.get("legs") or {}
        if leg not in legs:
            continue
        found = True
        m = legs[leg]
        if not isinstance(m, dict):
            continue
        is_bistro = cname == "arm_bistro_perf" or case.get("name") == "arm_bistro_perf"
        if is_bistro:
            if m.get("vs_gt_flip_mean") is not None:
                out["bistro_gt_flip"] = float(m["vs_gt_flip_mean"])
            if m.get("vs_gt_flip_p99") is not None:
                out["bistro_gt_flip_p99"] = float(m["vs_gt_flip_p99"])
        if m.get("vs_ref_flip_p99") is not None:
            v = float(m["vs_ref_flip_p99"])
            all_p99.append(v)
            ratio = _parse_ratio(case)
            if ratio is not None and abs(ratio - 2.0) < 0.15:
                perf_p99.append(v)
        alt = m.get("alt_strobe_warped_p99")
        if alt is None:
            alt = m.get("alt_strobe_p99")
        if alt is not None:
            alt_p99.append(float(alt))
        if m.get("t_mae_p99") is not None:
            t_mae_p99.append(float(m["t_mae_p99"]))
    if not found:
        raise KeyError(f"OOD leg {leg!r} not found (have cases: {sorted(cases)})")
    if perf_p99:
        out["ood_perf_flip_p99"] = max(perf_p99)
    if all_p99:
        out["ood_flip_p99_max"] = max(all_p99)
    if alt_p99:
        out["ood_alt_strobe_p99_max"] = max(alt_p99)
    if t_mae_p99:
        out["ood_t_mae_p99_max"] = max(t_mae_p99)
    return out


def extract_from_real_content_report(report: dict[str, Any], leg: str) -> dict[str, Any]:
    """Extract telemetry-only real-content outlier metrics for `leg` (never graded)."""
    cases = report.get("cases") or {}
    found = False
    flip_means: list[float] = []
    flip_p99s: list[float] = []
    dt_p99s: list[float] = []
    alt_p99s: list[float] = []
    for _cname, case in cases.items():
        if not isinstance(case, dict):
            continue
        legs = case.get("legs") or {}
        if leg not in legs:
            continue
        found = True
        m = legs[leg]
        if not isinstance(m, dict):
            continue
        if m.get("vs_ref_flip_mean") is not None:
            flip_means.append(float(m["vs_ref_flip_mean"]))
        if m.get("vs_ref_flip_p99") is not None:
            flip_p99s.append(float(m["vs_ref_flip_p99"]))
        if m.get("d_temp_p99") is not None:
            dt_p99s.append(float(m["d_temp_p99"]))
        if m.get("alt_strobe_p99") is not None:
            alt_p99s.append(float(m["alt_strobe_p99"]))
    if not found:
        raise KeyError(f"Real-content leg {leg!r} not found (have cases: {sorted(cases)})")
    out: dict[str, Any] = {}
    if flip_means:
        out["real_content_flip_mean_max"] = max(flip_means)
    if flip_p99s:
        out["real_content_flip_p99_max"] = max(flip_p99s)
    if dt_p99s:
        out["real_content_dt_p99_max"] = max(dt_p99s)
    if alt_p99s:
        out["real_content_alt_strobe_p99_max"] = max(alt_p99s)
    return out


def extract_from_strobe_report(report: dict[str, Any], leg: str) -> dict[str, Any]:
    """Extract telemetry-only subpixel strobe metrics for `leg` (never graded)."""
    legs = report.get("legs") or {}
    if leg not in legs:
        raise KeyError(f"Strobe leg {leg!r} not found (have: {sorted(legs)})")
    leg_data = legs[leg] or {}
    modes = leg_data.get("modes") if isinstance(leg_data.get("modes"), dict) else leg_data
    static = modes.get("static") if isinstance(modes.get("static"), dict) else {}
    pan = modes.get("pan") if isinstance(modes.get("pan"), dict) else {}
    static_alt = static.get("worst_alt_p99")
    pan_alt = pan.get("worst_alt_p99")
    out: dict[str, Any] = {}
    if static_alt is not None:
        out["strobe_static_worst_alt_p99"] = float(static_alt)
    if pan_alt is not None:
        out["strobe_pan_worst_alt_p99"] = float(pan_alt)
    alts = [float(v) for v in (static_alt, pan_alt) if v is not None]
    if alts:
        out["strobe_worst_alt_p99"] = max(alts)
    hfs = [
        float(d["hard_gt_hf_ratio"])
        for d in (static, pan)
        if d.get("hard_gt_hf_ratio") is not None
    ]
    if hfs:
        out["strobe_hard_gt_hf_min"] = min(hfs)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Grade an FSR 4.1.2 Lite model under QUALITY_RUBRIC.md.")
    ap.add_argument("--verify-json", type=Path, default=None, help="verify_dll.py JSON report")
    ap.add_argument("--motion-json", type=Path, default=None, help="Synced panning motion_metrics.json")
    ap.add_argument("--motion-leg", type=str, default=None, help="Leg key inside --motion-json")
    ap.add_argument("--motion-ref-leg", type=str, default="ref_fp32")
    ap.add_argument("--ood-json", type=Path, default=None, help="eval_ood_matrix.py JSON report (telemetry-only)")
    ap.add_argument("--ood-leg", type=str, default=None, help="Leg key inside --ood-json")
    ap.add_argument("--real-content-json", type=Path, default=None, help="Real-content matrix eval JSON report (telemetry-only)")
    ap.add_argument("--real-content-leg", type=str, default=None, help="Leg key inside --real-content-json")
    ap.add_argument("--strobe-json", type=Path, default=None, help="subpixel_strobe_probe.py JSON report (telemetry-only)")
    ap.add_argument("--strobe-leg", type=str, default=None, help="Leg key inside --strobe-json")
    ap.add_argument("--ref-t-mae", type=float, default=None, help="Reference fp32-exact t_mae for ratio")
    ap.add_argument("--exact", action="store_true", default=None)
    ap.add_argument("--legacy-passed", type=int, default=None)
    ap.add_argument("--motion-hf-ratio", type=float, default=None)
    ap.add_argument("--idle-shim", type=float, default=None)
    ap.add_argument("--real-flip-max", type=float, default=None)
    ap.add_argument("--fvvdp-jod-min", type=float, default=None)
    ap.add_argument("--t-mae-ratio", type=float, default=None)
    ap.add_argument("--real0-flip-di", type=float, default=None)
    ap.add_argument("--gpu-ms", type=float, default=None)
    ap.add_argument("--wall-ms", type=float, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metrics: dict[str, Any] = {}
    if args.verify_json is not None:
        rep = json.loads(args.verify_json.read_text(encoding="utf-8"))
        metrics.update(extract_from_verify_report(rep, ref_t_mae=args.ref_t_mae))
    if args.motion_json is not None:
        if not args.motion_leg:
            raise SystemExit("--motion-json requires --motion-leg")
        mrep = json.loads(args.motion_json.read_text(encoding="utf-8"))
        metrics.update(extract_from_motion_report(mrep, args.motion_leg, args.motion_ref_leg))
    telemetry: dict[str, Any] = {}
    if args.ood_json is not None:
        if not args.ood_leg:
            raise SystemExit("--ood-json requires --ood-leg")
        orep = json.loads(args.ood_json.read_text(encoding="utf-8"))
        telemetry.update(extract_from_ood_report(orep, args.ood_leg))
    if args.real_content_json is not None:
        if not args.real_content_leg:
            raise SystemExit("--real-content-json requires --real-content-leg")
        rrep = json.loads(args.real_content_json.read_text(encoding="utf-8"))
        telemetry.update(extract_from_real_content_report(rrep, args.real_content_leg))
    if args.strobe_json is not None:
        if not args.strobe_leg:
            raise SystemExit("--strobe-json requires --strobe-leg")
        srep = json.loads(args.strobe_json.read_text(encoding="utf-8"))
        telemetry.update(extract_from_strobe_report(srep, args.strobe_leg))

    for key in (
        "exact", "legacy_passed", "motion_hf_ratio", "idle_shim",
        "real_flip_max", "fvvdp_jod_min", "t_mae_ratio", "real0_flip_di",
        "gpu_ms", "wall_ms",
    ):
        val = getattr(args, key)
        if val is not None:
            metrics[key] = val

    result = grade_metrics(metrics, telemetry=telemetry)
    print(result["summary"])
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
