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

_EVAL_DIR = Path(__file__).resolve().parent
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

import metrics as eval_metrics  # noqa: E402

GRADE_ORDER: tuple[str, ...] = ("S", "A", "B+", "B", "C", "D")
GRADE_RANK: dict[str, int] = {g: i for i, g in enumerate(GRADE_ORDER)}


@dataclass(frozen=True)
class AxisRule:
    name: str
    direction: str  # "min" (observed >= thr) | "max" (observed <= thr) | "bool"
    thresholds: dict[str, float | bool]  # grade -> threshold for grades S..C


# Single source of truth matching `docs/QUALITY_RUBRIC.md` Table 1 (Rubric v2).
# `cvvdp_jod_min` is the preferred perceptual-video anchor (legacy `fvvdp_jod_min`
# is still accepted and mapped with a warning). Tail/attribution axes are
# provisional-when-missing: they never silently inflate a grade.
AXIS_RULES: tuple[AxisRule, ...] = (
    AxisRule("exact", "bool", {"S": True}),
    AxisRule("legacy_passed", "min", {"S": 14, "A": 13, "B+": 12, "B": 12}),
    AxisRule("motion_hf_ratio", "min", {"S": 0.995, "A": 0.95, "B+": 0.95, "B": 0.92, "C": 0.75}),
    AxisRule("idle_shim", "max", {"S": 0.00025, "A": 0.00035, "B+": 0.00040, "B": 0.00075, "C": 0.00150}),
    AxisRule("real_flip_max", "max", {"S": 0.001, "A": 0.06, "B+": 0.16, "B": 0.22, "C": 0.30}),
    AxisRule("real_flip_p99_max", "max", {"S": 0.02, "A": 0.25, "B+": 0.60, "B": 0.75, "C": 1.00}),
    AxisRule("cvvdp_jod_min", "min", {"S": 9.99, "A": 9.70, "B+": 9.10, "B": 8.80, "C": 8.00}),
    AxisRule("pu21_bias_abs_max", "max", {"S": 0.05, "A": 0.50, "B+": 1.40, "B": 2.10, "C": 4.00}),
    AxisRule("t_mae_ratio", "max", {"S": 1.005, "A": 1.10, "B+": 1.15, "B": 1.35, "C": 2.00}),
    AxisRule("disocc_flip_max", "max", {"S": 0.001, "A": 0.10, "B+": 0.20, "B": 0.30, "C": 0.50}),
    AxisRule("depth_edge_flip_max", "max", {"S": 0.01, "A": 0.10, "B+": 0.16, "B": 0.30, "C": 0.55}),
    AxisRule("highlight_flip_max", "max", {"S": 0.01, "A": 0.08, "B+": 0.12, "B": 0.20, "C": 0.35}),
)

# Table 1B (fine-tuned weight PRs) safety floors and regression tolerances.
WEIGHT_DELTA_DEFAULTS: dict[str, float] = {
    "flip_tolerance": 0.015,
    "jod_tolerance": 0.25,
    "pu21_tolerance": 0.25,
}
# (axis_name, direction, abs_limit, rel_delta_vs_stock)
WEIGHT_DELTA_SAFETY_FLOORS: tuple[tuple[str, str, float, float], ...] = (
    ("motion_hf_ratio", "min", 0.92, 0.05),
    ("plaster_idle_shim", "max", 0.00075, 0.00010),
    ("t_mae_ratio", "max", 1.35, 0.10),
    ("pu21_bias_abs_max", "max", 2.10, 0.30),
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


def _prepare_grade_values(metrics: dict[str, Any]) -> tuple[dict[str, Any], list[str], str | None]:
    """Resolve legacy aliases and typed probes into canonical Table 1 axis values."""
    values: dict[str, Any] = {}
    warnings: list[str] = []
    vdp_backend: str | None = metrics.get("vdp_backend")
    if metrics.get("cvvdp_jod_min") is not None:
        values["cvvdp_jod_min"] = metrics["cvvdp_jod_min"]
        vdp_backend = "cvvdp"
        if metrics.get("fvvdp_jod_min") is not None:
            warnings.append(
                "both cvvdp_jod_min and legacy fvvdp_jod_min supplied; using cvvdp_jod_min"
            )
    elif metrics.get("fvvdp_jod_min") is not None:
        values["cvvdp_jod_min"] = metrics["fvvdp_jod_min"]
        vdp_backend = "fvvdp_legacy"
        warnings.append(
            "fvvdp_jod_min is legacy/uncalibrated (vdp_backend != cvvdp); "
            "cvvdp JOD cutoffs are to be re-anchored on stock Vega 8 runs"
        )
    if metrics.get("disocc_flip_max") is not None:
        values["disocc_flip_max"] = metrics["disocc_flip_max"]
        if metrics.get("real0_flip_di") is not None:
            warnings.append(
                "real0_flip_di is deprecated in favor of disocc_flip_max; using disocc_flip_max"
            )
    elif metrics.get("real0_flip_di") is not None:
        values["disocc_flip_max"] = metrics["real0_flip_di"]
        warnings.append("real0_flip_di is a deprecated alias; mapped to disocc_flip_max")
    idle_val = None
    idle_key: str | None = None
    if metrics.get("plaster_idle_shim") is not None:
        idle_val = metrics["plaster_idle_shim"]
        idle_key = "plaster_idle_shim"
    elif metrics.get("idle_shim") is not None:
        idle_val = metrics["idle_shim"]
        idle_key = "idle_shim"
    idle_src = metrics.get("idle_shim_source")
    if idle_val is not None:
        if idle_src is not None and str(idle_src) != "plaster":
            warnings.append(
                f"idle_shim_source={idle_src!r} is incompatible with the Table 1 plaster "
                "probe; idle_shim axis excluded from grading"
            )
        else:
            if idle_key == "idle_shim" and idle_src is None:
                warnings.append(
                    "legacy idle_shim supplied without idle_shim_source; "
                    "assuming canonical plaster probe"
                )
            values["idle_shim"] = idle_val
    for rule in AXIS_RULES:
        if rule.name in ("cvvdp_jod_min", "disocc_flip_max", "idle_shim"):
            continue
        if metrics.get(rule.name) is not None:
            values[rule.name] = metrics[rule.name]
    return values, warnings, vdp_backend


def grade_metrics(metrics: dict[str, Any], telemetry: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute the objective floor grade (Rubric v2 Table 1) from a metric dict.

    Supported keys in `metrics`:
      Hard gates (any failure forces grade "D"):
        - `badexp` (int, default 0; must be 0)
        - `nan_inf` (int, default 0; must be 0)
        - `removed` (bool, default False; must be False)
      Graded axes (omit or set None if unmeasured -> grade becomes provisional):
        - `exact` (bool)
        - `legacy_passed` (int, out of 14)
        - `motion_hf_ratio` (float, candidate hf_mean / ref_fp32 hf_mean)
        - `plaster_idle_shim` (canonical) or `idle_shim` (legacy key, times
          `idle_shim_source`; non-`"plaster"` sources are excluded + warned)
        - `real_flip_max` (float, worst-clip HDR-FLIP mean vs fp32-exact)
        - `real_flip_p99_max` (float, worst-clip P99 FLIP tail vs fp32-exact)
        - `cvvdp_jod_min` (float, worst-clip ColorVideoVDP JOD vs fp32-exact;
          legacy alias `fvvdp_jod_min` mapped with a warning)
        - `pu21_bias_abs_max` (float, worst-clip `|pu21_bias_mean|`)
        - `t_mae_ratio` (float, mean warped t_mae / ref_fp32 t_mae)
        - `disocc_flip_max` (float, worst-clip disocclusion FLIP vs fp32-exact;
          legacy alias `real0_flip_di` mapped with a warning)
        - `depth_edge_flip_max`, `highlight_flip_max` (attribution buckets)
      Optional metadata carried into the summary:
        - `gpu_ms` (float), `wall_ms` (float)
    """
    values, warnings, vdp_backend = _prepare_grade_values(metrics)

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
        val = values.get(rule.name)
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
                    val = values[rule.name]
                    if not _passes_threshold(val, rule.direction, rule.thresholds[next_grade]):
                        limiting_axes.append({
                            "axis": rule.name,
                            "observed": val,
                            "required_for": next_grade,
                            "requirement": _format_req(rule, next_grade),
                        })

    # A grade is provisional if any axis that has a threshold at `overall` was unmeasured.
    provisional_missing = [
        rule.name
        for rule in AXIS_RULES
        if rule.name in missing_axes and overall in rule.thresholds
    ]
    provisional = bool(provisional_missing) and not hard_failures

    parts = [overall + (" (provisional)" if provisional else "")]
    if values.get("cvvdp_jod_min") is not None:
        tag = "JOD" if vdp_backend == "cvvdp" else "JOD(legacy)"
        parts.append(f"{float(values['cvvdp_jod_min']):.2f} {tag}")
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
        "rubric_version": "v2",
        "grade": overall,
        "provisional": provisional,
        "provisional_missing_axes": provisional_missing,
        "missing_axes": missing_axes,
        "hard_failures": hard_failures,
        "axis_grades": axis_grades,
        "limiting_axes": limiting_axes,
        "vdp_backend": vdp_backend,
        "warnings": warnings,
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
    real_p99s: list[float] = []
    disoccs: list[float] = []
    depth_edges: list[float] = []
    highlights: list[float] = []
    pu21_biases: list[float] = []
    jods: list[float] = []
    cvjods: list[float] = []
    t_maes: list[float] = []

    def _num_list(vals: Any) -> list[float]:
        if isinstance(vals, (int, float)):
            return [float(vals)]
        return [float(x) for x in (vals or []) if isinstance(x, (int, float))]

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
            gm = c.get("gt_metrics") if isinstance(c.get("gt_metrics"), dict) else None
            # Table 1 is `vs fp32-exact` (the top-level case metrics). Native
            # GT (`gt_metrics`) is only a fallback for GT-only reports
            # (`--primary-dumps` / `--compare-gt` without `--ref`); never mix
            # per-field vs-GT metrics into a case that already has vs-ref data.
            has_vs_ref = bool(
                _num_list(c.get("flip_mean"))
                or _num_list(c.get("pu21_bias_mean"))
                or isinstance(c.get("cvvdp_jod"), (int, float))
                or isinstance(c.get("fvvdp_jod"), (int, float))
            )
            src = c if has_vs_ref else (gm if gm is not None else c)

            fm = _num_list(src.get("flip_mean"))
            if fm:
                real_flips.append(max(fm))
            p99s = _num_list(src.get("flip_p99"))
            if p99s:
                real_p99s.append(max(p99s))
            dis = _num_list(src.get("flip_disocc"))
            if dis:
                disoccs.append(max(dis))
                if name == "real_0":
                    out["real0_flip_di"] = max(dis)
            des = _num_list(src.get("flip_depth_edge"))
            if des:
                depth_edges.append(max(des))
            his = _num_list(src.get("flip_highlight"))
            if his:
                highlights.append(max(his))
            bias_vals = _num_list(src.get("pu21_bias_mean"))
            if bias_vals:
                pu21_biases.append(abs(sum(bias_vals) / len(bias_vals)))
            cvj = src.get("cvvdp_jod")
            if isinstance(cvj, (int, float)):
                cvjods.append(float(cvj))
            jod = src.get("fvvdp_jod")
            if isinstance(jod, (int, float)):
                jods.append(float(jod))
            # `t_mae_ratio` compares candidate-vs-GT warped temporal residual
            # against `fp32-exact`-vs-GT (`ref_t_mae`, e.g. 0.02465). Never
            # mix top-level vs-ref `t_mae` with a vs-GT denominator: prefer
            # `gt_metrics.t_mae` whenever present, and only fall back to
            # top-level `c["t_mae"]` on legacy/GT-only reports without vs-ref.
            tm_src = (
                gm if (gm is not None and _num_list(gm.get("t_mae")))
                else (None if has_vs_ref else c)
            )
            tm = _num_list(tm_src.get("t_mae")) if tm_src is not None else []
            if tm:
                t_maes.append(sum(tm) / len(tm))

    if cases:
        out["exact"] = all_exact
    if legacy_seen:
        out["legacy_passed"] = legacy_passed
    if real_flips:
        out["real_flip_max"] = max(real_flips)
    if real_p99s:
        out["real_flip_p99_max"] = max(real_p99s)
    if disoccs:
        out["disocc_flip_max"] = max(disoccs)
    if depth_edges:
        out["depth_edge_flip_max"] = max(depth_edges)
    if highlights:
        out["highlight_flip_max"] = max(highlights)
    if pu21_biases:
        out["pu21_bias_abs_max"] = max(pu21_biases)
    if jods:
        out["fvvdp_jod_min"] = min(jods)
    if cvjods:
        out["cvvdp_jod_min"] = min(cvjods)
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
    gt_p99s: list[float] = []
    alt_p99: list[float] = []
    t_mae_p99: list[float] = []
    disoccs: list[float] = []
    depth_edges: list[float] = []
    highlights: list[float] = []
    pu21_biases: list[float] = []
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
        if m.get("vs_gt_flip_p99") is not None:
            gt_p99s.append(float(m["vs_gt_flip_p99"]))
        for gt_key, ref_key, bucket in (
            ("vs_gt_flip_disocc", "vs_ref_flip_disocc", disoccs),
            ("vs_gt_flip_depth_edge", "vs_ref_flip_depth_edge", depth_edges),
            ("vs_gt_flip_highlight", "vs_ref_flip_highlight", highlights),
        ):
            val = m.get(gt_key)
            if val is None:
                val = m.get(ref_key)
            if isinstance(val, (int, float)):
                bucket.append(float(val))
        bias_abs = m.get("pu21_bias_abs_vs_gt")
        if bias_abs is None:
            bias_abs = m.get("pu21_bias_abs_vs_ref")
        if isinstance(bias_abs, (int, float)):
            pu21_biases.append(float(bias_abs))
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
    if gt_p99s:
        out["ood_gt_flip_p99_max"] = max(gt_p99s)
    if alt_p99:
        out["ood_alt_strobe_p99_max"] = max(alt_p99)
    if t_mae_p99:
        out["ood_t_mae_p99_max"] = max(t_mae_p99)
    if disoccs:
        out["ood_flip_disocc_max"] = max(disoccs)
    if depth_edges:
        out["ood_depth_edge_flip_max"] = max(depth_edges)
    if highlights:
        out["ood_highlight_flip_max"] = max(highlights)
    if pu21_biases:
        out["ood_pu21_bias_abs_max"] = max(pu21_biases)
    return out


def extract_from_real_content_report(report: dict[str, Any], leg: str) -> dict[str, Any]:
    """Extract telemetry-only real-content outlier metrics for `leg` (never graded)."""
    cases = report.get("cases") or {}
    found = False
    flip_means: list[float] = []
    flip_p99s: list[float] = []
    dt_p99s: list[float] = []
    alt_p99s: list[float] = []
    disoccs: list[float] = []
    depth_edges: list[float] = []
    highlights: list[float] = []
    pu21_biases: list[float] = []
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
        for key, bucket in (
            ("vs_ref_flip_disocc", disoccs),
            ("vs_ref_flip_depth_edge", depth_edges),
            ("vs_ref_flip_highlight", highlights),
            ("pu21_bias_abs_vs_ref", pu21_biases),
        ):
            val = m.get(key)
            if isinstance(val, (int, float)):
                bucket.append(float(val))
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
    if disoccs:
        out["real_content_flip_disocc_max"] = max(disoccs)
    if depth_edges:
        out["real_content_depth_edge_flip_max"] = max(depth_edges)
    if highlights:
        out["real_content_highlight_flip_max"] = max(highlights)
    if pu21_biases:
        out["real_content_pu21_bias_abs_max"] = max(pu21_biases)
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


_TABLE1_KEYS = (
    "exact", "legacy_passed", "real_flip_max", "real_flip_p99_max",
    "cvvdp_jod_min", "fvvdp_jod_min", "disocc_flip_max", "real0_flip_di",
    "depth_edge_flip_max", "highlight_flip_max",
)


def _table1_eval_of(d: dict[str, Any]) -> tuple[str | None, dict[str, str] | None]:
    explicit = d.get("table1_grade")
    if isinstance(explicit, str) and explicit in GRADE_RANK:
        return explicit, None
    if any(k in d for k in _TABLE1_KEYS):
        res = grade_metrics(d)
        return res.get("grade"), res.get("axis_grades")
    return None, None


def _effective_safety_limit(
    direction: str, abs_limit: float, stock_val: float | None, rel_delta: float,
) -> float:
    """Piecewise non-regression cap vs `stock` for Table 1B safety floors.

    When `stock` clears the absolute Tier-B floor, the candidate must clear
    both the absolute floor and a bounded regression from `stock`. When
    `stock` itself sits on a C/D architecture that fails the absolute floor,
    the floor tracks `stock ± rel_delta` so weight PRs are judged on
    non-regression rather than an impossible architectural cap.
    """
    if stock_val is None:
        return abs_limit
    if direction == "max":
        return (
            stock_val + rel_delta
            if stock_val > abs_limit
            else min(abs_limit, stock_val + rel_delta)
        )
    return (
        stock_val - rel_delta
        if stock_val < abs_limit
        else max(abs_limit, stock_val - rel_delta)
    )


def _safety_observed(d: dict[str, Any], name: str) -> float | None:
    if name == "plaster_idle_shim":
        if d.get("plaster_idle_shim") is not None:
            return float(d["plaster_idle_shim"])
        if d.get("idle_shim") is not None:
            src = d.get("idle_shim_source")
            if src is not None and str(src) != "plaster":
                return None
            return float(d["idle_shim"])
        return None
    v = d.get(name)
    return float(v) if isinstance(v, (int, float)) else None


def _paired_values(d: dict[str, Any], keys: tuple[str, ...]) -> list[float] | None:
    for k in keys:
        vals = d.get(k)
        if isinstance(vals, (list, tuple)) and vals:
            out = [float(v) for v in vals if isinstance(v, (int, float))]
            if out:
                return out
    return None


def _delta_gate_status(
    summary: dict[str, Any], tolerance: float, higher_is_better: bool,
) -> tuple[str, str]:
    worst = summary["worst_delta"]
    worst_ok = worst >= -tolerance if higher_is_better else worst <= tolerance
    if not worst_ok:
        return (
            "failed",
            f"worst-clip delta {worst:+.4f} exceeds tolerance "
            f"{'-' if higher_is_better else '+'}{tolerance:g}",
        )
    if summary["verdict"] == "improved":
        return "passed", "paired 95% CI excludes 0 in the improvement direction"
    if higher_is_better:
        if summary["ci95_low"] >= -tolerance:
            return (
                "non_inferior",
                "paired 95% CI lower bound lies within the non-inferiority margin",
            )
        return (
            "failed",
            f"paired 95% CI lower bound {summary['ci95_low']:+.4f} below -{tolerance:g}",
        )
    if summary["ci95_high"] <= tolerance:
        return (
            "non_inferior",
            "paired 95% CI upper bound lies within the non-inferiority margin",
        )
    return (
        "failed",
        f"paired 95% CI upper bound {summary['ci95_high']:+.4f} above {tolerance:g}",
    )


def grade_weight_delta(
    cand: dict[str, Any],
    stock: dict[str, Any],
    *,
    flip_tolerance: float = WEIGHT_DELTA_DEFAULTS["flip_tolerance"],
    jod_tolerance: float = WEIGHT_DELTA_DEFAULTS["jod_tolerance"],
    pu21_tolerance: float = WEIGHT_DELTA_DEFAULTS["pu21_tolerance"],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Table 1B paired-delta grading for fine-tuned weight PRs vs `stock`.

    Primary gate axes are per-clip lists paired between candidate and stock:
      - `flip_gt`: per-clip HDR-FLIP mean vs native GT (lower is better).
      - `cvvdp_gt` (alias `jod_gt`): per-clip ColorVideoVDP JOD vs GT (higher).
      - `pu21_gt`: per-clip PU21 PSNR vs GT (higher).
    Each axis requires a paired bootstrap 95% CI that shows improvement or
    non-inferiority AND a worst-clip regression cap (`flip_tolerance`,
    `jod_tolerance`, `pu21_tolerance`).

    Safety floors (hard): `badexp == 0`, `nan_inf == 0`, `removed is False`,
    plus `motion_hf_ratio >= 0.92`, `plaster_idle_shim <= 0.00075`,
    `t_mae_ratio <= 1.35`, `pu21_bias_abs_max <= 2.10`; plus a Table 1 grade
    non-regression guardrail.
    """
    blockers: list[str] = []
    warnings: list[str] = []
    limiting_axes: list[dict[str, Any]] = []

    primary: dict[str, dict[str, Any]] = {}
    primary_specs = (
        ("flip_gt", ("flip_gt",), False, flip_tolerance),
        ("cvvdp_gt", ("cvvdp_gt", "jod_gt"), True, jod_tolerance),
        ("pu21_gt", ("pu21_gt",), True, pu21_tolerance),
    )
    primary_failures: list[str] = []
    primary_inconclusive: list[str] = []
    for axis, keys, higher, tol in primary_specs:
        cvals = _paired_values(cand, keys)
        bvals = _paired_values(stock, keys)
        if cvals is None or bvals is None:
            warnings.append(f"primary paired metric {axis} not supplied")
            continue
        if len(cvals) != len(bvals):
            primary_failures.append(
                f"{axis}: paired sample length mismatch ({len(cvals)} != {len(bvals)})"
            )
            continue
        summary = eval_metrics.paired_bootstrap_delta(
            cvals, bvals,
            higher_is_better=higher, n_boot=n_boot, seed=seed,
        )
        status, reason = _delta_gate_status(summary, tol, higher)
        entry = dict(summary)
        entry.update({"tolerance": tol, "status": status, "reason": reason})
        primary[axis] = entry
        if status == "failed":
            primary_failures.append(f"{axis}: {reason}")
        elif status == "inconclusive":
            primary_inconclusive.append(f"{axis}: {reason}")

    # Safety floors.
    safety: dict[str, dict[str, Any]] = {}
    safety_failures: list[str] = []
    for key in ("badexp", "nan_inf"):
        val = int(cand.get(key, 0) or 0)
        ok = val == 0
        safety[key] = {"observed": val, "requirement": "== 0", "passed": ok}
        if not ok:
            safety_failures.append(f"{key}={val} > 0")
    removed = bool(cand.get("removed", False))
    safety["removed"] = {"observed": removed, "requirement": "== False", "passed": not removed}
    if removed:
        safety_failures.append("removed=True")
    safety_missing: list[str] = []
    for name, direction, abs_limit, rel_delta in WEIGHT_DELTA_SAFETY_FLOORS:
        val = _safety_observed(cand, name)
        stock_val = _safety_observed(stock, name)
        eff_limit = _effective_safety_limit(direction, abs_limit, stock_val, rel_delta)
        req = f"{direction} {eff_limit:g}"
        if stock_val is not None:
            sign = "-" if direction == "min" else "+"
            req += f" (abs {abs_limit:g}, stock {stock_val:g} {sign} {rel_delta:g})"
        if val is None:
            safety[name] = {
                "observed": None,
                "stock": stock_val,
                "abs_limit": abs_limit,
                "effective_limit": eff_limit,
                "requirement": req,
                "passed": None,
            }
            safety_missing.append(name)
            warnings.append(f"safety floor {name} not supplied; verdict cannot be PASS")
            continue
        ok = val >= eff_limit if direction == "min" else val <= eff_limit
        safety[name] = {
            "observed": val,
            "stock": stock_val,
            "abs_limit": abs_limit,
            "effective_limit": eff_limit,
            "requirement": req,
            "passed": ok,
        }
        if not ok:
            safety_failures.append(f"{name}={val:g} violates {req}")

    # Table 1 non-regression guardrail (including within-D axis check).
    cand_grade, cand_axes = _table1_eval_of(cand)
    stock_grade, stock_axes = _table1_eval_of(stock)
    table1_failures: list[str] = []
    axis_regressions: list[dict[str, Any]] = []
    table1: dict[str, Any] = {
        "candidate_grade": cand_grade,
        "stock_grade": stock_grade,
        "passed": None,
    }
    if cand_grade is not None and stock_grade is not None:
        grade_ok = GRADE_RANK[cand_grade] <= GRADE_RANK[stock_grade]
        if not grade_ok:
            table1_failures.append(
                f"Table 1 grade drops from stock {stock_grade} to candidate {cand_grade}"
            )
        if cand_grade == "D" and stock_grade == "D" and cand_axes and stock_axes:
            for ax in sorted(set(cand_axes) & set(stock_axes)):
                sg = stock_axes[ax]
                cg = cand_axes[ax]
                drop = GRADE_RANK[cg] - GRADE_RANK[sg]
                if drop <= 0:
                    continue
                severe = (
                    (cg == "D" and sg != "D")
                    or (GRADE_RANK[sg] <= GRADE_RANK["B"] and GRADE_RANK[cg] >= GRADE_RANK["C"])
                    or drop >= 2
                )
                axis_regressions.append({
                    "axis": ax,
                    "stock": sg,
                    "candidate": cg,
                    "severe": severe,
                })
                if severe:
                    table1_failures.append(
                        f"Table 1 within-D axis regression: {ax} {sg} -> {cg}"
                    )
                else:
                    warnings.append(f"Table 1 within-D axis slip: {ax} {sg} -> {cg}")
            if axis_regressions:
                table1["axis_regressions"] = axis_regressions
        table1["passed"] = grade_ok and not table1_failures
    else:
        warnings.append("Table 1 grade guardrail unavailable (supply Table 1 axes or table1_grade)")

    hard_fail = bool(primary_failures or safety_failures or table1_failures)
    soft_issue = bool(
        primary_inconclusive or safety_missing or (table1["passed"] is None)
        or (not primary and not primary_failures)
    )
    if hard_fail:
        verdict = "FAIL"
    elif soft_issue:
        verdict = "CONDITIONAL"
    else:
        verdict = "PASS"

    blockers.extend(primary_failures)
    blockers.extend(primary_inconclusive)
    blockers.extend(safety_failures)
    blockers.extend(table1_failures)
    for name in safety_missing:
        blockers.append(f"safety floor {name} not supplied")
    if table1["passed"] is None:
        blockers.append("Table 1 grade guardrail unavailable")
    if not primary and not primary_failures:
        blockers.append("no primary vs-GT paired metrics supplied")

    for axis, entry in primary.items():
        if entry["status"] in ("failed", "inconclusive"):
            limiting_axes.append({
                "axis": axis,
                "status": entry["status"],
                "detail": entry["reason"],
                "mean_delta": entry["mean_delta"],
                "worst_delta": entry["worst_delta"],
                "ci95": [entry["ci95_low"], entry["ci95_high"]],
            })
    for reason in safety_failures:
        limiting_axes.append({"axis": "safety_floor", "status": "failed", "detail": reason})
    for reason in table1_failures:
        limiting_axes.append({"axis": "table1_grade", "status": "failed", "detail": reason})

    worst_clip_delta = {
        axis: entry["worst_delta"] for axis, entry in primary.items()
    }

    parts = [f"Table 1B weight-delta: {verdict}"]
    for axis, entry in primary.items():
        parts.append(
            f"{axis} {entry['mean_delta']:+.4f} "
            f"[{entry['ci95_low']:+.4f}, {entry['ci95_high']:+.4f}] "
            f"worst {entry['worst_delta']:+.4f} ({entry['status']})"
        )
    if hard_fail:
        parts.append("blocked by " + "; ".join(blockers))
    summary_str = " · ".join(parts)

    return {
        "schema": "fsr4_weight_delta_grade_v1",
        "rubric_version": "v2",
        "verdict": verdict,
        "primary": primary,
        "worst_clip_delta": worst_clip_delta,
        "safety": safety,
        "safety_failures": safety_failures,
        "table1": table1,
        "limiting_axes": limiting_axes,
        "blockers": blockers,
        "warnings": warnings,
        "tolerances": {
            "flip_gt": flip_tolerance,
            "cvvdp_gt": jod_tolerance,
            "pu21_gt": pu21_tolerance,
        },
        "n_boot": n_boot,
        "seed": seed,
        "summary": summary_str,
    }


def extract_weight_delta_metrics(
    report: dict[str, Any], leg: str, *, skip_up: bool = True,
) -> dict[str, Any]:
    """Extract Table 1B candidate/stock metric dict from an OOD/real-content report leg.

    By default `skip_up=True` skips `ultra_perf_*` cases because Ultra Performance
    uses the un-trained stock carrier (`t18_up`) and adds byte-identical ties that
    dilute paired bootstrap deltas. `motion_hf_ratio` is read only from an explicit
    `motion_hf_ratio` field (never averaged from static `hf_ratio_vs_ref`), and
    `pu21_bias_abs_max` uses `pu21_bias_abs_vs_ref` (Table 1 vs-ref bias, not vs-GT).
    """
    cases = report.get("cases") or {}
    found = False
    flip_gt: list[float] = []
    jod_gt: list[float] = []
    pu21_gt: list[float] = []
    hf_ratios: list[float] = []
    t_maes: list[float] = []
    idles: list[float] = []
    biases: list[float] = []
    badexp = 0
    nan_inf = 0
    removed = False
    for cname, case in cases.items():
        if not isinstance(case, dict):
            continue
        if skip_up and str(cname).startswith("ultra_perf"):
            continue
        legs = case.get("legs") or {}
        m = legs.get(leg)
        if not isinstance(m, dict):
            continue
        found = True
        flip_v = m.get("vs_gt_flip_mean")
        if flip_v is None:
            flip_v = m.get("vs_ref_flip_mean")
        if isinstance(flip_v, (int, float)):
            flip_gt.append(float(flip_v))
        for key in ("cvvdp_jod_vs_gt", "vs_gt_cvvdp_jod", "cvvdp_jod",
                    "cvvdp_jod_vs_ref", "vs_ref_cvvdp_jod"):
            if isinstance(m.get(key), (int, float)):
                jod_gt.append(float(m[key]))
                break
        if isinstance(m.get("pu21_psnr_vs_gt_db"), (int, float)):
            pu21_gt.append(float(m["pu21_psnr_vs_gt_db"]))
        badexp += int(m.get("badexp") or 0)
        nan_inf += int(m.get("nan_inf") or 0)
        if m.get("removed"):
            removed = True
        if isinstance(m.get("motion_hf_ratio"), (int, float)):
            hf_ratios.append(float(m["motion_hf_ratio"]))
        if isinstance(m.get("t_mae_ratio"), (int, float)):
            t_maes.append(float(m["t_mae_ratio"]))
        if isinstance(m.get("plaster_idle_shim"), (int, float)):
            idles.append(float(m["plaster_idle_shim"]))
        if isinstance(m.get("pu21_bias_abs_vs_ref"), (int, float)):
            biases.append(float(m["pu21_bias_abs_vs_ref"]))
    if not found:
        raise KeyError(f"Weight-delta leg {leg!r} not found (have cases: {sorted(cases)})")
    out: dict[str, Any] = {
        "badexp": badexp,
        "nan_inf": nan_inf,
        "removed": removed,
    }
    if flip_gt:
        out["flip_gt"] = flip_gt
    if jod_gt:
        out["cvvdp_gt"] = jod_gt
    if pu21_gt:
        out["pu21_gt"] = pu21_gt
    if hf_ratios:
        out["motion_hf_ratio"] = sum(hf_ratios) / len(hf_ratios)
    if t_maes:
        out["t_mae_ratio"] = sum(t_maes) / len(t_maes)
    if idles:
        out["plaster_idle_shim"] = max(idles)
        out["idle_shim_source"] = "plaster"
    if biases:
        out["pu21_bias_abs_max"] = max(biases)
    return out


def extract_weight_delta_from_verify_report(
    report: dict[str, Any], ref_t_mae: float | None = None,
) -> dict[str, Any]:
    """Extract Table 1B metrics (primary vs-GT lists + Table 1 axes) from a `verify_dll.py` report."""
    out = extract_from_verify_report(report, ref_t_mae=ref_t_mae)
    flip_gt: list[float] = []
    jod_gt: list[float] = []
    pu21_gt: list[float] = []
    for c in (report.get("cases") or []):
        if not isinstance(c, dict) or not str(c.get("name", "")).startswith("real_"):
            continue
        gm = c.get("gt_metrics") if isinstance(c.get("gt_metrics"), dict) else None
        if gm is None:
            continue
        fl = [float(x) for x in (gm.get("flip_mean") or []) if isinstance(x, (int, float))]
        if fl:
            flip_gt.append(sum(fl) / len(fl))
        ps = [float(x) for x in (gm.get("pu21_psnr_db") or []) if isinstance(x, (int, float))]
        if ps:
            pu21_gt.append(sum(ps) / len(ps))
        cj = gm.get("cvvdp_jod")
        if isinstance(cj, (int, float)):
            jod_gt.append(float(cj))
    if flip_gt:
        out["flip_gt"] = flip_gt
    if jod_gt:
        out["cvvdp_gt"] = jod_gt
    if pu21_gt:
        out["pu21_gt"] = pu21_gt
    return out


def _load_weight_delta_inputs(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    if args.weight_delta_json is not None:
        doc = json.loads(args.weight_delta_json.read_text(encoding="utf-8"))
        cand = doc.get("candidate", doc.get("cand"))
        stock = doc.get("stock")
        if not isinstance(cand, dict) or not isinstance(stock, dict):
            raise SystemExit(
                "--weight-delta-json requires {'candidate'|'cand': {...}, 'stock': {...}}"
            )
        return cand, stock
    if args.cand_json is None or args.stock_json is None:
        raise SystemExit(
            "--weight-delta requires --weight-delta-json or both --cand-json and --stock-json"
        )

    def _load(path: Path, leg: str | None) -> dict[str, Any]:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(doc.get("cases"), list):
            return extract_weight_delta_from_verify_report(doc, ref_t_mae=args.ref_t_mae)
        if leg is not None and isinstance(doc.get("cases"), dict):
            return extract_weight_delta_metrics(doc, leg)
        if isinstance(doc.get("cases"), dict):
            raise SystemExit(f"{path.name} looks like a report; pass its leg selector")
        if isinstance(doc.get("metrics"), dict):
            return doc["metrics"]
        return doc

    return _load(args.cand_json, args.cand_leg), _load(args.stock_json, args.stock_leg)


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
    ap.add_argument("--plaster-idle-shim", type=float, default=None,
                    help="Canonical plaster-probe idle shimmer")
    ap.add_argument("--idle-shim-source", type=str, default=None,
                    help="Probe source for idle_shim ('plaster' is the Table 1 probe)")
    ap.add_argument("--real-flip-max", type=float, default=None)
    ap.add_argument("--real-flip-p99-max", type=float, default=None)
    ap.add_argument("--cvvdp-jod-min", type=float, default=None,
                    help="Worst-clip ColorVideoVDP JOD vs fp32-exact (preferred anchor)")
    ap.add_argument("--fvvdp-jod-min", type=float, default=None,
                    help="Legacy worst-clip FovVideoVDP JOD (tagged legacy/uncalibrated)")
    ap.add_argument("--pu21-bias-abs-max", type=float, default=None)
    ap.add_argument("--t-mae-ratio", type=float, default=None)
    ap.add_argument("--disocc-flip-max", type=float, default=None)
    ap.add_argument("--real0-flip-di", type=float, default=None,
                    help="Deprecated alias mapped to --disocc-flip-max")
    ap.add_argument("--depth-edge-flip-max", type=float, default=None)
    ap.add_argument("--highlight-flip-max", type=float, default=None)
    ap.add_argument("--gpu-ms", type=float, default=None)
    ap.add_argument("--wall-ms", type=float, default=None)
    ap.add_argument("--weight-delta", action="store_true",
                    help="Grade a fine-tuned weight PR vs stock using Table 1B paired-delta gates")
    ap.add_argument("--weight-delta-json", type=Path, default=None,
                    help="JSON containing {'candidate'|'cand': {...}, 'stock': {...}} metric dicts")
    ap.add_argument("--cand-json", type=Path, default=None,
                    help="Candidate metric dict or report JSON (with --cand-leg)")
    ap.add_argument("--stock-json", type=Path, default=None,
                    help="Stock metric dict or report JSON (with --stock-leg)")
    ap.add_argument("--cand-leg", type=str, default=None)
    ap.add_argument("--stock-leg", type=str, default=None)
    ap.add_argument("--flip-tolerance", type=float, default=WEIGHT_DELTA_DEFAULTS["flip_tolerance"])
    ap.add_argument("--jod-tolerance", type=float, default=WEIGHT_DELTA_DEFAULTS["jod_tolerance"])
    ap.add_argument("--pu21-tolerance", type=float, default=WEIGHT_DELTA_DEFAULTS["pu21_tolerance"])
    ap.add_argument("--json-out", type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.weight_delta:
        cand, stock = _load_weight_delta_inputs(args)
        result = grade_weight_delta(
            cand, stock,
            flip_tolerance=args.flip_tolerance,
            jod_tolerance=args.jod_tolerance,
            pu21_tolerance=args.pu21_tolerance,
        )
        print(result["summary"])
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return 0 if result["verdict"] != "FAIL" else 1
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
        "plaster_idle_shim", "real_flip_max", "real_flip_p99_max",
        "cvvdp_jod_min", "fvvdp_jod_min", "pu21_bias_abs_max",
        "t_mae_ratio", "disocc_flip_max", "real0_flip_di",
        "depth_edge_flip_max", "highlight_flip_max",
        "idle_shim_source", "gpu_ms", "wall_ms",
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
