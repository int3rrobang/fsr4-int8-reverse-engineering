#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""GPU-validate hidden-channel pruning configs through eval.py (never chain_bench directly).

For each keep tuple (p1,p2,p3):
  1. generate the rdrop-pruned t18 fixture in --fixtures-dir,
  2. write a temp chain template (LITE_HIDDEN per pass + t18_fixture),
  3. eval.py --correctness-only on real + synth_seed42,
  4. eval.py clock-locked paired A/B timing on real (--record).

Usage:
  python gpu_eval.py --fixtures-dir <dir> --dxc <dxc.exe> \
      --configs 32,56,52 32,60,52 ... [--correctness-only] [--note-prefix wa]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUTORESEARCH = HERE.parent.parent
EVAL = AUTORESEARCH / "eval.py"
GEN = HERE / "gen_t18_pruned.py"
BASE_TPL = AUTORESEARCH / "tracks" / "lite_1080_exact" / "chain.template.json"
OUR_TPL = HERE / "chain.template.json"


def _set_defines(tpl: dict, keep: tuple[int, int, int], fixture_name: str) -> dict:
    kp = {"lite_pass1": keep[0], "lite_pass2": keep[1], "lite_pass3": keep[2]}
    for p in tpl["passes"]:
        if p["name"] in kp:
            p["defines"] = [d for d in p["defines"] if not d.startswith("LITE_HIDDEN=")] + [f"LITE_HIDDEN={kp[p['name']]}"]
    tpl["name"] = f"wa_rdrop_p1{keep[0]}_p2{keep[1]}_p3{keep[2]}"
    tpl["t18_fixture"] = fixture_name
    return tpl


def _run_eval(tpl_path: Path, fixtures_dir: Path, fixture: str, dxc: str, timing: bool, note: str) -> dict:
    cmd = [
        sys.executable, str(EVAL),
        "--baseline", str(BASE_TPL), "--candidate", str(tpl_path),
        "--fixtures-dir", str(fixtures_dir), "--fixture", fixture,
        "--dxc", dxc, "--vega-fix", "--track", "APPROX_FAST", "--min-psnr-db", "40.0",
    ]
    if timing:
        cmd += ["--stable-power", "--warmup", "10", "--iters", "20", "--pairs", "5", "--record", "--note", note]
    else:
        cmd += ["--correctness-only"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return {"verdict": "BUILD_FAIL", "error": (proc.stdout + proc.stderr)[-1000:]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixtures-dir", type=Path, required=True)
    ap.add_argument("--dxc", required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--correctness-only", action="store_true")
    ap.add_argument("--force-timing", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "gpu_results.json")
    args = ap.parse_args()

    fixtures_dir = args.fixtures_dir.resolve()
    base_t18 = fixtures_dir / "t18_lite_std.bin"
    our_tpl = json.loads(OUR_TPL.read_text(encoding="utf8"))
    tmp = Path(tempfile.mkdtemp(prefix="wa_gpu_"))
    results = []
    for cfg in args.configs:
        keep = tuple(int(x) for x in cfg.split(","))
        if keep == (32, 64, 64):
            fixture_name = "t18_lite_std.bin"
        else:
            fixture_name = f"t18_lite_std_rdrop_p1{keep[0]}_p2{keep[1]}_p3{keep[2]}.bin"
            subprocess.run(
                [sys.executable, str(GEN), "--t18", str(base_t18),
                 "--out", str(fixtures_dir / fixture_name), "--strategy", "rdrop",
                 "--fixtures-dir", str(fixtures_dir),
                 "--keep-p1", str(keep[0]), "--keep-p2", str(keep[1]), "--keep-p3", str(keep[2])],
                capture_output=True, text=True, check=True,
            )
        tpl = _set_defines(json.loads(json.dumps(our_tpl)), keep, fixture_name)
        tpl_path = tmp / f"chain_p1{keep[0]}_p2{keep[1]}_p3{keep[2]}.json"
        tpl_path.write_text(json.dumps(tpl, indent=2), encoding="utf8")
        entry = {"keep": list(keep), "fixture_bin": fixture_name, "correctness": {}}
        passed = True
        for fx in ("real", "synth_seed42"):
            out = _run_eval(tpl_path, fixtures_dir, fx, args.dxc, timing=False, note="")
            cb = out.get("chain_bench", {})
            corr = cb.get("correctness", {})
            psnr = corr.get("psnr_db")
            entry["correctness"][fx] = {
                "verdict": out.get("verdict"),
                "psnr_db": psnr,
                "mismatch_bytes": corr.get("mismatch_bytes"),
                "max_abs_i8": corr.get("max_abs_i8"),
                "mae_i8": corr.get("mae_i8"),
                "error": out.get("error"),
            }
            if psnr is not None and psnr < 40.0:
                passed = False
        entry["passes_40db_both"] = passed
        if not args.correctness_only and (passed or args.force_timing):
            note = f"WA hidden-channel prune rdrop p1={keep[0]} p2={keep[1]} p3={keep[2]} (PSNR real {entry['correctness']['real']['psnr_db']}, synth {entry['correctness']['synth_seed42']['psnr_db']})"
            out = _run_eval(tpl_path, fixtures_dir, "real", args.dxc, timing=True, note=note)
            cb = out.get("chain_bench", {})
            entry["timing"] = {
                "verdict": out.get("verdict"),
                "a_median_us": cb.get("chain_a", {}).get("median_us"),
                "b_median_us": cb.get("chain_b", {}).get("median_us"),
                "speedup_pct": (cb.get("ab_summary") or {}).get("speedup_pct"),
                "paired_t": (cb.get("ab_summary") or {}).get("paired_t_stat"),
                "per_pass_b": {p["name"]: p["median_us"] for p in cb.get("chain_b", {}).get("per_pass", [])},
                "error": out.get("error"),
            }
        results.append(entry)
        print(json.dumps(entry), flush=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
