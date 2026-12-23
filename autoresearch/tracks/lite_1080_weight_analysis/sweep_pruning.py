#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Sweep hidden-channel pruning configs through eval.py (correctness-only PSNR).

For each (keep_p1, keep_p2, keep_p3) config:
  1. generate a pruned t18 fixture in --fixtures-dir (via gen_t18_pruned.py),
  2. write a temp chain template (same shaders, LITE_HIDDEN per pass),
  3. run eval.py --correctness-only against the exact baseline,
  4. record PSNR / mismatch for each requested fixture.

Usage:
  python sweep_pruning.py --fixtures-dir <dir> --dxc <dxc.exe> \
      --configs 32,64,64 24,64,64 24,48,48 ... [--fixtures real synth_seed42]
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


def _set_defines(tpl: dict, keep: tuple[int, int, int]) -> dict:
    kp = {"lite_pass1": keep[0], "lite_pass2": keep[1], "lite_pass3": keep[2]}
    for p in tpl["passes"]:
        if p["name"] in kp:
            p["defines"] = [d for d in p["defines"] if not d.startswith("LITE_HIDDEN=")] + [f"LITE_HIDDEN={kp[p['name']]}"]
    tpl["name"] = f"wa_p1{keep[0]}_p2{keep[1]}_p3{keep[2]}"
    return tpl


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixtures-dir", type=Path, required=True)
    ap.add_argument("--dxc", required=True)
    ap.add_argument("--configs", nargs="+", required=True, help="keep_p1,keep_p2,keep_p3 tuples")
    ap.add_argument("--fixtures", nargs="+", default=["real", "synth_seed42"])
    ap.add_argument("--out", type=Path, default=HERE / "sweep_results.json")
    args = ap.parse_args()

    fixtures_dir = args.fixtures_dir.resolve()
    base_t18 = fixtures_dir / "t18_lite_std.bin"
    our_tpl = json.loads(OUR_TPL.read_text(encoding="utf8"))
    results = []
    tmp = Path(tempfile.mkdtemp(prefix="wa_sweep_"))
    for cfg in args.configs:
        keep = tuple(int(x) for x in cfg.split(","))
        assert len(keep) == 3
        if keep == (32, 64, 64):
            fixture_name = "t18_lite_std.bin"
        else:
            fixture_name = f"t18_lite_std_p1{keep[0]}_p2{keep[1]}_p3{keep[2]}.bin"
            gen = subprocess.run(
                [sys.executable, str(GEN), "--t18", str(base_t18),
                 "--out", str(fixtures_dir / fixture_name),
                 "--keep-p1", str(keep[0]), "--keep-p2", str(keep[1]), "--keep-p3", str(keep[2])],
                capture_output=True, text=True, check=True,
            )
            del gen
        tpl = _set_defines(json.loads(json.dumps(our_tpl)), keep)
        tpl["t18_fixture"] = fixture_name
        tpl_path = tmp / f"chain_p1{keep[0]}_p2{keep[1]}_p3{keep[2]}.json"
        tpl_path.write_text(json.dumps(tpl, indent=2), encoding="utf8")
        entry = {"keep": list(keep), "fixture_bin": fixture_name, "fixtures": {}}
        for fx in args.fixtures:
            cmd = [
                sys.executable, str(EVAL),
                "--baseline", str(BASE_TPL), "--candidate", str(tpl_path),
                "--fixtures-dir", str(fixtures_dir), "--fixture", fx,
                "--dxc", args.dxc, "--vega-fix", "--track", "APPROX_FAST",
                "--min-psnr-db", "40.0", "--correctness-only",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            try:
                out = json.loads(proc.stdout.strip().splitlines()[-1])
            except Exception:
                entry["fixtures"][fx] = {"error": proc.stdout[-500:] + proc.stderr[-500:]}
                continue
            cb = out.get("chain_bench", {})
            corr = cb.get("correctness", {})
            entry["fixtures"][fx] = {
                "verdict": out.get("verdict"),
                "psnr_db": corr.get("psnr_db"),
                "mismatch_bytes": corr.get("mismatch_bytes"),
                "max_abs_i8": corr.get("max_abs_i8"),
                "mae_i8": corr.get("mae_i8"),
                "error": out.get("error"),
            }
        results.append(entry)
        print(json.dumps(entry), flush=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
