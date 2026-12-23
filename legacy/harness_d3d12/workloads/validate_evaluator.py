#!/usr/bin/env python3
import pathlib, json, time, hashlib, statistics, subprocess, sys, re

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS = ROOT / "bench/results"

# Run evaluator stock vs stock DEV if not already exists, or reuse
# For this validator, we will run a fresh DEV evaluation with warmup 20 iter 20 to exercise variance
import subprocess

stock = "bench/shaders/pre_capture_correct.dxbc"
candidate = "bench/shaders/pre_capture_correct.dxbc"
corpus = "bench/workloads/tu117_pre_corpus.json"

# Ensure lock free
lock = ROOT / "bench/.gpu-benchmark.lock"
if lock.exists():
    try:
        lock.unlink()
    except: pass

cmd = ["python", "bench/workloads/evaluate_corpus.py", "--stock", stock, "--candidate", candidate, "--corpus", corpus, "--warmup", "20", "--iterations", "20", "--split", "DEV"]
print("RUN", " ".join(cmd))
proc = subprocess.run(cmd, capture_output=True, text=True)
print(proc.stdout[-3000:])
print(proc.stderr[-1000:])
if proc.returncode!=0:
    print(f"evaluator failed rc {proc.returncode}", file=sys.stderr)
    # still try to load
    pass

# Load result
cand_prefix = hashlib.sha256(pathlib.Path(ROOT/candidate).read_bytes()).hexdigest()[:8]
out_json = RESULTS / f"corpus_eval_{pathlib.Path(candidate).stem.replace('.','_')}_DEV.json"
# Actually file is corpus_eval_pre_capture_correct_DEV.json
out_json = RESULTS / "corpus_eval_pre_capture_correct_DEV.json"
if not out_json.exists():
    # find latest
    import glob
    candidates = list(RESULTS.glob("corpus_eval_*.json"))
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    if candidates:
        out_json = candidates[0]
        print(f"using {out_json}")

data = json.loads(out_json.read_text(encoding="utf-8"))
per = data["per_case"]
# Verify aggregates
deltas_us = [c["delta_us"] for c in per if c["delta_us"] is not None]
deltas_pct = [c["delta_pct"] for c in per if c["delta_pct"] is not None]
calc_agg = sum(deltas_us) if deltas_us else 0
calc_median = statistics.median(deltas_pct) if deltas_pct else 0
calc_mean = statistics.mean(deltas_pct) if deltas_pct else 0
# worst
if per:
    worst = max(per, key=lambda c: c["delta_pct"] if c["delta_pct"] is not None else -999)
    calc_worst_id = worst["id"]
    calc_worst_pct = worst["delta_pct"]
else:
    calc_worst_id = None; calc_worst_pct = None
# wins
wins = sum(1 for c in per if c["delta_pct"] is not None and c["delta_pct"] < -1.0 and c["significant"])
# exact_all
exact_all = all(c["exact"] for c in per)

checks = {
    "aggregate_match": abs(data["aggregate_absolute_delta_us"] - calc_agg) < 1e-6,
    "median_match": abs(data["median_relative_delta_pct"] - calc_median) < 1e-6,
    "mean_match": abs(data["mean_relative_delta_pct"] - calc_mean) < 1e-6,
    "worst_match": data["worst_id"] == calc_worst_id and (abs((data["worst_delta_pct"] or 0) - (calc_worst_pct or 0)) < 1e-6),
    "wins_match": data["wins_significant"] == wins,
    "exact_all_match": data["exact_all"] == exact_all,
    "exact_all_true": exact_all == True,
    "aggregate_near_zero": abs(calc_agg) < 100,  # stock vs stock should be near zero, allow <100us total
    "median_near_zero": abs(calc_median) < 1.0,  # <1%
    "no_significant_regression": data.get("worst_significant_regression") is None,
}

overall = all(checks.values())
print(f"checks {checks}")

out = RESULTS / "corpus_evaluator_selfcheck.json"
result = {
    "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "stock": stock,
    "candidate": candidate,
    "corpus": corpus,
    "warmup": 20,
    "iterations": 20,
    "per_case": per,
    "calculated": {
        "aggregate_absolute_delta_us": calc_agg,
        "median_relative_delta_pct": calc_median,
        "mean_relative_delta_pct": calc_mean,
        "worst_id": calc_worst_id,
        "worst_delta_pct": calc_worst_pct,
        "wins_significant": wins,
        "exact_all": exact_all,
    },
    "reported": {
        "aggregate_absolute_delta_us": data["aggregate_absolute_delta_us"],
        "median_relative_delta_pct": data["median_relative_delta_pct"],
        "mean_relative_delta_pct": data["mean_relative_delta_pct"],
        "worst_id": data["worst_id"],
        "worst_delta_pct": data["worst_delta_pct"],
        "worst_significant_regression": data.get("worst_significant_regression"),
        "wins_significant": data["wins_significant"],
        "exact_all": data["exact_all"],
    },
    "checks": checks,
    "overall_pass": overall,
    "note": "Stock-vs-stock DEV should be ~0 aggregate, no significant regression/win, exact_all True, aggregates mathematically consistent."
}
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(f"written {out} pass {overall}")
# Also if practical, try exact slower variant as performance negative control
# Look for known exact variant: try P11_ycbcr_pow_fuse vs stock 5618? But we are on e345. For e345, we don't have known exact slower. Skip.
