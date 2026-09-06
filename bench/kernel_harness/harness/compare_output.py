#!/usr/bin/env python3
"""
Diagnostic inexactness measurement for FasterNet32 — backend-local.

SHA-256 remains authoritative exact gate (0 mismatches).
This tool is the microscope for SALVAGE_INEXACT analysis.

Usage:
  python harness/compare_output.py --ref bench/.../reference/hlsl/zero-0.bin --cand /tmp/cand.bin
  python harness/compare_output.py --backend hlsl --candidate-dir /tmp/cand_outputs
  python harness/compare_output.py --backend cuda --aggregate

Compares candidate output bytes against that backend's frozen reference bytes.
Reports signed int8 deltas (b in 0..255 -> s = b-256 if >=128).
"""
from __future__ import annotations
import argparse
import pathlib
import json
import gzip
import hashlib
from collections import Counter
from typing import Dict, Any, List, Tuple

W, H, C = 480, 270, 32
ELEMENTS = W*H*C
ROOT = pathlib.Path(__file__).resolve().parents[3]
HARNESS_ROOT = ROOT / "bench" / "kernel_harness"
FIXTURES_ROOT = HARNESS_ROOT / "kernels" / "fasternet32" / "fixtures"
REFERENCE_ROOT = HARNESS_ROOT / "results" / "reference"  # per-backend compressed storage (preferred)
# legacy fallback: FIXTURES_ROOT / "reference"

def to_signed(b: int) -> int:
    return b - 256 if b >= 128 else b

def compare_bytes(ref: bytes, cand: bytes) -> Dict[str, Any]:
    assert len(ref) == len(cand), f"size mismatch {len(ref)} vs {len(cand)}"
    n = len(ref)
    diff = 0
    max_abs = 0
    sum_abs_all = 0
    sum_abs_diff = 0
    sum_sq = 0  # for rms
    hist: Counter = Counter()
    per_channel = [0]*C
    # interior vs boundary (3x3 kernel): boundary if x in {0,W-1} or y in {0,H-1}
    boundary_diff = 0
    interior_diff = 0
    first_mism: List[Dict[str, Any]] = []
    # iterate
    for idx in range(n):
        rb = ref[idx]
        cb = cand[idx]
        if rb == cb:
            # still need sum_abs_all? 0
            continue
        # differing
        diff += 1
        rs = to_signed(rb)
        cs = to_signed(cb)
        delta = cs - rs  # signed -255..255
        ad = abs(delta)
        hist[delta] += 1
        sum_abs_diff += ad
        sum_abs_all += ad
        sum_sq += delta*delta
        if ad > max_abs:
            max_abs = ad
        # per channel
        ch = idx % C
        per_channel[ch] += 1
        # interior vs boundary
        # idx = (y*W + x)*C + c
        pix = idx // C
        y = pix // W
        x = pix % W
        is_boundary = (x == 0 or x == W-1 or y == 0 or y == H-1)
        if is_boundary:
            boundary_diff += 1
        else:
            interior_diff += 1
        if len(first_mism) < 16:
            first_mism.append({
                "offset": idx,
                "x": x, "y": y, "c": ch,
                "ref_u8": rb, "cand_u8": cb,
                "ref_s8": rs, "cand_s8": cs,
                "delta": delta,
                "boundary": is_boundary,
            })
    # for bytes where ref==cand, sum_abs_all already 0 for those, so mean_all = sum_abs_diff / n
    mean_abs_all = sum_abs_diff / n if n else 0
    mean_abs_diff = (sum_abs_diff / diff) if diff else 0
    rms = (sum_sq / n) ** 0.5 if n else 0
    rms_diff = (sum_sq / diff) ** 0.5 if diff else 0
    # histogram string keys for JSON
    hist_str = {str(k): v for k, v in sorted(hist.items())}
    abs1 = hist.get(1, 0) + hist.get(-1, 0)
    abs1_frac = (abs1 / diff) if diff else 1.0 if diff==0 else 0
    return {
        "total_bytes": n,
        "differing_bytes": diff,
        "differing_fraction": diff / n if n else 0,
        "exact_match": diff == 0,
        "max_abs_delta": max_abs,
        "mean_abs_delta_all_bytes": mean_abs_all,
        "mean_abs_delta_differing_bytes": mean_abs_diff,
        "rms_delta_all": rms,
        "rms_delta_differing": rms_diff,
        "delta_histogram": hist_str,
        "abs1_fraction": abs1_frac,
        "abs1_count": abs1,
        "per_channel": per_channel,
        "boundary_differing": boundary_diff,
        "interior_differing": interior_diff,
        "first_mismatches": first_mism,
    }

def aggregate(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = sum(r["total_bytes"] for r in results)
    diff = sum(r["differing_bytes"] for r in results)
    max_abs = max((r["max_abs_delta"] for r in results), default=0)
    sum_abs = sum(r["mean_abs_delta_all_bytes"] * r["total_bytes"] for r in results)
    mean_all = sum_abs / total if total else 0
    # mean on diffs
    diff_bytes_total = diff
    sum_abs_diff = sum(r["mean_abs_delta_differing_bytes"] * r["differing_bytes"] for r in results if r["differing_bytes"])
    mean_diff = sum_abs_diff / diff_bytes_total if diff_bytes_total else 0
    # global histogram
    global_hist: Counter = Counter()
    for r in results:
        for k, v in r["delta_histogram"].items():
            global_hist[int(k)] += v
    hist_str = {str(k): v for k, v in sorted(global_hist.items())}
    abs1 = global_hist.get(1,0) + global_hist.get(-1,0)
    abs1_frac = abs1 / diff if diff else 1.0
    per_channel = [0]*C
    for r in results:
        for i, v in enumerate(r["per_channel"]):
            per_channel[i] += v
    exact_cases = sum(1 for r in results if r["exact_match"])
    return {
        "cases": len(results),
        "cases_exact": exact_cases,
        "cases_inexact": len(results)-exact_cases,
        "total_bytes": total,
        "different_bytes": diff,
        "different_fraction": diff/total if total else 0,
        "max_abs_delta": max_abs,
        "mean_abs_delta": mean_all,
        "mean_abs_delta_on_diffs": mean_diff,
        "abs1_fraction": abs1_frac,
        "delta_histogram": hist_str,
        "per_channel": per_channel,
        "exact": diff == 0,
    }

def load_bytes(path: pathlib.Path) -> bytes:
    if path.suffix == ".gz" or path.name.endswith(".gz"):
        with gzip.open(path, "rb") as f:
            return f.read()
    return path.read_bytes()

def find_reference(backend: str, family: str, seed: int) -> pathlib.Path | None:
    # search order: results/reference/<backend>/family-seed.bin.gz, .bin, fixtures/reference, etc.
    candidates = [
        REFERENCE_ROOT / backend / f"{family}-{seed}.bin.gz",
        REFERENCE_ROOT / backend / f"{family}-{seed}.bin",
        FIXTURES_ROOT / "reference" / backend / f"{family}-{seed}.bin.gz",
        FIXTURES_ROOT / "reference" / backend / f"{family}-{seed}.bin",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None

def main():
    ap = argparse.ArgumentParser(description="Compare candidate output vs backend-native reference")
    ap.add_argument("--ref", type=str, help="reference bytes file (.bin or .bin.gz)")
    ap.add_argument("--cand", type=str, help="candidate bytes file (.bin)")
    ap.add_argument("--backend", type=str, choices=["hlsl","cuda","triton"], help="backend for aggregate mode")
    ap.add_argument("--candidate-dir", type=str, help="dir with per-fixture candidate .bin files named <family>-<seed>.bin")
    ap.add_argument("--reference-dir", type=str, help="override reference dir")
    ap.add_argument("--cases", type=str, help="manifest json for fixtures")
    ap.add_argument("--aggregate", action="store_true", help="aggregate over all 20 fixtures (needs --backend)")
    ap.add_argument("--json-out", type=str, help="write JSON report to file")
    ap.add_argument("--per-fixture-out", type=str, help="write per-fixture JSON")
    args = ap.parse_args()

    # single pair mode
    if args.ref and args.cand:
        ref_b = load_bytes(pathlib.Path(args.ref))
        cand_b = load_bytes(pathlib.Path(args.cand))
        res = compare_bytes(ref_b, cand_b)
        res["ref"] = args.ref
        res["cand"] = args.cand
        res["ref_sha256"] = hashlib.sha256(ref_b).hexdigest()
        res["cand_sha256"] = hashlib.sha256(cand_b).hexdigest()
        print(json.dumps(res, indent=2))
        if args.json_out:
            pathlib.Path(args.json_out).write_text(json.dumps(res, indent=2))
        return

    # aggregate mode
    if args.aggregate and args.backend:
        # need manifest
        from harness.fixtures import default_dev_corpus
        cases = default_dev_corpus()
        if args.cases:
            cases = json.loads(pathlib.Path(args.cases).read_text())["cases"]
        ref_dir = pathlib.Path(args.reference_dir) if args.reference_dir else (REFERENCE_ROOT / args.backend)
        cand_dir = pathlib.Path(args.candidate_dir) if args.candidate_dir else None
        per_fixture = []
        for case in cases:
            fam = case["family"]; seed = case["seed"]
            ref_path = find_reference(args.backend, fam, seed)
            if ref_dir and (ref_dir / f"{fam}-{seed}.bin.gz").exists():
                ref_path = ref_dir / f"{fam}-{seed}.bin.gz"
            elif ref_dir and (ref_dir / f"{fam}-{seed}.bin").exists():
                ref_path = ref_dir / f"{fam}-{seed}.bin"
            if ref_path is None or not ref_path.exists():
                print(f"missing reference for {fam}-{seed} in {ref_dir}")
                continue
            # candidate path
            if cand_dir:
                # try .bin and .bin.gz
                cand_path = cand_dir / f"{fam}-{seed}.bin"
                if not cand_path.exists():
                    cand_path = cand_dir / f"{fam}-{seed}.bin.gz"
                if not cand_path.exists():
                    print(f"missing candidate for {fam}-{seed} in {cand_dir}")
                    continue
            else:
                # try to find candidate as same naming under candidate-dir or as ref itself? For baseline self-check, compare ref to itself -> exact
                cand_path = ref_path
            ref_b = load_bytes(ref_path)
            cand_b = load_bytes(cand_path)
            r = compare_bytes(ref_b, cand_b)
            r["family"] = fam; r["seed"] = seed
            r["ref_sha256"] = hashlib.sha256(ref_b).hexdigest()
            r["cand_sha256"] = hashlib.sha256(cand_b).hexdigest()
            per_fixture.append(r)
        agg = aggregate(per_fixture)
        out = {"backend": args.backend, "per_fixture": per_fixture, "aggregate": agg}
        print(json.dumps(out, indent=2))
        if args.json_out:
            pathlib.Path(args.json_out).write_text(json.dumps(out, indent=2))
        if args.per_fixture_out:
            pathlib.Path(args.per_fixture_out).write_text(json.dumps(per_fixture, indent=2))
        return

    ap.print_help()

if __name__ == "__main__":
    main()
