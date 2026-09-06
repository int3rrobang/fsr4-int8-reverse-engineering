#!/usr/bin/env python3
"""
Corpus evaluator: runs candidate vs stock over tu117_pre_corpus workloads, reports per-case and aggregate.

Reports:
  per-case median/mean delta_us delta_pct noise/variance
  aggregate absolute delta (sum median deltas)
  median relative delta
  worst significant regression
  exactness result

Uses GPU serialization via bench/.gpu-benchmark.lock, no overlapping sustained benchmarks.

Tracking absolute microseconds as well as percentages: +10% on 30us toy != +10% on 1ms real.

Example:
  python bench/workloads/evaluate_corpus.py --stock bench/shaders/pre_capture_correct.dxbc --candidate bench/shaders/pre_capture_correct.dxbc --corpus bench/workloads/tu117_pre_corpus.json --warmup 200 --iterations 1000
  python bench/workloads/evaluate_corpus.py --stock bench/shaders/pre_stock.dxbc --candidate bench/shaders/candidates/H5.dxbc --split DEV

Outputs: bench/results/corpus_eval_<candidate>_<split>.json / csv / jsonl
"""
import argparse, pathlib, json, hashlib, subprocess, re, time, statistics, sys, os

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOLS = ROOT / "bench/tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
from correctness_taxonomy import classify

EXE = ROOT / "bench/build/Release/fsr4bench.exe"
LOCK = ROOT / "bench/.gpu-benchmark.lock"
RESULTS = ROOT / "bench/results"

def sha_prefix(p):
    try:
        return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()[:12]
    except:
        return "unknown"

def acquire_lock():
    RESULTS.mkdir(parents=True, exist_ok=True)
    for attempt in range(120):
        if LOCK.exists():
            try:
                txt = LOCK.read_text(encoding="utf-8", errors="ignore")
                last = [l for l in txt.splitlines() if l.strip()][-1] if txt.strip() else ""
                if "held" in last.lower() and "completed" not in last.lower():
                    print(f"[lock] waiting GPU {attempt} last: {last[:120]}")
                    time.sleep(2)
                    continue
            except:
                pass
        break
    LOCK.write_text(f"held by evaluate_corpus {os.getpid()} {time.time()}\n", encoding="utf-8")

def release_lock():
    try:
        LOCK.write_text(LOCK.read_text(encoding="utf-8", errors="ignore")+f"completed {os.getpid()} {time.time()}\n", encoding="utf-8")
    except:
        pass

def parse_output(out):
    # parse median_us etc, output_sha, correct
    median = mean = p05 = p95 = stdev = None
    def metric(name):
        match = re.search(rf'"?{name}"?\s*[:=]\s*([0-9.]+)', out)
        return float(match.group(1)) if match else None
    median = metric("median_us")
    mean = metric("mean_us")
    p05 = metric("p05_us")
    p95 = metric("p95_us")
    stdev = metric("stdev_us")
    m = re.search(r"output_sha256=([0-9a-f]+)", out)
    out_sha = m.group(1) if m else None
    m2 = re.search(r"\"output_sha256\"\s*:\s*\"([0-9a-f]+)\"", out)
    if m2 and not out_sha: out_sha = m2.group(1)
    lowered = out.lower()
    correct = "correct=true" in lowered or '"correct":true' in lowered
    m3 = re.search(r'"?mismatches"?\s*[:=]\s*([0-9]+)', out)
    mism = int(m3.group(1)) if m3 else None
    return {"median_us": median, "mean_us": mean, "p05_us": p05, "p95_us": p95, "stdev_us": stdev, "output_sha256": out_sha, "correct": correct, "mismatches": mism}

def run_workload(shader_path, workload, warmup, iterations, jsonl_out, preset):
    fam = workload.get("generator_family")
    seed = workload.get("seed")
    params = workload.get("params", {})
    # params may be dict; convert to string for gen-params
    param_str = ""
    if isinstance(params, dict):
        # encode relevant params as json minimal
        param_str = json.dumps(params, separators=(',',':'))
        # but harness expects simple string; we can pass empty and rely on seed+family deterministic
        # keep empty for MVP to avoid parse complexity
        param_str = ""
    elif isinstance(params, str):
        param_str = params
    vel_mode = workload.get("velocity_mode")
    vel_mag = workload.get("velocity_magnitude")
    pix_dir = None
    if isinstance(params, dict) and "pix_dir" in params:
        pix_dir = params["pix_dir"]
    # Also check workload id W01 real pix
    if workload["id"] == "W01_real_pix_e345":
        pix_dir = "bench/inputs/pix_reference"
    shader = str(shader_path)
    contract = workload.get("pix_contract")
    cmd = [str(EXE), "micro", "pre", "--shader", shader, "--warmup", str(warmup), "--iterations", str(iterations), "--json", str(jsonl_out)]
    if contract:
        if not isinstance(contract, dict) or not contract.get("contract") or not contract.get("state_manifest"):
            raise ValueError(f"{workload['id']}: pix_contract requires contract and state_manifest")
        cmd += ["--pix-contract", contract["contract"], "--pix-state-manifest", contract["state_manifest"]]
    else:
        cmd += ["--preset", preset]
    if pix_dir:
        cmd += ["--pix-input", pix_dir]
    elif fam and fam != "pix_reference":
        # use generated workload
        cmd += ["--generated-workload", fam, "--seed", str(seed if seed is not None else 0)]
        if param_str:
            cmd += ["--gen-params", param_str]
        # velocity mode already encoded in family via harness mapping, but if explicit vel_mode differ, add it after (takes precedence)
        # For pathological zero/worst controls, family already maps, so skip
        if vel_mode and fam in ("patho_random","patho_extreme") and vel_mode != fam:
            # don't override, family mapping already sets velocity; just note
            pass
    else:
        # fallback synthetic pseudo
        pass
    print(f"[run] {workload['id']} {workload['split']} {shader} -> {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + "\n" + proc.stderr
    parsed = parse_output(out)
    parsed["raw_tail"] = out[-1000:]
    parsed["returncode"] = proc.returncode
    parsed["cmd"] = " ".join(cmd)
    return parsed

def evaluate(stock, candidate, corpus_path, warmup, iterations, split_filter=None, preset="quality"):
    corpus = json.loads(pathlib.Path(corpus_path).read_text(encoding="utf-8"))
    workloads = corpus["workloads"]
    skipped = []
    compatible = []
    for workload in workloads:
        if workload.get("fixture_kind") == "pix_contract":
            selected = workload.get("fixture_preset") == preset
        else:
            selected = preset == "quality" or workload["source_kind"] != "real"
        if selected:
            compatible.append(workload)
        else:
            skipped.append(workload["id"])
    workloads = compatible
    # Fresh-clone grace: workloads declaring local-only fixture inputs (PIX
    # dirs, contract/state manifests) that are absent are skipped with a
    # reason instead of failing inside the harness. Captures stay local-only.
    skipped_detail = []
    runnable = []
    for workload in workloads:
        missing = []
        params = workload.get("params", {}) or {}
        pix_dir = params.get("pix_dir")
        if pix_dir and not pathlib.Path(pix_dir).exists():
            missing.append(f"pix_dir {pix_dir}")
        contract = workload.get("pix_contract") or {}
        for key in ("contract", "state_manifest"):
            path = contract.get(key)
            if path and not pathlib.Path(path).exists():
                missing.append(f"{key} {path}")
        if missing:
            skipped.append(workload["id"])
            skipped_detail.append({"id": workload["id"], "reason": "missing local fixture: " + "; ".join(missing)})
        else:
            runnable.append(workload)
    workloads = runnable
    if skipped_detail:
        print(f"[fixtures] skip {len(skipped_detail)} workload(s) with absent local inputs:")
        for entry in skipped_detail:
            print(f"  - {entry['id']}: {entry['reason']}")
    if skipped:
        print(f"[profile] {preset}: skip incompatible PIX fixtures {skipped}; remaining workloads use generated inputs or matching contract fixtures")
    if split_filter:
        workloads = [w for w in workloads if w["split"] in split_filter]
        print(f"[filter] split {split_filter} -> {len(workloads)} workloads")
    # also filter shader permutation compatibility: if workload shader_permutation != candidate's expected permutation, still run but mark as permutation diversity
    # For MVP we run all in filter regardless of shader permutation; but for stock vs candidate we should run same workload shader as candidate? Actually corpus defines shader_path per workload; our stock/candidate shadowing should override per-workload shader_path.
    # So we ignore per-workload shader_path and use provided stock/candidate for evaluation to compare same workload across shaders.
    stock_path = pathlib.Path(stock)
    cand_path = pathlib.Path(candidate)
    if not stock_path.exists() or not cand_path.exists():
        print(f"[error] stock {stock_path} or candidate {cand_path} missing", file=sys.stderr); sys.exit(2)
    stock_sha = hashlib.sha256(stock_path.read_bytes()).hexdigest()
    cand_sha = hashlib.sha256(cand_path.read_bytes()).hexdigest()
    print(f"[eval] stock {stock_path} {stock_sha[:12]} candidate {cand_path} {cand_sha[:12]} corpus {corpus_path} warmup {warmup} iter {iterations}")

    acquire_lock()
    try:
        RESULTS.mkdir(parents=True, exist_ok=True)
        jsonl_stock = RESULTS / f"_tmp_corpus_stock_{cand_sha[:8]}.jsonl"
        jsonl_cand = RESULTS / f"_tmp_corpus_cand_{cand_sha[:8]}.jsonl"
        # clear
        for p in (jsonl_stock, jsonl_cand):
            if p.exists():
                p.unlink()
        per_case=[]
        taxonomy_mismatch_counts = []
        for w in workloads:
            # run stock then candidate
            res_stock = run_workload(stock_path, w, warmup, iterations, jsonl_stock, preset)
            time.sleep(3)  # cooldown 3s between runs as per prior 8s/3s protocol; use 3 for MVP
            res_cand = run_workload(cand_path, w, warmup, iterations, jsonl_cand, preset)
            time.sleep(3)
            # compute deltas
            median_stock = res_stock.get("median_us")
            median_cand = res_cand.get("median_us")
            delta_us = None; delta_pct = None
            if median_stock is not None and median_cand is not None and median_stock != 0:
                delta_us = median_cand - median_stock
                delta_pct = delta_us / median_stock * 100
            # noise estimate: stdev
            stdev_stock = res_stock.get("stdev_us"); stdev_cand = res_cand.get("stdev_us")
            # significance: delta > 3*stdev? approximate envelope 1.14% per prior H5 etc; we use both absolute and relative
            significant = False
            if delta_us is not None and stdev_stock is not None and stdev_cand is not None:
                # pooled noise ~ avg stdev
                pooled = (stdev_stock + stdev_cand)/2
                # for small absolute, require delta > 3*pooled and >1% relative
                if abs(delta_us) > 3*pooled and abs(delta_pct) > 1.0:
                    significant = True
            # exactness: compare output SHA (for same workload, same input, should be exact if candidate claims exact)
            exact = (res_stock.get("output_sha256") == res_cand.get("output_sha256")) and res_stock.get("correct") and res_cand.get("correct")
            # Keep the established exact_all semantics: a hash/correctness failure
            # with no positive mismatch count is unvalidated, not exact.
            candidate_mismatches = res_cand.get("mismatches")
            if exact:
                taxonomy_mismatches = 0
            elif (
                isinstance(candidate_mismatches, (int, float))
                and not isinstance(candidate_mismatches, bool)
                and candidate_mismatches > 0
            ):
                taxonomy_mismatches = candidate_mismatches
            else:
                taxonomy_mismatches = None
            taxonomy_mismatch_counts.append(taxonomy_mismatches)
            # mismatches check via correctness fuzz would be more thorough but we do single-seed exact per workload
            per_case.append({
                "id": w["id"],
                "preset": preset,
                "split": w["split"],
                "source_kind": w["source_kind"],
                "shader_permutation": w["shader_permutation"],
                "family": w["generator_family"],
                "seed": w["seed"],
                "stock": {"median_us": median_stock, "mean_us": res_stock.get("mean_us"), "p05_us": res_stock.get("p05_us"), "p95_us": res_stock.get("p95_us"), "stdev_us": stdev_stock, "output_sha256": res_stock.get("output_sha256"), "correct": res_stock.get("correct")},
                "candidate": {"median_us": median_cand, "mean_us": res_cand.get("mean_us"), "p05_us": res_cand.get("p05_us"), "p95_us": res_cand.get("p95_us"), "stdev_us": stdev_cand, "output_sha256": res_cand.get("output_sha256"), "correct": res_cand.get("correct")},
                "delta_us": delta_us,
                "delta_pct": delta_pct,
                "significant": significant,
                "exact": bool(exact),
                "semantic_target": 402,
                "reference_oracle": 402,
                "model_family": 402,
                "correctness_class": classify(402, 402, taxonomy_mismatches),
                "inspiration": "none",
            })
            delta_us_str = f"{delta_us:.1f}" if delta_us is not None else "0.0"
            delta_pct_str = f"{delta_pct:.2f}" if delta_pct is not None else "0.00"
            ms = median_stock if median_stock is not None else 0
            mc = median_cand if median_cand is not None else 0
            print(f"  {w['id']:25} stock {ms:.1f} cand {mc:.1f} delta {delta_us_str} us {delta_pct_str}% exact {exact} sig {significant}")
        # aggregates
        deltas_us = [c["delta_us"] for c in per_case if c["delta_us"] is not None]
        deltas_pct = [c["delta_pct"] for c in per_case if c["delta_pct"] is not None]
        aggregate_abs = sum(deltas_us) if deltas_us else 0
        median_pct = statistics.median(deltas_pct) if deltas_pct else 0
        mean_pct = statistics.mean(deltas_pct) if deltas_pct else 0
        worst = max(per_case, key=lambda c: (c["delta_pct"] if c["delta_pct"] is not None else -999)) if per_case else None
        worst_sig = max([c for c in per_case if c["significant"]], key=lambda c: c["delta_pct"], default=None)
        # find worst regression (positive delta) that is significant
        regressions = [c for c in per_case if c["delta_pct"] is not None and c["delta_pct"]>0 and c["significant"]]
        worst_reg = max(regressions, key=lambda c: c["delta_pct"], default=None)
        # DEV primary target check: W01_real_pix_e345 is primary
        primary = next((c for c in per_case if c["id"]=="W01_real_pix_e345"), None)
        summary={
            "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "stock": str(stock_path),
            "stock_sha256": stock_sha,
            "candidate": str(cand_path),
            "candidate_sha256": cand_sha,
            "corpus": str(corpus_path),
            "preset": preset,
            "skipped_missing_fixtures": skipped_detail,
            "warmup": warmup,
            "iterations": iterations,
            "per_case": per_case,
            "aggregate_absolute_delta_us": aggregate_abs,
            "median_relative_delta_pct": median_pct,
            "mean_relative_delta_pct": mean_pct,
            "worst_delta_pct": worst["delta_pct"] if worst else None,
            "worst_id": worst["id"] if worst else None,
            "worst_significant_id": worst_sig["id"] if worst_sig else None,
            "worst_significant_delta_pct": worst_sig["delta_pct"] if worst_sig else None,
            "worst_significant_regression": {"id": worst_reg["id"], "delta_pct": worst_reg["delta_pct"], "delta_us": worst_reg["delta_us"]} if worst_reg else None,
            "primary_target": {"id": primary["id"], "delta_us": primary["delta_us"], "delta_pct": primary["delta_pct"]} if primary else None,
            "interpretation": {
                "required": [
                    "exact on all correctness/fuzz cases tested (per-case exact true)",
                    "meaningful win on primary target W01 if candidate claims to optimize it (check primary delta)",
                    "no statistically significant serious regression in regression/holdout (check worst_significant_regression)",
                ],
                "desirable": [
                    "non-negative aggregate/median corpus result (aggregate negative is win)",
                    "improvement across more than one permutation/workload family (count wins)",
                ]
            },
            "note": "Track absolute microseconds as well as percentages; +10% on 30us toy != +10% on 1ms real. Use GPU lock, no overlap.",
        }
        # count wins
        wins = sum(1 for c in per_case if c["delta_pct"] is not None and c["delta_pct"] < -1.0 and c["significant"])
        summary["wins_significant"] = wins
        # exactness overall
        exact_all = all(c["exact"] for c in per_case)
        summary["exact_all"] = exact_all
        summary["semantic_target"] = 402
        summary["reference_oracle"] = 402
        summary["model_family"] = 402
        summary["correctness_class"] = classify(
            402,
            402,
            0
            if exact_all
            else max(
                (
                    mismatches
                    for mismatches in taxonomy_mismatch_counts
                    if isinstance(mismatches, (int, float))
                    and not isinstance(mismatches, bool)
                    and mismatches > 0
                ),
                default=None,
            ),
        )
        summary["inspiration"] = "none"

        # write outputs
        cand_name = cand_path.stem.replace(".", "_")
        split_tag = "_".join(split_filter) if split_filter else "all"
        out_json = RESULTS / f"corpus_eval_{cand_name}_{preset}_{split_tag}.json"
        out_csv = RESULTS / f"corpus_eval_{cand_name}_{preset}_{split_tag}.csv"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        # csv
        with open(out_csv, "w", encoding="utf-8") as f:
            f.write("id,preset,split,source_kind,family,seed,stock_median_us,cand_median_us,delta_us,delta_pct,significant,exact,stock_stdev,cand_stdev\n")
            for c in per_case:
                f.write(f"{c['id']},{c['preset']},{c['split']},{c['source_kind']},{c['family']},{c['seed']},{c['stock']['median_us']},{c['candidate']['median_us']},{c['delta_us']},{c['delta_pct']},{c['significant']},{c['exact']},{c['stock']['stdev_us']},{c['candidate']['stdev_us']}\n")
            f.write(f"\naggregate_absolute_delta_us,{aggregate_abs}\n")
            f.write(f"median_relative_delta_pct,{median_pct}\n")
            f.write(f"worst_significant_regression,{worst_reg['id'] if worst_reg else ''},{worst_reg['delta_pct'] if worst_reg else ''}\n")
            f.write(f"wins_significant,{wins}\n")
            f.write(f"exact_all,{exact_all}\n")
        print(f"[out] {out_json}")
        print(f"[out] {out_csv}")
        print(f"[summary] aggregate {aggregate_abs:.1f} us median {median_pct:.2f}% wins {wins} exact_all {exact_all} worst_reg {worst_reg['id'] if worst_reg else 'none'}")
        return summary
    finally:
        release_lock()

def main():
    ap=argparse.ArgumentParser(description="Corpus evaluator")
    ap.add_argument("--stock", default="bench/shaders/pre_capture_correct.dxbc", help="stock shader")
    ap.add_argument("--candidate", required=True, help="candidate shader")
    ap.add_argument("--corpus", default="bench/workloads/tu117_pre_corpus.json")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--iterations", type=int, default=1000)
    ap.add_argument("--split", nargs="+", help="filter splits e.g. DEV REGRESSION HOLDOUT")
    ap.add_argument("--preset", choices=("native", "quality", "balanced", "performance", "ultraperformance"), default="quality")
    args=ap.parse_args()
    evaluate(args.stock, args.candidate, args.corpus, args.warmup, args.iterations, split_filter=args.split, preset=args.preset)

if __name__=="__main__":
    main()
