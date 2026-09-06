#!/usr/bin/env python3
"""
Correctness fuzz MVP: deterministic seeded input generation for PRE.

Families:
  A pathological independent: patho_random, patho_checkerboard, patho_gradient, patho_impulse, patho_blocks, patho_extreme
  B structured: struct_smooth, struct_depth_edges, struct_block_motion (alias struct_smooth), struct_global_motion, struct_recurrent_coherent
  C correlated temporal: correlated_temporal

Every case reproducible from generator_version, family, seed, params.

CLI:
  python bench/workloads/correctness_fuzz.py --stock bench/shaders/pre_capture_correct.dxbc --candidate bench/shaders/pre_stock.dxbc --trials 200 --families patho_random,struct_smooth,correlated_temporal
  python bench/workloads/correctness_fuzz.py --stock ... --candidate ... --families all --trials 500
  python bench/workloads/correctness_fuzz.py --candidate ...  # uses pre_capture_correct as stock default

Output: bench/results/correctness_fuzz_<candidate>.json + per-seed jsonl

No sustained timing: warmup 1 iterations 1 per seed.

Requirement: exact match everywhere or FAIL.
"""
import argparse, pathlib, json, hashlib, subprocess, sys, time, os, re, random

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOLS = ROOT / "bench/tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
from correctness_taxonomy import classify

EXE = ROOT / "bench/build/Release/fsr4bench.exe"
LOCK = ROOT / "bench/.gpu-benchmark.lock"
RESULTS = ROOT / "bench/results"

DEFAULT_STOCK = "bench/shaders/pre_capture_correct.dxbc"
GENERATOR_VERSION = "1.0.0"

FAMILY_GROUPS = {
    "A_pathological": ["patho_random", "patho_checkerboard", "patho_gradient", "patho_impulse", "patho_blocks", "patho_extreme"],
    "B_structured": ["struct_smooth", "struct_depth_edges", "struct_block_motion", "struct_global_motion", "struct_recurrent_coherent"],
    "C_correlated": ["correlated_temporal"],
}
ALL_FAMILIES = sum(FAMILY_GROUPS.values(), []) + ["correlated", "struct_smooth_multiscale", "patho_random_bytes", "velocity_worst", "velocity_zero"]  # aliases

def normalize_family(s):
    t = s.lower().replace("-", "_")
    return t

def acquire_lock(timeout=120):
    RESULTS.mkdir(parents=True, exist_ok=True)
    start = time.time()
    while True:
        if not LOCK.exists():
            break
        try:
            txt = LOCK.read_text(encoding="utf-8", errors="ignore")
            lines = [l.strip() for l in txt.splitlines() if l.strip()]
            last = lines[-1] if lines else ""
            if "held" in last.lower() and "completed" not in last.lower():
                if time.time() - start > timeout:
                    print(f"[lock] timeout {timeout}s waiting for {LOCK}, breaking stale lock")
                    break
                print(f"[lock] waiting for GPU, last: {last[:120]}")
                time.sleep(2)
                continue
        except Exception:
            pass
        break
    # write held
    LOCK.write_text(f"held by correctness_fuzz {os.getpid()} {time.time()}\n", encoding="utf-8")

def release_lock():
    try:
        LOCK.write_text(LOCK.read_text(encoding="utf-8", errors="ignore") + f"completed {os.getpid()} {time.time()}\n", encoding="utf-8")
    except Exception:
        pass

def sha_prefix(p):
    try:
        return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()[:12]
    except Exception:
        return "unknown"

def run_single(stock, candidate, family, seed, params="", preset="quality"):
    # Use fsr4bench fuzz single-seed correctness: stock vs candidate via generated workload, 0 mismatches required
    # No sustained timing: harness uses RunPreOnce false path, warmup 1 iter 1 inside CheckCorrectnessPreGenerated is not timing, just compare
    cmd = [str(EXE), "fuzz", "--stock", str(stock), "--candidate", str(candidate), "--generated-workload", family, "--seed", str(seed), "--preset", preset]
    if params:
        cmd += ["--gen-params", params]
    # json output handled inside harness via RESULTS.jsonl, but we capture stdout for mism
    print(f"[fuzz] {family} seed {seed} params={params} -> {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + "\n" + proc.stderr
    # parse
    correct = "correct=true" in out.lower() or '"correct":true' in out.lower() or "PASS" in out and "mism 0" in out
    # more robust: check mismatches=0
    m = re.search(r"mismatches[=: ]+(\d+)", out, re.I)
    mism = int(m.group(1)) if m else None
    if mism is not None:
        correct = (mism == 0)
    else:
        # fallback to exit code
        correct = (proc.returncode == 0)
    m2 = re.search(r"output_sha256[=:\"]+([0-9a-f]+)", out, re.I)
    out_sha = m2.group(1) if m2 else None
    if proc.returncode not in (0,2):
        print(f"[warn] non-zero rc {proc.returncode} out tail {out[-1200:]}")
    return {"family": family, "seed": seed, "params": params, "correct": bool(correct), "mismatches": mism, "output_sha256": out_sha, "returncode": proc.returncode, "raw_tail": out[-800:], "semantic_target": 402, "reference_oracle": 402, "model_family": 402, "correctness_class": classify(402, 402, mism), "inspiration": "none"}

def main():
    ap = argparse.ArgumentParser(description="PRE correctness fuzz MVP")
    ap.add_argument("--stock", default=DEFAULT_STOCK, help="stock dxbc")
    ap.add_argument("--candidate", required=True, help="candidate dxbc")
    ap.add_argument("--families", default="all", help="comma-separated families or 'all', 'A', 'B', 'C'")
    ap.add_argument("--trials", type=int, default=200, help="total trials across families (deterministic round-robin)")
    ap.add_argument("--seed-offset", type=int, default=0, help="starting seed")
    ap.add_argument("--params", default="", help="gen-params to pass through")
    ap.add_argument("--out", default="", help="output json path; default bench/results/correctness_fuzz_<candidate>.json")
    ap.add_argument("--preset", default="quality", help="synthetic PRE profile forwarded to fsr4bench fuzz --preset")
    ap.add_argument("--jsonl", default="", help="per-seed jsonl path")
    ap.add_argument("--dry-run", action="store_true", help="print plan without GPU")
    args = ap.parse_args()

    stock = pathlib.Path(args.stock)
    cand = pathlib.Path(args.candidate)
    if not stock.exists():
        print(f"[error] stock not found {stock}", file=sys.stderr); sys.exit(2)
    if not cand.exists():
        print(f"[error] candidate not found {cand}", file=sys.stderr); sys.exit(2)

    # resolve families
    fam_str = args.families.strip()
    families = []
    if fam_str.lower() == "all":
        families = FAMILY_GROUPS["A_pathological"] + FAMILY_GROUPS["B_structured"] + FAMILY_GROUPS["C_correlated"]
        # deduplicate preserving order
        seen=set(); uniq=[]
        for f in families:
            if f not in seen:
                seen.add(f); uniq.append(f)
        families=uniq
    elif fam_str.upper() in ("A", "B", "C"):
        families = FAMILY_GROUPS[f"A_pathological" if fam_str.upper()=="A" else f"B_structured" if fam_str.upper()=="B" else "C_correlated"]
    else:
        families = [normalize_family(s.strip()) for s in fam_str.split(",") if s.strip()]

    # trials distribution: round-robin across families, deterministic seeds
    total = args.trials
    per_family = total // len(families) if families else 0
    remainder = total % len(families) if families else 0
    plan = []
    seed_counter = args.seed_offset
    for idx, fam in enumerate(families):
        n = per_family + (1 if idx < remainder else 0)
        for i in range(n):
            # deterministic seed: hash family+counter, but for MVP use sequential counter to keep reproducibility simple
            # seed = seed_counter + i + family_index*10000 ensures unique but deterministic
            seed = seed_counter
            seed_counter += 1
            plan.append((fam, seed, args.params))
    # if remainder handling above used sequential, seeds are unique 0..trials-1 offset
    print(f"[plan] families={families} trials={total} plan len {len(plan)} seed_offset {args.seed_offset} generator {GENERATOR_VERSION}")
    print(f"[plan] stock {stock} {sha_prefix(stock)} candidate {cand} {sha_prefix(cand)}")

    cand_name = cand.stem.replace(".", "_")
    out_path = pathlib.Path(args.out) if args.out else RESULTS / f"correctness_fuzz_{cand_name}.json"
    jsonl_path = pathlib.Path(args.jsonl) if args.jsonl else RESULTS / f"correctness_fuzz_{cand_name}.jsonl"
    if args.dry_run:
        for fam, seed, params in plan[:10]:
            print(f"  dry {fam} seed {seed}")
        print(f"... {len(plan)} total dry-run")
        return

    acquire_lock()
    try:
        RESULTS.mkdir(parents=True, exist_ok=True)
        # clear jsonl
        if jsonl_path.exists():
            jsonl_path.unlink()
        results = []
        failures = []
        t0 = time.time()
        for idx, (fam, seed, params) in enumerate(plan):
            r = run_single(stock, cand, fam, seed, params, preset=args.preset)
            results.append(r)
            # append to jsonl
            with open(jsonl_path, "a", encoding="utf-8") as f:
                json.dump({"idx": idx, "family": fam, "seed": seed, "params": params, "generator_version": GENERATOR_VERSION, **r}, f)
                f.write("\n")
            if not r["correct"]:
                failures.append(r)
                print(f"[FAIL] {fam} seed {seed} mism {r['mismatches']} rc {r['returncode']}")
                # continue to collect all failures, but could early exit
            else:
                if idx % 20 == 0:
                    print(f"[progress] {idx+1}/{len(plan)} {fam} seed {seed} PASS")
            # small sleep to avoid thermal burst? not needed for correctness (no sustained timing) but be nice
            time.sleep(0.05)
        elapsed = time.time() - t0
        # summarize
        passed = sum(1 for r in results if r["correct"])
        failed = len(results) - passed
        summary = {
            "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "generator_version": GENERATOR_VERSION,
            "stock": str(stock),
            "stock_sha256": hashlib.sha256(stock.read_bytes()).hexdigest(),
            "candidate": str(cand),
            "candidate_sha256": hashlib.sha256(cand.read_bytes()).hexdigest(),
            "families": families,
            "family_groups": FAMILY_GROUPS,
            "trials": total,
            "plan": [{"family": fam, "seed": seed, "params": params} for fam,seed,params in plan],
            "passed": passed,
            "failed": failed,
            "failures": failures[:20],
            "elapsed_s": elapsed,
            "requirement": "exact match everywhere or FAIL (0 mismatches required per seed)",
            "cli": f"python {pathlib.Path(__file__).name} --stock {stock} --candidate {cand} --families {args.families} --trials {total} --seed-offset {args.seed_offset}",
            "note": "Correctness fuzzing can be unrealistic and numerous; performance representativeness separated. No sustained timing per seed.",
            "per_seed_jsonl": str(jsonl_path),
            "semantic_target": 402,
            "reference_oracle": 402,
            "model_family": 402,
            "correctness_class": classify(
                402,
                402,
                0
                if failed == 0
                else max(
                    (
                        r["mismatches"]
                        for r in results
                        if isinstance(r.get("mismatches"), (int, float))
                        and not isinstance(r.get("mismatches"), bool)
                        and r["mismatches"] > 0
                    ),
                    default=None,
                ),
            ),
            "inspiration": "none",
        }
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[summary] {passed}/{len(results)} passed, {failed} failed, elapsed {elapsed:.1f}s")
        print(f"[out] {out_path}")
        print(f"[jsonl] {jsonl_path}")
        if failed>0:
            print(f"[RESULT] FAIL {failed} mismatches", file=sys.stderr)
            sys.exit(3)
        else:
            print(f"[RESULT] PASS all {passed} seeds exact")
            sys.exit(0)
    finally:
        release_lock()

if __name__ == "__main__":
    main()
