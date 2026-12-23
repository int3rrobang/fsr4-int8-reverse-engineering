#!/usr/bin/env python3
"""
Holdout design for TU117 generalization:

Split evaluation:
  DEV: visible during optimization, include real e345 + few representative
  REGRESSION: run after candidate looks promising, include 5618 where applicable + additional fixed
  HOLDOUT: do NOT continuously expose timings, generated after candidate proposal, fresh unseen seeds, later fresh PIX captures

Workflow:
  candidate proposed -> exact on dev -> promising timing on dev -> generate fresh holdout seeds -> exactness + regression timing -> only then promote

This script provides infrastructure for holdouts without faking hiddenness:
  - holds corpus manifest with split field
  - generates fresh holdout seeds AFTER candidate creation via deterministic hash(candidate_sha + nonce)
  - stores holdout seeds in bench/workloads/holdout_<candidate>.json separate from manifest
  - supports running fuzz on fresh holdout via correctness_fuzz.py

Usage:
  python bench/workloads/manage_holdout.py --corpus bench/workloads/tu117_pre_corpus.json --list
  python bench/workloads/manage_holdout.py --candidate bench/shaders/pre_capture_correct.dxbc --generate 20
  python bench/workloads/manage_holdout.py --candidate bench/shaders/candidates/H5.dxbc --run-fuzz --trials 20

Do not treat 5618 as canonical; treat e345 as primary.

HOLDOUT generation is deterministic from candidate SHA + family + nonce to allow reproducibility, but seeds are fresh per candidate (avoid overfitting).
"""
import argparse, pathlib, json, hashlib, time, random, os, sys, subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
CORPUS = ROOT / "bench/workloads/tu117_pre_corpus.json"
HOLDOUT_DIR = ROOT / "bench/workloads/holdouts"
FUZZ_SCRIPT = ROOT / "bench/workloads/correctness_fuzz.py"

def load_corpus(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))

def list_splits(corpus_path):
    j = load_corpus(corpus_path)
    counts = {}
    for w in j["workloads"]:
        counts[w["split"]] = counts.get(w["split"],0)+1
        print(f"{w['id']:25} {w['split']:10} {w['source_kind']:12} {w['shader_permutation']} {w['generator_family']} seed={w['seed']}")

    print(f"\nCounts: {counts}")

def generate_holdout(candidate_path, n=20, families=None, nonce=None, run_id=None):
    candidate_path = pathlib.Path(candidate_path)
    if not candidate_path.exists():
        print(f"[error] candidate not found {candidate_path}", file=sys.stderr); sys.exit(2)
    cand_sha = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
    cand_prefix = cand_sha[:12]
    if families is None:
        families = ["patho_random","struct_smooth","correlated_temporal","patho_checkerboard","patho_blocks"]
    # Use corpus to avoid overlapping seeds with DEV/REGRESSION existing holdout seeds (W13/W14 etc)
    corpus = load_corpus(CORPUS)
    existing_holdout_seeds = { (w["generator_family"], w["seed"]) for w in corpus["workloads"] if w["split"]=="HOLDOUT"}
    # Generate fresh seeds deterministically: hash(cand_sha + family + idx + nonce)
    HOLDOUT_DIR.mkdir(parents=True, exist_ok=True)
    # run_id/nonce distinguishes batches; if not provided, use time for freshness but stored
    if nonce is None:
        nonce = str(int(time.time()))
    if run_id is None:
        run_id = nonce
    # run_id influences output filename to allow multiple batches per candidate
    safe_run = "".join(c if c.isalnum() else "_" for c in str(run_id))[:16]
    out = HOLDOUT_DIR / f"holdout_{cand_prefix}_{safe_run}.json" if safe_run != nonce or len(safe_run)<8 else HOLDOUT_DIR / f"holdout_{cand_prefix}.json"
    # For backward compat, if run_id is None-time, keep old single file
    if run_id == nonce and nonce.isdigit() and len(nonce)==10:
        # recent time-based single file, keep legacy path for first batch
        out = HOLDOUT_DIR / f"holdout_{cand_prefix}.json"
    seeds=[]
    idx=0
    # Deterministic per candidate+nonce+run_id
    rnd = random.Random(f"{cand_sha}_{run_id}_{nonce}")  # deterministic per candidate+run
    # Use hash combine to avoid collisions
    used=set(existing_holdout_seeds)
    for i in range(n):
        fam = families[i % len(families)]
        # generate seed via rnd
        for attempt in range(1000):
            seed = rnd.randint(10000, 999999)  # far from DEV seeds (0..1000)
            key=(fam,seed)
            if key not in used:
                used.add(key)
                seeds.append({"family": fam, "seed": seed, "params": ""})
                break
    data={
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "candidate": str(candidate_path),
        "candidate_sha256": cand_sha,
        "candidate_prefix": cand_prefix,
        "generator_version": "1.0.0",
        "nonce": nonce,
        "run_id": run_id,
        "families": families,
        "trials": n,
        "seeds": seeds,
        "note": "Fresh holdout seeds generated AFTER candidate proposal, not visible during optimization. Run via correctness_fuzz.py per seed.",
        "usage": f"python {FUZZ_SCRIPT} --stock bench/shaders/pre_capture_correct.dxbc --candidate {candidate_path} --families {','.join(families)} --trials {n} --seed-offset 10000  # or use this holdout file directly"
    }
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"[holdout] generated {n} fresh seeds for {candidate_path} prefix {cand_prefix}")
    print(f"[holdout] families {families}")
    for s in seeds[:5]:
        print(f"  {s}")
    print(f"[out] {out}")
    return out

def run_fuzz_holdout(candidate_path, holdout_json=None, stock=None, trials=20):
    candidate_path = pathlib.Path(candidate_path)
    if holdout_json is None:
        cand_sha = hashlib.sha256(candidate_path.read_bytes()).hexdigest()[:12]
        holdout_json = HOLDOUT_DIR / f"holdout_{cand_sha}.json"
    if not pathlib.Path(holdout_json).exists():
        print(f"[error] holdout json not found {holdout_json}, generate first", file=sys.stderr); sys.exit(2)
    data=json.loads(pathlib.Path(holdout_json).read_text(encoding="utf-8"))
    families = data["families"]
    seeds = data["seeds"]
    stock = stock or "bench/shaders/pre_capture_correct.dxbc"
    # Run fuzz per seed via FUZZ_SCRIPT but we can also call directly loop
    # For MVP, just call correctness_fuzz with aggregated families/trials matching holdout count but using seed-offset trick not accurate.
    # Better to loop individually using bench/build/Release/fsr4bench.exe fuzz per seed deterministically
    print(f"[run] holdout fuzz stock {stock} candidate {candidate_path} seeds {len(seeds)}")
    # Delegate to correctness_fuzz.py for each family group? Simpler: invoke correctness_fuzz with families=all and trials= len*?
    # We want exact per-seed holdout seeds, not random round-robin. So we will directly call subprocess per seed.
    import subprocess, re
    exe = ROOT / "bench/build/Release/fsr4bench.exe"
    failures=0
    for s in seeds:
        fam=s["family"]; seed=s["seed"]; params=s["params"]
        cmd=[str(exe),"fuzz","--stock",str(stock),"--candidate",str(candidate_path),"--generated-workload",fam,"--seed",str(seed)]
        if params:
            cmd+=["--gen-params",params]
        print(f"[fuzz] {fam} seed {seed}")
        proc=subprocess.run(cmd, capture_output=True, text=True)
        out=proc.stdout+proc.stderr
        if proc.returncode!=0 or "mism" in out.lower() and "mismatches" in out and "0" not in out:
            # check mismatches
            m=re.search(r"mismatches[=:\s]+(\d+)", out, re.I)
            mism=int(m.group(1)) if m else 1
            if mism!=0:
                failures+=1
                print(f"  FAIL mism {mism}")
            else:
                print(f"  PASS")
        else:
            # check correct
            if "correct=true" not in out.lower() and proc.returncode!=0:
                failures+=1
                print(f"  FAIL rc {proc.returncode}")
            else:
                print(f"  PASS rc {proc.returncode}")
    print(f"[holdout fuzz] {len(seeds)-failures}/{len(seeds)} pass, {failures} fail")
    return failures==0

def main():
    ap=argparse.ArgumentParser(description="Holdout workflow")
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--list", action="store_true", help="list corpus splits")
    ap.add_argument("--candidate", help="candidate dxbc for holdout")
    ap.add_argument("--generate", type=int, help="generate N fresh holdout seeds after candidate proposal")
    ap.add_argument("--families", default="", help="comma families for generate")
    ap.add_argument("--run-fuzz", action="store_true", help="run fuzz on generated holdout")
    ap.add_argument("--holdout-json", help="holdout json to run")
    ap.add_argument("--stock", help="stock for run-fuzz")
    ap.add_argument("--trials", type=int, help="trials for run-fuzz (if not using holdout json)")
    ap.add_argument("--nonce", help="nonce for holdout generation (distinct batches)")
    ap.add_argument("--run-id", help="run identity for holdout generation")
    args=ap.parse_args()
    if args.list:
        list_splits(args.corpus)
    if args.candidate and args.generate:
        fams = [s.strip() for s in args.families.split(",") if s.strip()] if args.families else None
        out=generate_holdout(args.candidate, n=args.generate, families=fams, nonce=args.nonce, run_id=args.run_id)
        if args.run_fuzz:
            run_fuzz_holdout(args.candidate, holdout_json=out, stock=args.stock)
    elif args.candidate and args.run_fuzz:
        run_fuzz_holdout(args.candidate, holdout_json=args.holdout_json, stock=args.stock)
    if not args.list and not args.candidate:
        ap.print_help()

if __name__=="__main__":
    main()
