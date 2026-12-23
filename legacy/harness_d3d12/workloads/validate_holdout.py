#!/usr/bin/env python3
import pathlib, json, hashlib, time, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
MANAGE = ROOT / "bench/workloads/manage_holdout.py"
CORPUS = ROOT / "bench/workloads/tu117_pre_corpus.json"
CAND = "bench/shaders/pre_capture_correct.dxbc"

def run_manage(args):
    cmd = ["python", str(MANAGE)] + args
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(" ".join(cmd))
    print(proc.stdout[:2000])
    if proc.returncode!=0:
        print(proc.stderr[:2000])
    return proc

# Clean old holdouts
import shutil, os, glob
for p in pathlib.Path(ROOT/"bench/workloads/holdouts").glob("holdout_*.json"):
    try:
        p.unlink()
    except: pass

print("=== Generate batch A with nonce runA ===")
run_manage(["--candidate", CAND, "--generate", "10", "--nonce", "runA", "--run-id", "runA"])
print("=== Generate batch B with nonce runB ===")
run_manage(["--candidate", CAND, "--generate", "10", "--nonce", "runB", "--run-id", "runB"])
# Generate batch A again with same nonce to test reproducibility
print("=== Regenerate batch A again (same nonce) ===")
run_manage(["--candidate", CAND, "--generate", "10", "--nonce", "runA", "--run-id", "runA"])

# Now validate
import pathlib as pl
holdout_dir = ROOT / "bench/workloads/holdouts"
files = sorted(holdout_dir.glob("holdout_*.json"))
print(f"holdout files: {files}")
# Load
datas = {}
for f in files:
    datas[f.name] = json.loads(f.read_text(encoding="utf-8"))

# Check no collision with DEV/REGRESSION
corpus = json.loads((ROOT/CORPUS).read_text(encoding="utf-8"))
dev_reg_seeds = {(w["generator_family"], w["seed"]) for w in corpus["workloads"] if w["split"] in ("DEV","REGRESSION")}
print(f"dev_reg seeds {dev_reg_seeds}")

# Find batch A and B
# They should be holdout_e345_..._runA.json and _runB.json
batchA = None; batchB = None
for name, data in datas.items():
    if "runA" in name:
        batchA = data
        batchA_name = name
    if "runB" in name:
        batchB = data
        batchB_name = name
if not batchA or not batchB:
    # fallback to single files if naming different
    print(f"could not find runA/runB files, datas keys {list(datas.keys())}")
    sys.exit(2)

# Verify no collision with DEV/REGRESSION
collisions_dev_A = [s for s in batchA["seeds"] if (s["family"], s["seed"]) in dev_reg_seeds]
collisions_dev_B = [s for s in batchB["seeds"] if (s["family"], s["seed"]) in dev_reg_seeds]
# No collision between batches
setA = {(s["family"], s["seed"]) for s in batchA["seeds"]}
setB = {(s["family"], s["seed"]) for s in batchB["seeds"]}
collision_AB = setA & setB
# Manifest records candidate hash, generator version, nonce/run_id
checks = {
    "batchA_has_candidate_hash": "candidate_sha256" in batchA and batchA["candidate_sha256"] == hashlib.sha256(pl.Path(ROOT/CAND).read_bytes()).hexdigest(),
    "batchA_has_generator_version": batchA.get("generator_version")=="1.0.0",
    "batchA_has_nonce": "nonce" in batchA and batchA["nonce"]=="runA",
    "batchA_has_run_id": batchA.get("run_id")=="runA",
    "batchB_has_nonce_runB": batchB.get("nonce")=="runB" and batchB.get("run_id")=="runB",
    "no_collision_dev_A": len(collisions_dev_A)==0,
    "no_collision_dev_B": len(collisions_dev_B)==0,
    "no_collision_AB": len(collision_AB)==0,
    "reproducible_same_nonce": None,  # will test by regenerating same nonce again and comparing
}

# Test reproducibility: regenerate runA again and compare to previous batchA
# We already did second generation of runA, which overwrote file, so need to load again and compare
# Instead, generate again into memory via manage_holdout's random logic: we can just check that file still matches previous content (we overwrote, so need to compare before overwrite)
# For MVP, we can just check that two generations with same nonce produce same seeds by calling generate again and capturing output before overwrite
# Simpler: call generate_holdout function directly in python to get seeds and compare
import importlib.util
spec = importlib.util.spec_from_file_location("manage_holdout", MANAGE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
# generate twice with same nonce
cand_path = pathlib.Path(ROOT/CAND)
# We need to generate in temp and compare
import tempfile
# Use mod.generate_holdout directly to get in-memory without file collision concerns
# We'll generate with same nonce twice and compare seeds
seeds1 = mod.generate_holdout(str(cand_path), n=10, families=["patho_random","struct_smooth"], nonce="reproTest", run_id="reproTest")
data1 = json.loads(seeds1.read_text(encoding="utf-8"))
seeds2 = mod.generate_holdout(str(cand_path), n=10, families=["patho_random","struct_smooth"], nonce="reproTest", run_id="reproTest")
data2 = json.loads(seeds2.read_text(encoding="utf-8"))
checks["reproducible_same_nonce"] = (data1["seeds"] == data2["seeds"])
# New nonce should give different seeds
seeds3 = mod.generate_holdout(str(cand_path), n=10, families=["patho_random","struct_smooth"], nonce="different", run_id="different")
data3 = json.loads(seeds3.read_text(encoding="utf-8"))
checks["new_nonce_fresh"] = (data1["seeds"] != data3["seeds"])

overall = all(checks.values())
print(f"checks {checks}")

out = ROOT / "bench/results/holdout_freshness_validation.json"
result = {
    "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "candidate": CAND,
    "candidate_sha256": hashlib.sha256(pl.Path(ROOT/CAND).read_bytes()).hexdigest(),
    "generator_version": "1.0.0",
    "batchA": {"file": batchA_name, "nonce": batchA.get("nonce"), "run_id": batchA.get("run_id"), "seeds": batchA["seeds"][:3], "count": len(batchA["seeds"])},
    "batchB": {"file": batchB_name, "nonce": batchB.get("nonce"), "run_id": batchB.get("run_id"), "seeds": batchB["seeds"][:3], "count": len(batchB["seeds"])},
    "dev_reg_collision_A": collisions_dev_A,
    "dev_reg_collision_B": collisions_dev_B,
    "collision_AB": list(collision_AB),
    "checks": checks,
    "overall_pass": overall,
    "note": "Fresh post-proposal holdout batches with distinct nonces, no collision with DEV/REGRESSION, no collision between batches, manifest records candidate hash+generator+nonce/run_id, same nonce reproducible, new nonce fresh."
}
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(f"written {out} pass {overall}")
# cleanup extra repro files
for p in holdout_dir.glob("holdout_*reproTest*.json"):
    p.unlink()
for p in holdout_dir.glob("holdout_*different*.json"):
    p.unlink()
