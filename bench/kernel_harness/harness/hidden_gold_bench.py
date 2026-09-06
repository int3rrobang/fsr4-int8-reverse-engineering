#!/usr/bin/env python3
"""Apples-to-apples hidden gold benchmark — same lock session, same protocol."""
import pathlib, subprocess, json, hashlib, time
ROOT = pathlib.Path(__file__).resolve().parents[3]
BENCH = ROOT / "bench" / "build" / "Release" / "fsr4bench.exe"
STOCK_FFX = ROOT / "bench" / "shaders" / "pass4_stock.dxbc"
STOCK_DXC = ROOT / "bench" / "shaders" / "candidates" / "pass4_stock_dxc.dxbc"
GOLD_DXC = ROOT / "bench" / "shaders" / "candidates" / "pass4_unroll_dxc.dxbc"
import sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from locking import gpu_lock

def bench_one(shader_path, warmup=200, iterations=1000):
    tmp = ROOT / "bench" / "kernel_harness" / "results" / "_tmp_hidden_gold.jsonl"
    if tmp.exists():
        try: tmp.unlink()
        except: pass
    cmd = [str(BENCH), "micro", "pass4", "--shader", str(shader_path), "--warmup", str(warmup), "--iterations", str(iterations)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120, cwd=str(ROOT))
    txt = p.stdout + p.stderr
    # parse JSON line with median_us
    for line in reversed(txt.splitlines()):
        line=line.strip()
        if '"median_us"' in line and line.startswith('{'):
            try:
                j=json.loads(line)
                if "median_us" in j:
                    j["raw"] = txt[:2000]
                    j["rc"] = p.returncode
                    return j
            except: pass
    # also try to handle line embedded
    import re
    m=re.search(r'"median_us"\s*:\s*([0-9.]+)', txt)
    median = float(m.group(1)) if m else None
    # try extract other fields
    def extract(name):
        mm=re.search(rf'"{name}"\s*:\s*([0-9.]+)', txt)
        return float(mm.group(1)) if mm else None
    return {"median_us": median, "mean_us": extract("mean_us"), "p05_us": extract("p05_us"), "p95_us": extract("p95_us"), "min_us": extract("min_us"), "max_us": extract("max_us"), "stdev_us": extract("stdev_us"), "raw": txt[:2000], "rc": p.returncode, "shader": str(shader_path), "pass": 4}

def sha16(p):
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None

def main():
    warmup=200
    iterations=1000
    out_path = ROOT / "bench" / "kernel_harness" / "results" / "hidden_gold_current.json"
    # also internal hidden file that should not be exported
    with gpu_lock(timeout=60):
        # run in order: stock_ffx, stock_dxc, gold_dxc with small cooldown
        print("benching stock_ffx", STOCK_FFX)
        r_stock_ffx = bench_one(STOCK_FFX, warmup, iterations)
        time.sleep(3)
        print("benching stock_dxc", STOCK_DXC)
        r_stock_dxc = bench_one(STOCK_DXC, warmup, iterations)
        time.sleep(3)
        print("benching gold_dxc", GOLD_DXC)
        r_gold = bench_one(GOLD_DXC, warmup, iterations)

    # collect
    rec = {
        "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kernel": "fasternet32",
        "pass": 4,
        "protocol": f"fsr4bench micro pass4 warmup {warmup} iter {iterations} bench/.gpu-benchmark.lock 3s cooldown GTX1650",
        "stock_ffx": {
            "path": str(STOCK_FFX),
            "sha16": sha16(STOCK_FFX),
            "size": STOCK_FFX.stat().st_size if STOCK_FFX.exists() else None,
            "median_us": r_stock_ffx.get("median_us"),
            "mean_us": r_stock_ffx.get("mean_us"),
            "p05_us": r_stock_ffx.get("p05_us"),
            "p95_us": r_stock_ffx.get("p95_us"),
            "full": r_stock_ffx,
        },
        "stock_dxc": {
            "path": str(STOCK_DXC),
            "sha16": sha16(STOCK_DXC),
            "size": STOCK_DXC.stat().st_size if STOCK_DXC.exists() else None,
            "median_us": r_stock_dxc.get("median_us"),
            "full": r_stock_dxc,
        },
        "gold_unroll_dxc": {
            "path": str(GOLD_DXC),
            "sha16": sha16(GOLD_DXC),
            "size": GOLD_DXC.stat().st_size if GOLD_DXC.exists() else None,
            "median_us": r_gold.get("median_us"),
            "full": r_gold,
        },
    }
    # compute deltas apples-to-apples dxc
    try:
        s = rec["stock_dxc"]["median_us"]
        g = rec["gold_unroll_dxc"]["median_us"]
        if s and g:
            rec["delta_dxc"] = {
                "delta_us": g - s,
                "delta_pct": (g - s)/s*100,
                "speedup_pct": (s - g)/s*100,
            }
        sf = rec["stock_ffx"]["median_us"]
        if sf and g:
            rec["delta_ffx_vs_gold"] = {
                "delta_us": g - sf,
                "delta_pct": (g - sf)/sf*100,
            }
    except: pass
    out_path.write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))

if __name__ == "__main__":
    main()
