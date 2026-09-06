#!/usr/bin/env python3
"""Generate a fully synthetic TU117 workload corpus (no captures, no AMD bytes).

Every workload uses the harness's built-in deterministic input families
(--generated-workload <family> --seed <N>), so the corpus runs on a fresh
clone with only a built fsr4bench plus user-supplied stock/candidate shaders:

  python bench/workloads/generate_synthetic_corpus.py --out bench/workloads/synthetic_corpus.json
  python bench/workloads/evaluate_corpus.py --stock <yours> --candidate <yours> \\
      --corpus bench/workloads/synthetic_corpus.json --split DEV --warmup 200 --iterations 500

Split plan mirrors the private real-data corpus: DEV holds the pathological
sweep, REGRESSION the structured sweep, HOLDOUT fresh families/seeds reserved
for final confirmation. Seeds are fixed so results are comparable across runs.
"""

import argparse
import json
import pathlib

DEV = [
    ("patho_random", " uncorrelated full-range pixels; worst-case ALU/occupancy"),
    ("patho_checkerboard", " single-pixel alternating pattern; worst-case sampling"),
    ("patho_gradient", " smooth analytic ramp; best-case coherence baseline"),
    ("patho_impulse", " isolated hot pixels on black; disocclusion-like transients"),
    ("patho_blocks", " coarse random blocks; L2/TEX locality probe"),
    ("patho_extreme", " combined pathological extremes; stress ceiling"),
]

REGRESSION = [
    ("struct_smooth", " smooth structured scene analog; expected fast path"),
    ("struct_depth_edges", " hard depth discontinuities; edge-mask behavior"),
    ("struct_block_motion", " coherently translating blocks; temporal stability"),
    ("struct_piecewise", " piecewise-flat regions; wavefront uniformity"),
    ("struct_smooth_multiscale", " multiscale smooth content; MIP-chain behavior"),
]

HOLDOUT = [
    ("correlated_temporal", " temporally correlated sequence; history-path probe"),
    ("patho_alternating_blocks", " frame-alternating blocks; flicker stability"),
    ("patho_random_bytes", " raw byte noise incl. NaN/Inf-prone patterns; robustness"),
]

SPLITS = [("DEV", DEV), ("REGRESSION", REGRESSION), ("HOLDOUT", HOLDOUT)]


def build(seed_base=1000):
    workloads = []
    counts = {}
    seq = 0
    for split, families in SPLITS:
        counts[split] = len(families)
        for family, what in families:
            seq += 1
            workloads.append({
                "id": f"S{seq:02d}_syn_{family}",
                "source_kind": "synthetic",
                "description": f"Synthetic {family}:{what}",
                # Overridden by evaluate_corpus --stock/--candidate; kept for schema compat.
                "shader_permutation": "any (overridden by --stock/--candidate)",
                "generator_family": family,
                "seed": seed_base + seq,
                "params": {},
                "velocity_mode": None,
                "velocity_magnitude": None,
                "split": split,
                "priority": seq,
            })
    return {
        "generated": "synthetic",
        "version": "1.0.0",
        "generator": "bench/workloads/generate_synthetic_corpus.py",
        "purpose": "Out-of-box runnable corpus: deterministic harness-native families only, "
                   "no captures, no reference bytes, no game content.",
        "splits": {split: counts[split] for split, _ in SPLITS},
        "total": len(workloads),
        "workloads": workloads,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench/workloads/synthetic_corpus.json")
    ap.add_argument("--seed-base", type=int, default=1000)
    args = ap.parse_args()
    corpus = build(args.seed_base)
    out = pathlib.Path(args.out)
    out.write_text(json.dumps(corpus, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out} ({corpus['total']} workloads: " +
          ", ".join(f"{k} {v}" for k, v in corpus["splits"].items()) + ")")


if __name__ == "__main__":
    main()
