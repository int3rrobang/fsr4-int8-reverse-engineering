#!/usr/bin/env python3
"""Common evaluator: python evaluate.py --kernel fasternet32 --backend hlsl|cuda|triton [--correctness-only]"""
from __future__ import annotations
import argparse
import json
import pathlib
import sys
import time

# Ensure harness importable
HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent.parent.parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from result_schema import HarnessResult
from fixtures import default_dev_corpus, save_fixture_manifest

# Backend registry
def get_backend(name: str, kernel: str):
    name = name.lower()
    if name == "hlsl":
        from backends.hlsl.backend import HlslBackend
        return HlslBackend(kernel=kernel)
    if name == "cuda":
        from backends.cuda.backend import CudaBackend
        return CudaBackend(kernel=kernel)
    if name == "triton":
        from backends.triton.backend import TritonBackend
        return TritonBackend(kernel=kernel)
    raise ValueError(f"unknown backend {name}")


def main():
    ap = argparse.ArgumentParser(description="Kernel harness evaluator")
    ap.add_argument("--kernel", default="fasternet32", help="kernel name")
    ap.add_argument("--backend", required=True, help="hlsl|cuda|triton")
    ap.add_argument("--implementation", default="stock", help="implementation name")
    ap.add_argument("--correctness-only", action="store_true")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument("--cases", type=int, default=20, help="number of cases")
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()

    kernel = args.kernel
    backend_name = args.backend

    try:
        backend = get_backend(backend_name, kernel)
    except Exception as e:
        res = HarnessResult(kernel=kernel, backend=backend_name, implementation=args.implementation,
                            build_ok=False, notes=[f"backend load failed: {e}"])
        print(res.to_json())
        sys.exit(1)

    det = backend.detect()
    if not det.available:
        res = HarnessResult(kernel=kernel, backend=backend_name, implementation=args.implementation,
                            build_ok=False, notes=[f"detect failed: {det.reason}", f"versions: {det.versions}"])
        print(res.to_json())
        sys.exit(0)

    build = backend.build(args.implementation)
    if not build.build_ok:
        res = HarnessResult(kernel=kernel, backend=backend_name, implementation=args.implementation,
                            build_ok=False, notes=build.notes, codegen=build.codegen)
        print(res.to_json())
        sys.exit(0)

    # Correctness
    corr = backend.check_correctness()
    # Benchmark unless correctness-only
    bench = None
    baseline = None
    if not args.correctness_only and corr.correct:
        bench = backend.benchmark(warmup=args.warmup, iterations=args.iterations)
        # Baseline comparison if implementation != stock (for speedup)
        if args.implementation != "stock":
            try:
                # Build stock and bench it for comparison (same backend, stock impl)
                stock_build = backend.build("stock")
                if stock_build.build_ok:
                    baseline = backend.benchmark(warmup=args.warmup, iterations=args.iterations)
            except:  # noqa
                baseline = None

    # Compute speedup / exact
    gpu_us = bench.gpu_us if bench and bench.gpu_us is not None else None
    baseline_us = baseline.gpu_us if baseline and baseline.gpu_us is not None else None
    speedup = None
    if gpu_us is not None and baseline_us is not None and baseline_us > 0:
        speedup = (baseline_us - gpu_us) / baseline_us * 100.0
    exact = bool(corr.correct and corr.mismatches == 0) if corr and corr.correct is not None else None

    # Inspect registers if not already
    if build.registers is None:
        try:
            cg = backend.inspect_codegen()
            if isinstance(cg, dict) and "registers" in cg:
                build.registers = cg.get("registers")
                build.codegen.update(cg)
        except:  # noqa
            pass

    res = HarnessResult(
        kernel=kernel,
        backend=backend_name,
        implementation=args.implementation,
        build_ok=True,
        correct=corr.correct if corr else None,
        mismatches=corr.mismatches if corr else None,
        cases_passed=corr.cases_passed if corr else 0,
        cases_total=corr.cases_total if corr else 0,
        gpu_us=gpu_us,
        baseline_us=baseline_us,
        speedup_pct=speedup,
        exact=exact,
        binary_changed=build.binary_changed,
        registers=build.registers,
        codegen=build.codegen,
        notes=[*build.notes, *corr.notes] if corr else build.notes,
    )
    # Agent-facing compact line as well
    compact = {
        "exact": exact,
        "gpu_us": gpu_us,
        "baseline_us": baseline_us,
        "speedup_pct": round(speedup,2) if speedup is not None else None,
        "registers": build.registers,
    }
    # Print compact to stderr for human, JSON to stdout
    import sys as _sys
    _sys.stderr.write(json.dumps(compact) + "\n")
    j = res.to_json()
    print(j)
    if args.json_out:
        pathlib.Path(args.json_out).write_text(j)


if __name__ == "__main__":
    main()
