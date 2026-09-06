# Kernel Harness — FSR4 Multi-Backend (TU117 pilot: FasterNetBlock<32,1>)

Reusable KernelBench-like research harness. Starts with `fasternet32` (pass4) as pilot.

```
semantic CONTRACT + FIXTURES + ORACLE
            |
   -------------------------
   |           |           |
  HLSL       CUDA       Triton
production  research   research
   |           |           |
   -------------------------
            |
      same evaluator
      same result schema
      same TU117 (sm_75, NO Tensor Cores, DP4A via __dp4a)
```

## Layout

```
bench/kernel_harness/
  README.md
  harness/
    __init__.py
    backend.py       — common Backend API
    evaluate.py      — `python evaluate.py --kernel fasternet32 --backend hlsl|cuda|triton`
    fixtures.py      — deterministic fixture generation / oracle adapter
    result_schema.py — normalized JSON result
    locking.py       — bench/.gpu-benchmark.lock helper
  model/
    MODEL.md
    graph.json       — 14-pass map
  kernels/
    fasternet32/
      CONTRACT.md
      contract.json
      fixtures/      — generated fixtures / seeds
      backends/
        hlsl/
        cuda/
        triton/
  environments/
    triton/README.md + environment.json
    cuda/README.md
  results/
    model_asset_inventory.json
    status.json
    pass4_hidden_gold_metadata.json (not surfaced to optimizer)
```

## Quick start

```bash
# HLSL production reference — correctness only (fast)
python bench/kernel_harness/harness/evaluate.py --kernel fasternet32 --backend hlsl --correctness-only

# Full benchmark (warmup 200 / iter 500, locked)
python bench/kernel_harness/harness/evaluate.py --kernel fasternet32 --backend hlsl

# CUDA baseline (if nvcc present)
python bench/kernel_harness/harness/evaluate.py --kernel fasternet32 --backend cuda --correctness-only

# Triton (project-local uv env)
python bench/kernel_harness/harness/evaluate.py --kernel fasternet32 --backend triton --correctness-only
```

Output is normalized JSON:

```json
{
  "kernel": "fasternet32",
  "backend": "hlsl",
  "implementation": "stock",
  "build_ok": true,
  "correct": true,
  "mismatches": 0,
  "cases_passed": 20,
  "cases_total": 20,
  "gpu_us": 412.7,
  "binary_changed": null,
  "registers": 48,
  "codegen": { "target": "sm_75" },
  "notes": []
}
```

Agents should not parse logs; consume JSON.

## Backend API

Each backend implements approximately:

- `detect() -> {available, reason, versions}`
- `build(implementation) -> {build_ok, binary_changed, registers, codegen, notes}`
- `run_fixture(fixture) -> bytes`
- `check_correctness(cases) -> {correct, mismatches, cases_passed}`
- `benchmark(cases, warmup, iters) -> {gpu_us, p05, p95, ...}`
- `inspect_codegen() -> {target, registers, codegen}`

Optional capabilities report unsupported.

## Fixtures / Oracle

- Fixtures = `{input_bytes (4147200), weights_dwords, scales, expected_output}`; deterministic seeds stored, not giant blobs where practical.
- Oracle is HLSL DXBC via `bench/build/Release/fsr4bench.exe` generic pass4 harness (trusted, exact).
- DEV corpus: zero/simple, seeded random, structured, edge/saturation.

## Triton environment

Project-local `uv` env under `bench/kernel_harness/environments/triton/.venv` — see `environments/triton/README.md`. No global site-packages mutation. Target `sm_75` TU117; avoid `mma.sync` Tensor Core; prefer `dp4a_i8x4` helper. See `triton/README.md`.

## Hidden gold

`results/pass4_hidden_gold_metadata.json` records known TU117 win (explicit 3×3 unroll → ~40% on pass4) **not** surfaced via challenge export. Contract stays clean.

## Challenge export

```bash
python bench/kernel_harness/export_challenge.py --kernel fasternet32 --backend triton --out /tmp/challenge
```

Exports only contract + fixtures/oracle + stock candidate + evaluator + hardware brief. Excludes hidden gold / history.

## Testing

```bash
pytest bench/kernel_harness/tests -v
```

Covers contract/result schema, deterministic fixtures, backend detection, sanitization, hidden-gold exclusion.
