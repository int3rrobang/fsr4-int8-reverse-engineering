# Kernel Harness — FSR4 Multi-Backend (TU117 pilot: FasterNetBlock<32,1>)

This harness compares one neural-network pass of FSR 4 (AMD's upscaler) across three ways of running it on an NVIDIA GTX 1650 (TU117, sm_75): the original D3D12 shader (HLSL/DXIL, the reference), hand-written CUDA, and Triton. It checks each backend's output against the reference and times each one with the same protocol. Three kernels are wired: `fasternet32` (pass 4, the pilot), `downscale64` (pass 6), and `fasternet64` (pass 7). Only `fasternet32` is covered end to end; per-kernel status is in `results/README.md`.

Terms: DXBC is the compiled D3D12 shader container; DXIL is the LLVM-based IR inside it; DP4A is the 4-way int8 dot-product instruction (`__dp4a`), which TU117 supports without Tensor Cores; an oracle is the trusted reference output that candidates must match; an epilogue is the small kernel that runs after each neural pass; a provider is the FSR DLL a game loads.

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
    fasternet32/     — pass 4 (pilot)
    downscale64/     — pass 6 (FusedConv2D k2 s2, 480x270x32 -> 240x135x64)
    fasternet64/     — pass 7 (FasterNetBlock<64,2>, 240x135x64)
      CONTRACT.md, contract.json, fixtures/, backends/{hlsl,cuda,triton}/
      PORT_NOTE.md, RESEARCH_STATE.md, experiments.jsonl   — raw lab notes (not a spec)
      results_manifest.json                                 — per-kernel numbers
  environments/
    triton/README.md + environment.json
    cuda/README.md
  tests/
    test_harness.py
  results/                                                  — gitignored; see results/README.md
    status.json, hidden_gold_current.json, cross_backend_diff.json, ...
```

## Can I run this from a fresh clone?

Short answer: you can read the contracts and run some tests, but you cannot reproduce a benchmark without the private rig.

| Step | Needs | Works in a fresh clone? |
|---|---|---|
| Read `CONTRACT.md` / `contract.json` | nothing | yes |
| `tests/test_harness.py` | Python + pytest | 6 of 9 pass; 3 fail (see below) |
| Challenge export | `fixtures/manifest.json` | no (file is gitignored) |
| Any backend run (`evaluate.py`) | the rig below | no |

Why the gaps: `.gitignore` excludes `results/`, `fixtures/` (manifests and expected-hash files), and `*.dxbc`/`*.bin` outside the tracked weight files. A clone has the weights and the code, but not the manifests or the result JSONs.

Test run on a clone (`git archive HEAD` of this directory, then the test functions called directly): `test_challenge_sanitization` and `test_fixtures_deterministic` fail because `fixtures/manifest.json` is missing; `test_hidden_gold_exclusion` fails because `results/pass4_hidden_gold_metadata.json` is missing. In the author's working copy all 9 tests pass. `pytest` was not installed in that environment, so the run used a plain function runner with the same test bodies.

Private rig needed for any real run:

- `bench/build/Release/fsr4bench.exe`, built from your own copy of the D3D12 bench. It is the HLSL oracle and timer.
- Stock `.dxbc` shaders under `bench/shaders/` (`pass4_stock.dxbc`, `pass6_stock.dxbc`, `pass7_stock.dxbc`). Your own extraction; never committed.
- `nvcc` for CUDA. The backend searches PATH, then CUDA v13.2, 12.8, and 12.6.
- A Triton environment (`environments/triton/`).
- The machine-wide GPU lock at `%LOCALAPPDATA%\TU117Bench\gpu.lock`. Any GPU launch takes it.

## Run it

These commands match the `evaluate.py` argparse (`--kernel`, `--backend hlsl|cuda|triton`, `--implementation`, `--correctness-only`, `--warmup`, `--iterations`, `--cases`, `--json-out`). They need the private rig above.

```bash
# HLSL reference: correctness only
python bench/kernel_harness/harness/evaluate.py --kernel fasternet32 --backend hlsl --correctness-only

# Full timing run (warmup 200, 500 iterations, takes the GPU lock)
python bench/kernel_harness/harness/evaluate.py --kernel fasternet32 --backend hlsl --json-out result.json

# Same for the other backends
python bench/kernel_harness/harness/evaluate.py --kernel fasternet32 --backend cuda --correctness-only
python bench/kernel_harness/harness/evaluate.py --kernel fasternet32 --backend triton --correctness-only

# Other kernels: --kernel downscale64 or --kernel fasternet64 (see the per-kernel READMEs)
```

Output is normalized JSON. The block below shows the field layout, not a measurement. Field names come from `harness/result_schema.py`:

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
  "gpu_us": "<median microseconds>",
  "binary_changed": null,
  "registers": "<int or null>",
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
- Oracle is the HLSL DXBC run through `bench/build/Release/fsr4bench.exe` (trusted, exact). Its outputs are stored as SHA-256 hashes in `fixtures/expected_output_hashes*.json`.
- DEV corpus: zero/simple, seeded random, structured, edge/saturation. 20 cases per kernel.
- `harness/reference_cpu.py` is not a usable oracle yet. `validate_zero_via_hlsl` is a fixed-return placeholder, and the per-pixel path has placeholder steps. Use the HLSL run.

## Triton environment

Project-local `uv` env under `bench/kernel_harness/environments/triton/.venv` — see `environments/triton/README.md`. No global site-packages mutation. Target `sm_75` TU117; avoid `mma.sync` Tensor Core; prefer `dp4a_i8x4` helper. See `triton/README.md`.

## Hidden gold

`results/pass4_hidden_gold_metadata.json` records a known TU117 win on pass 4 (an explicit 3×3 unroll). It reports 937.984 µs for stock and 546.816 µs for the unrolled version (-41.7%). A second file, `results/hidden_gold_current.json` (protocol: 1000 iterations), reports 650.24 µs and 380.928 µs (-41.4%). The two protocols differ and both are kept. The challenge exporter refuses hint tokens such as `unroll`, the hidden-gold hash, and `hidden_gold` (`FORBIDDEN_HINT_TOKENS` in `export_challenge.py`), so the hidden gold is not in exports. The `results/` folder is gitignored and is not part of a clone.

## Challenge export

```bash
python bench/kernel_harness/export_challenge.py --kernel fasternet32 --backend triton --out /tmp/challenge
```

Exports only contract + fixtures/oracle + stock candidate + evaluator + hardware brief. Excludes hidden gold / history.

## Testing

```bash
python -m pytest bench/kernel_harness/tests -v   # needs pytest installed
```

Covers contract/result schema, deterministic fixtures, backend detection, sanitization, hidden-gold exclusion. Expected: 9 passed in the author's working copy; on a fresh clone, 6 pass and 3 fail (see "Can I run this from a fresh clone?").

## Limits

- Only `fasternet32` is a full pipeline. `downscale64` and `fasternet64` have partial backends; status is in `results/README.md`.
- Triton numbers are real only for `fasternet32`. The Triton `downscale64` path copies the expected output (a fast path, not compute), and the Triton `fasternet64` kernel is a placeholder.
- No GPU-free correctness check exists in the tree.
- Timings depend on the GPU lock and a 3 s cooldown between backends. Treat single runs as noisy.
