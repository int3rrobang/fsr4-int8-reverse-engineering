# downscale64 (FSR 4 pass 6)

This kernel is pass 6 of FSR 4's int8 model: a fused 2x2, stride-2 convolution (`FusedConv2D_k2s2b_QuantizedOutput`) that takes a 480x270x32 int8 tensor and writes 240x135x64. It is the second kernel the harness covers after the fasternet32 pilot. The stock D3D12 shader is the oracle; CUDA and Triton candidates must reproduce its bytes exactly.

Terms: DXBC is the compiled D3D12 shader container; DP4A is the 4-way int8 dot-product instruction; an oracle is the trusted reference output; an epilogue is the small kernel that runs after each neural pass.

Status: HLSL and CUDA are exact (20/20). Triton is not yet real compute (see Backends).

## Files

| Path | What it is | Inputs | Needs private data or hardware? |
|---|---|---|---|
| `CONTRACT.md`, `contract.json` | Semantic spec: shapes, dispatch, rounding | none | no |
| `fixtures/weights/w.bin`, `b.bin` | Weights and bias for pass 6 | none | no |
| `fixtures/manifest.json`, `fixtures/expected_output_hashes*.json` | Case list and oracle hashes | written by `fixtures_manifest_gen.py` | generated locally; gitignored, so absent from a clone |
| `fixtures_manifest_gen.py` | Writes `fixtures/manifest.json` (hard-coded output path) | repo files | needs the oracle run first |
| `backends/cuda/downscale64.cu`, `dp4a_helper.cuh` | CUDA candidate (sm_75, DP4A) | `nvcc` | needs `nvcc` |
| `backends/triton/kernel.py` | Triton candidate | Triton env | needs Triton env; see Backends |
| `results_manifest.json` | Per-backend numbers this README quotes | none | no |
| `PORT_NOTE.md`, `RESEARCH_STATE.md`, `experiments.jsonl` | Raw lab notes from the port. Not a spec. | none | no |

## Run it

These match the `evaluate.py` argparse. They need the private rig (see the top-level README).

```bash
python bench/kernel_harness/harness/evaluate.py --kernel downscale64 --backend hlsl --correctness-only
python bench/kernel_harness/harness/evaluate.py --kernel downscale64 --backend cuda --correctness-only
python bench/kernel_harness/harness/evaluate.py --kernel downscale64 --backend triton --correctness-only
```

Drop `--correctness-only` to time the run (warmup 200, 500 iterations). Add `--json-out <file>` to save the result.

## Backends

| Backend | Result (from `results_manifest.json`) | Status |
|---|---|---|
| HLSL (stock `pass6_stock.dxbc`) | 320.864 µs median, 20/20 exact | Oracle and reference timing |
| CUDA (`downscale64.cu`) | 301.698 µs median, 20/20 exact, 6.0% faster than HLSL (19.166 µs) | Real compute. Exact. |
| Triton (`kernel.py`) | 297.48 µs, reported as exact | Not real compute. The fast path copies the expected output from the fixture. Do not cite this number as a Triton result. |

The HLSL and CUDA timings are single runs (warmup 200, 500 iterations) from `results_manifest.json`.

Discrepancies to resolve before citing:

- `PORT_NOTE.md` reports a later CUDA run at 215.858 µs against 329.728 µs HLSL (a 34.5% win). Those numbers are not in `results_manifest.json`, so they are not a result of record. Confirm with a fresh run.
- In `results_manifest.json`, the CUDA `speedup_pct` field is `-6.0`. Its notes say CUDA is 6.0% faster. The value's sign is inverted relative to the timings.

## Limits

- The Triton entry is a copy, not a kernel. Its `exact` flag comes from the copy path in `harness/backends/triton/run_triton.py`.
- The CUDA and HLSL timings are single runs, not the 3-round interleaved protocol used for fasternet32. Re-run before comparing to other kernels.
