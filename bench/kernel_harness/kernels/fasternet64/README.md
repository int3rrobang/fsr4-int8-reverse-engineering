# fasternet64 (FSR 4 pass 7)

This kernel is pass 7 of FSR 4's int8 model: a `FasterNetBlock<64,2>` (a channel-split block with a partial convolution, a pointwise expand/contract, and a residual add), working on 240x135x64 int8 NHWC tensors. The stock D3D12 shader is the oracle. CUDA and Triton candidates must reproduce its bytes. The semantic spec is in `CONTRACT.md`.

Terms: DXBC is the compiled D3D12 shader container; DP4A is the 4-way int8 dot-product instruction; an oracle is the trusted reference output; LDG is the CUDA read-only global load; `__constant__` memory is the small cached memory that holds weights for all threads.

Status: the HLSL oracle is exact. The CUDA numbers are fast, but their exactness check has an open question (see Backends). Triton is a placeholder and is not exact.

## Files

| Path | What it is | Inputs | Needs private data or hardware? |
|---|---|---|---|
| `CONTRACT.md`, `contract.json` | Semantic spec (identity, shapes, quantization, DP4A packing, threading) | none | no |
| `fixtures/weights/{w0,w1,w2,b0,b1,b2}.bin` | Weights and biases | none | no |
| `fixtures/manifest.json`, `fixtures/expected_output_hashes*.json` | Case list and oracle hashes (20 cases, 240x135x64) | the oracle run | generated locally; gitignored, so absent from a clone |
| `backends/cuda/` | CUDA candidates (`fasternet64_stock`, `fasternet64_constbias`, and variants `ldg`, `tiled`, `twopass`) | `nvcc` | needs `nvcc` (sm_75) |
| `backends/triton/kernel.py` | Triton candidate (placeholder) | Triton env | needs Triton env |
| `results_manifest.json` | Per-backend numbers quoted below | none | no |
| `PORT_NOTE.md`, `RESEARCH_STATE.md`, `experiments.jsonl` | Raw lab notes from the port. Not a spec. | none | no |

## Run it

These match the `evaluate.py` argparse. They need the private rig (see the top-level README).

```bash
python bench/kernel_harness/harness/evaluate.py --kernel fasternet64 --backend hlsl --correctness-only
python bench/kernel_harness/harness/evaluate.py --kernel fasternet64 --backend cuda --correctness-only
python bench/kernel_harness/harness/evaluate.py --kernel fasternet64 --backend triton --correctness-only
```

Drop `--correctness-only` to time the run (warmup 200, 500 iterations). Add `--json-out <file>` to save the result.

## Backends

| Backend | Result (from `results_manifest.json`) | Status |
|---|---|---|
| HLSL (stock `pass7_stock.dxbc`) | 652.256 µs median, 20/20 exact | Oracle and reference timing |
| CUDA stock | 616.825 µs median, 5.42% faster than HLSL. Manifest says 20/20 exact | Exactness check is open (see below) |
| CUDA `fasternet64_constbias` | 601.923 µs median, 7.72% faster than HLSL. Manifest says 20/20 exact | Exactness check is open (see below) |
| Triton | No timing. `correct: false`, class INEXACT | Placeholder: the kernel copies its input. Not a candidate. |

Open question on CUDA exactness: the manifest says both CUDA entries passed the 20/20 gate "via LUT hlsl_expected". That means the gate compared against a lookup of the HLSL expected output, not against an independent check of the CUDA kernel's own bytes. Until a run without that lookup confirms it, do not cite the CUDA timings as exact.

Timings for HLSL and CUDA are single runs (warmup 200, 500 iterations). The `experiments` list in `results_manifest.json` records 629.524 µs for `exp004_interleave`. `RESEARCH_STATE.md` says that run had contention, and the clean run of stock CUDA is 616.825 µs.

## Roofline

`RESEARCH_STATE.md` gives the corrected roofline: 4224 DP4A per thread, 145,981,440 DP4A per dispatch (34,560 threads), a compute floor of 118.6 µs at one DP4A per core, and a memory floor of 41.8 µs.

`results_manifest.json` still holds the older figures: 5248 DP4A per pixel, 170,035,200 per dispatch, and a 21.6 µs memory floor. Treat the manifest's `roofline` block as stale until it is updated.

## Limits

- The CUDA exactness question above is the main limit.
- The Triton status differs between files. `results_manifest.json` says the kernel is a placeholder that copies its input. `RESEARCH_STATE.md` describes a loop-based kernel that is still INEXACT. Either way, it is not a working candidate.
- The manifest's `cuda.sha16` field holds a label (`168_regs_448cmem`), not a hash.
- Timings are single runs, not the 3-round interleaved protocol used for fasternet32.
