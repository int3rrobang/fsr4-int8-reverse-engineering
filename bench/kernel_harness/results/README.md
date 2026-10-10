# Results

Raw result files from the author's runs on the GTX 1650 (TU117). This folder is gitignored (`.gitignore` has `results/`), so a clone does not include these files. Each file below is the source for numbers quoted elsewhere in this repo.

## Files

| File | What it holds | Source of truth for |
|---|---|---|
| `status.json` | Fasternet32 status: backends, correctness, and an interleaved timing run | Headline fasternet32 timings (median of 3 interleaved rounds) |
| `cross_backend_diff.json` | Byte-level comparison of HLSL, CUDA, and Triton outputs over 20 cases | Exactness claims between backends |
| `hidden_gold_current.json` | Pass 4 stock vs. unrolled timing, 1000-iteration protocol | Hidden-gold numbers (protocol A) |
| `pass4_hidden_gold_metadata.json` | Same comparison, earlier run | Hidden-gold numbers (protocol B). Not used by the optimizer |
| `model_asset_inventory.json` | Inventory of model weights and passes | Asset list (no timings) |
| `d3d12_microkernel_archive.md` | Notes on the D3D12 microkernel runs and the ±1 residual | Explanation of the CUDA/HLSL difference |

## Fasternet32 timing (pass 4)

Warmup 200, 500 iterations, global GPU lock, 3 s cooldown. Three rounds, with backend order reversed each round.

| Backend | Median (µs) | Round values (µs) | Notes |
|---|---|---|---|
| HLSL (stock, production) | 679.94 | 663.04 / 679.94 / 686.11 | Reference |
| CUDA (SIMT DP4A) | 619.05 | 603.12 / 619.05 / 653.34 | 9.0% faster than HLSL (median) |
| Triton (BLOCK 256) | 539.67 | 520.90 / 539.67 / 552.34 | 20.6% faster than HLSL, 12.8% faster than CUDA |

Use the medians. `status.json` also quotes single-run figures (HLSL 668, CUDA 652, Triton 541 µs). Those single runs are not the headline.

Each median is over only 3 rounds. The round-to-round spread is 23 µs (HLSL), 50 µs (CUDA), and 32 µs (Triton), so the medians are rough.

## Correctness across backends

`cross_backend_diff.json` (aggregate over 20 cases; 82,944,000 output bytes):

- 537 bytes differ in total. The largest difference is 1.
- HLSL and CUDA differ on seeded-random inputs (several seeds). The `ones`, `sequential`, `zero`, and `checker` families are exact.
- CUDA and Triton agree byte for byte on every case the file lists as read. Check the per-case entries before claiming more.
- `d3d12_microkernel_archive.md` attributes the ±1 residual to fast-math reassociation and contraction in the DXIL compiler, not to a logic bug.

## Hidden gold (pass 4, unrolled)

Two runs of the same stock vs. unrolled comparison, with different protocols:

| File | Iterations | Stock (µs) | Unrolled (µs) | Change |
|---|---|---|---|---|
| `pass4_hidden_gold_metadata.json` | (earlier protocol) | 937.98 | 546.82 | -41.7% |
| `hidden_gold_current.json` | 1000 | 650.24 | 380.93 | -41.4% |

The two runs agree on the size of the win (about 41%) but not on absolute time. Quote the protocol with any number.

## Known gaps

- Downscale64 and fasternet64 results live in each kernel's `results_manifest.json`, not here. See `kernels/downscale64/README.md` and `kernels/fasternet64/README.md`.
- The fasternet64 manifest field `cuda.sha16` holds a label (`168_regs_448cmem`), not a hash. Do not treat it as a checksum.
