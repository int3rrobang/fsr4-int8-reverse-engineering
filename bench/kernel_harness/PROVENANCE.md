# Provenance — `bench/kernel_harness` public snapshot

## Version scope: FSR 4.0.2 ONLY

Everything in this directory predates the 4.1.x campaign (built 2026-08-30/31
against the `fsr4_model_v07` INT8 pilots). Contracts, weights, timings, and
reference outputs are 4.0.2-model artifacts. FSR 4.1.x uses **retrained
checkpoints and a reorganized model graph** — assume nothing here transfers
until re-measured. In particular the headline wins (Triton −20.6% on
fasternet32, CUDA −34.5% on downscale64, both single-run medians pending
interleaved confirmation) are 4.0.2 results.

## Weights (`kernels/*/fixtures/weights/*.bin`)

14/14 files traced to MIT-distributed AMD sources (audit 2026-09-06, master
§29): 8×`w*.bin` are verbatim runs or byte-multiset repacks of the 4.0.2 SDK
`initializers.bin` regions; 7×`b*.bin` are verbatim runs of the SDK
`passes_1080.hlsl` `_bias_dwords` arrays (biases live in HLSL source text, not
in `initializers.bin`). Binaries cannot carry header comments, so AMD's
copyright + permission notice lives in the repo-root `LICENSE` and applies to
these files. `scales.json` files are quantization call-arg floats documented
in each kernel's `CONTRACT.md` §4. Nothing here traces to the unsigned
community 4.0.2b/c binaries.

## Hidden gold

`results/pass4_hidden_gold_metadata.json` + `hidden_gold_current.json` record
our own discovered optimization (explicit 3×3 unroll, −43% gold `69fa9f`),
published here deliberately. Note the asymmetry with the blind-challenge
protocol: `export_challenge.py` still sanitizes gold references when minting
optimizer challenges — publishing the answer and testing rediscovery are
different operations, and this snapshot serves the former.

## Regenerate, don't re-download

Excluded from this snapshot as regenerable or third-party (see rig README for
commands): `results/reference/*` (run `evaluate.py`), `custom_input.bin` and
`hlsl_expected/*` (run `fixtures.py` / `generate_references.py`), `*.dxbc`
(compile with `dxc`), `*.exe` (compile with `nvcc`), `*.venv` (recreate with
`uv`; the known-good spec is `environments/triton/environment.json`),
`triton-turing` (upstream-pinned compiler fork — clone, don't vendor),
GPU-lock state files. `status.json` and experiment logs were scrubbed of
local paths (`<repo>` / `~` placeholders).
