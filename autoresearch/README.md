# FSR 4 Autoresearch (v2 — D3D12 HLSL & Pass-Graph Optimization)

This directory is the workspace for the v2 GPU kernel and pass-graph optimization
loop targeting AMD Vega 8 (`gfx902`) and cross-GPU DirectX 12 execution — primarily
on the 10-pass **FSR 4.1.2 Lite** chain (and applicable to Full 4.1.1/4.1.2).

Unlike the archived 4.0.2 TU117 multi-backend flywheel in
[`../legacy/flywheel_tu117/`](../legacy/flywheel_tu117/) (which graded single
CUDA/Triton/HLSL passes against frozen intermediate scratch tensors), the v2 loop:

- **Compiles and runs directly in HLSL → DXC → DXIL** (zero DLL relink per edit;
  hot-loaded pass graphs via `chain_bench/`).
- **Supports pass fusion** (e.g., folding border-clear epilogues into producers,
  or LDS-halo fusion of consecutive neural passes such as `lite_pass2 + lite_pass3`)
  by grading the end-to-end chain output rather than frozen intermediate passes.
- **Measures with D3D12 per-pass GPU timestamps + interleaved A/B pairs** under
  clock-controlled conditions.
- **Separates two verification tracks:**
  - **Track A (`EXACT`)**: 0 mismatched bytes against the reference oracle.
  - **Track B (`APPROX_FAST`)**: e.g., tile-amortized native FP16 (`v_pk_fma_f16`),
    gated on real-frame PSNR/SSIM, temporal stability (`d_temp`), and `badexp=0`.

## Layout

- `chain_bench/` — hot-reload D3D12 pass-graph runner & per-pass timestamp harness *(next milestone)*
- `tracks/` — candidate shader/graph experiments
- `results/` — append-only `results.jsonl` experiment ledger
