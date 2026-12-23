# Next Reusable Operator Families — Parameterized Sketch

This file sketches how the `fasternet32` pilot generalizes without rebuilding harness.

All families reuse same infrastructure: `CONTRACT.md` + `contract.json` + `fixtures/` + `backends/{hlsl,cuda,triton}/` + `evaluate.py` + `result_schema.py` + `locking.py`.

## Family table (from `model/graph.json` + breakdown)

| Family | Passes | Channels | Groups | Operator | Contract params | Notes |
|--------|--------|----------|--------|----------|-----------------|-------|
| `FasterNetBlock<32,1>` | 4,5,10 | 32 | 1 | `FasterNetBlock` | `C=32 Cp=16 Cm=64` k3 partial + pw 32→64→32 residual | **Pilot — done** (`kernels/fasternet32/`) |
| `FasterNetBlock<64,2>` | 7,8 | 64 | 2 | `FasterNetBlock` | `C=64 Cp=32 Cm=128` k3 partial (32ch) + pw 64→128→64, groups=2 splits channels | Reuse same CONTRACT template, change `C/Cp/Cm` and strides `(64,xx,1,xx)` |
| `ConvNextBlock<16>` | 1,2,12 | 16 | 1 | `ConvNextBlock` | `C=16` dw k3 (16ch) + pw 16→32→16, LayerNorm-ish? | HLSLI `ConvNextBlock.hlsli` 26KB, similar DP4A loops but dw path different |
| `FusedConv2D_k2s2b` | 0,3,6 | 7→16,16→32,32→64 | 1 | `FusedConv2D_k2s2b_QuantizedOutput` | k2 s2 stride2 downscale, quantized output | `FusedConv2D_k2s2b_QuantizedOutput.hlsli`, single conv, no residual |
| `FNB_CT2D_ADD` | 9,11 | 64→32,32→16 | 2,1 | `FNB_CT2D_ADD` | `FasterNetBlock` + `ConvTranspose2D k2s2b` + Add skip | Fused decode: reuse FasterNet contract + add `CT2D` upsample (`FNB_CT2D_ADD.hlsli` 56KB) + skip concat |
| `CNB_CT2D` | 13 | 16→8 | 1 | `CNB_CT2D` | `ConvNextBlock` + `CT2D` | `CNB_CT2D.hlsli` 33KB, final upsample to 8ch (3+1+4) |

## Parameterization

Instead of copying `fasternet32/` 5 times, next iteration should:

- `harness/contract_template.py` — generate `contract.json` from params `{C, Cp, Cm, groups, k, stride, op}` (planned; not yet written)
- `harness/fixtures.py` — already supports `W,H,C` via `manifest.json` versioning; just change dims per family (e.g., `ConvNext16` is `960×540×16`)
- `harness/backend.py` — already kernel-agnostic (`kernel` param); HLSL backend just swaps `pass{N}_stock.dxbc` and `contract.json` scales, CUDA/Triton swap `C` template param.

Example for `fasternet64`:
```json
{
  "kernel": "fasternet64",
  "variant": "FasterNetBlock<64,2>",
  "dimensions": {"W":240,"H":135,"C":64,"Cp":32,"Cm":128},
  "threading": {"numthreads":[64,1,1],"dispatch":[4,135,1]},
  "storage": {"input":{"logicalSize":[240,135,64],"strides":[64,15360,1]},"output":{...}}
}
```

## PRE/POST

Lower priority — texture/temporal semantics (reproject, Catmull-Rom) many `SampleLevel`, `R16G16` velocity, depth dilate — makes CUDA/Triton replication much harder than neural body `int8` DP4A. Deferred until neural families are exact across backends.

## Harness generalization check

- `evaluate.py --kernel fasternet32 --backend hlsl` already takes `--kernel` arg; adding `--kernel fasternet64` requires only new `kernels/fasternet64/CONTRACT.md` + `fixtures/manifest.json` + `backends/cuda/fasternet64.cu` template.
- No rebuild of `harness/` needed — verified by `tests/test_harness.py` which is kernel-agnostic (checks `contract.json` schema, not hardcoded `fasternet32`).

## Provenance

- Family list from `fsr-4-breakdown.pdf` Appendix pp3-4 + `FidelityFX-SDK_WithFSR4_int8/.../Fused/FasterNetBlock.hlsli` (218 KB) vs `ConvNextBlock.hlsli` (26 KB) vs `FNB_CT2D_ADD.hlsli` (56 KB) vs `CNB_CT2D.hlsli` (33 KB) sizes in `model_asset_inventory.json`.
- Next step: pick `ConvNextBlock<16>` (simplest, no groups) as second pilot to validate harness generalization before tackling `FasterNet64` groups=2.
