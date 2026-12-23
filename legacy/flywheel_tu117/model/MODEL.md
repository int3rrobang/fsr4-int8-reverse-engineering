# FSR4 Model Map — TU117 INT8 (Quality)

Source: `fsr-4-breakdown.pdf` Appendix pp3–4 + `FidelityFX-SDK_WithFSR4_int8/Kits/FidelityFX/upscalers/fsr4/internal/shaders/fsr4_model_v07_i8_quality/passes_1080.hlsl` + `ml2code_runtime/operators/int8_NHWC/Fused/*` (authoritative where disagreement).

Machine-readable: `graph.json` (same directory). Inventory: `bench/kernel_harness/results/model_asset_inventory.json`.

## Big picture

```
PRE (feature engineering) → 14-pass neural body → POST (filtering/upscaling)
      7 ch @1920x1080         U-Net 16→32→64→32→16     8 ch @1920x1080 → display RGB
```

- **PRE** reprojects previous output + 4 recurrent states + depth via motion vectors (Raphael-style warped memory). Also computes naive upscaled grayscale + colorfulness. Fused into pass0 kernel for perf (manual fusion per breakdown §3). `pre.hlsl` ≈8 KB.
- **Neural body**: 39-layer U-Net, ~100 k params, 3×3 extents, aggressive stride-2 downscales. Runs at output res (1920×1080 canonical). Quantized INT8 with `QuantizeLinear` / `DequantizeLinear` boundaries.
- **POST** predicts per-pixel oriented Gaussian (h,w,tilt) + temporal blend α + 4 recurrent values (8 outputs). Kernel-prediction network, fused into pass13.

## Pass table (Quality / 1080p logical sizes, from breakdown + HLSL)

| Pass | Name | Op family | Input | Output | Channels | Notes |
|------|------|-----------|-------|--------|----------|-------|
| 0 | Encoder1 Strided Downscale | `FusedConv2D_k2s2b_QuantizedOutput` | 1920×1080×7 | 960×540×16 | 7→16 | k2 s2, fused quant |
| 1 | Encoder2 RB0 | `ConvNextBlock<16>` | 960×540×16 | 960×540×16 | 16 | dw 3×3 + pw 16→32→16, residual |
| 2 | Encoder2 RB1 | `ConvNextBlock<16>` | 960×540×16 | 960×540×16 | 16 | same |
| 3 | Encoder2 Downscale | `FusedConv2D_k2s2b` | 960×540×16 | 480×270×32 | 16→32 | k2 s2 |
| **4** | **Encoder3 RB0** | **`FasterNetBlock<32,1>`** | **480×270×32** | **480×270×32** | **32** | **pilot — partial 3×3 on 16 ch + pw 32→64→32, residual** |
| 5 | Encoder3 RB1 | `FasterNetBlock<32,1>` | 480×270×32 | 480×270×32 | 32 | same |
| 6 | Encoder3 Downscale | `FusedConv2D_k2s2b` | 480×270×32 | 240×135×64 | 32→64 | k2 s2 |
| 7 | Bottleneck RB0 | `FasterNetBlock<64,2>` | 240×135×64 | 240×135×64 | 64 | groups=2 |
| 8 | Bottleneck RB1 | `FasterNetBlock<64,2>` | 240×135×64 | 240×135×64 | 64 | groups=2 |
| 9 | Bottleneck RB2+Up+Skip | `FNB_CT2D_ADD<64,2>` | 240×135×64 + 480×270×32 skip | 480×270×32 | 64→32 | FNB + CT2D k2 s2 + add |
| 10 | Decoder3 RB1 | `FasterNetBlock<32,1>` | 480×270×32 | 480×270×32 | 32 | same as pass4 |
| 11 | Decoder3 RB2+Up+Skip | `FNB_CT2D_ADD<32,1>` | 480×270×32 + 960×540×16 skip | 960×540×16 | 32→16 | FNB + CT2D + add |
| 12 | Decoder2 RB1 | `ConvNextBlock<16>` | 960×540×16 | 960×540×16 | 16 | dw+pw |
| 13 | Decoder2 RB2+Up | `CNB_CT2D` | 960×540×16 | 1920×1080×8 | 16→8 | CNB + CT2D (no skip) |

Repeated families (not 14 unique):

- `ConvNextBlock` — passes 1,2,12 (+ inside 13)
- `FasterNetBlock` — passes 4,5,7,8,10 (primary reusable)
- `FusedConv2D_k2s2b_QuantizedOutput` — passes 0,3,6
- `FNB_CT2D_ADD` — passes 9,11
- `CNB_CT2D` — pass 13

## Tensor/channel progression

16 → 32 → 64 → 32 → 16 → 8 (8 outputs = 3 Gaussian + 1 blend + 4 recurrent). See breakdown’s per-pass `Input`/`Output` above. Weights in `initializers.bin` (89216 B INT8) + embedded `ConstantBufferStorage` for passes 0,3,11,13.

## Quantization

- INT8 NHWC, signed, packed `int8_t4_packed` (uint32 holding 4× int8).
- `quantScale`, `quantizationScale`, `activationScaleFactor`, `quantOutputScale` are float scales passed per invocation (see `FasterNetBlock.hlsli` header + `passes_1080.hlsl` call sites: `0.01539,0.01888,0.01456,0.01719,0.02195` for pass4).
- `dot4add_i8packed(a,b,acc)` is the DP4A primitive (int8×int8 + int32 acc). 32-bit accumulator, rounding `round(acc * scale)`, `pack_clamp_s8` saturates to int8 range.
- Requant between stages: `acc * quantScale0 * weightScale * (1/quantScale1)` → `pack_clamp_s8`.

## Fusion

PRE fused into pass0, POST fused into pass13 per breakdown — explains why `pre.hlsl`/`post.hlsl` are tiny vs scratch-heavy passes. Our harness isolates pass4 alone, so PRE/POST not needed for FasterNet pilot.

## Provenance

- Model architecture, per-pass channels: breakdown.pdf pp2–4 (Appendix).
- Pass4 ↔ `FasterNetBlock<32,1>` mapping: `passes_1080.hlsl: fsr4_model_v07_i8_pass4` → `FasterNetBlock<32,1>(...)` with args above.
- Threadgroup: `numthreads(64,1,1)` for all FasterNet 32/64 (see pass4 HLSL + FasterNetBlock.hlsli SplitWork).
- Scratch offsets: `Fusedquantized__encoder2_...` at `8294400` input, `slice_8` at `12441600` output (both 480×270×32, 4.1 MB), per `passes_1080.hlsl` slice_8 definition.
- Weights: `embedded__encoder3_ResidualBlock_0_body_*` ConstantBufferStorage (576 B k3, 512 B pw_expand, 512 B pw_contract) + biases (float16). Verified in `FidelityFX-SDK_WithFSR4_int8/.../fsr4_model_v07_i8_quality/passes_1080.hlsl`.

## What is NOT needed for pilot

Rebuilding ML2Code/ONNX graph wholesale. The semantic contract for FasterNet32 is self-contained (tensor dims + weight shapes + DP4A semantics + requant/relu/residual) — see `bench/kernel_harness/kernels/fasternet32/CONTRACT.md`.
