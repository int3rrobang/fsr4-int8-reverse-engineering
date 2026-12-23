# FusedConv2D_k2s2b_QuantizedOutput<32->64> — Semantic Contract (INT8 NHWC, stride-2 downscale)

Version: 1.0.0 — 2026-09-01  
Provenance: `fsr-4-breakdown.pdf` Appendix + `FidelityFX-SDK_WithFSR4_int8/Kits/FidelityFX/upscalers/fsr4/dx12/ml2code_runtime/operators/int8_NHWC/Fused/FusedConv2D_k2s2b_QuantizedOutput.hlsli` (Conv_32_64 half-bias branch) + `Kits/FidelityFX/upscalers/fsr4/internal/shaders/fsr4_model_v07_i8_quality/passes_1080.hlsl` (`fsr4_model_v07_i8_pass6` @ ~2324) + `bench/src/pass_config.h` (`pass6` descriptor) + measured correctness via `fsr4bench.exe micro pass6` with stock DXBC `bench/shaders/pass6_stock.dxbc` (sha16 35638bd93d6b634e, 59284 B). Empirical correctness authoritative where disagreement. Roofline: 2048 DP4A/thread, 70778880 total, ~57.5us compute floor @1200MHz 1 DP4A/core, 28.8us @2/core, 62.5us memory floor @100GB/s.

## 1. Identity

- **Kernel:** `downscale64`
- **Operator family:** `FusedConv2D_k2s2b_QuantizedOutput` — appears as passes 0,3,6 in Appendix; pilot is pass6 (`Encoder3 DownscaleStridedConv2x2 32->64`, k2s2 stride-2 downscale, quantized output, no residual). `FusedConv2D_k2s2b` is the single-conv downscale family, distinct from `FasterNetBlock` which adds partial+pw+residual.
- **Logical mapping:** `Input 480×270×32 → Output 240×135×64` (Quality 1080p canonical; see `graph.json` + `passes_1080.hlsl` slice_12). All sizes in `(W,H,C)` with NHWC layout, `C` innermost contiguous. Stride 2 exactly halves spatial dims (480/2=240, 270/2=135).
- **Threadgroup:** `numthreads(64,1,1)` / `dispatch 4×135×1` (240/64 rounded up =4, 135/1=135). `ComputeShaderParams` + `SplitWork(output.threadGroupSliceSize=[64,1,64], numThreads=[64,1,1], workPerTick=[1,1,64])` → perThreadWork = (1,1,64) → each thread handles one output pixel `(x,y)` and all 64 channels. Total launched 34560 threads, valid 32400, 2160 idle OOB. See `FusedConv2D_k2s2b_QuantizedOutput.hlsli:workPerTick` + `passes_1080.hlsl: groupStart_slice_12 (64,1,64)`.
- **Variant:** `Conv_32_64` with half bias (Tensor1h, 64 half values). The generic template has int32 bias overload; pass6 uses half (bias added as float after acc scaling).

## 2. What is computed (implementation-independent)

For each output position `poBase = (x,y)` with `x∈[0,240), y∈[0,135)` produce 64 int8 channels `out[0..63]`:

```
input is int8 NHWC tensor I[480,270,32], signed, packed 4×int8 per uint32 LE.
weights is int8 NHWC tensor W[2,2,32,64], signed, 4×int8 per uint32 LE, strides [32,64,1,128] bytes.
bias is half[64] (float16 LE, 2B stride).
quant scales: inputScale=0.019347405061125755, weightScale=0.0031457620207220316, quantFactor0=0.019169600680470467 (for ch 0..31), quantFactor1=0.028077777475118637 (for ch 32..63).

For each f∈[0,63]:
  acc[f] = 0
  for ky∈[0,2), kx∈[0,2):
    piBase = (poBase.x*2 + kx, poBase.y*2 + ky, 0)   // stride-2 unpadded, no ValidPosition skip (exact 2x)
    // load 8 packed input dwords for this kx,ky:
    vs[0..3] = Load4(input, piBase + (0,0,0))   // first 16 channels packed as 4 dwords
    vs[4..7] = Load4(input, piBase + (0,0,16)) // second 16 channels
    // dot for this f:
    w0 = Load4(weights, (kx,ky,0,f))   // 4 dwords covering c 0..15
    acc[f] = dot4add_i8packed(w0.x, vs[0], acc[f])
    acc[f] = dot4add_i8packed(w0.y, vs[1], acc[f])
    acc[f] = dot4add_i8packed(w0.z, vs[2], acc[f])
    acc[f] = dot4add_i8packed(w0.w, vs[3], acc[f])
    w1 = Load4(weights, (kx,ky,16,f)) // c 16..31
    acc[f] = dot4add_i8packed(w1.x, vs[4], acc[f])
    acc[f] = dot4add_i8packed(w1.y, vs[5], acc[f])
    acc[f] = dot4add_i8packed(w1.z, vs[6], acc[f])
    acc[f] = dot4add_i8packed(w1.w, vs[7], acc[f])
  // requant with bias (half):
  // acc[f] is int32 sum of 4*8=32 dp4a? Actually 4 positions *8 =32 dot contributions, each 4-lane
  for each output quarter:
    // f 0..15 and 16..31 map to quantFactor0, 32..63 to quantFactor1
    float q = ( (float)acc[f] * inputScale * weightScale + half_to_float(bias[f]) ) * (1.0 / quantFactorX)
    quantized[f] = pack_clamp_s8( round(q) )   // round = HLSL RoundEven, clamp [-128,127], pack LE

Store as 4× Store4:
  Store4(output, poBase + (0,0,0),  quantized[0..15] packed as 4 dwords)
  Store4(output, poBase + (0,0,16), quantized[16..31] packed)
  Store4(output, poBase + (0,0,32), quantized[32..47] packed)
  Store4(output, poBase + (0,0,48), quantized[48..63] packed)

No residual, no extra activation, no halo/sampler.
```

No `groupshared`, `ML2C_GROUPSHARED_SIZE 0` for pass6.

## 3. Shapes & layouts

| Tensor | Logical | Storage | Strides (bytes) | Offset | Element type | Packing | Provenance |
|--------|---------|---------|-----------------|--------|--------------|---------|------------|
| Input `I` | 480×270×32 = 4,147,200 B logical | identical — 480×270×8 dwords (8×4 B) = 4,147,200 B physical | (32, 15360, 1) | `threadGroupStorageByteOffset 8294400` + `dot(groupStart,(32,15360,1))` | int8 signed | 4×int8 per uint32 LE (byte0=c, byte1=c+1, …) | `passes_1080.hlsl: fused_quantized_NHWC__encoder3_..._output_0 @8294400`, `groupStart_slice_6` |
| Output `O` | 240×135×64 = 2,073,600 B logical | identical — 240×135×16 dwords (16×4 B) = 2,073,600 B physical | (64, 15360, 1) | `12441600` (slice_12) | int8 | same | `passes_1080.hlsl: slice_12 @12441600` |
| `weights` | 2×2×32×64 = 8,192 B logical | same | (32,64,1,128) | `9856` in InitializerBuffer (BufferStorage) | int8 signed | 4×int8 per dword, strides encode kx,ky,c,f ordering | `passes_1080.hlsl: _encoder3_..._weight offset 9856`, `HLSLI Conv_32_64` |
| `bias` | 64 | 64 | 2 | 0 (ConstantBufferStorage<32> =32 dwords=128 B) | half float16 LE | 2 half per dword LE | `embedded_encoder3_..._bias_dwords[32]` |
| Scratch arena | — | 20880256 B | — | — | — | — | `GetScratchSize Res_1920_1080` / `pass_config.h: 20880256` |

Logical = physical for I/O: fixtures are raw int8 bytes with no padding. On-device `RWByteAddressBuffer` holds same bytes as `uint32` dwords. `OffsetOf(p) = dot(storageByteStrides, p + paddingBegin - threadGroupSliceStart) + threadGroupStorageByteOffset`. NHWC ordering. PaddingBegin/End = (0,0,0).

## 4. Quantization & numeric widths

- **Weights:** int8 signed, per-tensor scale `weightScale=0.0031457620207220316` (float). Packing 4 int8 per uint32 LE.
- **Input:** int8 signed, scale `inputScale=0.019347405061125755` (float) stored in `QuantizedTensor3i8_NHWC` descriptor.
- **Bias:** half float16 per channel (64 half values, comment-verified via file header floats e.g. `0xad94=-0.08716`). Loaded via `Load4hA(bias, f)` as float16→float32, added after `acc*inScale*wScale`.
- **Output quantFactors:** `quantFactor0=0.0191696...` for channels 0..31, `quantFactor1=0.0280777...` for 32..63. Final `quantized = round( (acc*inScale*wScale + biasHalf) * (1/quantFactor) )`.
- **Accumulators:** int32 (`int accumulator[64]`), signed, no saturation until final pack. DP4A maps to `acc + Σ int8(a_i)*int8(b_i)` signed.
- **Intermediate requant (exact FP association):** HLSL source is `q = round((acc * wScale * inScale + biasHalf) * (1.0 / quantFactor))` with `acc` as float. DXIL for pass6 (cs_6_6, dxc -O3 -enable-16bit-types) shows `sitofp acc -> fmul fast prod 0x3F0FE8CDC (w*in) -> fadd fast biasHalf (legacyF16ToF32->fptrunc->fpext) -> fmul fast inv 0x404A153D (1/q0) / 0x4041CEC4 (1/q1) -> Round_ne`. With `fast`, the backend contracts `(acc*prod + bias)*inv` to the distributed form `acc*prodInv + bias*inv` where `prod = f32(wScale*inScale) = 0x387F466E`, `inv0 = f32(1/q0)=0x4250A9E9, inv1=0x420E7620`, `prodInv = f32(prod*inv)` left-assoc `(w*in)*inv = 0x3B0E0EDB` for q0 (vs right 0x3B0E0EDC which gives -90.500015). The left-assoc `prodInv` with `acc*prodInv + bias*inv` as separate `f32` FMULs with RN gives the tie at `acc=-42156,bias=0x2651(0.024673)` exactly `q=-90.5 -> rint -> -90` (even), while separate `(acc*prod + bias)*inv` gives `q=-90.500007 -> -91`. Brute-force over 6 permutations of `w*in*inv` proves only left-assoc `(w*in)*inv` matches HLSL 20/20. Use `float prod = wScale*inScale; float inv = 1.0f/q; float prodInv = prod*inv; float qf = acc*prodInv + bias*inv; int r = (int)rintf(qf);` with RN for each FMUL/FADD.
- **Rounding:** HLSL `round` → `rintf`/`libdevice.rint` RoundEven (ties to even, -90.5 -> -90). Pilot fasternet32 used same. Oracle DXBC `Round_ne` authoritative.
- **Clamping:** `pack_clamp_s8` saturates each lane to [-128,127] then packs LE.
- **No groupshared / no halo / no sampler**.

## 5. Spatial / stride / halo

- Kernel 2×2, stride 2×2, no padding (Unpadded Case). `piBase = poBase.xy * (2,2)`. Input dims exactly 2× output dims, all `kx,ky` accesses in-bounds; no `ValidPosition` check (unlike FasterNetBlock k3). Weight logicalSize.y/x =2, total DP4A 2048 per thread.
- Weight layout for spatial: `[kx,ky,c,f]` with strides `[32,64,1,128]` bytes; `c` groups of 4 per dword.

## 6. Channel & packing

- Input: 32 channels → 8 dwords per pixel (vs[0..7]).
- Output: 64 channels → 16 dwords per pixel, stored as 4× Store4 of 4 dwords each.

## 7. Single conv — no residual

- Unlike FasterNetBlock, this is a single fused conv with no skip, no pw stages, no ReLU, no preloadedInputs. Only bias add before final requant.

## 8. Residual / activation

- None. Only `round` + `pack_clamp_s8`.

## 9. Integer / DP4A / packing semantics

- **Packed:** `int8_t4_packed` = `uint32` 4× signed int8 LE.
- **DP4A:** `dot4add_i8packed(a,b,acc)=acc+Σ_i int8(a[byte i])*int8(b[byte i])` signed, 32-bit acc. Maps to DXIL `Dot4AddI8Packed` / `IDP.4A.S8.S8` on TU117.
- **Unpack not needed on output** (direct pack).
- **Half load:** `Load4hA(bias,f)` unpacks 4 half values via `Unpack4h` little-endian.

## 10. Boundary & threading

- Per-thread work: `SplitWork([64,1,64], [64,1,1], [1,1,64])` → each thread does `poBase = workOffset + (x,y,0)` with `workOffset = groupStart + groupThreadID*perThreadWork`. Early `if (!ValidPosition(output, poBase)) continue;` skips OOB threads (2160 idle).
- Input OOB not needed (stride-2 exact).
- Stores are `Store4` to global scratch at calculated `Output.OffsetOf(poBase + channelOffset)`.

## 11. Implementation neutrality

Implementation and scheduling choices are not part of the semantic contract. The contract describes what is computed; correctness is independent of how the computation is scheduled for any target.

## 12. Provenance

- Model dims/channels: `fsr-4-breakdown.pdf: Appendix Pass6` → `240,135,64` + `2,2,32,64` + `64,32,2,2,64->32`? Actually breakdown lists 32->64 downscale.
- Semantics: `FidelityFX-SDK_WithFSR4_int8/.../Fused/FusedConv2D_k2s2b_QuantizedOutput.hlsli` `Conv_32_64` half-bias branch + `FusedConv2D_k2s2b_QuantizedOutput` dispatch wrapper (lines ~500-800).
- Pass wiring/scales/strides/offsets: `passes_1080.hlsl: fsr4_model_v07_i8_pass6` (slice_12, fused_quantized input @8294400, weight offset 9856, bias half array, call args 0.019169...,0.02807...).
- Packing/Offset math: `globals.hlsli:OffsetOf`, `storage.hlsli`, `tensor_int8.hlsli: Load4i8A, dot4add_i8packed, pack_clamp_s8, Load4hA`.
- Roofline: `bench/results/pass_rooflines.json` entry 6 (2048 DP4A/thread, 57.5us compute floor 1/core, 28.8us 2/core, 62.5us memory).
- UNKNOWNs flagged §4; oracle DXBC is ground truth.

## 13. Reproduction note

An independent implementation (CUDA/Triton) consuming same packed inputs (4147200 B at offset 8294400), same weight bytes (8192 B at initializer offset 9856, scale 0.003145...), same bias half bytes (128 B), same scales (inputScale 0.019347..., quantFactor0/1 0.019169.../0.02807...), and implementing §2 exactly (including stride-2 piBase, DP4A loops, `rintf RoundEven` + `pack_clamp_s8` semantics, 4× Store4 layout) must produce byte-identical `240×135×64` int8 output (2,073,600 B) for every fixture. Use HLSL DXBC via `fsr4bench.exe micro pass6 --shader bench/shaders/pass6_stock.dxbc` as oracle (see `kernels/downscale64/fixtures/`). Provenance: half-bias variant validated against file comment floats; weight offset 9856 from passes_1080.hlsl; scales from same call.

## 14. Oracle & stock provenance

- Stock DXBC: `bench/shaders/pass6_stock.dxbc` (59284 B, sha16 `35638bd93d6b634e`, sha256 derived via `fsr4bench`). Obtained from published SDK container via `challenge_cuda` extraction pattern (same as pass4_stock proven extraction). Hash documented for reproducibility.
- Patched DXBC: `bench/shaders/pass6_patched.dxbc` (69620 B) exists for delta measurement but not oracle.
- No additional initializer beyond `initializers.bin` offset 9856 for weights; bias embedded as ConstantBuffer.

## 15. Optimization guard

Do not claim exactness without 20/20 byte-identical gate vs oracle; log Inexact/Approximate otherwise.
