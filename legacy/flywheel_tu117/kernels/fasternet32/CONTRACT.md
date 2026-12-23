# FasterNetBlock<32,1> — Semantic Contract (INT8 NHWC)

Version: 1.0.0 — 2026-08-30  
Provenance: `fsr-4-breakdown.pdf` Appendix + `FidelityFX-SDK_WithFSR4_int8/Kits/FidelityFX/upscalers/fsr4/dx12/ml2code_runtime/operators/int8_NHWC/Fused/FasterNetBlock.hlsli` (218 KB, template `<numFeatures,numGroups>`) + `Kits/FidelityFX/upscalers/fsr4/internal/shaders/fsr4_model_v07_i8_quality/passes_1080.hlsl` (`fsr4_model_v07_i8_pass4` @ ~157761) + `bench/src/pass_config.h` (`pass4` descriptor). Empirical correctness authoritative where disagreement.

## 1. Identity

- **Kernel:** `fasternet32`
- **Operator family:** `FasterNetBlock` — appears in passes 4,5,10 as `FasterNetBlock<32,1>` and 7,8 as `<64,2>`, 9,11 as `FNB_CT2D_ADD`. Pilot is pass4 (`Encoder3 ResidualBlock_0`).
- **Logical mapping:** `Input 480×270×32 → Output 480×270×32` (Quality 1080p canonical; see `graph.json`). All sizes in `(W,H,C)` with NHWC layout, `C` innermost contiguous.
- **Threadgroup:** `numthreads(64,1,1)` / `dispatch 8×270×1` (480/64=8). `ComputeShaderParams` + `SplitWork` with `workPerTick (1,1,32)` / `perThreadWork` derived from `output.threadGroupSliceSize`. See `FasterNetBlock.hlsli:workPerTick` + `passes_1080.hlsl: groupStart_slice_8 (64,1,32)`.

## 2. What is computed (implementation-independent)

For each output position `poBase = (x,y)` with `x∈[0,W), y∈[0,H)` produce 32 int8 channels `out[0..31]`:

```
input is int8 NHWC tensor I[W,H,32], signed, packed 4×int8 per uint32.
weights/bias per layer are ConstantBufferStorage (embedded dwords) — not InitializerBuffer for pass4.

Let C=32, Cp=16 (partial channels), Cm=64 (mid channels).

Step A — Partial spatial mixing (3×3, partial on first half):
  split I into A = I[...,0:15] (first 16 ch) and B = I[...,16:31] (last 16 ch) conceptually.
  For each f∈[0,15] (16 output channels of partial conv):
    acc[f] = bias0[f]                     // int32 seed (see §4)
    for ky∈[0,3), kx∈[0,3):
      if !ValidPosition(input, piBase+ (kx,ky)): continue   // zero-pad / skip OOB
      for c∈0..12 step 4 (Cp/4 =4 groups):
        vs = Load4i8A(input, piBase + (kx,ky,c))   // 4×int8 packed
        w  = Load4i8A(weights0, (kx,ky,c,f))        // weights0 logical [3,3,16,16]
        acc[f] = dot4add_i8packed(vs, w, acc[f])   // 4-lane int8 dot + int32 acc
  // requant partial result
  conv_result[f/4] = pack_clamp_s8( round( acc[4*f .. 4*f+3] * quantScale0 * w0Scale * (1/quantScale1) ) )
  // then concat: conv_result[0..3] holds requantized partial (16 ch packed), conv_result[4..7] = B directly (packed passthrough)

Step B — Pointwise expand 32 → 64 + bias + requant + ReLU:
  For each m∈[0,63]:
    acc2[m] = bias1[m]
    for g∈0..7 (32/4=8 packed inputs):
      w = weights1[ stored as [1,1,32,64] -> 512 dwords, offsets via OffsetOf([0,0,g*4?]) ]
      acc2[m] += dot4(conv_result[g], w_group)
    relu_result[m/4] = pack_clamp_s8( Relu( round( acc2[4*m ..] * quantScale1 * w1Scale * (1/activationScaleFactor) ) ) )
  // 64 channels packed as 16×uint32 (relu_result[0..15])

Step C — Pointwise contract 64 → 32 (no activation yet):
  For each o∈[0,31]:
    acc3[o] = 0   // bias added later at residual, not here
    for g∈0..15 (64/4=16 groups, loaded as 4×uint32 per 16 channels):
      w = weights2[[0,0,g*16 .. , o]]  // [1,1,64,32]
      acc3[o] += dot4(relu_result[g], w)
  // acc3 is int32[32] — not yet requanted

Step D — Residual add + dequant + requant + store:
  For i∈0..7 step packed (lower half 0..15):
    pre = unpack_s8s32(preloadedInputs[i/4])    // first 16 ch of original input, unpacked to int4
    // preloadedInputs holds I[...,0:15] packed (loaded before conv to preserve for residual)
    float4 result = acc3[4*i ..] * w2Scale * activationScaleFactor
                  + Load4(bias2,i) * bias2Scale   // bias2 is half/float16 or int32-quantized; provenance notes discrepancy
                  + pre * quantScale0
    quantized = round( result * (1/quantOutputScale0) )
    storeDwords[i/4] = pack_clamp_s8(quantized)
  Store4(output, (x,y,0), storeDwords)   // first 16 channels

  For i∈16..31 similarly:
    residual = unpack_s8s32(conv_result[i/4]) * quantScale1   // second half: conv_result already holds B requanted? but residual uses conv_result directly
    float4 result = acc3[4*i ..] * w2Scale * activationScaleFactor + bias2*scale + residual
    quantized = round(result * (1/quantOutputScale1))
    storeDwords[(i-16)/4] = pack_clamp_s8(quantized)
  Store4(output, (x,y,16), storeDwords)
```

Residual is **additive skip**: output = contracted path + original input (first half scaled by `quantScale0`, second half by `quantScale1` after its own requant). No extra activation after add; clamp via `pack_clamp_s8`.

## 3. Shapes & layouts

| Tensor | Logical | Storage | Strides (bytes) | Offset (pass4) | Element type | Packing | Provenance |
|--------|---------|---------|-----------------|----------------|--------------|---------|------------|
| Input `I` | 480×270×32 = 4,147,200 B logical | **identical** — 480×270×8 dwords (8×4 B) = 4,147,200 B physical | (32, 15360, 1) | `threadGroupStorageByteOffset 8294400` + `dot(groupStart,(32,15360,1))` | int8 signed | 4×int8 per uint32 `int8_t4_packed` little-endian (byte0 = c, byte1=c+1, …) | `passes_1080.hlsl: Fusedquantized__encoder2_...` @8294400 |
| Output `O` | 480×270×32 = 4,147,200 B logical | **identical** — same physical packed | (32,15360,1) | `12441600` (slice_8) | int8 | same | `passes_1080.hlsl: slice_8` |
> **Logical = physical:** Fixtures are `W×H×C` int8 bytes (4,147,200 B) with no extra padding or channel padding. On-device `RWByteAddressBuffer` holds the same bytes as `uint32` dwords (`4×int8` per dword, little-endian). `OffsetOf` with strides `(32,15360,1)` computes byte offsets for `(x,y,c)` where `c` is in logical channels but `storageByteStrides` already encodes the 4-per-dword packing. `bench/kernel_harness/fixtures/custom_input.bin` and `harness/fixtures.py:make_input_bytes` emit exactly this layout; HLSL `Load4i8A`/`Store4` round-trip it byte-identically. Do not add implicit padding, alignment, or channel-major reordering.
| `weights0` | 3×3×16×16 | 3×3×16×16 | (16,48,1,144) | 0 (embedded `ConstantBufferStorage<576>`) | int8 | 4×int8 per dword | `embedded__encoder3_ResidualBlock_0_body_spatial_mixing_partial_conv_weight...` |
| `bias0` | 16 | 16 | 2 | 0 (`ConstantBufferStorage<8>`) | **half (float16)** in pass4 file, but HLSLI loads via `Load4i32` — see §4 UNKNOWN | — | `embedded_encoder3_..._bias` |
| `weights1` | 1×1×32×64 | same | (32,32,1,32) | 0 (`<512>`) | int8 | | `embedded__..._pw_expand...` |
| `bias1` | 64 | 64 | 2 | 0 (`<32>`) | half | | |
| `weights2` | 1×1×64×32 | same | (64,64,1,64) | 0 (`<512>`) | int8 | | `embedded__..._pw_contract...` |
| `bias2` | 32 | 32 | 2 | 0 (`<16>`) | half | | |
| Scratch arena | — | 20880256 B | — | — | — | — | `GetScratchSize Res_1920_1080` / `pass_config.h: 20880256` |

`C` is innermost; `OffsetOf(p) = dot(storageByteStrides, p + paddingBegin - threadGroupSliceStart) + threadGroupStorageByteOffset`. NHWC ordering despite `p.xyzw` WHCN comment in `globals.hlsli:OffsetOf`. PaddingBegin/End = (0,0,0) for these tensors.

## 4. Quantization & numeric widths

- **Weights:** int8 signed, per-tensor scale `quantizationScale` (float): `w0Scale=0.005027..., w1Scale=0.004323..., w2Scale=0.004300...` for pass4 (from `passes_1080.hlsl` ConstantBuffer descriptors). Packing: 4 int8 per uint32 little-endian.
- **Activations (I/O):** int8 signed, block scales `quantScale0, quantScale1, activationScaleFactor, quantOutputScale0, quantOutputScale1` are **float** arguments to `FasterNetBlock<32,1>` call. For pass4 quality 1080: `0.015390855260193348, 0.018884973600506783, 0.014567121863365173, 0.017191138118505478, 0.021955177187919617` (see `passes_1080.hlsl: FasterNetBlock<32,1>(0.01539...)`).
- **Bias:** Declared as `Tensor1h` (float16 half) in `passes_1080.hlsl` (2 B stride) but HLSLI template for `int8_NHWC/Fused/FasterNetBlock.hlsli` uses `Load4i32` + `bias2.quantizationScale` in final residual. **UNKNOWN / provenance conflict:** file says half, HLSL operator expects `QuantizedTensor1i32` with `quantizationScale`. Empirically exact — treat bias as **int32 accumulators added before requant**; actual stored half bits reinterpreted via `Load4hA` vs `Load4i32` may differ per layer. Marked UNKNOWN; oracle (DXBC) is ground truth. Do not guess.
- **Accumulators:** int32 (`int conv_accumulator[16]`, `relu_output[64]`, `conv3_output[32]`), 32-bit signed, no saturation until final `pack_clamp_s8`. DP4A maps to `a0*b0 + a1*b1 + a2*b2 + a3*b3 + acc` with signed 8×8→32.
- **Intermediate requant:** `round(acc * inScale * wScale * (1/outScale))` where `round` is HLSL `round` (ties to even? HLSL spec round half away? Mark UNKNOWN — use DXBC oracle). After requant, `pack_clamp_s8` saturates to `[-128,127]` and packs.
- **Float residual path:** `acc3 * w2Scale * activationScaleFactor` is float (fp32), added with `bias*scale` and `unpack_s8s32(input)*quantScale`, then `round(result * 1/quantOutputScale)` → `pack_clamp_s8`.
- **Activation:** `Relu = max(v,0)` applied after second requant, before `pack_clamp_s8` (see `relu_result` loop). No leaky/sqrSwish here.
- **Rounding / clamping:** `round` then `pack_clamp_s8` (clamp to int8). Exact tie-breaking and NaN/Inf not applicable (int path). Boundary `ValidPosition` skips OOB `(kx,ky)` entirely; no zero-pad insertion beyond skipping dot.

## 5. Spatial / partial convolution detail

- Kernel 3×3, stride 1, padding via `ValidPosition` skip: OOB samples are **not accumulated** (not zero-padded in arithmetic; just omitted dot). `piBase = poBase.xy - (1,1)`.
- Partial: only first `Cp=16` channels participate in spatial loop; last 16 channels bypass spatial and go straight to `conv_result[4..7]` (loaded as `inputDwords` then stored verbatim before requant). This is the FasterNet “PConv” partial channel trick.
- Weight layout for spatial: `[kx,ky,c,f]` where `c` groups of 4, `f` output channel. Load via `Load4i8A(weights0, uint4(kx,ky,c,f))`.

## 6. Channel split & concatenation

- Split: `A = I[0:15]`, `B = I[16:31]`.
- Concat: `conv_result = [ requant( PConv(A) ), B ]` — 32 channels packed as 8 dwords (4 per dword). `relu_result` later is 64 channels not split.

## 7. Pointwise expand / contract

- Expand: `1×1` Conv `32 → 64`, per output channel iterates over 8 packed input groups (`32/4`) with two `Load4` batches (0 and 16 offsets) — matches HLSL `Load4(weights1.OffsetOf(0,0,0,i))` + `OffsetOf(0,0,16,i)` each giving 4 dwords.
- Contract: `1×1` Conv `64 → 32`, iterates over 16 groups in steps of 16 channels / 4 dwords per iteration.

## 8. Residual

- Add: `output[...,0:15] += I[...,0:15] * quantScale0` (dequantized input) after contract requant; `output[...,16:31] += B_requant * quantScale1`. Bias added in same float result before final requant.
- No additional norm. Exact integer/float mixing is as in §2 Step D.

## 9. Integer / DP4A / packing semantics

- **Packed:** `int8_t4_packed` = `uint32` holding 4× signed int8 little-endian (byte0 = c, byte1=c+1,...). Verified via `tensor_int8.hlsli: Load4i8A returns (int8_t4_packed) storage.Load1`.
- **DP4A:** `dot4add_i8packed(a,b,acc) = acc + Σ_i int8(a[byte i]) * int8(b[byte i])`, signed, 32-bit acc. Maps to DXIL `Dot4AddI8Packed` / `IDP.4A.S8.S8` on TU117. **No unsigned path here.**
- **Unpack:** `unpack_s8s32(packed) → int4` sign-extends each byte to 32-bit.
- **Pack:** `pack_clamp_s8(int16/int4) → int8_t4_packed` : `round` already done, then clamp each lane to [-128,127] and pack.
- **Rounding:** HLSL `round` ties behavior UNKNOWN; use oracle DXBC for exact.

## 10. Boundary & threading

- Per-thread work: `SplitWork(output.threadGroupSliceSize, numThreads(64), (1,1,32))`. Each thread handles `perThreadWork` elements; early `if (!ValidPosition(output, poBase)) continue;`.
- Spatial OOB via `ValidPosition(input, piBase + (kx,ky))` skip.
- No `groupshared` for this kernel (`ML2C_GROUPSHARED_SIZE 0` for pass4).
- Output stores are `Store4` of `uint4` dwords (4 packed values) to global scratch.

## 11. Implementation neutrality

- Implementation and scheduling choices are not part of the semantic contract. The contract describes what is computed; correctness is independent of how the computation is scheduled for any target.

## 12. Provenance

- Model dims/channels: `fsr-4-breakdown.pdf: Appendix Pass4` → `[480,270,32]`, `[3,3,16,16]` etc.
- FasterNet semantics: `FidelityFX-SDK_WithFSR4_int8/.../Fused/FasterNetBlock.hlsli: FasterNetBlock<32,1>` branch (lines ~1-200 for 32 case).
- Pass4 wiring/scales/strides/offsets: `passes_1080.hlsl: fsr4_model_v07_i8_pass4` (numthreads, slice_8 @12441600, weights descriptors, call args).
- Packing/Offset math: `globals.hlsli:OffsetOf`, `storage.hlsli`, `tensor_int8.hlsli`.
- Residual float mix: `FasterNetBlock.hlsli: Store4(output.OffsetOf(po), storeDwords)` blocks.
- **UNKNOWNs:** bias exact type/scale, tie-breaking of `round`, `dot4add` overflow undefined (but fits int32), precise half bias decoding. Flagged; oracle DXBC is authoritative — do not guess.

## 13. Reproduction note

An independent implementation (CUDA/Triton) consuming same packed inputs, same weight dwords (same `quantizationScale` floats), same 5 scales, and implementing §2 exactly (including `ValidPosition` skips, `round`+`pack_clamp_s8` semantics) must produce **byte-identical** `480×270×32` int8 output (4,147,200 B) for every fixture. Use HLSL DXBC via `fsr4bench.exe` as oracle (see `kernels/fasternet32/fixtures/`).
