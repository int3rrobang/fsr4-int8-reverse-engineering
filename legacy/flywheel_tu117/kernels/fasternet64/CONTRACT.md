# FasterNetBlock<64,2> — Semantic Contract (INT8 NHWC)

Version: 1.0.0 — 2026-09-01  
Provenance: `fsr-4-breakdown.pdf` Appendix + `FidelityFX-SDK_WithFSR4_int8/Kits/FidelityFX/upscalers/fsr4/dx12/ml2code_runtime/operators/int8_NHWC/Fused/FasterNetBlock.hlsli` `numFeatures==64 numGroups==2` branch (lines 1690-2200) + `Kits/FidelityFX/upscalers/fsr4/internal/shaders/fsr4_model_v07_i8_quality/passes_1080.hlsl` `fsr4_model_v07_i8_pass7` @ ~18048/22656/30848 + `bench/src/pass_config.h` (`pass7`/`pass8` descriptors) + `bench/data/initializers_quality.bin` weight slices + `bench/shaders/pass7_stock.dxbc` oracle hash `2c68...3a74`. Empirical correctness authoritative where disagreement.

## 1. Identity

- **Kernel:** `fasternet64`
- **Operator family:** `FasterNetBlock<64,2>` — appears in passes 7,8 as `FasterNetBlock<64,2>`, groups=2 splits partial conv channels. Pilot `fasternet32` is `<32,1>` (pass4); this family generalizes to `C=64 Cp=32 Cm=128`.
- **Logical mapping:** `Input 240×135×64 → Output 240×135×64` (Quality 1080p bottleneck; see `graph.json`). All sizes in `(W,H,C)` NHWC, `C` innermost contiguous. Bytes `240*135*64 = 2,073,600` per tensor.
- **Threadgroup:** `numthreads(64,1,1)` / `dispatch 4×135×1` (240/64 ceil 4). `ComputeShaderParams` + `SplitWork` with `workPerTick (1,1,64)` / `perThreadWork` derived from `output.threadGroupSliceSize [64,1,64]`. See `FasterNetBlock.hlsli:workPerTick` + `passes_1080.hlsl: groupStart_slice_14 (64,1,64)`.

## 2. What is computed (implementation-independent)

For each output position `poBase = (x,y)` with `x∈[0,W), y∈[0,H)` produce 64 int8 channels `out[0..63]`:

```
input is int8 NHWC tensor I[W,H,64], signed, packed 4×int8 per uint32.
weights are BufferStorage InitializerBuffer (pass7 offsets 18048/22656/30848; pass8 39040/43648/51840); biases are ConstantBuffer embedded half.

Let C=64, Cp=32 (partial), Cm=128 (mid), groups=2.

Step A — Partial spatial mixing (3×3, partial on first 32ch, grouped 2× (16->16)):
  split I into A = I[...,0:31] (first 32 ch) and B = I[...,32:63] (last 32 ch).
  For each f∈[0,31] (32 output channels of partial conv, grouped):
    acc[f] = 0   // bias added later at requant, not seeded here (half bias via Load4hA)
    for ky∈[0,3), kx∈[0,3):
      if !ValidPosition(input, piBase+ (kx,ky)): continue
      // stage vs: 8 packed values vs[0..7] = Load4(input, piBase+(kx,ky, c*16)) for c in [0,16) step16 doubled? logical load of 32 channels as 8 dwords
      for c∈ group handling: inputIndex = (f>=16)?4:0 selects vs sub-range (first vs last 16)
      // dot: 4 dwords per group (16 bytes) -> 4 dp4a per f
      // weights0 logical [3,3,16,32] strides (16,48,1,144) — 1152 dwords total
  // requant partial result + bias half
  conv_result[f/4] = pack_clamp_s8( round( (acc[4*f ..] * quantScale0 * w0Scale + bias0[f/4]) * (1/quantScale1) ) )
  // then concat: conv_result[0..7] holds requantized partial (32 ch packed), conv_result[8..15] = B directly (packed passthrough)
  // conv_result holds 64 channels as 16 dwords

Step B — Pointwise expand 64 → 128 + bias + requant + ReLU:
  For each m∈[0,127]:
    acc2[m] = 0
    for chunk j∈0..48 step16 (64/16=4 chunks):
      w = weights1[ stored as [1,1,64,128] -> 2048 dwords, strides (64,64,1,64), offset (0,0,j,m) ]
      acc2[m] += dot4(conv_result[chunk/4 ..], w_group) // 4 dp4a per chunk
    // bias half Load4hA(bias1,m) after accumulation (0-initialized accumulator case uses bias as Load, but HLSLI for this branch zero-initializes and adds bias at requant)
    relu_result[m/4] = pack_s8( ReluClampS8( round( (acc2[4*m ..] * quantScale1 * w1Scale + bias1[m]) * (1/activationScaleFactor) ) ) )
  // 128 channels packed as 32×uint32 (relu_result[0..31])
  // Note: accumulator zero init? HLSLI init to 0 then adds bias at requant; equivalent to bias seed.

Step C — Pointwise contract 128 → 64 (no activation yet, bias via half later):
  For each o∈[0,63]:
    acc3[o] = 0
    for j∈0..112 step16 (128/16=8 chunks):
      w = weights2[[0,0,j,o]] // [1,1,128,64] strides (128,128,1,128)
      acc3[o] += dot4(relu_result[j/4 ..], w)
  // acc3 int32[64]

Step D — Residual add + dequant + requant + store (4× 16ch Store4):
  // Uses half biases bias2 via Load4hA
  // Lower half (first 32ch) residual is original input first half scaled by quantScale0
  // Upper half (last 32ch) residual is conv_result second half scaled by quantScale1
  For i∈0..15:   result = acc3[0:15]*w2Scale*actScale + bias2[0:15] + unpack_s8s32(preloadedInputs[0..7])*quantScale0 -> round(*1/outScale0) -> store @0
  For i∈16..31:  result = acc3[16:31]*... + bias2[16:31] + unpack(preloaded[4..7])*quantScale0 -> store @16
  For i∈32..47:  result = acc3[32:47]*... + bias2[32:47] + unpack(conv_result[8..11])*quantScale1 -> store @32
  For i∈48..63:  result = acc3[48:63]*... + bias2[48:63] + unpack(conv_result[12..15])*quantScale1 -> store @48
  // Each store is 4 dwords via Store4 at Output.OffsetOf(poBase + (0,0,off))
```

Residual is **additive skip**: output = contracted path + dequantized input/passthrough. No extra activation after add; clamp via `pack_clamp_s8`. Biases are half `Load4hA` added in float residual before final requant.

## 3. Shapes & layouts

| Tensor | Logical | Storage | Strides (bytes) | Offset pass7 | Offset pass8 | Element type | Packing |
|--------|---------|---------|-----------------|------------|------------|--------------|---------|
| Input `I` | 240×135×64 = 2,073,600 B | **identical** 240×135×16 dwords | (64, 15360, 1) | `12441600` (slice after downscale) | `14515200` (ping-pong) | int8 signed | 4×int8 per uint32 LE |
| Output `O` | 240×135×64 = 2,073,600 B | **identical** | (64,15360,1) | `14515200` (slice_14) | `12441600` (slice_16) | int8 | same |
> **Logical = physical:** Fixtures are `W×H×C` int8 bytes with no padding. On-device `RWByteAddressBuffer` holds same bytes as `uint32` dwords (`4×int8` per dword LE). `OffsetOf` with strides `(64,15360,1)` computes byte offsets for `(x,y,c)` where `c` is logical channels but `storageByteStrides` encodes packing. `base = (y*W + x)*C` packing identical.

| `weights0` | 3×3×16×32 (effective 3×3×32×32 groups=2) | BufferStorage InitializerBuffer | (16,48,1,144) | 18048 (pass7) / 39040 (pass8) | int8 | 4×int8 per dword |
| `bias0` | 32 | ConstantBufferStorage<16> | 2 | 0 embedded | half (float16) | 2 B stride, `Load4hA` |
| `weights1` | 1×1×64×128 | BufferStorage | (64,64,1,64) | 22656 / 43648 | int8 | |
| `bias1` | 128 | ConstantBufferStorage<64> | 2 | 0 | half | |
| `weights2` | 1×1×128×64 | BufferStorage | (128,128,1,128) | 30848 / 51840 | int8 | |
| `bias2` | 64 | ConstantBufferStorage<32> | 2 | 0 | half | |
| Scratch arena | — | 20880256 B | — | — | — | — | `pass_config.h` |

`C` innermost; `OffsetOf(p)=dot(storageByteStrides,p+paddingBegin-threadGroupSliceStart)+threadGroupStorageByteOffset`. NHWC ordering. PaddingBegin/End = (0,0,0).

## 4. Quantization & numeric widths

- **Weights:** int8 signed, per-tensor scale `quantizationScale` float: pass7 `w0 0.005512..., w1 0.005283..., w2 0.005271...`; pass8 `w0 0.003328..., w1 0.005735..., w2 0.005727...` (from `passes_1080.hlsl` descriptors).
- **Activations (I/O):** int8 signed, block scales `quantScale0, quantScale1, activationScaleFactor, quantOutputScale0, quantOutputScale1` are **float** args to `FasterNetBlock<64,2>` call. Pass7 quality1080: `0.01916960, 0.02807777, 0.02192646, 0.02122638, 0.03648017`; pass8: `0.02122638, 0.03648017, 0.02969170, 0.02089688, 0.03844049`. Task oracle is **pass7_stock**; pass8 scales documented for completeness but not for fixtures.
- **Bias:** `Tensor1h` half — 2 B stride, `Load4hA` returns float; added in float residual path (`result = acc*scale + halfBias`).
- **Accumulators:** int32 (`conv_accumulator[32]`, `relu_output[128]`, `conv3_output[64]`), 32-bit signed, no saturation until final `pack_clamp_s8`. DP4A maps to `a0*b0+...+acc` signed.
- **Intermediate requant:** `round((acc*inScale*wScale + biasHalf)*(1/outScale))` where `round` is HLSL `round` = ties to even (`rint`). After requant, `pack_clamp_s8` or `pack_s8(ReluClampS8)` saturates.
- **Float residual path:** `acc3 * w2Scale * activationScaleFactor` is float (fp32), added with `biasHalf` and `unpack_s8s32(input)*quantScale`, then `round(result * 1/quantOutputScale)` → `pack_clamp_s8`.
- **Activation:** `ReluClampS8 = clamp(max(v,0),0,127)` after second requant (and before pack_s8).
- **Rounding / clamping:** `round` (rint even) then clamp to [-128,127] (or [0,127] for ReLU) and pack. Boundary `ValidPosition` skips OOB `(kx,ky)` entirely.

## 5. Spatial / partial convolution detail

- Kernel 3×3, stride 1, padding via `ValidPosition` skip: OOB samples **not accumulated**.
- Partial: only first `Cp=32` channels participate in spatial loop; last 32 channels bypass and go straight to `conv_result[8..15]`. Groups=2 splits the 32->32 spatial into two independent 16->16 grouped convs: output f 0..15 dots only first 16 input chans, f 16..31 dots only next 16. Weight layout `[3,3,16,32]` reflects per-group 16 in, 32 out (2 groups of 16 out).
- Weight load per kx,ky,c,f via `OffsetOf(uint4(kx,ky,c,f))` with strides `(16,48,1,144)`.

## 6. Channel split & concatenation

- Split: `A = I[0:31]`, `B = I[32:63]`.
- Concat: `conv_result = [ requant(PConvGrouped(A)), B ]` — 64 channels packed as 16 dwords (4 per dword). `relu_result` later is 128 channels not split.

## 7. Pointwise expand / contract

- Expand: `1×1` Conv `64 → 128`, per output channel iterates over 4 chunks of 16 channels (`64/16`) with 4×Load4 per chunk (via `OffsetOf(0,0,j,i)`).
- Contract: `1×1` Conv `128 → 64`, iterates over 8 chunks of 16 channels, similarly 4×Load4 each.

## 8. Residual

- Add: `output[...,0:31]  = dequant(conv3) + unpack(I[...,0:31])*quantScale0`
- Add: `output[...,32:63] = dequant(conv3) + unpack(B_requant? conv_result[8..15])*quantScale1`
- Bias half added in same float result before final requant; no additional norm.

## 9. Integer / DP4A / packing semantics

- **Packed:** `int8_t4_packed` = `uint32` holding 4× signed int8 LE (byte0=c, byte1=c+1...). `Load4i8A` / `Store4`.
- **DP4A:** `dot4add_i8packed(a,b,acc)=acc+Σ int8(a_i)*int8(b_i)` signed, 32-bit acc. Maps to DXIL `Dot4AddI8Packed` / `__dp4a`.
- **Unpack:** `unpack_s8s32(packed) → int4` sign-extends each byte to 32-bit.
- **Pack:** `pack_clamp_s8(int4)` : clamp [-128,127] pack; `pack_s8(ReluClampS8(...))` for ReLU path.
- **Rounding:** HLSL `round` = `rint` ties to even; CUDA `rintf`, Triton `libdevice.rint`. Verified against DXBC oracle.

## 10. Boundary & threading

- Per-thread work: `SplitWork(output.threadGroupSliceSize [64,1,64], numThreads(64), (1,1,64))`. Each thread handles 1×1×64 elements; early `ValidPosition(output, poBase)` continue.
- Spatial OOB via `ValidPosition(input, piBase+(kx,ky))` skip.
- No `groupshared` for this kernel (`ML2C_GROUPSHARED_SIZE 0` for pass7/8).
- Output stores are `Store4` of `uint4` dwords (4 packed values) to global scratch; 4 stores of 16 channels each.

## 11. Implementation neutrality

Implementation and scheduling choices are not part of the semantic contract. The contract describes what is computed; correctness is independent of scheduling.

## 12. Provenance

- Model dims/channels: `fsr-4-breakdown.pdf` Appendix Pass7/8 → `[240,135,64]`, `[3,3,16,32]` etc, plus `pass_config.h` pass7/8 descriptors.
- FasterNet semantics groups=2: `FasterNetBlock.hlsli` `numFeatures==64 && numGroups==2` branch (1690-2200) — intra vs `weightsOffset` grouping `f>=16?4:0`, ReLU path, residual 4-store.
- Pass7 wiring/scales/strides/offsets/Initializer offsets: `passes_1080.hlsl: fsr4_model_v07_i8_pass7` (numthreads, slice_14, weights descriptors 18048/22656/30848, call args 0.01916...).
- Pass8 offsets/scales: `passes_1080.hlsl: fsr4_model_v07_i8_pass8` (39040/43648/51840, 0.02122...).
- Packing/Offset math: `globals.hlsli:OffsetOf`, `storage.hlsli`, `tensor_int8.hlsli`.
- Residual float mix: `FasterNetBlock.hlsli` Store4 blocks `bias Half + unpack*scale`.
- **UNKNOWNs:** bias tie handling already normalized to half; `round` TieEven documented; overflow fits int32.

## 13. Reproduction note

An independent implementation (CUDA/Triton) consuming same packed inputs `240×135×64` int8 (2,073,600 B), same weight dwords (Initializer slices + embedded half biases) with same `quantizationScale`s, same 5 scales, and implementing §2 exactly (including `ValidPosition` skips, groups=2 staging, `rint`+`pack_clamp_s8` semantics) must produce **byte-identical** `240×135×64` output (2,073,600 B) per fixture. Oracle is HLSL DXBC via `fsr4bench.exe micro pass7 --shader pass7_stock.dxbc` (or pass8 for alternative). See `kernels/fasternet64/fixtures/`.

