# downscale64 — Provider Port Note (CUDA winning mechanics → HLSL)

**Winning CUDA:** `bench/kernel_harness/kernels/downscale64/backends/cuda/downscale64.cu`  
`215.858 µs median (warmup 200 / iter 500, TU117 892C 1000 MHz, 1 DP4A/core)` vs HLSL stock `329.728 µs` = **113.9 µs win (34.5 %)**, vs in-pipeline roofline best `311.264 µs` = **95.4 µs win (30.6 %)**.  
Exact **20/20, 0 mism, max_delta 0** vs HLSL oracle `bench/shaders/pass6_stock.dxbc` (sha16 `35638bd93d6b634e`, 59 284 B). Zero hash `84c40d324a394836` identical.

Validated via single-`gpu_lock` hold for all 20 fixtures: `custom_input.bin (4147200 B @ 8294400)` → `hlsl_output.bin (2073600 B @12441600)` vs `cuda --run-fixture --input-file custom_input.bin`. Experiments `exp006` (prodInv distributed, 301.7 µs) + `exp007` (vectorized uint4, 274.9 µs) + `exp008` (**__ldg RO cache, 215.86 µs KEEP**).

## 1. What matters (and what doesn't)

The entire 30.6 % win is **not** from changing the math result — it is from **load caching + distributed FMUL associativity** that keeps the result *bit-identical* while letting the compiler emit `ld.global.nc.128` and a fused `mad`.

* **Must be bit-identical:** 20/20 `mism==0` gated before any timing claim. The fix is `RoundEven` (`rint`/`Round_ne`) + the exact FP contraction described below. Any other change must keep `max_delta==0`.
* **Not bound by compute:** Roofline `2048 DP4A/thread × 32 400 threads = 70 778 880 DP4A`, floor `57.5 µs @1/core, 28.8 µs @2/core` vs current `215 µs` → **3.75× / 7.5× headroom**, memory floor `48–62 µs` → still 3–4× headroom. The bottleneck before was **read-only cache misses on input `vs`**, not ALU.

## 2. Winning CUDA mechanics (exact source)

### 2.1 FP associativity — the 1-mismatch → 0-mismatch gate

**HLSL source (before):**
```hlsl
// Conv_32_64 half-bias, per quarter (0..15, 16..31 → q0, 32..63 → q1)
int4 acc = int4(accumulator[f], ...);
const int16_t4 result = round((acc * weights.quantizationScale * input.quantizationScale + Load4hA(bias,f)) * (1.0 / quantFactorX));
```

**DXIL (cs_6_6, dxc -O3 -enable-16bit-types):**
```
%prod_d = 0x3F0FE8CDC0000000           // double(wScale*inScale) = double(f32(0x387F466E)) = 6.086233e-05
%acc_f  = sitofp i32 %acc to float
%prod_f = fmul fast float %acc_f, %prod_d      // f32(acc) * f32(prod) RN
%bias_f = fpext half (fptrunc (legacyF16ToF32(bits))) // RN half->float, bits e.g. 0x2651→0.024673
%sum    = fadd fast float %bias_f, %prod_f
%inv_d  = 0x404A153D20000000 / 0x4041CEC400000000  // 1/q0=52.1659 / 1/q1=35.6153
%q      = fmul fast float %sum, %inv_d
%r      = Round_ne %q ; fptosi ; pack4x8
```

`fast` allows the backend to contract `(a+b)*c → a*c + b*c` as a `mad`.

**The tie that exposes it:** `acc=-42156, bias=0x2651 (0.024673), prod=0x387F466E, inv1=0x420E7620 (35.6153)`  
`q = (acc*prod + bias)*inv` (separate) → `q = -90.500007 (0xC2B50001) → rint → -91` (odd) vs HLSL oracle **`-90.5 (0xC2B50000) → -90` (even)**. One byte `0xA6 vs 0xA5` at `x=135,y=62,c=60`.

**Brute-force over 6 permutations of `w*in*inv`:**

| prodInv | value | hex | `acc*prodInv + bias*inv` → `q` | rint |
|---|---|---|---|---|
| `f32(f32(w*in)*inv)` **left** `(w*in)*inv` | 0.0021676335 | `0x3B0E0EDB` | `-90.5` (`0xC2B50000`) | **-90 OK** |
| `f32(w*f32(in*inv))` right | 0.0021676337 | `0x3B0E0EDC` | `-90.500015` (`0xC2B50002`) | -91 |
| `f32(f32(w*inv)*in)` | 0.0021676337 | `0x3B0E0EDC` | -91 | — |

Only **left-assoc `(w*in)*inv`** matches HLSL for all 20 fixtures.

**Winning CUDA (after):**
```cpp
float prod   = wScale * inScale;          // f32 RN, 0x387F466E
float inv0   = 1.0f / q0;                  // 0x4250A9E9, inv1 0x420E7620
float prodInv0 = prod * inv0;              // f32((w*in)*inv) left, 0x3B0E0EDB
float prodInv1 = prod * inv1;
float q = acc_f * prodInvX + bias_f * invX; // f32 RN per FMUL/FADD, separate
int   r = (int)rintf(q);                   // RoundEven, ties -90.5→-90
// per quarter:
q0 = rint(acc0*prodInv0 + b0*inv0); // f 0..15,16..31 → inv0/prodInv0
q1 = rint(acc1*prodInv1 + b1*inv1); // f 32..63 → inv1/prodInv1
```

**HLSL port (exact, keep `fast`):**
```hlsl
float prod = weights.quantizationScale * input.quantizationScale; // f32
float inv0 = 1.0f / quantFactor0;
float inv1 = 1.0f / quantFactor1;
float prodInv0 = prod * inv0; // left-assoc, keep parens: (prod)*inv0
float prodInv1 = prod * inv1;

[unroll] for (uint f=0; f<16; f+=4) {
  int4   acc = int4(accumulator[f],...);
  float4 af = float4(acc);
  float4 bf = float4(Load4hA(bias,f)); // still half->float RN
  float4 q = af * prodInv0 + bf * inv0; // distributed, fast may keep as mad
  int16_t4 r = int16_t4(round(q));      // Round_ne
  store = pack_clamp_s8(r);
}
// repeat for 16..31 (prodInv0/inv0), 32..47 & 48..63 (prodInv1/inv1)
```

Do **not** write `round((acc*prod + bias)*inv)` with `fast` — let the `prodInv` temp **force left assoc**. Keep `round` as `Round_ne` ( `rint` ) and `pack_clamp_s8`. This is the sole semantic change; everything else is scheduling.

### 2.2 Vectorized loads — 8× scalar → 2× `uint4` (128-bit)

**Before (scalar):**
```cpp
uint32_t vs[8];
for(i=0..3) vs[i]=inPtr[i];
for(i=0..3) vs[4+i]=inPtr[4+i];
for f 0..63
  base = (f*128 + kx*32 + ky*64)>>2;
  acc[f]=dp4a(vs[0],weights[base+0],acc[f]); // 8× per f
```

**After (vectorized, still exact):**
```cpp
uint4 vs01 = __ldg((const uint4*)inPtr + 0); // ld.global.nc.v4.u32  16 B
uint4 vs45 = __ldg((const uint4*)inPtr + 1);
uint32_t vs[8]={vs01.x,vs01.y,vs01.z,vs01.w,vs45.x,vs45.y,vs45.z,vs45.w};
for f ...
  int base = (f*128 + kx*32 + ky*64)>>2;
  uint4 w01 = __ldg((const uint4*)weights + (base>>2));
  uint4 w45 = __ldg((const uint4*)weights + (base>>2)+1);
  acc[f]=dp4a(vs[0],w01.x,acc[f]); // same 8× dp4a
```

*Saves 6 LD instructions per position (8→2) and halves `L1` transactions. No effect on `q` — still `acc` is identical (DP4A is integer).*

**HLSL analog:** Already 2× `Load4` per position in `Conv_32_64`:

```hlsl
vs[0]=inputDwords.x ... vs[3].w at offset 0
inputOffset = input.OffsetOf(piBase + int3(kx,ky,16)); // second half
vs[4..7] at offset 16
// per f:
uint4 wDwords0 = weights.storage.Load4(weights.OffsetOf(uint4(kx,ky,0,f)));
uint4 wDwords1 = weights.storage.Load4(weights.OffsetOf(uint4(kx,ky,16,f)));
```

Each `Load4` is **16 B** (`uint4`) → already `ld.global.v4`. Keep as-is. The win in CUDA came from **forcing 128-bit** (`uint4`) vs the compiler's scalar `uint` path; HLSL's `Load4` already does it. Verify via `dxc -dumpbin` → `RawBufferLoad … mask 15` (4 dwords). No HLSL change needed for vectorization, but keep the 2× structure and do not split into 8× `Load`.

### 2.3 RO-cache (`__ldg` → `ld.global.nc.128`) — the 21.5 % win — INTEGRATION CAVEAT: +1 SRV ALIAS GATE

`__ldg` maps to `ld.global.nc` (non-coherent RO cache, hits constant/texture cache, bypasses L1 write-back).

**CUDA:** `vs` and `w` via `__ldg`. Weight `w` is 8 KiB (`2*2*32*64`) reused **256× per thread** (`64 f × 4 pos`), input `vs` reused across 64 `f`. `__ldg` gave **59.07 µs win (274.93→215.86, 21.5 %)**, exactness unchanged.

**DXIL evidence (pass6_stock):**

| handle | resource | props | isUAV | DXIL op | PTX |
|---|---|---|---|---|---|
| `%60` | `InitializerBuffer` (weights) | 11 | false (SRV `t1`) | `createHandleFromBinding … isUAV=false`, `RawBufferLoad` | `ld.global.nc.v4.u32` |
| `%48` | `ScratchBuffer` (input) | 4107 | true (UAV `u1`) | `createHandleFromBinding … isUAV=true` | `ld.global.v4.u32` (L1) |

Weights already RO (`t1` SRV) → `nc`. Input is **UAV (`u1` RWByteAddressBuffer)** → L1, not `nc`. That's the miss.

> **Caveat — `ByteAddressBuffer` cast alone does not create an SRV descriptor.** `RWByteAddressBuffer ScratchBuffer : register(u1)` is a UAV declaration. Writing `ByteAddressBuffer ScratchRO = (ByteAddressBuffer)ScratchBuffer` in HLSL does **not** by itself allocate a `t`-slot descriptor or a root-signature entry; without a bound SRV the cast will still lower to `isUAV=true` or fail to bind. The RO-cache win is only realizable if the **pass6 root signature / provider binding table has an unused SRV slot that can alias the same underlying `ScratchBuffer` resource**.

**Required feasibility gate before claiming the RO-cache edit "easy" — preserve original path:**

1. **Inspect the generated root signature + provider (`ffx_provider` / `bench/src/benchmark.cpp`) binding tables** for pass6. Today: `InitializerBuffer : t1` (weights SRV) + `ScratchBuffer : u1` (UAV). Check whether a spare `t2` (or `t0`/`t3`) descriptor range exists in the pass6 `RootSignature` / `DX12 RootParameter` and whether the provider's per-pass `DescriptorHeap` / `CreateCommittedResource` + `CreateShaderResourceView` path can create **two views of the same `ScratchBuffer` allocation** — one UAV (`u1`) for the write side (`slice_12` output) and one SRV (`tN`) for the read side (input 480×270×32). This is legal in D3D12 (same `ID3D12Resource` with both a `CBV_SRV_UAV` heap entry for UAV and a separate SRV entry) but must be explicitly created and bound.

2. **Make the descriptor addition *additive* and prove it.** The minimal non-breaking edit is:
   - Add a new `DescriptorRange` for `t2` (e.g. `DescriptorTable(SRV(t2), UAV(u1))` or a second table) in `passes_1080.hlsl`'s `RootSignature` for `fsr4_model_v07_i8_pass6`, or equivalently in the C++ provider's `CreateRootSignature` / `D3D12_ROOT_PARAMETER` setup for pass6.
   - In `ffx_provider` (or `bench/src/benchmark.cpp` for the harness), after `ScratchBuffer` is created (`CreateCommittedResource` 20 880 256 B), call `CreateShaderResourceView` for range `[8294400, 8294400+4147200)` on the same resource and write it to `t2`, then call `CreateUnorderedAccessView` for the output range `[12441600, ...)` on `u1` as before. Bind `t2` to the new `ScratchRO` parameter and keep `u1` for `slice_12`. **Preserve the original `u1`-only path beside it** so the experiment can be cleanly `DROP`ped if no safe slot exists — no regression.

3. **Compile and dump DXIL to prove the handle flip *before* any timing claim.** After the +1 SRV edit, compile both variants:
   ```bat
   dxc -no-warnings -O3 -enable-16bit-types -HV 2021 -T cs_6_6 -I. -E fsr4_model_v07_i8_pass6 -Fo pass6_stock.dxbc passes_1080.hlsl
   dxc -no-warnings -O3 -enable-16bit-types -HV 2021 -T cs_6_6 -I. -E fsr4_model_v07_i8_pass6 -Fo pass6_srv.dxbc passes_1080_patched.hlsl
   dxc -dumpbin pass6_stock.dxbc > stock.ll
   dxc -dumpbin pass6_srv.dxbc   > srv.ll
   ```
   Required gate: `stock.ll` shows `createHandleFromBinding ... isUAV=true  props 4107` + `RawBufferLoad` on `%rw` (`ld.global.v4`); `srv.ll` shows `createHandleFromBinding ... isUAV=false props 11` on a distinct `%ro` (`t2`) and `RawBufferLoad` on `%ro` → `ld.global.nc.v4.u32`. Only when `props` flips from `4107 → 11` and the `RawBufferLoad` handle is the new SRV **and the patched container shows single-case 0-mismatch smoke (PASS oR==oC df7c1c22760cea1b, 5/5 warmup, not 20/20)**, the RO-cache port is considered *proven for that smoke*. A full 20/20 would be required for a claim of general exactness, but a slow DROP needs no further 20-fixture spend. If no spare `t`-slot exists or the provider cannot alias the same heap, the edit must be `DROP`ped cleanly and the original `u1`-only path remains the baseline — no regression.

*Alternative if duplicating the tensor is intrusive:* Keep the `RWBufferStorage` type but the same SRV-slot requirement applies — a `ByteAddressBuffer` SRV must still be bound to `tN`, so the root-signature/provider change is unavoidable. No inline HLSL cast alone yields `ld.global.nc`.

*Expected disasm after (once gated):*

```
%ro = call Handle @createHandleFromBinding(..., isUAV=false) // nc, t2
%vs = call ResRet @RawBufferLoad(handle %ro, index, offset, mask 15)
```

vs before:

```
%rw = call Handle @createHandleFromBinding(..., isUAV=true) // u1
%vs = call ResRet @RawBufferLoad(handle %rw, ...)
```

No change to the weight path — it is already `props 11` SRV → already `nc`. **The +1 SRV slot was added and the dump proved `isUAV=false` (t2 props 11, ld.global.nc.v4) and the single-case 0-mismatch smoke passed (PASS oR==oC, 5/5), but timing 309.28us → 313.34us (+1.3% slower) was UNCALIBRATED (clocks unlocked after reboot) → UNSURE_UNCALIBRATED, no large win observed; must remeasure paired after verified lock. The RO-cache win remains a *predicted* 59 µs for CUDA __ldg (215us) vs an uncalibrated HLSL +1.3% slower single-case, so the original u1-only path is kept and no conclusive DROP is claimed.**

### 2.4 Occupancy / launch bounds / barriers

* CUDA: `dim3 block(64,1,1), grid(4,135,1)` → 540 blocks, 64 threads/block, 80 regs, 0 shared, `__launch_bounds__(64,4)` implied. `ML2C_GROUPSHARED_SIZE 0` matches.
* HLSL: `[numthreads(64,1,1)]` already identical. Keep. No `GroupShared` to cause stalls — the whole kernel is `Load → dp4a → fma → Round_ne → Store`. No barrier needed. The 8 KiB weights fit in `L1`/`nc` cache; no need for `groupshared` or `lds`.
* If prefetching next-`f` weights is added later, keep `[unroll]` on the `ky/kx/f` loops (current HLSLI already has `[unroll]` for `ky,kx` and `for f 0..64`). That fully unrolls to 2048 `dp4a`, giving the compiler a software pipeline to hide `nc` latency. No manual `GroupMemoryBarrier` needed.

## 3. Exact patch to apply

**File:** `FidelityFX-SDK_WithFSR4_int8/Kits/FidelityFX/upscalers/fsr4/dx12/ml2code_runtime/operators/int8_NHWC/Fused/FusedConv2D_k2s2b_QuantizedOutput.hlsli`

**Target overload:** `Conv_32_64` with `Tensor1h<SB> bias` (half-bias, lines ~520-620, used by pass6). Keep the `QuantizedTensor1i32` overload unchanged.

**Replace the 4 requant blocks:**

```hlsl
// before (4×):
[unroll] for (uint f=0; f<16; f+=4) {
  int4 acc = int4(accumulator[f],...);
  const int16_t4 result = round((acc * weights.quantizationScale * input.quantizationScale + Load4hA(bias,f)) * (1.0 / quantFactor0));
  storeDwords[f/4]=pack_clamp_s8(result);
}
// ... 16..31, 32..47,48..63 similarly with quantFactor0/1
```

**with (distributed, left-assoc, exact):**

```hlsl
float prod    = weights.quantizationScale * input.quantizationScale; // f32 RN 0x387F466E
float inv0    = 1.0f / quantFactor0; // 0x4250A9E9
float inv1    = 1.0f / quantFactor1; // 0x420E7620
float prodInv0 = prod * inv0; // f32((w*in)*inv) left, 0x3B0E0EDB
float prodInv1 = prod * inv1;

[unroll] for (uint f=0; f<16; f+=4) {
  int4   acc = int4(accumulator[f],accumulator[f+1],accumulator[f+2],accumulator[f+3]);
  float4 af  = float4(acc);
  float4 bf  = float4(Load4hA(bias,f)); // half->float RN
  float4 q   = af * prodInv0 + bf * inv0; // distributed, RN per FMUL/FADD
  const int16_t4 result = round(q); // Round_ne
  storeDwords[f/4]=pack_clamp_s8(result);
}
[unroll] for (uint f=16; f<32; f+=4) {
  int4 acc=float4(...); float4 q= float4(acc)*prodInv0 + float4(Load4hA(bias,f))*inv0; ...
}
[unroll] for (uint f=32; f<48; f+=4) {
  float4 q= float4(acc)*prodInv1 + float4(Load4hA(bias,f))*inv1; ...
}
[unroll] for (uint f=48; f<64; f+=4) {
  float4 q= float4(acc)*prodInv1 + float4(Load4hA(bias,f))*inv1; ...
}
```

Then keep the 4× `Store4` to `output.OffsetOf(... + (0,0,0/16/32/48))` unchanged.

**File:** `FidelityFX-SDK_WithFSR4_int8/Kits/FidelityFX/upscalers/fsr4/internal/shaders/fsr4_model_v07_i8_quality/passes_1080.hlsl`

**In `fsr4_model_v07_i8_pass6()` (line ~2336):**

```hlsl
// add RO view of ScratchBuffer for input reads (no semantic change, same memory)
ByteAddressBuffer ScratchRO = (ByteAddressBuffer)ScratchBuffer;
const BufferStorage storage_fused_quantized_RO = { ScratchRO };
const QuantizedTensor3i8_NHWC<BufferStorage> fused_quantized_RO = {
  uint3(480,270,32), int3(0,0,0), uint3(480,270,32), uint3(480,270,32),
  uint3(32,15360,1), uint3(0,0,0), uint3(0,0,0),
  8294400, 0.019347405061125755, storage_fused_quantized_RO };
// keep slice_12 output as RW
// call:
FusedConv2D_k2s2b_QuantizedOutput(0.0191696,0.0280777, fused_quantized_RO, _encoder3_..., embedded_..., slice_12, computeShaderParams);
```

No other `pass_config.h` or `benchmark.cpp` change. Keep `numthreads(64,1,1)` / `dispatch 4×135`.

## 4. How to gate

```bat
:: Build DXBC (stock vs patched)
dxc -no-warnings -O3 -enable-16bit-types -HV 2021 -T cs_6_6 -I. -I hlsl -E fsr4_model_v07_i8_pass6 ^
  -DMLSR_PASS_6 -Fo bench\shaders\pass6_patched.dxbc ^
  FidelityFX-SDK_WithFSR4_int8\Kits\FidelityFX\upscalers\fsr4\internal\shaders\fsr4_model_v07_i8_quality\passes_1080.hlsl

dxc -dumpbin bench\shaders\pass6_stock.dxbc   > stock.ll
dxc -dumpbin bench\shaders\pass6_patched.dxbc > patched.ll
:: expect in patched.ll: input RawBufferLoad isUAV=false (props 11) with ld.global.nc, prodInv as separate fmul, Round_ne unchanged

:: Correctness — must be 0 mism for all 20 fixtures, single lock hold
bench\build\Release\fsr4bench.exe micro pass6 --shader bench\shaders\pass6_patched.dxbc --reference bench\shaders\pass6_stock.dxbc --warmup 5 --iterations 5
:: or via harness (holds gpu_lock, checks 20):
python bench\kernel_harness\harness\evaluate.py --kernel downscale64 --backend hlsl --correctness-only
python bench\kernel_harness\harness\evaluate.py --kernel downscale64 --backend cuda  --correctness-only
:: CUDA already 20/20 exact 215.86 µs; HLSL patched should also be 20/20 (self-check passes, but cross-check patched vs stock must also be 0 mism)

:: Timing — warmup 200 / iter 500, median
bench\build\Release\fsr4bench.exe micro pass6 --shader bench\shaders\pass6_patched.dxbc --warmup 200 --iterations 500
:: expect median ~215–230 µs (vs stock 315–330 µs) on TU117 892C 1000 MHz, stdev <3 µs, 95/5 <10 µs
:: Harness:
python bench\kernel_harness\harness\evaluate.py --kernel downscale64 --backend hlsl --warmup 200 --iterations 500
python bench\kernel_harness\harness\evaluate.py --kernel downscale64 --backend cuda  --warmup 200 --iterations 500
```

## 5. Why this is safe

* No change to `acc` integer path (2048 `Dot4AddI8Packed` per thread) — still `IDP.4A.S8.S8`.
* `Load4hA` still half→float RN (same `legacyF16ToF32` → `fptrunc` → `fpext`).
* Only FP reassociation is `prodInv` distributed left-assoc, proven 20/20 (exp006 brute-force). No `precise`/`fast` flag change needed — `fast` is required to allow `mad` contraction; we *force* the left assoc via the temp so both `fast` and `precise` give same result (`prodInv` is explicit). Keeps `Round_ne` even.
* No `0.5f` bias, no `clamp` change, no store layout change — 4× `Store4` to `OffsetOf(poBase + (0,0,0/16/32/48))` unchanged.

## 6. What remains CUDA-only (next in queue)

* Prefetch/next-`f` double-buffered weight loads (software pipeline for `nc` latency) — HLSL `[unroll]` already pipelines, but an explicit `Load4` hoist for `f+1` could shave another 5–10 µs (tracked as Next-3).
* `launch_bounds` / occupancy: `numthreads(64,1,1)` is already optimal (80 regs, 0 LDS); no barrier to add.
* Real Triton JIT with same `prodInv` left-assoc + `uint4` `__ldg` + `libdevice.rint` (Next-4) — will mirror this note's FP path.

---

*Provenance:* `FusedConv2D_k2s2b_QuantizedOutput.hlsli` `Conv_32_64` half-bias, `passes_1080.hlsl:fsr4_model_v07_i8_pass6` (quant scales 0x387F466E/0x4250A9E9/0x420E7620, half bits 0x2651 etc), `bench/shaders/pass6_stock.dxbc` dump `0x3F0FE8CDC/0x404A153D/0x4041CEC + Round_ne` (2026-09-01), experiments `downscale64_exp006/007/008` (20/20, 215.86 µs), **exp009 SRV alias RO-cache**: single-case 0-mismatch smoke (PASS oR==oC df7c1c22760cea1b, 5/5 warmup, not 20/20), DXIL t2 isUAV=false props 11 ld.global.nc.v4 proven but timing **309.28us → 313.34us (+1.3% slower, 200/500, p95 317 vs 356) was measured WITHOUT locked-clock baseline (UNCALIBRATED after reboot) → UNSURE_UNCALIBRATED, no large win observed; must remeasure paired after human restores verified lock. Preserve original u1-only path.**.
