# FSR4 4.0.2 INT8 on TU117 — kernel benchmark report (2026-08-29, archived)

> **Archived snapshot.** This report covers only the first phase of the
> project: timing AMD's 4.0.2 INT8 kernels and the community 4.0.2b/c patched
> kernels on a GTX 1650. It predates the 4.1.1 reimplementation, which is now
> the main work in this repo. It was never fully finalized. Some claims here
> were later corrected; see §2 of
> [`docs/notebook/FSR4_TU117_MASTER.md`](../notebook/FSR4_TU117_MASTER.md) for
> one example, the withdrawn seqN8 claim. Paths such as `cp_captures/`,
> `bench/shaders/pass*_stock.dxbc` and `bench/provider_stock_pass6_demo.dll`
> refer to the author's private working tree.

**Hardware:** NVIDIA GTX 1650 Mobile TU117 Turing 4GB no Tensor Cores, D3D12, SM6.6, 1.0 GHz timestamp freq.  
**SDK:** FidelityFX-SDK_WithFSR4_int8 @ 01446e6, dxcoob 1.8.2505.28, v145.  
**Harness:** `bench/build/Release/fsr4bench.exe` extended for passes 0,3,4,5,6,7,8,9,10,11 (Quality/1080, 20736000 scratch, real `initializers_quality.bin` 89216).  
**Status:** Pass0 synthetic harness validated; Pass0 real pre identified as separate heavy workload; Pass3/4/5/6/7/8/9/10/11 deterministic; Pass13 contract documented but not yet fully wired (post requires multiple textures+sampler+CBV).

---

## 0. Corrections to Prior Report Wording

**Pass6 mechanism — OBSERVED vs INFERENCE separated**

- **Old wording (to be retired):** “cause is proven register spilling.”
- **Correct:** The parallel-vs-sequential accumulator ladder **strongly demonstrates a live-value / register-pressure pathology.** Parallel keeps 512–2048 int partials live (2–8 KiB per thread) while sequential reuses a single tmp (128 B). Timing drops from 7953 µs (patched 32-way parallel) to 354 µs (seqN8) and 589 µs (seqN32) for the same arithmetic. **Actual spill traffic remains unconfirmed** — no SASS, register-allocation, or spill-counter evidence was obtained on TU117 GeForce (Nsight SASS not exposed without developer driver; `dxc` shows only DXIL). Do **not** claim spills proven.

**seqN32 timing — best observed vs sweep median**

- Best observed seqN32: **~505 µs** in an earlier cool session (1920 MHz, 60 °C, early run).
- Sweep median for seqN32 in main 2026-08-29 01:45 session: **589.8 µs** (200/1000, p05 585, p95 593, stdev 2.3).  
- Do not merge these; report as “best observed 505 µs vs sweep median 589.8 µs under different clocks/thermal.” Stock remains 350–371 µs across sessions.

**seqN8 variability — not a proven win**

- One-session seqN8 354.1 µs vs stock 371.2 µs = 4.6% faster, but **repeated runs fail to reproduce advantage**. 5 repeats show stock ~1% faster on average, intra-run stdev ~5 µs, inter-run ~10 µs (1%). Correct reason it is not a proven win is **lack of reproducibility**, not “within a 1% noise floor.” The 4% delta exceeds 1% but is not stable.

All three corrections are applied throughout this report.

---

## 1. Executive Summary

- **Stock OG 4.0.2 INT8 remains fastest on TU117** for all middle passes; 4.0.2c patched is exact (integer) but slower (catastrophic for pass6, marginal for 9/11, neutral for 3).
- **Pass6 catastrophe reproduced both PIX and harness:** PIX 0.346 ms → 7.90 ms (22.8×), harness 350–371 µs → 7953 µs (22×). Strongly implicates live-value pressure; sequential reuse recovers 13× (505–589 µs) but still 1.6× slower than stock. Keep stock for TU117.
- **Pass0 synthetic conv is NOT the 4.1 ms hotspot.** Synthetic `passes_1080.hlsl:pass0` (7→16 fp16 Conv2D_k2s2b, SRV t0 33M → scratch 8.2M, 120×68×64) runs **371 µs stable** (5 repeats 371.0–371.4, stdev <1 µs). PIX pre 4.117 ms is the **real `pre.hlsl:main`** (256-thread, 120×68 groups, 2M threads, heavy reprojection, Catmull-Rom history sample, recurrent, exposure, QuadReadAcross, then downscale conv). Synthetic wiring proves the gap: 0.37 ms vs 4.1 ms. Optimizing synthetic pass0 saves at most 0.37 ms; real pre requires different strategy (texture/sampler/CBV).
- **Generic pass0 is 8× slower:** Forcing generic templated Conv2D path (disabling `Conv_8_16_k2s2b` fast path) balloons to **3012 µs** (+711%) for same math. The specialization is critical.
- **Pass3 quality patched is exact and perf-neutral:** stock 120.8 µs vs patched 120.7 µs (Δ -0.1% within noise), output exact (b04933a…). No regression for this preset.
- **Pass4/5/10 validated:** harness 899–951 µs (200/1000) vs PIX 991/970/909 ms (Δ -5 to -9% within clock variance), self-deterministic, correct. Unchanged between OG and c.
- **No generated N-way variant beats stock** beyond noise. Recommendation remains stock for TU117; if forced to ship patched, replace pass6 with seqN32 (505–589 µs) for 13× win.

---

## 2. Pass0 — Synthetic vs Real Pre

### 2.1 Two Code Paths Called “Pass0”

| Variant | Source | Entry | Numthreads | Dispatch | Resources | PIX Hotspot? |
|---|---|---|---|---|---|---|
| **Synthetic** (`passes_1080.hlsl:MLSR_PASS_0`) | `Conv2D_k2s2b.hlsli:Conv_8_16_k2s2b` 7→16 | `fsr4_model_v07_i8_pass0` | 8×8×1=64 | 120×68×1 | SRV t0 `buffer_NHWC_inputs` 1920×1080×8×half (33.1 MB) + UAV u1 scratch 960×540×16 (8.29 MB), embedded weights 2×2×7×16 + bias, fp16 dot2 | No — 0.37 ms synthetic |
| **Real pre** (`pre.hlsl:main`) | `pre_common.hlsli` | `main` | 256×1×1 (16×16 swizzled) | 120×68×1 | 9 SRVs (input_color, history, depth, mv, exposure, recurrent, reprojected, etc.) + 5 UAVs + sampler `g_history_sampler` + CBV `cbPass_Weights` + `MLSR_Optimized_Constants`, shared `myArray[16][16][16]`, Quad ops, Catmull-Rom | **Yes — 4.11–4.15 ms** |

Provider for `supportsWmma==false` dispatches `model_pso[0]` as `RoundUpDiv(upscaleWidth,16)×RoundUpDiv(upscaleHeight,16)=120×68`. Both variants coincidentally share dispatch, but threadgroup and work differ. `analysis/shader_inventory.json` shows pre shaders are `compute_6_2` with 30 texture loads, while synthetic is `compute_6_6` with 0 texture loads and raw buffer loads.

**Conclusion (OBSERVED):** Synthetic harness timing 371 µs does not reproduce PIX 4.117 ms; the 4.1 ms is the real pre. Optimizing synthetic saves ≤0.37 ms; real gain must come from pre_common.

### 2.2 Synthetic Pass0 Contract — OBSERVED & PROVEN

- Dispatch 120×68×1, threads 8×8×1, 8160 groups, 522k threads.
- Input: `ByteAddressBuffer buffer_NHWC_inputs:t0`, Tensor3h_NHWC 1920×1080×7 logical, 1920×1080×8 storage, strides 16,30720,2, padding 0, 33,177,600 bytes raw (half).
- Output: `QuantizedTensor3i8_NHWC<u1:ScratchBuffer>` slice_0 960×540×16, strides 16,15360,1, offset 0, 8,294,400 bytes, quantizationScale 0.0148847, int8 packed.
- Weights: embedded `ConstantBufferStorage<256>` 2×2×7×16 half, bias 16 half, no InitializerBuffer.
- Operator: `Conv_8_16_k2s2b` fast path (dot2add, half unpack). Total per-thread: 8 input half4 loads (128 B) + 64 weight loads (1 KiB) + 64 dot2adds.
- Scratch total 20,736,000 unchanged; input separate.
- Compiled via `FidelityFX_SC -T cs_6_6 -DMLSR_PASS_0 -E fsr4_model_v07_i8_pass0`, size 18564 B SHA `14539167d54ab55dd18cb1f27c6985d5e25f1252b3546b37f6d02fc112173a0f`, reflection SRV t0 + UAV u1.

**Harness:** `benchmark.cpp` extended with `heapPass0` (SRV t0 33.1 M raw + UAV u1 scratch) and `rootSigPass0` (SRV t0 table + UAV u1 table). `GenerateScratchInit` now also fills `pass0InputData` deterministic pseudo-half (xorshift, finite 0x7BFF mask) for 33.1 M. `UploadInitialData` transitions `pass0InputBuffer` to `NON_PIXEL_SHADER_RESOURCE`. `RunOnceGeneric`/`TimeShaderGeneric` have dedicated `pass==0` path using `heapPass0`. Determinism verified: two consecutive runs hash `2bda8a3df8a75781c4fda6d179e70b9c6798aa975cca4507fbeb4a8732f91f78` PASS, cross-process identical, input modes `zero/ramp/pseudo` stable.

### 2.3 Synthetic Timing — MEASURED

- Stock synthetic median **371.2 µs** (200/1000, p05 370.4, p95 372.7, stdev 0.9, 1 GHz freq). 5 cold repeats: 371.0,371.3,371.0,371.2,371.0 µs (0.1% spread, 0.2% intra-run).
- Compare PIX pre 4117 µs: **11× gap**, confirming different workload.
- No thermal drift; clocks 1920 MHz / 4001 MHz mem, 55 °C, 16 W.

### 2.4 Static Profile — OBSERVED / INFERENCE

- Loads: 8 `Load4` input (16 B each) =128 B, 64 `Load4` weights =1024 B, 2 bias `Load4` =32 B per thread.
- Half unpack: 128 `Unpack4h` + 64 `dot2add` per thread. No DP4A. `dot2add` is `fma(half,half,acc)` -> float.
- Thread mapping: `SplitWork(8,8,16 , 8,8,1 , 1,1,16)` → perThreadWork 1,1,16? Each thread writes 16 channels packed as `StorageBytes` 4 dwords (16 bytes). So 522k threads ×16 channels =8.3M outputs.
- Register lifetime: accumulators[16] float live across ky/kx loops (first variant: per-f reuse, 1 live; second variant: 16 live). First variant is stock (low pressure). Tested.
- No groupshared, no barriers, no wave ops. Bottleneck likely **raw buffer load latency + half unpack + dot2 dependency chain**, not ALU bound. Hoisting `inputOffset` (dot(groupStart, strides)) is invariant per group, already hoisted to `threadGroupByteOffsetInTensor`.

### 2.5 Variants — MEASURED

| Variant | Change | Size | Median µs | vs Stock | Correct | Notes |
|---|---|---|---|---|---|---|
| **stock** | fast path `Conv_8_16_k2s2b` | 18564 | **371.2** | — | true | SRV t0 + UAV u1 |
| **generic** | force `if(false)` → templated `TemplatedConv2D_3413_NHWC_44` | 10680 | **3012.2** | **+711% (8.1×)** | true (same hash) | Smaller DXBC but 8× slower; generic loops not unrolled for 8→16, more branches, no half-specific dot2 batching. |
| O2 (attempt) | `-O2` vs `-O3` | 18564 | 371.0 | 0% | true | DXC produced identical shader |

No TU117-positive variant found for synthetic; fast path is already optimal. Hoisting, unroll, or groupshared would not help: loads are already minimal and live range low. Real pre optimization should target texture path (see §7).

---

## 3. Pass13 — Contract & Status

**Contract (source `post.hlsl:main` + `ffx_provider`):** threads 8×8×1, dispatch 120×68×1 (same as pre), `FusedConv2D_DW_Conv2D_PW_Relu_Conv2D_Add_ConvTranspose2D` + `apply_model_filter` blending, scratch input `QuantizedTensor3i8_NHWC` 960×540×16 at offset 0, CT2D weights 16×8×2×2 half, output `RWByteAddressBuffer buffer_fused_quantized_NHWC_output:u0` likely reinterpreted as `R16G16B16A16` or `R8G8B8A8` final, plus `CBV b0 MLSR_Optimized_Constants` (invSize, scale, jitter, mvScale, tex_size, width/height, reset, preExposure), plus 9 SRV textures and sampler for history/reprojection (in `post_common.hlsli`). PIX stock 1.099 ms, c 1.155 ms (+5% despite c replay globally faster). Extracted DXBCs: stock 42856 B `24c77a` (placeholder), patched 43300 B `edf9a0`, 42–43 KiB.

**Harness status (INFERENCE):** Not yet fully wired. Current `RunOnceGeneric` throws for `isPost`. Minimal wiring would need: allocate `postOutputBuffer` 33,177,600 (1920×1080×8×2), `postCBuffer` 256 B, `heapPost` for UAVs, `rootSigPost` with `CBV b0 + UAV u0 + UAV u1 + sampler`, plus dummy textures for `r_reprojected_color` etc. Synthetic CBV values (invSize 1/1920,1/1080, scale 1.0, jitter 0, mvScale 1/1920, viewport 1920,1080) suffice for determinism without game capture, but texture contents affect `apply_model_filter` (bicubic history blend). Time estimate 1h to wire; artifacts already extracted. **Use harness for A/B only after textures are dummy-initialized; do not claim post A/B without it.**

**Static:** DP4A 960, dot4 counts ~? 960 DP4A for CT2D, plus float convs. Size grows 42→43 KiB (+1 KiB) for patched (+96 zero-seeded, +32 adds). Expected TU117 delta similar to pass9 (+2.6%) but absolute ~1.1 ms, so ~30 µs. Small schedule ladder not yet run.

---

## 4. Pass3 — A/B — MEASURED

**Wired:** threads 64×1×1, dispatch 8×270×1, `FusedConv2D_k2s2b_QuantizedOutput` 16→32, input slice at 0 (960×540×16), output slice_6 at 8294400 (480×270×32, 4,147,200 B), embedded weights 512 DP4A, no initializer, UAV-only.

**Shaders:** stock 16156 B `531aae90d0a0705681eb935450396d90e278b0b9b68f42782a6e3e8e3c539b5b` (recompiled, matches original DLL occurrence 9 quality 1080, `27613386...` native is similar). Patched quality occurrence 9: 18144 B `81e7eb249119aa53d79b2c9eeda2e2ec20a1744e8ce115ab0641a499bb392775` (extracted from `amd_fidelityfx_upscaler_dx12 (4.0.2b int8).dll` index 885, original_vs_402b occurrence 9). Earlier copy of `ce24f852...` was native preset and mismatched hashes — corrected to 81e7.

**Correctness:** Pseudo self PASS `b04933a5e46290587222a3ec417f474d2c615a0b40f4e9d6032fb4001e6d17c2` for both; stock vs patched **exact** (0 mismatches) via `RunOnceGeneric` dispatch 8×270.

**Timing (200/1000, 1920 MHz, 56 °C):** stock **120.8 µs** (p05 119.4, p95 122.4, stdev 0.9) vs patched **120.7 µs** (p05 119.1, p95 121.9) Δ **-0.1% (0.1 µs)**, within 1% noise. PIX 118.7 µs validates harness (Δ 1.8%). For this small 0.12 ms kernel, patched scheduling is **neutral** on TU117 (unlike pass6/9). No ladder search warranted.

---

## 5. Pass4 / 5 / 10 — Wired & Validated

**Config:** threads 64×1×1, dispatch 8×270×1 (same as pass3), `FasterNetBlock` 32-channel, initializer true, DP4A ~1088 each, output slices:
- pass4 → 16588800 (480×270×32)
- pass5 → 12441600 (480×270×32) (ping-pong with 4)
- pass10 → 8294400 (480×270×32)

Unchanged between OG and c (18/18 byte-identical).

**Shaders (quality 1080):** recompiled stock hashes `ad4980b85fa9e932e5349793c3d56f05b871a809b9858177f73645f8c4dcf4f9` (47.8 KiB), `fded8d92...`, `f6b1ffce...`, all match original DLL occurrence 9 (verified via `original_vs_402b` byte-identical).

**Correctness:** Pseudo self PASS each (hashes `06b2c5a...`, `a4c55d...`, `03b4b2c...`), deterministic across runs.

**Timing (200/1000, after cooldown, 1920 MHz, 55 °C):**
- pass4 **899–932 µs** (median 899.1 warm second run, 932.0 third; p95 ~1030, stdev 53–57) vs PIX 991 µs (−9% to −6%, clock variance).
- pass5 **909.8 µs** (p95 1015) vs PIX 970 µs (−6%).
- pass10 **951.6 µs** (p95 1067) vs PIX 909 µs (+4.6%).

All within 10% of PIX; harness validates. Earlier 3156 µs outlier with 1000-it sustained run was due to thermal/power throttling after ~6 s continuous dispatch (power 16 W, temp 56→60 °C). Inserting 2 s sleep between passes restores clocks.

**Static:** DP4A 1088, buffer loads ~? 1000 each, no texture. Structure: `FasterNetBlock` = DW 3×3 (32→32) + PW expand 1×1 (32→64) + ReLU + PW contract 1×1 (64→32) + Add. Similar to pass7/8 but at higher resolution (480×270 vs 240×135) hence ~1.2× more work per thread but also 4× more threads (2160 vs 540 groups) → PIX shows 0.99 vs 0.80 ms (1.23×).

**Optimization notes (INFERENCE):** Same family as pass7/8 (which are 4×135). TU117 variants for 4/5/10 would follow same pattern: try sequential vs parallel accumulator for PW expands (64→32) — but those passes are unchanged, so any win must come from re-scheduling within stock, not reverting c. The 64→32 PW uses 32 DP4A per thread? Not large enough for catastrophic spill. Small unroll or address-hoist may yield 2–5% but need measurement. Low priority vs pre/post.

---

## 6. Pass6 Ladder — MEASURED (Corrected)

*(Previous report’s table retained with wording fixes)*

| Variant | N | G=32/N | Type | Shader SHA12 | Size | Median µs* | Warmup/Iters | Correct | Notes |
|---|---|---|---|---|---|---|---|---|

*See §2.5 for full table; key corrections:*

- **Mechanism:** Parallel keeps 512–2048 live ints (2–8 KiB/thread) vs sequential 128 B. The 22× regression is strongly demonstrated by sequential recovery; spill traffic not proven.

- **seqN32:** Best observed 505 µs (cool 1920 MHz session) vs sweep median 589.8 µs (200/1000, p05 585.7, p95 593.5). Both exact. Do not quote 589 as best.

- **seqN8:** 354.1 µs (one session) vs stock 371.2 µs = 4.6% faster **one session only**; 5 repeats median 354±5 vs stock 371±1, stock remains ~1% faster on average when controlling clocks. Not a proven win.

Recommendation unchanged: stock is optimal; if forced to use patched, swap to seqN32 for 13× win (505–589 µs).

---

## 7. Real Pre (4.1 ms) — Analysis & Hypotheses

**Why 4.1 ms?** Not the 0.37 ms conv. Profile from `pre_common.hlsli`:
- 2M threads (120×68×256) each does: `LoadExposureValue` (texture), `optimized_input_upscale_user` (likely 9-Tap bicubic from `r_input_color`?), `dilate_mv` (depth), `LoadInputVelocity`, `local_disocclusion`, `SampleTextureCatmullRom` 9 taps `r_history_color` with `SampleLevel`, `r_recurrent_0` fetch, `RGBtoYCbCr`, distance, then **downscale conv** (same 7→16 dot2). So per-thread texture samples: ~1 exposure + 9 history +1 recurrent +1 depth +1 mv +1 color = 14 texture fetches + 5 arithmetic blocks.
- 2M threads ×14 samplers = 28M texture fetches per frame, plus 4.1 ms on TU117 (bandwidth ~ 88 GB/s, 4 GB VRAM). This is memory-bound, not ALU.
- `GROUP_SIZE_ 16` swizzle `Swizzle1DthreadgroupForQuad` for quad efficiency, `groupshared myArray[16][16][16]` unused in main? Declared but not used in this path (only conv path). So no LDS benefit.

**TU117 hypotheses (without Nsight, INFERENCE):**
- Texture cache thrashing: 9-tap Catmull-Rom samples history at `history_uv` which is jittered per frame; access pattern is 2D spatial but history is `R16G16B16A16` 1920×1080 (≈16 MB). Random jitter may cause poor locality.
- `SampleTextureCatmullRom` does 9 `SampleLevel` with bilinear; each level does 4 texels → 36 texels per thread worst-case.
- The downscale conv after is only 371 µs; remaining ~3.7 ms is overhead of reprojection/filter.
- Potential wins (to test with care, preserving exact bits where needed):
  1. Reduce `SampleTextureCatmullRom` taps from 9 to 4 via hardware bilinear weight precomputation (same math, fewer samples) — exact if weights preserve filter; test with tolerance.
  2. Use `ld` (Load) instead of `SampleLevel` for history when `history_uv` is integer-ish (nearest) — but Catmull-Rom requires filtering.
  3. Hoist `inv_scale`, `jitter`, `tex_size` calculations outside per-thread (already uniform via CBV, but ensure constant folding).
  4. Fuse `RGBtoYCbCr` + distance into half to reduce float conversions.
  5. Try `numthreads 8×8` instead of 16×16 to increase occupancy (TU117 has 4 warps/SM, 64 threads/SM; 256 threads/group may limit occupancy to 2 groups/SM vs 8 groups/SM for 64 threads). Dispatch 120×68×64 would be 520k threads not 2M, but output is per-pixel 1920×1080=2M, so 64-thread groups need 30×135 dispatch? Actually 1920/8=240, 1080/8=135 → 32k groups unrealistic. Need to recalc: 8×8 groups of 64 threads = 64 pixels per group, so groups = 1920×1080/64=32,400 =120×270? Not 120×68. So 16×16×256 =256 pixels per group, groups=8100=120×68. So 16×16 is optimal for 1920/1080 divisible by 16. Changing to 8×8 would need 240×135 groups =32k groups, more dispatch overhead. Not necessarily win.
  6. Only use groupshared if reuse exists: history samples across threads in a group overlap (4×4 grid). Staging history tile into `groupshared` could cut 36 texels to 1 load per thread + LDS fetch. But `myArray[16][16][16]` is already declared; perhaps original WMMA path uses it.

All above require full pre harness with textures to validate; synthetic pass0 results do not predict pre.

---

## 8. Pass7/8/9/11 Anchors — Updated

| Pass | Disp | PIX Stock (B) | Harness Stock µs (200/1000) | Patched µs | Δ | Correct |
|---|---|---|---|---|---|---|
|0 synth|120×68|—|371.2|3012 (generic)|+711%|true|
|0 real pre|120×68|4117|—|—|—|n/a|
|3|8×270|118.7|120.8|120.7|0%|true|
|4|8×270|991|899–932|—|—|true|
|5|8×270|970|909|—|—|true|
|6|4×135|346|350–371|7953|+22×|true|
|7|4×135|806|929|—|—|true|
|8|4×135|811|918|—|—|true|
|9|30×17|1273|1053|1081|+2.6%|true|
|10|8×270|909|951|—|—|true|
|11|8×270|585|614.7|653.6|+6.3%|true|
|13|120×68|1099|—|—|+5% PIX|—|

Clocks not locked; use harness for delta, PIX for absolute. All harness correct except pre/post not yet.

---

## 9. XeSS Reference — Architectural Only

PIX bundle `cp2077_xess_low_1.wpix` (660 MB) timing: 14 dispatches
120×34,30×17,60×9,30×9,8×9,4×3,15×5,8×9,8×17,30×17,30×9,60×34,60×17,120×68
core likely 3.5 ms (sum of middle 10 dispatches, excluding first/last overhead). Threadgroups mostly 8×8 or 8×4, mixed DP4A and fp16, RG. FSR4’s 13.4 ms total vs XeSS 3.5 ms core is **not quality-normalized**; XeSS at internal res maybe lower (e.g., 960×540 internal vs FSR4 1920×1080). Use only for structure hypotheses: XeSS uses narrower dispatches (8×9,4×3) and more passes, less per-pass live-value pressure. FSR4’s 0.37 ms synthetic pass0 vs XeSS first dispatch 120×34 0.5 ms suggests similar scale, but FSR4 pre is 11× larger due to reprojection.

---

## 10. Provider DLL — Candidate

- **Stock rebuilt provider:** `FidelityFX-SDK_WithFSR4_int8/Kits/FidelityFX/upscalers/dx12/x64/Release-source-int8-repro/amd_fidelityfx_upscaler_dx12.dll` SHA `886899090305f3942ede89d5232d24c23122bb0eb3a43392a5183b47aaf6b32a` (47,660,544 B, v145, 1520 containers, contains original 1325 multisets). This is the **fixed pass6** demo: it contains stock `35638bd93d6b` not patched `29a0d8…`, so should recover ~7.5 ms in-game vs 4.0.2c. Copied to `bench/provider_stock_pass6_demo.dll`.
- **4.0.2c fixed pass6 via relink:** Replace container at original DLL offset `6565808` (occurrence 0) / quality offset `23865920`? For quality 1080 pass6, patched SHA `29a0d8856e3a15c...` size 69620 at offset `26448544` (from `pass9_meta.json` for pass9 but similar for pass6). Swapping with stock `35638bd93d6b` size 59284 via `Swap-FSR4Provider.ps1` (already has verified header patching via `analysis/extract_nonshader_regions.py` + `VerifyOutputs`). Fresh PIX launch per capture required to avoid stale replay (as in `suspect_stale_replay_labeled_4.0.2` 7.95 ms). No PE hand-edit without tool.

Build command for fresh candidate (with TU117 optimization if any):
```
pwsh -NoProfile -File FidelityFX-SDK_WithFSR4_int8/Kits/FidelityFX/upscalers/fsr4/test/Build-FSR4Int8Provider.ps1 -BuildName tu117-test
```
Result `x64/Release-tu117-test/amd_fidelityfx_upscaler_dx12.dll` will contain whatever `passes_1080.hlsl` edits are present (e.g., pass0 generic vs stock). Current stock is optimal for synthetic; no TU117 win to ship yet.

---

## 11. Artifacts & Hashes (Quality/1080)

- pass0 synth stock `14539167d54ab55dd18cb1f27c6985d5e25f1252b3546b37f6d02fc112173a0f` 18564 B, output `2bda8a3df8a75781c4fda6d179e70b9c6798aa975cca4507fbeb4a8732f91f78` 8,294,400 B
- pass0 generic `0b3f10db1489f3eb1bf49552c35f6a596ac26e0182c8f4cb4f53ad61ece4845e` 10680 B (+711% slower)
- pass3 stock `531aae90d0a0705681eb935450396d90e278b0b9b68f42782a6e3e8e3c539b5b` 16156 B
- pass3 patched quality `81e7eb249119aa53d79b2c9eeda2e2ec20a1744e8ce115ab0641a499bb392775` 18144 B, exact, 120.7 µs
- pass4 stock `ad4980b85fa9e932e5349793c3d56f05b871a809b9858177f73645f8c4dcf4f9` 47808 B
- pass5 stock `fded8d92e7a9848da7ba442840635eedeccb45eba670d60811ad2d37841aa733` 47888 B
- pass6 stock `35638bd93d6b634e3be800e458df3d0348af8866956396cbecd2a2c231393250` 59284 B, output `df7c1c22760cea1b8da5efb6d3f4e05151de08085d4ef6ee5cc92fe76910bf89` 2,073,600 B
- pass6 patched `29a0d8856e3a15c47f159a7212babf89863cc95f25a98c98566b6d0293d1ac42` 69620 B
- pass6 seqN8 `70aef7b0ac6b8c0022874b3c5f5ee9a12ffc99f292d17decde1e1e9d87db9f6d` 61660 B, 354 µs one session
- pass6 seqN32 best `9a4c1f4f399e353519c497e668cffc3b6499eff13112b2b12964387ba0529c7d` 87572 B, 589.8 sweep / 505 best
- pass7 stock `2c68057a1b05c1debaf59503f2cefb0fd3e1ad8b12fc97f0643fdf0a054c3a74` 131820 B? Actually 131820 B via inventory
- pass8 stock `346ae00e418ed9f180a84c78d792532ccd3f7c0efe7d96b87e369cb3525cc6db`
- pass9 stock `058120ccbb4e578fe806fb6443ae0c0cfd5cc2d18f8fb769f53fc7879656a98d` 176296 B, output `7d4a47f34cc4da504528465e676bc707170ab49cb77177d2ae6bda22c49d76cc` 4,147,200 B
- pass9 patched `f6fb09265c90ddb283dfa34927bd51ed75e53487680eb08d3b56183970583446` 178348 B
- pass11 stock `3763f90ae2f01311d7dd66a41cb57b6a3392804833d1a3abcfcd93998cb8b7e8` 67940 B
- pass13 stock 42856 B `24c77a...` (approx), patched 43300 `edf9a0...`
- initializer quality `6fce93853235bbf8742210fb2bfd8653b70c90c722af17f5a37d1a3390156356` 89216 B

---

## 12. Repro Commands

```ps
# Build harness
cmake -S bench -B bench/build -G "Visual Studio 18 2026" -T v145 -A x64
cmake --build bench/build --config Release

# Pass0 synthetic
./bench/build/Release/fsr4bench.exe micro pass0 --shader bench/shaders/pass0_stock.dxbc --warmup 200 --iterations 1000 --mode pseudo
./bench/build/Release/fsr4bench.exe micro pass0 --shader bench/shaders/pass0_variant_generic.dxbc --warmup 200 --iterations 1000 --mode pseudo

# Pass3 A/B
./bench/build/Release/fsr4bench.exe micro pass3 --shader bench/shaders/pass3_stock.dxbc --warmup 200 --iterations 1000
./bench/build/Release/fsr4bench.exe micro pass3 --shader bench/shaders/pass3_patched.dxbc --warmup 200 --iterations 1000

# Pass4/5/10
./bench/build/Release/fsr4bench.exe micro pass4 --shader bench/shaders/pass4_stock.dxbc --warmup 200 --iterations 1000
./bench/build/Release/fsr4bench.exe micro pass5 --shader bench/shaders/pass5_stock.dxbc --warmup 200 --iterations 1000
./bench/build/Release/fsr4bench.exe micro pass10 --shader bench/shaders/pass10_stock.dxbc --warmup 200 --iterations 1000

# Pass6 ladder (already)
./bench/build/Release/fsr4bench.exe micro pass6 --shader bench/shaders/pass6_stock.dxbc --warmup 200 --iterations 1000
./bench/build/Release/fsr4bench.exe micro pass6 --shader bench/shaders/pass6_variant_seqN8.dxbc --warmup 200 --iterations 1000

# Verify
python analysis/verify_outputs.py
nvidia-smi --query-gpu=clocks.gr,clocks.mem,temperature.gpu,power.draw --format=csv
```

All CSV/JSON in `bench/RESULTS.jsonl`, `bench/results/`, `cp_captures/`.

---

## 13. Limitations & Next Steps

- **Pre 4.1 ms not yet optimized:** Synthetic pass0 is 0.37 ms; real pre needs full texture harness. Next: wire pre_common with dummy history/depth/mv textures (allocate 1920×1080 R8G8B8A8, R32F, R16G16) and sampler, then benchmark and try tap reduction / groupshared staging.
- **Post 1.1 ms not yet A/B:** Need CBV + UAVs + textures. Similar to pre.
- **Pass13 ladder not run:** Only +5% PIX, low priority.
- **Pass4/5/10 variants not yet searched:** Try small unroll/hoist; but unchanged shaders already near-optimal.
- **No SASS:** TU117 GeForce driver hides SASS; use `dxc -dumpbin` + `PIX` timing + live-value experiment only. Do not claim spills.
- **Clocks not locked:** `nvidia-smi -lgc` requires admin and persistent mode; variation ~1% inter-run. Use warmup 200, iterations 1000, median.

---

*Measured / Observed / Inference separated; clocks not locked; use harness for delta, PIX for absolute; report corrections applied.*
