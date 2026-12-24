# `pre_rev_411_fast.hlsl` — fast (non-bit-exact) FSR 4.1.2 Lite PRE on AMD Vega 8 (`gfx902`)

Target: FSR 4.1.2 Lite PRE pass (`fsr4_model_v07_fp8_no_scale_prepass`, 1080p,
dispatch `[120, 68, 1]`, `[numthreads(256, 1, 1)]`) on the real 1080p fixture
(`411_quality_p4`, `t18 = t18_lite_std.bin`). The shader keeps the exact PRE ABI
(root signature `26176`, b1 cbuffer, typed `u3`, raw `u11`, t18 `[0..1087]`) so
it can be dropped in place of `pre_rev_411_vega.hlsl`.

Result: **`pre_rev_411_fast.hlsl` is 6.2% faster locked (4.876 ms) and 8.0% faster
boost (3.172 ms) than `pre_rev_411_vega.hlsl`, and 2.29x faster than stock
`pre_rev_411.hlsl` (4.88 ms vs 11.19 ms locked)**, while staying well above both
quality gates (`u11` 76.0 dB, `u3` 84.5 dB).

**The <= 3.0 ms locked goal was NOT reached.** Best locked time is 4.88 ms. The
measured bottleneck analysis and the rejected experiments that explain the gap
are documented below.

## Final measurements (paired A/B, warmup 10, iters 20, pairs 5)

### Stable power (`SetStablePowerState(TRUE)`) vs `pre_rev_411_vega.hlsl`

| leg | median µs | p05 | p95 | pairs (µs) |
|---|---:|---:|---:|---|
| `pre_rev_411_vega.hlsl` (ref) | 5177.92 | 5139.84 | 5404.16 | 5347.0, 5390.9, 5170.9, 5163.8, 5143.5 |
| `pre_rev_411_fast.hlsl` | **4876.00** | 4869.12 | 5118.40 | 5063.2, 4880.2, 4873.4, 4870.1, 4875.2 |

Speedup **6.19%**, paired t = **7.31**. Record: `final_stable_ab.json`.

### Unlocked boost clock vs `pre_rev_411_vega.hlsl`

| leg | median µs | p05 | p95 | pairs (µs) |
|---|---:|---:|---:|---|
| `pre_rev_411_vega.hlsl` (ref) | 3425.12 | 3383.52 | 5597.12 | 3411.8, 3994.4, 3416.5, 3417.0, 3414.2 |
| `pre_rev_411_fast.hlsl` | **3171.52** | 3123.68 | 3213.92 | 3172.5, 3133.9, 3135.7, 3173.6, 3176.5 |

Speedup **8.00%**, paired t = **3.04**. Record: `final_boost_ab.json`.
(Unlocked clocks are noisy; stable-power is the reference comparison.)

### Stable power vs stock `pre_rev_411.hlsl`

| leg | median µs |
|---|---:|
| stock `pre_rev_411.hlsl` | 11188.00 |
| `pre_rev_411_fast.hlsl` | **4883.84** |

**2.29x** faster (56.3% less GPU time), paired t = 95.79.
Record: `final_vs_stock_stable.json`.

Note: the GPU clock/thermal state drifts a few percent between runs (the
reference leg measures 5.15–5.45 ms locked depending on session). All deltas
below are from paired A/B runs of the same process, so the relative speedups are
comparable; absolute µs quoted from different runs are not directly comparable.

## Quality gates (vs `pre_rev_411_vega.hlsl`)

| metric | measured | gate | pass |
|---|---:|---:|---|
| `u11` int8 stem PSNR (peak 255, active plane 8,342,464 B) | **75.96 dB** | >= 46 dB | yes |
| `u11` max abs error / signed bias | 1 LSB / 0.00029 | `|bias| <= 0.05` | yes |
| `u3` RGB history PSNR (RGBA16F, peak 1.2285) | **84.48 dB** | >= 48 dB | yes |
| `u3` max abs error / signed bias | 0.00488 / 0.000019 | `|bias| <= 0.05` | yes |
| `u3` NaN / Inf | 0 | 0 | yes |

### Odd output height (1920×1055)

Patched the fixture cbuffer `height = 1055` (dispatch `[120, 66, 1]`, both legs
given the same cbuffer) and compared against `pre_rev_411_vega.hlsl`:

- `u11` PSNR **76.06 dB** (max abs 1 LSB, bias 0.0003)
- `u3` PSNR **84.54 dB** (max abs 0.0054, bias 0.00002, 0 NaN/Inf)

`valid` gates the u3 store and `validQuad` gates the u11 store, so partial
bottom quad rows still write all 16 stem channels.

### Feature-flag compile matrix

All 60 combinations compile cleanly with DXC (`-T cs_6_6 -O3 -HV 2021
-enable-16bit-types`):

- `FFX_MLSR_RESOLUTION` = 0, 1, 2
- `FFX_MLSR_COLORSPACE` = 0 (LINEAR), 1 (NON_LINEAR), 2 (SRGB), 3 (PQ)
- `FFX_MLSR_AUTOEXPOSURE_ENABLED` = 0, 1
- `FFX_MLSR_DEPTH_INVERTED` = 0, 1 (inline dilate has both comparison directions)
- `FFX_MLSR_JITTERED_MOTION_VECTORS` = 0, 1
- `FFX_MLSR_LOW_RES_MV` = 0, 1 (`#if !LOW_RES_MV` returns `tid` as in stock)
- NativeAA (`inv_scale = 1.0`): depth tile falls back to the 18×18 path.

The LINEAR-only mu-law fold is behind `#if FFX_MLSR_COLORSPACE == LINEAR`;
SRGB / PQ / NON_LINEAR keep the original `RemoveMuLaw` / `ApplyMuLaw` path.

## What was kept (and its measured contribution)

| change | measured A/B delta |
|---|---|
| Remove opaque `sOne` FMad (`t0 + t1`), simplify `origin_offset + dtid*inv_scale` | ~2.5% faster (5280 vs 5419 µs) |
| Gaussian weights via `exp2(-3.2655114*(s*d)^2)` | ~neutral (kept: fewer ops, same PSNR) |
| 5-tap Catmull-Rom (drop 4 outer corners, renormalize) + LINEAR mu-law folded to one `exp2/log2` with precombined exposure ratio + `half4` recurrent | ~3% faster on top of the above (4876 vs 5155 µs); `u3` stays 84.5 dB |
| Inline branchless dilate argmax (no `rel[]`/`pos[]` arrays), lean Catmull-Rom UVs, features written straight to `sInF` (no `half4` array), dead color-tile code removed | ~3% further (4885 vs 5294 µs) |

Net: **-6.2% locked / -8.0% boost** vs `pre_rev_411_vega.hlsl`.

## What was tried and rejected (with measurements)

The stem (downscale 4-tap × 7-feature × 16-channel conv) dominates the pass.
Isolation ablations on the 5.28 ms base gave: floor (launch + barrier + 16.6 MB
u3 store) **1.14 ms**; stem **3.6 ms** (weights **2.2 ms**, features **0.73 ms**,
FMAs + quantize + 8.3 MB u11 store **0.70 ms**); history block **0.54 ms**;
dilate + velocity **0.41 ms**; input upscale **0.10 ms**; YCbCr **0.07 ms**.

Measured stem microbenchmarks (stem-only ablations, floor 1.14 ms subtracted):

- 112 float LDS weight loads + adds = 2.19 ms; 56 loads + 112 `f16tof32` + 112
  `mad` = 1.04 ms → **each full-wave LDS dword load costs ~18.8 µs** (~4–5
  CU-cycles/wave, i.e. ~64 B/cycle/CU effective LDS bandwidth), while
  `f16tof32` and FP32 `mad` are hidden behind the LDS pipe.
- Therefore the only way to cut the stem is to reduce LDS load instructions
  per thread, but every remapping that does so regressed the full shader:

| experiment | result |
|---|---|
| Cooperative LDS MuLaw color tile (18×18 half4) | **6.69 ms** (+27%): 13.2 KB LDS + scalarized half loads; input upscale only worth ~0.10 ms anyway |
| Packed `half2` stem (`groupshared half2`, `mad(half2,half2,half2)`) | **17.5 ms**: DXC scalarizes every half2 load/op; driver does not pack here |
| Packed-uint half weights + `f16tof32` (rolled loop) | 5.36 ms (~neutral): rolled loop is latency-bound, load count reduction hidden |
| Packed-uint half weights, unrolled | **8.16 ms**: DXC hoists 87 loads → VGPR/occupancy collapse |
| Packed-uint half weights, `[loop]` over taps, 8 live words | stem-only **3250 µs (-1.49 ms!)** but full shader **5.42 ms** (worse): extra stem VGPRs expose the history/dilate texture latency (rest marginal cost grows 0.54 → 2.17 ms). On top of the final low-register shader it was still worse (-0.37% vs -8.4%) |
| 64-thread stem (4 channels × 4 quads, 56 loads) | **7.68 ms**: only 1 of 4 waves active; workgroup holds its resources |
| 128-thread stem (4 channels × 2 quads) | **5.80 ms** |
| 256-thread T=2 stem (84 loads + 8 `WaveReadLaneAt` reduction) | **6.35 ms**; each `WaveReadLaneAt` measured **~61 µs** (28 shuffles = +1.71 ms) |
| `WaveReadLaneAt` broadcast of weights (4 lanes load, 28 shuffles) | 3.66 ms vs 4.01 ms for 112 full loads (not enough) |
| Direct t18 `Load4` weights in the stem (scalar/global path) | **12.0 ms** |
| `float4`-typed LDS weights (vectorization attempt) | ~neutral (no b128 benefit) |
| Preload velocity tile in LDS (replace dependent texture load) | +0.9% worse (LDS 10.9 KB crosses occupancy boundary) |
| `DATA_TYPE3=float3` (history sampled as f32) | mixed: -5.3% with packed stem, -2.9% with float stem (occupancy cliff); not kept |

### Why the gap to 3.0 ms

1. **Fixed memory floor ~1.14 ms**: 16.6 MB `u3` write (≈0.64 ms at ~26 GB/s)
   plus launch/barrier (≈0.50 ms).
2. **Stem LDS traffic ~2.6 ms**: 140 full-wave LDS dword loads/thread at
   ~64 B/cycle/CU. Halving that requires either half-precision (needs a fast
   half2 path, which DXC/driver does not produce here) or sharing loads across
   more work per lane (which either idles waves or adds expensive shuffles).
3. **Occupancy cliffs**: the shader sits near a VGPR occupancy boundary; the
   faster 92-load stem raises the peak VGPR count enough that the rest of the
   pass (history/dilate/input) loses latency hiding and gives back the entire
   1.5 ms stem gain. Reducing the rest's live ranges recovered only part of it.

## Tooling

- `pre_rev_411_fast.hlsl` — the candidate (self-contained, shadows the include
  helpers via `#define` renames before including
  `mlsr_optimized_includes.hlsli`).
- `run_fast.py` — compiles candidate + reference with DXC, runs `pre_bench`
  under the cross-process GPU lock (`<pre-dir>/../../.gpu-benchmark.lock`),
  dumps u11/u3, computes `u11` int8 PSNR (peak 255) and `u3` RGB PSNR (peak =
  max |ref|, plus peak-1), max abs, bias, NaN/Inf, and applies the
  `u3 >= 48 dB`, `u11 >= 46 dB`, `|bias| <= 0.05`, finite gates. All external
  paths (`--dxc`, `--bench`, `--pre-dir`, `--t18`) are CLI arguments.
- `final_stable_ab.json`, `final_boost_ab.json`, `final_vs_stock_stable.json` —
  the raw 5-pair measurement records.

Example (stable power, 5 pairs):

```sh
python run_fast.py \
  --shader pre_rev_411_fast.hlsl \
  --ref-shader provider/shaders/targets/vega_gfx9/pre_rev_411_vega.hlsl \
  --dxc <dxc.exe> --bench <pre_bench.exe> \
  --pre-dir <411_quality_p4/fixture> --t18 <t18_lite_std.bin> \
  --stable-power --warmup 10 --iters 20 --pairs 5
```
