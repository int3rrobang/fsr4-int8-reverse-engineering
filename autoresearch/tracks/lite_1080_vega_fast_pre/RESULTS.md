# `pre_rev_411_fast.hlsl` — fast (non-bit-exact) FSR 4.1.2 Lite PRE on AMD Vega 8 (`gfx902`)

Target: FSR 4.1.2 Lite PRE pass (`fsr4_model_v07_fp8_no_scale_prepass`, 1080p,
dispatch `[120, 68, 1]`, `[numthreads(256, 1, 1)]`) on the real 1080p fixture
(`411_quality_p4`, 1280×720 → 1920×1080). Keeps the exact PRE ABI (root
signature `26176`, b1 cbuffer, typed `u3`, raw `u11`).

**Round 2 result: `2996 µs` locked (stable power), 44.5% faster than
`pre_rev_411_vega.hlsl` (5398 µs), 3.61× faster than stock `pre_rev_411.hlsl`
(10 829 µs); `2237 µs` boost (unlocked).** The `<= 3.0 ms` locked goal is met.

The key change is the **wave-uniform stem remap** (`WaveReadLaneFirst(tid >> 6)`),
which turns every stem weight/bias load into a wave-uniform scalar buffer load
and deletes the entire `sWf` LDS weight wall (112 LDS loads/thread, ~2.2 ms).
Reaching the 3.0 ms target additionally required cutting the now-dominant
history/dilate/upscale work (see "Round 2 ablations").

## Final measurements (paired A/B, warmup 10, iters 20, pairs 5)

### Stable power (`SetStablePowerState(TRUE)`) vs `pre_rev_411_vega.hlsl`

| leg | median µs | p05 | p95 | pairs (µs) |
|---|---:|---:|---:|---|
| `pre_rev_411_vega.hlsl` (ref) | 5398.24 | 5147.04 | 5431.52 | 5406.2, 5154.4, 5407.5, 5402.2, 5152.5 |
| `pre_rev_411_fast.hlsl` | **2996.00** | 2854.24 | 3118.40 | 3012.2, 2896.3, 2961.9, 2999.4, 2883.8 |

Speedup **44.5%**. Record: `final_stable_ab.json`.

### Unlocked boost clock vs `pre_rev_411_vega.hlsl`

| leg | median µs | p05 | p95 | pairs (µs) |
|---|---:|---:|---:|---|
| `pre_rev_411_vega.hlsl` (ref) | 3485.28 | 3370.72 | 6383.36 | 3681.4, 3440.2, 3455.4, 3471.2, 3415.0 |
| `pre_rev_411_fast.hlsl` | **2237.28** | 2027.52 | 2549.92 | 2453.8, 2225.3, 2151.8, 2233.4, 2129.1 |

Speedup **35.8%**. Record: `final_boost_ab.json`.
(Unlocked clocks are noisy; stable-power is the reference comparison.)

### Stable power vs stock `pre_rev_411.hlsl`

| leg | median µs |
|---|---:|
| stock `pre_rev_411.hlsl` | 10829.28 |
| `pre_rev_411_fast.hlsl` | **2999.84** |

**3.61×** faster (72.3% less GPU time). Record: `final_vs_stock_stable.json`.

Note: the GPU clock/thermal state drifts a few percent between runs; all deltas
are paired A/B of the same process.

## Quality gates (vs `pre_rev_411_vega.hlsl`)

| metric | measured | gate | pass |
|---|---:|---:|---|
| `u11` int8 stem PSNR (peak 255, active plane 8,342,464 B) | **55.56 dB** | >= 46 dB | yes |
| `u11` max abs error / signed bias | 70 LSB / 0.00154 | `|bias| <= 0.05` | yes |
| `u3` RGB history PSNR (RGBA16F, peak 1.2285) | **51.58 dB** | >= 48 dB | yes |
| `u3` max abs error / signed bias | 0.509 / 0.000187 | `|bias| <= 0.05` | yes |
| `u3` NaN / Inf | 0 | 0 | yes |

The Round 2 approximations (bilinear history, no depth dilation, folded-out
mu-law round trip) lower PSNR from Round 1's 76.0 / 84.5 dB to 55.6 / 51.6 dB,
still comfortably above the 46 / 48 dB gates. See the ablation table below for
the exact contribution and PSNR cost of each.

### Odd output height (1920×1055)

Patched fixture cbuffer `height = 1055` (dispatch `[120, 66, 1]`, both legs
given the same cbuffer) and compared against `pre_rev_411_vega.hlsl`:

- `u11` PSNR **55.58 dB** (max abs 70 LSB, bias 0.00148)
- `u3` PSNR **51.61 dB** (max abs 0.509, bias 0.00018, 0 NaN/Inf)

`valid` gates the u3 store and `validQuad` gates the u11 store, so partial
bottom quad rows still write all 16 stem channels.

### Feature-flag compile matrix

All 192 combinations of `FFX_MLSR_RESOLUTION` (0/1/2), `FFX_MLSR_COLORSPACE`
(0..3), `FFX_MLSR_AUTOEXPOSURE_ENABLED`, `FFX_MLSR_DEPTH_INVERTED`,
`FFX_MLSR_JITTERED_MOTION_VECTORS`, `FFX_MLSR_LOW_RES_MV` compile cleanly with
DXC (`-T cs_6_6 -O3 -HV 2021 -enable-16bit-types`).

## Round 2 stem remap (the breakthrough)

In Round 1, `g = quadIdx = tid & 3` varied per lane, so `InitializerBuffer.Load`
hit the slow non-uniform path and weights were staged into `sWf` LDS (112 float
LDS loads/thread ≈ 2.2 ms). Round 2 remaps only Phase 2 (the stem) after the
features are written to `sInF` and the barrier:

```hlsl
const uint g  = WaveReadLaneFirst(tid >> 6);  // 0..3, wave-uniform SGPR
const uint qn = tid & 63u;                    // 0..63: one quad per lane
```

- Wave `g` computes output channels `4g..4g+3` for all 64 quads; lane `qn`
  computes quad `qn`. All `InitializerBuffer` addresses depend only on `g`,
  `t`, `c` -> **wave-uniform scalar loads**.
- Feature reads `sInF[feat*256 + t*64 + qn]` are 64 consecutive floats per wave
  -> bank-conflict-free.
- `sWf`, `sBias4`, `sChan4` are deleted; bias is loaded directly as a
  wave-uniform `Load4(1024 + g*16)`.
- Store is recomputed from `qn`: `sx = (gid.x<<3)|(qn&7)`,
  `sy = ((gid.y<<3)|1)+(qn>>3)`.

### Variant A vs Variant B (measured in the same session)

| variant | weights | median µs | vs vega (same session) | u11 PSNR |
|---|---|---:|---:|---:|
| Round 1 fast (baseline) | `sWf` LDS (112 loads) | 5110 | 5405 → 5.5% faster | 76.0 dB |
| **Variant A** | original `t18[0..1023]`, `Load4` + `f16tof32` | 5277 | 5414 → 2.5% faster | 76.0 dB |
| **Variant B** | pre-expanded FP32 at `t18[81920]` | **4329** | 5142 → **15.8% faster** | 76.0 dB |

Variant A's remap makes the weight loads free but 112 `f16tof32` per thread
cost ~0.95 ms; Variant B removes them and is **18% faster than A** (>3%), so
the shader ships Variant B.

### Pre-expanded FP32 weight layout (`t18[81920..83968)`)

- Offset `81920`, size `2048 B`, inside the free gap `[81920, 98304)` of the
  131,072-byte unified t18 layout (does not touch `t18[0..1087]` or any other
  table; `t18_vega_fast.bin` was not modified).
- Layout `[t][ch][j]` as IEEE-754 float32, 8 floats (32 B) per `(t, ch)`:
  `byte = 81920 + (t*16 + ch)*32 + j*4`, with `t = 0..3` (tap/corner),
  `ch = 0..15`, `j = 0..7` (`j = 7` is unused/zero).
- Decoded from the original FP16 layout `h = j | (t0<<3) | (ch<<4) | (t1<<8)`,
  `t = t0 + 2*t1` (byte `2*h = j*2 + t0*16 + ch*32 + t1*512`).
- Generate the benchmark fixture with `gen_t18_pre_f32.py`:

```sh
python gen_t18_pre_f32.py \
  --src D:/fsr_work/fixtures/lite_1080/t18_lite_std.bin \
  --dst D:/fsr_work/scratch/t18_pre_f32.bin
```

Bias remains FP32 at `t18[1024..1087)` (unchanged).

## Round 2 ablations (on top of Variant B, same-session paired runs)

| change | median µs | delta | u11 PSNR | u3 PSNR | gate |
|---|---:|---:|---:|---:|---|
| Variant B (remap + FP32 weights) | 4329 | — | 76.0 | 84.5 | pass |
| + bilinear history (1 tap vs 5-tap Catmull-Rom) | 3850 | **-0.48 ms** | 73.3 | 70.0 | pass |
| + skip depth dilation (velocity at `dtid`, no depth tile/barrier) | 3894 | **-0.44 ms** | 55.8 | 51.5 | pass |
| + fold out LINEAR mu-law round trip / auto-exposure ratio | 2997 | **-0.19 ms** | 55.6 | 51.6 | pass |

Ablation findings:
- **Weight loads are now free**: replacing all weight loads with constants
  measured the same time (4526 vs 4545 µs).
- **Feature LDS reads are hidden**: reading 1 feature instead of 7 per tap
  measured the same time (3311 vs 3335 µs).
- Stem remaining cost (~1.37 ms) is FMAs + quantize/pack + `u11` store + the
  single barrier. Removing the whole downscale block leaves 2956 µs.
- Non-stem breakdown (same session): launch-only ~209 µs; history sampling
  ~1.0 ms; dilate+velocity ~0.64 ms; `u3` store + input upscale ~1.07 ms.
- Input upscale was tested with a single hardware-bilinear sample instead of
  the 4-tap Gaussian: only ~90 µs faster and it **failed** the gates
  (u11 44.0 dB, bias -0.077), so the 4-tap Gaussian upscale is kept.
- `float4` packed `sInF` layout (attempting b128 LDS loads) was neutral
  (3255 vs 3232 µs), so the scalar `sInF[7*256]` layout is kept.

## What was tried and rejected in Round 1 (with measurements)

Round 1 established the stem bottleneck. Isolation ablations on the 5.28 ms
base: floor (launch + barrier + 16.6 MB u3 store) 1.14 ms; stem 3.6 ms
(weights 2.2 ms, features 0.73 ms, FMAs + quantize + 8.3 MB u11 store 0.70 ms);
history 0.54 ms; dilate + velocity 0.41 ms; input upscale 0.10 ms; YCbCr
0.07 ms. Rejected experiments:

| experiment | result |
|---|---|
| Cooperative LDS MuLaw color tile (18×18 half4) | 6.69 ms (+27%) |
| Packed `half2` stem (`groupshared half2`, `mad(half2,...)`) | 17.5 ms (DXC scalarizes half2) |
| Packed-uint half weights + `f16tof32` (rolled) | 5.36 ms (~neutral) |
| Packed-uint half weights, unrolled | 8.16 ms (VGPR/occupancy collapse) |
| Packed-uint half weights, `[loop]` over taps, 8 live words | stem-only -1.49 ms, full 5.42 ms (VGPR exposure) |
| 64-thread stem / 128-thread stem | 7.68 ms / 5.80 ms |
| 256-thread T=2 stem (84 loads + `WaveReadLaneAt`) | 6.35 ms (~61 µs/shuffle) |
| `WaveReadLaneAt` broadcast of weights (4 lanes load, 28 shuffles) | 3.66 vs 4.01 ms |
| Direct t18 `Load4` weights with non-uniform `g` | 12.0 ms |
| Preload velocity tile in LDS | +0.9% (LDS occupancy boundary) |
| `DATA_TYPE3=float3` | mixed / occupancy cliff |

## Tooling

- `pre_rev_411_fast.hlsl` — the candidate (self-contained, shadows the include
  helpers via `#define` renames before including
  `mlsr_optimized_includes.hlsli`).
- `gen_t18_pre_f32.py` — builds `t18_pre_f32.bin` (FP32 stem weights at
  `t18[81920..83968)`).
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
python gen_t18_pre_f32.py \
  --src D:/fsr_work/fixtures/lite_1080/t18_lite_std.bin \
  --dst D:/fsr_work/scratch/t18_pre_f32.bin

python run_fast.py \
  --shader pre_rev_411_fast.hlsl \
  --ref-shader provider/shaders/targets/vega_gfx9/pre_rev_411_vega.hlsl \
  --dxc <dxc.exe> --bench <pre_bench.exe> \
  --pre-dir <411_quality_p4/fixture> --t18 D:/fsr_work/scratch/t18_pre_f32.bin \
  --stable-power --warmup 10 --iters 20 --pairs 5
```

(Use `--no-lock` for the unlocked boost measurement; `--ref-shader
provider/shaders/reimpl411/pre_rev_411.hlsl` for the stock comparison.)
