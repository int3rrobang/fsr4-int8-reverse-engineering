# Wave 2B — `pre_rev_411.hlsl` (PRE) on AMD Vega 8 (`gfx902`)

Target: FSR 4.1.2 Lite PRE pass (`fsr4_model_v07_fp8_no_scale_prepass`, 1080p,
dispatch `[120, 68, 1]`, 256 threads/group) on the real Cyberpunk 2077
fixture (`bench/inputs/411_quality_p4/fixture`, `t18 = t18_lite_std.bin`).

Result: **`pre_rev_411_opt.hlsl` is 2.13x faster than `pre_rev_411.hlsl`**
(53.1% less GPU time) and remains **bit-exact**: 0 mismatched bytes on both the
u11 active plane (8,342,464 B) and the u3 reprojected history (16,588,800 B).

## Final measurements

### Stable power (`SetStablePowerState(TRUE)`), warmup 15, iters 20, pairs 5

| leg | median µs | pairs (µs) |
|---|---:|---|
| baseline `pre_rev_411.hlsl` | 11743.84 | 11782.72, 11743.84, 11706.40, 11820.32, 11726.08 |
| opt `pre_rev_411_opt.hlsl` | 5503.36 | 5567.84, 5496.16, 5517.28, 5479.36, 5473.60 |

Speedup **53.14%**, paired t = **-243.06**, `u11_mismatch_bytes = 0`,
`u3_mismatch_bytes = 0`, FNV-1a `u11 = 37f92e43ee3f6677` (both),
`u3 = fb0b6beb6bfa589a` (both). Record: `final_stable_ab.json`.

### Unlocked boost clock, warmup 15, iters 20, pairs 5

| leg | median µs | p05 | p95 | pairs (µs) |
|---|---:|---:|---:|---|
| baseline | 7555.68 | 7325.12 | 14482.08 | 9482.24, 7706.72, 7510.88, 7387.68, 7471.68 |
| opt | 3667.68 | 3477.92 | 3940.00 | 3733.76, 3753.12, 3577.44, 3549.92, 3579.20 |

Speedup **51.46%** (2.06x), paired t = **-11.57**, 0/0 mismatches.
Record: `final_boost_ab.json`. (Unlocked clocks are noisy; stable-power is the
reference comparison.)

## Tooling (all inside this track)

- `pre_bench/pre_bench.cpp` — standalone D3D12 harness that binds the exact
  captured PRE set (root sig `26176` port: UAV12 raw + typed u3, SRV19 typed +
  raw t18, root CBV b1 35584 B, static sampler s0 LINEAR/CLAMP/aniso16),
  verifies u11/u3 bit-exactness A vs B, and times the PRE dispatch only
  (`EndQuery(TIMESTAMP)` brackets the dispatch; u11/u3 reset before the window,
  no readback during timing) with interleaved A/B pairs. Emits `pre_bench_v1`
  JSON. Build: `cmake -S pre_bench -B pre_bench/build -A x64 && cmake --build
  pre_bench/build --config Release`.
- `run_pre.py` — compiles a shader with the pinned DXC flags
  (`-T cs_6_6 -E fsr4_model_v07_fp8_no_scale_prepass -O3 -HV 2021
  -enable-16bit-types -DFFX_MLSR_AUTOEXPOSURE_ENABLED=1 -DFFX_MLSR_COLORSPACE=0
  -DFFX_MLSR_DEPTH_INVERTED=1 -DFFX_MLSR_JITTERED_MOTION_VECTORS=0
  -DFFX_MLSR_LOW_RES_MV=1 -DFFX_MLSR_RESOLUTION=0`), acquires
  `bench/.gpu-benchmark.lock` (`msvcrt.LK_NBLCK` retry loop), runs `pre_bench`.
- `ablate.py`, `ablate_opt.py`, `paired_test.py` — stage ablations and paired
  variant tests (all under the same lock).
- `variants/` — HLSL snapshots of the intermediate winners (`h1h2`, `s5`, `s7`).

Baseline sanity: baseline A vs itself is 0/0; the same shader against the
4.1.1 GTX-1650 oracle shows 1.2% int8 boundary flips on Vega 8 (expected FP
divergence, see `bench/results/411_chain_validation.json`), so the contract is
A-vs-B on this GPU.

## Stage ablation of the baseline (single-leg, stable power)

| variant | median µs | delta |
|---|---:|---:|
| full baseline | 11307.52 | — |
| no stem (downscale conv + store) | 4052.64 | -7254.88 |
| no u11 store (DCEs the stem) | 4231.20 | -7076.32 |
| no history block | 5187.36 | -6120.16 |
| no dilate_mv (9 depth textureLoads) | 8099.68 | -3207.84 |
| no Catmull-Rom (9 history samples) | 10258.08 | -1049.44 |
| no input fetch | 10676.96 | -630.56 |
| no ycbcr | 10822.72 | -484.80 |
| no mu-law | 11215.36 | -92.16 |
| no u3 store | 11195.84 | -111.68 |

Key finding: the downscale stem (16 `rawBufferLoad` from t18 + 128
`legacyF16ToF32`/`fptrunc` Unpack2h round trips + 64 `dot2add` + 32
`QuadReadAcross`) and the 9-tap depth dilation dominated.

## Optimization experiments (paired stable-power A/B vs the then-current best)

| # | hypothesis | outcome | exact | timing |
|---:|---|---|---|---|
| 1 | H1+H2: stage t18 weights in LDS as half4 (1 rawBufferLoad/thread), LDS transpose replacing 32 QuadReadAcross + f16 round trip; pin `(S00+S10)+(S01+S11)` with opaque-1.0 FMad | **KEEP** | 0/0 | 10794 -> 8155 µs (-24.4%) |
| 2 | H3: float weights in LDS `[tap][j][ch]` + LDS feature-vector exchange (drop 16 KB partial transpose, drop 2nd quadOp) | **KEEP** | 0/0 | 8155 -> 7911 µs (-26.7% vs baseline) |
| 3 | H4: dilate_mv 3x3 depth neighborhood via 18x18 LDS tile | **KEEP** | 0/0 | 7911 -> 7905 µs (total ~flat; ablation: dilate 3207 -> 1347 µs) |
| 4 | H5: opaque per-lane channel base `sChan4[g]` (LDS load) to kill 112 `or` address ops | **KEEP** | 0/0 | 7889 -> 7319 µs (-7.2%) |
| 5 | H6: factor 9 dilate positions into 3 x + 3 y rounds with exact baseline association | **KEEP** | 0/0 | dilate compute 743 -> 184 µs |
| 6 | H7: fix LDS array sizes (sWf 8 KB -> 2 KB, sInF 8 KB -> 7 KB) | keep (neutral) | 0/0 | 7028 vs 7010 µs |
| 7 | H8: branchless velocity load + branchless NaN/Inf/>1e6 disocclusion | **KEEP** | 0/0 | 6979 -> 6519 µs (-6.6%) |
| 8 | H9: 16x16 fast depth-tile path + branchless InValidRegion/staging | **KEEP** | 0/0 | 7338 -> 7010 µs (-4.5%) |
| 9 | H10: `WaveReadLaneAt` feature exchange (drop sInF + 2nd barrier) | REJECT | 0/0 | 7905 -> 14868 µs (much slower) |
| 10 | H11: sample history/recurrent as `float3/float4` (`DATA_TYPE3=float3`) to drop 38 `fpext` | REJECT | 101878 u11 / 53862 u3 mism | 1.4% faster, not bit-exact (f16 filter rounding) |
| 11 | H12: sInF as half (occupancy vs cvt) | REJECT | 0/0 | 6561 -> 8449 µs (slower) |
| 12 | H13: pair-tree stem (process taps in pairs; 8 live accumulators; DXC keeps runtime pair/tap loops) | **KEEP** | 0/0 | 6968 -> 5482 µs (-21.3%) |
| 13 | H14: `one = 1.0f` (fold FMad, lets DXC linearize `vs` into a sequential chain) | REJECT | 0/0 on fixture | 13.7% faster but changes the baseline add association (sequential vs tree) — kept the exact tree |
| 14 | H15: input function restructure / dilate-first reorder / tap unroll hints | neutral | 0/0 | within noise |
| 15 | Micro-ablations at the end (u3 store, blend, exposure div, deadzone, ycbcr, mu-law, 2nd barrier) | all within noise (<2%) | — | — |

### Final S9 breakdown (paired ablations against `pre_rev_411_opt.hlsl`, ~5.1 ms)

| piece removed | delta µs |
|---|---:|
| stem (weights + exchange + 112 FMA + quantize + store) | 1783 |
| history block (Catmull-Rom 9 samples + recurrent + mu-law + blend) | 577 |
| velocity load + disocclusion + deadzone | 482 |
| dilate_mv compute | 340 |
| Catmull-Rom alone | 299 |
| depth-tile staging | 135 |
| input fetch (4 textureLoads) | 122 |
| recurrent sample | 56 |
| u3 store | 39 |

## Notes for integration

- `pre_rev_411_opt.hlsl` keeps the exact PRE ABI (root sig 26176, b1 cbuffer,
  t18 raw, u3 typed UAV, u11 raw UAV) and the same `[numthreads(256,1,1)]` /
  dispatch `[120,68,1]`, so it can be swapped in by compiling it in place of
  `pre_rev_411.hlsl` with the same DXC flags.
- The dilate LDS tile is sized for `inv_scale <= 1.0` (16x16 fast path for
  span < 16, 18x18 fallback for span up to 18, i.e. scale >= 1.0).
- The `valid` predicate replaces the early return; validity is quad-uniform
  (`gid.x` covers 120 full 16-wide groups, `gid.y = 67` has 8 valid rows = 4
  valid quad rows), so invalid lanes never write and never pollute a valid
  quad's LDS reduction.
- `pre_rev_411_opt.hlsl` is self-contained: it shadows `dilate_mv`,
  `optimized_input_upscale_user`, `LoadInputVelocity`, `local_disocclusion_user`
  from `mlsr_optimized_includes.hlsli` via `#define` renames before the include.
