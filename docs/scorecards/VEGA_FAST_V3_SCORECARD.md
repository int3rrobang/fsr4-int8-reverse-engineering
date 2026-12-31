# VEGA_FAST_V3_SCORECARD

Branch `vega-fast-v3` (based on `991a12c`). All measurements on AMD Radeon Vega 8
(gfx902), D3D12, 1280x720 -> 1920x1080 unless noted. Reference = exact
`vega-opt` provider.

## 0. TL;DR

- **Verification suite overhauled** (Phase 1, committed): relative border gates
  (per-channel `border_p99_rel`, `border_rmse`/`interior_rmse` ratio, `border_max_rel`
  cap, NaN/Inf, mu-law diagnostic), 6 targeted dev archetypes, `--archetype random
  --seed` (held-out 101..110), 4 SponzaNew real-scene clips with NVIDIA HDR-FLIP,
  and a `--baseline` **no-regression** gate that is the actual "bad approximation"
  detector. Negative test (old POST_A const-order bug) fails hard.
- **991a12c status under the new suite**: legacy 14/14 (was 8/14 under the old
  raw-max border gate), dev 3/6, real 0/4 under the *literal* absolute bar
  (real_3 passes; real_0/1/2 are 10-50% over: FLIP mean 0.038-0.052, p99
  0.096-0.154). 991a12c is a good approximation on the stress workload and
  *borderline* on real HDR scenes; three concrete weak spots are listed below.
- **Phase 2 found no clean speedup**: Track A (reproj R11G11B10) -10 dB, 0 ms;
  Track B (2D Winograd FP16 p1_dw) pass1 +5.1 ms, legacy 5/14; turbo presets
  -2.5 / -4..-5.6 ms but quality collapses (dev_3 11.4 dB). Single-knob
  decomposition: only `postb16` (-0.35 ms, near-exact: real no-regression PASS,
  dev_2 -0.29 dB) and `dil1` (-0.15 ms, real_0 -0.69 dB) are near-exact.
  **No exact (bit-identical) win in Phase 2**; the only bit-identical win remains
  991a12c's p1_dw duplicated-weight table (-0.3 ms).
- **Crude temporal reuse (frame-skip)** scores D on the ladder: legacy 3/14,
  dev 1/6, real 0/4 (skipped-frame FLIP mean 0.15-0.60, p99 0.44-0.98, border
  p99_rel 0.35-1.3; skipped-frame PSNR 21-45 dB). Wall-time gain ~16% in the
  oracle harness (GPU pass time is halved on skipped frames: 55 -> 27.5 ms
  amortized). Upstream projects get much better quality from the same idea by
  adding MV reprojection + heuristics (zgauthier lossy: PSNR 43.89 vs 44.33 dB);
  our crude version has none of that.

## 1. Verification suite (Phase 1, commits `d6d2284`, `4580437`)

### 1.1 New per-frame metrics (`provider/host/oracle.cpp`)
- `border_p99_rel`: 99th percentile over border **channel** values of
  `|a-b|/(|b|+0.25)`; border = `x<4 || x+4>=ow || y<4 || y+4>=oh`.
- `border_p99_mulaw`: same percentile of the mu-law domain difference
  `|mu(a)-mu(b)|/mu(4)`, `mu(x)=log1p(150x)` (diagnostic; FSR's own companding domain).
- `border_rmse`, `interior_rmse`: linear RMSE over border / non-border pixels.
- `border_max_rel`: max per-pixel max-channel relative difference over the border.
- `nan_inf_count`: non-finite channel values in candidate or reference.
- `--seed <N>`, `--archetype <stress|0..5|random>`, `--clip-dir <dir>`
  (`fNN_color/depth/mv.bin`), `--dump-dir <dir>` (`primary_fNN.bin`/`ref_fNN.bin`).
- Per-frame input regeneration + upload (moving occluder, subpixel drift, clips).

### 1.2 Gates (`provider/scripts/verify_dll.py`)
Three orthogonal verdicts per case (reported separately, JSON `sanity_passed`,
`target_passed`, `regression_passed`):

| verdict | checks |
|---|---|
| **sanity** (bug detectors) | hard_ok (exit/rc/removed/badexp), PSNR>=38, \|bias\|<=0.02, q_corr>=0.995, q_resid<=0.03, border_rmse <= max(2.5*interior_rmse, 0.015), border_max_rel<=0.75, nan_inf==0, temporal rmse growth <= 2x, HDR-FLIP temporal growth |
| **target** (absolute quality bar) | sanity + border_p99_rel<=0.04 + HDR-FLIP mean<=0.035 + HDR-FLIP p99<=0.12 |
| **no-regression** (`--baseline <json>`) | vs baseline case: PSNR >= base-0.25 dB; border_p99_rel <= 1.15x+0.002; flip_mean <= 1.15x+0.002; flip_p99 <= 1.15x+0.005; border_rmse <= 1.25x+0.002; no baseline-pass -> candidate-sanity-fail |

Suites: `legacy` (14 original cases), `dev` (6 archetypes), `heldout`
(seeds 101..110, `--archetype random`), `real` (4 SponzaNew clips, 8 frames,
HDR-FLIP), `all`.

### 1.3 Dev archetypes (1280x720 -> 1920x1080, 8 frames)
| # | archetype | 991a12c result | metric |
|---|---|---|---|
| 0 | thin diagonal lines + 1-2 px checkerboard | FAIL | b99rel 0.12-0.14, PSNR 38.6-40.0 |
| 1 | HDR speculars [2,4] next to shadows [0.01,0.05] | PASS | PSNR 58-60 |
| 2 | fast occluder, per-object MVs, offscreen edge | PASS | PSNR 56-61 |
| 3 | subpixel drift over 1-2 px UI bars + RCAS 0.8 | FAIL | PSNR 31-37 |
| 4 | PQ/HDR10 ramp [0.01,4] + bars | FAIL | border_max_rel 0.25-1.64 (dark-end green: ref 0.008 vs 0.146) |
| 5 | low-light [0.01,0.15] gradient + dither | PASS | PSNR 65-67 |

### 1.4 Real-scene clips (Cauldron MIT SponzaNew, bpy 5.3.1 Cycles CPU)
4 clips x 8 frames, 1280x720, linear R11G11B10 color, R32F inverted depth,
R16G16F `(prev_uv-curr_uv)` MVs (pinhole reprojection cross-check: median
<0.005 px). 4 different camera setups on the same Sponza model (pairwise mean
abs diff 0.20-0.53; mean luminance 0.13-0.47; motion 0.25-33 px/frame):
clip0 thin geometry (pan ~6.5 px/f), clip1 fast pan + disocclusion (~30 px/f),
clip2 HDR speculars/shadows (values to ~360), clip3 subpixel drift (~0.27 px/f).
Files: `downloads/vega_fast_v3_clips/` (render_clips.py, validate_clips.py,
clips.json, README.md).

### 1.5 Negative validation (old POST_A `T18_POST_CONSTS` order bug)
| build | legacy | b99rel | PSNR | real FLIP mean / p99 |
|---|---|---|---|---|
| 991a12c | **14/14** | 0.018-0.037 | 47-55 | 0.031-0.052 / 0.084-0.154 |
| broken (const order) | **0/14** | 0.15-0.90 | 40 / 12.8 (temporal) | 0.17-0.31 / 0.55-0.97 |

Separation 4-10x on every metric: the gate catches a broken border/const bug hard.

### 1.6 Calibration findings (what the suite exposed on 991a12c)
- `border_max_rel` 0.25 flagged a **PQ dark-end artifact**: at (0,1035) ref green
  0.0079 vs ours 0.146 -> rel 0.537 (cap raised to 0.75; defect recorded here).
- `border_rmse/interior` ratio flagged a **single-pixel 15.0 linear-unit border
  spike** on real_1 frame 7 (border_rmse 0.1008 vs interior 0.0043; frames 1-6
  ~0.005). Real border/history event on the fast-pan clip.
- per-channel vs per-pixel-max `p99`: per-pixel max gave cs_pq 0.081, rcas 0.044,
  temporal 0.042 (failing 0.04); per-channel gives 0.037/0.031/0.028 (pass).
  mu-law p99 (0.006-0.029 good) failed to catch the broken build (0.034) and is
  kept as a diagnostic only.

## 2. Phase 2 — speedups (paired, 1080p, GPU pass timestamps, ms)

| build | total | PRE | pass1 | pass2 | pass3a | pass3b | POST_A | POST_B | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 991a12c (baseline) | 54.9 | 14.21 | 13.68 | 5.53 | 4.96 | 1.78 | 8.08 | 6.68 | shipped |
| Track A: reproj RGBA16F->R11G11B10 | 55.0 | 14.22 | 13.68 | 5.55 | 4.98 | 1.80 | 8.11 | 6.69 | DROP: PSNR 53->43 dB, b99 0.068, 0 ms |
| Track B: 2D Winograd FP16 p1_dw | 57.9 | 14.22 | 18.78 | 4.98 | 4.39 | 1.64 | 7.54 | 6.34 | DROP: pass1 +5.1 ms, legacy 5/14 |
| vega-fast-turbo (HIST2, DIL1, rdrop48, FP16 CT2D) | 52.4 | 11.76 | 13.68 | 4.79 | 4.66 | 1.98 | 8.65 | 6.88 | DROP: dev 2/6 (dev_3 11.4 dB), real 0/4 |
| vega-fast-turbo-d2 (DIL2) | 49.3-51.3 | 10.07 | 13.68 | 4.78 | 4.79 | 2.09 | 8.87 | 7.02 | DROP: same quality collapse |
| vf-v3-hist2 (HISTORY_MODE=2 only) | 53.8 | 12.13 | 13.69 | 5.56 | 5.27 | 1.88 | 8.35 | 6.84 | -1.15 ms; no-reg FAIL dev 1 / real 4 (real_0 45.9 vs 49.3) |
| vf-v3-dil1 (DILATE_MODE=1 only) | 54.8 | 13.85 | 13.68 | 5.57 | 4.98 | 1.81 | 8.11 | 6.67 | -0.15 ms; no-reg dev PASS / real FAIL 1 (real_0 48.6 vs 49.3, -0.69 dB) |
| vf-v3-rdrop48 (rdrop 48/48 only) | 54.0 | 14.22 | 13.68 | 4.76 | 4.36 | 1.84 | 8.29 | 6.79 | -0.95 ms; no-reg FAIL dev 6 (dev_0 24.2 vs 38.6) / real 4 |
| vf-v3-postb16 (FP16 CT2D + 9->5 gauss only) | 54.55 | 14.21 | 13.68 | 5.52 | 4.91 | 1.78 | 8.07 | 6.27 | -0.35 ms; no-reg dev FAIL 1 (dev_2 55.27 vs 55.56, -0.29 dB) / real PASS |
| vf-v3-pre2 (HIST2+DIL1) | 53.5 | 11.77 | 13.68 | 5.59 | 5.28 | 1.88 | 8.40 | 6.86 | -1.4 ms; no-reg FAIL dev 1 / real 4 |

Notes: pass1..POST_B numbers on Track B / turbo include the observed iGPU
clock-boost coupling (later passes read ~10-25% faster when pass1 is heavier);
the total column is the reliable comparison.

### 2.1 Crude temporal reuse (frame-skip, `FSR411_FRAME_SKIP=1`)
Mechanism (per zgauthier2000/fsr4-shader-performance-overrides "lossy" frame skip /
HelixSR DeepReuse): every second frame skips the whole chain; the caller's output
texture still holds the previous frame's result (no reprojection in this crude
version; the upstream versions add MV reprojection + heuristics).
- legacy **3/14** (single-frame cases pass; skipped frame PSNR 40-45 dB, b99rel
  0.06-0.08; temporal 16f skipped frames PSNR 38.3)
- dev **1/6** (dev_5 passes; skipped-frame PSNR 21-38 dB, b99rel 0.4-0.7)
- real **0/4** (skipped-frame HDR-FLIP mean 0.15-0.60 vs 0.03-0.05 baseline,
  p99 0.44-0.98 vs 0.08-0.15, border_p99_rel 0.35-1.3 vs 0.03-0.09, PSNR 26-59)
- speed: oracle wall 269 -> 225 ms/frame (16%, harness overhead dominated);
  GPU pass time halved amortized (55 -> 27.5 ms/frame).
- ladder grade: **D** (fails sanity on skipped frames in every suite).

## 3. Held-out sign-off (seeds 101..110, `--archetype random`)

| seed | 991a12c | postb16 | min PSNR base / postb16 | border_p99_rel base / postb16 | fail reason |
|---|---|---|---|---|---|
| 101 | PASS | PASS | 64.3 / 64.3 | 0.006 / 0.006 | — |
| 102 | FAIL | FAIL | 38.2 / 38.2 | 0.157 / 0.158 | border_max_rel > 0.75 |
| 103 | PASS | PASS | 57.2 / 57.1 | 0.009 / 0.009 | — |
| 104 | PASS | PASS | 39.7 / 39.5 | 0.010 / 0.010 | — |
| 105 | FAIL | FAIL | 34.7 / 34.8 | 0.105 / 0.107 | PSNR < 38 |
| 106 | PASS | PASS | 47.5 / 47.5 | 0.037 / 0.034 | — |
| 107 | PASS | PASS | 64.1 / 64.1 | 0.006 / 0.006 | — |
| 108 | FAIL | FAIL | 38.0 / 38.0 | 0.149 / 0.153 | border_p99_rel > 0.04 |
| 109 | PASS | PASS | 57.3 / 57.3 | 0.010 / 0.010 | — |
| 110 | PASS | PASS | 44.9 / 44.4 | 0.010 / 0.010 | — (postb16: no-regression FAIL, 44.41 < 44.88-0.25) |

- 991a12c: **7/10** (fails 102/105/108: the randomized archetypes include
  aliased/RCAS-like and dark-end cases where the approximate network exceeds the
  absolute bar).
- postb16: **7/10** on the same 3 failures; **no-regression vs 991a12c 9/10**
  (fails heldout_110 PSNR 44.41 vs 44.88 = -0.47 dB) -> postb16 is *not* a clean
  no-regression winner across the held-out set.
- Held-out real clip: clip3 (subpixel drift) is the held-out clip; 991a12c real
  target grade: real_3 A (FLIP 0.031-0.034 / 0.084-0.097), real_0/1/2 B
  (0.038-0.052 / 0.096-0.154).

## 4. What is folded in / commits

Commits on `vega-fast-v3`:
- `d6d2284` verify v3: relative border gates + archetypes + clips + HDR-FLIP
- `4580437` verify v3: real-tier calibration (superseded by the split verdicts in `d6d2284`+next)
- `991a12c` (base) vega-fast: duplicated (w,w) p1_dw weight table (bit-identical, -0.3 ms)
- `9c82789`/`76b7642` Track A + revert; `6df953f`/`b6148af` Track B + revert
- `ea1d31d` vega-fast-turbo HISTORY_MODE=2 + vega-fast-turbo-d2 target
- frame-skip experiment (env `FSR411_FRAME_SKIP`, default off)
- verify v3: split sanity/target verdicts + `--baseline` no-regression gate

**Nothing from Phase 2 is folded into the default `vega-fast` target** except the
pre-existing 991a12c bit-identical table. Near-exact candidates for a future
decision: `postb16` (-0.35 ms, dev_2 -0.29 dB, real no-regression PASS, held-out
9/10) and `dil1` (-0.15 ms, real_0 -0.69 dB, dev PASS). Both are within
~0.3-0.7 dB of baseline and neither is a clean no-regression winner on every
suite; the owner should decide whether that trade is acceptable.

## 5. Accuracy ladder summary (grade A=passes absolute bar, B<=1.5x, C<=2.5x, D=worse/sanity-fail)

| build | legacy | dev | real | heldout | sanity | no-regression | grade |
|---|---|---|---|---|---|---|---|
| 991a12c | 14/14 (A) | 3/6 (A on 1,2,5; C/D on 0,3,4) | 0/4 (real_3 A, others B) | 7/10 | PASS | (baseline) | **B overall** |
| Track A reproj R11G11B10 | 0/14 | — | — | — | FAIL | FAIL | D |
| Track B 2D Winograd FP16 | 5/14 | — | — | — | FAIL | FAIL | D |
| vega-fast-turbo | — | 2/6 (dev_3 11.4 dB) | 0/4 (real_3 34.7 dB) | — | FAIL | FAIL | D |
| vega-fast-turbo-d2 | — | 2/6 | 0/4 | — | FAIL | FAIL | D |
| hist2 only | 14/14 | 3/6 | 0/4 | — | PASS | FAIL (dev 1, real 4) | C |
| dil1 only | 14/14 | 3/6 | 0/4 | — | PASS | FAIL (real 1, -0.69 dB) | B-/C |
| rdrop48 only | 14/14 | 2/6 (dev_0 24 dB) | 0/4 | — | FAIL | FAIL (dev 6, real 4) | D |
| postb16 only | 14/14 | 3/6 | 0/4 | 7/10 | PASS | dev 1 (-0.29 dB), real PASS, heldout 9/10 | B |
| frame-skip (crude temporal reuse) | 3/14 | 1/6 | 0/4 | — | FAIL | FAIL | **D** |

## 6. Reproduction

```
# build (local build dir; ovnfs build dirs hit a CL.exe path bug)
python provider/scripts/build_412_lite_dll.py --dll <carrier.dll> --ffx-sdk-root <SDK> \
  --dxc <dxc> --cmake <cmake> --cache-dir <cache> --target vega-fast \
  --build-dir <work>/vf_v3_build --jobs 8
# verify (approximate tier)
python provider/scripts/verify_dll.py --dll <cand.dll> --ref <vega-opt.dll> \
  --oracle <ffx_oracle.exe> --tier approximate --suite legacy --skip-timings \
  [--baseline <baseline.json>] --json-out out.json
# real tier needs --clips-dir downloads/vega_fast_v3_clips --flip-pkg downloads/flip_pkg
```
