# VEGA_FAST_V4_SCORECARD

Branch `vega-fast-v4` (from `vega-fast-v3`). All measurements on AMD Radeon Vega 8
(gfx902), D3D12, 1280x720 -> 1920x1080. Reference = exact `vega-opt` provider.
Default `vega-fast` target stays `991a12c` + the Track 1 fix below; everything
else is opt-in / variant / documented.

> Clock note: the APU's GPU clock drifts a lot between runs (lab measured a ~4x
> short-boost vs sustained gap; the V3 55 ms numbers and the boosted-clock
> 13.2 ms numbers are the same DLL). All speed claims below are *paired*
> alternating A/B medians measured in the same session.

## 0. TL;DR

- **Track 1 — the two `991a12c` "isolated defects" have ONE root cause each,
  both now explained:**
  1. **dev_4 PQ dark-end / border_max_rel 1.64 (and dev_0 0.73)** — a real bug in
     our POST_B tile path: the Gaussian weight for the out-of-range tap
     (`p = -1`, top row / left column) was computed from the true coordinate,
     while the exact POST casts `(float)(uint)p` -> ~4e9 -> weight 0. Fixed
     (`870f6bd`): **dev_4 border_max_rel 1.64 -> 0.48**, dev_0 0.73 -> 0.59,
     **dev matrix 3/6 -> 5/6**, **real matrix 0/4 -> 3/4**, legacy 14/14,
     **zero timing cost** (branched out of the fast path).
  2. **real_1 frame-7 15-unit spike at (1919,407)** — not a bug: the PRE's
     5-tap Jimenez history filter vs the exact 9-tap Catmull-Rom (the 5-tap
     approximation differs ~5% at that bright high-gradient sample position).
     `HISTORY_MODE=0` (9-tap) drops the spike 15.0 -> 4.5 and border_rmse
     0.1008 -> 0.0258 (real_1 PSNR 65 -> 68-78 dB) but costs **+0.9% total**
     (PRE +3.4%) -> NOT folded (speed gate).
  3. **POST_A magic-clamp -> round**: tested, worse (dev_0 0.59 -> 0.78,
     dev_4 0.48 -> 1.25) -> DROP.
- **Track 2 — `FSR411_REUSE_MODE=1` (opt-in, default off):** MV-reprojected
  temporal reuse pass implemented and working: depth-dilated MV, bilinear
  history warp, 3x3 current-color range clamp, consistency blend, 4-tap
  Gaussian fallback, ping-pong history, CAS path. Reuse frame **~2.3 ms** vs
  full frame **~13.2 ms** (boosted clock; ~41% amortized), reuse-frame PSNR
  **34.5-60.8 dB** on the 4 Sponza clips (vs crude frame-skip 21-45 dB / grade
  D). Synthetic MV-less moving archetypes (dev 0/1/3) still fail - inherent to
  any MV-based reuse (the oracle gives them MV=0).
- Debug tooling committed (`2fb7bee`): `ORACLE_DUMPSTAGE` (per-pass scratch
  snapshots 0..10) and `ORACLE_DUMPPLANE` (reproj/hist/rec planes).

## 1. Track 1 — root-cause postmortems

### 1.1 dev_4 (PQ dark-end) + dev_0: POST_B tile-path edge taps

Evidence chain (debug build of the *exact* vega-opt POST with per-pk dumps,
`ORACLE_DUMPSTAGE` + a diagnostic Store4 in `lite_postpass_vega.hlsl`):
- cell (844,0), pixel (1688,0): the exact provider computes
  `cf2 = [943, 797, -444, -6214]`, `sfx=1.3706, sfy=0.7865, corr=0.7263,
  bf=0.0023`, `lr_f=(1125.4167,-0.3333)`, `lr_i=(1125,0)` — identical to our
  simulation of the exact formula — **but its `up` = [0.0256,0.0242,0.0267]**
  while the exact formula with those params gives 0.657.
- Dumping the exact provider's 9 Gaussian tap weights showed: the whole
  `dy=0` row has `g = 0` (e.g. g(1126,0) = 0 where the formula says 0.2114).
  Cause: the exact POST does `float yd = ((float)(uint)p.y - lr_f.y) * scale.y`
  with `p.y = -1` -> `(float)(uint)(-1)` = 4.29e9 -> `t` huge -> `exp2(-huge) = 0`.
- Our `lite_postpass_b_ct32.hlsl` tile path computed
  `xd0 = (-1.0f - fx) * scale.x` (the true coordinate) -> kept those taps.
  Our *fallback* path already used `(float)(uint)p.x` (matching the exact).

Fix (`870f6bd`): in the tile path, when `lr_i.x < 1 || lr_i.y < 1`, replace the
affected `xd/yd` with a large finite sentinel (1e4) so `exp2(GAUSS_K*t)` is 0
there. The guard is a `[branch]` that the interior never takes, so the common
path is unchanged.

Timing (paired, 7 alternating runs, current boosted clock):
| variant | full median | POST_B median |
|---|---:|---:|
| baseline (v3 build) | 13.25 ms | 2.32 ms |
| fix, per-tap select | 13.76 ms (+4.3%) | 2.60 ms (+15.5%) |
| fix, unconditional sentinel select | 13.29 ms (+1.7%) | 2.35 ms (+5.6%) |
| **fix, branched (committed)** | **13.14 ms (-0.8%)** | **2.22 ms** |

Quality (verify_dll, approximate tier, `--baseline` 991a12c):
| case | base | fix | note |
|---|---|---|---|
| dev_0 | F (b99rel .136, bmaxrel .73) | **P** (.130, .59) | border_p99_rel now <= .04? no: still .13 (absolute bar); sanity PASS |
| dev_4 | F (bmaxrel 1.64) | **P** (bmaxrel 0.48) | the PQ artifact gone |
| dev_3 | F (PSNR 31.2, b99rel .20) | F | unchanged (RCAS/UI bars, general FP16) |
| dev matrix | 3/6 | **5/6** | target 4/6 |
| real_0/1/2/3 | F/F/F/F | **P/F/P/P** | real_1 fails sanity border_rmse (see 1.2) |
| real b99rel | .089/.055/.093/.070 | .072/.051/.087/.056 | all improved |
| legacy | 14/14 | 14/14 | unchanged |

### 1.2 real_1 frame 7 spike at (1919,407): 5-tap vs 9-tap history

- Worst border pixel (1919,407) = right edge: cand [47,43.5,31.5] vs ref
  [32,30.25,21.5] (15.0 units); border_rmse 0.1008 vs interior 0.0043.
- Plane dumps: cand hist 1.041 vs ref 0.9961; reproj cand 0.9258 vs ref 0.8784
  (PRE history). The pixel's MV -> history_uv (0.956,0.384) (not a border clamp).
- `HISTORY_MODE=0` (exact 9-tap Catmull-Rom) replaces the 5-tap Jimenez:
  frame-7 worst border 15.0 -> **4.5**, border_rmse **0.1008 -> 0.0258**,
  real_1 PSNR 65.2 -> 68-78 dB (all frames).
- Cost: PRE +3.4% (2.59 -> 2.69 ms), total +0.9% (+0.12 ms boosted clock).
  Not folded: the gate is "no speed regression vs 991a12c". Recommend it if
  the owner accepts +0.9% for the real_1 sanity pass.

### 1.3 POST_A magic-clamp -> round (negative)

Variant with `round(acc*qscale)` / `round(tmp*rq_pw1)` instead of the FP16
magic-add (`mad(...,1024)-1024`, which rounds at 0.5 spacing for negative
values): dev matrix 3/6, dev_0 border_max_rel 0.59 -> 0.78, dev_4 0.48 -> 1.25.
DROP.

## 2. Track 2 — `FSR411_REUSE_MODE=1` (opt-in temporal reuse)

Commit `0228806`. Env-gated (default off; default behaviour unchanged).

### 2.1 Design
`provider/shaders/targets/vega_fast/reuse_vega_fast.hlsl` (4 colours space
variants, cs_6_6, rootPost_ + POST CBV layout):
- depth-dilated MV: 3x3 around `lr_i`, inverted depth max (nearest foreground);
  sub-1/32-px dead zone like PRE; `vel = mv * mv_scale`.
- warp: manual bilinear sample of `histTex` (previous res, mu-law RGBA16F) at
  `history_xy = pixel + vel * (width,height)`; off-screen -> fallback.
- clamp: 3x3 current low-res colour range (linear) mapped once to mu-law.
- consistency: `d = max|clamp(h) - up|`; `w = saturate(1-(d-0.15)/(0.5-0.15))`;
  `res = lerp(up, clamp(h), w)`.
- fallback `up`: the PRE's 4-tap Gaussian upscale (mu-law domain).
- writes: output `RemoveMuLawLite(res)/exposure` (R11G11B10 or CAS temp) and
  new history `res` into `hist2Tex_`; provider ping-pongs `histTex_ <-> hist2Tex_`.
- host: `RecordReuse` (heap 31, per-colorspace PSOs on rootPost_, CAS path via
  `toCasTemp` + `RecordCasSharpen`); reuse on odd frames when `!lastReset_`.
  Reuse dispatch is timestamped (passes_us[0] = reuse pass).

### 2.2 Timing (paired, boosted clock, ~2.3 ms reuse pass)
| item | us |
|---|---:|
| full frame (reuse off, --frames 3 last frame) | 13.2-13.9 ms |
| reuse frame (--frames 4 last frame) | 2.31-3.61 ms (median ~2.3) |
| **amortized (full + reuse)/2** | **~7.8-7.9 ms (-41%)** |

At the V3 low-clock scale (full 54.9 ms): reuse ~9-10 ms -> amortized ~32 ms
(< 35 ms target).

### 2.3 Quality (4-frame runs, reuse on odd frames, reuse-frame PSNR vs exact)
| clip | reuse-frame PSNR (f1, f3) | border_p99_rel (f1, f3) | oracle warp upper bound |
|---|---|---|---|
| clip0 (thin geometry pan) | 35.5 / 37.3 | 0.48 / 0.47 | 24.8 dB (bilinear) |
| clip1 (fast pan) | 60.0 / 55.4 | 0.26 / 0.20 | - |
| clip2 (HDR speculars) | 60.8 / 42.2 | 0.51 / 0.55 | - |
| clip3 (subpixel drift) | 34.7 / 34.5 | 0.34 / 0.40 | - |
| dev_0 (MV-less drift) | 23.1 / 23.2 | 0.65 / 0.98 | - |

- Oracle upper bound: warping the *previous full-chain output* by the MV and
  comparing with the frame-1 reference gives PSNR 24.8 dB (clip0) - the
  reference neural chain is temporally recursive, so a pure reuse cannot be
  bit-close; the fallback blend lifts the reuse frames to ~35 dB.
- Synthetic dev archetypes with MV=0 but moving content (0/1/3) fail
  (PSNR ~23): any MV-based reuse has no motion to warp by; inherent.
- Full suite grades (legacy/dev/real/heldout, reuse on) - see section 4.

### 2.4 vs crude frame-skip (V3)
| | crude frame-skip (V3) | MV-reprojected reuse (V4) |
|---|---|---|
| legacy | 3/14 | see section 4 |
| dev | 1/6 | see section 4 |
| real | 0/4 (FLIP mean 0.15-0.60) | see section 4 |
| reuse-frame PSNR | 21-45 dB | 34.5-60.8 dB (clips) |
| amortized | 55 -> 27.5 ms (GPU half) | 13.2 -> ~7.9 ms (boosted) |

## 3. Moonshot subagents (for fun, 5 x m1)

Five parallel moonshot agents were spawned on `vega-fast-v4` (each in its own
ovnfs checkout `<checkout>`, build dirs `<work>/vf_v4_build_moon*`,
reports `downloads/vega_fast_v4/moonshot*.md`): (1) pass fusion, (2) cheaper
POST, (3) neural-middle restructure, (4) PRE cost cut, (5) architecture
(resolution/skip/analytic). Results collected separately (not part of the
Track 1/2 gate).

## 4. Full suite grades (reuse mode on, FSR411_REUSE_MODE=1)

Run with `FSR411_REUSE_MODE=1`, `--tier approximate`, `--skip-timings`,
`--baseline verify_v3_*_991a12c.json`; JSONs in
`downloads/vega_fast_v2/verify_v4_reuse_*.json`.

| suite | passed (sanity+target) | target | notes |
|---|---|---|---|
| legacy | **3/14** | 3/14 | 1-frame colours cases pass (cs_nonlin/srgb/pq); 2-frame static cases pass sanity (PSNR 40-44, border_rmse ok) but fail target `border_p99_rel` 0.05-0.08 vs 0.04; `std_1055_q` broken (border_max_rel 11); `std_1080_rcas` broken (PSNR -70, CAS path) |
| dev | **2/6** | 2/6 | dev_1, dev_5 pass; dev_0 22.3 dB (MV-less drift); dev_3 -24 dB (CAS path bug); dev_4 29 dB (MV-less time modulation); dev_2 43.4 dB / b99 0.065 |
| real | **0/4** | 0/4 | reuse-frame PSNR 35.5 / 42.8 / 40.6 / 34.4; HDR-FLIP mean **0.205 / 0.270 / 0.238 / 0.142** (baseline 0.044/0.052/0.049/0.034; bar 0.035, grade C 0.0875); border_p99_rel 0.26-0.56; real_1/2 fail `q_resid > 0.03` |
| heldout | **2/10** | 6/10 | 6/10 pass target metrics, 4 of those fail the temporal-growth sanity check (reuse frames alternate with full frames: rmse[7] > 2*rmse[1]); 2 pass fully |

Grade on the V3 ladder: **D** (sanity fails on the real clips: PSNR 34-43 < 38
on clip0/clip3; FLIP 4-8x the bar). Relative to crude frame-skip (V3: FLIP
0.15-0.60, PSNR 21-45, legacy 3/14, dev 1/6, real 0/4) the MV-reprojected
reuse roughly halves the error and keeps the same amortized cost - a real
improvement, but it does not reach the B/C target.

**Known reuse-mode defects (not fixed in V4, opt-in only):**
- **CAS path**: with sharpening on (`rcas_enabled=1`) the POST writes the
  mu-law `res` to the CAS temp and CAS expands it; the reuse pass always
  expands (`RemoveMuLawLite`) -> double expand -> huge values (`std_1080_rcas`
  PSNR -70, `dev_3` -24 dB). Fix: gate the expand on `rcas_enabled == 0` like
  POST_B.
- **std_1055_q (1920x1055 output)**: border_max_rel 11 - reuse pass produces
  large relative errors at the bottom edge for this non-1080 output (not
  diagnosed; height 1055 not a multiple of 8).
- **MV-less moving synthetic archetypes** (dev 0/1/3/4, heldout random
  archetypes with arch 0/1/3/4): the oracle gives them MV=0 while content
  moves; any MV-based reuse fails there (inherent).
- **Temporal-growth sanity**: alternating reuse/full frames makes rmse[last]
  vs rmse[1] fail the 2x growth check on 4 heldout seeds.

## 5. Commits on `vega-fast-v4`
- `870f6bd` POST_B tile path drops the Gaussian weight for negative low-res taps
  (top/left edge), matching the exact `(float)(uint)p` underflow.
- `2fb7bee` oracle: env-gated per-pass scratch snapshots (ORACLE_DUMPSTAGE
  0..10) + plane dumps (ORACLE_DUMPPLANE).
- `0228806` vega-fast: FSR411_REUSE_MODE=1 opt-in MV-reprojected temporal reuse.
