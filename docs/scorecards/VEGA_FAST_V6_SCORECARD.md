# VEGA_FAST_V6_SCORECARD

Branch `vega-fast-v6` (from `vega-fast-v5` @ `899eaf1`). AMD Radeon Vega 8
(gfx902), D3D12, 1280x720 -> 1920x1080. Reference = exact `fp32-exact` (alias `vega-opt`) provider.
Default `vega-fast` = `899eaf1` default (reuse off; exact legacy 14/14 vs 0228806).

> Clock note: same as V4/V5 — APU clock drifts (~4x boost vs sustained); all
> speed claims are paired alternating A/B medians measured in the same session
> under `bench/.gpu-benchmark.lock` (`lab/common/run_locked.py`).

## 0. TL;DR

| track | idea | verdict | headline numbers |
|---|---|---|---|
| **V6P1Audit** | RGA disassembly audit of the 7 vega-fast shaders | **DROP** | audit complete (no uncoalesced loads, no unfused pk mul+add; offenders: PRE 112 `v_fma_legacy_f16`+32 `s_bfe`; pass1 144 rndne+144 med3+804 bfe; pass2/3a 224 rndne; pass3b 128 rndne). Bit-exact fixes all slower: PRE packed stem VGPR 37→72, occupancy 6→3 waves, +7.4% full; runtime round+clamp total +1.3%; LDS f16x2 staging splits to u16. No commit, `<checkout>` clean @ 899eaf1. |
| **V6P2HistFmt** | mu-law `R10G10B10A2_UNORM` histTex + compact recTex | **DROP** | quality collapses (dev 1/6, legacy 10/14, heldout 1/10; dev_4 PSNR 51.25→34.94); timing only **−0.48%** (POST_B −43.5 µs, PRE +28.7 µs); recTex already RGBA8 4 B/px, 4 live channels → no change. Commit `7c6ad8e` in `<checkout>`. |
| **V6P3PreStem** | follow Moon4Pre's −605 µs PRE stem lead | **KEEP** (default, bit-exact) | stage stem weights in LDS → DXC emits 56 `v_pk_fma_f16` (was 112 `v_fma_legacy_f16` + 58 `s_bfe`), SASS 877→780; VGPR 36→35 (7 waves), LDS 5,632→6,656 B; bit-exact (exact legacy 14/14, heldout 10/10, 0 mismatch); PRE 2,596→2,435 µs (−6.2%), total 13,092.6→12,878.6 µs (−1.6%). Commit `a5db5b3` in `<checkout>` (merged `e125a89` into `vega-fast-v6`). |
| **V6P4Pass3b** | pass3b DDR-bandwidth packing/coalescing | **DROP** | audit: 20.74 MB/frame int8 (gap 4.15 MB read, S1 8.29 MB read, S2 8.29 MB write), all 16 B/px; ~448 µs of ~726 µs is DDR at 90–95% achievable BW. Bit-exact variants all within noise or worse: 64x1 lane-col 2106 µs (+190%), 64x1 4-rows/wave 708 µs (noise), packed epilogue 785 µs, bottom-up 764 µs; paired pass3b 743.8 vs 729.6 µs, full 13,327 vs 13,079 µs. No commit, `<checkout>` clean @ 899eaf1. |
| **V6P5DeepReuse** | `FSR411_REUSE_MODE=4`: skip only pass2+pass3a on odd frames | **DROP** (dominated by mode 3) | mode 4 amortized **12,034 µs (−7.7%)** vs mode 3 10,452 (−20%), mode 2 10,562 (−19%); real FLIP max **0.210/0.259/0.243/0.150** (mode 3 0.152/0.208/0.200/0.114); legacy 7/14, dev 3/6 target (mode 3 2/6), heldout 6/10 target (same); 1:4 cadence near-default quality (FLIP 0.075–0.107) at −3.3%; fixes std_1055_q (b99 5.94→0.060). Commit `882815b` in `<checkout>` (opt-in kept). |
| **V6P6AdaptCheck** | mode 3 upgrade: fast-pan guard, feather, disocclusion mask | **KEEP opt-in** (PARTIAL) | guard 64x36 MV reduce 32–38 µs/frame; `FSR411_CHECKER_ADAPT=1` + `FSR411_CHECKER_FEATHER=2`: real FLIP max **0.1594/0.1808/0.2226/0.1309** (base mode 3 0.1597/0.2287/0.2232/0.1313), real_1 PSNR 46.49→57.49 / bmax 10.04→2.49 / p99 0.7946→0.6164; legacy 13/14 (mode 3 7/14), dev 2/6, heldout 4/10; +0.6% MV=0 / +2.0% clip0 normal motion, full chain on fast pan (+29.6%); seam0 blob byte-identical to 899eaf1. Commit `bb666f8` in `<checkout>` (cherry-picked `5f46955` onto `vega-fast-v6`). |

## 1. Default-path tracks (P1–P4)

### V6P2HistFmt — mu-law RGB10A2 history + compact rec (DROP)
Report: `downloads/vega_fast_v6/p2_histfmt.md`; JSONs `p2_{dev,legacy,real,heldout}_rgb10a2.json`, `p2_timing.json`; commit `7c6ad8e` in `<checkout>` (experiment preserved, not for merge).
- Built `histTex_`/`hist2Tex_` RGBA16F (8 B/px) → mu-law `R10G10B10A2_UNORM` (4 B/px) end-to-end (typed float4 UAV/SRV in POST_B u1, PRE t0, reuse/checker-warp, ping-pong/zero/debug-readback; new `vega_fast_hist.hlsli` per-colorspace scale/pack/unpack LINEAR 1/2, SRGB/PQ 1, NON_LIN 1/64). Builds clean, `removed=0`.
- Baseline audit (899eaf1): LINEAR mu-law history max 0.75–1.225 (real_2); dev_4 PQ spans median 0.0047 → max 4.855 (9% > 1); cs_nonlin 0.1–4.0. `recTex_` RGBA8 has 4 live channels spanning ~0..255, all read by PRE (f3..f6) → 4 B/px already minimal; no recTex change.
- Quality (approx vs exact, 899eaf1 baselines): **dev 1/6, no-reg 2/6** (dev_4 34.94 vs 51.25 dB, border_max_rel 4.77 vs 0.48; dev_5 60.00 vs 65.18; dev_1 −3.1, dev_2 −2.1); **legacy 10/14** (up_1080 −1.92, up_720 −2.02, std_1080_naa −1.86, ae_1080 −0.96); **real 2/4, no-reg 3/4** (real_2 −0.45 dB; HDR-FLIP flat 0.0436/0.0529/0.0488/0.0342 vs 0.0437/0.0524/0.0487/0.0338); **heldout 1/10, no-reg 3/10** (101 −5.46, 107 −5.54 dB). Cause: 10-bit fixed-point in mu-law is ~0.1–1.7% relative/step and feeds back through PRE; dev_4 needs 1000× dynamic range in one 10-bit UNORM. R11G11B10F worse/overflows PQ → no 4 B/px 3-channel format passes.
- Timing (boosted clock, 4 alternating AB/BA pairs, 5 frames, medians): total 13,361.7→13,297.0 µs (**−64.7, −0.48%**), POST_B 2,259.7→2,216.2 (−43.5), PRE 2,835.2→2,863.9 (+28.7). Even at 50% history-traffic cut the win is ~0.5% (PRE stem-ALU bound, POST_B CT2D bound) → 6 B split ~0.2–0.3%, not worth pursuing.
- RGA (gfx902, base→new): PRE 37→40 VGPR / 70 SGPR / 5632 LDS / 0 spills; POST_B 83/94/13824; checker POST_B 83/102/13824; checker warp 55/58/0; reuse 55/50/0; ISA ±1%.

### V6P1Audit — RGA disassembly audit (DROP)
Report: `downloads/vega_fast_v6/p1_audit.md`; JSONs `p1_isa_counts.json`, `p1_timing.json`, `p1_exact_legacy.json`; no commit (`<checkout>` clean @ 899eaf1; experimental patch in `<work>/vf_v6_build_p1/p1_changes.patch`).
- RGA (gfx902) per shader — VGPR/SGPR/LDS/insns:
  PRE 37/70/5632/975: **112 `v_fma_legacy_f16` + 32 `s_bfe_u32`** where 56 `v_pk_fma_f16` belong (wave-uniform weight loads land in SGPRs → DXC scalarises `mad(splat x, (w0,w1))`); pass1 49/86/8192/6859: 3836 pkFMA, **144 `v_rndne_f16` + 144 `v_med3_f16`** (literal-bound round/clamp), 804 `s_bfe_u32`, 88 pkMUL/16 pkADD; pass2/pass3a 77/97/4096/~9370: 6432 pkFMA, **224 scalar `v_rndne_f16`**, 32/16 pkMUL, 160 pkADD; pass3b 84/90/0/3649: 2112 pkFMA, **128 scalar `v_rndne_f16`**; POST_A 74/94/0/5356: 3376 pkFMA, 32 legacy FMA; POST_B 83/94/13824/3225: FP32 only (616 mac, 561 mul), 1 buffer_load, 40 ds_read.
  **No strided/uncoalesced loads; no `pk_mul+pk_add` pairs.**
- Tried (all bit-exact: exact legacy 14/14 PASS, 0 mismatch):
  1. PRE packed stem (`g = tid >> 6` vs WaveReadLaneFirst): 112 legacy + 32 bfe → 0/0, 56 pkFMA, insns 975→854, but VGPR 37→72 (DXC hoists 64 weight dwords) → occupancy 6→3 waves/SIMD; full variant **+7.4%** (13544→14540 µs, 5 pairs), PRE ≈ +0.8 ms.
  2. Runtime 1536h `mad(x,1h,1536h)-1536h` round+clamp in pass1/2/3a/3b: rndne 224/224/128/144 → 0, rounds-only per-pass: pass1 −24 µs, **pass2 +59 (+4.6%), pass3a +35 (+2.6%), pass3b +52 (+7.2%)**, total **+1.3%**.
  3. LDS `float16_t2` weight staging rejected pre-build (DXC splits to 112 `ds_read_u16`).
- DXC findings: literal/`precise`/runtime `(x+c)-c` folds; non-duplicated `(w0,w1)` SGPR pair cannot feed `v_pk_fma_f16` cheaply; `groupshared float16_t2` reads split into u16 LDS.

### V6P4Pass3b — pass3b DDR-bandwidth packing/coalescing (DROP)
Report: `downloads/vega_fast_v6/p4_pass3b.md`; JSONs `p4_{oracle_*,pair_timing,exact_legacy,legacy,dev,real,heldout}.json`; no commit (`<checkout>` clean @ 899eaf1).
- Traffic audit: pass3b moves **20.74 MB/frame** of int8 in u11 — pass3a gap 4.15 MB read (last 64 B at 16,684,928), pass1 skip S1 8.29 MB read (8,342,464), S2 8.29 MB write (16,684,928); **no fp16 slice remains**. All three tensors 16 B/pixel; wave 32x2 issues 2x sector requests (16 B of 32 B per instruction).
- Bound: ablations put skip read ~47 GB/s and S2 write ~45 GB/s (diag1 −173 µs, diag2 −185 µs, gap ~90 µs) → **~448 µs of ~726 µs is DDR at ~90–95% achievable dual-channel bandwidth**. Removing CT weight loads was slower (they hide latency).
- Variants (all bit-exact fnv `078cd25b168d3b17`): A lane=output-column coalesced 64x1 → **2106 µs (+190%)** (lane-varying ux → non-uniform weight index: 256 `tbuffer_load_format_xyzw`, 262 `s_waitcnt`); B 64x1 group 4 rows/wave → 708 µs (within paired noise); C packed magic epilogue → 785 µs; E bottom-up rows → 764 µs.
- Paired A/B (5 pairs, frames 5): pass3b median 743.84 vs 729.60 µs (spread 708–884 µs), full pass sum 13,327.5 vs 13,078.7 µs (boosted clock PRE ~2.6 ms, pass1 ~2.54 ms). Sustained run pass3b 979.5 µs (PRE 10.56 ms) — only 1.36x for 4.1x clock drop (DDR-bound).
- Verification (final clean tree): exact legacy vs 899eaf1 14/14 PASS, 0 mismatch; approx legacy 14/14 (no-reg 14/14), dev 5/6 (no-reg 6/6), real 3/4 (no-reg 4/4), heldout 9/10 (no-reg 10/10) — identical to 899eaf1 default baseline.

### V6P3PreStem — PRE stem packed FP16 via LDS weight staging — KEEP (default, bit-exact)
Report: `downloads/vega_fast_v6/p3_prestem.md`; JSONs `p3_{dev,real,heldout,exact_legacy,exact_heldout,timing,timing_final,rga}.json`; commit `a5db5b3` in `<checkout>` (merged as `e125a89` on `vega-fast-v6` in `<checkout>`).
- Root cause: 899eaf1 PRE stem never used packed FP16 — RGA `112 v_fma_legacy_f16 + 58 s_bfe_u32` because DXC scalarizes `mad(float16_t2, pre_u2h2(sgpr_pair), acc)` when the weight pair is a non-splat SGPR.
- Fix (shader only, `pre_rev_411_vega_fast.hlsl`): cooperatively stage the 1 KB t18 weight table + 8 bias dwords into `groupshared uint sW[264]` (1 dword/thread, reusing the existing feature barrier), read weights from LDS into VGPRs → **56 `v_pk_fma_f16`, 0 legacy FMA, 0 `s_bfe`**; SASS 877→780 (−11.1%), VGPR 36→35 (same 7 waves/SIMD), LDS 5,632→6,656 B, 0 spills. No host/build-script/t18 changes.
- Correctness: **bit-exact** vs 899eaf1 baseline DLL — exact legacy 14/14 (0 mismatch bytes), heldout 10/10 (0 mismatch bytes); dev 5/6 matrix / no-reg 6/6, real 3/4 matrix / no-reg 4/4 with identical fnv + metrics.
- Timing (paired, boosted regime clk ~10.4–10.5 ms, frames=8, 3 rounds; PRE noise ±20–40% at frame start): PRE **2,596→2,435 µs (−161 µs, −6.2%; clock-normalized −6.6%, all-samples median −9.9%)**, total **13,092.6→12,878.6 µs (−214 µs, −1.6%)**.
- Stem decomposition (ablations): whole stem off 2,596→1,752 µs (−844, −32.5%) = stem math/weights ~320 µs (12%) + u11 8.3 MB store traffic ~31 µs (1%) + feature prep/LDS barrier/recurrent fetch ~490 µs (19%); all texture fetches + Gaussian upscale off 1,064 µs (−59–68%). PRE is fetch/upscale-bound, not FMA-bound; this change captures the ~160 µs stem-math codegen gap.
- Merged build `<work>/vf_v6_build/Release/amd_fidelityfx_upscaler_dx12.dll` (10,207,232 B, sha256 `1997b4bb…`); verification of the merged build: see §3.

## 2. Opt-in tracks (P5–P6, compare vs mode 3)

### V6P5DeepReuse — deep-layers-only reuse (`FSR411_REUSE_MODE=4`) — DROP
Report: `downloads/vega_fast_v6/p5_deepreuse.md`; JSONs `p5_{legacy,dev,real,heldout,real_skip4,timing,timing_skip4,rga,warp_verify,unchanged,exact_default_legacy}.json`; commit `882815b` in `<checkout>` (tree clean; default/modes 1/3 unchanged — exact legacy 14/14 vs 899eaf1, clip0 FNVs identical).
- Design: mode 4 (`FSR411_REUSE_MODE=4`, opt-in; `FSR411_M4_SKIP_EVERY` default 2, 4 tested). PRE, pass1, pass3b, POST_A, POST_B every frame; frames `f%N==N-1` (never reset; k1 Standard 1080 only) skip pass2 and replace pass3a with `m4_warp_vega_fast.hlsl` (MV-warp previous frame's 480x270x32 int8 pass3a output into ping-pong gap buffers; scratch gap overlaps PRE S1 and is clobbered each frame). New `lite_pass3a_m4`/`lite_pass3b_m4` use u10. Warp = un-jittered 3x3 max-depth dilated MV, bilinear at `c + 0.25*scale*(vel*renderSize + jitter_cur - jitter_prev)`, off-screen same-cell fallback, int8 clamp. Verified vs numpy: 99.9998%/99.9999% int8 identical (rms 0.0015/0.0010, max abs 1).
- Paired timing (5 alternating reps, 19-frame runs, 4 warmup; boost regime PRE 2593 µs / pass1 2543 µs): default 13,043 full / 13,028 odd, amortized 13,036, wall p50/p95 33.27/34.05 ms. Mode 4: full 13,100 / odd 10,967 (pass2 0.2, **gap warp 470 µs**, pass3b +55), **amortized 12,034 (−7.7%)**; wall 33.13/34.14. Mode 3: steady 10,167–10,738, amortized 10,452 (−20%), wall 30.39/31.30. Mode 2: full 13,262 / odd 7,862, amortized 10,562 (−19%), wall 32.85/34.23. 1:4 cadence: amortized 12,754 (−3.3%), wall 33.59/35.53.
- Suites (approx): legacy 7/14 matrix (same as mode 3; fixes std_1055_q b99 5.94→0.060); dev 0/6 matrix, 3/6 target (mode 3 2/6); real 0/4 — FLIP max 0.210/0.259/0.243/0.150 vs mode 3 0.152/0.208/0.200/0.114, PSNR min 35.6/48.9/44.6/33.8 (late frames f5–f7 beat mode 3 on 3/4 clips); heldout 0/10, 6/10 target (same as mode 3). 1:4 real: FLIP max 0.075/0.107/0.087/0.049, PSNR min 46.5/55.5/51.2/44.6, still 0/4.
- RGA: m4_pass3a 77 VGPR/97 SGPR/4 KB LDS, m4_pass3b 84/90/0, m4_warp 37/54/0 (no spills).
- Verdict: DROP as a shipping mode — dominated by mode 3 (−7.7% vs −20% amortized, worse real FLIP max on all 4 clips; only 1:4 cadence gives near-default quality at −4%). Opt-in implementation kept in `882815b`.

### V6P6AdaptCheck — adaptive checkerboard guard + warp seam variants (KEEP opt-in, PARTIAL)
Report: `downloads/vega_fast_v6/p6_adaptcheck.md`; JSONs `p6_{real,dev,legacy,heldout,exact_default_legacy,timing,rga,real_adapt,real_f1/f2/f3}.json`; commit `bb666f8` in `<checkout>`, cherry-picked as `5f46955` on `vega-fast-v6` (opt-in, env-gated on top of mode 3; default and mode 3 as shipped unchanged — seam0 warp blob byte-identical `sha256 fe89b3c7…`, exact legacy 14/14 vs 899eaf1, clip1 FNV identical).
- **Guard (task 1):** `reimpl412_lite/checker_guard.hlsl` single-group 64x36 MV-magnitude reduce over the caller velocity texture (2304 samples, resolution independent) → 16 B `(mean |vel|_uv, frac > 0.01667, max, samples)`; host copies to readback and non-blocking `Map`s it one frame later; trigger `mean > 0.0125` (`FSR411_CHECKER_ADAPT_THR`) or `frac > 0.25` or NaN → runs the untouched full chain that frame. Guard cost **32–38 µs/frame**. Threshold calibration (mean screen-UV): clip0 0.0055, clip1 0.0259, clip2 0.0015, clip3 0.0002, temporal_mv 0.0035 → guard readback clip0 0.0058, clip1 0.0270 (frac 0.82 → full), clip2 0.0015, clip3 0.00024. 1-frame latency: clip1 frame 1 still checker, frames 2..7 full chain.
- **Seam variants (task 2):** `reimpl412_lite/checker_warp.hlsl` compiles `-DCHECKER_SEAM=0..3`, PSO picked from `FSR411_CHECKER_FEATHER` (bitmask, default 0). Bit 1 = 1-px boundary feather (DROP — regresses real_0/2/3); bit 2 = disocclusion confidence `saturate(1-|vOwn-vel|/0.0030)*saturate(1-(dmax-dmin)/0.35)` (KEEP — small win on all 4 real clips + temporal_mv_1080).
- **Paired timing** (5 pairs, 4 warmup, boosted clock, `p6_timing.json`): synth MV=0 adapt seam2 TOTAL 10205.0→10265.4 µs (+0.6%; WARP +58.6, GUARD +37.4), wall p50/p95 30.97/31.93→31.10/32.34; clip0 normal motion adapt seam2 10194.6→10400.5 (+2.0%), wall 31.07/31.65→30.99/31.78; clip1 fast pan (guard → full chain) 10199.2→13221.9 (+29.6% = full chain 13.22 ms), wall 31.14/35.13→34.33/35.51; synth MV=0 adapt seam0 10142.6→10783.0 (PRE clock-noise outlier +624; guard +37.3, warp +2.9), wall 30.88/31.85→31.25/32.53.
- **Suites** (ADAPT=1 FEATHER=2, baselines p5 mode 3): real **0/4 pass, 4/4 no-reg** — FLIP mean max **0.1594/0.1808/0.2226/0.1309** (base 0.1597/0.2287/0.2232/0.1313), real_1 PSNR 46.49→57.49, bmax 10.04→2.49, FLIP p99 0.7946→0.6164 (1-frame lag leaves f1 checker: 0.1808; f7 0.0909); dev **2/6 pass, 5/6 no-reg** (dev_2 46.28→45.88 dB from seam2; adapt-only 6/6); legacy **13/14 pass, 14/14 no-reg** — `temporal_mv_1080` now target PASS (PSNR 48.11→53.12, b99 0.0532→0.0233), target 9/14 vs 8; heldout **4/10 pass, 10/10 no-reg** (unchanged).
- **RGA:** guard 10 VGPR/26 SGPR/1024 B LDS/0 spills, ISA 1032; warp seam0 55/58/0, seam1 55/58/0, seam2 67/62/0, seam3 67/62/0, 0 spills.
- Verdict: KEEP opt-in (PARTIAL) — better quality on every real clip + legacy/dev/heldout, small normal-motion cost, full chain on fast pans (loses the −25% win there); not merged into default.

## 3. Merged build verification (`vega-fast-v6` = `899eaf1` + `e125a89` in `<checkout>`)

DLL `<work>/vf_v6_build/Release/amd_fidelityfx_upscaler_dx12.dll` (10,207,232 B, sha256 `1997b4bb1c0f60ff…`). Log `downloads/vega_fast_v6/v6_merged_verify.log`, JSONs `verify_v6_merged_*.json`.
- **exact legacy vs `899eaf1` (V5)**: **14/14 PASS**, 0 mismatch bytes (default bit-identical to V5).
- **exact heldout vs `899eaf1`**: **10/10 PASS**, 0 mismatch bytes.
- **approx dev** (baseline `verify_v4_dev_fix.json`): matrix **5/6** (dev_3 PSNR 31.20, same as V5), target 4/6, no-regression **6/6**.
- **approx real** (baseline `verify_v4_real_fix.json`, clips + HDR-FLIP): matrix **3/4**, target 0/4, no-regression **4/4**.
- **Paired timing, merged build vs `899eaf1`** (5 alternating pairs, 8 frames, 4 warmup excluded, GPU timestamps, `<work>/vf_v6_build/paired_merged.json`, boosted regime):

| pass | base us | v6 us | delta |
|---|---:|---:|---:|
| PRE | 2593.1 | 2417.4 | **−175.7 (−6.8%)** |
| pass1 | 2575.8 | 2576.3 | +0.5 |
| pass2 | 1323.4 | 1320.5 | −2.9 |
| pass3a | 1340.6 | 1343.0 | +2.4 |
| pass3b | 715.0 | 717.4 | +2.4 |
| POST_A | 2282.9 | 2286.4 | +3.5 |
| POST_B | 2221.1 | 2221.3 | +0.2 |
| **TOTAL** | **13071.7** | **12903.5** | **−168.2 (−1.29%)** |

- P3 RGA: PRE 36→35 VGPR (7 waves/SIMD), 70 SGPR, LDS 5,632→6,656 B, 0 spills; 112 `v_fma_legacy_f16`+58 `s_bfe` → 56 `v_pk_fma_f16`, SASS 877→780.
- V6P5 mode 4 (`882815b` in `<checkout>`) is opt-in and not merged (DROP — dominated by mode 3).
- V6P6 opt-in guard+seam2 (`bb666f8` → `5f46955` on `vega-fast-v6`, env `FSR411_REUSE_MODE=3 FSR411_CHECKER_ADAPT=1 FSR411_CHECKER_FEATHER=2`) merged as opt-in; default and mode 3 as shipped unchanged (exact legacy 14/14 vs 899eaf1).
- **Re-verified after the P6 merge** (`5f46955` build, DLL 10,516,992 B, log `v6b_merged_verify.log`, JSONs `verify_v6b_merged_*.json`): exact legacy vs 899eaf1 **14/14 PASS**; approx dev default **5/6** (no-reg 6/6); approx real mode 3 as shipped FLIP max 0.1597/0.2287/0.2232/0.1313 (identical to V5); approx real mode 3 + `CHECKER_ADAPT=1 CHECKER_FEATHER=2` FLIP max 0.1594/0.1808/0.2226/0.1309 (matches P6 agent).

## 4. Final state

- **`vega-fast-v6` (in `<checkout>`) = `e125a89` (P3) + `5f46955` (P6 opt-in) on top of `899eaf1` (V5).** Default `vega-fast` = `e125a89`: bit-exact vs V5, PRE −176 µs (−6.8%), total −168 µs (−1.29%).
- **Wins:** P3 (default, bit-exact, −1.29% total) and P6 (opt-in mode-3 upgrade: guard + seam2, better quality at +0.6–2% normal-motion cost, full chain on fast pans).
- **DROPs:** P1 audit (no codegen wins), P2 hist format (quality collapse), P4 pass3b (DDR-bound, variants worse/noise), P5 deep reuse (dominated by mode 3).
- **Why no bigger default win:** P1/P4 confirm the default chain is near the hardware limits — pass2/pass3a saturate the FP16 pipe, pass3b is DDR-bandwidth bound (~448 of 726 µs at 90–95% BW), PRE is fetch/upscale-bound (P3 captured the remaining ~160 µs stem codegen gap), no uncoalesced loads or unfused mul+add pairs exist. Quality is bit-exact vs V5 on all default suites (exact legacy 14/14, exact heldout 10/10).
