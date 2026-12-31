# VEGA_FAST_V5_SCORECARD

Branch `vega-fast-v5` (from `vega-fast-v4` @ `0228806`). AMD Radeon Vega 8
(gfx902), D3D12, 1280x720 -> 1920x1080. Reference = exact `vega-opt` provider.
Default `vega-fast` target stays `870f6bd` (V4 Track 1 fix) + opt-in reuse
modes; all V5 experiments are separate, env-gated, opt-in.

> Clock note: same as V4 — APU clock drifts (~4x boost vs sustained); all speed
> claims are paired alternating A/B medians measured in the same session under
> `<work>/gpu_v4.lock`.

## 0. TL;DR

| track | idea | verdict | headline numbers |
|---|---|---|---|
| **V5P1Fusion** | fuse POST_A+POST_B or PRE+pass1 into one dispatch (lab track7: -42..-44%) | **DROP** | bit-exact fused POST_A+POST_B but slower: POST pair 4538.6→5898.9 µs (+30.0%), full frame 13.15→14.65 ms (+11.4%); fused 91 VGPR/94 SGPR/13,824 B LDS, 8 waves/CU (baseline 12); DXC gfx902 lowers lane-varying-weight `mad` in runtime loops to `v_fma_legacy_f16` (no `v_pk_fma_f16`). Commit `b5c90a4` in `<checkout>`. |
| **V5P2Dcc** | POST_B as full-screen-triangle PS writing u1/u6 as RT-only (DCC) | **DROP** | DCC activates (`exp mrt compr vm`, 108 VGPR/0 LDS) but PS direct-load is slower than CS LDS path: clip0 POST_B 2717.6→3701.0 µs (+983), PRE +199, full frame **+8.5%**; synthetic +5.1%; dev 4/6, no-reg 6/6. Commit `430c196` in `<checkout>` (not merged). |
| **V5P3Tiles** | dirty/static 16×16 tile skipper via ExecuteIndirect | **DROP** | real static tiles: clips 0–2 0.0%, clip3 68.3% MV-static / **2.8% content-static / 0.1% chain-static / 0.0% exact**; **0.0%** pass tiles bit-identical across frames in every heavy pass (jitter 0.625–1.32 px); break-even ~15% not met; no code change. |
| **V5P4FeatReuse** | `FSR411_REUSE_MODE=2`: warp pass3b features, skip pass1–3b | **PARTIAL** (opt-in) | odd frame = PRE + warp (0.75 ms) + POST_A + POST_B = **7.87 ms**; amortized **10.45–10.87 ms** (vs mode 1 7.69 ms, baseline 13.06 ms) → −17–20%/frame; suites target legacy 3/14, dev 3/6, real 0/4, heldout 6/10 (mode 1: 3/14, 2/6, 0/4, 6/10); real FLIP max 0.243/0.291/0.289/0.163; fixes std_1055_q (b99 6.5→0.076) and std_1080_rcas (−70→39.4 dB); 2-frame MV composition does not fix temporal growth. Commit `98fff81` in `<checkout>`. |
| **V5P5Checkerboard** | `FSR411_REUSE_MODE=3`: 50% checkerboard tile refresh per frame | **KEEP opt-in** | GPU pass total **13.43→10.05 ms (−25.2%)** every frame; frame p50/p95 **35.00/38.58→31.43/35.07 ms**; real HDR-FLIP **0.152/0.208/0.200/0.114** (better than V4 mode 1 0.175/0.228/0.211/0.124 on every clip); legacy 7/14 (mode1 3/14), dev 0/6, real 0/4, heldout 0/10 (target 6); CAS bug fixed; default exact 14/14. Commit `1013031` in `<checkout>`. |
| **V5P6SmoothSkip** | complexity-gated smooth-tile skip (ClassSR-style) | **DROP** | Step 1 gate failed → no prototype. Skip-% at t=0.15 (p95 mu-law luma, 1-tile halo): clips 23.0/19.0/15.7/23.7%, synth 43.9% — but at that skip the Lanczos+history ceiling loses **9.4–13.1 dB** PSNR and **+51–96%** FLIP mean (p99 2.6–5.8x); near-exact skip fraction is only **0.0–0.2%** on real clips (no-reg bar). Seams 1.4–2.1x baseline. No code change, <checkout> clean @0228806. |
| **Moon1Fuse** | pass3a+3b / POST_A+POST_B fused | **DROP** | both bit-exact but slower: pass3a+3b pair 2059.4→2805.5 µs (+36%), total +9.5%; POST_A+POST_B pair 4552.6→7576.6 µs (+66%), total +24.5%; occupancy/barrier loss. Commit `85e2eb2` in `<checkout>`. |
| **Moon2Post** | POST_B hoisted addresses, 8 exp2, FMA | **DROP** | POST_B −76.5 µs (−3.46%), total −72.1 µs (−0.55%) vs vf_v3, but dev matrix 5/6→3/6 (dev_0 border_max_rel 0.586→0.945, dev_1 PSNR 58.25→57.95); 9→5 Gaussian factorization overflows f32 → NaN. Commit `1842961` in `<checkout>`. |
| **Moon3Neural** | pass1 magic-conversion / rdrop / pass3b CT2D | **DROP** | E1 pass1 magic int8→f16 bit-identical but pass1 2579→5716 µs (+121.6%), total +23.6%; E2 rdrop hidden 56/56 quality collapse (dev 0/6, dev_0 21.72 dB); E3 pass3b LDS CT2D conversion bit-identical, −0.3% (noise; pass3b is DDR-bandwidth bound ~33 MB/frame). No commit (checkout clean at 2fb7bee). |
| **Moon4Pre** | PRE history sharpening / stem ablation | **DROP** | HISTORY_MODE=2 (1-tap bilinear) fails dev_2 (55.56→54.76 dB), no-reg 5/6; HISTORY_MODE=3 fails badly (dev −0.7…−10 dB); DILATE=2 dev_2 56→47 dB; GAUSS negligible. Lead: packed-FP16 7→16 stem = 52% of PRE DXIL ops, skipping saves −605 µs PRE (−23%) / −695 µs total. Commit `e82d023` in `<checkout>`. |
| **Moon5Arch** | bypass neural stages (copy features) | **DROP** | v1 −41.7% (13.2→7.7 ms) but dev 0/6, legacy 0/14, min PSNR 10–53 dB; v2 −25.4%, v3 −16.4% both 0/6. Commit `6c5e2e1` in `<checkout>`. |

## 1. Head-to-head vs V4

V4 baseline numbers for comparison (`VEGA_FAST_V4_SCORECARD.md`):
- default `vega-fast` (`870f6bd`): full frame ~13.1–13.2 ms (boosted clock), legacy 14/14, dev 5/6, real 3/4.
- `FSR411_REUSE_MODE=1` (`0228806`): reuse frame ~2.3 ms, amortized ~7.9 ms (−41%); suites legacy 3/14, dev 2/6, real 0/4, heldout 2/10; real reuse-frame PSNR 35.5/42.8/40.6/34.4, HDR-FLIP mean 0.205/0.270/0.238/0.142.

## 2. Per-track details

### V5P2Dcc — POST_B pixel-shader MRT + hardware DCC (DROP)
Report: `downloads/vega_fast_v5/p2_dcc.md`, dev verify `p2_dev.json`.
- Ported `lite_postpass_b_ct32.hlsl` to `ps_6_6` full-screen-triangle PS writing u1 hist (RGBA16F) and u6 rec (RGBA8) as SV_Target0/1 on RT-only resources; u2 stays caller UAV; RT-only hist/rec + `ClearRenderTargetView` zeroing; per-ring RTV heaps; graphics PSO with fullscreen VS; `OMSetRenderTargets` + `DrawInstanced(3,1,0,0)`.
- PS direct loads (no LDS) with packed int8 t18 weight loads (8×uint4, 128 B/px) instead of 32 dynamic FP32 loads: POST_B 8.48 → 3.56 ms on stress.
- RGA: PS 108 VGPR / 46 SGPR / 0 LDS / 0 spills, 2 `exp mrt compr vm` + 1 `image_store glc`; baseline CS 83 VGPR / 13,824 B LDS / 0 spills.
- Paired medians (5 alternating runs): real clip0 POST_B 2717.6→3701.0 µs (+983), PRE 3674.6→3873.6 (+199), total 15057→16339 (+1282, +8.5%); synthetic stress POST_B 2327.4→3556.2 (+1229), total 13758→14462 (+704, +5.1%). Scalar-weight PS best case (pk=0, wrong output): POST_B 2256.5→2778.6 (+522) — direct-load PS inherently slower than CS LDS-tile path.
- Real entropy clip0 f7: hist H=5.78 bits (zlib 0.66), rec H=7.13 (0.90), out H=7.38 (0.84) — moderately compressible only.
- Dev verify (approximate): matrix 4/6 (same absolute bar as baseline 4/6; dev_3/dev_4 fail identically), no-regression 6/6.
- Verdict: DROP — DCC works but the PS direct-load + weight handling costs more than DCC saves on real content; PRE also pays decompression.

### V5P3Tiles — static/dirty-tile skipper (DROP)
Report: `downloads/vega_fast_v5/p3_tiles.md`, data `p3_tiles.json`.
- 16×16 tile fractions (mean frames 1..7): clips 0–2: 0.0% MV-static; clip3: 68.3% MV-static, 2.8% content-static, 0.1% chain-static, 0.0% exact; dev_1 94.7% exact; dev_2 91.6% exact; dev_4 1.5% exact; dev_5 0.0% exact (dither). 32×32 nearly identical.
- Why: Halton jitter shifts PRE sampling grid 0.625–1.32 output px between frames; PRE/reuse do not cancel jitter (JITTERED_MV=0, flags=0).
- Per-pass output change (`ORACLE_DUMPSTAGE` snapshots, consecutive frames): **0.0%** of pass tiles bit-identical in every heavy pass and dumped case; real clips mean |Δ| 6.6–20.8 int8 LSB; even tolerant `tile mean |Δ| ≤ 4 LSB` selects 0.0% for pass1/pass2/pass3a/pass3b/POST_A on all 4 clips.
- Break-even: mask 183 µs over 39.11 ms heavy passes → optimistic amortized 0.5–2.0%; real static 0.0–2.8% → no implementable mask reaches break-even; does not complement V4 reuse.
- No prototype built (gate not met), no code change.

### Moon2Post — POST_B micro-optimization (DROP)
Report: `downloads/vega_fast_v4/moonshot2_post.md`, commit `1842961` in `<checkout>`.
- Hoisted `g_tile` tap addresses, center-tap-normalized Gaussian weights (8 exp2, overflow-free), FMA accumulation, hoisted `1/tw` and `1/exposure`; edge tiles keep the exact 9-tap formula.
- Paired medians: vs vf_v3 (8 pairs) total 13003.0→12931.0 µs (−72.1, −0.55%), POST_B 2211.2→2134.7 µs (−76.5, −3.46%); isolated vs unmodified HEAD (5 pairs) total −92.5 µs (−0.71%), POST_B −81.6 µs (−3.67%).
- Dev verify: matrix 3/6 (HEAD 5/6), target 4/6, no-reg 5/6 → FAIL (dev_0 border_max_rel 0.586→0.945; dev_1 PSNR 58.25→57.95). ~1e-7 FP trajectory changes through half-precision history/recurrent feedback flip fragile gates.
- 9→5 Gaussian factorization algebraically exact but f32 intermediate overflow → NaN.

### Moon5Arch — bypass neural stages (DROP)
Report: `downloads/vega_fast_v4/moonshot5_arch.md`, commit `6c5e2e1` in `<checkout>`.
- v1 (pass1–3b replaced by PRE plane copy): −41.7% (13,218.6→7,702.6 µs) but dev 0/6 (target 2/6), legacy 0/14, min PSNR 10.2–53.2 dB, b99rel up to 4.23.
- v2 (pass2–3b empty, POST_A reads pass1 plane): −25.4% (9,860.8 µs), dev 0/6 target 3/6.
- v3 (POST_A empty, POST_B reads S2×0.5): −16.4% (11,053.7 µs), dev 0/6 target 3/6.
- Every neural stage carries real learned detail; the wall cannot be broken without re-fitting downstream weights.

### V5P5Checkerboard — 50% checkerboard tile refresh (`FSR411_REUSE_MODE=3`) — KEEP opt-in
Report: `downloads/vega_fast_v5/p5_checkerboard.md`, commit `1013031` in `<checkout>` (not merged into vega-fast-v5 yet).
- Tiles = 16x16 cells of the half-res 480x270 plane (= 32x32 px in 960x540 passes, 64x64 output px); 30x17 = 510 tiles, 255 active/frame, parity `((tx^ty)&1)==frame_idx&1`; active tiles enumerated arithmetically in-shader from SV_GroupID (two baked-parity PSO variants per pass — no tile-list/indirect buffer).
- New tiled shader variants of pass1 (retiled 32x16 px group, 16 KB LDS), pass2, pass3a, pass3b, POST_A, POST_B (per coloursource), plus `checker_warp` = V4 RGB warp + bilinear recurrent warp + CAS expand gated on `rcas_enabled==0` (fixes mode-1 double-expand).
- Halo: strict expansion would be 2.25x; instead the 1-cell 480 ring is 1 frame old (checkerboard flips) while POST_A runs on the complete mixed pass3b plane (visible boundary = warp boundary).
- History/recurrent ping-pong (`histTex_`/`hist2Tex_`, new `rec2Tex_`), no copies; UP/DRS/2160-class and odd-width outputs fall back to the full chain.
- Paired timing (5 pairs x 18 frames, 4 warmup, alternating A/B, `p5_timing.json`): GPU pass total 13.43→10.05 ms (−25.2%); PRE 3085.6→2594.1, pass1 2538.7→1504.6, pass2 1282.6→846.1, pass3a 1325.6→822.2, pass3b 727.7→447.7, POST_A 2295.4→1207.4, POST_B 2226.2→1145.6, warp +1490 µs; frame wall p50/p95 35.00/38.58→31.43/35.07 ms. Every frame ~10.1 ms GPU (mode 1 alternates 13.4/2.3, amortized ~7.9 ms).
- Suites (approx, mode 3): legacy 7/14 (sanity 13, target 8; mode 1 was 3/14), dev 0/6 (sanity 3, target 2, same as mode 1), real 0/4 — HDR-FLIP mean 0.152/0.208/0.200/0.114 vs mode 1 0.175/0.228/0.211/0.124, PSNR flat; heldout 0/10 (sanity 4, target 6 vs mode 1 2/6). `std_1080_rcas` sanity now passes; `std_1055_q` bottom-edge and MV-less archetypes inherited.
- RGA: pass1 49 VGPR/16 KB LDS, pass2 84/4 KB, pass3a 77/4 KB, pass3b 84/0, POST_A 74/0, POST_B 83/13.8 KB, warp 55/0; no spills.
- Default exact vs 0228806: 14/14, 0 mismatch bytes.

**Merged build verification** (commit `899eaf1` on `vega-fast-v5` in `<checkout>` = 0228806 + cherry-picked 1013031; DLL `<work>/vf_v5_build/Release/amd_fidelityfx_upscaler_dx12.dll`, 10,198,016 B, sha256 `9a1c5b10…`; JSONs `verify_v5_merged_*.json`, log `v5_merged_verify.log`):
- exact legacy vs 0228806: **14/14 PASS** (default bit-identical to V4).
- approx dev, default (reuse off): matrix **5/6** (dev_3 PSNR 31.20 — same as 870f6bd), target 4/6, no-reg 6/6.
- approx dev, `FSR411_REUSE_MODE=3`: matrix **0/6**, target 2/6.
- approx real, `FSR411_REUSE_MODE=3`: matrix **0/4**, target 0/4; per-clip max FLIP mean **0.1597/0.2287/0.2232/0.1313**, PSNR min 37.4/46.5/37.2/35.1.

### Moon1Fuse — pass3a+3b and POST_A+POST_B fusion (DROP)
Report: `downloads/vega_fast_v4/moonshot1_fusion.md`, commit `85e2eb2` in `<checkout>` (variant target `vega-fuse`).
- pass3a+pass3b fused (`lite_pass3ab_fused.hlsl`, keeps packed int8 PW2 words in registers instead of the 8.3 MB gap; PASS_7 no-op; 16x4 groups): paired medians (5 alternating runs vs vf_v3): pass3 pair 1334.9+724.5=2059.4→2805.5 µs (+36%), total 13098.6→14339.7 µs (+9.5%).
- POST_A+POST_B fused (pv staged in 4 KB LDS, PASS_25 no-op): POST pair 2295.8+2256.8=4552.6→7576.6 µs (+66%), total 13077.4→16285.3 µs (+24.5%).
- Root cause: combining the heavy neural body drops the consumer kernel's occupancy and leaves half the group idle at the barrier.
- Correctness: dev verify 5/6 (target 4/6, no-reg 6/6); output FNVs identical to unfused HEAD.

### V5P1Fusion — POST_A+POST_B intra-dispatch fusion (DROP)
Report: `downloads/vega_fast_v5/p1_fusion.md`, commit `b5c90a4` in `<checkout>` (`lite_postpass_fused_vega_fast.hlsl`, env `FSR411_VEGA_FUSED_POST=1`).
- 128-thread 16x16-cell group: POST_A for 2 packed cells (exact duplicated-weight `v_pk_fma_f16`), pvA/pvB in registers (no 8.3 MB u11 pv write/read, no UAV barrier), then `g_rep`+`g_tile` in LDS and exact POST_B CT2D+Gaussian for both cells; runtime-bound DW tap loop to keep SGPRs in budget.
- Paired medians (5 alternating rounds, 5 frames): POST pair 2294.6+2244.0=4538.6→5898.9 µs (+1360, +30.0%); full frame 13150.7→14653.4 µs (+11.4%). Bit-exact stress fnv `43565ae5a3d9fb04`.
- Dev verify: matrix 5/6 (dev_3 PSNR 31.20 fail, dev_0 border_p99_rel warning — same as baseline), no-reg 6/6, target 4/6.
- RGA: baseline POST_A 74 VGPR/94 SGPR/0 LDS, POST_B 83/94/13,824 B, both 12 waves/CU; fused 91 VGPR/94 SGPR/13,824 B, 0 spills, 8 waves/CU, 30.4 KB ISA, 1,344 static `v_pk_fma_f16`.
- Why it loses: POST_B CT2D needs full 16-ch pv → group runs POST_A → barrier → POST_B serially (no intra-wave overlap); SGPR pressure 102–104 → CT2D weight loads degrade to 128–296 `dwordx4` + hundreds of `s_waitcnt`; 8 waves/CU. A 256-thread channel-pair POST_A hit 64 VGPR/82 SGPR/16 waves but DXC lowered lane-varying-weight `mad` inside runtime loops to 2× `v_fma_legacy_f16` + `s_bfe_u32` (0 `v_pk_fma_f16`; only constant-trip unrolled code emits it). Consistent with Moon1Fuse (+66%).
- Flagged DXC limitation for other agents: runtime-loop lane-varying FP16 mad scalarizes on gfx902.

### Moon4Pre — PRE history/stem (DROP)
Report: `downloads/vega_fast_v4/moonshot4_pre.md`, commit `e82d023` in `<checkout>`.
- Ablation: packed-FP16 7→16 stem is 52% of PRE DXIL ops (764/1459) and costs −605 µs PRE (−23%) / −695 µs total when skipped (5 paired runs, PRE 2647→2042 µs, total 13431→12736 µs).
- HISTORY_MODE=2 (1-tap bilinear): PRE saving ~300–385 µs (12–15%), median −165 µs; dev matrix 4/6 vs base 3/6, no-reg 5/6 (dev_2 55.56→54.76 dB); dev_4 improves; real clips fail much harder (V3: real_0 −3.4 dB).
- HISTORY_MODE=3 (1 bilinear + LDS 2x2 quad box-unsharp + anti-ringing clamp): dev PSNR −0.7…−10 dB; without clamp mu-law explodes (dev_0 −56 dB); QuadReadAcross variant unusable (dxc sinks quad ops into divergent branches).
- DILATE=2 (dev_2 56→47 dB), GAUSS negligible per DXIL census (−21 ops).

### Moon3Neural — middle-pass micro-optimizations (DROP)
Report: `downloads/vega_fast_v4/moonshot3_neural.md`, no commit (checkout clean at `2fb7bee`).
- E1 pass1 magic int8→f16 conversion (`vf_magic_pair` + 4-pixel reuse, replaces unpack+sitofp): output bit-identical (fnv equal) but pass1 2579→5716 µs (+121.6%), total 13188→16306 µs (+23.6%) — byte extraction on vector ALU costs more than unpack+sitofp on gfx902.
- E2 rdrop hidden 56/56 (`-DLITE_P2_HIDDEN_G=7 -DLITE_P3_HIDDEN_G=7`): quality collapse — dev 0/6, dev_0 21.72 dB (base 38.62), dev_3 14.18, dev_4 37.80.
- E3 pass3b convert 32 int8 CT2D activations once in LDS instead of 4x per subpixel: bit-identical, pass3b 1263→1259 µs (−0.3%, noise); pass3b is DDR-bandwidth bound (~33 MB/frame).
- Why no win: pass2/pass3a run at ~630 G packed-FMA/s ≈ 100% of the Vega 8 FP16 pipe at ~1.25 GHz; pass3b is memory-bandwidth bound; pass1's int8 conversion path is already cheapest.
- Dev verify (bit-identical candidate): matrix 5/6 (dev_3 PSNR 31.20), target 4/6, no-reg 6/6.

### V5P6SmoothSkip — complexity-gated smooth-tile skipping (DROP)
Report: `downloads/vega_fast_v5/p6_smoothskip.md`, data `p6_smoothskip.json`; no code change, `<checkout>` clean @ 0228806.
- Metric: 16x16 output tiles, p95 `|dx|+|dy|` in mu-law luma, 1-tile halo dilation, 8-frame mean. Skip-% vs threshold (0.01 / 0.05 / 0.1 / 0.15 / 0.2 / 0.3):
  clip0 0.0/0.0/4.7/23.0/45.9/77.4; clip1 0.0/0.5/6.3/19.0/39.5/85.1; clip2 0.0/0.7/9.1/15.7/22.5/49.4; clip3 0.0/0.2/4.6/23.7/45.7/84.4; dev_1 97.3/97.3/98.0/98.4/99.0/99.5; dev_5 68.3/100/100/100/100/100; synth 33.2/36.3/39.4/43.9/49.5/76.0.
- Ceiling (skipped tiles = Lanczos-3 of low-res color + 0.9 MV-warped history blend in mu-law, R11G11B10 quantized; HDR-FLIP/PSNR vs vega-opt ref):
  - near-exact (no-reg bar: PSNR >= base−0.25 dB, FLIP mean <= base·1.15+0.002): **0.0–0.2%** on real clips (clip3 t=0.05 0.2%, −0.12 dB; clip0 0.0%; clip1 fails at 0.5%, −0.48 dB; clip2 fails at 0.7%, −1.41 dB).
  - at t=0.15 (>15% gate): PSNR **−9.4…−13.1 dB** (clip0 51.69→42.05, clip1 69.28→59.87, clip2 65.59→53.37, clip3 48.96→35.85; Lanczos-only 15.5–19.5 dB); FLIP mean **+51–96%** (clip1 0.0504→0.0980, clip3 0.0321→0.0630), p99 **2.6–5.8x** (clip1 0.145→0.651, clip3 0.089→0.514).
  - synth 35%-sky: 33.2% skip at t=0.01 costs 1.49 dB (40.59→39.10) and +0.0086 FLIP mean; dev_1 97% skip: 59.05→42.94; dev_5 68% skip: 65.61→53.00.
  - seams: skipped/active tile-boundary discontinuity 1.4–2.1x baseline, up to +0.41 mu-law above reference at t=0.15.
- Step 2 (ExecuteIndirect prototype) not built (gate failed). No GPU ms / RGA / suite runs.

### V5P4FeatReuse — feature-space reuse (`FSR411_REUSE_MODE=2`) — PARTIAL (opt-in)
Report: `downloads/vega_fast_v5/p4_featreuse.md`, commit `98fff81` in `<checkout>` (not merged).
- Mode 2 (opt-in): odd frame = PRE + `feature_warp_vega_fast.hlsl` (28 VGPR / 46 SGPR / 0 LDS / no spills; 3x3 max-depth dilated MV, jitter-compensated bilinear warp of previous full frame's pass3b S2 int8 plane 960x540x16, off-screen → same-cell fallback; warp math verified vs offline numpy 99.97% int8 identical, rms 0.017) + POST_A + POST_B (+CAS). Second scratch arena `featScratch_` bound as POST `u11` on odd frames; previous-jitter in POST CB `pad` slot.
- Mode-1 2-frame MV check (`FSR411_REUSE_MODE=1` + `FSR411_REUSE_MV2=1`, LINEAR): `VEGA_FAST_REC_MV2` PRE variant composes `mv2` for the recurrent sample; default and plain mode 1 bit-identical.
- Paired timing (5 reps, medians, `p4_timing.json`): baseline full 13,030 µs / amortized 13,055 µs; mode 2 odd 7,871 µs (PRE 2592 + warp 748 + POST_A 2268 + POST_B 2206), amortized 10,874 µs; mode 1 odd 2,299 µs, amortized 7,689 µs. → mode 2 saves 2.2–2.6 ms/frame (17–20%), about half of mode 1.
- Suites (mode 2): target legacy 3/14, dev 3/6, real 0/4, heldout 6/10 (mode 1: 3/14, 2/6, 0/4, 6/10); sanity 13/14, 2/6, 0/4, 4/10. Real max FLIP mean 0.243/0.291/0.289/0.163, PSNR min 33.9/53.6/42.5/33.1. Better than mode 1 on real_1/real_2 (reuse-frame PSNR +7/+3.7 dB mean, late frames up to +15 dB), worse on `temporal_mv_1080` (36.0 vs 46.5 dB — huge constant MV → all off-screen, no fresh-feature source). Fixes two mode-1 defects: `std_1055_q` b99 6.5→0.076, `std_1080_rcas` PSNR −70→39.4.
- Mode-1 mv2: heldout 6/10 both; seed-110 rmse growth 2.37→2.44 — composition does not fix the temporal-growth failures (recurrent misalignment is not the driver).
- Verdict: PARTIAL — keep as opt-in mode 2; not a gate winner (border ring b99 0.26–0.61, odd-frame PSNR<38 persist, ~2x slower per odd frame than mode 1).

## 3. Final state

- **Ships (opt-in):** `FSR411_REUSE_MODE=3` checkerboard (commit `1013031`, merged as `899eaf1` on `vega-fast-v5` in `<checkout>`, built into `<work>/vf_v5_build`) — the only track with a real full-frame GPU win (−25.2%, flat pacing) and better quality than V4 mode 1 on every real clip; default (reuse off) is bit-identical to `0228806` (exact legacy 14/14).
- **Also available (unmerged, opt-in):** mode 2 feature-space warp (`98fff81` in `<checkout>`) — −17–20%/frame, fixes std_1055_q/std_1080_rcas, better on real_1/real_2.
- **DROPs (measured):** P1 fusion, P2 PS-MRT+DCC, P3 static tiles, P6 smooth-tile skip, Moon1Fuse, Moon2Post, Moon3Neural, Moon4Pre, Moon5Arch.
- **What the numbers say:** on Vega 8 the full chain is ~13.1 ms; pass2/pass3a saturate the FP16 pipe, pass3b is DDR-bandwidth bound, fusion loses occupancy/barriers (DXC scalarizes runtime-loop FP16 mad on gfx902), PS direct-load is slower than CS LDS, and any tile skip (static or smooth) fails the quality bar because jitter + recurrent feedback + int8 requantization change every tile. The only viable speed lever found is **halving the neural work per frame** via checkerboard refresh (mode 3) or feature-space reuse (mode 2), both opt-in and both still far above the absolute quality bar on real clips (warped half has no neural refresh).
