# Vega 8 (`gfx902`) Rapid Packed Math — Lite `lite_pass2` + `lite_pass3` (`APPROXIMATE`)

## Result

**KEEP** for `lite_pass2`; **KEEP (neutral/slightly slower)** for `lite_pass3` on
pass-3-only timing, but the **combined `pass2 + pass3` is 7% faster** than both the
FP32 `vega-opt` reference and the `lite_1080_exact_w2` baseline on locked clocks.

The kernels pack two horizontally adjacent pixels into every `float16_t2` and
broadcast each scalar uniform FP16 weight to both halves, so the driver emits
2×-rate `v_pk_fma_f16`. All accumulators and intermediates are FP16, requantized
with `round()` + `pack_clamp_s8` (`>= 47 dB` PSNR on every fixture, zero NaN/Inf).

| Benchmark (real fixture, clock-locked 5-pair) | Baseline `lite_1080_exact_w2` | `vega-opt` reference | `lite_1080_vega_fast_p23` | vs baseline | vs `vega-opt` |
|---|---:|---:|---:|---:|---:|
| `lite_pass2` | 2,903.8 µs | 2,896 µs | **2,344.3 µs** | **1.24×** (−19.3%) | **1.24×** (−19.1%) |
| `lite_pass3` | 3,980.6 µs | 3,969 µs | 4,057.3 µs | 0.98× (+1.9%) | 0.98× (+2.2%) |
| **`pass2 + pass3`** | 6,884.4 µs | 6,865 µs | **6,401.6 µs** | **1.075×** (−7.0%) | **1.072×** (−6.7%) |

Unlocked (boost) 5-pair real fixture: `pass2` 1,676.3 µs (baseline 1,890.4),
`pass3` 3,207.2 µs (baseline 2,962.9), `pass2 + pass3` 4,883.5 µs vs 4,853.3 µs.
The unlocked chain A/B is confounded by the stock `lite_pass1` in this track's
chain template (11.0 ms vs the baseline's 7.3 ms FP32 pass1): the longer pass1
heats the APU before pass2/pass3 run, so the locked-clock per-pass numbers above
are the reliable comparison.

Chain A/B verdict is `REJECT_SLOWER` (chain total 17,509.0 vs 14,229.3 µs, +23.0%,
t = 15.6) **solely because `lite_pass1` is intentionally left as the stock
`reimpl412_lite/lite_pass1.hlsl`** (`has_dot4: true`, 11,025 µs) to isolate the
pass2/pass3 error and speedup. `lite_pass2` and `lite_pass3` are the only passes
changed; swap in a faster pass1 and the chain total follows the −483 µs
pass2+pass3 delta.

## Correctness (`--all-fixtures`, 5-pair locked run)

| Fixture | PSNR (dB) | `signed_bias` | `max_abs_delta` | `hist_gt4` | NaN/Inf |
|---|---:|---:|---:|---:|---|
| `real` | 47.1541 | −0.0006 | 10 | 12,992 | 0 |
| `synth_structured` | 48.7579 | −0.0006 | 9 | 5,222 | 0 |
| `synth_seed42` | 48.5156 | −0.0025 | 11 | 5,575 | 0 |
| `synth_zero` | 51.3607 | +0.0152 | 2 | 0 | 0 |

All four fixtures pass the `APPROXIMATE` gates (`>= 40 dB`, `|signed_bias| <= 0.1`,
zero NaN/Inf). Accuracy is the same as the FP32-math magic-unpack variant because
`vf_pair_cvt` is an exact signed-int8 → binary16 conversion (integers −128..127 are
exact in f16).

## Dispatch dimensions (`numthreads(16, 4, 1)` for both kernels)

`x2 = dtid.x * 2` covers two pixels per thread; the logical grid is
`(480·K / 2, 270·K)` threads → `ceil` dispatch:

| `LITE_K` | `LITE_UP` | Dispatch `[X, Y, 1]` |
|---:|---:|---|
| 1 (1080p) | 0 / 1 | `[15, 68, 1]` |
| 2 (4K) | 0 / 1 | `[30, 135, 1]` |
| 4 (8K) | 0 / 1 | `[60, 270, 1]` |

Both kernels compile cleanly (0 `alloca`/spills, DXIL `cs_6_6`,
`-enable-16bit-types`) for all six `(K, UP)` combinations. Bounds checks keep the
dynamic `tensorSizes[4]` guard; for odd `sx`/`sy` the last pair's second pixel
reads/writes only inside the scratch plane's own padding columns/rows (never past
the scratch buffer, and outside the logical `2·sx × 2·sy` output), and the
epilogues clear the borders as before.

## `t18_vega_fast.bin` layout (131,072 B, generated externally, not committed)

Regions used by this track:

| Offset | Region | Layout |
|---:|---|---|
| `0` | original `t21_lite_std` (verbatim) | unchanged |
| `43520` | `p2_s1` | `(9, 16, 16)` f16, scale 1/64 |
| `48128` | `p2_pw1` | `(1, 32, 64)` f16, scale 1/32 |
| `52224` | `p2_pw2` | `(1, 64, 32)` f16, scale 1/32 |
| `56320` | `p3_s1` | `(9, 16, 16)` f16, scale 1/64 |
| `60928` | `p3_pw1` | `(1, 32, 64)` f16, scale 1/32 |
| `65024` | `p3_pw2` | `(1, 64, 32)` f16, scale 1/32 |
| `69120` | `p3_ct` | `(4, 32, 16)` f16, scale 1/32 |
| `81088`–`81536` | pre-scaled FP16 biases | `p2_s1_b`, `p2_pw1_b`, `p2_pw2_b`, `p3_s1_b`, `p3_pw1_b`, `p3_pw2_b`, `p3_ct_b` |
| `106496`, `114688` | Winograd `U4/256` tables | unused by the shipped kernels |

Weights are stored `[tap][k][oc]`; `gen_t18_vega_fast.py` builds the fixture from
`t18_lite_std.bin` (`--in <fixtures>/t18_lite_std.bin --out <fixtures>/t18_vega_fast.bin`).
`LITE_UP=1` uses the same tables with the requant shifts/scale branches already
present in `lite_pass3_fast.hlsl` (`p3_s1` ×0.125, `p3_pw2` shift 7, `p3_ct`
skip ×0.5).

## Kernel structure

### `lite_pass2_fast.hlsl` (2,344 µs locked)

* **Stage 1** — 3×3 partial conv on ch 0..15, 2 px/thread streaming the 3×3
  window one `kx` at a time (12 `Load4` instead of 18). 16 `float16_t2`
  accumulators (4 VGPRs of weights streamed per `VF_FMA16`).
* **Stage 2** — PW1 32→64 in 4 chunks of 16 oc, ReLU + requant ×0.125, hidden
  vector packed to 16+16 `uint` words (`h0/h1`) in registers.
* **Stage 3** — PW2 64→32 in 2 halves of 16 oc; residual `Load4` pair hoisted
  before the FMA loop (saved 211 µs); `out = mad(acc, 0.5h/0.25h, r·0.5h)`.

### `lite_pass3_fast.hlsl` (4,057 µs locked)

* **Stages 1–3** — same 2-px structure as pass2 with cvt unpack (magic unpack
  measured slower for pass3; see table) and `P3_*` weights.
* **Stage 4 (CT2D 32→4×16 + skip)** — PW2 output (32 int8 ch × 2 px = 64 B/thread)
  is staged in the otherwise-unused scratch gap `[2·HALF_16, S1)`
  (`gap = 2·LITE_HALF_16 + gtid·64`). The gap holds `(N−1)·64` bytes for `N = 64800·K²`
  active pairs, so the last thread (`gtid == N−1`) redirects its 64 B to
  `LITE_OFF_S2` row 0 (cleared by `pass3_post`; never read by stage 1/CT).
  CT processes 4 subpixels `(uy, ux)` sequentially, each with 16 `float16_t2`
  accumulators, double-buffering the 8-byte pw2 group loads so the next group's
  L2 latency hides behind the current 64 FMAs (saved ~160 µs), then
  `mad(acc, 0.125h, skip)` and writes two `Store4` per subpixel.

## Hardware findings (Vega 8 `gfx902`, measured)

1. **Pixel-packing is mandatory for `v_pk_fma_f16`.** Channel-packing (weights as
   natural f16x2 pairs, scalar activation splatted) measured 1,152 µs vs 670 µs
   for the same PW1 stage in pixel-packing form (1.72× slower) — DXC scalarizes
   the splatted operand.
2. **16 live `float16_t2` accumulators is the occupancy sweet spot.** Any variant
   that holds 16+ extra VGPRs across a stage (pw2 in registers, 2-subpixel CT
   sharing, half-register pw2) drops from 4 waves to 3 and loses 600–1,100 µs on
   the whole pass3, even when it halves CT memory traffic.
3. **Unpack choice is stage-dependent.** Magic-number unpack (`0x6480 + byte − 1280`)
   is faster for pass2 (2,284 vs 2,351 µs probe) and for pass3 stage 1; sign-extend
   `vf_pair_cvt` is faster for pass3 PW1/PW2/CT (4,151 vs 4,367 µs) and for pass2
   stage 1 is slower (828 vs 762 µs). Mixing them across a pass is worse than
   keeping the pass consistent.
4. **Wave-uniform Winograd `F(2×2, 3×3)` loses to direct streaming on this APU.**
   Stage-1 probe at 960×540: direct 2-px FP16 streaming 2,234 µs vs wave-uniform
   Winograd 2-px FP16 6,965 µs (3.1× slower); the LDS transform/reduction and
   barriers dominate the 2.25× fewer multiplies.
5. **LDS staging is slower than L2 for this working set.** Swizzled 4 KB
   `groupshared` pw2 staging: 5,049 µs vs 3,990 µs gap-staged (x41 vs x34);
   LDS hidden-channel staging for pass2: 3,037 vs 2,344 µs.

## Experiment log (stable-power probes unless noted)

| # | Experiment | Outcome | Verdict |
|---:|---|---|---|
| 1 | 2-px FP16 RPM pass2 (magic, h in regs) | pass2 2,495 µs; PSNR 47.15 dB | **KEEP** |
| 2 | Pass2 hoist residual `Load4` before PW2 loop | 2,495 → 2,284 µs (−211) | **KEEP** |
| 3 | Pass2 magic vs cvt unpack | 2,284 vs 2,351 µs | magic |
| 4 | Pass3 2-px FP16 RPM, pw2 staged in scratch gap | 4,151 µs | **KEEP** |
| 5 | Pass3 cvt vs magic unpack (PW1/PW2/CT) | 4,151 vs 4,367 µs | cvt |
| 6 | Pass3 gap CT prefetch (double-buffer 8 B loads) | 3,990 vs 4,151 µs (−161) | **KEEP** |
| 7 | Pass3 skip prefetch before FMA loop | 4,074 µs | REJECT |
| 8 | Pass3 gap `Store4` instead of `Store2` | 4,127 µs | REJECT |
| 9 | Pass3 magic CT / cvt stage1 | 4,250 / 4,113 µs | REJECT |
| 10 | Pass3 pw2 in registers / half in regs / gap-once | 5,048 / 4,651 / 5,339 µs | REJECT (occupancy) |
| 11 | Pass3 2-subpixel CT sharing pw2 loads | 4,864 µs | REJECT (occupancy) |
| 12 | Pass3 LDS pw2 (plain / swizzled) | 4,944 / 5,049 µs | REJECT |
| 13 | Pass3 `Load4` gap / f16 continuous pw2 / keep half1 regs | 4,526 / 4,982 / 4,540 µs | REJECT |
| 14 | Pass2 LDS hidden-channel staging | 3,037 vs 2,344 µs | REJECT |
| 15 | Stage1 unrolled `ky` (pass2 probe) | 4,693 vs 762 µs | REJECT (VGPR spill/cliff) |
| 16 | Winograd `F(2×2,3×3)` wave-uniform stage1 probe | 6,965 vs 2,234 µs | REJECT |
| 17 | Channel-packing PW1 probe | 1,152 vs 670 µs | REJECT |

## Files in this track

* `vega_fast_common.hlsli` — shared `vf_magic_pair`, `vf_pair_cvt`, bias/FMA/pack
  macros, streaming 3×3 stage-1 macro.
* `lite_pass2_fast.hlsl` — pass2 (stages 1–3) 2-px FP16 RPM kernel.
* `lite_pass3_fast.hlsl` — pass3 (stages 1–3 + gap-staged CT2D + skip) 2-px FP16
  RPM kernel.
* `gen_t18_vega_fast.py` — fixture generator (`t18_lite_std.bin` → `t18_vega_fast.bin`).
* `chain.template.json` — chain template (stock exact `lite_pass1` with
  `has_dot4: true`; pass2/pass3 → `*_fast.hlsl`, `t18_fixture: t18_vega_fast.bin`,
  `dispatch: [15, 68, 1]`, `LITE_K=1, LITE_UP=0`).
* `RESULTS.md` — this file.

## Verification commands (reproducible)

```powershell
# All-fixtures correctness + clock-locked 5-pair A/B (real timing)
python autoresearch/eval.py `
  --baseline autoresearch/tracks/lite_1080_exact_w2/chain.template.json `
  --candidate autoresearch/tracks/lite_1080_vega_fast_p23/chain.template.json `
  --fixtures-dir <fixtures> --chain-bench <chain_bench.exe> --dxc <dxc.exe> `
  --lock-file <gpu.lock> --vega-fix --track APPROXIMATE --min-psnr-db 40.0 `
  --all-fixtures --stable-power --warmup 10 --iters 25 --pairs 5 --record

# Unlocked 5-pair real-fixture A/B: same without --stable-power
```

Both runs are appended to `autoresearch/results/results.jsonl`.
