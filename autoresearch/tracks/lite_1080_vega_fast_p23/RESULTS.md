# Vega 8 (`gfx902`) Rapid Packed Math — Lite `lite_pass2` + `lite_pass3a` + `lite_pass3b` (`APPROXIMATE`)

## Result (Round 2)

**KEEP.** Round 2 keeps the 2-pixel FP16 RPM structure of Round 1, fuses PW1→PW2
on float16 hidden activations (no int8 hidden pack/unpack), stores every FP16
weight as a duplicated `(w, w)` dword (zero `s_bfe` weight extraction), stashes
the stage-3 residual in groupshared memory instead of re-reading it, and splits
`lite_pass3` into `lite_pass3a` (stages 1–3) and `lite_pass3b` (CT2D only,
skip loads prefetched).

| Benchmark (real fixture, clock-locked 5-pair, `--stable-power`) | Baseline `lite_1080_exact_w2` | Round 1 `vega_fast_p23` | Round 2 (this) | vs baseline | vs Round 1 |
|---|---:|---:|---:|---:|---:|
| `lite_pass2` | 2,988.0 µs | 2,344.3 µs | **1,943.0 µs** | **1.54×** (−35.0%) | **1.21×** (−17.1%) |
| `lite_pass3` (R1) / `pass3a + pass3b` (R2) | 4,112.3 µs | 4,057.3 µs | **2,828.3 µs** (`1,902.7 + 925.6`) | **1.45×** (−31.2%) | **1.43×** (−30.3%) |
| **`pass2 + pass3`** | 7,100.3 µs | 6,401.6 µs | **4,771.3 µs** | **1.49×** (−32.8%) | **1.34×** (−25.5%) |

Unlocked (boost) 5-pair real fixture: `pass2` **1,394.2 µs** (baseline 1,881.9,
Round 1 1,676.3), `pass3a` **1,364.0 µs**, `pass3b` **885.3 µs** (pass3 total
2,249.3 vs baseline 2,986.9, Round 1 3,207.2), `pass2 + pass3` **3,643.5 µs**
vs baseline 4,868.8 µs (1.34×).

Chain A/B verdict is `REJECT_SLOWER` (chain total 15,852.0 vs 14,740.6 µs,
+7.5%, t = 5.5) **solely because `lite_pass1` is intentionally left as the stock
`reimpl412_lite/lite_pass1.hlsl`** (`has_dot4: true`, 11,031 µs) to isolate the
pass2/pass3 error and speedup against the baseline's FP32 `lite_pass1`
(7,566 µs). `lite_pass2`, `lite_pass3a` and `lite_pass3b` are the only passes
changed; swap in a faster pass1 and the chain total follows the
−2,329 µs pass2+pass3 delta (1.49×).

## Correctness (`--all-fixtures`, 5-pair locked run, vs `lite_1080_exact_w2`)

| Fixture | PSNR (dB) | `signed_bias` | `max_abs_delta` | `hist_gt4` | NaN/Inf |
|---|---:|---:|---:|---:|---|
| `real` | 47.0943 | +0.00006 | 11 | 13,747 | 0 |
| `synth_structured` | 48.7445 | +0.00119 | 11 | 5,245 | 0 |
| `synth_seed42` | 48.4540 | +0.00241 | 11 | 5,718 | 0 |
| `synth_zero` | 67.7728 | −0.00010 | 3 | 0 | 0 |

All four fixtures pass the `APPROXIMATE` gates (`>= 40 dB`, `|signed_bias| <= 0.1`,
zero NaN/Inf) and the `>= 43 dB` target. The stage-1 output and the hidden
activation are rounded to nearest (`round()`) and clamped to the int8 range
before use, which keeps the synthetic fixtures aligned with the int8 reference
(`synth_zero` is 68K mismatched bytes vs 4.69M unrounded).

## `rga.exe` `gfx902` machine-ISA analysis (`-s dx12 -c gfx902`, K=1, UP=0)

| Kernel | USED_VGPRs | VGPR_SPILLS | USED_SGPRs | USED_LDS_BYTES | ISA_SIZE | `v_pk_fma_f16` | `s_bfe_u32` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Round 1 `lite_pass2` | 84 | 0 | 94 | 0 | 68,824 B | 3,856 (static) | 1,968 |
| Round 1 `lite_pass3` | 84 | 0 | 98 | 0 | 86,776 B | 4,912 (static) | 2,488 |
| **Round 2 `lite_pass2`** | 90 | 0 | 90 | 4,096 | 72,248 B | **6,432** (all FMAs, static = executed) | **0** |
| **Round 2 `lite_pass3a`** | 90 | 0 | 90 | 4,096 | 72,100 B | **6,432** | **0** |
| **Round 2 `lite_pass3b`** | 84 | 0 | 90 | 0 | 26,720 B | **2,112** | **0** |

Round 2 executes ~9,430 instructions/thread for pass2 (vs 15,038 in Round 1,
−37%): 6,432 packed FMAs (the exact mathematical total: 2,304 stage-1 + 2,048
PW1 + 2,080 PW2 + 32 epilogue, none dead), 814 scalar `s_buffer_load_dwordx8`
weight loads (0 `s_add_u32`, 0 `s_bfe_u32`), 14 vector scratch loads and 4
stores. Occupancy: 3 waves/SIMD for pass3b (84 VGPRs), 2 waves/SIMD for
pass2/pass3a (90 VGPRs; the rounded hidden clamp costs 10 VGPRs vs 80 without
it, which is cheaper than the accuracy loss). The duplicated-weight tables
(4 B per weight) let the driver use the SGPR directly in `v_pk_fma_f16`
(`op_sel_hi:[0,1,1]`); packed 2-byte weights with `s_bfe` were measured slower
(2,485 vs 2,211 µs probe) due to the extra scalar ops and 93 KB ISA.

## Dispatch dimensions

* `lite_pass2`, `lite_pass3a` — `numthreads(16, 4, 1)`, vertical pixel pair
  `(x, 2·dtid.y)` / `(x, 2·dtid.y + 1)`; dispatch
  `[ceil(480·K / 16), ceil(135·K / 4), 1]` = `[30, 34, 1]` (1080p),
  `[60, 68, 1]` (4K), `[120, 135, 1]` (8K).
* `lite_pass3b` — `numthreads(32, 2, 1)`, same vertical pixel pair; dispatch
  `[ceil(480·K / 32), ceil(135·K / 2), 1]` = `[15, 68, 1]` (1080p),
  `[30, 135, 1]` (4K), `[60, 270, 1]` (8K).

All 18 `(kernel × LITE_K ∈ {1,2,4} × LITE_UP ∈ {0,1})` combinations compile
cleanly (DXIL `cs_6_6`, `-enable-16bit-types`, 0 spills, 0 `alloca`). Bounds
checks keep the dynamic `tensorSizes[4]` guard; for odd `sx`/`sy` the second
pixel of a pair reads/writes only inside the scratch plane's own padding
columns/rows (never past the scratch buffer), and the epilogues clear the
borders as before.

## `t18_vega_dup.bin` layout (131,072 B, generated externally, not committed)

Generated from `t18_lite_std.bin` by
`gen_t18_vega_fast.py --in <fixtures>/t18_lite_std.bin --out <fixtures>/t18_vega_dup.bin`.

| Offset | Region | Layout |
|---:|---|---|
| `0` | original `t21_lite_std` (verbatim) | unchanged (stock pass1 / post kernels) |
| `32768` | `p2_s1` | `(9, 16, 16)` dup f16x2, scale 1/256 (stage-1 + `>>8` requant folded in), 9,216 B |
| `41984` | `p2_pw1` | `(32, 64)` dup f16x2, scale 1/256 (ReLU requant folded in), 8,192 B |
| `50176` | `p2_pw2` | `(64, 32)` dup f16x2, scale 1/32, 8,192 B |
| `58368` | `p3_s1` | `(9, 16, 16)` dup f16x2, scale 1/256 (UP=1 multiplies by 0.5), 9,216 B |
| `67584` | `p3_pw1` | `(32, 64)` dup f16x2, scale 1/128, 8,192 B |
| `75776` | `p3_pw2` | `(64, 32)` dup f16x2, scale 1/32, 8,192 B |
| `83968` | `p3_ct` | `(4, 32, 16)` dup f16x2, scale 1/32, 8,192 B |
| `92160`–`93120` | pre-scaled duplicated FP16 biases | `p2_s1_b`, `p2_pw1_b`, `p2_pw2_b`, `p3_s1_b`, `p3_pw1_b`, `p3_pw2_b`, `p3_ct_b` (4 B each) |

Every weight dword holds `(w, w)`; weights are `[tap][k][oc]` / `[k][oc]` /
`[sub][k][oc]` so each 16-oc (or 8-oc) step is a contiguous 32 B/64 B block and
`v_pk_fma_f16` can use the SGPR directly with no extraction instruction.

## Kernel structure

### `lite_pass2` (1,943 µs locked / 1,394 µs boost)

* **Stage 1** — 3×3 partial conv on ch 0..15, 2 vertically adjacent pixels per
  thread; the two 3×3 windows share rows, so only 3 columns × 4 rows are loaded
  (12 `Load4`). The center column (rows y2+1/y2+2) is the stage-3 residual, so
  it is written to a 4 KB groupshared buffer (`s_res`) instead of being
  re-loaded later. Output stays in `float16_t2`, rounded and clamped to int8.
* **Stages 2+3 fused** — PW1 (32→64) + ReLU + PW2 (64→32) in 8 unrolled hidden
  groups of 8 (`h[8]` live), accumulating `pw2[32]` in registers; hidden is
  `round(clamp(h, 0, 127))` in f16, never packed to int8. Fully unrolled so all
  weight offsets are compile-time constants (immediate `s_buffer_load` offset,
  no offset SGPRs).
* **Epilogue** — residual read from `s_res`, `mad(acc, am, r*rm)` + `round()`
  + `pack_clamp_s8`, two halves of 16 oc (`am = 0.5/0.25`, `rm = 0.5`).

### `lite_pass3a` (1,903 µs locked / 1,364 µs boost)

Same stage-1 + fused PW1→PW2 structure with `P3_*` weights; `LITE_UP=1` scales
the stage-1 output by 0.5 and uses `am = 0.25`, `rm = 0.5/1.0`. Writes the 32
int8 PW2 channels of the pixel pair (64 B/thread) into the unused scratch gap
`[2·HALF_16, S1)`; the last pair (`gtid == N-1`) redirects its 64 B to
`LITE_OFF_S2` row 0 (never written by pass3b, cleared by `pass3_post`).

### `lite_pass3b` (926 µs locked / 885 µs boost)

* Reads the 64 B pw2_out pair ONCE (4 × `Load4`), then 4 unrolled subpixels
  with a single 16-VGPR `float16_t2` accumulator set (`265M` MACs, 2,112 packed
  FMAs static).
* **Skip prefetch**: all 8 skip pixels (2 rows × 4 subpixels) are loaded before
  the CT2D FMAs and held in `skA/skB[4]` (measured 1,222 → 921 µs probe);
  output stores and skip reads are 32 B stride across lanes (vertical pair,
  two output rows 2 apart at the same column).
* `mad(acc, 0.125, sk * sk_m)` (`sk_m = LITE_UP ? 0.5 : 1.0`), `round()`,
  `pack_clamp_s8`, two `Store4` per subpixel.

## Hardware findings (Vega 8 `gfx902`, measured)

1. **Duplicated `(w, w)` weights eliminate `s_bfe` for free.** Packed 2-byte
   weights need 1 `s_bfe_u32` per odd weight for the broadcast operand
   (3,248 scalar ops/pass in Round 1). Storing each weight twice lets the
   driver emit `v_pk_fma_f16 vd, sX, vA, vd op_sel_hi:[0,1,1]` with zero
   extraction. Packed 2-byte weights were re-measured slower (2,485 vs
   2,211 µs probe) because the 93 KB ISA + 3.2K `s_bfe` cost more than the
   halved L1 footprint saves.
2. **Fully unrolled weight offsets beat looped dynamic offsets.** Any loop
   carrying weight loads makes DXC allocate one offset SGPR per load
   (`s_add` + `s_buffer_load ..., sX` with immediate 0), exhausting the 102
   SGPR budget and forcing `s_waitcnt lgkmcnt(0)` after every 1–2 loads. With
   compile-time offsets the driver uses the load's immediate field (0
   `s_add_u32`) and keeps ~4 `dwordx8` loads in flight.
3. **Loop-carried `float16_t2` arrays are scalarized by DXC on gfx9.** A
   `[loop]` over hidden groups carrying `pw2[32]` produced 179–195 VGPRs and
   520 `v_fma_legacy_f16` (half the FMAs un-packed). Fully unrolling the 8
   hidden groups keeps everything packed (`6,432` `v_pk_fma_f16`, 0 legacy) at
   78–90 VGPRs.
4. **`min(max())` on `float16_t2` fuses into scalar `v_med3_f16`** (2 ops per
   channel instead of packed max/min), costing ~10 VGPRs (80 → 90, 3 → 2
   waves). The `127 - max(127 - x, 0)` alternative stays packed (80 VGPRs) but
   measured slower (1,948 vs 1,920 µs probe).
5. **Residual staging in groupshared memory wins.** Keeping the stage-1 center
   column (ch 0..15) and the ch 16..31 passthrough (the stage-3 residual) in a
   4 KB/workgroup `groupshared` buffer replaces 4 global `Load4` per thread
   (probe 2,070 → 1,832 µs; no barrier needed since each thread reads its own
   slots). Prefetching those loads before stage 1 instead was slower
   (2,006 µs) due to VGPR pressure.
6. **Thread shape matters for the CT2D pass.** For pass3b, 8 skip loads +
   8 stores at 64 B lane stride (horizontal pairing) measured 1,222 µs;
   prefetching all 8 skip loads before the FMAs cut it to 921 µs (same
   coalescing, latency hidden behind the 2,112 FMAs). Vertical pairing with
   `numthreads(16,4,1)` gave the best pass2/pass3a (2,070 vs 2,133 µs
   horizontal probe).
7. **L1/HBM traffic of pass3b dominates.** Micro-probes: 8 coalesced 16 B
   stores/thread = 100 µs, 32 B stride = 188 µs, 64 B stride = 347 µs; 8 skip
   loads = 323 µs (32 B stride); gap loads = 151 µs. Pass3b's memory-only
   kernel is ~800 µs, compute-only ~490 µs; prefetching overlaps them to
   ~926 µs.
8. **Rounding the hidden/stage-1 activations to int8 grid matters for
   synthetic fixtures.** Without `round()`, `synth_zero` was 47.6 dB with
   −0.138 signed bias; with `round()` it is 67.8 dB / −0.0001 bias (0
   `hist_gt4`), because the reference quantizes stage-1 and hidden to int8.

## Experiment log (Round 2 probes, stable-power single-pass unless noted)

| # | Experiment | Outcome | Verdict |
|---:|---|---|---|
| 1 | Fused PW1→PW2 f16, dup weights, fully unrolled (pass2) | 2,211 µs; 78 VGPR; 9,268 instr; 0 `s_bfe` | **KEEP** |
| 2 | Packed 2-byte weights + fused PW1→PW2 | 2,485 µs; 75 VGPR; 93 KB ISA | REJECT |
| 3 | Looped hidden groups (`[loop] hg`) | 195 VGPR; 154 legacy f16 FMAs | REJECT |
| 4 | `clamp()` / `min(max())` on f16x2 | scalar `v_med3_f16`; +10 VGPR | keep (accuracy) |
| 5 | `127 - max(127 - x, 0)` packed clamp | 80 VGPR, 1,948 µs | REJECT |
| 6 | Batched stage-1 unpack (`ak[16]` then FMAs) | 2,274 µs | REJECT |
| 7 | Hoist all 12 stage-1 loads | 2,243 µs | REJECT |
| 8 | `vf_pair_cvt` for stage-1 unpack | 1,866 vs 1,832 µs | REJECT |
| 9 | `vf_pair_cvt` for pass2 epilogue residual | 1,816 vs 1,832 µs | **KEEP** |
| 10 | LDS residual staging (4 KB/workgroup) | 1,832 vs 2,070 µs | **KEEP** |
| 11 | Prefetch hi loads before stage 1 | 2,006 µs | REJECT |
| 12 | `numthreads` sweep pass2: (16,4)=2,070, (16,8)=2,089, (32,2)=2,149, (32,4)=2,312, (64,1)=2,300 | (16,4) vertical | **KEEP** |
| 13 | Vertical vs horizontal pixel pair pass2 | 2,070 vs 2,133 µs | **KEEP** vertical |
| 14 | Split pass3 → pass3a + pass3b (CT2D only, unrolled sub) | pass3 4,057 → 2,207+1,150 | **KEEP** |
| 15 | pass3b skip-load prefetch (8 × Load4 before FMAs) | 921 vs 1,222 µs; 84 VGPR | **KEEP** |
| 16 | pass3b vertical vs horizontal pair | 921 vs 923 µs (vertical for gap layout) | **KEEP** vertical |
| 17 | Pixel-linear gap layout (32 B/pixel) | 1,880+939 vs 1,875+930 µs | REJECT |
| 18 | Drop stage-1 clamp | 22 dB on synthetic fixtures | REJECT |
| 19 | Drop hidden upper clamp (127) | 25 dB on synthetic fixtures | REJECT |
| 20 | Add `round()` to stage-1 + hidden | 47.1/48.7/48.5/67.8 dB; timing unchanged | **KEEP** |

Round 1 findings (2-px packing mandatory for `v_pk_fma_f16`, 16-acc occupancy
sweet spot, magic vs cvt unpack per stage, Winograd slower, LDS pw2/hidden
staging slower, channel-packing slower) still hold; Round 2 removed the
int8 hidden round-trip that made LDS hidden staging and channel-packing
unattractive.

## Files in this track

* `vega_fast_common.hlsli` — shared `vf_w`, `vf_magic_pair`, `vf_pair_cvt`,
  duplicated-weight bias/FMA macros, streaming 3×3 stage-1 macro (vertical pair,
  LDS residual stash), fused PW1→PW2 macro, residual/skip epilogue macro.
* `lite_pass2_fast.hlsl` — pass2 (stages 1–3) 2-px FP16 RPM kernel.
* `lite_pass3a_fast.hlsl` — pass3 stages 1–3, writes pw2_out to the scratch gap.
* `lite_pass3b_fast.hlsl` — pass3 CT2D + skip, prefetched skip, 64 B gap read.
* `gen_t18_vega_fast.py` — fixture generator (`t18_lite_std.bin` → `t18_vega_dup.bin`).
* `chain.template.json` — chain template (stock exact `lite_pass1` with
  `has_dot4: true`; pass2/pass3a/pass3b → `*_fast.hlsl`, `t18_fixture:
  t18_vega_dup.bin`, dispatches `[30,34,1]` / `[30,34,1]` / `[15,68,1]`,
  `LITE_K=1, LITE_UP=0`).
* `RESULTS.md` — this file.

## Verification commands (reproducible)

```powershell
# All-fixtures correctness + clock-locked 5-pair A/B (real timing)
python autoresearch/eval.py `
  --baseline autoresearch/tracks/lite_1080_exact_w2/chain.template.json `
  --candidate autoresearch/tracks/lite_1080_vega_fast_p23/chain.template.json `
  --fixtures-dir <fixtures> --chain-bench <chain_bench.exe> --dxc <dxc.exe> `
  --lock-file <gpu.lock> --track APPROXIMATE --min-psnr-db 40.0 `
  --all-fixtures --stable-power --warmup 10 --iters 25 --pairs 5 --record

# Unlocked 5-pair real-fixture A/B: same without --stable-power

# Static ISA / VGPR / LDS analysis (no GPU lock)
rga.exe -s dx12 -c gfx902 --cs-blob <shader.dxbc> --isa <out.isa> -a <out.csv>
```

Both runs are appended to `autoresearch/results/results.jsonl`.
