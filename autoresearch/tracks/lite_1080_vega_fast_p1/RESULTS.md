# Vega 8 (`gfx902`) Rapid Packed Math broadcast-weight `lite_pass1` (`APPROXIMATE`)

## Round 2 result

Round 1's fused Winograd kernel was **5,356 µs** locked / **3,475 µs** unlocked
on the `real` fixture. Round 2 replaces it with a **broadcast-weight
`float16_t2` kernel** (scalar weight broadcast to two adjacent pixels) and
compares two-pass `pass1a` + `pass1b` against a single-pass broadcast-weight
`lite_pass1_fast.hlsl`.

**Winner (committed in `chain.template.json`): single-pass broadcast-weight
`lite_pass1_fast.hlsl` — 4,190 µs locked / 2,679 µs unlocked (5-pair, real
fixture).** That is **1.82× / 1.77×** over the `lite_1080_exact_w2` FP32
baseline and **1.28× / 1.30×** over Round 1, while clearing the `APPROXIMATE`
gate on all four fixtures (min PSNR 43.75 dB, |signed_bias| ≤ 4.8e-3, zero
NaN/Inf, `synth_zero` bit-exact).

### 5-pair A/B timings (`real` fixture, `--all-fixtures`)

Locked (`--stable-power`, warmup 10, iters 25, pairs 5):

| Variant | `lite_pass1` total µs | pass breakdown | vs baseline |
|---|---:|---|---:|
| Baseline `lite_1080_exact_w2` (FP32) | 7,609.3 | `lite_pass1` 7,609.3 | 1.00× |
| Split Winograd: `pass1a_wino` + `pass1b` | 4,947.5 | pass1a 3,022.1 + pass1b 1,925.4 | 1.54× |
| Split direct: `pass1a_direct` + `pass1b` | 4,263.4 | pass1a 2,277.0 + pass1b 1,986.4 | 1.80× |
| **Single-pass broadcast-weight (winner)** | **4,190.1** | `lite_pass1` 4,190.1 | **1.82×** |
| Round 1 Winograd single-pass (reference) | 5,355.8 | — | 1.36× |

Unlocked boost (no `--stable-power`, same 5 pairs):

| Variant | `lite_pass1` total µs | pass breakdown | vs baseline |
|---|---:|---|---:|
| Baseline `lite_1080_exact_w2` (FP32) | 4,752.0 | `lite_pass1` 4,752.0 | 1.00× |
| Split direct: `pass1a_direct` + `pass1b` | 2,681.3 | pass1a 1,420.0 + pass1b 1,261.3 | 1.77× |
| **Single-pass broadcast-weight (winner)** | **2,678.7** | `lite_pass1` 2,678.7 | **1.77×** |
| Round 1 Winograd single-pass (reference) | 3,474.6 | — | 1.37× |

Session-to-session locked variance on this APU is ~±3% (the same binary measured
4,070–4,190 µs across runs); the baseline moved in lockstep in every run, so the
ratios above are stable. The whole-chain verdict is `REJECT_NOISE` because this
track only replaces `lite_pass1`; `lite_pass2`/`lite_pass3` in `chain_b` are
stock int8 `has_dot4` kernels while the `lite_1080_exact_w2` baseline uses
optimized FP32 pass2/pass3 shaders. `lite_pass1` per-pass time is the metric.

### Accuracy (all four fixtures, vs bit-exact `lite_1080_exact_w2` oracle)

Direct / single-pass (winner):

| Fixture | PSNR (dB) | signed_bias | max_abs_i8 | mismatched bytes |
|---|---:|---:|---:|---:|
| `real` | 43.752 | +7.1e-4 | 17 | 6,009,453 |
| `synth_structured` | 44.566 | -4.8e-3 | 17 | 4,741,764 |
| `synth_seed42` | 44.300 | -3.8e-3 | 16 | 4,911,201 |
| `synth_zero` | exact (0 mismatch) | 0 | 0 | 0 |

Winograd Stage 1 (`pass1a_wino` + `pass1b`):

| Fixture | PSNR (dB) | signed_bias | max_abs_i8 | mismatched bytes |
|---|---:|---:|---:|---:|
| `real` | 43.782 | -9.4e-5 | 15 | 6,012,664 |
| `synth_structured` | 45.291 | -1.0e-3 | 16 | 4,592,940 |
| `synth_seed42` | 44.144 | -3.5e-3 | 17 | 4,941,255 |
| `synth_zero` | exact (0 mismatch) | 0 | 0 | 0 |

All fixtures are ≥ 43.75 dB, zero NaN/Inf, `synth_zero` bit-exact.

## Kernel design

### Winner: `lite_pass1_fast.hlsl` (single-pass broadcast-weight)

`cs_6_6`, `-enable-16bit-types`, `numthreads(256,1,1)`, dispatch
`[15*LITE_K, (270*LITE_K+3)>>2, 1]`.

* Group covers 64 × 8 input pixels = 32 × 4 downsampled outputs. Each thread
  owns **2 horizontally adjacent input pixels** packed into `float16_t2` lanes;
  every weight is a scalar broadcast to both lanes (broadcast-weight, the
  ~2× faster issue pattern vs pair-weight).
* **Stage 1** is a direct 3×3 16→16 in `float16_t2` (streaming one tap-pair at a
  time, 16 accumulators). Requantized in FP16 (`round()` RNE + clamp) and kept
  in registers as the Stage-2 input (no int8 round-trip).
* **Stages 2–3**: PW1 16→32 + ReLU fused with PW2 32→16 + residual. PW1 is
  computed in 8-hidden-channel chunks (`h_acc[8]`) and immediately folded into
  the 16-channel `pw2[16]` accumulator; live set is
  `act[16] + pw2[16] + h_acc[8]`.
* **Stage 4**: Stage-3 int8 output is staged in an 8 KB bank-swizzled LDS
  (`lds_idx`: bank = `(x>>2) + 16*((y>>1)&1)`, optimal 2-way for wave64). Each
  thread then produces 2 output pixels (tile0/tile1) × 8 channels in 8
  `float16_t2` accumulators; 4 waves cover all 32 output channels.
* Writes the full-resolution int8 skip to `u11[OFF_S1]` and the downsampled
  int8 to `u11[OFF_S2]`/`u11[OFF_S3]`, so stock `lite_pass2`/`lite_pass3`
  consume the output unchanged.

### Two-pass split: `lite_pass1a_direct.hlsl` + `lite_pass1b_fast.hlsl`

* `pass1a` reads PRE from `u11[0..OFF_S1)` and writes int8 `dw_out` to
  `u11[OFF_S1 + center_addr]` (free during Stage 1). Direct 2px streaming 3×3,
  zero LDS, zero barriers, `numthreads(32,4,1)`, dispatch
  `[15*LITE_K, 135*LITE_K, 1]`.
* `pass1b` reads `dw_out` from `u11[OFF_S1]` and the residual from `u11[0]`,
  runs broadcast-weight Stages 2–4 (same mapping as the winner), overwrites
  `u11[OFF_S1]` with the int8 skip and writes `OFF_S2`/`OFF_S3`.
  `numthreads(256,1,1)`, dispatch `[15*LITE_K, (270*LITE_K+3)>>2, 1]`.
* `lite_pass1a_wino.hlsl` is the LDS-staged Winograd Stage 1 alternative
  (`numthreads(256,1,1)`, dispatch `[15*LITE_K, (270*LITE_K+3)>>2, 1]`). It is
  numerically slightly better (43.78 dB) but ~750 µs slower locked than the
  direct Stage 1.

### Dispatch dimensions

| `LITE_K` | `LITE_UP` | single-pass `[X,Y,1]` | `pass1a_direct` `[X,Y,1]` | `pass1a_wino`/`pass1b` `[X,Y,1]` |
|---:|---:|---|---|---|
| 1 | 0 / 1 | `[15, 68, 1]` | `[15, 135, 1]` | `[15, 68, 1]` |
| 2 | 0 / 1 | `[30, 135, 1]` | `[30, 270, 1]` | `[30, 135, 1]` |
| 4 | 0 / 1 | `[60, 270, 1]` | `[60, 540, 1]` | `[60, 270, 1]` |

All six `(LITE_K, LITE_UP)` combinations compile cleanly for all four shaders
(24/24 DXC compiles). `LITE_UP` scales the Stage-1/PW1/Stage-4 requant and uses
the same `t18_vega_fast.bin` tables with the documented shifts.

## Round 2 experiments (all measured on this GPU, locked unless noted)

| # | Experiment | Outcome | Verdict |
|---:|---|---|---|
| 1 | Split `pass1a_direct` + `pass1b` (2 passes) | 2,277 + 1,986 = 4,263 µs locked; 1,420 + 1,261 = 2,681 µs unlocked | **KEEP (split ref)** |
| 2 | Split `pass1a_wino` (LDS-staged 66×10 tile, swizzled) + `pass1b` | 3,022 + 1,925 = 4,948 µs locked; 43.78 dB | documented alternative |
| 3 | Single-pass broadcast-weight `lite_pass1_fast.hlsl` (direct Stage 1 + broadcast-weight Stages 2–4) | 4,190 µs locked / 2,679 µs unlocked; avoids 16.6 MB `dw_out` round-trip | **WINNER** |
| 4 | Winograd Stage 1 input transform ablations | transform ≈ 1.2–1.4 ms: 384 `sitofp` + f16x2 packs + LDS; barriers ≈ 190 µs; `wino_spill` 2,578 µs, `wino_kh` (no-fold k-halves) 3,161 µs, `wino_soa` 2,725 µs | — |
| 5 | Pre-duplicated weight dwords (Win #2) | mb10 microprobe 846 vs 905 µs (+6.5%), but full kernels: `pass1a_direct_dup` 2,281 vs 2,169 µs (−5%), `pass1b_dup` 1,969 vs 1,986 µs (+1%) | **REJECT** — keep `t18_vega_fast.bin` layout |
| 6 | Bank-swizzled LDS staging for Stage 4 (`lds_idx`) | `pass1b` 2,020 → 1,986 µs | **KEEP** |
| 7 | `pass1b` VGPR/occupancy ablations (raw-int8 act, 4-ch hidden chunks, `[loop]` on chunk) | 2,016 / 2,020 / 3,407 µs vs 2,020 baseline | no gain |
| 8 | Round 1 experiments (unified `t18_vega_fast.bin`, fold, RNE requant, group shape) | see Round 1 table (kept in git history) | — |

## Round 3: RGA-guided polish (baseline kept)

`rga.exe` (`gfx902`, DXBC→ISA, no GPU lock) was used to profile the committed
`lite_pass1_fast.hlsl` and screen every Round 3 candidate **before** timing it
on the GPU:

```powershell
dxc -T cs_6_6 -E fsr4_model_v07_fp8_no_scale_pass1 -O3 -DLITE_K=1 -DLITE_UP=0 `
    -enable-16bit-types -Fo sh.dxbc lite_pass1_fast.hlsl
rga.exe -s dx12 -c gfx902 --cs-blob sh.dxbc --isa sh.isa -a sh.csv
```

### Baseline RGA profile (committed `lite_pass1_fast.hlsl`)

* `USED_VGPRs = 49` (allocation granularity 4 → 52 → **4 waves/SIMD**;
  `<= 48` = 5 waves, `<= 40` = 6 waves), `USED_SGPRs = 86`, `SGPR_SPILLS = 0`,
  `VGPR_SPILLS = 0`, `USED_LDS_BYTES = 8192`, `ISA_SIZE = 60,964 B`
  (≈1.9× Vega 8's 32 KB L1 I-cache).
* Instruction mix: `v_pk_fma_f16` 3,836 (99.9% true 2× RPM), `s_bfe_u32` 1,956
  (extracting the high fp16 half of each scalar weight dword), `v_cvt_f32_i32_sdwa`
  352 + `v_cvt_pkrtz_f16_f32` 176 (int8→fp16 unpack), `v_rndne_f16` 144 +
  `v_med3_f16` 144 (requant), 32 `ds_read_b32` + 8 `ds_write_b32`.
* Live-register analysis peaks at 46 live VGPRs in Stage 2–3 (`act[16]` +
  `pw2[16]` + `h_acc[8]` + temps).

### Round 3 RGA screening table (`LITE_K=1`, `LITE_UP=0`)

| Variant | VGPR | SGPR | Spills | LDS B | ISA B | `v_pk_fma_f16` | `s_bfe_u32` | Measured (locked) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`lite_pass1_fast.hlsl` (committed)** | **49** | **86** | **0** | **8192** | **60,964** | **3,836** | **1,956** | **4,204.8 µs / 2,676.0 boost** | **KEEP** |
| Stage-1 4-channel unpack (`chunk4`) | 47 | 90 | 0 | 8192 | 61,308 | 3,837 | 1,956 | paired A/B 4,208.5 vs 4,244.2 (−0.84%, t = −0.94) | REJECT_NOISE (5 waves/SIMD but +48 pack ops) |
| `chunk4` + Stage-1 `[loop]` over 9 taps | 47 | 90 | 0 | 8192 | 33,004 | 1,806 | 932 | paired A/B +3.1% slower | REJECT (loop scheduling / ILP loss) |
| `chunk4` + 4-hidden PW1 chunks + tap loop | 47 | 82 | 0 | 8192 | 33,588 | 1,806 | 932 | paired A/B +3.6% slower | REJECT (extra Load2 loads) |
| Above + `[loop]` Stage-4 tap loop | 46 | 82 | 0 | 8192 | 29,412 | 1,552 | 932 | 4,488 vs 4,243 (+5.8%) | REJECT |
| `[loop]` on Stage-1 `ky` | 64 | 90 | 0 | 8192 | 43,100 | 2,062 | 1,188 | — | REJECT (VGPR blowup) |
| `[loop]` on Stage-2-3 hidden chunk | 113 | 102 | 0 | 8192 | 56,300 | 3,313 | 1,692 | — | REJECT (VGPR blowup) |
| Stage-1 4-pixel / per-channel restructure | 75 | 82 | 0 | 8192 | 76,096 | 3,837 | — | — | REJECT (compiler hoists all conversions) |
| Same with runtime-bound `kk` loop | 53 | 94 | 0 | 8192 | 38,652 | 2,126 | — | — | REJECT |
| LDS-cached Stage 1–3 weights (`ds_read_b128` + `op_sel`) | 78 | 54 | 0 | 16384 | 50,548 | 3,835 | 292 | 5,523 vs 4,043 (+36.6%) | REJECT (LDS loads hoisted → 78 VGPR, 3 waves/SIMD) |
| Pre-spread `s_bfe` destinations (precompute weights) | 49 | 86 | 0 | 8192 | 61,124 | 3,835 | 1,956 | 4,290 vs 4,045 (+6.1%) | REJECT |
| Stage-1 2-`k` load grouping | 49 | 86 | 0 | 8192 | 60,948 | 3,838 | 1,956 | 4,238 vs 4,042 (+4.8%) | REJECT |
| `numthreads(128,1,1)` (4-row group, 4 KB LDS) | 256 | 91 | 0 | 4096 | 59,616 | 3,838 | — | — | REJECT (`h` non-uniform per wave → vector weight loads) |
| Stage-1 act int8 in LDS + barriers | 47 | 86 | 0 | 8192 | 36,740 | 1,806 | 932 | — | REJECT (no VGPR gain, +382 instr) |

### Round 3 findings

* **Occupancy cliff:** `chunk4` crosses 49→47 VGPR (4→5 waves/SIMD, +25% wave
  slots) but the paired A/B gain is only −0.84% (t = −0.94), i.e. the kernel is
  not occupancy-bound; it is limited by scalar weight-load latency and the
  `s_bfe_u32` dependency chain feeding every second FMA. Getting to 6 waves
  (≤40 VGPR) would require dropping `act[16]`/`pw2[16]` overlap, which the
  compiler defeats by CSE-hoisting LDS/register unpacks or by increasing VGPRs.
* **Instruction-cache size:** `[loop]` shrinks ISA 61 KB → 29–33 KB (fits the
  32 KB L1 I-cache) but costs 3–6% in scheduling/ILP, so straight-line code
  stays.
* **`v_rndne_f16_sdwa` is full-rate on this Vega 8**, not quarter-rate: a
  microbenchmark measures ≈0.43 µs per instruction-per-wave vs 0.40 µs for
  `v_pk_fma_f16` (and 1.50 µs per 4-instruction requant). The fp16 magic-add
  round `(x + 1152) - 1152` therefore saves no instructions, and AMD's DXBC
  backend folds it away (even with `precise`, including through
  `clamp(x + 1152, 1024, 1279) - 1152`), which drops PSNR to 38.97 dB — rejected.
* **LDS weight caching** removes 1,664 of 1,956 `s_bfe_u32` and 189 scalar
  weight loads (`ISA 60.9 KB → 50.5 KB`, `SGPR 86 → 54`), but the compiler
  hoists the `ds_read_b128` loads into 78 VGPRs (3 waves/SIMD) and the kernel
  loses 37%.

### Round 3 final verification (committed kernel unchanged)

* `--all-fixtures --track APPROXIMATE --min-psnr-db 40.0` vs the bit-exact
  `lite_1080_exact_w2` oracle: all 4 fixtures pass; PSNR `real` 43.752 dB,
  `synth_structured` 44.566 dB, `synth_seed42` 44.300 dB, `synth_zero` bit-exact
  (0 mismatched bytes), zero NaN/Inf.
* 5-pair A/B (`real` fixture, warmup 10, iters 25): **4,204.8 µs locked**
  (1.82× vs 7,651.5 µs baseline) and **2,676.0 µs boost** (1.77× vs 4,744.6 µs).
* All 6 `(LITE_K, LITE_UP)` combinations compile cleanly for
  `lite_pass1_fast.hlsl` (6/6 DXC compiles).

### Why Winograd Stage 1 lost

The 4-wave Winograd split reduces Stage-1 FMAs 2.25× (1024 vs 2304
`float16_t2` FMAs/thread) but adds an input transform that costs more than the
saved FMAs: each wave converts and packs 12–24 pixels (384 `sitofp` +
`float16_t2` constructs + 4 scalar LDS loads per pixel), and the cross-wave
`At` reduction needs 8 barriers. Stage-1 ablations put the transform at
~1.2–1.4 ms alone, so Winograd lands at ~3.0 ms locked vs 2.28 ms for direct.
The direct Stage 1 runs at ~95% of the measured broadcast-weight issue ceiling.

## Files in this track

* `lite_pass1_fast.hlsl` — **winner**: single-pass broadcast-weight kernel.
* `lite_pass1a_direct.hlsl` — split pass1a (direct 3×3 Stage 1).
* `lite_pass1a_wino.hlsl` — split pass1a (LDS-staged Winograd Stage 1).
* `lite_pass1b_fast.hlsl` — split pass1b (broadcast-weight Stages 2–4).
* `chain.template.json` — winner chain (single-pass `lite_pass1_fast.hlsl`,
  `t18_fixture: t18_vega_fast.bin`, dispatch `[15,68,1]`).
* `chain_split.template.json` — two-pass split chain (`pass1a_direct` +
  `pass1b`).
* `gen_t18_vega_fast.py` — fixture generator (int8 `t18_lite_std.bin` → 131,072 B
  `t18_vega_fast.bin` with FP16 weights, pre-scaled FP16 biases, Winograd
  `U4/256` tables; original int8 t18 kept verbatim at `[0, 27392)`).
* `RESULTS.md` — this file.

## Verification commands (reproducible)

```powershell
# Generate the fixture (fixtures dir supplied on the CLI; no paths in the script)
python gen_t18_vega_fast.py --in <fixtures>/t18_lite_std.bin --out <fixtures>/t18_vega_fast.bin

# Correctness on all four fixtures vs the bit-exact oracle
python autoresearch/eval.py --baseline autoresearch/tracks/lite_1080_exact_w2/chain.template.json `
  --candidate autoresearch/tracks/lite_1080_vega_fast_p1/chain.template.json `
  --fixtures-dir <fixtures> --chain-bench <chain_bench.exe> --dxc <dxc.exe> `
  --lock-file <gpu.lock> --vega-fix --track APPROXIMATE --min-psnr-db 40.0 `
  --all-fixtures --correctness-only

# Clock-locked paired A/B (5 pairs)
python autoresearch/eval.py --baseline autoresearch/tracks/lite_1080_exact_w2/chain.template.json `
  --candidate autoresearch/tracks/lite_1080_vega_fast_p1/chain.template.json `
  --fixtures-dir <fixtures> --chain-bench <chain_bench.exe> --dxc <dxc.exe> `
  --lock-file <gpu.lock> --vega-fix --track APPROXIMATE --min-psnr-db 40.0 `
  --all-fixtures --stable-power --warmup 10 --iters 25 --pairs 5

# Unlocked 5-pair A/B: same without --stable-power

# Two-pass split chain: substitute chain_split.template.json above
```
