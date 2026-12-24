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
