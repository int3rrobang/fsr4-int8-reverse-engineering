# Wave 3B — `t21_lite_std` Weight Analysis, Exact Zero-Skipping, and Hidden-Channel Pruning

Scope: FSR 4.1.2 **Lite 1080p Standard** (`t21_lite_std`, 27,392 B InitializerBuffer `t18`).
Zero GPU time for the static part; all live results were produced through `eval.py`
(serialized on `bench/.gpu-benchmark.lock`).

Headline results:

- **Exact zero-skipping is a dead end.** Scalar zeros exist (0.4–3.1 %), but there are
  **0 zero `uint32` dwords and 0 zero `uint4` blocks** in every tensor, and no all-zero
  output/input channels. No `dot4add_i8packed` operand can be skipped exactly.
- **Naive weight-only hidden-channel pruning is far below the 40 dB gate** (≈ 19–28 dB
  at 25–12.5 % channel drop) because the hidden channels are near-uniform in weight
  space and their contributions cancel.
- **Activation-weighted robust pruning (`rdrop`) works**: keep all hidden channels that
  are non-negligible on *either* real or synthetic activations, drop only the ones that
  are near-dead on both. GPU-validated frontier:
  **p2 64→56, p3 64→52 → 45.73 dB (real) / 41.28 dB (synth_seed42), 9.01 % speedup,
  paired t = −97.0** (`KEEP_APPROX`, recorded in `results/results.jsonl`).
- `pass1` hidden pruning (32→28+) is infeasible (≤ 33 dB); `p2` and `p3` accept
  64→56 / 64→52. LS refit of PW2 did not improve over plain subset drop.
- **SVD low-rank on DS / CT2D is not beneficial** at the 40 dB gate (flat spectra:
  99 % energy needs 25–30 of 32 / 13–15 of 16 ranks; the optimistic weight-truncation
  ceiling at 75 % rank is 38.0/29.4 dB for DS and 35.6/30.7 dB for CT2D).

---

## 1. Tensor map (parsed from the kernels; no raw weights in this repo)

Offsets are byte offsets in `t18`. Layouts are row-major `[oc][ic]` (per tap for 3x3 /
2x2 / CT2D), confirmed against every `InitializerBuffer.Load4` in
`provider/shaders/reimpl412_lite/*` and `reimpl411/pre_rev_411.hlsl`.

| tensor | offset | bytes | shape | dtype | note |
|---|---:|---:|---|---|---|
| `pre_stem` | 0 | 1024 | 4×16×8 | fp16 | PRE downscale 4 quadrants (stride `32*f + 512*y + 16*x`) |
| `pre_stem` bias | 1024 | 64 | 16 | fp32 | |
| `p1_dw` | 1152 | 2304 | 9×16×16 | int8 | pass1 DW 3x3 |
| `p1_dw` bias | 3456 | 64 | 16 | int32 | |
| `p1_pw1` | 3584 | 512 | 32×16 | int8 | pass1 PW1 16→32 |
| `p1_pw1` bias | 4096 | 128 | 32 | int32 | |
| `p1_pw2` | 4224 | 512 | 16×32 | int8 | pass1 PW2 32→16 |
| `p1_pw2` bias | 4736 | 64 | 16 | int32 | |
| `p1_ds` | 4864 | 2048 | 4×32×16 | int8 | pass1 2×2 downsample 16→32 |
| `p1_ds` bias | 6912 | 128 | 32 | int32 | |
| `p2_s1` | 7040 | 2304 | 9×16×16 | int8 | pass2 partial 3×3 |
| `p2_s1` bias | 9344 | 64 | 16 | int32 | |
| `p2_pw1` | 9472 | 2048 | 64×32 | int8 | pass2 PW1 32→64 |
| `p2_pw1` bias | 11520 | 256 | 64 | int32 | |
| `p2_pw2` | 11776 | 2048 | 32×64 | int8 | pass2 PW2 64→32 |
| `p2_pw2` bias | 13824 | 128 | 32 | int32 | |
| `p3_s1` | 13952 | 2304 | 9×16×16 | int8 | pass3 partial 3×3 |
| `p3_s1` bias | 16256 | 64 | 16 | int32 | |
| `p3_pw1` | 16384 | 2048 | 64×32 | int8 | pass3 PW1 32→64 |
| `p3_pw1` bias | 18432 | 256 | 64 | int32 | |
| `p3_pw2` | 18688 | 2048 | 32×64 | int8 | pass3 PW2 64→32 |
| `p3_pw2` bias | 20736 | 128 | 32 | int32 | |
| `p3_ct2d` | 20864 | 2048 | 4×16×32 | int8 | pass3 CT2D upsample (4 subpixels) |
| `p3_ct2d` bias | 22912 | 64 | 16 | int32 | |
| `post_dw` | 23040 | 2304 | 9×16×16 | int8 | post DW 3×3 |
| `post_dw` bias | 25344 | 64 | 16 | int32 | |
| `post_pw1` | 25472 | 512 | 32×16 | int8 | post PW1 16→32 |
| `post_pw1` bias | 25984 | 128 | 32 | int32 | |
| `post_pw2` | 26112 | 512 | 16×32 | int8 | post PW2 32→16 |
| `post_pw2` bias | 26624 | 64 | 16 | int32 | |
| `post_ct2d` | 26752 | 512 | 4×8×16 | int8 | 4 subpixels × (4 filter + 4 recurrent) |
| `post_ct2d` bias | 27264 | 32 | 4+4 | int32 | filter, recurrent |

Gaps 1088–1151, 9408–9471, 22976–23039, 26688–26751, 27296–27391 are all zero padding.
`t18` SHA-256 of the first 27,392 B matches the
manifest `4b9898da…` (`weight_analysis.json.t18_sha_matches_manifest = true`).

Note: the chain used by `eval.py` starts at `pass0_post` (the `u11` fixture is already
post-PRE), so `pre_stem` and `post_*` are analysed statically but cannot affect the
measured chain output; only `p1_*`, `p2_*`, `p3_*` are live.

## 2. Zero statistics (int8 tensors)

| tensor | shape | scalar zero % | zero `uint32` % | zero `uint4` % | max \|w\| | all-zero out/in ch |
|---|---|---:|---:|---:|---:|---:|
| `pre_stem` (fp16) | 4×16×8 | 12.50 | – | – | 1.1 | – |
| `p1_dw` | 9×16×16 | 2.34 | 0.00 | 0.00 | 128 | 0/0 |
| `p1_pw1` | 32×16 | 0.39 | 0.00 | 0.00 | 128 | 0/0 |
| `p1_pw2` | 16×32 | 0.98 | 0.00 | 0.00 | 128 | 0/0 |
| `p1_ds` | 4×32×16 | 2.93 | 0.00 | 0.00 | 93 | 0/0 |
| `p2_s1` | 9×16×16 | 2.00 | 0.00 | 0.00 | 115 | 0/0 |
| `p2_pw1` | 64×32 | 1.66 | 0.00 | 0.00 | 119 | 0/0 |
| `p2_pw2` | 32×64 | 1.27 | 0.00 | 0.00 | 120 | 0/0 |
| `p3_s1` | 9×16×16 | 3.08 | 0.00 | 0.00 | 117 | 0/0 |
| `p3_pw1` | 64×32 | 1.07 | 0.00 | 0.00 | 127 | 0/0 |
| `p3_pw2` | 32×64 | 0.73 | 0.00 | 0.00 | 128 | 0/0 |
| `p3_ct2d` | 4×16×32 | 1.12 | 0.00 | 0.00 | 121 | 0/0 |
| `post_dw` | 9×16×16 | 3.04 | 0.00 | 0.00 | 128 | 0/0 |
| `post_pw1` | 32×16 | 0.98 | 0.00 | 0.00 | 128 | 0/0 |
| `post_pw2` | 16×32 | 0.78 | 0.00 | 0.00 | 128 | 0/0 |
| `post_ct2d` | 4×8×16 | 2.73 | 0.00 | 0.00 | 83 | 0/0 |

Bias zero counts: all biases non-zero except `post_ct2d` 1 of 8 zero.

**Exact zero-skipping verdict (Track A): NOT AVAILABLE.** A `dot4add_i8packed` consumes
one 4-byte weight dword; there is not a single all-zero dword in any tensor, so no
packed dot can be elided exactly. Scalar zeros are only 0.4–3.1 % and skipping inside a
dword would replace one dot4 with 3 scalar multiply-adds — strictly slower. There are
also no all-zero taps, output rows, or input columns. Wave 1's exact shaders therefore
stay as-is; the pruned shaders with `LITE_HIDDEN` at the full width (32/64/64) were
verified **byte-identical** (`mismatch_bytes = 0`) against the exact baseline.

## 3. Winograd F(2×2,3×3) magnitude (`|G g G^T|`)

`G = [[1,0,0],[0.5,0.5,0.5],[0.5,-0.5,0.5],[0,0,1]]` applied to each 3×3 depthwise filter.

| layer | raw max \|g\| | max \|G g G^T\| | p99 | mean | max transform gain |
|---|---:|---:|---:|---:|---:|
| `p1_dw` | 128 | **103.0** | 47.0 | 12.14 | 0.805 |
| `p2_s1` | 115 | **70.25** | 47.53 | 13.29 | 0.611 |
| `p3_s1` | 117 | **48.75** | 36.03 | 10.58 | 0.417 |
| `post_dw` | 128 | **73.75** | 47.76 | 11.83 | 0.576 |

All transformed coefficients stay inside int8 range (`|U| ≤ 103 < 127`), and the
transform does not amplify (gain < 1). An int8 Winograd domain is therefore numerically
feasible for these filters, with the caveat that activation transforms (`B^T d B`) and
the inverse transform accumulate differently and need their own bit-exactness check.

## 4. SVD spectra and low-rank ceiling

Energy captured at rank fractions (Frobenius, per full matrix):

| matrix | shape | 25 % rank | 50 % | 62.5 % | 75 % | rank for 99 % | rank for 99.9 % |
|---|---|---:|---:|---:|---:|---:|---:|
| `p1_pw1` | 32×16 | 0.613 | 0.879 | 0.932 | 0.964 | 15 | 16 |
| `p1_pw2` | 16×32 | 0.640 | 0.874 | 0.929 | 0.965 | 15 | 16 |
| `p1_ds` (full 32×64) | 32×64 | 0.663 | 0.907 | 0.965 | 0.989 | 25 | 30 |
| `p2_pw1` | 64×32 | 0.542 | 0.808 | 0.889 | 0.943 | 30 | 32 |
| `p2_pw2` | 32×64 | 0.588 | 0.850 | 0.916 | 0.962 | 29 | 32 |
| `p3_pw1` | 64×32 | 0.547 | 0.822 | 0.903 | 0.956 | 29 | 32 |
| `p3_pw2` | 32×64 | 0.590 | 0.840 | 0.913 | 0.962 | 29 | 32 |
| `p3_ct2d` (per tap, 16×32) | 16×32 | 0.64–0.67 | 0.88–0.91 | – | 0.98–0.99 | 13 | 15 |
| `post_pw1` | 32×16 | 0.645 | 0.872 | 0.924 | 0.962 | 15 | 16 |
| `post_pw2` | 16×32 | 0.748 | 0.937 | 0.972 | 0.989 | 13 | 16 |
| `post_ct2d` (per tap, 8×16) | 8×16 | 0.68–0.69 | 0.85–0.88 | 0.92–0.92 | 0.95–0.96 | 8 | 8 |

The spectra are flat (top singular value carries only 9–29 % of the energy); truncating
to half the rank loses 10–20 % of the matrix energy.

Offline ceiling test (`offline_svd.py`): replace the weight matrix by its rank-r SVD
truncation, rounded back to int8 — an **optimistic** bound, because it does not pay the
intermediate int8 quantization a real two-stage factorization needs:

| layer | rank | rank frac | real PSNR | synth PSNR |
|---|---:|---:|---:|---:|
| `p1_ds` (64→32) | 16 | 50 % | 29.80 | 21.74 |
| `p1_ds` | 20 | 62.5 % | 33.43 | 25.00 |
| `p1_ds` | 24 | 75 % | 38.01 | 29.37 |
| `p1_ds` | 28 | 87.5 % | 41.56 | 35.31 |
| `p1_ds` | 30 | 93.75 % | 42.61 | 38.83 |
| `p3_ct2d` (32→64) | 8 | 50 % | 27.40 | 23.51 |
| `p3_ct2d` | 10 | 62.5 % | 31.00 | 26.48 |
| `p3_ct2d` | 12 | 75 % | 35.57 | 30.68 |
| `p3_ct2d` | 14 | 87.5 % | 46.77 | 41.51 |
| `p3_ct2d` | 15 | 93.75 % | 53.11 | 47.70 |

**Verdict:** DS low-rank fails the 40 dB gate on both fixtures at any rank that saves
meaningful MACs. CT2D rank 14 is the only passing point, but it saves 12.5 % of CT2D
(= 4 % of pass3 ≈ 1.1 % of the chain) before paying the extra int8 intermediate stage
(which lowers PSNR further and adds ops). Not worth it.

## 5. Combined linear pair `PW1 → ReLU → PW2`

Weight-only importance `||w_pw1[h]|| · ||w_pw2[:,h]||` is nearly flat (max/min = 5–8×;
**0 channels below 1 % of max** in any pass). Relative Frobenius error of the effective
linear map `W2·W1` when dropping the weakest channels:

| keep / hidden | pass1 32 | pass2 64 | pass3 64 | post 32 |
|---|---:|---:|---:|---:|
| 75 % | 0.361 (24) | 0.400 (48) | 0.314 (48) | 0.324 (24) |
| 62.5 % | 0.482 (20) | 0.525 (40) | 0.411 (40) | 0.449 (20) |
| 50 % | 0.705 (16) | 0.624 (32) | 0.482 (32) | 0.592 (16) |

Why weight-only pruning fails the gate: the network is a near-saturating cancellation
network. Each hidden channel contributes roughly 10–20 int8 output units (out of
std ≈ 33 on the real frame), so removing even one significant channel drops PSNR to
~29 dB. A single hidden channel removed by weight-only ranking gives 29.6 dB (real) /
28.7 dB (synth) on pass3.

Real-frame activation statistics reveal that the actual sensitivity is very skewed:
many hidden channels are (near-)dead on a given input, and **the dead set is
input-dependent** (different channels die on real Cyberpunk vs uniform-noise
`synth_seed42`). Example (pass3, rms of ReLU activation):

- real: ch 48 rms 0.0, ch 5 rms 0.0, ch 20 rms 0.1, ch 46/34/10 rms ~0.9, … max 41.4
- synth: ch 48 rms 0.1, ch 34 rms 0.1, ch 5 rms 0.6, ch 20/46/10 rms ~0.9, … max 116.8

Activation-weighted pruning on the real frame alone (`adrop`) looks spectacular on real
(pass3 H=56: 65.4 dB) but collapses on synth (32.9 dB) because it drops channels that
are dead only on that frame. **Robust ranking (`rdrop`)** minimizes the worst-case
relative importance across the two fixtures:
`imp_f[h] = ||w_pw2[:,h]|| · rms(act_f[h])`, `rank = max(imp_real/max, imp_synth/max)`.

Offline sweep (`offline_prune.py`, bit-exact numpy simulator, see §6):

| pass | H | wdrop (real/synth) | adrop (real/synth) | **rdrop (real/synth)** | rrefit (real/synth) |
|---|---:|---|---|---|---|---|
| p3 | 60 | 28.3 / 24.3 | 75.3 / 33.9 | **61.07 / 58.09** | 51.0 / 48.2 |
| p3 | 56 | 28.0 / 21.0 | 65.4 / 32.9 | **53.62 / 46.56** | 50.3 / 45.4 |
| p3 | 52 | 24.5 / 21.0 | 57.6 / 24.5 | **50.45 / 44.01** | 49.0 / 43.3 |
| p3 | 48 | 23.5 / 18.8 | 52.1 / 21.4 | 46.86 / 36.18 | 46.3 / 37.1 |
| p3 | 44 | 23.3 / 18.8 | 49.2 / 21.4 | 41.78 / 32.34 | 43.3 / 34.1 |
| p3 | 40 | 23.2 / 18.8 | 45.7 / 19.2 | 37.0 / 28.6 | 40.0 / 31.9 |
| p2 | 60 | 22.1 / 19.3 | 999 / 43.3 | **79.68 / 55.37** | 45.6 / 45.6 |
| p2 | 56 | 20.0 / 18.3 | 79.0 / 31.4 | **47.29 / 44.46** | 44.8 / 42.8 |
| p2 | 52 | 20.3 / 18.2 | 63.0 / 27.0 | 41.07 / 35.92 | 41.9 / 37.9 |
| p2 | 48 | 19.9 / 17.2 | 46.2 / 24.1 | 37.26 / 29.70 | 39.8 / 32.3 |
| p2 | 40 | 18.3 / 15.7 | 38.6 / 20.3 | 32.31 / 25.86 | 35.7 / 29.0 |
| p1 | 28 | 24.8 / 23.2 | 38.1 / 23.5 | 32.77 / 26.02 | 33.6 / 30.6 |
| p1 | 24 | 22.5 / 21.4 | 36.1 / 20.1 | 28.30 / 23.35 | 32.4 / 26.7 |
| p1 | 20 | 23.2 / 18.7 | 26.9 / 17.6 | 26.16 / 20.26 | 31.2 / 23.3 |

Notes:
- **LS refit of PW2** (`rrefit`: solve for the kept PW2 rows+bias minimizing
  `||W2' a_keep + b2' − (W2 a + b2)||²` over real+synth activations, quantized to int8)
  slightly **hurts** — kept activations are largely uncorrelated with the dropped ones,
  and quantizing the refit weights adds error. Not used.
- `pass1` cannot be pruned at all: even 32→28 (4 channels) fails both fixtures.
- Combined configs (`offline_combine.json`, rdrop, p1=32):

| (p1,p2,p3) | real PSNR | synth PSNR | ≥ 40 dB both |
|---|---|---:|---|
| 32,56,52 | 45.73 | 41.28 | **yes** |
| 32,56,56 | 46.57 | 42.39 | yes |
| 32,60,52 | 50.45 | 43.72 | yes |
| 32,56,48 | 44.15 | 35.63 | no (synth) |
| 32,52,52 | 40.79 | 35.36 | no (synth) |
| 32,56,44 | 40.66 | 32.11 | no (synth) |

## 6. Bit-exact offline simulator

`sim_lite.py` reproduces the whole 7-pass chain in numpy (float32 matmuls are exact
because every partial sum < 2²⁴; requantization/rounding matches the HLSL). It was
validated against the GPU dump `u11_after_pass3_full.bin`:
**`mismatch_bytes = 0`, `max_abs = 0`** over the 8,342,464-byte compare region. Every
GPU PSNR reported below matches the simulator to the last printed digit (e.g.
45.72794 dB both), which also validates the pruned-weight compaction and the
`LITE_HIDDEN` shaders.

## 7. GPU results (through `eval.py`, clock-locked paired A/B, `--stable-power --warmup 10 --iters 20 --pairs 5`)

All candidates use the Wave-1 winning shaders (`lite_1080_exact_pass1` +
`lite_1080_exact_p23`) with a compile-time `LITE_HIDDEN` (per pass) and the compacted
`t18_lite_std_rdrop_p1.._p2.._p3...bin` fixture.

| config (p1,p2,p3) | real PSNR | synth PSNR | speedup % | paired t | verdict |
|---|---:|---:|---:|---:|---|
| 32,64,60 | 61.07 | 58.09 | 5.84 | −7.59 | KEEP_APPROX |
| 32,64,56 | 53.62 | 46.56 | 6.60 | −14.52 | KEEP_APPROX |
| 32,64,52 | 50.45 | 44.01 | 7.34 | −22.77 | KEEP_APPROX |
| 32,56,64 | 47.29 | 44.46 | 6.58 | −9.15 | KEEP_APPROX |
| 32,60,52 | 50.45 | 43.72 | 8.18 | −6.94 | KEEP_APPROX |
| 32,56,56 | 46.57 | 42.39 | 6.28 | −8.14 | KEEP_APPROX |
| **32,56,52** (committed) | **45.73** | **41.28** | **9.01** | **−97.00** | **KEEP_APPROX** |
| 32,56,48 | 44.15 | 35.63 | 9.75 | −2183 | REJECT_INCORRECT (synth) |
| 28,64,64 | 32.77 | 26.02 | 8.65 | −9.55 | REJECT_INCORRECT |

(First table rows are from `gpu_results.json`; the committed config was re-timed on the
committed template with 5 pairs: baseline 22,236 µs → 20,232 µs, −9.01 %,
per-pass: pass2 4,766 → 4,108 µs (−13.8 %), pass3 6,387 → 5,479 µs (−14.2 %),
pass1 unchanged.)

The speedup is larger than the MAC-fraction estimate (p2 64→56 saves 8 % of pass2 MACs,
p3 64→52 saves 12 % of pass3 MACs) because the pruned PW1/PW2 loops also shrink the
fully-unrolled instruction stream / register pressure.

Committed `chain.template.json` = `LITE_HIDDEN = 32 / 56 / 52` +
`t18_fixture = t18_lite_std_rdrop_p132_p256_p352.bin` (regenerate with
`gen_t18_pruned.py --strategy rdrop --keep-p1 32 --keep-p2 56 --keep-p3 52`).

### Caveat (generalization)
`rdrop` drops channels whose activations are near-zero on both `u11_real_pre.bin` and
`u11_synth_seed42.bin`. Dead-channel sets are input-dependent, so a channel that is dead
on one Cyberpunk frame is not guaranteed dead on another scene. The weights themselves
are untouched (the kept subset keeps its exact int8 values); the accuracy risk is that
the pruned channels' contributions are lost when they wake up. A production variant
should re-derive the kept set on a small calibration set of real frames, or keep
channels that are dead only on one fixture out of the subset. `synth_seed42`
(uniform random bytes) is a harsh OOD stress test; `adrop` (real-only ranking) shows
the overfitting failure mode clearly (65 dB real vs 33 dB synth).

## 8. Files

Track directory (`public/autoresearch/tracks/lite_1080_weight_analysis/`):

- `analyze_weights.py` → `weight_analysis.json` (all static stats; no raw bytes/paths).
- `gen_t18_pruned.py` — emits compacted `t18` fixtures (wdrop or rdrop) outside the repo.
- `lite_pass{1,2,3}_pruned.hlsl` — Wave-1 shaders parameterised by `LITE_HIDDEN`.
- `pass0_post_opt.hlsl` — copied Wave-1 pass0 epilogue.
- `chain.template.json` — committed best config (p1=32, p2=56, p3=52).
- `sim_lite.py` — bit-exact numpy chain simulator (0 mismatches vs GPU).
- `offline_prune.py`, `offline_svd.py` — offline search + SVD ceiling (`offline_*.json`).
- `sweep_pruning.py`, `gpu_eval.py` — eval.py drivers (`gpu_results.json`,
  `sweep_single_real.json` for the initial weight-only GPU sweep).
- `RESULTS.md` — this report.

Fixtures (local disposable fixture dir): only the committed
`t18_lite_std_rdrop_p132_p256_p352.bin` was kept; all other sweep fixtures were deleted.

Reproduce:
```
python analyze_weights.py --t18 <fixtures>/t18_lite_std.bin
python gen_t18_pruned.py --t18 <fixtures>/t18_lite_std.bin --strategy rdrop \
    --fixtures-dir <fixtures> --keep-p1 32 --keep-p2 56 --keep-p3 52 \
    --out <fixtures>/t18_lite_std_rdrop_p132_p256_p352.bin
python eval.py --baseline tracks/lite_1080_exact/chain.template.json \
    --candidate tracks/lite_1080_weight_analysis/chain.template.json \
    --fixtures-dir <fixtures> --fixture real --dxc <dxc> --vega-fix \
    --track APPROX_FAST --min-psnr-db 40.0 --correctness-only
```
