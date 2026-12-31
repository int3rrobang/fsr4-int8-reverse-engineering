# FSR 4.1.2 Lite Quality Rubric & Evaluation Protocol (Rubric v2)

The rubric is implemented by [`eval/grade_model.py`](../eval/grade_model.py) and
tested by [`tests/test_grade_model.py`](../tests/test_grade_model.py).

## Design Principles

1. **Three tables, two references:**
   - **Table 1 (FSR 4 Reimpl Fidelity Ladder)** compares FSR 4.1.2 Lite builds
     and shader-approximation variants against the 100% bit-exact `fp32-exact`
     reference.
   - **Table 1B (Fine-Tuned Weight PR Gate)** compares fine-tuned `t18`
     checkpoints/soups against the `stock` build on the same architecture via
     paired per-clip deltas vs native ground truth.
   - **Table 2 (Cross-Upscaler Pareto Frontier)** compares FSR 4.1.2 Lite
     against external upscalers (DLSS, FSR 3.1, FSR 2.3, XeSS, spatial filters)
     against **clean, converged native-resolution ground truth** (never against
     another upscaler's pixels, and never relying on noisy low-spp path-traced
     HDR-FLIP alone).
2. **Quality and speed are orthogonal:** Grades reflect image & temporal quality
   only and are always reported alongside target GPU frame time:
   `<Grade> [· <ColorVideoVDP JOD>] @ <ms> (<GPU>, <mode>)` (for example,
   `B @ 5.94 ms (Vega 8 1080p Q)`).
3. **Worst-axis floor, not weighted averages:** A model earns a grade only by
   clearing **every** floor in that row. Weighted sums let strong static PSNR
   mask deal-breaking defects (such as `-21%` in-motion blur or static plaster
   shimmer). Every grade report explicitly names its **limiting axis** (the
   metric preventing promotion to the next grade).
4. **Perceptual video anchor (`ColorVideoVDP JOD`):** `cvvdp_jod_min` is the
   preferred continuous perceptual score (`10.0` = identical to reference;
   `-1.0 JOD` ≈ 75% observer preference for reference). Legacy
   `fvvdp_jod_min` (`FovVideoVDP`) is still accepted and mapped for backwards
   compatibility, but is tagged `vdp_backend = "fvvdp_legacy"` and emits a
   warning.
   - **Re-anchor note:** Table 1 cutoffs for **A** vs **D** were re-anchored on
     Vega 8 ColorVideoVDP + locked-exposure runs on 2026-12-31 (`vfast_def`
     1.0× FP16 = **A**, `fast_grid` 0.5× NN = **D**). Running the neural grid
     at 0.5× is intentionally classified **C/D** (a speed approximation for
     constrained hardware, not a B-tier reference match). Mid-tier **B / B+**
     `cvvdp_jod_min` cutoffs remain provisional until a mid-tier model between
     `9.79` and `7.51` JOD is measured.
5. **No silent inflation on missing axes:** Every graded axis is required for a
   non-provisional grade. If an optional axis (such as `motion_hf_ratio`,
   `cvvdp_jod_min`, `real_flip_p99_max`, `pu21_bias_abs_max`,
   `disocc_flip_max`, `depth_edge_flip_max`, `highlight_flip_max`,
   `plaster_idle_shim`) was not measured, the grader marks the result
   **`provisional`** and lists the unmeasured axes in `provisional_missing_axes`.
6. **Typed probes, never silently mixed:** `plaster_idle_shim` is the canonical
   idle-shimmer input (static-camera Halton-jittered plaster + edge probe).
   `idle_shim_source` must be `"plaster"`; passing `idle_shim` with any other
   source (e.g. `"zero_mv_bg"`) excludes the axis from grading and records a
   warning instead of silently mixing incompatible probe metrics.

---

## Table 1 — FSR 4.1.2 Lite Fidelity Ladder (`vs fp32-exact`)

### Worst-Axis Floor Definitions (Rubric v2)

| Grade | Label | Hard / Suite Gate | Motion Sharpness (`motion_hf_ratio` ↑) | Idle Shimmer (`plaster_idle_shim` ↓) | Real-Clip FLIP (`real_flip_max` ↓) | FLIP P99 Tail (`real_flip_p99_max` ↓) | Perceptual Video (`cvvdp_jod_min` ↑) | PU21 Bias (`pu21_bias_abs_max` ↓) | Temporal Stability (`t_mae_ratio` ↓) | Disocclusion (`disocc_flip_max` ↓) | Depth-Edge FLIP (`depth_edge_flip_max` ↓) | Highlight FLIP (`highlight_flip_max` ↓) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **S** | Exact | `exact` tier (`0` byte diffs, `badexp=0`, `nan_inf=0`) | `≥ 0.995` | `≤ 0.00025` | `≤ 0.001` | `≤ 0.02` | `≥ 9.99` | `≤ 0.05` | `≤ 1.005` | `≤ 0.001` | `≤ 0.01` | `≤ 0.01` |
| **A** | Near-Ref | `badexp=0`, `nan_inf=0`, `legacy ≥ 13/14` | `≥ 0.95` | `≤ 0.00035` | `≤ 0.06` | `≤ 0.25` | `≥ 9.70` | `≤ 0.50` | `≤ 1.10` | `≤ 0.10` | `≤ 0.10` | `≤ 0.08` |
| **B+** | Clean Fast | `badexp=0`, `nan_inf=0`, `legacy ≥ 12/14` | `≥ 0.95` | `≤ 0.00040` | `≤ 0.16` | `≤ 0.60` | `≥ 9.10` | `≤ 1.40` | `≤ 1.15` | `≤ 0.20` | `≤ 0.16` | `≤ 0.12` |
| **B** | Usable Fast | `badexp=0`, `nan_inf=0`, `legacy ≥ 12/14` | `≥ 0.92` | `≤ 0.00075` | `≤ 0.22` | `≤ 0.75` | `≥ 8.80` | `≤ 2.10` | `≤ 1.35` | `≤ 0.30` | `≤ 0.30` | `≤ 0.20` |
| **C** | Visible Flaw | `badexp=0`, `nan_inf=0` | `≥ 0.75` | `≤ 0.00150` | `≤ 0.30` | `≤ 1.00` | `≥ 8.00` | `≤ 4.00` | `≤ 2.00` | `≤ 0.50` | `≤ 0.55` | `≤ 0.35` |
| **D** | Broken / Spatial | Fails **C** on any axis (or `badexp > 0` / `nan_inf > 0`) | `< 0.75` | `> 0.00150` | `> 0.30` | `> 1.00` | `< 8.00` | `> 4.00` | `> 2.00` | `> 0.50` | `> 0.55` | `> 0.35` |

> **Calibration note (2026-12-31):** Tier **A** and **C/D** thresholds were
> re-anchored against measured Vega 8 Rubric v2 runs (`vfast_def` 1.0× FP16 vs
> `fast_grid` 0.5× NN). Tightened `highlight_flip_max`, `depth_edge_flip_max`,
> `real_flip_p99_max`, and `pu21_bias_abs_max` (A) so `fast_grid` no longer
> earns spurious A/B+ scores on attribution buckets; nudged `disocc_flip_max`
> A (`0.08 → 0.10`) for `real_2`'s tiny `~0.075%` disocclusion mask.
> Mid-tier **B / B+** `cvvdp_jod_min` cutoffs remain provisional.

### Axis Definitions

- **`exact` / `badexp` / `nan_inf` / `legacy_passed`:** From
  `verify_dll.py --suite legacy` (14 synthetic cases covering Quality, UP,
  NativeAA, DRS, AE, all 4 colorspaces, RCAS, and 16-frame MV drift).
- **`motion_hf_ratio`:** Mean high-frequency Laplacian detail energy (`hf_mean`)
  divided by `fp32-exact`'s `hf_mean` on a deterministic panning scene (48-frame
  synced Sponza pan, `FixedDeltaMs = 16.6667`, identical camera path). Catches
  "Frozen History" motion smear (`< 0.92` = visibly soft in motion).
- **`plaster_idle_shim`** (legacy key `idle_shim`): Temporal frame-to-frame
  shimmer on a static-camera Halton-jittered plaster + edge probe (`T=10`,
  reference `fp32-exact ≈ 0.00024`). Must carry
  `idle_shim_source = "plaster"`; zero-MV background probe values (`zero_mv_bg`)
  are not comparable and are rejected with a warning.
- **`real_flip_max`:** Worst-frame `HDR-FLIP` mean vs `fp32-exact` across all
  frames of the 4 held-out Sponza clips (`real_0..real_3`, `verify_dll.py --suite real`).
- **`real_flip_p99_max`:** Worst-frame 99th-percentile per-frame `HDR-FLIP`
  tail vs `fp32-exact`; catches rare ghost/edge blowouts hidden by the mean.
- **`cvvdp_jod_min`:** Worst-clip `ColorVideoVDP JOD` vs `fp32-exact` across
  the real clips (preferred). Legacy `fvvdp_jod_min` (`FovVideoVDP`) is mapped
  with a warning and tagged `vdp_backend = "fvvdp_legacy"`.
- **`pu21_bias_abs_max`:** Worst-clip `|pu21_bias_mean|` on PU21-encoded luma
  (`banding_glare`) vs `fp32-exact`; catches systemic darkening/brightening and
  highlight clamping drift.
- **`t_mae_ratio`:** Mean warped temporal residual vs native GT
  (`gt_metrics.t_mae`) divided by `fp32-exact`'s vs-GT `t_mae` (`0.02465` on
  the 4 Sponza clips). Never mix top-level vs-ref `t_mae` with this vs-GT
  denominator.
- **`disocc_flip_max`:** Worst-frame disocclusion-masked `HDR-FLIP` vs
  `fp32-exact` (frame 0 excluded; note `real_2`'s disocclusion mask covers
  `~0.075%` of pixels), superseding the single-clip `real0_flip_di` (still
  accepted as a deprecated alias and mapped with a warning).
- **`depth_edge_flip_max`:** Worst-frame FLIP inside the top depth-and-gradient
  discontinuities (Sobel on log-normalized depth); catches thin-geometry
  shimmer and edge ringing.
- **`highlight_flip_max`:** Worst-frame FLIP inside the HDR extreme tail
  (reference luminance > `1.0` scene-linear, i.e. > `ref_white_nits`); catches
  firefly explosions and specular clamping.

### Measurement Protocol (Rubric v2)

- **VDP absolute nits scaling:** `standard_hdr_linear` in both FovVideoVDP and
  ColorVideoVDP expects **absolute cd/m² (nits)**, not unscaled scene-linear
  `[0, ~1]`. Linear HDR frames are multiplied by `ref_white_nits = 200.0`
  (matching `eval_ood_matrix._pq_to_linear`) with negatives clamped to `0.0`
  before `predict(...)`. The non-HDR SDR fallback display (`standard_4k`) clips
  frames to `[0, 1]` and is **not** multiplied by 200.
- **Locked per-clip HDR-FLIP exposures:** Exposures are no longer recomputed
  per frame. `eval/metrics.py:estimate_clip_hdr_exposures(ref_frames)` computes
  clip-wide `(startExposure, stopExposure)` once from all finite positive
  reference luminances using FLIP's own bounds:
  `start = log2(xMax / Y_max)`, `stop = log2(xMax / Y_median)`, where
  `xMax = ACES^{-1}(0.85) ≈ 2.119`. Guards: all-zero/empty clips return
  `(0.0, 0.0)`; dark pixels clamp to `1e-4` cd/m²; stops clamp to `[-16, 24]`
  with `start <= stop`. The locked range is recorded as `hdr_exposure_range`.
  `METRIC_SCHEMA_VER` is bumped (`3 → 4`) so un-locked cached metrics never mix
  with locked-exposure + PU21 results.
- **PU21 perceptual encoding:** `eval/metrics.py:pu21_encode` implements the
  published `banding_glare` rational polynomial over `[0.005, 10000]` cd/m².
  Reports include `pu21_psnr_db` (peak `PU21_PEAK ≈ 595.39`), `pu21_mae`,
  signed `pu21_bias_mean`, `pu21_bias_p95` / `pu21_bias_abs_p95`, and signed
  log-opponent `chroma_bias_rg` / `chroma_bias_yb`.
- **Engine-buffer attribution:** Error maps are split into `static`, `motion`,
  `disocc`, `depth_edge`, and `highlight` buckets when clip MV/depth buffers
  exist (`verify_dll.py` and `eval_ood_matrix.py`).
- **Paired statistical rigor:** Candidate legs are compared against the
  `stock` baseline leg with a deterministic seeded paired bootstrap
  (`n_boot=2000`, `seed=0`) over per-clip deltas, reported separately for
  `vs_gt` and `vs_ref` (`paired_vs_stock` in the OOD report).
- **Table 1 reference vs native GT:** Table 1's real-clip axes are the
  vs-`fp32-exact` metrics (`verify_dll.py` top-level case fields:
  `flip_mean`, `flip_p99`, `flip_disocc`, `flip_depth_edge`,
  `flip_highlight`, `pu21_bias_mean`, `cvvdp_jod`). Native ground-truth metrics
  collected with `--compare-gt` live under `gt_metrics` and feed Table 1B;
  `grade_model.py` only falls back to `gt_metrics` when a report has no
  vs-reference metrics (offline `--primary-dumps` runs). Note that `real_0..3`
  inputs are 6-spp path-traced frames (9.6%–23.4% exact-zero pixels) against
  32-spp OIDN GT, so absolute `gt_metrics` PU21 bias is `−12` to `−29` even
  for `fp32-exact`; use `gt_metrics` for paired deltas vs `stock`, not
  absolute quality claims.
- **Exclude Ultra Performance from standard weight comparisons:** `t18_up`
  uses the un-trained stock carrier, so `extract_weight_delta_metrics()` skips
  `ultra_perf_*` cases by default to avoid diluting paired CIs with
  byte-identical ties.

---

## Table 1B — Fine-Tuned Weight PR Gate (`vs stock`, same architecture)

Used for fine-tuned `t18` checkpoints / soups on the same GPU architecture as
the stock build. Implemented by `grade_model.grade_weight_delta()` and the
`grade_model.py --weight-delta ...` CLI mode.

### Primary Gate (paired bootstrap over per-clip vs-native-GT deltas)

| Axis | Per-clip values | Direction | Default tolerance (worst-clip regression cap) |
|---|---|---|---:|
| `flip_gt` | `vs_gt_flip_mean` per clip | lower is better | `+0.015` FLIP |
| `cvvdp_gt` | ColorVideoVDP JOD vs native GT per clip | higher is better | `-0.25` JOD |
| `pu21_gt` | PU21 PSNR vs native GT per clip | higher is better | `-0.25` dB |

Each supplied axis must pass (evaluate OOD non-UP and `real_0..3` **separately**
and fail if either domain fails — do not pool domains, as OOD synthetic gains
can mask real-clip HDR regressions):
- **Standard non-inferiority paired 95% CI** (`n_boot=2000`, `seed=0`): the CI
  shows net improvement, OR its regression-side bound lies within the
  non-inferiority tolerance (`ci95_low >= -tolerance` for higher-is-better;
  `ci95_high <= +tolerance` for lower-is-better). A CI whose bound crosses
  outside the non-inferiority tolerance **fails**.
- **Worst-clip regression cap:** no single clip may regress beyond the
  tolerance above.

### Safety Floors (hard, piecewise relative vs `stock`)

When `stock` clears the Tier-B absolute cap, the candidate must clear both the
absolute cap and a bounded regression from `stock`. When `stock` itself sits on
a C/D architecture (such as 0.5× `fast_grid`) that fails the absolute cap, the
floor tracks `stock ± delta` so weight PRs are judged on non-regression rather
than an impossible architectural cap.

| Floor | Absolute Cap | Relative Delta vs `stock` | Notes |
|---|---:|---:|---|
| `badexp` | `== 0` | — | Hard gate |
| `nan_inf` | `== 0` | — | Hard gate |
| `removed` | `False` | — | Hard gate |
| `motion_hf_ratio` | `≥ 0.92` | `≥ stock − 0.05` | Canonical panning probe (never static `hf_ratio_vs_ref`) |
| `plaster_idle_shim` | `≤ 0.00075` | `≤ stock + 0.00010` | Canonical plaster probe; `idle_shim_source` respected |
| `t_mae_ratio` | `≤ 1.35` | `≤ stock + 0.10` | GT-based `gt_metrics.t_mae / 0.02465` |
| `pu21_bias_abs_max` | `≤ 2.10` | `≤ stock + 0.30` | Table 1 vs-ref bias (not vs-GT) |
| **Table 1 guardrail** | `grade ≤ stock` | — | Candidate Table 1 grade must not drop vs `stock`; when both are **D**, any axis crossing into **D**, dropping from `A/B+/B` to `C/D`, or dropping `≥ 2` tiers fails |

### Verdicts

- **`PASS`** — all supplied primary axes pass (improved or non-inferior), every
  safety floor passes, and the Table 1 guardrail passes.
- **`CONDITIONAL`** — no hard failure, but evidence is incomplete: a primary CI
  is inconclusive beyond tolerance, a safety metric is missing, or the Table 1
  guardrail could not be computed.
- **`FAIL`** — any primary axis fails (CI regression or worst-clip cap), any
  safety floor is violated, or the Table 1 grade drops.

Output JSON includes `verdict`, `primary` (paired CI summaries +
`seed = 0`), `worst_clip_delta`, `safety`, `table1`, `limiting_axes`, and
`blockers`.

---

## Reference Standings (Vega 8, 1080p Quality `1280×720 → 1920×1080`)

### Rubric v2 Standings (2026-12-31, ColorVideoVDP + locked exposures)

| Model / Preset | Grade | `cvvdp_jod_min` | `real_flip_max` | `disocc_flip_max` | `pu21_bias_abs_max` | `t_mae_ratio` (GT) | Limiting Axis / Notes |
|---|---|---:|---:|---:|---:|---:|---|
| `fp32-exact` (1.0× FP32) | **S** | `10.00` | `0.000` | `0.000` | `0.00` | `1.000` | Reference (`19.65 ms` v1 baseline) |
| `vega-fast` default (`grid=0`, 1.0× FP16) | **A** *(prov.)* | `9.79` | `0.0525` | `0.0886` | `0.059` | `1.000` | Approximate tier (`exact=False`); provisional pending v2 motion/idle/legacy re-cache (`13.18 ms` v1 baseline) |
| `vega-fast` `fast_grid` (`grid=1`, `lap5`, `gg=0`, `stock` `t18`) | **D** | `7.51` | `0.1899` | `0.4522` | `3.767` | `1.001` | `cvvdp_jod_min` (`< 8.0`); 0.5× coarse steering + missing `reproj` blend (honest speed mode; `5.5–5.9 ms` v1 baseline) |
| `vega-fast` `fast_grid` (`soup_3way` `t18`) | **D** | `7.56` | `0.1979` | `0.4479` | `4.701` | `1.080` | `cvvdp_jod_min`, `pu21_bias_abs_max`; Table 1B vs `stock` **FAIL** on `real_0..3` (`pu21_gt` worst `-0.70 dB`, PU21 bias `+0.93`) |
| `vega-fast` `fast_grid` (`run14` `t18`) | **D** | `7.62` | `0.2113` | `0.4406` | `4.504` | `1.209` | `cvvdp_jod_min`, `pu21_bias_abs_max`; Table 1B vs `stock` **FAIL** on `real_0..3` (`pu21_gt` worst `-1.04 dB`, PU21 bias `+0.74`, `t_mae_ratio` `+0.21`) |

<details>
<summary>Historical Rubric v1 Standings (legacy FovVideoVDP, pre-re-anchor)</summary>

| Model / Preset | Grade | Vega 8 GPU ms | Limiting Axis (next tier blocker) |
|---|---|---:|---|
| `fp32-exact` (1.0× FP32) | **S** | `19.65 ms` | — (`exact` reference) |
| `vega-fast` default (`grid=0`, 1.0× FP16) | **A** | `13.18 ms` | Approximate tier (`real_flip_max = 0.052`, `JOD = 9.93`, `legacy 14/14`) |
| `vega-fast` `fast_grid` v2 + `ghost_guard=1` (stock `t18`) | **B** | `5.94 ms` | `idle_shim = 0.00063` (clears **B+** on `motion_hf 1.01×`, `t_mae 1.01×`, `real0_flip_di 0.186`) |
| `vega-fast` `fast_grid` v2 (`ghost_guard=0`, stock `t18`) | **B** | `5.50 ms` | `idle_shim = 0.00063`, `real0_flip_di = 0.213` |
| `vega-fast` `MODE=3` + `ADAPT=1` + `FEATHER=2` | **C** | `10.4 ms` *(13.4 pan)* | `real_flip_max = 0.223` (`real_2`) |
| HelixSR 3.4.1 `HLX FSR 4 (4.1.2L)` | **C** | `22.21 ms` *(wall)* | `legacy = 11/14` (PQ / RCAS / border failures) |
| Experimental trained `run3a` / `run2c` *(13-clip, dropped)* | **C** | `5.56 / 6.22 ms` | `idle_shim = 0.00120` (plaster grain) |
| Experimental trained `5a` / `5b` *(60-clip `λ_T=2.0`, dropped)* | **C** | `5.60 / 5.73 ms` | `motion_hf_ratio = 0.78–0.79` (Frozen History motion blur) |

</details>

---

## Table 2 — Cross-Upscaler Pareto Benchmark (`vs Clean Native-Res GT`)

External upscalers (DLSS, FSR 3.1, FSR 2.3, XeSS, spatial filters) do **not**
belong in Table 1 because they are not attempting to match FSR 4.1.2 Lite's
pixels. Compare them in a separate Pareto table against **clean, converged
native-resolution ground truth**:

- **Reference GT requirement:** Use clean native-res renders (e.g., 1080p
  CC-BY 4.0 Spring sequences or converged `≥ 64 spp` Sponza). Do **not** rank
  neural vs. non-neural upscalers on raw HDR-FLIP against noisy low-spp
  path-traced GT — sparse Monte Carlo fireflies are denoised by FSR 4 / DLSS
  and preserved by bilinear/FSR 3, artificially inverting HDR-FLIP.
- **Reported Pareto axes (all hardware timings paired alternating under GPU lock):**
  1. **Frame time (`wall_ms` / `gpu_ms`)** on the target GPU at matched resolution
  2. **Continuous perceptual video quality:** `ColorVideoVDP JOD` vs clean GT (primary; legacy `FovVideoVDP JOD` only as fallback)
  3. **Tone-mapped fidelity:** `MuLaw PSNR (dB)` vs clean GT + `PU21 PSNR (dB)` + signed `pu21_bias_mean`
  4. **Temporal stability:** warped `t_mae` vs clean GT + static `plaster_idle_shim`
  5. **Motion sharpness & disocclusion:** panning `motion_hf` ratio vs GT + `disocc_flip_max` + `depth_edge_flip_max` / `highlight_flip_max`

---

## CLI Usage

```powershell
# Table 1: grade shader-approx build from verify + motion + shimmer probe:
python eval/grade_model.py \
    --verify-json path/to/verify_report.json \
    --motion-json path/to/motion_metrics.json --motion-leg v2_stock_gg \
    --plaster-idle-shim 0.00063 --idle-shim-source plaster --gpu-ms 5.94

# Table 1B: paired-delta grade for a fine-tuned weight PR vs stock:
python eval/grade_model.py --weight-delta \
    --weight-delta-json path/to/weight_delta_metrics.json \
    --json-out path/to/weight_delta_grade.json

# Or from OOD report legs (skips ultra_perf_* ties automatically):
python eval/grade_model.py --weight-delta \
    --cand-json path/to/ood_report.json --cand-leg soup_3way \
    --stock-json path/to/ood_report.json --stock-leg stock

# Or directly from verify_dll.py real-clip reports (extracts gt_metrics + Table 1):
python eval/grade_model.py --weight-delta \
    --cand-json path/to/verify_real_cand.json \
    --stock-json path/to/verify_real_stock.json \
    --ref-t-mae 0.02465
```
