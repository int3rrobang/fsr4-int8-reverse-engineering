# FSR 4.1.2 Lite Quality Rubric & Evaluation Protocol

This document defines the objective quality grading rubric for FSR 4.1.2 Lite
targets, presets, and post-trained weight checkpoints, and separates **internal
FSR 4 fidelity** from **cross-upscaler Pareto benchmarking**.

The machine-checkable implementation lives in
[`provider/scripts/grade_model.py`](../provider/scripts/grade_model.py) and is
tested by [`tests/test_grade_model.py`](../tests/test_grade_model.py).

---

## Design Principles

1. **Two separate tables, two separate references:**
   - **Table 1 (FSR 4 Reimpl Fidelity Ladder)** compares FSR 4.1.2 Lite builds
     and variants against the 100% bit-exact `fp32-exact` reference.
   - **Table 2 (Cross-Upscaler Pareto Frontier)** compares FSR 4.1.2 Lite
     against external upscalers (DLSS, FSR 3.1, FSR 2.3, XeSS, spatial filters)
     against **clean, converged native-resolution ground truth** (never against
     another upscaler's pixels, and never relying on noisy low-spp path-traced
     HDR-FLIP alone).
2. **Quality and speed are orthogonal:** Grades reflect image & temporal quality
   only and are always reported alongside target GPU frame time:
   `<Grade> [· <FovVideoVDP JOD>] @ <ms> (<GPU>, <mode>)` (for example,
   `B @ 5.94 ms (Vega 8 1080p Q)`).
3. **Worst-axis floor, not weighted averages:** A model earns a grade only by
   clearing **every** floor in that row. Weighted sums let strong static PSNR
   mask deal-breaking defects (such as `-21%` in-motion blur or static plaster
   shimmer). Every grade report explicitly names its **limiting axis** (the
   metric preventing promotion to the next grade).
4. **Calibrated continuous anchor (`FovVideoVDP JOD`):** When a continuous
   perceptual score is needed, use `FovVideoVDP JOD` (`10.0` = identical to
   reference; `-1.0 JOD` ≈ 75% observer preference for reference), already
   wired into [`provider/scripts/verify_dll.py`](../provider/scripts/verify_dll.py).
5. **No silent inflation on missing axes:** If an optional axis (such as
   `idle_shim` or `motion_hf_ratio`) was not measured, the grader marks the
   result **`provisional`** and lists the unmeasured axes.

---

## Table 1 — FSR 4.1.2 Lite Fidelity Ladder (`vs fp32-exact`)

### Worst-Axis Floor Definitions

| Grade | Label | Hard / Suite Gate | Motion Sharpness (`motion_hf_ratio` ↑) | Idle Shimmer (`idle_shim` ↓) | Real-Clip FLIP (`real_flip_max` ↓) | Perceptual Video (`fvvdp_jod_min` ↑) | Temporal Stability (`t_mae_ratio` ↓) | Disocclusion (`real0_flip_di` ↓) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **S** | Exact | `exact` tier (`0` byte diffs, `badexp=0`, `nan_inf=0`) | `≥ 0.995` | `≤ 0.00025` | `≤ 0.001` | `≥ 9.99` | `≤ 1.005` | `≤ 0.001` |
| **A** | Near-Ref | `badexp=0`, `nan_inf=0`, `legacy ≥ 13/14` | `≥ 0.95` | `≤ 0.00035` | `≤ 0.06` | `≥ 9.70` | `≤ 1.10` | `≤ 0.08` |
| **B+** | Clean Fast | `badexp=0`, `nan_inf=0`, `legacy ≥ 12/14` | `≥ 0.95` | `≤ 0.00040` | `≤ 0.16` | `≥ 9.10` | `≤ 1.15` | `≤ 0.20` |
| **B** | Usable Fast | `badexp=0`, `nan_inf=0`, `legacy ≥ 12/14` | `≥ 0.92` | `≤ 0.00075` | `≤ 0.20` | `≥ 8.80` | `≤ 1.35` | `≤ 0.30` |
| **C** | Visible Flaw | `badexp=0`, `nan_inf=0` | `≥ 0.75` | `≤ 0.00150` | `≤ 0.28` | `≥ 8.00` | `≤ 2.00` | `≤ 0.45` |
| **D** | Broken / Spatial | Fails **C** on any axis (or `badexp > 0` / `nan_inf > 0`) | `< 0.75` | `> 0.00150` | `> 0.28` | `< 8.00` | `> 2.00` | `> 0.45` |

### Axis Definitions

- **`exact` / `badexp` / `nan_inf` / `legacy_passed`:** From
  `verify_dll.py --suite legacy` (14 synthetic cases covering Quality, UP,
  NativeAA, DRS, AE, all 4 colorspaces, RCAS, and 16-frame MV drift).
- **`motion_hf_ratio`:** Mean high-frequency Laplacian detail energy (`hf_mean`)
  divided by `fp32-exact`'s `hf_mean` on a deterministic panning scene (48-frame
  synced Sponza pan, `FixedDeltaMs = 16.6667`, identical camera path). Catches
  "Frozen History" motion smear (`< 0.92` = visibly soft in motion).
- **`idle_shim`:** Temporal frame-to-frame shimmer on a static-camera
  Halton-jittered plaster + edge probe (`T=10`, reference `fp32-exact ≈ 0.00024`).
  Catches static wall grain/crawl (`> 0.00075` = noticeable plaster noise).
- **`real_flip_max`:** Worst-clip `HDR-FLIP` mean vs `fp32-exact` across the 4
  held-out Sponza clips (`real_0..real_3`, `verify_dll.py --suite real`).
- **`fvvdp_jod_min`:** Worst-clip `FovVideoVDP JOD` vs `fp32-exact` across the
  real clips.
- **`t_mae_ratio`:** Mean warped temporal residual `t_mae` divided by
  `fp32-exact`'s `t_mae` (`0.02465` on the 4 Sponza clips).
- **`real0_flip_di`:** Disocclusion-masked `HDR-FLIP` vs `fp32-exact` on
  `real_0` (slow motion with sharp occlusion edges).

### Reference Standings (Vega 8, 1080p Quality `1280×720 → 1920×1080`)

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
  2. **Continuous perceptual video quality:** `FovVideoVDP JOD` vs clean GT (primary)
  3. **Tone-mapped fidelity:** `MuLaw PSNR (dB)` vs clean GT
  4. **Temporal stability:** warped `t_mae` vs clean GT + static `idle_shim`
  5. **Motion sharpness & disocclusion:** panning `motion_hf` ratio vs GT + `disocc FLIP`

---

## CLI Usage

```powershell
# Grade from verify_dll.py + motion_metrics.json + idle shimmer probe:
python provider/scripts/grade_model.py \
    --verify-json path/to/verify_report.json \
    --motion-json path/to/motion_metrics.json --motion-leg v2_stock_gg \
    --idle-shim 0.00063 --ms 5.94
```
