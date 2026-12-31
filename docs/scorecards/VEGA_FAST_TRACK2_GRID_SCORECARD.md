# VEGA_FAST_TRACK2_GRID_SCORECARD

Track 2.1 R&D scorecard — **Reduced Neural Grid** (full-resolution `PRE` 1080p history reprojection and `POST_B` 1080p directional Gaussian + temporal blend, with the neural U-Net `pass1 -> pass2 -> pass3a -> pass3b -> POST_A` executed on a sub-resolution grid, **zero weight retraining**).

- **Hardware:** AMD Radeon Vega 8 Graphics (`0x1002:0x15d8`, GCN5 / `gfx902`, Windows 11, driver `31.0.21924.61`, UMA)
- **Geometry:** `1280x720 -> 1920x1080` (Quality, FSR 4.1.2 Lite `vega-fast` baseline)
- **Reference:** `fp32-exact` (100% bit-exact FP32 reference provider)
- **Verdict:** **PROMOTE `varA_stride` (`0.5x` strided)** into `vega-fast` as opt-in preset **`fast_grid`** (`neural_grid=1` / `FSR411_NEURAL_GRID=1` / OptiScaler tab **"Fast Grid (0.5x)"**) after fixing its `std_1055_q` odd-height border clamp (`12/14 -> 13/14` legacy sanity, matching `mode3_adapt`). **DROP** `varA_box`, `varB_0707`, `varB_075`, and `varC_jitter`. Default mode (`1.0x`) and `MODE=3` (`adaptive_checkerboard`) remain byte-identical.

---

## 1. Variants Tested (all opt-in via `FSR411_NEURAL_GRID`, Default `=0` byte-identical)

| Variant | Neural cell grid | U-Net area | Design |
|---|---:|---:|---|
| `default` (`1.0x`) | `960x540` | `1.00x` | Shipped `vega-fast` default (bit-exact vs V6 `a5db5b3`) |
| `mode3_adapt` (`MODE=3`) | `960x540` (half tiles) | `0.50x` | Shipped `adaptive_checkerboard` (`ADAPT=1`, `FEATHER=2`); falls back to full chain on fast pans |
| `varA_box` (`0.5x` box) | `480x270` | `0.25x` | Single-pass `PRE` (1080p `reprojTex` + packed FP16 2x2 box-pooled `u11` stem, wave-uniform `g`), `0.5x` `pass1..3b` + fused `POST_A` -> `960x540` `rw_steer`/`rw_rec_grid`, 1080p bilinear `POST_B` |
| `varA_stride` (`0.5x` strided) | `480x270` | `0.25x` | Same as `varA_box` with top-left 2x2 strided feature sample in `PRE` |
| `varB_0707` (`0.707x`) | `680x384` | `0.50x` | Split `PRE` (1080p `reproj_only` + bilinear `pre_stem_resamp`), `680x384` `pass1..3b` + fused `POST_A` -> `1360x768` `rw_steer`/`rw_rec_grid`, 1080p bilinear `POST_B` |
| `varB_075` (`0.75x`) | `720x408` | `0.57x` | Same as `varB_0707` at `720x408` cells (`1440x816` steer/rec grid) |
| `varC_jitter` (`0.5x` TAA) | `480x270` jittered | `0.25x` | `varA_stride` + 4-phase frame jitter `(dx, dy)` + `960x540` `RGBA16F` MV-reprojected steering accumulation pass before `POST_B` |

All three prototypes passed `FSR411_NEURAL_GRID=0` byte-identical parity against `default` and ran the entire 34-case matrix with `badexp=0` and `removed=no`.

---

## 2. Paired Timing — Sustained TDP (~325 MHz) vs. Turbo/Boost (~1200 MHz)

Vega 8 mobile APUs exhibit a ~3.7x clock spread between short boost bursts (~1200 MHz) and sustained 15 W TDP (~325 MHz), which **materially shifts the compute vs. DDR4 memory-bandwidth bottleneck**. Both regimes were measured in paired alternating rounds under `.gpu.lock`:

- **Sustained TDP:** 5 alternating rounds, 14 synth / 8 clip frames per launch (4 warmup excluded), steady-state `wall_ms` + last-frame `--stages` `gpu_ms`.
- **Turbo / Boost:** 5 alternating rounds, `--frames 2 --stages` with 3.5 s idle cooldown between launches (frame 1 steady-state timestamps, boost-regime median for samples `< 20 ms`).

| Mode | Sust. `gpu_ms` | Sust. `clip0` `wall_ms` | Sust. `clip1` fast pan `wall_ms` | **Turbo `gpu_ms`** | Turbo vs. Default | Turbo vs. `MODE=3` |
|---|---:|---:|---:|---:|---:|---:|
| `default` (`1.0x`) | `47.72 ms` | `56.87 ms` | `56.86 ms` | **`12.98 ms`** *(2/5)* | `1.00x` | — |
| `mode3_adapt` (`MODE=3`) | `36.89 ms` | `45.70 ms` | **`57.00 ms`** *(fallback)* | **`10.12 ms`** *(2/5)* | **`-22.0%`** | `1.00x` |
| **`varA_stride` (`0.5x`)** | **`31.36 ms`** | **`37.91 ms`** | **`37.92 ms`** (`-33.5%`) | **`8.98 ms`** *(5/5)* | **`-30.8%`** | **`-11.3%`** |
| `varA_box` (`0.5x`) | `33.66 ms` | `40.24 ms` | `40.21 ms` (`-29.5%`) | `9.35 ms` *(5/5)* | `-28.0%` | `-7.6%` |
| `varB_0707` (`0.707x`) | `36.97 ms` | `45.48 ms` | `45.45 ms` (`-20.3%`) | `11.63 ms` *(3/5)* | `-10.4%` | **`+14.9%` slower** |
| `varB_075` (`0.75x`) | `39.36 ms` | `47.90 ms` | `47.90 ms` (`-16.0%`) | `12.66 ms` *(4/5)* | `-2.5%` | **`+25.1%` slower** |
| `varC_jitter` (`0.5x` TAA) | `33.44 ms` | `41.35 ms` | `41.38 ms` (`-27.4%`) | `~10.1 ms`* | — | — |

*\*`varC_jitter` had 1/5 boost rounds finish before mid-frame throttling (`6.85 ms` through `TAA` + throttled `POST_B`); adding `varA`'s boost `POST_B` (`2.56 ms`) places its unthrottled turbo total at `~9.4–10.1 ms`.*

### Per-pass GPU breakdown at Turbo (~1200 MHz, ms)

| Mode | `PRE` (+resamp) | `pass1` | `pass2` | `pass3a` | `pass3b` | `POST_A` | `POST_B` | Extra (`warp`/`guard`/`TAA`) | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `default` | `2.55` | `2.56` | `1.30` | `1.34` | `0.72` | `2.25` | `2.22` | — | **`12.98`** |
| `mode3_adapt` | `2.62` | `1.40` | `0.87` | `0.83` | `0.44` | `1.21` | `1.13` | `1.57` warp + `0.04` guard | **`10.12`** |
| `varA_stride` | `3.27` | `0.74` | `0.39` | `0.39` | `0.23` | `1.34` | `2.56` | — | **`8.98`** |
| `varA_box` | `3.69` | `0.74` | `0.39` | `0.39` | `0.23` | `1.30` | `2.56` | — | **`9.35`** |
| `varB_0707` | `1.79 + 1.07` | `1.36` | `0.71` | `0.71` | `0.40` | **`3.03`** | `2.57` | — | **`11.63`** |
| `varB_075` | `1.77 + 1.08` | `1.58` | `0.81` | `0.83` | `0.45` | **`3.49`** | `2.54` | — | **`12.66`** |

**Why bottlenecks shifted between Sustained and Turbo:**
- At sustained ~325 MHz, ALU-heavy `pass1..3a` dominated (~46% of default time), making `varB_0707` tie `mode3_adapt` (`36.97 ms` vs. `36.89 ms`).
- At turbo ~1200 MHz, shader clocks scaled ~3.7x while DDR4 bandwidth stayed fixed. `mode3_adapt` drops both `POST_A` (`1.21 ms`) and `POST_B` (`1.13 ms`) by ~50% because half the tiles are warped (`1.57 ms`). By contrast, `varB`'s fused `POST_A` writes `1360x768` `RGBA16F` `rw_steer` + `RGBA8` `rw_rec_grid` (~12.5 MB/frame) to DDR (`3.03 ms` at `0.707x`, `3.49 ms` at `0.75x` — slower than full-res default `POST_A` `2.25 ms`!) and `POST_B` reads it back at full 1080p (`2.57 ms`), putting `varB_0707` **+14.9% slower** than `mode3_adapt` at turbo.
- `varA_stride` (`0.5x`, 1/4 area) shrinks the steer/rec footprint by 4x (~3.1 MB) and cuts `pass1..3b` to `1.75 ms` total, beating `mode3_adapt` in **both** regimes (`8.98 ms` turbo, `-11.3%`; `37.91 ms` sustained, `-17.0%` normal / `-33.5%` fast pan).

---

## 3. Full V3 Quality Ladder + Temporal & Perceptual Diagnostics

Full 34-case `verify_dll.py --tier approximate --suite all --fvvdp` vs. `fp32-exact`:

| Mode | Sanity (`Leg/Dev/Real/HO`) | `real` max FLIP | `real` avg FLIP | `real` max `t_mae` | `real` min FVVDP JOD | `real` avg FVVDP JOD |
|---|:---:|---:|---:|---:|---:|---:|
| `default` (`1.0x`) | `14/14 · 5/6 · 3/4 · 9/10` | `0.0524` | `0.0447` | `0.0093` | `9.93` | `9.95` |
| `mode3_adapt` (`MODE=3`) | `13/14 · 3/6 · 0/4 · 4/10` | `0.2226` | `0.1734` | `0.0363` | **`9.19`** | **`9.50`** |
| `varB_075` (`0.75x`) | `13/14 · 3/6 · 0/4 · 4/10` | **`0.1411`** | **`0.1205`** | **`0.0313`** | `9.08` | `9.34` |
| `varB_0707` (`0.707x`) | `13/14 · 3/6 · 0/4 · 4/10` | `0.1450` | `0.1241` | `0.0323` | `9.01` | `9.30` |
| **`varA_stride` (`0.5x`, promoted `fast_grid`)** | **`13/14`** *· `3/6 · 0/4 · 4/10`* | `0.1788` | `0.1467` | `0.0362` | `8.84` | `9.19` |
| `varA_box` (`0.5x`) | `12/14 · 3/6 · 0/4 · 4/10` | `0.1801` | `0.1465` | `0.0364` | `8.93` | `9.16` |
| `varC_jitter` (`0.5x` TAA) | `12/14 · 3/6 · 0/4 · 3/10` | `0.2519` | `0.1939` | `0.0383` | `8.65` | `8.90` |

### Per-clip Real Sponza breakdown (`real_0..3`)

| Clip | Metric | `default` | `mode3_adapt` | `varB_075` | `varB_0707` | `varA_stride` | `varA_box` | `varC_jitter` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`real_0`** *(slow/static)* | `psnr_db` | `49.32` | `37.48` | `38.69` | `38.40` | `37.47` | `37.55` | `36.99` |
| | `flip_mean` | `0.0437` | `0.1594` | `0.1107` | `0.1144` | `0.1332` | `0.1336` | `0.1794` |
| | `flip_static / mo / di` | `0.038 / 0.044 / 0.049` | **`0.038`** `/ 0.159 / 0.158` | `0.111 / 0.108 / 0.172` | `0.114 / 0.112 / 0.197` | `0.133 / 0.132 / 0.200` | `0.134 / 0.133 / 0.265` | `0.142 / 0.178 / 0.408` |
| | `t_mae` / `fvvdp_jod` | `0.0048` / `9.96` | `0.0182` / **`9.68`** | `0.0148` / `9.41` | `0.0153` / `9.35` | `0.0162` / `9.20` | `0.0160` / `9.10` | `0.0165` / `8.95` |
| **`real_1`** *(fast pan)* | `psnr_db` | `65.23` | `57.49` | `58.26` | `58.90` | `59.29` | `57.49` | `58.10` |
| | `flip_mean` | `0.0524` | `0.1808` | `0.1411` | `0.1447` | `0.1565` | `0.1553` | `0.1712` |
| | `flip_static / mo / di` | `0.058 / 0.052 / 0.079` | `0.229 / 0.179 / 0.463` | `0.355 / 0.141 / 0.314` | `0.363 / 0.144 / 0.333` | `0.275 / 0.155 / 0.401` | `0.229 / 0.155 / 0.245` | `0.357 / 0.169 / 0.466` |
| | `t_mae` / `fvvdp_jod` | `0.0028` / `9.94` | `0.0107` / **`9.78`** | `0.0086` / `9.70` | `0.0088` / `9.67` | `0.0096` / `9.46` | `0.0097` / `9.50` | `0.0091` / `9.16` |
| **`real_2`** *(detail/motion)* | `psnr_db` | `54.70` | `37.24` | `45.52` | `45.35` | `43.56` | `43.14` | `40.47` |
| | `flip_mean` | `0.0487` | `0.2226` | `0.1405` | `0.1450` | `0.1788` | `0.1801` | `0.2519` |
| | `flip_static / mo / di` | `0.047 / 0.049 / 0.089` | `0.221 / 0.223 / 0.345` | `0.141 / 0.138 / 0.391` | `0.145 / 0.142 / 0.416` | `0.185 / 0.179 / 0.297` | `0.184 / 0.180 / 0.258` | `0.272 / 0.251 / 0.348` |
| | `t_mae` / `fvvdp_jod` | `0.0093` / `9.93` | `0.0363` / **`9.19`** | `0.0313` / `9.18` | `0.0323` / `9.16` | `0.0362` / `8.84` | `0.0364` / `8.93` | `0.0383` / `8.65` |
| **`real_3`** *(fine texture)* | `psnr_db` | `47.73` | `35.08` | `37.00` | `36.74` | `35.51` | `35.47` | `33.08` |
| | `flip_mean` | `0.0338` | `0.1309` | `0.0895` | `0.0923` | `0.1184` | `0.1169` | `0.1731` |
| | `flip_static / mo / di` | `0.035 / 0.031 / 0.045` | `0.126 / 0.141 /` **`0.142`** | `0.091 / 0.087 / 0.579` | `0.094 / 0.090 / 0.602` | `0.120 / 0.119 / 0.442` | `0.116 / 0.127 / 0.443` | `0.174 / 0.177 / 0.650` |
| | `t_mae` / `fvvdp_jod` | `0.0038` / `9.96` | `0.0128` / **`9.34`** | `0.0107` / `9.08` | `0.0111` / `9.01` | `0.0123` / `9.27` | `0.0122` / `9.11` | `0.0146` / `8.83` |

---

## 4. Promotion Decision & Takeaways

- **PROMOTED (`varA_stride` -> `fast_grid` / `neural_grid=1`, `vega-fast` opt-in):**
  - Strictly extends the speed/frame-pacing Pareto frontier below `mode3_adapt` in **both** clock regimes: **`8.98 ms` turbo** (`-11.3%` vs. `mode3_adapt`, `-30.8%` vs. default) and **`37.91 ms` sustained** (`-17.0%` normal, **`-33.5%` on fast pan `clip1`** with zero fallback spike), while cutting worst-case `flip_mean` by **-20%** (`0.1788` vs. `0.2226`) and matching/beating `t_mae` on all 4 Sponza clips.
  - Matching `lite_postpass_b_ct32.hlsl`'s active-cell guard (`ix < width/2 && iy < height/2`) fixed the prototype's `std_1055_q` odd-height border failure (`psnr_db` `37.24 -> 40.61 dB`, `border_p99_rel` `6.75 -> 0.123`, `sanity_passed = True`), bringing Legacy sanity to **`13/14`** (identical to `mode3_adapt`).
  - Trade-off vs. `mode3_adapt`: zero-retraining receptive-field shift costs `-0.31` FovVideoVDP JOD (`8.84` vs. `9.19`) and softens static/disocclusion detail (`real_0` `flip_static` `0.133` vs. `0.038`; `real_3` `flip_disocc` `0.442` vs. `0.142`). Both presets ship side-by-side so users can choose checkerboard static sharpness (`adaptive_checkerboard`) or maximum flat-pacing speed (`fast_grid`).
- **DROPPED:**
  - `varA_box` (`0.5x` box pool): strictly slower than `varA_stride` (`9.35` vs. `8.98 ms` turbo; `40.24` vs. `37.91 ms` sustained) with slightly lower avg FVVDP (`9.16` vs. `9.19`).
  - `varB_0707` / `varB_075` (`0.707x` / `0.75x`): strong `flip_mean` (`0.141–0.145`) and `t_mae` (`0.031–0.032`), but **+14.9% / +25.1% slower than `mode3_adapt` at turbo** (`11.63` / `12.66 ms`) due to the ~12.5 MB `rw_steer`+`rw_rec_grid` DDR round-trip in `POST_A` (`3.03–3.49 ms`), while still trailing `mode3_adapt` on `fvvdp_jod` (`9.01–9.08` vs. `9.19`).
  - `varC_jitter` (`0.5x` jitter + TAA steering): strictly dominated on every quality metric (`flip_mean` `0.2519`, `t_mae` `0.0383`, `fvvdp_jod` `8.65`, held-out `3/10`) due to phase mismatch between jittered steering accumulation and un-retrained recurrent features.
- **Next high-EV R&D step (weight fine-tuning):** Fine-tuning the **27 KiB `t18` weights** directly on the promoted `0.5x` strided `fast_grid` pipeline against the `1.0x` `fp32-exact` teacher directly targets the remaining static/disocclusion softness and JOD gap at **zero runtime cost** (`8.98 ms` unchanged).
