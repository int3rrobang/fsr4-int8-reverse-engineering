# Vega 8 (`gfx902`) packed-FP16 FSR 4.1.2 Lite POST (`lite_postpass_fast.hlsl`)

## TL;DR

Final kernel: **7.86 ms locked** (`SetStablePowerState(TRUE)`, 7-pair interleaved A/B,
5 warmup / 20 iters) — **1.39× faster than the `vega_gfx9` FP32 target (10.97 ms)**
and **1.68× faster than the current stock `reimpl412_lite/lite_postpass.hlsl`
(13.19 ms)** on the 1080p POST fixture. R11G11B10F `u2` PSNR is **78.78 dB** vs the
exact FP32 reference (target was ≥ 45–50 dB), with **0 non-finite** values.

| variant | locked (µs) | vs `vega_gfx9` | vs stock | boost (µs) | PSNR (dB) |
|---|---:|---:|---:|---:|---:|
| `lite_postpass_fast.hlsl` (final, `t18_vega_fast`) | **7,855–7,912** | **1.39×** | **1.68×** | 7,878–7,911 | **78.78** |
| `targets/vega_gfx9/lite_postpass_vega.hlsl` (FP32) | 10,967 | 1.00× | 1.20× | 6,761 | ref (exact) |
| `reimpl412_lite/lite_postpass.hlsl` (stock, LDS tile) | 13,192 | 0.83× | 1.00× | 8,511 | ref (exact) |

Locked numbers use the shared GPU benchmark lock and interleaved A/B pairs.
Unlocked ("boost") numbers are the same 5-pair A/B without `--stable-power`:
the FP32 target scales with the boost clock (10.97 → 6.76 ms) while the packed
FP16 kernel is latency/memory-bound and stays ~7.9 ms, so the locked comparison
is the meaningful one. (The historical 30.71 ms "stock" figure predates the
cooperative LDS MuLaw tile that is now folded into `reimpl412_lite/lite_postpass.hlsl`.)

## Architecture of the final kernel

- **128 threads (16×8)**, each thread owns **2 low-res cells separated by 8 rows**
  (`iy` and `iy + 8`), packed into `float16_t2` so every neural MAC is one
  `v_pk_fma_f16` (2× FP32 rate; measured 600 G scalar-half MAC/s peak on this
  GPU vs 311 G FP32 FMA/s).
- **Why split-8 vertical pairing:** 16 lanes along x with 4 rows per wave64 at
  stride-2 in both x and y is the only mapping that keeps both output texture
  stores and `t9` loads fast. Horizontal 2-cell pairing gives stride-4 stores
  (+~10 ms), vertical adjacent pairing gives stride-4 rows (+~6 ms), and
  split-16/split-8 horizontal pairing gives 8 rows/warp (+~5 ms). Measured
  stride-2 vs fully coalesced differs by only ~3% on Vega 8.
- **All stages (DW 3×3, PW1 16→32, PW2 32→16, CT2D 16→4×8)** use uniform FP16
  weights from `t18_vega_fast.bin` in `[tap][k][oc]` order, broadcast as scalar
  halves (`float16_t2(w, w)`). This is the only weight pattern where the AMD
  driver's SLP packs the scalar `dx.op.tertiary.f16` pairs into `v_pk_fma_f16`:
  - broadcast weight + per-cell activation pair → packed (2.23 ms DW probe);
  - channel-pair weights `(w_k, w_{k+1})` → **not** packed (4.11 ms probe, 2× slower);
  - output-channel-pair / splat activation → **not** packed (3.75–4.11 ms probe).
- **LDS MuLaw tile** `24×25` packed half4 (`uint2`, 4.8 KB/group) filled with an
  unrolled `tid + k*128` loop; falls back to direct `t1` loads + `ApplyMuLawLite`
  when the footprint exceeds 24×24 (NativeAA 1.0× and ratios below ~1.4×).
- **Code-size / I-cache control:** the DW `ky` loop and the PW hidden-chunk loop
  are `[loop]` (not unrolled), and the epilogue processes both cells through a
  **single `[loop] cell` code path** with per-cell selects. This cut the kernel
  from 183 KB → 89 KB DXBC and 13.7 ms → 7.6 ms. Unrolling the cell loop or the
  DW `ky` loop regressed 1.5–3.6 ms.
- **Epilogue:** 9-tap Gaussian with per-pixel hoisted `xd[3]`/`yd[3]` and
  `GAUSS_K` folded into the quadratic coefficients (1 add + 1 fma + `exp2` per
  tap); `exp2`-based sigmoid/tanh; `RemoveMuLawLite` in FP32.
- **Registers:** `pv` stays as 16 `float16_t2`; hoisting the 8 `t9` loads or
  packing `pv` into `uint` both regressed (+2.5–4 ms) because of local-memory
  spills / register pressure.

## Experiments (locked, 1080p POST fixture, `post_bench`)

| # | Variant | Time (ms) | Note |
|---|---|---:|---|
| 0 | original `lite_postpass_fast.hlsl` (pre-crash, horizontal 2-cell) | 19.42 | stride-4 stores + `t9` load dominate |
| 1 | channel-pair packing, 256 thr, 1 cell/thread | 10.04 | fast epilogue (2.5 ms), math 7.49 ms (FMAs not packed) |
| 2 | 2-cell vertical-adjacent (stride-4 rows) | 15.80 | math 4.35 ms, epilogue/I/O 11.45 ms |
| 3 | 2-cell split-16 horizontal (x+32 px) | 14.43 | math 4.16 ms, I/O 7.8 ms |
| 4 | 2-cell split-8 vertical (iy, iy+8) | 14.41 | correct stride-2 x/y; `t9` latency + 2-macro code |
| 5 | + DW `ky`/PW `chunk` `[loop]` + 8 KB code | 11.67 | code-size/I-cache effect |
| 6 | + single `[loop] cell` epilogue path | 10.36 | removes duplicate 9-tap Gaussian |
| 7 | + drop hoisted `t9` array (load in cell loop) | 7.86 | removes dynamic-index spills |
| 8 | + filt/rec derived from `ct_acc` inside cell loop | **7.62** | final (measured 7.62–7.91 ms) |
| 9 | `[unroll] cell`, `[unroll]` DW ky, packed `pv`, hoisted `t9` | 11.2–13.6 | all regress |
| 10 | half2 `up` accumulation (r,g packed) | 11.91 | driver does not pack the pair ops; regresses |
| 11 | channel-pair weight layout / 2× sparse weight layouts | 4.1 (DW probe) | driver never packs pair weights |

### Winograd test (DW-only probes, 960×540 cells, locked)

| probe | dispatch | time (µs) |
|---|---|---:|
| direct streaming 2px `float16_t2` DW (2 cells/lane) | `[15,135,1]` | **2,261** |
| wave-uniform Winograd F(2×2,3×3), 2 tiles/lane, 8-ch split, conflict-free LDS reduction (16 KB, 3 barriers) | `[8,135,1]` | 2,324 |
| wave-uniform Winograd probe, naive `[u][lane][ch]` LDS layout | `[8,135,1]` | 5,517 |

Winograd reduces DW MACs 2.25× (0.89 ms FMA floor), but the int8→half input
transform, `LD_COL2` column reuse, LDS reduction traffic and barriers bring the
DW stage to ~2.3 ms — no faster than the direct streaming 2px DW — and its
2-tile output layout (horizontally adjacent cells) forces a worse store pattern
for the epilogue. The final kernel therefore ships the direct 2px DW path.

## Correctness

`post_bench --correctness-only` vs the exact FP32 `vega_gfx9` reference on the
1080p POST fixture (`u1` RGBA16F, `u2` R11G11B10F, `u6` RGBA8):

| input | u2 PSNR (dB) | max abs err | non-finite |
|---|---:|---:|---:|
| real pass-3 scratch (`u11_after_pass3_full`) | 78.78 | 12.5 | 0 |
| synthetic `u11_synth_seed42` plane placed at S2 | 81.67 | 15 | 0 |
| synthetic zero plane | 93.53 | 4 | 0 |
| all-`0x80` plane (int8 −128) | 80.80 | 12 | 0 |
| all-`0x7f` plane (int8 +127) | 79.28 | 7 | 0 |
| real `u11_real_pre` | 83.51 | 8 | 0 |
| odd output height `1920×1055` (`height_lr=703`) | 78.78 | 12.5 | 0 |
| NativeAA 1.0× (`inv_scale=1`, direct fallback) | 82.09 | 8 | 0 |
| `LITE_UP=1` (LITE_UP t18) | 82.30 | 8 | 0 |

Compile matrix: `LITE_K ∈ {1,2,4}` × `LITE_UP ∈ {0,1}` ×
`FFX_MLSR_COLORSPACE ∈ {0,1,2,3}` — **24/24 compile** with the pinned DXC
(`cs_6_6`, `-O3 -enable-16bit-types`).

Dispatch dimensions `[X, Y, 1]` (16×16 low-res cells per 128-thread group):

| `LITE_K` | output | low-res cells | dispatch |
|---:|---|---|---|
| 1 | 1920×1080 | 960×540 | `[60, 34, 1]` |
| 2 | 3840×2160 | 1920×1080 | `[120, 68, 1]` |
| 4 | 7680×4320 | 3840×2160 | `[240, 135, 1]` |

## Remaining bottleneck (why not ≤ 5 ms)

Measured on the final kernel (locked, isolated phases):

- **Neural math (DW+PW1+PW2 + tile fill + requant)**: 4.15 ms. The packed-FP16
  FMA floor for direct DW (2304 MAC/cell) + PW1/PW2 (1024 MAC/cell) is
  3.3 ms at the measured 600 G scalar-half MAC/s peak, so the math is at ~80%
  of peak. Winograd only breaks even on DW (see above).
- **CT2D + epilogue compute**: ~2.0 ms (CT 0.4 ms; 9-tap Gaussian + trig +
  RemoveMuLaw 1.6 ms; `exp2` alone ~0.5 ms).
- **Texture I/O**: `u1` 16.6 MB + `u2` 8.3 MB + `u6` 8.3 MB writes + `t9`
  16.6 MB read = 50 MB per dispatch. In isolation this is ~1.1–2.4 ms, but
  interleaved with the per-pixel dependency chain (Gaussian → `t9` load →
  blend → `u1`/`u2` store) the load latency and stride-2 partial-sector
  stores add ~3–4 ms that does not overlap with compute; this is also why the
  kernel does not scale with the boost clock.
- To reach ≤ 5 ms, the epilogue would need to be restructured around coalesced
  LDS output staging (perfect sector writes) with the `t9` loads issued far
  ahead of their use (e.g., staged into LDS during the tile fill), and the DW
  would need either a Winograd variant whose output layout stays stride-2 or a
  lower-overhead Winograd reduction (e.g., lane-level u-split without LDS).
  Those were explored at the probe level here and either cost more in LDS /
  register pressure than they save or break the store pattern.

## Files

- `lite_postpass_fast.hlsl` — final packed-FP16 kernel (Vega/GCN5 `gfx902`).
- `gen_t18_vega_fast.py` — expands the 27,392 B Lite t18 into the 131,072 B
  `t18_vega_fast` layout: original bytes `[0,27392)`, pre-scaled FP16 POST
  weights at `73216/77824/78848/79872` (`[tap][k][oc]`), FP16 biases at
  `81568..81727`, Winograd tables at `98304..131071` (unused by the final
  kernel, kept for the pass kernels).
- `tools.py` — DXC compile + GPU-lock-guarded `post_bench` runner (all paths
  passed via CLI).
