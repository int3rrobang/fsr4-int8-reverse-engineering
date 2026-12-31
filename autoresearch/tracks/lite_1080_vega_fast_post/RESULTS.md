# Vega 8 (`gfx902`) FSR 4.1.2 Lite POST — split 2-pass packed-FP16 kernels

## TL;DR (round 2)

`POST` is split into two kernels that run back-to-back with a `uavBarrier(u11)`
inside the same timestamp pair:

1. **`lite_postpass_a_fast.hlsl`** — neural front-end only (DW 3x3 -> requant ->
   PW1 16->32 ReLU -> PW2 32->16 -> residual add + requant). Writes the 16 int8
   `pv` channels of each low-res cell into the dead `u11[0]` plane (8.3 MB at
   1080p) using the same 16-byte-per-cell layout as the `u11[S2]` input plane.
2. **`lite_postpass_b_fast.hlsl`** — CT2D (265M MACs) + epilogue: reads `pv`
   from `u11[0]`, stages `t9` through LDS in coalesced 32x32-pixel group tiles,
   runs the 9-tap Gaussian / MuLaw epilogue and writes `u1`/`u2`/`u6`.

On the 1080p POST fixture (5-pair interleaved A/B, 5 warmup / 20 iters):

| variant | locked (µs) | vs `vega_gfx9` | vs stock | boost (µs) | vs `vega_gfx9` | u2 PSNR (dB) |
|---|---:|---:|---:|---:|---:|---:|
| **`post_a` + `post_b` (final)** | **7,094** | **1.53×** | **1.85×** | **4,564** | **1.48×** | **77.21** |
| `post_a` alone (`[30,68,1]`) | 3,651 | — | — | 2,518 | — | — |
| `post_b` alone (`[60,34,1]`) | 3,528 | — | — | 2,578 | — | — |
| round-1 single-pass `lite_postpass_fast.hlsl` | 7,911 | 1.39× | 1.68× | 7,911 | 0.85× | 78.78 |
| `targets/fp32_exact/lite_postpass_vega.hlsl` (FP32 exact) | 10,889 | 1.00× | 1.21× | 6,773 | 1.00× | ref (exact) |
| `reimpl412_lite/lite_postpass.hlsl` (stock, LDS tile) | 13,151 | 0.83× | 1.00× | 8,493 | 0.80× | ref (exact) |

(Stock comparison run gave 7,175 µs locked / 4,503 µs boost for the same final
chain; locked numbers use the shared GPU benchmark lock and `--stable-power`,
boost numbers are the same 5-pair A/B without it. Paired t-stats: 45.8 locked /
3.8 boost vs vega, 42.0 / 23.5 vs stock. The round-1 single-pass kernel did not
scale with the boost clock; the split kernels do, which is why the boost win is
much larger than the locked win.)

R11G11B10F `u2` PSNR vs the exact FP32 `vega_gfx9` reference is **77.21 dB**
(target ≥ 48 dB, hard floor 45 dB) with **0 non-finite** values across the real
fixture, synthetic seed-42, all-`0x80`, zero, real-pre, odd-height `1920×1055`,
NativeAA 1.0× and `LITE_UP=1`. Both kernels compile for all 24
`LITE_K ∈ {1,2,4}` × `LITE_UP ∈ {0,1}` × `FFX_MLSR_COLORSPACE ∈ {0,1,2,3}`
combinations (48/48).

## `rga.exe` (`gfx902`) machine-ISA table

`rga.exe -s dx12 -c gfx902 --cs-blob <dxbc> --isa <out.isa> -a <out.csv>`:

| kernel | USED_VGPRs | USED_SGPRs | USED_LDS_BYTES | ISA_SIZE (B) | spills (V/S) | key instruction counts |
|---|---:|---:|---:|---:|---:|---|
| **`post_a` (final, 1080p std)** | 74 | 94 | 0 | 40,112 | 0 / 0 | 3376 `v_pk_fma_f16`, 32 legacy f16 (residual), 32 `v_rndne_f32` (residual), 0 `s_bfe`, 424 `s_buffer_load_dwordx8`, 48 each `v_pk_add/min/max_f16` |
| **`post_b` (final, 1080p std)** | 83 | 94 | 13,824 | 16,156 | 0 / 0 | 604 `v_mac_f32`, 65 `s_buffer_load_dwordx8`, 36 `ds_read2_b32`, 116 `v_exp_f32`, 117 `v_log_f32` (tile fill + NativeAA fallback), 0 legacy f16 |
| round-1 single-pass `lite_postpass_fast.hlsl` | 84 | 90 | 5,120 | 43,076 | 0 / 0 | 2064 `v_pk_fma_f16`, 1062 `s_bfe`, 139 `v_rndne_f32`, 204 `v_cvt_f32_f16`, 69 `v_log_f32`, 58 `v_exp_f32` |
| `fp32_exact/lite_postpass_vega.hlsl` | 87 | 102 | 9,728 | 39,404 | 0 / 0 | exact FP32 reference |
| `reimpl412_lite/lite_postpass.hlsl` (stock) | 67 | 98 | 9,728 | 68,304 | 0 / 0 | int8/dot4 emulation |

### VGPR / ISA targets vs measured

The round-2 target was `VGPRs ≤ 40–48`, `ISA < 24 KB`, and `SCRATCH_MEM == 0`.
`SCRATCH_MEM == 0` / `VGPR_SPILLS == 0` is met, but the VGPR/ISA targets are
**not** met by the fastest variants; the measurements showed that the lower-VGPR
looped variants were slower on this GPU, so the fastest measured kernels were
kept:

- RGA scalarizes HLSL `float16_t2` arrays across clamp/requant/cvt, so
  `conv[16]`/`pw2acc[16]`/`tmp[8]` occupy ~2 VGPRs per element when a scalar op
  touches them. Keeping the DW and PW loops as runtime loops (post_a probe:
  78 VGPR, 12.9 KB ISA) was slower than the fully unrolled broadcast-weight
  version (74 VGPR, 40.1 KB). The unrolled version also merges the scalar
  weight loads into `s_buffer_load_dwordx8` with constant offsets and removes
  all `s_bfe` weight extraction (`0` `s_bfe` vs `1062` in round 1).
- For `post_b`, a 4× unrolled `pk` loop (83 VGPR, 16.2 KB) beat the looped-`pk`
  variant (62 VGPR, 6.1 KB) by 8.4% locked and 18.6% boost in paired A/B, and
  the `t9` LDS staging (8.7 KB) beat direct prefetch by 8.4% locked / 18.6%
  boost. The 1-pixel-per-thread coalesced mapping was tested and rejected
  (see experiments below).

## Architecture

### `lite_postpass_a_fast.hlsl` (neural front-end)

- **128 threads (16×8)**, each thread owns **two horizontally adjacent low-res
  cells** packed into `float16_t2` (every neural MAC is one `v_pk_fma_f16`).
  A group covers 32×8 cells; dispatch `[30, 68, 1]` at 1080p.
- The two cells share the middle two DW columns, so each 3×3 row loads 4
  `uint4` columns (12 per thread instead of 18). Both the `u11[S2]` reads and
  the `u11[0]` writes are 32 B per lane, contiguous across lanes.
- **Duplicated-half (f16x2 broadcast) weights** in `t18_vega_fast.bin` at
  `W_DW_BC=83968`, `W_PW1_BC=93184`, `W_PW2_BC=95232`, `B_DW_BC=97280`,
  `B_PW1_BC=97344`, `B_PW2_BC=97472`. A duplicated dword feeds `v_pk_fma_f16`
  directly as a broadcast scalar (`op_sel_hi`), eliminating `s_bfe` weight
  extraction entirely.
- DW and PW loops are fully unrolled so the scalar weight loads use constant
  offsets and merge into `s_buffer_load_dwordx8`.
- **Half requant** (no quarter-rate `v_rndne_f32`, no scalarized clamp):
  `q = mad(acc, qscale, 1024h) - 1024h` then packed `min/max` against
  `[-128,127]` (or `[0,127]` for PW1 ReLU). The magic/limit constants are
  loaded from `C_CONSTS=97536` as runtime values so RGA emits packed
  `v_pk_min_f16`/`v_pk_max_f16` instead of scalar `v_med3_f16`.
- PW1+PW2 fused in 4 hidden chunks of 8; the residual add + requant packs
  `pv` to int8 (`pack_clamp_s8`) and stores `uint4` to `u11[0]` at
  `(iy+1)*LITE_STRIDE_16 + (ix+1)*16`.

### `lite_postpass_b_fast.hlsl` (CT2D + epilogue)

- **One low-res cell per thread**, 256 threads = 16×16 cells per group;
  dispatch `[60, 34, 1]` at 1080p. `pk` loop is unrolled 4× so the uniform CT
  weight loads use constant offsets and stay on the scalar
  `s_buffer_load_dwordx8` path.
- **CT2D** uses exact FP32 raw-int8 weights expanded at `W_CT_F32=81920`
  (layout `pk*512 + row*64 + in*4`, row 0..3 filter, 4..7 recurrent; raw int32
  biases at the original t18 offsets 27264/27280). `v_mac_f32` accumulation is
  exact integer arithmetic in FP32, then multiplied by `LOG2E/1024` once.
- **Coalesced `t9` staging:** `groupshared uint2 g_rep[32*34]` (8,704 B). The
  group's 32×32 output pixels are loaded coalesced (4 pixels/thread) and each
  thread reads its 2×2 reprojected values from LDS.
- **MuLaw LDS tile:** `groupshared uint2 g_tile[24*25]` (4,800 B) packed half4;
  total LDS 13,824 B.
- **Epilogue:** 9-tap Gaussian with hoisted `xd[3]`/`yd[3]` and `GAUSS_K`
  folded into the quadratic coefficients; `exp2` sigmoid/tanh; `RemoveMuLawLite`
  in FP32; `LITE_UP=1` and NativeAA (when the footprint exceeds 24×24) use the
  direct `r_input_color` fallback.

### t18 layout (`gen_t18_vega_fast.py`)

All new POST tables live in the previously unused `[81920, 98304)` gap; the
Winograd tables at `[98304, 131072)` used by the pass kernels are untouched:

- `81920` `post_ct_f32` (4×8×16 float32 raw int8, 2048 B)
- `83968` `post_dw_bc` (9×16×16 f16x2 broadcast, 9216 B)
- `93184` `post_pw1_bc` (16×32 f16x2 broadcast, 2048 B)
- `95232` `post_pw2_bc` (32×16 f16x2 broadcast, 2048 B)
- `97280`/`97344`/`97472` broadcast biases (16/32/16 f16x2)
- `97536` f16x2 constants (`-128`, `127`, `0`, `1024`)

Generate with:
`python gen_t18_vega_fast.py --in t18_lite_std.bin --out t18_vega_fast.bin`
(and `t18_lite_up.bin` for `LITE_UP=1`).

## Correctness

`post_bench --correctness-only`, `post_a` + `post_b` vs the exact FP32
`vega_gfx9` reference (1080p POST fixture, `u1` RGBA16F, `u2` R11G11B10F,
`u6` RGBA8):

| input | u2 PSNR (dB) | max abs err | non-finite |
|---|---:|---:|---:|
| real pass-3 scratch (`u11_after_pass3_full`) | 77.21 | 17 | 0 |
| synthetic seed-42 plane at S2 | 79.97 | 10 | 0 |
| all-`0x80` plane (int8 −128) | 81.84 | 9 | 0 |
| synthetic zero plane | 75.88 | 9 | 0 |
| real `u11_real_pre` | 76.79 | 25 | 0 |
| odd output height `1920×1055` (`height_lr=703`) | 77.21 | 17 | 0 |
| NativeAA 1.0× (`inv_scale=1`) | 78.07 | 12 | 0 |
| `LITE_UP=1` (LITE_UP t18) | 81.76 | 13 | 0 |

Compile matrix: `LITE_K ∈ {1,2,4}` × `LITE_UP ∈ {0,1}` ×
`FFX_MLSR_COLORSPACE ∈ {0,1,2,3}` — **48/48** compile (`post_a` and `post_b`)
with the pinned DXC (`cs_6_6`, `-O3 -enable-16bit-types`).

Dispatch dimensions `[X, Y, 1]`:

| `LITE_K` | output | `post_a` (32×8 cells/group) | `post_b` (16×16 cells/group) |
|---:|---|---|---|
| 1 | 1920×1080 | `[30, 68, 1]` | `[60, 34, 1]` |
| 2 | 3840×2160 | `[60, 135, 1]` | `[120, 68, 1]` |
| 4 | 7680×4320 | `[120, 270, 1]` | `[240, 135, 1]` |

## Experiments (locked, 1080p POST fixture)

`post_a` probes (single dispatch, locked):

| variant | VGPR | ISA (B) | time (µs) | note |
|---|---:|---:|---:|---|
| original split `post_a` (branchy loads, looped ky/kx, FP16 weights + `s_bfe`) | 84 | 29,484 | 4,994 | 546 legacy f16 in DW tap 2 |
| + broadcast weights, half requant, looped ky/kx | 84 | 16,496 | 4,302 | 0 `s_bfe`, 32 legacy residual |
| + runtime-loaded clamp constants (`v_pk_min/max_f16`) | 84 | 16,544 | 4,302 | clamps packed, VGPR 110→84 |
| + fully unrolled ky/kx (`a_bc4`) | 77 | 34,080 | 3,773 | 0 legacy in DW, 292 `dwordx8` |
| + unrolled PW chunk (`a_bc5`, final) | 74 | 40,112 | 3,625 | 4.4% faster than `a_bc4` (A/B) |
| looped ky/kx + opaque chunk bound (`a_bc3`) | 78 | 12,888 | ~4,300 | small ISA, slower |
| branchless masked S2 loads (`a_bc6`) | 83 | 33,748 | 3,753 | 3.6% slower than branchy bounds checks |
| DW+requant only (`a_bc4_dw`) | — | — | 2,759 | issue-bound (3376 `v_pk_fma_f16`) |
| PW+residual only (`a_bc4_pw`) | — | — | 1,357 | |

`post_b` probes (single dispatch, locked unless noted):

| variant | VGPR | LDS (B) | time (µs) | note |
|---|---:|---:|---:|---|
| 1 cell/thread, FP32 CT, no prefetch (`b_probe`) | 60 | 5,120 | 3,974–4,503 | stride-2 `t9` traffic |
| 1 output pixel/thread, per-lane CT weight loads (`b_px`) | 57 | 5,120 | 7,398 | divergent SRV loads become `tbuffer_load_format_xyzw` (~3.4 ms) |
| 1 output pixel/thread, CT weights staged in LDS (`b_px3`) | 51 | 7,168 | 5,437 | LDS weight reads bandwidth-bound (~1.6 ms) |
| 2 cells/thread, packed FP16 CT, LDS `t9` (`b_2cell`) | 85 | 13,824 | 3,812 | 128-thread groups + 13.8 KB LDS → 2 waves/SIMD |
| 1 cell/thread, unrolled pk, prefetched `t9` (`b_cell2`) | 83 | 5,120 | 3,348–3,858 | boost 2,875 |
| 1 cell/thread, looped pk, LDS `t9` (`b_cell3`) | 62 | 13,824 | 3,898–4,045 | |
| **1 cell/thread, unrolled pk, LDS `t9` (`b_cell4`, final)** | 83 | 13,824 | **3,351–3,558** | boost **2,423** (18.6% faster than `b_cell2`) |
| I/O isolation: writes only (`b_store`) | — | — | 2,023 | 33 MB `u1/u2/u6` |
| I/O isolation: + strided `t9` (`b_store9`) | — | — | 4,080 | 2× `t9` sector traffic |
| I/O isolation: + prefetched strided `t9` (`b_store9_pref`) | — | — | 2,881 | latency hidden, traffic still 2× |
| I/O isolation: + coalesced `t9` LDS (`b_store9_lds`) | — | — | ~2,435 | |
| `b_cell4` without CT | — | — | 2,240 | CT adds ~1.16 ms (512 FP32 MAC/cell) |
| `b_cell2` without CT | — | — | 3,278 | CT hidden under strided `t9` traffic |

Key findings: the single-pass round-1 kernel was memory/latency-bound and did
not scale with boost; splitting the neural front-end (compute-bound, scales
with clock) from CT2D+epilogue (I/O-bound, fixed memory clock) lets `post_a`
run at boost while `post_b` is dominated by the 50 MB `t9`+`u1/u2/u6` traffic.
The `t9` read is the one avoidable penalty: staging it through LDS in coalesced
32×32 tiles saves the doubled sector traffic and is the main boost-clock win.

## Files

- `lite_postpass_a_fast.hlsl` — POST pass A (neural front-end, writes int8 `pv`
  to `u11[0]`).
- `lite_postpass_b_fast.hlsl` — POST pass B (CT2D + LDS-staged `t9` + MuLaw
  tile + Gaussian epilogue).
- `lite_postpass_fast.hlsl` — round-1 single-pass packed-FP16 kernel (kept for
  reference/comparison).
- `gen_t18_vega_fast.py` — expands the 27,392 B Lite t18 into the 131,072 B
  `t18_vega_fast` layout (original bytes + FP16 tables + broadcast POST tables
  + FP32 CT + constants + Winograd tables).
- `tools.py` — DXC compile + GPU-lock-guarded `post_bench` runner (all paths
  passed via CLI).
