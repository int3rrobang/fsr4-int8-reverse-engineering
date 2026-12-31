# `fp32-exact` (Vega / GCN5 / RDNA 1) Target Shaders

Canonical target name: **`fp32-exact`** (release default; compatibility aliases
`vega-opt` and `vega_gfx9`). Portable SM6.x **100% bit-exact** FSR 4.1.2 Lite
shaders using zero `dot4AddPacked` calls, for any GPU without native
`v_dot4_i32_i8` (DP4A): AMD Vega / GCN5 (Radeon Vega 8 `gfx902`, RX Vega 56/64
`gfx900`, Renoir/Cezanne `gfx90c`), RDNA 1, Polaris, or any GPU that wants the
bit-exact FP32 matmul path.

Declared via [`target.json`](target.json) and auto-discovered by
`provider/scripts/build_412_lite_dll.py`:

```powershell
python provider/scripts/build_412_lite_dll.py --target fp32-exact --dll <4.1.2 Lite DLL> --ffx-sdk-root <SDK> --smoke
# legacy alias still resolves to fp32-exact:
python provider/scripts/build_412_lite_dll.py --target vega-opt --dll <4.1.2 Lite DLL> --ffx-sdk-root <SDK> --smoke
```

## Why this target is separate from generic `reimpl412_lite/`

| GPU class | Best target | Why |
|---|---|---|
| NVIDIA Turing+/Ada, AMD RDNA2/3/4, Intel Arc | `--target generic` (`reimpl412_lite/`) | Native hardware `dot4add_i8packed` is ~4× faster than FP32 FMA; keeps compact 27 KB `t18`. |
| AMD Vega / GCN5 / RDNA 1 (legacy drop-in, original `t18`, non-release) | `--target vega-fix` (`reimpl412_lite/` + `FSR4_VEGA_DOT4_DYN`) | Works around the `amdxc64.dll` constant-`dot4` sign-extension bug while keeping the original 27 KB `t18`. Superseded by `fp32-exact`. |
| **AMD Vega / GCN5 / RDNA 1 / Polaris — fastest exact** | **`--target fp32-exact` (`targets/fp32_exact/`; aliases `vega-opt`, `vega_gfx9`)** | Replaces software-emulated `dot4` (~7.8× FADD on Vega) with full-rate FP32 `v_mad_f32` (~4.0× FADD) against host-expanded FP32 weights in `t18` (**~2.0× full-frame speedup**, **0 mismatched bytes**, immune to the `dot4` bug). |

## Why FP32 matmul is 100% bit-exact for INT8

Every `int8 × int8` product is bounded by `|a × b| ≤ 128 × 128 = 16,384`, and every
dot-product partial sum in FSR 4.1.2 Lite is bounded by `144 × 16,384 = 2,359,296 < 2^24`.
All partial sums are exact integers in IEEE-754 `float32`, so `mad(a, w, acc)` reproduces
the integer `dot4add_i8packed` accumulator bit-for-bit across the entire `[-128, 127]` domain
(including all-`0x80` extreme inputs).

## Unified 294,912 B (`288 KiB`) `t18` initializer layout (`"t18_layout": "vega_fp32"`)

| Byte range | Contents | Consumers |
|---|---|---|
| `[0, 27392)` | Original carved `t21_lite_std` / `t21_lite_up` verbatim | `pre_rev_411_vega.hlsl` (`0..1087`), `lite_postpass_vega.hlsl` int32 biases (`25344..27295`) |
| `[32768, 49152)` | Expanded FP32 `POST` weights (`DW` 32768, `PW1` 41984, `PW2` 44032, `CT2D` 46080) | `lite_postpass_vega.hlsl` |
| `[131072, 262144)` | Expanded FP32 `pass1..3` weights at `131072 + 4 * X` | `lite_pass{1,2,3}_vega.hlsl` |
| `[262144, 294912)` | Expanded FP32 `pass1..3` biases at `262144 + X` | `lite_pass{1,2,3}_vega.hlsl` |

## Measured Vega 8 (`gfx902`) architecture notes & compiler traps

Documented here (rather than in top-level `AGENTS.md`) so contributors extending this
target don't re-hit the same hardware quirks:

- **Vega `amdxc64.dll` `dot4` emulation:** `dot4add_i8packed` lowers to 4× quarter-rate `v_mul_i32_i24_sdwa` + adds (`~7.8× FADD`), and constant/folded operands trigger a zero-extension miscompile (`0x80 → +128`). Eliminating `dot4` via FP32 SRV weights fixes both speed and correctness at once.
- **`ByteAddressBuffer::Load<float16_t4>` is a 16× driver trap on Vega:** measured `58 ms` vs `3.6 ms` for raw `Load4` + bitcast/unpack. Never use typed `Load<float16_t4>` on `gfx902`.
- **Explicit `mad(a, w, acc)` vs `acc + a * w`:** `acc + a * w` compiled ~1.6× slower (`13.2 ms` vs `8.1 ms`) in `pass1..3`; keep explicit `mad()` in inner matmul loops.
- **Keep uniform `t18` weights in SRV, not LDS:** uniform `InitializerBuffer.Load4` hits Vega's free scalar unit (`s_buffer_load_dwordx4`) and hides completely behind VALU, whereas staging weights in `groupshared` vectors gets scalarized by DXC and competes with VALU/LDS bandwidth.
- **Wave64 threadgroup sizing:** `[numthreads(32, 2, 1)]` fills all 64 lanes on `480×270` (`[15, 135, 1]`, zero wasted lanes) and improves 2D L1 locality for the 3×3 stencil.
- **Never branch with `log()`/texture loads inside unrolled inner loops:** putting `if (useTile) { LDS } else { ApplyMuLawLite(r_input_color[...]) }` inside the 36-tap unrolled `POST` loop duplicated `ApplyMuLawLite` 36× and added `+2.7 ms` of VGPR pressure (`9.58 → 6.91 ms` once hoisted into `[branch] if (useTile) { [unroll] ... } else { [loop] ... }`).
- **Odd output heights (`1920×1055`):** `pre_rev_411_vega.hlsl` predicates `rw_reprojected_color` on `valid` (`dtid < dim`) and `ScratchBuffer` on `validQuad` (`quad origin < dim`) so all 16 stem channels are still written on partial bottom quad rows.

## Measured Vega 8 (`gfx902`) performance (100% bit-exact)

- **Standalone locked-clock (`SetStablePowerState(TRUE)`):**
  - `PRE`: `11.74 → 5.50 ms` (**2.13×**), 0 mismatches
  - `Neural pass1..3`: `22.22 → 14.19 ms` (**1.57×**), 0 mismatches
  - `POST`: `30.71 → 11.39 ms` (**2.70×**), 0 mismatches
  - **Total 1080p frame:** `64.70 → 31.11 ms` (**2.08×**)
- **Full compiled DLL (`oracle411`, boost):** `41.08 → 21.16 ms` (**1.94×**) at 1080p Quality; `26.82 → 10.01 ms` (**2.68×**) at 720p Quality.
- **Live Sponza (`FidelityFX_FSR.exe`, FG off):** `121.14 → 99.65 ms` (`+21.4%` FPS) at 1080p Quality; `93.97 → 76.98 ms` (`+22.1%` FPS) at 720p Quality (`q_corr = 1.000`, `q_resid = 0.0%`, `badexp = 0`).

## Opt-in `fast_grid` (0.5x strided neural grid)

`fp32-exact` also compiles the opt-in 0.5x neural grid (`FSR411_NEURAL_GRID=ON`,
selected at runtime via the `fast_grid` preset / `neural_grid=1` /
`FSR411_NEURAL_GRID=1`, default off):

- `pre_grid05_vega.hlsl` — Vega-optimized full-res PRE history / dilation +
  0.5x strided FP32 stem (same raw stem weights + FP32 biases as
  `pre_rev_411_vega.hlsl`, history read back `*2` from the R10G10B10A2 grid
  history, recurrent from the half-res rec grid).
- `lite_postpass_a_grid_vega.hlsl` — FP32 expanded-weight DW / PW1 / PW2 /
  residual / CT2D at the 0.5x grid, writing the RGBA8 steer + rec grids.
- Shared `provider/shaders/reimpl412_lite/lite_postpass_b_grid.hlsl` — full-res
  bilinear steer composite, colorspaces 0-3, ghost-guard / lap5 variants.

Default `neural_grid=0` stays 100% bit-exact; `fast_grid` is an approximate mode.
