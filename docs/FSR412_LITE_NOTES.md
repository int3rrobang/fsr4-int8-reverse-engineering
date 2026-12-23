# Clean-Room FSR 4.1.2 Lite (1080p Standard) Port

This directory adds an optional clean-room **FSR 4.1.2 Lite (1080p Standard)** provider build (`-DFSR411_LITE_1080=ON`) alongside the full 4.1.1 provider. All Lite neural passes are clean-room HLSL with **zero vendored AMD shader or weight bytes** — 100% of weights and biases for every neural pass are read dynamically from the user-supplied 27,392-byte `t21_lite_std` initializer carved at build time.

## Architecture (1080p Standard)

Compared to full FSR 4.1.1 (28 passes, ~50 MB scratch), FSR 4.1.2 Lite collapses the U-Net to **10 dispatches** (`25,027,392 B` scratch):

| Pass | HLSL | Shape / Role |
|---|---|---|
| `AE` | `bench/shaders/reimpl411/ae_ours.hlsl` | SPD AutoExposure (`compute` root) |
| `PASS_0` | `bench/shaders/reimpl411/pre_rev_411.hlsl` | Prepass + 16ch input stem (weights `t18[0..1087]`) |
| `PASS_1` | `bench/shaders/reimpl411/pass0_post.hlsl` | Prepass border clear (`960×540`) |
| `PASS_2` | `bench/shaders/reimpl412_lite/lite_pass1.hlsl` | ConvNeXtBlock (16ch DW 3×3 `>>7`, PW1 16→32 ReLU `>>8`, PW2 32→16 + int residual `>>7`) + 2×2 stride-2 downsample 16→32 (`>>7`) |
| `PASS_3` | `bench/shaders/reimpl412_lite/lite_pass1_post.hlsl` | Border clear (`480×270`, 32ch) |
| `PASS_4` | `bench/shaders/reimpl412_lite/lite_pass2.hlsl` | FasterNet bottleneck (16ch partial 3×3 `>>7`, PW1 32→64 ReLU `>>8`, PW2 64→32 + asymmetric skip `ch 0..15: (acc<<1)+(s8<<6)>>7`, `ch 16..31: acc+(s8<<6)>>7`) |
| `PASS_5` | `bench/shaders/reimpl412_lite/lite_pass2_post.hlsl` | Border clear (`480×270`, 32ch) |
| `PASS_6` | `bench/shaders/reimpl412_lite/lite_pass3.hlsl` | FasterNet decoder (partial 3×3 `>>7`, PW1 32→64 ReLU `>>8`, PW2 64→32 + int skip `acc+(s8<<8)>>8`) + 2×2 CT2D 32→16 + skip from `u11[0]` (`(s8<<7)+acc>>7`) |
| `PASS_7` | `bench/shaders/reimpl412_lite/lite_pass3_post.hlsl` | Border clear (`960×540`, 16ch) |
| `PASS_26` | `bench/shaders/reimpl412_lite/lite_postpass.hlsl` | ConvNeXtBlock (16ch DW `>>8`, PW1 `>>8`, PW2 + int residual `(s8<<5)+acc>>6`) + 2×2 CT2D (`1/1024`) + 4×4 preloaded MuLaw tile Gaussian/temporal blend + `FFX_MLSR_COLORSPACE` 0/1/2/3 |

All neural weights and biases live inside the 27,392 B `t21_lite_std` buffer (SHA-256 `4b9898da719dc2dca5dc45fd71dec5f80bdb9886a580fe3038af59efe637d55e`), zero-padded to 131,072 B and bound at `t18` (including `rootPost_` SRV range bumped `18 → 19`, backwards-compatible with 4.1.1).

## Building

```powershell
python bench/tools/build_412_lite_dll.py `
  --dll path/to/official_4.1.2_lite_amd_fidelityfx_upscaler_dx12.dll `
  --ffx-sdk-root path/to/FidelityFX-SDK_WithFSR4_int8 `
  --vega-fix `
  --build-dir bench/provider411/build_lite_1080 `
  --smoke
```

- `--vega-fix` compiles with `-DFSR4_VEGA_DOT4_DYN=1` (bit-exact workaround for the Windows D3D12 Vega `Dot4AddI8Packed` immediate-operand driver bug) and audits every dot4 DXBC (`unsafe_calls=0`).
- `--vega-fp16` is also wired as an experimental hook for future shader autoresearch (see [VEGA8_DOT4_NOTES.md](VEGA8_DOT4_NOTES.md)); it is not bit-exact and is much slower on Vega 8.

## Verification (AMD Radeon Vega 8 `gfx902`, correctness-only)

Compared against a Vega-safe DXIL-patched copy of official 4.1.2 Lite (`pass1_std`, `pass2_std`, `pass3_std`, `post_std_ae`, `post_std_no` all patched via `dot4_dyn_dxil` and verified `unsafe_calls=0`):

- **Quality (`1280×720 → 1920×1080`, 3 frames):** **100.000000% bit-exact** (0 mismatched bytes / 8,294,400 bytes per frame: `f0=20232ac92484c9f1`, `f1=30863a69c0ac47aa`, `f2=a1f8dc6f5026f34c`, `badexp=0`, `removed=0x0`).
- **Performance (`960×540 → 1920×1080`, 3 frames):** **100.000000% bit-exact** (`b1b83c15c1fbcaec`, `ed17e3bb0d46f556`, `edaf7c27894f7e92`).
- **AutoExposure ON (`create flags=0x20`, 3 frames):** **100.000000% bit-exact** (`b240c58ab4d4de8f`, `193e338fc76c3f53`, `22c9e696bc87207a`).
- **Balanced (`1129×635 → 1920×1080`):** 99.9926% exact pixels on `f0` (`154 / 2,073,600` single-ULP edge pixels, `mean |Δ| = 9e-8`).
- **Motion vectors (`mv = (1.5, -0.75)`):** 100.0000% exact on `f0`, 99.9941% exact on `f1` (`123 / 2,073,600` edge pixels, `mean |Δ| = 8.3e-7`).
- **Colourspaces (`NON_LINEAR`, `sRGB`, `PQ`):** all create and dispatch cleanly (`rc=0`, `badexp=0`, `removed=0x0`).
- **Smoke & 4.1.1 regression:** `ffx411_smoke` PASS on both Lite 1080p and Full 4.1.1 (`FSR411_LITE_1080=OFF`, unchanged Quality 1080p Vega 8 hashes `0734e40956cde754` / `f8710c55959e783e`).
- **Note on FP32 tie-breaking in `lite_postpass.hlsl`:** `lr_f` uses `precise float2 lr_base = (inv_scale * 0.5f - 0.5f) + jitter; precise float2 lr_f = lr_base + inv_scale * float2(tid);` to match the exact evaluation order of AMD's IR on half-integer `Round_ne` ties (e.g. `1280/1920` at `tid % 3 == 1`).
- **Timing:** Formal Vega 8 performance benchmarking is deferred until iGPU clock-locking (e.g. via `ryzenadj`) is set up; all runs above are correctness-only.
