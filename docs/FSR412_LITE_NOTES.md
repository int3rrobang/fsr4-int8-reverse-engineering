# Clean-Room FSR 4.1.2 Lite (All Lanes: 1080p / 2160p / 4320p × Standard / UP / DRS)

This directory adds an optional clean-room **FSR 4.1.2 Lite** multi-lane provider build (`-DFSR411_LITE_1080=ON`, enabling all 9 pass tables: `1080p / 2160p / 4320p` × `Standard / Ultra Performance / DRS`, plus colourspaces 0–3 and RCAS AE/no-AE) alongside the full 4.1.1 provider. All Lite neural passes are clean-room HLSL with **zero vendored AMD shader or weight bytes** — 100% of weights and biases for every neural pass are read dynamically from the user-supplied 27,392-byte `t21_lite_std` and `t21_lite_up` initializers carved at build time.

## Architecture (1080p / 2160p / 4320p × Standard / UP / DRS)

Compared to full FSR 4.1.1 (28 passes), FSR 4.1.2 Lite collapses the U-Net to **10 dispatches** across 3 resolution classes (`k = 1, 2, 4` via `-DLITE_K=1|2|4` and `-DLITE_UP=0|1`):

| Class | `k` | Work `(W×H)` | Half `(W/2×H/2)` | `STRIDE_16` | `STRIDE_16H` | `OFF_S1` | `OFF_S2` | `OFF_S3` | Total Scratch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1080p** | 1 | `960×540` | `480×270` | `15392` | `7712` | `8,342,464` | `16,684,928` | `18,782,592` | `25,027,392 B` |
| **2160p** | 2 | `1920×1080` | `960×540` | `30752` | `15392` | `33,273,664` | `66,547,328` | `74,889,792` | `99,820,992 B` |
| **4320p** | 4 | `3840×2160` | `1920×1080` | `61472` | `30752` | `132,902,464` | `265,804,928` | `299,078,592` | `398,707,392 B` |

| Pass | HLSL | Shape / Role |
|---|---|---|
| `AE` | `provider/shaders/candidates/ae_411_ours/ae_ours.hlsl` | SPD AutoExposure (`compute` root) |
| `PASS_0` | `reimpl{411,2160,4320}/pre_rev_411*.hlsl` | Prepass + 16ch input stem (weights `t18[0..1087]`) |
| `PASS_1` | `provider/shaders/reimpl412_lite/lite_pass0_post.hlsl` | Prepass border clear (`960k×540k`, parameterized by `LITE_K`, incl. corner cell `(y+1, x+1)`) |
| `PASS_2` | `provider/shaders/reimpl412_lite/lite_pass1.hlsl` | ConvNeXtBlock (16ch DW 3×3 Std `>>7` / UP `>>8`, PW1 16→32 ReLU Std `>>9` / UP `>>8`, PW2 32→16 + int residual `>>6`, AoS `uint4` LDS) + 2×2 stride-2 downsample 16→32 (Std `>>7` / UP `>>8`) |
| `PASS_3` | `provider/shaders/reimpl412_lite/lite_pass1_post.hlsl` | Border clear (`480k×270k`, split 16ch+16ch planes) |
| `PASS_4` | `provider/shaders/reimpl412_lite/lite_pass2.hlsl` | FasterNet bottleneck (`[numthreads(32,2,1)]` zero idle tail lanes; 16ch partial 3×3 `>>8`, PW1 32→64 ReLU `>>8`, PW2 64→32 + asymmetric skip `ch 0..15: (acc<<1)+(s8<<6)>>7`, `ch 16..31: acc+(s8<<6)>>7`) |
| `PASS_5` | `provider/shaders/reimpl412_lite/lite_pass2_post.hlsl` | Border clear (`480k×270k`, split 16ch+16ch planes) |
| `PASS_6` | `provider/shaders/reimpl412_lite/lite_pass3.hlsl` | FasterNet decoder (`[numthreads(32,2,1)]`; partial 3×3 Std `>>8` / UP `>>9`, PW1 32→64 ReLU `>>7`, PW2 64→32 + int skip Std `>>6` / UP `>>7`) + 2×2 CT2D 32→16 + skip from `u11[OFF_S1]` (Std `(s8<<8)+acc>>8` / UP `(s8<<7)+acc>>8`) |
| `PASS_7` | `provider/shaders/reimpl412_lite/lite_pass3_post.hlsl` | Border clear (`960k×540k`, 16ch) |
| `PASS_26` | `provider/shaders/reimpl412_lite/lite_postpass.hlsl` | Standard (`LITE_UP=0`): DW `>>8`, PW1 `>>8`, PW2 int residual `(s8<<5)+acc>>6`, cooperative 24×25 LDS MuLaw tile with `[branch]` NativeAA fallback. UP (`LITE_UP=1`): DW `>>7`, PW1 `>>8`, PW2 float residual `round((b4+a)*8.0f)`, direct 3×3 MuLaw fetch. Both: CT2D `1/1024`, `FFX_MLSR_COLORSPACE` 0/1/2/3 |

All neural weights and biases live inside two 27,392 B initializers carved by SHA-256 and zero-padded to 131,072 B at `t18` (with `rootPost_` SRV range `18 → 19`, backwards-compatible with 4.1.1):
- `t21_lite_std` (`0xc04a00`, SHA-256 `4b9898da719dc2dca5dc45fd71dec5f80bdb9886a580fe3038af59efe637d55e`) — Standard & DRS lanes
- `t21_lite_up` (`0xc24a00`, SHA-256 `4c57292d9963e82dec86134060eef0c2b66214cd1a31a9e9bc73739b5fe2d1d7`) — Ultra Performance lanes (`!drs && maxUpscale / maxRender >= 2.95`)

## Building & Targets

```powershell
# 1. Hardware-DP4A GPUs (NVIDIA Turing+/Ada, AMD RDNA2/3/4, Intel Arc):
python provider/scripts/build_412_lite_dll.py `
  --target generic `
  --dll path/to/official_4.1.2_lite_amd_fidelityfx_upscaler_dx12.dll `
  --ffx-sdk-root path/to/FidelityFX-SDK_WithFSR4_int8 `
  --smoke

# 2. Portable SM6.x FP32 matmul (100% bit-exact, zero dot4; aliases vega-opt / vega_gfx9):
python provider/scripts/build_412_lite_dll.py `
  --target fp32-exact `
  --dll path/to/official_4.1.2_lite_amd_fidelityfx_upscaler_dx12.dll `
  --ffx-sdk-root path/to/FidelityFX-SDK_WithFSR4_int8 `
  --smoke

# 3. Legacy AMD Vega / RDNA1 drop-in fallback (keeps original 27 KB t18 layout; non-release):
python provider/scripts/build_412_lite_dll.py `
  --target vega-fix `
  --dll path/to/official_4.1.2_lite_amd_fidelityfx_upscaler_dx12.dll `
  --ffx-sdk-root path/to/FidelityFX-SDK_WithFSR4_int8 `
  --smoke
```

- `--target generic` compiles `provider/shaders/reimpl412_lite/` with native `dot4add_i8packed`, including all hardware-agnostic structural wins (`[numthreads(32,2,1)]`, cooperative LDS MuLaw tile in `POST`, AoS `uint4` LDS in `pass1`, dynamic sub-class dispatch).
- `--target fp32-exact` (aliases `--target vega-opt`, `--target vega_gfx9`; release default) compiles [`provider/shaders/targets/fp32_exact/`](../provider/shaders/targets/fp32_exact/README.md) with `-DFSR411_VEGA_OPT=ON` and expands `t18` to 294,912 B (288 KiB) with FP32 weights/biases for `pass1..3` and `POST` (zero `dot4add_i8packed`, 100% bit-exact across the full int8 domain since every partial sum is `< 2^24`).
- `--target vega-fix` (legacy alias `--vega-fix`) compiles `reimpl412_lite/` with `-DFSR4_VEGA_DOT4_DYN=1` and audits every dot4 DXBC (`unsafe_calls=0`).
- `--target vega-fp16` (legacy alias `--vega-fp16`) is kept as an experimental hook (see [VEGA8_DOT4_NOTES.md](VEGA8_DOT4_NOTES.md)).
- Opt-in checkerboard (`reuse_mode=3` / `adaptive_checkerboard`, default off) compiles tile-mapped mode-3 blobs for `generic` (std int8 t18), `fp32-exact` (vega_fp32 t18, `targets/fp32_exact`), and `vega-fast` (packed-FP16 t18). The inactive tiles are filled by the shared t18-independent checker warp; `vega-fix`, `vega-fp16`, and Full 4.1.1 builds clamp mode 3 to the untouched full chain.
- Opt-in 0.5× strided neural grid (`fast_grid` / `neural_grid=1` / `FSR411_NEURAL_GRID=1`, default off) is compiled for `generic`, `fp32-exact`, and `vega-fast` (CMake option `FSR411_NEURAL_GRID=ON`, auto-enabled by `build_412_lite_dll.py` for those three targets). On `generic` it stays on the standard 27,392-byte `t18` layout (`t18_layout = "std"`, zero retraining) and uses three DP4A grid shaders in `reimpl412_lite/`: `pre_grid05.hlsl` (full-res history/dilation + 0.5× strided FP16 stem), `lite_postpass_a_grid.hlsl` (DW/PW1/PW2/residual/CT2D at 0.5× → RGBA8 steer + rec grids), and `lite_postpass_b_grid.hlsl` (full-res bilinear steer, 5-tap cross directional Gaussian, history resample/blend, colorspaces 0–3 and RCAS handoff). On `fp32-exact` the same grid mode uses `targets/fp32_exact/pre_grid05_vega.hlsl` (Vega-optimized full-res PRE + 0.5× strided FP32 stem) and `targets/fp32_exact/lite_postpass_a_grid_vega.hlsl` (FP32 expanded-weight DW/PW1/PW2/CT2D at 0.5×), sharing `reimpl412_lite/lite_postpass_b_grid.hlsl`; default `fp32-exact` (`neural_grid=0`) stays 100% bit-exact. It is an **approximate** mode: `hist_filter=1` (lap5 sharp history) is the default with `neural_grid=1`; `ghost_guard` stays **default OFF (`0`)** everywhere (purely opt-in; live testing showed it worsens temporal stability).

## Verification (AMD Radeon Vega 8 `gfx902`, correctness-only)

Compared against a complete Vega-safe DXIL-patched copy of official 4.1.2 Lite (all 174 unique `dot4AddPacked` DXBC containers across `.rdata` + `.fsr4` patched via `dot4_dyn_dxil` and verified `unsafe_calls=0`):

- **Quality 1080p (`1280×720 → 1920×1080`, 3 frames):** **100.000000% bit-exact** (`0 / 8,294,400` mismatched bytes/frame, `PSNR = ∞`, `badexp = 0`, `removed = 0x0`).
- **Performance 1080p (`960×540 → 1920×1080`, 3 frames):** **100.000000% bit-exact**.
- **AutoExposure ON (`create flags=0x20`, 3 frames):** **100.000000% bit-exact**.
- **Ultra Performance 1080p (`640×360 → 1920×1080`, 2 frames):** **100.000000% bit-exact** (`0 / 2,073,600` mismatched pixels on both `f0` and `f1`, `PSNR = ∞`, `badexp = 0`).
- **Ultra Performance 2160p (`853×480 → 2560×1440`, 2 frames):** **99.999186% exact** on `f0` (`30 / 3,686,400` FP32 edge-tie px, `PSNR = 90.79 dB`), **99.998264%** on `f1` (`64` px, `PSNR = 81.02 dB`).
- **Standard 2160p (`1706×960 → 2560×1440`, 2 frames):** **99.998752% exact** on `f0` (`46 / 3,686,400` px, `PSNR = 78.10 dB`), **99.997342%** on `f1` (`98` px, `PSNR = 78.14 dB`).
- **DRS 1080p (`1280×720 → 1129×635 → 960×540`):** `f0` **100.000000% bit-exact**, `f1` **99.996335%** (`76` px, `PSNR = 94.58 dB`), `f2` **99.961950%** (`789` px, `PSNR = 69.09 dB`).
- **Balanced (`1129×635 → 1920×1080`):** **99.992573%** on `f0` (`154` single-ULP edge px, `PSNR = 92.76 dB`), **99.926167%** on `f1` (`PSNR = 75.27 dB`).
- **Motion vectors (`mv = (1.5, -0.75)`):** **100.000000% bit-exact** on `f0`, **99.994068%** on `f1` (`123` edge px, `PSNR = 69.30 dB`).
- **Live in-game sample (`FidelityFX_FSR.exe`, Sponza, `1280×703 → 1920×1055`, deterministic frames `120..160`):** Clean render, `badexp = 0`, `mean_lum = 0.08316`, `d_temp = 0.0148` (vs Full 4.1.1 `--vega-fix`: `scale = 1.0051`, `resid = 0.52%`, `q_corr = 0.999995`, `PSNR = 35.47 dB`); DRS alternating (`1.5× ↔ 2.0×`) also clean (`badexp = 0`, `d_temp = 0.0157`).
- **Colourspaces (`NON_LINEAR`, `sRGB`, `PQ`):** all 27 PRE/POST colour variants compiled and verified (`rc=0`, `badexp=0`, `removed=0x0`).
- **Smoke & 4.1.1 regression:** `ffx411_smoke` PASS on both Lite and Full 4.1.1 (`FSR411_LITE_1080=OFF`).
- **Note on FP32 tie-breaking in `lite_postpass.hlsl`:** `lr_f` uses `precise float2 lr_base = (inv_scale * 0.5f - 0.5f) + jitter; precise float2 lr_f = lr_base + inv_scale * float2(tid);` to match the exact evaluation order of AMD's IR on half-integer `Round_ne` ties (e.g. `1280/1920` at `tid % 3 == 1`).
- **Timing (AMD Radeon Vega 8 `gfx902`):**
  - **Standalone locked-clock (`SetStablePowerState(TRUE)`) autoresearch gains (`1080p`):** `PRE` `11.74 → 5.50 ms` (**2.13×**), `pass1..3` `22.22 → 14.19 ms` (**1.57×**), `POST` `30.71 → 11.39 ms` (**2.70×**) → **`64.70 → 31.11 ms` (`2.08×`)**, 0 mismatched bytes.
  - **Full 9-pass compiled DLL timestamps (`oracle411`, boost, `f2`):**
    - `1080p` Quality (`1280×720 → 1920×1080`): `41.08 ms` (baseline) → **`30.24 ms`** (`--target vega-fix` with folded DP4A wins, **1.36×**) → **`21.16 ms`** (`--target vega-opt`, **1.94×**), 100% bit-exact (`20232ac92484c9f1` / `30863a69c0ac47aa`).
    - `720p` Quality (`853×480 → 1280×720`, with dynamic sub-class dispatch): `26.82 ms` (baseline) → **`14.53 ms`** (`--target vega-fix`, **1.85×**) → **`10.01 ms`** (`--target vega-opt`, **2.68×**).
  - **Live in-game Sponza (`FidelityFX_FSR.exe`, FG off, boost, settled frames `60..120`):**
    - `1080p` Quality (`1280×703 → 1920×1055`): `121.14 ms` (`8.26 FPS`) → `111.31 ms` (`8.98 FPS`, `vega-fix`) → **`99.65 ms` (`10.03 FPS`, `-21.5 ms` / `+21.4%` total FPS, `vega-opt`)**, `q_corr = 1.000`, `q_resid = 0.0%`, `badexp = 0`.
    - `720p` Quality (`853×480 → 1280×720`): `93.97 ms` (`10.64 FPS`) → `81.85 ms` (`12.22 FPS`, `vega-fix`) → **`76.98 ms` (`12.99 FPS`, `-17.0 ms` / `+22.1%` total FPS, `vega-opt`)**, `q_corr = 1.000`, `q_resid = 0.0%`, `badexp = 0`.
    - `720p` Performance (`640×360 → 1280×720`, `vega-opt`): **`75.00 ms` (`13.33 FPS`)**, `badexp = 0`.
