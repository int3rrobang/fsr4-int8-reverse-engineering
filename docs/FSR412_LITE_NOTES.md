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
| `AE` | `bench/shaders/reimpl411/ae_ours.hlsl` | SPD AutoExposure (`compute` root) |
| `PASS_0` | `reimpl{411,2160,4320}/pre_rev_411*.hlsl` | Prepass + 16ch input stem (weights `t18[0..1087]`) |
| `PASS_1` | `reimpl{411,2160,4320}/pass0_post*.hlsl` | Prepass border clear (`960k×540k`) |
| `PASS_2` | `bench/shaders/reimpl412_lite/lite_pass1.hlsl` | ConvNeXtBlock (16ch DW 3×3 `>>7`, PW1 16→32 ReLU `>>8`, PW2 32→16 + int residual `>>7`) + 2×2 stride-2 downsample 16→32 (`>>7`) |
| `PASS_3` | `bench/shaders/reimpl412_lite/lite_pass1_post.hlsl` | Border clear (`480k×270k`, split 16ch+16ch planes) |
| `PASS_4` | `bench/shaders/reimpl412_lite/lite_pass2.hlsl` | FasterNet bottleneck (16ch partial 3×3 `>>7`, PW1 32→64 ReLU `>>8`, PW2 64→32 + asymmetric skip `ch 0..15: (acc<<1)+(s8<<6)>>7`, `ch 16..31: acc+(s8<<6)>>7`) |
| `PASS_5` | `bench/shaders/reimpl412_lite/lite_pass2_post.hlsl` | Border clear (`480k×270k`, split 16ch+16ch planes) |
| `PASS_6` | `bench/shaders/reimpl412_lite/lite_pass3.hlsl` | FasterNet decoder (partial 3×3 `>>7`, PW1 32→64 ReLU `>>8`, PW2 64→32 + int skip `acc+(s8<<8)>>8`) + 2×2 CT2D 32→16 + skip from `u11[OFF_S1]` (`(s8<<7)+acc>>7`) |
| `PASS_7` | `bench/shaders/reimpl412_lite/lite_pass3_post.hlsl` | Border clear (`960k×540k`, 16ch) |
| `PASS_26` | `bench/shaders/reimpl412_lite/lite_postpass.hlsl` | Standard (`LITE_UP=0`): DW `>>8`, PW1 `>>8`, PW2 int residual `(s8<<5)+acc>>6`, 4×4 preloaded MuLaw tile. UP (`LITE_UP=1`): DW `>>7`, PW1 `>>8`, PW2 float residual `round((b4+a)*8.0f)`, direct 3×3 MuLaw fetch. Both: CT2D `1/1024`, `FFX_MLSR_COLORSPACE` 0/1/2/3 |

All neural weights and biases live inside two 27,392 B initializers carved by SHA-256 and zero-padded to 131,072 B at `t18` (with `rootPost_` SRV range `18 → 19`, backwards-compatible with 4.1.1):
- `t21_lite_std` (`0xc04a00`, SHA-256 `4b9898da719dc2dca5dc45fd71dec5f80bdb9886a580fe3038af59efe637d55e`) — Standard & DRS lanes
- `t21_lite_up` (`0xc24a00`, SHA-256 `4c57292d9963e82dec86134060eef0c2b66214cd1a31a9e9bc73739b5fe2d1d7`) — Ultra Performance lanes (`!drs && maxUpscale / maxRender >= 2.95`)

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
- **DRS 1080p (`1280×720 → 1129×635 → 960×540`):** `f0` **100% bit-exact** (`20232ac92484c9f1`), `f1`/`f2` `nz` match oracle to 6 decimals (`0.627280` / `0.627260`, `badexp=0`, `removed=0x0`).
- **2160p Standard (`1706×960 → 2560×1440`), DRS 2160p, UP-1080 (`640×360 → 1920×1080`), UP-2160 (`853×480 → 2560×1440`), plus 2160p sRGB & UP-1080 PQ:** all create and dispatch cleanly on live Vega 8 (`rc=0`, `badexp=0`, `removed=0x0`, `nz=0.626..0.628`; 4320p Standard/UP/DRS tables compiled and audited `unsafe_calls=0`).
- **Colourspaces (`NON_LINEAR`, `sRGB`, `PQ`):** all 27 PRE/POST colour variants compiled and verified (`rc=0`, `badexp=0`, `removed=0x0`).
- **Smoke & 4.1.1 regression:** `ffx411_smoke` PASS on both Lite 1080p and Full 4.1.1 (`FSR411_LITE_1080=OFF`, unchanged Quality 1080p Vega 8 hashes `0734e40956cde754` / `f8710c55959e783e`).
- **Note on FP32 tie-breaking in `lite_postpass.hlsl`:** `lr_f` uses `precise float2 lr_base = (inv_scale * 0.5f - 0.5f) + jitter; precise float2 lr_f = lr_base + inv_scale * float2(tid);` to match the exact evaluation order of AMD's IR on half-integer `Round_ne` ties (e.g. `1280/1920` at `tid % 3 == 1`).
- **Timing:** Formal Vega 8 performance benchmarking is deferred until iGPU clock-locking (e.g. via `ryzenadj`) is set up; all runs above are correctness-only.
