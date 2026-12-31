# Vega 8 (`gfx902`) packed-FP16 target — `vega-fast`

Packed-FP16 FSR 4.1.2 Lite kernels tuned for AMD Vega / GCN5 (no native DP4A,
slow FP32 fallback path on Windows D3D12). **Approximate** tier: numerically
similar to the exact reference (not byte-identical).

Declared via [`target.json`](target.json) and auto-discovered by
`provider/scripts/build_412_lite_dll.py`:

```powershell
python provider/scripts/build_412_lite_dll.py --target vega-fast --dll <4.1.2 Lite DLL> --ffx-sdk-root <SDK> --smoke
```

## What it does

- PRE: 5-tap Jimenez history + 3x3 depth dilation + packed-FP16 stem (weights
  staged in LDS so DXC emits `v_pk_fma_f16`).
- pass2/pass3a: full 64/64 hidden channels (`LITE_P2/P3_HIDDEN_G=8`) + runtime
  clamp (3 waves/SIMD).
- pass3b: FP16 CT2D, int8 skip hand-off.
- POST: split POST_A + POST_B (packed FP16 CT2D + exact 9->5 algebraic
  Gaussian, 4 waves/SIMD), POST_B tile edge taps matching the exact
  `(float)(uint)p` underflow.
- Optional temporal modes (env-gated, default off):
  - `FSR411_REUSE_MODE=3`: 50% checkerboard of 16x16 half-res cells refreshed
    per frame, the other half MV-warped from the previous frame (flat pacing,
    every frame ~10.4 ms at 1080p).
  - `FSR411_REUSE_MODE=3 FSR411_CHECKER_ADAPT=1 FSR411_CHECKER_FEATHER=2`:
    adds a 64x36 MV-magnitude fast-pan guard (falls back to the full chain on
    rapid pans/cuts) and a disocclusion-confidence weight in the warp.
  - `FSR411_REUSE_MODE=1`: whole-frame RGB warp on odd frames (fastest,
    lower quality).

## Measured on AMD Radeon Vega 8 (`gfx902`), 1280x720 -> 1920x1080

`ffx_oracle`, 4 warmup frames excluded, 5 alternating paired runs, p50 boosted
clock; quality = `verify_dll.py --tier approximate` against the exact
`fp32-exact` (alias `vega-opt`) reference.

| Mode | 1080p p50 | Legacy (14) | Dev (6) | Real HDR-FLIP (4) | Held-out (10) |
|---|---:|---:|---:|---:|---:|
| Default | 13.27 ms | 14/14 | 5/6 | 3/4 | 9/10 |
| `REUSE_MODE=3` | 10.35 ms | 7/14 | 0/6 | 0/4 | 0/10 |
| `REUSE_MODE=3` + `ADAPT=1` + `FEATHER=2` | 10.4 ms (13.4 ms fast pan) | 13/14 | 2/6 | 0/4 | 4/10 |

## RGA (gfx902) VGPR / SGPR / LDS

| kernel | VGPR | SGPR | LDS (B) |
|---|---:|---:|---:|
| PRE | 35 | 70 | 6,656 |
| pass1 | 49 | 86 | 8,192 |
| pass2 | 77 | 97 | 4,096 |
| pass3a | 77 | 97 | 4,096 |
| pass3b | 84 | 90 | 0 |
| POST_A | 74 | 94 | 0 |
| POST_B | 83 | 94 | 13,824 |
| checker warp | 55 | 58 | 0 |
| checker guard | 10 | 26 | 1,024 |

See [`docs/scorecards/VEGA_FAST_RESEARCH.md`](../../../../docs/scorecards/VEGA_FAST_RESEARCH.md) and
[`docs/scorecards/VEGA_FAST_V6_SCORECARD.md`](../../../../docs/scorecards/VEGA_FAST_V6_SCORECARD.md).
