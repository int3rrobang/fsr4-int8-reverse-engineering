# Vega 8 (`gfx902`) visually-similar turbo target — `vega-fast-turbo`

Approximate, visually-similar variant of [`vega-fast`](../vega_fast/README.md)
tuned for speed: 5-tap Jimenez CR + 5-tap cross depth dilation + 1-tap bilinear
history (`HISTORY_MODE=2`) + FP16 PRE stem; `rdrop` 48/48 pass2/3a (-25%
PW1+PW2); FP16 CT2D + 5-tap cross Gaussian + packed FP16 polynomial
sigmoid/tanh post_b (4 waves/SIMD, -72% `v_exp_f32`).

```powershell
python provider/scripts/build_412_lite_dll.py --target vega-fast-turbo --dll <4.1.2 Lite DLL> --ffx-sdk-root <SDK> --smoke
```

Experimental research variant from the Vega 8 packed-FP16 tracks (see
[`docs/VEGA_FAST_RESEARCH.md`](../../../../docs/VEGA_FAST_RESEARCH.md)); not a
bit-exact target. Quality is expected to be lower than `vega-fast` (1-tap
history + reduced hidden width); use `vega-fast` for the recommended default.
