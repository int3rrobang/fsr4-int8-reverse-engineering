# Vega 8 (`gfx902`) turbo variant D2 — `vega-fast-turbo-d2`

`vega-fast-turbo` with 5-tap cross dilation (`DILATE_MODE=2`, no LDS depth
tile) + 1-tap bilinear history (`HISTORY_MODE=2`): 5-tap Jimenez CR + FP16 PRE
stem; `rdrop` 48/48 pass2/3a (-25% PW1+PW2); FP16 CT2D + 5-tap cross Gaussian +
packed FP16 polynomial sigmoid/tanh post_b (4 waves/SIMD, -72% `v_exp_f32`).

```powershell
python provider/scripts/build_412_lite_dll.py --target vega-fast-turbo-d2 --dll <4.1.2 Lite DLL> --ffx-sdk-root <SDK> --smoke
```

Experimental research variant from the Vega 8 packed-FP16 tracks (see
[`docs/VEGA_FAST_RESEARCH.md`](../../../../docs/VEGA_FAST_RESEARCH.md)); not a
bit-exact target. Use `vega-fast` for the recommended default.
