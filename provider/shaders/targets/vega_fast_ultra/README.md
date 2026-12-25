# Vega 8 (`gfx902`) extreme max-speed target — `vega-fast-ultra`

Maximum-speed approximate variant of [`vega-fast`](../vega_fast/README.md):
bilinear history + no depth dilation + FP16 PRE stem; `rdrop` 48/48 pass2/3a;
FP16 CT2D + 5-tap cross Gaussian + packed FP16 polynomial sigmoid/tanh post_b.

```powershell
python provider/scripts/build_412_lite_dll.py --target vega-fast-ultra --dll <4.1.2 Lite DLL> --ffx-sdk-root <SDK> --smoke
```

Experimental research variant from the Vega 8 packed-FP16 tracks (see
[`docs/VEGA_FAST_RESEARCH.md`](../../../../docs/VEGA_FAST_RESEARCH.md)); not a
bit-exact target. Quality is expected to be lower than `vega-fast` (no depth
dilation, bilinear history); use `vega-fast` for the recommended default.
