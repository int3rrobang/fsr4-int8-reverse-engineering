# Ultra Performance kernels (`reimpl411_up/`, `FULL_K=1|2|4`)

Ultra Performance is the 3x preset. AMD doesn't just swap weights for it: the
preset selects its own initializer (`t18` `3c42fc6e…`, which differs from the
common `a54e552f…` in 96% of its bytes) **and** nine specialised shaders.
Those are FFX passes 2, 4, 6, 8, 10, 20, 22, 24 and 26, i.e. neural passes 1,
2, 3, 4, 5, 10, 11, 12 and POST. The other 18 dispatches are the same kernels
the other presets use, from `../reimpl411/`.

This directory holds one FULL_K-parameterized source for each of those nine
passes across all three output classes:

| `FULL_K` | Output class | File | Entry points | Pin key suffix |
|---|---|---|---|---|
| `1` | 1080 | `up_passNN.hlsl` | `reimpl_passK_up`, POST `fsr4_model_v07_fp8_no_scale_postpass_up` | (none) |
| `2` | 2160 | `up_passNN.hlsl` | `reimpl_passK_up_2160`, POST `…_postpass_up_2160` | `@2160` |
| `4` | 4320 | `up_passNN.hlsl` | `reimpl_passK_up_4320`, POST `…_postpass_up_4320` | `@4320` |

`NN` is the FFX pass number; `K = NN / 2` is the logical neural pass. Geometry
comes from `../reimpl411/full_layout.hlsli` via `-DFULL_K=1|2|4` and
`-I ../reimpl411`.

Class quirk preserved from the original per-class shaders: `up_pass08.hlsl`
and `up_pass10.hlsl` perform the stage-0 3x3 window bounds check only at
`FULL_K=1`; the 2160 and 4320 containers read all 9 taps unconditionally
(the plane padding makes every guarded thread's address in-plane). The
adjustment lives in `#if FULL_K == 1` blocks in those files.

## How they were derived and checked

Each kernel keeps the compute skeleton of the matching common kernel. Only
the Ultra Performance constants change: baked weight tables, `t18` offsets
and tail scales, taken from AMD's own UP shaders in the MIT-distributed 4.1.1
DLL (see `NOTICE.md`). The baked weight tables are class-invariant.

Each one was then run against AMD's Ultra Performance kernel on identical
inputs (same pre-state, same `3c42fc6e` weights, same constants), and the
whole working buffer was compared:

| Class | Result | Records |
|---|---|---|
| 1080 | 9/9 kernels, 0 differing bytes over 20,880,256 B. Running AMD's *common* kernels on the same inputs differs by ~3.9 M bytes, so the test does tell the two apart | `docs/evidence411/up/ultraperformance_1080_gatelift.json`, `ultraperformance_1080p_adjudication.json` |
| 2160 | 9/9, 0 / 83,232,256 B | `docs/evidence411/up/411_up2160_passNN_proof.json` |
| 4320 | 9/9, 0 / 332,352,256 B | `docs/evidence411/up/411_up4320_passNN_proof.json` |

The 2160 and 4320 inputs are synthetic. No captures exist at those sizes.

## Compile

All nine use `-T cs_6_6 -HV 2021 -O3 -enable-16bit-types -I ../reimpl411`
plus `-DFULL_K=<1|2|4>`. `../kernel_pins.json` holds the expected DXBC hash
for each class (`@2160` / `@4320` keys for the higher classes).
`provider/scripts/build_411_dll.py` compiles and checks them all.

```powershell
# 1080 class
dxc up_pass02.hlsl -T cs_6_6 -E reimpl_pass1_up -HV 2021 -O3 -enable-16bit-types -DFULL_K=1 -I ..\reimpl411 -Fo up_pass02.dxbc
# 2160 class
dxc up_pass02.hlsl -T cs_6_6 -E reimpl_pass1_up_2160 -HV 2021 -O3 -enable-16bit-types -DFULL_K=2 -I ..\reimpl411 -Fo up_pass02_2160.dxbc
# 4320 class
dxc up_pass02.hlsl -T cs_6_6 -E reimpl_pass1_up_4320 -HV 2021 -O3 -enable-16bit-types -DFULL_K=4 -I ..\reimpl411 -Fo up_pass02_4320.dxbc
```
