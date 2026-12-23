# Ultra Performance kernels (`reimpl411_up/`, `reimpl2160_up/`, `reimpl4320_up/`)

Ultra Performance is the 3x preset. AMD doesn't just swap weights for it: the
preset selects its own initializer (`t18` `3c42fc6e…`, which differs from the
common `a54e552f…` in 96% of its bytes) **and** nine specialised shaders.
Those are FFX passes 2, 4, 6, 8, 10, 20, 22, 24 and 26, i.e. neural passes 1,
2, 3, 4, 5, 10, 11, 12 and POST. The other 18 dispatches are the same kernels
the other presets use, from `../reimpl411/`, `../reimpl2160/` and
`../reimpl4320/`.

These three directories hold our reimplementations of those nine passes for
each output class:

| Directory | Output class | Files | Entry points |
|---|---|---|---|
| `reimpl411_up/` | 1080 | `up_passNN.hlsl` | `reimpl_passK_up`, POST `fsr4_model_v07_fp8_no_scale_postpass_up` |
| `reimpl2160_up/` | 2160 | `up2160_passNN.hlsl` | `reimpl_passK_up_2160`, POST `…_postpass_up_2160` |
| `reimpl4320_up/` | 4320 | `up4320_passNN.hlsl` | `reimpl_passK_up_4320`, POST `…_postpass_up_4320` |

`NN` is the FFX pass number; `K = NN / 2` is the logical neural pass.

## How they were derived and checked

Each kernel keeps the compute skeleton of the matching common kernel. Only
the Ultra Performance constants change: baked weight tables, `t18` offsets
and tail scales, taken from AMD's own UP shaders in the MIT-distributed 4.1.1
DLL (see `NOTICE.md`).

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

All nine use `-T cs_6_6 -HV 2021 -O3 -enable-16bit-types -I ../reimpl411`.
`../kernel_pins.json` holds the expected DXBC hash for each.
`provider/scripts/build_411_dll.py` compiles and checks them all.

```powershell
dxc up_pass02.hlsl -T cs_6_6 -E reimpl_pass1_up -HV 2021 -O3 -enable-16bit-types -I ..\reimpl411 -Fo up_pass02.dxbc
```
