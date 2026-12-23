# `sdk_shim/` — public-SDK include complement

The clean-room FSR 4 kernels are compiled with DXC against AMD's MIT-licensed
[FidelityFX-SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK).
The public SDK hosts the FSR 3 upscaler sources and the shared `ffx_core` /
`spd` / `fsr1` GPU headers, but it does **not** ship the FSR 4 specific
headers that the generated FSR 4 shaders normally include. This directory
fills that gap with the smallest possible clean-room surface:

| File | Purpose |
|---|---|
| `ml2code_runtime/*.hlsli` | Clean-room tensor declarations and half/int8 pack helpers referenced by `provider/shaders/reimpl411/pre_rev_411*.hlsl` (the PRE pass only actually calls `Unpack2h`). |
| `fsr4/ffx_fsr4_upscale_resources.h` | Wrapper to the repo's own `reimpl411/ffx_fsr4_upscale_resources.h`. |
| `fsr4/ffx_fsr4_gpu_colorspace_common.h` | Wrapper to the repo's own `reimpl411/ffx_fsr4_gpu_colorspace_common.h`. |
| `rcas.hlsl` | AMD's MIT-licensed FSR 4 RCAS shader body (license header retained). |

`provider/scripts/build_412_lite_dll.py` appends `-I provider/shaders/sdk_shim`
**last**, so a full FSR 4 SDK checkout still takes precedence when present.
