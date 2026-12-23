# FSR 4.1.1 reimplementation kernels (1080 path)

## What this is

This directory holds the HLSL compute kernels that reproduce the FSR 4.1.1
INT8 upscaler at a 1080p-class internal resolution. The upscaler runs as a
chain of 28 dispatches: one auto-exposure kernel, one input-prep pass
(PRE), twelve neural passes, thirteen small epilogue kernels, and one
output-resolve pass (POST). Each kernel was checked against a trusted
reference ("oracle") output recorded from a private capture. The per-kernel
records live in `docs/evidence411/`.

The auto-exposure kernel (`ae_ours.hlsl`) is not in this directory. It lives
in `../candidates/ae_411_ours/`. The 27 kernels here are PRE, the 13
epilogues, the 12 neural passes, and POST.

Terms used below:

- **DXBC / DXIL**: DXBC is the compiled D3D12 shader container; DXIL is the
  intermediate representation inside it.
- **DP4A**: a 4-way int8 dot-product instruction. The neural passes use it
  for their INT8 math.
- **Oracle**: a trusted reference output that a kernel must match.
- **Epilogue**: a small kernel that runs after each neural pass to move or
  zero-fill data in the scratch arena.
- **Provider**: the FSR DLL that a game loads at run time.

## Status

| Class | Meaning in this repo |
|---|---|
| EXACT_411 | Output matches the oracle for the recorded dispatch. |

Pass 12 (`pass12_post`, logical PASS_25) is a qualified EXACT_411. Its
output is byte-identical to the captured after-state, with zero reference
mismatches. The input buffers were not captured, so this is an
output-equivalence result, not a replay from the kernel's own captured
pre-state. The record is `docs/evidence411/411_epilogues_6to12_our_reimpl.json`.

## Files

| File | Dispatch | What it does | Inputs | Needs private data or hardware? |
|---|---|---|---|---|
| `pre_rev_411.hlsl` | PRE, `[120,68,1]` | Input prep before the neural chain | Scratch arena, t18 initializer, constants | Yes: a capture to run it. Needs your own `ml2code_runtime` headers. |
| `pass0_post.hlsl` ... `pass12_post.hlsl` | Epilogues, `[94,1,1]` / `[47,1,1]` / `[24,1,1]` | Post-pass move or zero-fill after logical passes 0-12 | Scratch arena | Yes: a capture to validate. |
| `reimpl_pass1.hlsl` ... `reimpl_pass12.hlsl` | Neural, `[15,540,1]` / `[8,270,1]` / `[4,135,1]` | The twelve neural passes (ConvNextBlock, DownscaleStridedConv, FasterNetBlock families) | Scratch arena (u11), t18 weights, constants (b0) | Yes: a capture to validate. |
| `post_rev_411.hlsl` | POST, `[60,34,1]` | Output resolve to the final frame | Scratch arena, constants | Yes: a capture to validate. Needs your own `ml2code_runtime` headers. |
| `post_rev_411_tables.hlsli` | (include) | Lookup tables used by POST | | No |
| `mlsr_optimized_includes.hlsli` | (include) | Shared constants and helpers | | No |
| `ffx_fsr4_gpu_colorspace_common.h` | (include) | Colorspace helpers | | No |
| `ffx_fsr4_upscale_resources.h` | (include) | Resource binding helpers | | No |
| `manifest_411_quality_p4.json` | (data) | Dispatch table: 28 entries, roots, geometry, evidence links | | No |

Evidence records for each kernel are under `docs/evidence411/`:

| Kernel | Record |
|---|---|
| PRE | `411_pre_cleanroom.json` |
| Neural pass N (1-12) | `411_<id>_passN_our_reimpl.json` (ids 5096, 5099 ... 5129) |
| Epilogues | `411_epilogues_our_reimpl.json`, `411_epilogues_6to12_our_reimpl.json` |
| POST | `411_post_cleanroom.json` |
| AE | `candidates/ae_411_ours`, record `411_ae_ours_reimpl.json` |

## Entry points and compile flags

Every kernel is built with `-HV 2021 -O3`. Whether `-enable-16bit-types` is
also passed **differs per kernel, and it matters**: with it, `half` is a real
16-bit type; without it, `half` silently becomes 32-bit float and the
generated code changes. Each kernel uses the setting it was proven exact
with. `../kernel_pins.json` records that setting (`enable_16bit_types`) and the
exact DXBC hash the compile must produce with DXC 1.9.2602.17.
`provider/scripts/build_411_dll.py` is the reference compile, and it refuses any
kernel that doesn't match its pin.

| Kernel | Profile | Entry point | `-enable-16bit-types` |
|---|---|---|---|
| AE (`../candidates/ae_411_ours/ae_ours.hlsl`) | `cs_6_4` | `main` | no; also `-D FFX_GPU=1 -D FFX_HLSL=1` and SDK include paths |
| PRE (`pre_rev_411.hlsl`) | `cs_6_6` | `fsr4_model_v07_fp8_no_scale_prepass` | yes |
| Neural 1-5 (`reimpl_pass1`..`5`) | `cs_6_6` | `reimpl_passN` | no |
| Neural 6-12 (`reimpl_pass6`..`12`) | `cs_6_6` | `reimpl_passN` | yes |
| Epilogues 0-5 (`pass0_post`..`pass5_post`) | `cs_6_6` | `main` | no |
| Epilogues 6-12 (`pass6_post`..`pass12_post`) | `cs_6_6` | `main` | yes |
| POST (`post_rev_411.hlsl`) | `cs_6_6` | `fsr4_model_v07_fp8_no_scale_postpass` | yes |

Common notes:

- `pre_rev_411.hlsl` includes `ml2code_runtime/tensor_float16.hlsli` and
  `ml2code_runtime/tensor_int8.hlsli`. These come from your own FidelityFX-SDK
  checkout, not this repo. Pass `-I <SDK>/Kits/FidelityFX/upscalers/fsr4/dx12`.
- PRE is compiled with the permutation it was validated in:
  `-DFFX_MLSR_AUTOEXPOSURE_ENABLED=1 -DFFX_MLSR_COLORSPACE=0
  -DFFX_MLSR_DEPTH_INVERTED=1 -DFFX_MLSR_JITTERED_MOTION_VECTORS=0
  -DFFX_MLSR_LOW_RES_MV=1 -DFFX_MLSR_RESOLUTION=0`. The colour-space variants
  change only `FFX_MLSR_COLORSPACE` (1/2/3). They are not byte-exact to AMD's;
  see `bench/provider411/README.md`.

## Run it

These are compile commands only. Running a kernel needs a matching pre-state
(scratch arena, t18 initializer, tensor constants), which comes from a game
capture. You must make your own.

```powershell
# AE (from this directory's parent)
dxc ..\candidates\ae_411_ours\ae_ours.hlsl -T cs_6_4 -E main -HV 2021 -O3 `
    -D FFX_GPU=1 -D FFX_HLSL=1 `
    -I <your FidelityFX-SDK>\Kits\FidelityFX\api\internal\gpu `
    -I <your FidelityFX-SDK>\Kits\FidelityFX\upscalers\fsr4\include\gpu `
    -Fo ae_ours.dxbc

# Neural pass 1 (no 16-bit flag) and pass 6 (16-bit flag)
dxc reimpl_pass1.hlsl -T cs_6_6 -E reimpl_pass1 -HV 2021 -O3 -Fo reimpl_pass1.dxbc
dxc reimpl_pass6.hlsl -T cs_6_6 -E reimpl_pass6 -enable-16bit-types -HV 2021 -O3 -Fo reimpl_pass6.dxbc

# PRE (needs your SDK's ml2code_runtime headers) and POST
dxc pre_rev_411.hlsl -T cs_6_6 -E fsr4_model_v07_fp8_no_scale_prepass -enable-16bit-types -HV 2021 -O3 `
    -DFFX_MLSR_AUTOEXPOSURE_ENABLED=1 -DFFX_MLSR_COLORSPACE=0 -DFFX_MLSR_DEPTH_INVERTED=1 `
    -DFFX_MLSR_JITTERED_MOTION_VECTORS=0 -DFFX_MLSR_LOW_RES_MV=1 -DFFX_MLSR_RESOLUTION=0 `
    -I <your FidelityFX-SDK>\Kits\FidelityFX\upscalers\fsr4\dx12 -Fo pre_rev_411.dxbc
dxc post_rev_411.hlsl -T cs_6_6 -E fsr4_model_v07_fp8_no_scale_postpass -enable-16bit-types -HV 2021 -O3 -Fo post_rev_411.dxbc

# Compare each output's SHA-256 with its entry in ..\kernel_pins.json
```

Bindings follow the manifest `root` fields: the scratch arena is UAV `u11`,
the initializer is SRV `t18`, and tensor constants are CBV `b0`.

## Limits

- Validated at 1080-class geometry only. For other resolutions see
  `../reimpl2160/` and `../reimpl4320/`.
- Requires captured pre-states to test. No capture data is in this repo.
- A different DXC version may produce different code. The pins are only
  checked against DXC 1.9.2602.17.
- Pass 12 (PASS_25) is an output-equivalence result, not a full replay.
- The provenance comment at the top of each file names the AMD provider DLL
  by its file name and hash. The DLL itself is not in this repo.
