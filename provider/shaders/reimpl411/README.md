# FSR 4.1.1 reimplementation kernels (`FULL_K=1|2|4`)

## What this is

This directory holds the HLSL compute kernels that reproduce the FSR 4.1.1
INT8 upscaler for all three output classes (1080, 2160, 4320). The upscaler
runs as a chain of 28 dispatches: one auto-exposure kernel, one input-prep
pass (PRE), twelve neural passes, thirteen small epilogue kernels, and one
output-resolve pass (POST). Each kernel was checked against a trusted
reference ("oracle") output recorded from a private capture. The per-kernel
records live in `docs/evidence411/`.

The auto-exposure kernel (`ae_ours.hlsl`) is not in this directory. It lives
in `../candidates/ae_411_ours/`. The 27 kernels here are PRE, the 13
epilogues, the 12 neural passes, and POST. The nine Ultra Performance
specialised kernels live in the sibling `../reimpl411_up/` directory and are
parameterized the same way.

Terms used below:

- **DXBC / DXIL**: DXBC is the compiled D3D12 shader container; DXIL is the
  intermediate representation inside it.
- **DP4A**: a 4-way int8 dot-product instruction. The neural passes use it
  for their INT8 math.
- **Oracle**: a trusted reference output that a kernel must match.
- **Epilogue**: a small kernel that runs after each neural pass to move or
  zero-fill data in the scratch arena.
- **Provider**: the FSR DLL that a game loads at run time.
- **`FULL_K`**: the compile-time resolution-class selector (see below).

## Resolution classes (`FULL_K`)

Every file here is one source for all three classes. Define `FULL_K` on the
DXC command line; the default is `1`.

| `FULL_K` | Class | Output | Working tensor | Entry suffix | Pin key suffix | `FFX_MLSR_RESOLUTION` |
|---|---|---|---|---|---|---|
| `1` | 1080 | 1920x1080 | 960x540 | (none) | (none) | `0` |
| `2` | 2160 | 3840x2160 | 1920x1080 | `_2160` | `@2160` | `1` |
| `4` | 4320 | 7680x4320 | 3840x2160 | `_4320` | `@4320` | `2` |

`full_layout.hlsli` derives every geometry constant from `FULL_K`: working
/ half / quarter dimensions, row pitches (`15360*K+32`, `7680*K+32`,
`3840*K+32`), plane sizes, and scratch-arena plane bases. The expanded
constants are exact compile-time integers, so each class compiles to the
same DXBC as its original per-resolution file.

Entry-point names for the twelve neural passes carry the class suffix:

| Kernel | `FULL_K=1` | `FULL_K=2` | `FULL_K=4` |
|---|---|---|---|
| Neural pass N | `reimpl_passN` | `reimpl_passN_2160` | `reimpl_passN_4320` |
| PRE / POST / epilogues | shared names (`fsr4_model_v07_fp8_no_scale_prepass`, `…_postpass`, `main`) | | |

## Status

| Class | Meaning in this repo |
|---|---|
| EXACT_411 | Output matches the oracle for the recorded dispatch. |

Pass 12 (`pass12_post`, logical PASS_25) is a qualified EXACT_411. Its
output is byte-identical to the captured after-state, with zero reference
mismatches. The input buffers were not captured, so this is an
output-equivalence result, not a replay from the kernel's own captured
pre-state. The record is `docs/evidence411/411_epilogues_6to12_our_reimpl.json`.

The 2160 and 4320 classes have no real game captures; their records use
synthetic pre-states (`docs/evidence411/2160/`, `docs/evidence411/4320/`).

## Files

| File | Dispatch | What it does | Inputs | Needs private data or hardware? |
|---|---|---|---|---|
| `pre_rev_411.hlsl` | PRE, `[120,68,1]` × K | Input prep before the neural chain | Scratch arena, t18 initializer, constants | Yes: a capture to run it. Needs your own `ml2code_runtime` headers. |
| `pass0_post.hlsl` ... `pass12_post.hlsl` | Epilogues, `[94,1,1]` / `[47,1,1]` / `[24,1,1]` × K | Post-pass move or zero-fill after logical passes 0-12 | Scratch arena | Yes: a capture to validate. |
| `reimpl_pass1.hlsl` ... `reimpl_pass12.hlsl` | Neural, `[15,540,1]` / `[8,270,1]` / `[4,135,1]` × K | The twelve neural passes (ConvNextBlock, DownscaleStridedConv, FasterNetBlock families) | Scratch arena (u11), t18 weights, constants (b0) | Yes: a capture to validate. |
| `post_rev_411.hlsl` | POST, `[60,34,1]` × K | Output resolve to the final frame | Scratch arena, constants | Yes: a capture to validate. Needs your own `ml2code_runtime` headers. |
| `full_layout.hlsli` | (include) | `FULL_K`-derived dimensions, pitches, plane sizes, arena bases | | No |
| `post_rev_411_tables.hlsli` | (include) | Lookup tables used by POST | | No |
| `mlsr_optimized_includes.hlsli` | (include) | Shared constants and helpers | | No |
| `ffx_fsr4_gpu_colorspace_common.h` | (include) | Colorspace helpers | | No |
| `ffx_fsr4_upscale_resources.h` | (include) | Resource binding helpers | | No |
| `manifest_411_quality_p4.json` | (data) | Dispatch table: 28 entries, roots, geometry, evidence links (`FULL_K=1`) | | No |
| `manifest_411_2160.json` | (data) | Same table for the 2160 class (`FULL_K=2`) | | No |
| `manifest_411_4320.json` | (data) | Same table for the 4320 class (`FULL_K=4`) | | No |

Evidence records for each kernel are under `docs/evidence411/`:

| Kernel | Record |
|---|---|
| PRE | `411_pre_cleanroom.json` |
| Neural pass N (1-12) | `411_<id>_passN_our_reimpl.json` (ids 5096, 5099 ... 5129) |
| Epilogues | `411_epilogues_our_reimpl.json`, `411_epilogues_6to12_our_reimpl.json` |
| POST | `411_post_cleanroom.json` |
| AE | `candidates/ae_411_ours`, record `411_ae_ours_reimpl.json` |

## Entry points and compile flags

Every kernel is built with `-HV 2021 -O3 -DFULL_K=<1|2|4>`. Whether
`-enable-16bit-types` is also passed **differs per kernel and per class, and
it matters**: with it, `half` is a real 16-bit type; without it, `half`
silently becomes 32-bit float and the generated code changes. Each kernel
uses the setting it was proven exact with. `../kernel_pins.json` records that
setting (`enable_16bit_types`) and the exact DXBC hash the compile must
produce with DXC 1.9.2602.17. Keys without a suffix are `FULL_K=1`; 2160 and
4320 keys carry `@2160` / `@4320`.
`provider/scripts/build_411_dll.py` is the reference compile, and it refuses
any kernel that doesn't match its pin.

| Kernel | Profile | Entry point | `-enable-16bit-types` (1080) |
|---|---|---|---|
| AE (`../candidates/ae_411_ours/ae_ours.hlsl`) | `cs_6_4` | `main` | no; also `-D FFX_GPU=1 -D FFX_HLSL=1` and SDK include paths |
| PRE (`pre_rev_411.hlsl`) | `cs_6_6` | `fsr4_model_v07_fp8_no_scale_prepass` | yes |
| Neural 1-5 (`reimpl_pass1`..`5`) | `cs_6_6` | `reimpl_passN[_2160|_4320]` | no |
| Neural 6-12 (`reimpl_pass6`..`12`) | `cs_6_6` | `reimpl_passN[_2160|_4320]` | yes |
| Epilogues 0-5 (`pass0_post`..`pass5_post`) | `cs_6_6` | `main` | no |
| Epilogues 6-12 (`pass6_post`..`pass12_post`) | `cs_6_6` | `main` | yes |
| POST (`post_rev_411.hlsl`) | `cs_6_6` | `fsr4_model_v07_fp8_no_scale_postpass` | yes |

Other classes may use a different `-enable-16bit-types` setting for the same
kernel; always read it from `../kernel_pins.json`.

Common notes:

- `pre_rev_411.hlsl` includes `ml2code_runtime/tensor_float16.hlsli` and
  `ml2code_runtime/tensor_int8.hlsli`. These come from your own FidelityFX-SDK
  checkout, not this repo. Pass `-I <SDK>/Kits/FidelityFX/upscalers/fsr4/dx12`.
- PRE is compiled with the permutation it was validated in:
  `-DFFX_MLSR_AUTOEXPOSURE_ENABLED=1 -DFFX_MLSR_COLORSPACE=0
  -DFFX_MLSR_DEPTH_INVERTED=1 -DFFX_MLSR_JITTERED_MOTION_VECTORS=0
  -DFFX_MLSR_LOW_RES_MV=1 -DFFX_MLSR_RESOLUTION=<0|1|2>`. The colour-space
  variants change only `FFX_MLSR_COLORSPACE` (1/2/3) and are pinned in
  `../kernel_pins.json` (`color_variants`).
- Ultra Performance kernels live in `../reimpl411_up/`; they take the same
  `-DFULL_K` flag and `-I ../reimpl411` for `full_layout.hlsli`.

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

# Neural pass 1 at 1080 (no 16-bit flag) and pass 6 at 2160/4320
dxc reimpl_pass1.hlsl -T cs_6_6 -E reimpl_pass1 -HV 2021 -O3 -DFULL_K=1 -Fo reimpl_pass1.dxbc
dxc reimpl_pass6.hlsl -T cs_6_6 -E reimpl_pass6_2160 -enable-16bit-types -HV 2021 -O3 -DFULL_K=2 -Fo reimpl_pass6_2160.dxbc
dxc reimpl_pass6.hlsl -T cs_6_6 -E reimpl_pass6_4320 -enable-16bit-types -HV 2021 -O3 -DFULL_K=4 -Fo reimpl_pass6_4320.dxbc

# PRE (needs your SDK's ml2code_runtime headers) and POST
dxc pre_rev_411.hlsl -T cs_6_6 -E fsr4_model_v07_fp8_no_scale_prepass -enable-16bit-types -HV 2021 -O3 -DFULL_K=1 `
    -DFFX_MLSR_AUTOEXPOSURE_ENABLED=1 -DFFX_MLSR_COLORSPACE=0 -DFFX_MLSR_DEPTH_INVERTED=1 `
    -DFFX_MLSR_JITTERED_MOTION_VECTORS=0 -DFFX_MLSR_LOW_RES_MV=1 -DFFX_MLSR_RESOLUTION=0 `
    -I <your FidelityFX-SDK>\Kits\FidelityFX\upscalers\fsr4\dx12 -Fo pre_rev_411.dxbc
dxc post_rev_411.hlsl -T cs_6_6 -E fsr4_model_v07_fp8_no_scale_postpass -enable-16bit-types -HV 2021 -O3 -DFULL_K=1 -Fo post_rev_411.dxbc

# Compare each output's SHA-256 with its entry in ..\kernel_pins.json
```

Bindings follow the manifest `root` fields: the scratch arena is UAV `u11`,
the initializer is SRV `t18`, and tensor constants are CBV `b0`.

## GPU target plugins

`provider/scripts/build_411_dll.py` discovers declarative targets under
`provider/shaders/targets/*/target.json`:

- `--list-targets` lists the builtin `generic` target plus every plugin target
  whose `"pipeline"` is `"full"` or `"both"`. A target without `"pipeline"`
  defaults to `"lite"` and is ignored by the Full builder.
- `--target <name>` (default `generic`) selects a plugin target. Its
  `"overrides"` map FFX pass names (optionally prefixed `UP:`) to a relative
  HLSL path, or to a per-class dict `{"1080": ..., "2160": ..., "4320": ...}`.
- Overridden shaders bypass `kernel_pins.json`; every canonical kernel that
  is not overridden is still pinned fail-closed. Override shaders receive the
  same `-DFULL_K` and per-class flags as the canonical source.

```powershell
python provider/scripts/build_411_dll.py --list-targets
python provider/scripts/build_411_dll.py --target <plugin-name> --dll <official.dll> --ffx-sdk-root <SDK>
```

## Limits

- All three classes live in this directory (`FULL_K=1/2/4`); the 2160/4320
  records were validated on synthetic pre-states only.
- Requires captured pre-states to test. No capture data is in this repo.
- A different DXC version may produce different code. The pins are only
  checked against DXC 1.9.2602.17.
- Pass 12 (PASS_25) is an output-equivalence result, not a full replay.
- The provenance comment at the top of each file names the AMD provider DLL
  by its file name and hash. The DLL itself is not in this repo.
