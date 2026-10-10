# FSR 4.1.1 reimplementation kernels (4320 class)

## What this is

This directory holds the HLSL kernels for the FSR 4.1.1 INT8 upscaler at the
4320 class (7680x4320 output). It is the same 27-dispatch chain as the 1080
and 2160 kernels: PRE, twelve neural passes, thirteen epilogues, and POST.
The auto-exposure kernel is shared and lives in `../candidates/ae_411_ours/`.

Each file is a copy of the 1080 kernel with a `_4320` suffix. The algorithm is
the same. Buffer sizes, strides, and dispatch counts are larger.

Terms used below:

- **DXBC / DXIL**: compiled D3D12 shader container / its intermediate
  representation.
- **DP4A**: a 4-way int8 dot-product instruction used by the neural passes.
- **Oracle**: a trusted reference output that a kernel must match.
- **Epilogue**: a small kernel that runs after each neural pass.
- **Provider**: the FSR DLL a game loads.

## Important: no captures, synthetic pre-state only

No game capture exists at this class. The records under `docs/evidence411/4320/`
compare our kernel with AMD's container on one **synthetic** pre-state,
generated from a fixed xorshift32 seed (`0xA17C5EED`). The t18 weights reuse
the Quality-class static fixture. So "EXACT" here means "same output as AMD's
container on the same made-up input". It is not a real-frame result.

## Files

| File | Dispatch | What it does | Inputs | Needs private data or hardware? |
|---|---|---|---|---|
| `pre_rev_411_v15_4320.hlsl` | PRE, `[480,270,1]` | Input prep | Scratch arena, t18 initializer | Yes, to run. Needs SDK `ml2code_runtime` and `-I ../reimpl411`. |
| `pass0_post_4320.hlsl` ... `pass12_post_4320.hlsl` | Epilogues, `[376,1,1]` / `[188,1,1]` / `[94,1,1]` | Move or zero-fill after logical passes 0-12 | Scratch arena | Yes, to run. |
| `reimpl_pass1_4320.hlsl` ... `reimpl_pass12_4320.hlsl` | Neural, `[60,2160,1]` / `[30,1080,1]` / `[15,540,1]` | Twelve neural passes | Scratch arena (u11), t18 weights, constants | Yes, to run. |
| `post_rev_411_4320.hlsl` | POST, `[240,135,1]` | Output resolve to 7680x4320 | Scratch arena, constants | Yes, to run. Needs SDK headers and `-I ../reimpl411`. |
| `manifest_411_4320.json` | (data) | 27 entries, roots, geometry, arena size | | No |

Evidence: `docs/evidence411/4320/411_4320_passN_our_reimpl.json` for N = 0-26.

The manifest `container_file` fields are all `null` at this class. Container
identifiers in the file headers name AMD's compiled containers; those files
are only in the private tree.

## Entry points and compile flags

| Kernel | Profile | Entry point |
|---|---|---|
| PRE | `cs_6_6` | `fsr4_model_v07_fp8_no_scale_prepass` |
| Neural pass N | `cs_6_6` | `reimpl_passN_4320` |
| Epilogues | `cs_6_6` | `main` |
| POST | `cs_6_6` | `fsr4_model_v07_fp8_no_scale_postpass` |

Flags: `-HV 2021 -O3 -enable-16bit-types` for every kernel in this class.
Unlike 1080 and 2160, the 4320 neural passes 1-5 also use the 16-bit flag.
`../kernel_pins.json` has the per-kernel setting and the expected DXBC hash
(DXC 1.9.2602.17). PRE and POST need `-I ../reimpl411`. PRE also needs
`-I <your FidelityFX-SDK>\Kits\FidelityFX\upscalers\fsr4\dx12`, plus the PRE
defines listed in `../reimpl411/README.md` with `-DFFX_MLSR_RESOLUTION=2`.

## Run it

These are compile commands only. Running a kernel needs a matching pre-state
of about 332 MB of scratch arena. You must build it yourself.

```powershell
# Neural pass 6 (4320 entry name)
dxc reimpl_pass6_4320.hlsl -T cs_6_6 -E reimpl_pass6_4320 -enable-16bit-types -HV 2021 -O3 -Fo reimpl_pass6_4320.dxbc

# Epilogue after pass 6
dxc pass6_post_4320.hlsl -T cs_6_6 -E main -enable-16bit-types -HV 2021 -O3 -Fo pass6_post_4320.dxbc

# PRE and POST (need ../reimpl411 and your SDK ml2code_runtime)
dxc pre_rev_411_v15_4320.hlsl -T cs_6_6 -E fsr4_model_v07_fp8_no_scale_prepass -enable-16bit-types -HV 2021 -O3 -I ..\reimpl411 -I <your FidelityFX-SDK>\...\ml2code_runtime -Fo pre_rev_411_v15_4320.dxbc
dxc post_rev_411_4320.hlsl -T cs_6_6 -E fsr4_model_v07_fp8_no_scale_postpass -enable-16bit-types -HV 2021 -O3 -I ..\reimpl411 -I <your FidelityFX-SDK>\...\ml2code_runtime -Fo post_rev_411_4320.dxbc
```

## Limits

- Synthetic pre-state only. No real-frame validation at this class.
- Scratch arena is 332,352,256 bytes. The manifest calls this "16x" the
  1080 arena. The actual ratio is about 15.9x (1080 arena is 20,880,256 bytes).
- Dispatch geometry is in the manifest. POST's 240x135 groups of 256 threads
  cover the 7680x4320 output at half-resolution dimensions, as the comments
  in `post_rev_411_4320.hlsl` explain.
- Needs `../reimpl411/` headers and your own SDK runtime headers.
