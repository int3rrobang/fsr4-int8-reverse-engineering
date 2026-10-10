# FSR 4.1.1 reimplementation kernels (2160 class)

## What this is

This directory holds the HLSL kernels for the FSR 4.1.1 INT8 upscaler at the
2160 class (3840x2160 output). It is the same 27-dispatch chain as the 1080
kernels in `../reimpl411/`: PRE, twelve neural passes, thirteen epilogues,
and POST. There is no auto-exposure kernel here; that kernel is shared and
lives in `../candidates/ae_411_ours/`.

Every kernel is a 2160-class copy of a 1080-class kernel. The file names
carry a `_2160` suffix so the two classes never collide. The algorithm is the
same. The buffer sizes, strides, and dispatch counts differ.

Terms used below:

- **DXBC / DXIL**: compiled D3D12 shader container / its intermediate
  representation.
- **DP4A**: a 4-way int8 dot-product instruction used by the neural passes.
- **Oracle**: a trusted reference output that a kernel must match.
- **Epilogue**: a small kernel that runs after each neural pass.
- **Provider**: the FSR DLL a game loads.

## Important: the pre-states here are synthetic

No game capture exists at this class. The records under `docs/evidence411/2160/`
compare our kernel with AMD's container on the same **synthetic** pre-state,
generated with a fixed numpy seed. The t18 weight block is the 1080-capture
bytes. So the "EXACT" result here means "same output as AMD's container on the
same made-up input". It does not mean "same output as a real game frame".

The manifest's `taxonomy` text says "byte-identical on captured pre-state".
That wording does not fit this class and should be read with this note.

## Files

| File | Dispatch | What it does | Inputs | Needs private data or hardware? |
|---|---|---|---|---|
| `pre_rev_411_v15_2160.hlsl` | PRE, `[240,135,1]` | Input prep | Scratch arena, t18 initializer | Yes, to run. Needs SDK `ml2code_runtime` and `-I ../reimpl411`. |
| `pass0_post_2160.hlsl` ... `pass12_post_2160.hlsl` | Epilogues, `[188,1,1]` / `[94,1,1]` / `[47,1,1]` | Move or zero-fill after logical passes 0-12 | Scratch arena | Yes, to run. |
| `reimpl_pass1_2160.hlsl` ... `reimpl_pass12_2160.hlsl` | Neural, `[30,1080,1]` / `[15,540,1]` / `[8,270,1]` / `[16,540,1]` | Twelve neural passes | Scratch arena (u11), t18 weights, constants | Yes, to run. |
| `post_rev_411_2160.hlsl` | POST, `[120,68,1]` | Output resolve to 3840x2160 | Scratch arena, constants | Yes, to run. Needs SDK headers and `-I ../reimpl411`. |
| `manifest_411_2160.json` | (data) | 27 entries, roots, geometry, arena size | | No |

Evidence: `docs/evidence411/2160/411_2160_passN_our_reimpl.json` for N = 0-26.

## Entry points and compile flags

| Kernel | Profile | Entry point |
|---|---|---|
| PRE | `cs_6_6` | `fsr4_model_v07_fp8_no_scale_prepass` |
| Neural pass N | `cs_6_6` | `reimpl_passN_2160` |
| Epilogues | `cs_6_6` | `main` |
| POST | `cs_6_6` | `fsr4_model_v07_fp8_no_scale_postpass` |

Flags: `-HV 2021 -O3` everywhere. `-enable-16bit-types` is used for PRE, POST,
all epilogues and neural passes 6-12, but **not** for neural passes 1-5. That
is the setting each kernel was proven with, and the flag changes the generated
code. `../kernel_pins.json` has the per-kernel setting and the expected DXBC
hash (DXC 1.9.2602.17). PRE and POST need `-I ../reimpl411`. PRE also needs
`-I <your FidelityFX-SDK>\Kits\FidelityFX\upscalers\fsr4\dx12`, plus the PRE
defines listed in `../reimpl411/README.md` with `-DFFX_MLSR_RESOLUTION=1`.

## Run it

These are compile commands only. Running a kernel needs a matching pre-state,
which you must build yourself from your own capture or from a synthetic input
that matches the layout in the manifest.

```powershell
# Neural pass 6 (2160 entry name)
dxc reimpl_pass6_2160.hlsl -T cs_6_6 -E reimpl_pass6_2160 -enable-16bit-types -HV 2021 -O3 -Fo reimpl_pass6_2160.dxbc

# Epilogue after pass 6
dxc pass6_post_2160.hlsl -T cs_6_6 -E main -enable-16bit-types -HV 2021 -O3 -Fo pass6_post_2160.dxbc

# PRE and POST (need ../reimpl411 and your SDK ml2code_runtime)
dxc pre_rev_411_v15_2160.hlsl -T cs_6_6 -E fsr4_model_v07_fp8_no_scale_prepass -enable-16bit-types -HV 2021 -O3 -I ..\reimpl411 -I <your FidelityFX-SDK>\...\ml2code_runtime -Fo pre_rev_411_v15_2160.dxbc
dxc post_rev_411_2160.hlsl -T cs_6_6 -E fsr4_model_v07_fp8_no_scale_postpass -enable-16bit-types -HV 2021 -O3 -I ..\reimpl411 -I <your FidelityFX-SDK>\...\ml2code_runtime -Fo post_rev_411_2160.dxbc
```

## Limits

- Synthetic pre-state only. No real-frame validation at this class.
- Scratch arena is 83,232,256 bytes. Plan your buffer sizes from the manifest.
- Geometry mismatch to note: the manifest calls the render size 2560x1440.
  The neural dispatch counts and POST comments imply an internal grid of
  about 1920x1080. Trust the dispatch numbers and the evidence records, not
  the render-size label.
- Needs `../reimpl411/` headers and your own SDK runtime headers.
