# FFX-compatible 4.1.1 provider (`bench/provider411/`)

Builds a working FFX-compatible FSR 4.1.1 INT8 provider DLL from this repo's
sources plus an **official AMD provider DLL you supply yourself**. No AMD
bytes are vendored here: every non-reimplemented byte is carved from your
DLL at build time and SHA-256-verified against the manifest pins.

## What comes from where (28 passes, homegrown-full)

| Component | Source at build time |
|---|---|
| 28 kernels (PRE + 12 neurals + 13 epilogues + POST) | Compiled here from `bench/shaders/reimpl411/*.hlsl` (byte-identical to the validated blobs) |
| t18 initializer (128 KiB) | Carved from your official DLL, hash-verified (`extract_411_official.py`) — the only carved byte |
| PRE/POST constant templates | Zero-filled; every byte the shaders read is patched per-frame from live dispatch values (see below) |
| Tensor slice (272 B) | Synthesized from the pinned working class (formula in `build_411_dll.py`) |
| Autoexposure kernel | Compiled here from `bench/shaders/candidates/ae_411_ours/ae_ours.hlsl` (proven kernel: stock-container-exact modulo the viewport-bounds guard) |
| RCAS sharpen (`cas_sharpen.hlsl`) | Thin wrapper over the public SDK's `rcas.hlsl` (proves the LINEAR no-AE variant containers; perceptual colorspace siblings are generated, not staged — see follow-ups) |
| Host code (`provider.*`, `chain.cpp`, `frame.cpp`, `ffx_api_impl.cpp`) | This directory (our implementation: drives all 28 homegrown kernels, UP dispatch tables, CAS gating, DRS checks, colorspace selection) |
| FFX API shapes | Your FidelityFX-SDK checkout (headers only, nothing vendored) |
| Repro gen scripts (`bench/tools/gen_411_shader_blobs.py`, `gen_411_pass_table.py`, `gen_ae_blob.py`) | Staged under `bench/tools/`; they reference user-supplied fixture manifests (`bench/inputs/...`, not staged) — supply your own paths when running them |

## Follow-ups (out of scope for this staging)

- CAS colorspace variants (`cas_variants.{h,cpp}`): generated with embedded
  DXBC — not staged. Needs a clean-room regen from your compiled CAS blobs.
- UP tables (`up_shader_blobs.*`): same — generated with embedded DXBC, not
  staged. Needs a build-time regen pass.
- 2160/4320 classes: kernels + manifests + evidence are staged
  (`bench/shaders/reimpl2160/`, `bench/shaders/reimpl4320/`,
  `docs/evidence411/2160/`, `docs/evidence411/4320/`); `build_411_dll.py`
  accepts `--manifest` for any class (`--manifest
  bench/shaders/reimpl2160/manifest_411_2160.json`, etc.). Multi-class
  single-DLL codegen (one gen dir covering all three tables) is the
  remaining step.

Why zero-filled constant buffers are exact: the published cbuffer
forensics (`docs/evidence411/411_p47_cbv_footprint.json`) show PRE reads
only header bytes 0–95 and POST only its header — all written per-frame by
`Provider::PatchFrameCbvs` from the live dispatch — while everything else
is zero in the measured exports and unread. The tensor slot→level layout is
measured geometry; its values are working-class dims the provider holds
fixed. The synthesized bytes were verified byte-identical to the measured
ones during development.

## Prerequisites (all user-supplied)

- Windows 10/11, Visual Studio 2026 (MSVC v145), CMake 3.20+, `dxc` on PATH
- Your FidelityFX-SDK checkout (`--ffx-sdk-root`, or `$FFX_SDK_ROOT`)
- Your official `amd_fidelityfx_upscaler_dx12.dll` (the AMD-signed 4.1.1
  provider; any revision carrying the same containers works since every
  extracted byte is hash-verified, not filename-trusted)

## Build

```powershell
python bench/tools/build_411_dll.py --dll <your official dll> `
  --ffx-sdk-root <your SDK checkout> --smoke
```

This extracts the t18 initializer (fail-closed unless the pinned hash verifies),
compiles the 28 HLSL sources, codegens into `<build>/gen`, and builds
`build/Release/amd_fidelityfx_upscaler_dx12.dll` plus the CPU-only smoke
test. The output filename must stay as-is (game backends locate the
provider by filename). The DLL is local-only (`*.dll` is gitignored) —
never commit it.

## Verification status

- `ffx411_smoke`: 5 exports at ordinals 1–5, version/ratio queries,
  fail-closed unknown query — PASS, no GPU needed.
- Full GPU dispatch test (create + 2 dispatches + 3 AE dispatches + destroy
  on captured fixtures, no device removal): PASS during development with
  the private harness; the test needs game-capture fixtures and is not
  staged here.
- Live status is the same research-grade story as the main README:
  visually clean on the author's machine, not a product.

## Red lines

Do not commit the built DLL, the extracted containers, `t18.bin`, the
`gen/` or `build/` trees, or your official DLL. The `.gitignore` blocks
`*.dll`, `*.exe`, `*.bin`, and `build/`; the maintainer blocks the rest.
