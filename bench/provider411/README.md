# FFX-compatible 4.1.1 provider (`bench/provider411/`)

Builds a working FFX-compatible FSR 4.1.1 INT8 provider DLL from this repo's
sources plus an **official AMD provider DLL you supply yourself**. No AMD
bytes are vendored here: every non-reimplemented byte is carved from your
DLL at build time and SHA-256-verified against the manifest pins.

## What comes from where (28 passes)

| Component | Source at build time |
|---|---|
| 11 kernels (neural 1–5 + epilogues 0–5) | Compiled here from `bench/shaders/reimpl411/*.hlsl` (byte-identical to the validated blobs) |
| 16 containers (PRE, POST, epilogues 6–12, neurals 6–12) | Carved from your official DLL, hash-verified (`extract_411_official.py`) |
| t18 initializer (128 KiB) | Carved from your official DLL, hash-verified |
| PRE/POST constant templates | Zero-filled; every byte the shaders read is patched per-frame from live dispatch values (see below) |
| Tensor slice (272 B) | Synthesized from the pinned working class (formula in `build_411_dll.py`) |
| Autoexposure kernel | Compiled here from `bench/shaders/candidates/ae_411/ae.hlsl` (original approximate work) |
| Host code (`provider.*`, `chain.cpp`, `frame.cpp`, `ffx_api_impl.cpp`) | This directory (our implementation) |
| FFX API shapes | Your FidelityFX-SDK checkout (headers only, nothing vendored) |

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

This extracts (fail-closed unless all 16 containers + t18 verify), compiles
the 12 HLSL sources, codegens into `<build>/gen`, and builds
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
