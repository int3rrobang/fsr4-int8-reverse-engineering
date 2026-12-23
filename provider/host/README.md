# FFX-compatible FSR 4.1.1 / 4.1.2 provider (`provider/host/`)

This directory builds a working FSR 4.1.1 INT8 provider DLL: a drop-in
`amd_fidelityfx_upscaler_dx12.dll` that games load through AMD's FFX API.
Every GPU kernel inside it is our own reimplementation. The only AMD bytes it
uses are the network weights, which the build takes from an **official AMD
DLL that you supply**. Nothing proprietary is stored in this repo.

## Build

You need:

- Windows 10/11, Visual Studio 2026 (MSVC v145), and CMake 3.20 or newer.
- **DXC 1.9.2602.17**, the version recorded in
  `provider/shaders/kernel_pins.json`. A different DXC can generate different
  code, and the build refuses any kernel that doesn't match its pin (see
  "How the build checks itself" below).
- A FidelityFX-SDK checkout, passed as `--ffx-sdk-root` or set in
  `$FFX_SDK_ROOT`. Only its headers and its MIT `rcas.hlsl` are used.
- The official AMD-signed 4.1.1 `amd_fidelityfx_upscaler_dx12.dll`
  (SHA-256 `d0dcccc7…`). Any copy that contains the same weights works: the
  weights are located by hash, not by filename or offset.

```powershell
python provider/scripts/build_411_dll.py --dll <your official dll> --ffx-sdk-root <your SDK checkout> --smoke
```

The output is `provider/host/build/Release/amd_fidelityfx_upscaler_dx12.dll`.
The filename must stay as it is, because games find the provider by name. The
DLL is gitignored. Never commit it.

## What goes into the DLL

| Piece | Where it comes from |
|---|---|
| 27 Quality-class kernels: PRE, 12 neural passes, 13 epilogues, POST | Compiled from `provider/shaders/reimpl411/` with `-DFULL_K=1` |
| The same 27 at the 2160 and 4320 output classes | The same `provider/shaders/reimpl411/` sources with `-DFULL_K=2` / `-DFULL_K=4` |
| Ultra Performance kernels (9 specialised passes × 3 classes) | Compiled from `provider/shaders/reimpl411_up/` with `-DFULL_K=1/2/4` |
| Autoexposure (AE) | Compiled from `provider/shaders/candidates/ae_411_ours/ae_ours.hlsl` |
| RCAS sharpening, 5 variants | Compiled from the SDK's own `rcas.hlsl` (via `cas_sharpen.hlsl`) |
| Colour-space variants of PRE/POST (non-linear, sRGB, PQ) | The same PRE/POST/UP-POST sources, compiled with `FFX_MLSR_COLORSPACE=1/2/3` |
| Network weights (`t18`, 128 KiB each): standard (`a54e552f…`) and Ultra Performance (`3c42fc6e…`) | Taken from your DLL by `extract_411_official.py`; the build stops if either hash doesn't match. DRS uses the standard weights |
| Constant buffers | Generated: zero-filled templates whose read bytes are patched every frame (see below) |
| Host code: `provider.*`, `chain.cpp`, `frame.cpp`, `ffx_api_impl.cpp` | This directory. It implements the FFX API, selects presets, classes, DRS, colour space and sharpening, and records the 27 dispatches |
| FFX API headers | Your SDK checkout |

All of it is generated into `<build>/gen` and never written back into the repo.

## Feature coverage and evidence

| Feature | Status | Evidence |
|---|---|---|
| Quality, Balanced, Performance, Native AA at 1080 / 2160 / 4320 output | Every kernel byte-exact against AMD's on identical inputs | `docs/evidence411/`, `2160/`, `4320/` |
| Ultra Performance (3x) at all three classes | All 9 specialised kernels per class byte-exact against AMD's UP kernels | `docs/evidence411/up/` |
| Dynamic resolution (DRS) | Reuses the common kernels with DRS geometry; standard weights | Verified in the author's private harness; write-up in `docs/notebook/FSR4_TU117_MASTER_part2.md` §39-§48 |
| Autoexposure | Same instructions as AMD's AE kernel, plus a bounds check for partial-viewport renders | `docs/evidence411/411_ae_ours_reimpl.json` |
| Colour spaces (non-linear / sRGB / PQ) | Our own permutations. **Not byte-exact** to AMD's: the evidence is that live output statistics match stock in all four modes | `docs/notebook/FSR4_TU117_MASTER_part2.md` §52.9 |
| RCAS sharpening | Compiled from AMD's MIT source | — |

Two inputs are accepted but ignored: the reactive mask and the
transparency/composition mask. The provider logs this once.

## How the build checks itself

- **Weights:** they are taken from your DLL only when the SHA-256 matches. Anything else stops the build.
- **Kernels:** `provider/shaders/kernel_pins.json` records, for each kernel
  source, the compile flags and the exact DXBC hash that DXC 1.9.2602.17
  produces. Each pin was created by compiling the public source and showing
  that the result is the same shader the byte-exact proofs ran on: either
  byte-identical, or identical except for the embedded compiler-version
  string. The build compiles every kernel and stops on the first hash
  mismatch.
- **Exposure binding:** the build reads each compiled RCAS/PRE/POST variant's
  resources and stops if the exposure texture isn't at the register the host
  binds.
- **Exports:** `--smoke` loads the DLL on the CPU only and checks the five FFX
  exports (ordinals 1-5), the version and ratio queries, and that an unknown
  query is refused.

The pins come from `gen_public_kernel_pins.py`, which lives in the author's
private tree because it reads the shipped private blobs.

## Why zero-filled constant buffers work

The published buffer-access analysis
(`docs/evidence411/411_p47_cbv_footprint.json`) shows PRE reads only bytes
0-95 of its constant buffer and POST reads only its header.
`Provider::PatchFrameCbvs` writes all of those bytes from the live dispatch
every frame. Everything else is zero in the captured buffers and is never
read. The 272-byte tensor-size table is fixed geometry per output class, and
`build_411_dll.py` computes it with a formula.

## What has been verified

| Check | Result |
|---|---|
| Fresh copy of this tree, then `build_411_dll.py … --smoke` | Exit 0. Every kernel and colour variant matches its pin, and the smoke test passes. Record: `docs/evidence411/411_public_dll_build.json` |
| Private tree builds with the same host sources | Yes (build only) |
| GPU dispatch test (create, dispatch, destroy on captured inputs) | Passed during development on the GTX 1650. **Not re-run for this build**: that GPU has since died, and the test crashes after `create` on the remaining Vega iGPU with the private DLL too |
| Live game use | One user ran it in Cyberpunk 2077 at Quality/Balanced/Performance without visible artifacts. That is a visual check, not a measurement |

## Red lines

Never commit the built DLL, your official DLL, anything under `build/` or
`gen/`, or any carved `t18` file. `.gitignore` blocks `*.dll`, `*.bin` and
`build/`.
