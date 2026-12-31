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

The same CMake project also builds `fsr4_reimpl.asi` (an OptiScaler ASI loader)
by default for both MSVC and MinGW, including with
`-DFSR411_BUILD_PROVIDER=OFF` (host tools only). It has no FFX SDK or codegen
dependency and links the MinGW runtime statically (MSVC static CRT).

## Runtime configuration

`provider/common/runtime_config.h` / `runtime_config.cpp` centralize every runtime knob
(`reuseMode`, `checkerAdapt`, `checkerAdaptLog`, `checkerAdaptThr`,
`checkerFeather`, `frameSkip`, `neuralGrid`) with a fixed precedence:

1. `FSR411_*` environment variables (always win): `FSR411_REUSE_MODE`,
   `FSR411_CHECKER_ADAPT`, `FSR411_CHECKER_ADAPT_LOG`,
   `FSR411_CHECKER_ADAPT_THR`, `FSR411_CHECKER_FEATHER`, `FSR411_FRAME_SKIP`,
   `FSR411_NEURAL_GRID`.
2. Live in-memory UI overrides from the OptiScaler **FSR4 Reimpl** tab.
3. Sidecar `fsr4_lite.ini` next to the provider DLL (resolved via
   `GetModuleHandleExW(FROM_ADDRESS)` + `GetModuleFileNameW`, no `DllMain`; never
   auto-created). Its last-write time is checked with
   `GetFileAttributesExW` once every 60 frames and reloaded between frames;
   env/UI overrides still win, so a reload never clobbers them.
4. Defaults: `default` preset, all lossy modes off.

Presets: `default`, `reuse` (mode 1), `checkerboard` (mode 3),
`adaptive_checkerboard` (mode 3 + `checker_adapt=1` + `checker_feather=2`),
`fast_grid` (`neural_grid=1`, `0.5x` noreproj PRE + `0.5x` strided U-Net +
`0.5x` recurrent + `R10G10B10A2` history + 1px/thread `cross5` POST_B,
compiled for `vega-fast` only).
Per-knob keys (`reuse_mode`, `checker_adapt`, `checker_adapt_log`,
`checker_feather`, `checker_adapt_thr`, `frame_skip`, `neural_grid`) override
the preset.
See [`fsr4_lite.ini.example`](fsr4_lite.ini.example) for all keys, clamping,
and precedence comments. Values are clamped (`reuse_mode` in `{0,1,3}`,
`checker_feather` 0..4, `frame_skip >= 0`, `checker_adapt_thr > 0`,
`neural_grid` in `{0,1}`).

`hist_filter` selects the fast_grid POST_B history resample: `1` (default) =
lap5, a phase-weighted 5-tap unsharp on the warped history (sharper temporal
history, ~+2.4% frame time, no-op at 3x UP); `0` = the bilinear baseline.
`FSR411_HIST_FILTER` / `hist_filter = N` / the **Sharp history (lap5)**
checkbox override it independently of `ghost_guard`.

`weights` selects an embedded weight-table slot in multi-slot builds. Any
`weights` selects an embedded weight-table slot in multi-slot builds. Any
explicit selection (`FSR411_WEIGHTS`, the OptiScaler **Weights** dropdown, or
`weights = N` in `fsr4_lite.ini`) always wins. When `weights` is omitted, the
resolved slot follows `neural_grid`: `0.5x` fast grid (`neural_grid=1`,
including the `fast_grid` preset) uses the build's grid-default slot, while
the `1x` full grid (all other presets, including `default`) uses slot 0
(stock).

Multi-slot weight builds: pass `--weight-slot NAME=PATH` repeatedly to bake
extra t18 tables. `--grid-default-slot NAME|INDEX` (default 0) chooses the
grid-default slot by `--weight-slot` name or integer index. The build writes
`t18_slot_roles.inc` (`#define FSR411_T18_GRID_DEFAULT_SLOT <idx>`) next to
`t18_slots.inc` in `<build>/gen`; `runtime_config.cpp` includes it only for
`FSR411_LITE_1080` when the header exists, and otherwise falls back to slot 0.

Checkerboard blobs are compiled for `FSR411_LITE_1080 && FSR411_CHECKER`
(`generic`, `fp32-exact`, and `vega-fast`), each against its own t18 layout.
Requesting mode 3 or `adaptive_checkerboard` on any other Lite target
(`vega-fix`, `vega-fp16`) falls back to the untouched full chain (mode 0)
instead of dispatching missing blobs; MV reuse (mode 1) is compiled for every
Lite target. Full 4.1.1 builds compile the same unit but disable
reuse/checkerboard (only `frame_skip` applies), with zero warnings.

## OptiScaler plugin and ASI

- **Plugin tab:** `provider/common/optiscaler_plugin.cpp` is compiled into Lite provider DLLs
  only and exports `OptiPluginInit` at ordinal `@6` (`ffx411.def`). It registers
  the **FSR4 Reimpl** tab under PLUGINS (Preset, Adaptive guard, Feather, Adapt
  threshold, Frame skip, Reset), persists settings in OptiScaler.ini under
  `[Plugin.<name>]`, and drives the RuntimeConfig UI layer live. Checkerboard
  widgets are greyed out when the target does not compile checkerboard blobs.
  Full 4.1.1 uses `ffx411_full.def` and keeps its historical exports `@1..@5`
  unchanged.
- **ASI loader:** `provider/common/asi_loader.cpp` builds `fsr4_reimpl.asi` (exports only
  `OptiPluginInit`, matching the OptiScaler sample; no `InitializeASI` needed).
  It resolves its own directory via `GetModuleFileNameW`, loads
  `<asi_dir>\fsr4_reimpl\amd_fidelityfx_upscaler_dx12.dll` with fallback
  `<asi_dir>\amd_fidelityfx_upscaler_dx12.dll`, registers `FSR4 Reimpl` as an
  `OptiProvider_Ffx` provider (guarded with `OPTI_API_HAS(api, RegisterProvider)`;
  FFX exports resolved by name with ordinal 1..5 fallback), and forwards
  `OptiPluginInit` to the loaded DLL so the tab code is not duplicated. The DLL
  module handle is kept alive for the process lifetime.
- **Install:** for the custom-folder route copy the DLL to
  `custom\fsr4-reimpl\ffx\amd_fidelityfx_upscaler_dx12.dll`; for the ASI route
  copy `fsr4_reimpl.asi` to `plugins\` (with `LoadAsiPlugins=true`) and the DLL
  to `plugins\fsr4_reimpl\` or next to the `.asi`. Copy
  `fsr4_lite.ini.example` next to the DLL as `fsr4_lite.ini` for sidecar config.
- **Vendored SDK header:** [`third_party/optiscaler_plugin.h`](third_party/optiscaler_plugin.h)
  (MIT, API v3, upstream commit in [`third_party/README.md`](third_party/README.md)).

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
