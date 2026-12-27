# Docs

## Reading order

1. The [repo README](../README.md): what the project is, its status, and how to run things.
2. The README in each component directory you care about:
   [`provider/host/`](../provider/host/README.md),
   [`provider/shaders/reimpl411/`](../provider/shaders/reimpl411/README.md),
   [`autoresearch/`](../autoresearch/README.md),
   [`legacy/harness_d3d12/`](../legacy/harness_d3d12/README.md),
   [`legacy/flywheel_tu117/`](../legacy/flywheel_tu117/README.md),
   [`legacy/tools_402/`](../legacy/tools_402/README.md),
   [`analysis/`](../analysis/README.md).
3. [`evidence411/`](evidence411/): the machine-readable proof behind each "byte-exact" claim (see below).
4. [`notebook/`](notebook/README.md): the raw lab notebook. Use it to trace a claim back to where it came from, not as a way to learn the project.

## What's in here

| Path | What it is | Current? |
|---|---|---|
| `evidence411/*.json` | One record per reimplemented 4.1.1 kernel (Quality class, 1920x1080 output), plus whole-chain and live-test records | Yes |
| `evidence411/2160/`, `evidence411/4320/` | The same kind of records for the 3840x2160 and 7680x4320 output classes. These were checked against synthetic inputs, because no game captures exist at those sizes | Yes |
| `evidence411/up/` | Proof records for the nine Ultra Performance kernels per output class: two 1080 records plus 18 per-kernel records for 2160 and 4320 | Yes |
| `evidence411/411_public_dll_build.json` | What the public build compiled, carved and checked, and what it did not verify (GPU dispatch) | Yes |
| [`FSR412_LITE_NOTES.md`](FSR412_LITE_NOTES.md) | How the 10-pass FSR 4.1.2 Lite reimplementation is built, verified and tuned (`fp32-exact` (alias `vega-opt`) / `vega-fast` targets) | Yes |
| [`../provider/host/README.md`](../provider/host/README.md) | Provider host build, runtime config precedence (`fsr4_lite.ini`, env, plugin tab), and OptiScaler plugin/ASI install (`fsr4_reimpl.asi`) | Yes |
| [`VEGA_FAST_RESEARCH.md`](VEGA_FAST_RESEARCH.md) | Vega 8 packed-FP16 research: per-pass design, RGA findings, measured speedups and traps | Yes |
| [`VEGA_FAST_V6_SCORECARD.md`](VEGA_FAST_V6_SCORECARD.md) | V6 scorecard: 1080p timing + quality ladder (legacy/dev/real HDR-FLIP/held-out) for default, `MODE=3` and adaptive guard | Yes |
| [`VEGA_FAST_TRACK2_GRID_SCORECARD.md`](VEGA_FAST_TRACK2_GRID_SCORECARD.md) | Track 2.1 R&D scorecard: reduced neural grid (`0.5x` / `0.707x` / `0.75x` / jittered TAA) vs. `MODE=3` (sustained + turbo timing, masked FLIP, `t_mae`, FVVDP JOD; `varA_stride` promoted as opt-in `fast_grid`) | Yes |
| [`HELIXSR_VEGA_SCORE.md`](HELIXSR_VEGA_SCORE.md) | Head-to-head scoring of HelixSR 3.4.1 on Vega 8 against the same ladder and timing harness | Yes |
| [`QUALITY_RUBRIC.md`](QUALITY_RUBRIC.md) | Objective worst-axis quality rubric (`S`/`A`/`B+`/`B`/`C`/`D` + `FovVideoVDP JOD`) and separate cross-upscaler GT Pareto protocol | Yes |
| [`LINUX.md`](LINUX.md) | MinGW-w64 cross-build, Wine/Proton/`vkd3d-proton` runs and Linux release flow | Yes |
| `notebook/FSR4_TU117_MASTER.md`, `notebook/FSR4_TU117_MASTER_part2.md` | Chronological lab notebook, §1-§53 in two files ([map](notebook/README.md)) | Historical log |
| `PROVIDER_411_INTEGRATION.md` | Phase-by-phase plan for bringing up the provider DLL (P1-P4) | Historical |
| `archive/2026-08-29_402_kernel_report.md` | Benchmark report from the first phase (4.0.2 kernels only) | Archived |
| `archive/2026-08-30_corpus_mvp_handoff.json` | Hand-off note between agent sessions, kept for history | Archived |

## Reading an evidence record

Each `evidence411/411_<id>_passN_our_reimpl.json` records one experiment:

1. The GPU buffers are put into the exact state they had just before AMD's
   kernel ran in a real captured frame. That state is the `prestate`.
2. AMD's own compiled kernel, taken from the official 4.1.1 DLL, runs on that
   state. So does our reimplementation, from the HLSL in `provider/shaders/`.
3. The two outputs are compared byte by byte over the whole working buffer:
   20,880,256 bytes at the Quality class.

`classification: EXACT_411` means zero bytes differed. Many records also add
an offline NumPy simulation as a third independent leg (`quad_convergence`).
A `mismatch_bytes_vs_captured_oracle` value above zero means both AMD's
kernel and ours differ from the saved capture file by the same bytes. That
comes from how the capture was re-materialized, not from our kernel. The
`downgrade_refused` field explains this in each record.

The `repro_commands` fields reference the author's local capture files
(`D:/…`, `bench/inputs/…`). Treat them as provenance. You cannot re-run them
without your own captures.

## Glossary

| Term | Meaning |
|---|---|
| **FSR 4** | AMD FidelityFX Super Resolution 4. A machine-learning upscaler: the game renders at a low resolution, and a small neural network reconstructs a sharp full-resolution frame using the previous frames and motion vectors |
| **INT8 path** | FSR 4's main target is RDNA 4 GPUs with FP8 matrix hardware. AMD's provider DLLs also contain a variant of the network that uses 8-bit integer math instead. Source for the 4.0.2 version was published in FidelityFX SDK 2.0.0 and later removed (see `NOTICE.md`). The INT8 variant needs only fast INT8 dot products, which is why a GTX 1650 can run it at all |
| **TU117** | The chip in the GTX 1650 (Turing architecture, no tensor cores). It was the test GPU for all measurements |
| **Provider** | The DLL a game loads to get an upscaler (`amd_fidelityfx_upscaler_dx12.dll`). It exports five FFX API functions: configure, create, destroy, dispatch, query |
| **Pass / dispatch** | One GPU compute-shader launch. A 4.1.1 frame is 27 of them: PRE, 12 neural passes, 13 epilogues and POST. An optional autoexposure (AE) kernel runs before them |
| **PRE / POST** | The first and last passes. PRE reprojects history, gathers color, depth and motion, and downsamples everything into the network's input tensor. POST turns the network's output into the final image |
| **Epilogue** | A small kernel that runs after each neural pass and fixes up the padding and border bytes of the working buffer |
| **DXBC / DXIL** | The compiled form of a D3D12 shader. DXBC is the container file; DXIL is the LLVM-based instruction stream inside it |
| **HLSL** | The source language for D3D12 shaders |
| **DP4A** | A single instruction that multiplies four pairs of 8-bit integers and adds the results into a 32-bit sum. Every neural pass is built from it |
| **t18 / initializer** | The 128 KiB buffer of quantized network weights, bound to shader register `t18` |
| **Oracle** | The trusted reference output something is checked against. Here that is always AMD's own kernel, run on identical inputs |
| **Byte-exact** | Every output byte is identical to the oracle's. Close in value does not count |
| **PIX** | Microsoft's GPU capture tool. Captures from a real game (Cyberpunk 2077) supplied the inputs for the Quality-class oracles |
| **OptiScaler** | Community middleware that lets FSR 4 run on non-AMD GPUs. It was used only for live in-game tests |
| **4.0.2 / 4.0.2b / 4.0.2c / 4.1.1** | Provider versions. 4.0.2 is the leaked SDK version. b and c are community INT8 builds that differ only in packaging. 4.1.1 is AMD's current signed release |
