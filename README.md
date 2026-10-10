# FSR 4 INT8 on NVIDIA Turing: reverse engineering and kernel optimization

This project takes apart AMD's FidelityFX Super Resolution 4 (FSR 4) upscaler
and runs its INT8 neural network on a GPU AMD never targeted: an NVIDIA
GTX 1650 (TU117, Turing, no tensor cores). It has two parts:

1. **Reverse engineering (main track).** We rewrote every GPU kernel of the
   official FSR 4.1.1 INT8 pipeline from scratch in HLSL. Each one produces
   output **byte-identical** to AMD's compiled kernel on the same inputs. The
   repo also builds those kernels into a working, FFX-compatible upscaler DLL.
   Along the way there are static-analysis tools for the provider DLLs and a
   D3D12 benchmark harness.
2. **Kernel-optimization flywheel (side project).** A small KernelBench-style
   rig. One neural-network operator is pinned down by a written contract and a
   byte-exact oracle, and CUDA, Triton and HLSL implementations compete to run
   it faster without changing a single output byte.

Independent research. Not affiliated with, endorsed by, or supported by AMD,
NVIDIA, or CD PROJEKT RED. Nearly all of the work was done by an AI coding
agent under human direction. The raw log of that work is kept in
[`docs/notebook/`](docs/notebook/README.md).

## How an FSR 4.1.1 frame works

Each frame, the provider launches 27 GPU compute passes, plus an optional
autoexposure pass before them:

```mermaid
flowchart LR
  in["game inputs<br/>color, depth, motion,<br/>exposure, history"] --> AE["AE<br/>(optional)"]
  AE --> PRE
  in --> PRE["PRE<br/>reproject + pack<br/>network input"]
  PRE --> NN["12 neural passes<br/>INT8 U-Net,<br/>each followed by<br/>an epilogue (13 total)"]
  NN --> POST["POST<br/>filter + blend<br/>into output"]
  POST --> RCAS["RCAS sharpen<br/>(optional)"]
  RCAS --> out["upscaled frame"]
```

All 27 dispatches and the AE kernel are reimplemented in
[`bench/shaders/reimpl411/`](bench/shaders/reimpl411/README.md), for three
output classes (1080, 2160, 4320), plus the nine passes that the Ultra
Performance preset swaps out. The network weights (the 128 KiB `t18`
initializers) are AMD's. They are **not** in this repo; the build pulls them
out of an official DLL that you supply.

## Results

| What | Result | Evidence |
|---|---|---|
| 4.1.1 kernels, Quality class (1920x1080 output) | 27/27 dispatches plus AE byte-exact against AMD's kernels, on GPU state captured from a real game frame | [`docs/evidence411/`](docs/evidence411/) |
| 4.1.1 kernels, 2160 and 4320 classes | 27/27 byte-exact against AMD's kernels on synthetic inputs (no game captures exist at these sizes) | [`docs/evidence411/2160/`](docs/evidence411/2160/), [`4320/`](docs/evidence411/4320/) |
| Ultra Performance preset (3x), all three classes | 9/9 specialised kernels per class byte-exact against AMD's UP kernels | [`docs/evidence411/up/`](docs/evidence411/up/) |
| Provider DLL built from these kernels | Builds from a fresh clone, and the build checks every compiled kernel against the exact bytes that were proven ([`kernel_pins.json`](bench/shaders/kernel_pins.json)). It loads in a game through the FFX API. One user ran it live in Cyberpunk 2077 (via OptiScaler) at Quality, Balanced and Performance with no visible artifacts | [`411_public_dll_build.json`](docs/evidence411/411_public_dll_build.json), [`411_cyberpunk_preset_matrix_20260907.json`](docs/evidence411/411_cyberpunk_preset_matrix_20260907.json) |
| Why FSR 4 appears on NVIDIA at all | The community INT8 builds patch the provider's `IsSupported` check down to `return device != nullptr` | notebook §21 |
| Community 4.0.2b/c builds on Turing | Their rewritten pass 6 is about 22x slower on a GTX 1650 (0.35 ms → 7.9 ms). The output is identical; the cause is register pressure | notebook §2, §6 |
| Exact speedups on AMD's 4.0.2 kernels | Explicit `[unroll]` cuts the FasterNet passes by up to 41%, and a restructured pass 9 runs 20% faster, all byte-exact | notebook §2, §20 |
| Optimization flywheel (4.0.2 operators) | Triton beats the HLSL oracle by 20.6% on one operator, all fixtures byte-exact | [`bench/kernel_harness/results/`](bench/kernel_harness/results/README.md) |

## Status and limits

- **Byte-exact means offline replay.** Each proof feeds identical inputs to
  AMD's kernel and to ours, then compares the outputs. That shows the kernels
  are equivalent. It does not show the live provider matches AMD's output
  frame for frame.
- **Colour modes are not byte-exact.** For games that use non-linear, sRGB or
  PQ output, PRE/POST run our own colour permutations. Their live output
  statistics match stock, but they were never byte-compared against AMD's.
- **The live result is a visual check on one machine.** It is not a
  pixel-level comparison against AMD's provider and not a performance number.
- **Research code. Don't ship it** or present it as an FSR replacement.
- The GPU that produced every measurement here (a GTX 1650) has since died.
  The recorded evidence still stands, but new GPU runs need a different
  adapter.
- The flywheel numbers come from 4.0.2 kernels. FSR 4.1.x retrained the
  network and reorganized the graph, so those wins may not carry over.

## Repository layout

| Path | What it is |
|---|---|
| [`bench/shaders/reimpl411/`](bench/shaders/reimpl411/README.md) | The 28 reimplemented 4.1.1 kernels plus their dispatch manifest. `reimpl2160/` and `reimpl4320/` hold the same chain for the larger output classes; [`reimpl411_up/`](bench/shaders/reimpl411_up/README.md) and its siblings hold the Ultra Performance kernels. `kernel_pins.json` records the exact compile flags and output hash for every kernel |
| [`bench/provider411/`](bench/provider411/README.md) | FFX-compatible provider host code, plus the bring-your-own-DLL build |
| [`bench/`](bench/README.md) | `fsr4bench`, the D3D12 harness: dispatches one shader, times it, and compares output bytes. `bench/workloads/` adds fuzzing and corpus evaluation on top |
| [`bench/kernel_harness/`](bench/kernel_harness/README.md) | The optimization flywheel: contracts, HLSL/CUDA/Triton backends, evaluator, blind-challenge exporter |
| [`analysis/`](analysis/README.md) | Static analysis of provider DLLs you supply (PE parsing, shader extraction, source-vs-binary comparison). Never executes the DLL |
| [`tools/`](tools/README.md) | PowerShell helpers for building the 4.0.2 INT8 provider from an SDK checkout, probing D3D12, and capturing game runs |
| [`docs/`](docs/README.md) | Evidence records, glossary, and the lab notebook |

## Quick start

You need Windows 10/11, Visual Studio with MSVC v143 or newer, CMake, and
`dxc` on `PATH`. Use DXC 1.9.2602.17 if you want the provider build: it
refuses kernels compiled to different bytes. Run all commands from the repo
root.

**Compile one reimplemented kernel** (needs nothing proprietary):

```powershell
dxc bench/shaders/reimpl411/reimpl_pass4.hlsl -T cs_6_6 -E reimpl_pass4 -HV 2021 -O3 -Fo reimpl_pass4.dxbc
# epilogues: passN_post.hlsl with -E main
# Whether -enable-16bit-types is needed differs per kernel, and it changes the
# generated code: see bench/shaders/kernel_pins.json. PRE/POST/AE also need
# defines and SDK includes; bench/tools/build_411_dll.py is the reference compile.
```

**Build the provider DLL.** This needs your own copy of the official 4.1.1
`amd_fidelityfx_upscaler_dx12.dll` (SHA-256 `d0dcccc7…`) and a FidelityFX-SDK
checkout:

```powershell
python bench/tools/build_411_dll.py --dll <official dll> --ffx-sdk-root <SDK checkout> --smoke
```

The script takes the weights from your DLL (hash-checked; it refuses to
continue on a mismatch), compiles our kernels, and links the DLL. `--smoke`
then runs a CPU-only test of its exports. The output stays on your machine.
Details: [`bench/provider411/README.md`](bench/provider411/README.md).

**Inspect a provider DLL** (read-only; it never loads or runs the DLL):

```powershell
python analysis/analyze_dlls.py --dll <some provider dll> --out <output dir>
```

**Benchmark and fuzz shaders** with the D3D12 harness. You supply the
reference shaders and weights; see [`bench/README.md`](bench/README.md).

```powershell
cmake -S bench -B bench/build -A x64
cmake --build bench/build --config Release
python bench/workloads/correctness_fuzz.py --stock <your stock.dxbc> --candidate <your candidate.dxbc> --trials 200
```

## What is not here

The rule is that **code structure is open and data is closed**:

- No AMD binaries: no provider DLLs, no extracted shader containers, no weight
  files.
- No game data: no captures, PIX files, or buffers.
- No built DLLs.

There is one principled exception. Constants that AMD itself distributed under
the MIT license (the 4.0.2 SDK tree and the 4.1.1 signed provider) may appear
inside our reimplemented kernels, with AMD's notice attached.
[`NOTICE.md`](NOTICE.md) records the provenance.

## Contributing

PRs adding AMD DLLs, game captures, built binaries, personal paths, or
constants derived from the community 4.0.2b/c builds will be refused. Kernel
contributions must trace every constant to MIT-distributed AMD files and carry
the header described in
[`bench/shaders/reimpl411/README.md`](bench/shaders/reimpl411/README.md).
Discussion of measured facts (hashes, timings, dispatch geometry) is welcome.

## License

MIT; see [`LICENSE`](LICENSE). AMD's copyright notice is retained there, as the
license requires. [`NOTICE.md`](NOTICE.md) covers third-party terms and credits
the community reverse-engineering work this project builds on.
