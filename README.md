# FSR 4 INT8 on NVIDIA Turing: reverse engineering and kernel optimization

This project takes apart AMD's FidelityFX Super Resolution 4 (FSR 4) upscaler
and runs its INT8 neural network on a GPU AMD never targeted: an NVIDIA
GTX 1650 (TU117, Turing, no tensor cores). It has two parts:

1. **Reverse engineering (main track).** We rewrote every GPU kernel of the
   official **FSR 4.1.1 / 4.1.2 Full** INT8 pipeline (AMD's Full 4.1.2 INT8
   model uses the same 28-pass architecture and `t18` weights as 4.1.1,
   producing bit-identical outputs in our tests) — and the 10-pass **FSR 4.1.2
   Lite** INT8 pipeline across all 9 lane tables (`1080 / 2160 / 4320 × Standard
   / UP / DRS`) — from scratch in HLSL. The repo builds both into working,
   FFX-compatible upscaler DLLs (including a bit-exact `--vega-fix` mode for AMD
   Vega / RDNA1 Windows D3D12 drivers). Along the way there are static-analysis
   tools for the provider DLLs and a D3D12 benchmark harness.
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
[`provider/shaders/reimpl411/`](provider/shaders/reimpl411/README.md), for three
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
| **FSR 4.1.2 Full (non-Lite) vs 4.1.1** | AMD's FSR 4.1.2 Full INT8 model (SDK 2.4.0 / Adrenalin 26.10.1) keeps the same 28-pass graph and `t18` weights as 4.1.1 (with shader/rounding optimizations; on our live Vega 8 `oracle411` suite, Vega-patched 4.1.1 and 4.1.2 Full output **100% bit-identical** frames across all 5 tested modes: `quality/perf/up/ae 1080p`, `quality 2160p`). Our clean-room Full 4.1.1 `--vega-fix` DLL matches both **100% bit-exact** at 1080p (`99.993%`, `mean \|Δ\|=1.34e-6` at 2160p) | `provider/scripts/build_411_dll.py` |
| **FSR 4.1.2 Lite** (10-pass INT8 U-Net, all 9 lane tables: `1080/2160/4320 × Std/UP/DRS`) | Clean-room HLSL reading 100% of weights dynamically from `t18` (`t21_lite_std` / `t21_lite_up`, zero embedded weights), with dynamic sub-class dispatch scaling (`720p` runs 44% of `1080p` workgroups) and hardware-agnostic DP4A structural wins (`[numthreads(32,2,1)]`, cooperative LDS MuLaw tile with NativeAA fallback). **100% bit-exact** on live Vega 8 across `1080p` Quality, Performance, Ultra Performance, NativeAA, AE, DRS `f0`, and all 4 colourspaces; **99.999%** on `2160p` Std & UP (`78–91 dB`); verified live in-game (`FidelityFX_FSR.exe`, Sponza) with `badexp=0` | [`docs/FSR412_LITE_NOTES.md`](docs/FSR412_LITE_NOTES.md) |
| **Vega / GCN5 target (`--target vega-opt`)** | Separate Vega/GCN5 shader target ([`provider/shaders/targets/vega_gfx9/`](provider/shaders/targets/vega_gfx9/README.md)): replaces software-emulated `dot4` with **100% bit-exact** FP32 FMA against host-expanded 288 KiB `t18` weights + LDS-staged `PRE`/`POST`. On Vega 8 (`gfx902`): **1.94×** full 1080p DLL speedup (`41.08 → 21.16 ms`), **2.68×** at 720p (`26.82 → 10.01 ms`), and **+21–22% live Sponza FPS** (`121.1 → 99.7 ms` at 1080p; `94.0 → 77.0 ms` at 720p, `q_corr = 1.000`, `badexp = 0`) | [`provider/shaders/targets/vega_gfx9/README.md`](provider/shaders/targets/vega_gfx9/README.md), [`docs/FSR412_LITE_NOTES.md`](docs/FSR412_LITE_NOTES.md) |
| **Vega 8 / RDNA1 `--target vega-fix`** (4.1.1 + 4.1.2 Lite) | Bit-exact workaround for the Windows `amdxc64.dll` immediate-operand `Dot4AddI8Packed` miscompile (`unsafe_calls=0` across all 66 4.1.1 dot4 shaders + all Lite shaders) keeping the original 27 KB `t18` layout; experimental `--target vega-fp16` hook also kept in-tree | [`docs/VEGA8_DOT4_NOTES.md`](docs/VEGA8_DOT4_NOTES.md) |
| Provider DLL built from these kernels | Builds from a fresh clone, and the build checks every compiled kernel against the exact bytes that were proven ([`kernel_pins.json`](provider/shaders/kernel_pins.json)). It loads in a game through the FFX API. One user ran it live in Cyberpunk 2077 (via OptiScaler) at Quality, Balanced and Performance with no visible artifacts | [`411_public_dll_build.json`](docs/evidence411/411_public_dll_build.json), [`411_cyberpunk_preset_matrix_20260907.json`](docs/evidence411/411_cyberpunk_preset_matrix_20260907.json) |
| Why FSR 4 appears on NVIDIA at all | The community INT8 builds patch the provider's `IsSupported` check down to `return device != nullptr` | notebook §21 |
| Community 4.0.2b/c builds on Turing | Their rewritten pass 6 is about 22x slower on a GTX 1650 (0.35 ms → 7.9 ms). The output is identical; the cause is register pressure | notebook §2, §6 |
| Exact speedups on AMD's 4.0.2 kernels | Explicit `[unroll]` cuts the FasterNet passes by up to 41%, and a restructured pass 9 runs 20% faster, all byte-exact | notebook §2, §20 |
| Optimization flywheel (4.0.2 operators) | Triton beats the HLSL oracle by 20.6% on one operator, all fixtures byte-exact | [`legacy/flywheel_tu117/results/`](legacy/flywheel_tu117/results/README.md) |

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
- The original GTX 1650 that produced the 4.1.1 TU117 evidence has since died;
  the recorded 4.1.1 evidence still stands, and newer bring-up (Vega `--vega-fix`
  and FSR 4.1.2 Lite) is verified live on an AMD Radeon Vega 8 (`gfx902`).
- The flywheel numbers come from 4.0.2 kernels. FSR 4.1.x retrained the
  network and reorganized the graph, so those wins may not carry over.

## Repository layout

| Path | What it is |
|---|---|
| [`provider/host/`](provider/host/README.md) | FFX-compatible provider C++ host code, CMake build, CPU smoke test (`ffx411_smoke`), and synthetic GPU verifier (`ffx_oracle`) |
| [`provider/shaders/`](provider/shaders/reimpl411/README.md) | Clean-room HLSL kernels: 28-pass **4.1.1 / 4.1.2 Full** (`reimpl411/`, `reimpl2160/`, `reimpl4320/`, `*_up/`), parameterized 10-pass **4.1.2 Lite** (`reimpl412_lite/`), plugin GPU targets ([`targets/vega_gfx9/`](provider/shaders/targets/vega_gfx9/README.md)), `vega_dot4_fix.hlsli`, and `kernel_pins.json` |
| `provider/scripts/` | Bring-your-own-DLL builders (`build_411_dll.py`, `build_412_lite_dll.py`), parallel DXC cache (`dxc_cache.py`), GPU verification matrix (`verify_dll.py`), `extract_411_official.py`, and Vega DXIL auditor (`vega_dot4_dyn_dxil.py`) |
| [`autoresearch/`](autoresearch/README.md) | v2 D3D12 HLSL & pass-graph optimization loop (`chain_bench`, `eval.py`, `prepare_fixtures.py`, `omp /autoresearch` hooks) |
| [`.agents/skills/`](.agents/skills/fsr4-autoresearch/SKILL.md) | Cross-agent skill (`fsr4-autoresearch`) + top-level [`AGENTS.md`](AGENTS.md) for autonomous GPU kernel optimization |
| [`legacy/flywheel_tu117/`](legacy/flywheel_tu117/README.md) | Archived 4.0.2 TU117 multi-backend flywheel (HLSL/CUDA/Triton contracts, evaluator, blind-challenge exporter) |
| [`legacy/harness_d3d12/`](legacy/harness_d3d12/README.md) | Archived `fsr4bench` single-pass D3D12 harness + fuzz/corpus workloads |
| [`legacy/tools_402/`](legacy/tools_402/README.md) | Archived PowerShell helpers for building the 4.0.2 INT8 provider from an SDK checkout, probing D3D12, and capturing game runs |
| [`analysis/`](analysis/README.md) | Static analysis of provider DLLs you supply (PE parsing, shader extraction, source-vs-binary comparison). Never executes the DLL |
| [`docs/`](docs/README.md) | Evidence records, notes (`FSR412_LITE_NOTES.md`, `VEGA8_DOT4_NOTES.md`), glossary, and the lab notebook |

## Quick start

You need Windows 10/11, Visual Studio (2019 / 2022 / 2026 Build Tools with MSVC v142+), CMake, and
`dxc` on `PATH` (use DXC 1.9.2602.17 for the pinned Full 4.1.1 build). For `--ffx-sdk-root`, clone AMD's MIT-licensed
[FidelityFX-SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK) checkout that includes
`Kits/FidelityFX/api/include` and `Kits/FidelityFX/upscalers/fsr4/`. Run all commands from the repo root.

**Compile one reimplemented kernel** (needs nothing proprietary):

```powershell
dxc provider/shaders/reimpl411/reimpl_pass4.hlsl -T cs_6_6 -E reimpl_pass4 -HV 2021 -O3 -Fo reimpl_pass4.dxbc
# epilogues: passN_post.hlsl with -E main
# Whether -enable-16bit-types is needed differs per kernel, and it changes the
# generated code: see provider/shaders/kernel_pins.json. PRE/POST/AE also need
# defines and SDK includes; provider/scripts/build_411_dll.py is the reference compile.
```

**Build the FSR 4.1.1 / 4.1.2 Full provider DLL.** This needs your own copy of the official 4.1.1
`amd_fidelityfx_upscaler_dx12.dll` (SHA-256 `d0dcccc7…`) and a FidelityFX-SDK
checkout:

```powershell
python provider/scripts/build_411_dll.py --dll <official 4.1.1 dll> --ffx-sdk-root <SDK checkout> --smoke
# Add --vega-fix for bit-exact AMD Vega / RDNA1 Windows D3D12 support
# Uses parallel dxc + content-hash .dxbc_cache by default (--jobs N, --no-cache)
```

**Build the FSR 4.1.2 Lite provider DLL** (all 9 lanes: `1080/2160/4320 × Standard/UP/DRS`, works on any SM 6.4 GPU). Needs your own copy of the official 4.1.2 Lite `amd_fidelityfx_upscaler_dx12.dll` and a FidelityFX-SDK checkout:

```powershell
# Hardware-DP4A GPUs (NVIDIA Turing+/Ada, AMD RDNA2/3/4, Intel Arc):
python provider/scripts/build_412_lite_dll.py --target generic --dll <official 4.1.2 lite dll> --ffx-sdk-root <SDK checkout> --smoke

# AMD Vega / GCN5 (gfx902/gfx900/gfx90c) — fastest (~2x speedup, 100% bit-exact, zero dot4):
python provider/scripts/build_412_lite_dll.py --target vega-opt --dll <official 4.1.2 lite dll> --ffx-sdk-root <SDK checkout> --smoke

# AMD Vega / RDNA1 drop-in fallback (keeps original 27 KB t18 layout):
python provider/scripts/build_412_lite_dll.py --target vega-fix --dll <official 4.1.2 lite dll> --ffx-sdk-root <SDK checkout> --smoke
# List all available builtin + plugin GPU targets:
python provider/scripts/build_412_lite_dll.py --list-targets

# Verify a built DLL on GPU across the 12-case matrix + per-pass timestamps:
python provider/scripts/verify_dll.py --dll provider/host/build_lite_vega_opt/Release/amd_fidelityfx_upscaler_dx12.dll --json-out gpu_report.json
```

The script takes the weights from your DLL (hash-checked; it refuses to
continue on a mismatch), compiles our kernels, and links the DLL (auto-detecting
Visual Studio x64, or pass `--generator`). `--smoke` runs a CPU-only test of its
exports, and `verify_dll.py` runs the 12-case GPU verification matrix via
`ffx_oracle.exe`. Details: [`provider/host/README.md`](provider/host/README.md).

**Inspect a provider DLL** (read-only; it never loads or runs the DLL):

```powershell
python analysis/analyze_dlls.py --dll <some provider dll> --out <output dir>
```

**Benchmark and fuzz shaders** with the legacy D3D12 harness. You supply the
reference shaders and weights; see [`legacy/harness_d3d12/README.md`](legacy/harness_d3d12/README.md).

```powershell
cmake -S legacy/harness_d3d12 -B legacy/harness_d3d12/build -A x64
cmake --build legacy/harness_d3d12/build --config Release
python legacy/harness_d3d12/workloads/correctness_fuzz.py --stock <your stock.dxbc> --candidate <your candidate.dxbc> --trials 200
```

## What is not in git

To keep git history lean and provenance clean:

- No bulky compiled binaries (`*.dll`, `*.exe`, `*.pdb`, `*.dxbc`).
- No proprietary game captures or personal paths.
- Permissively licensed (MIT / CC0 / CC-BY) source code, scripts, and attributed
  reference fixtures are welcome (with large binary fixtures hosted in Releases
  rather than git).

Constants that AMD distributed under the MIT license (the FidelityFX SDK tree
and the 4.1.1 signed provider) may appear inside our reimplemented kernels, with
AMD's notice attached. [`NOTICE.md`](NOTICE.md) records the provenance.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for both contribution tracks:
submitting GPU verification/timing reports via `verify_dll.py`, or contributing
new per-GPU shader targets under `provider/shaders/targets/<arch>/`.
For autonomous optimization workflows, see [`AGENTS.md`](AGENTS.md) and
[`.agents/skills/fsr4-autoresearch/SKILL.md`](.agents/skills/fsr4-autoresearch/SKILL.md).

## License

MIT; see [`LICENSE`](LICENSE). AMD's copyright notice is retained there, as the
license requires. [`NOTICE.md`](NOTICE.md) covers third-party terms and credits
the community reverse-engineering work this project builds on.
