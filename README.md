# Open FSR 4 INT8: Clean-Room Shaders & GPU Optimization

Clean-room HLSL reimplementation of AMD's **FSR 4.1.2 Lite** (10-pass) and
**FSR 4.1.1 / 4.1.2 Full** (28-pass) INT8 upscalers, packaged into a buildable
DirectX 12 FFX provider DLL plus an autonomous HLSL & pass-graph optimization
suite (`autoresearch/`).

- **Works on AMD Vega / GCN5 on Windows** — to our knowledge the first open
  FSR 4 provider with full bit-exact Windows Vega support (fixing the
  `amdxc64.dll` `dot4` black-screen miscompile) *and* a dedicated Vega target
  that runs **~2× faster** than Vega-patched stock shaders while remaining
  **100% bit-exact**.
- **Built for cross-GPU speedups** — canonical hardware-DP4A kernels
  (`--target generic`) include folded structural optimizations (cooperative LDS
  MuLaw tile, zero-waste `[numthreads(32,2,1)]`, dynamic sub-class dispatch),
  and plugin GPU targets (`provider/shaders/targets/<arch>/target.json`) let
  anyone optimize and contribute kernels for their own card.
- **Zero proprietary binaries in git** — you supply your own official AMD DLL
  and MIT FidelityFX-SDK checkout; the builder carves & hash-checks the network
  weights (`t18`), compiles our clean-room HLSL in seconds via a parallel DXC
  cache, and verifies the built DLL on your GPU.

Independent research. Not affiliated with, endorsed by, or supported by AMD,
NVIDIA, or Intel. Nearly all of the work was done by AI coding agents under
human direction.

---

## Headline Speedups (100% Bit-Exact)

Measured on **AMD Radeon Vega 8 (`gfx902`)** against our Vega-patched 4.1.2 Lite
baseline (which matches Vega-patched official AMD 4.1.2 Lite **100.000000%
bit-exact**, `0` mismatched bytes at 1080p):

| Benchmark | Baseline (`old_vfix`) | Generic DP4A wins (`--target vega-fix`) | Vega target (`--target vega-opt`) | Gain & Parity |
|---|---:|---:|---:|---|
| **1080p Quality — standalone locked-clock (`SetStablePowerState`)** | `64.70 ms` | — | **`31.11 ms`** | **`2.08×` (`-51.9%`)**, 0 mismatches (`PRE` 2.13×, `pass1..3` 1.57×, `POST` 2.70×) |
| **1080p Quality — full 9-pass DLL (`ffx_oracle`, boost)** | `41.08 ms` | `30.24 ms` (`1.36×`) | **`21.16 ms`** | **`1.94×` (`-48.5%`)**, 100% bit-exact (`0` mismatches) |
| **720p Quality — full 9-pass DLL (`ffx_oracle`, boost)** | `26.82 ms` | `14.53 ms` (`1.85×`) | **`10.01 ms`** | **`2.68×` (`-62.7%`)**, 100% bit-exact (`0` mismatches) |
| **Live Sponza 1080p Quality (`1280×703 → 1920×1055`, FG off)** | `121.14 ms` (`8.26 FPS`) | `111.31 ms` (`8.98 FPS`) | **`99.65 ms` (`10.03 FPS`)** | **`-21.5 ms` / `+21.4%` total FPS**, `q_corr = 1.000`, `badexp = 0` |
| **Live Sponza 720p Quality (`853×480 → 1280×720`, FG off)** | `93.97 ms` (`10.64 FPS`) | `81.85 ms` (`12.22 FPS`) | **`76.98 ms` (`12.99 FPS`)** | **`-17.0 ms` / `+22.1%` total FPS**, `q_corr = 1.000`, `badexp = 0` |

*Generic DP4A GPUs (NVIDIA Turing+, AMD RDNA 2/3, Intel Arc) automatically get
the folded hardware-agnostic wins in `--target generic` (cooperative 24×25 LDS
MuLaw tile eliminating `tile[4][4]` VGPR spilling in `POST`, `[numthreads(32,2,1)]`
eliminating 6.25% idle tail lanes in `pass2`/`pass3`, AoS `uint4` LDS in `pass1`,
and dynamic sub-class dispatch scaling).*

---

## Supported GPUs & Targets

Any DirectX 12 **Shader Model 6.6** GPU can run and optimize these shaders:

| GPU Family | Recommended Target | Status | Notes |
|---|---|---|---|
| **AMD Vega / GCN5** (`Vega 8`, `RX Vega 56/64`, `Renoir/Cezanne`) | `--target vega-opt` *(or `--target vega-fix`)* | **Measured & verified** (`gfx902`) | First open provider running cleanly on Windows Vega (`badexp=0`). Replaces software-emulated `dot4` with exact FP32 FMA (`~2×` faster, `0` mismatches). See [`targets/vega_gfx9/`](provider/shaders/targets/vega_gfx9/README.md). |
| **AMD RDNA 1** (`RX 5600/5700 XT`) | `--target vega-opt` or `--target vega-fix` | **Ready to test** | Same lack of hardware `v_dot4_i32_i8` & Windows `amdxc64.dll` bug as Vega — reports & tuning PRs welcome! |
| **AMD RDNA 2 / 3 / 3.5** (`RX 6000/7000`, `Steam Deck`, `780M/890M`) | `--target generic` | **Supported (reports welcome)** | Uses native hardware `dot4add_i8packed` + folded LDS/wave wins. Great candidate for dedicated `targets/rdna2` / `targets/rdna3` tuning! |
| **NVIDIA GeForce** (`GTX 16xx`, `RTX 20xx–50xx`) | `--target generic` | **Supported** | Uses native hardware DP4A (`dot4add_i8packed`). Historical 4.1.1/4.0.2 GTX 1650 evidence is preserved in [`docs/evidence411/`](docs/evidence411/). |
| **Intel Arc / Xe** (`Alchemist`, `Battlemage`, `Meteor/Lunar Lake`) | `--target generic` | **Supported (reports welcome)** | Native SM 6.6 DP4A; reports & dedicated `targets/arc_xe/` optimizations welcome! |
| **AMD RDNA 4** (`RX 9000`) | *(Not for this repo)* | — | Uses AMD's native FP8 FSR 4 pipeline rather than INT8. |

---

## Quick Start

**Prerequisites:** Windows 10/11, Visual Studio (2019 / 2022 / 2026 Build Tools),
CMake, `dxc` on `PATH` (DXC `1.9.2602.17` for pinned Full 4.1.1 builds), an
official AMD FSR 4 DLL, and AMD's MIT-licensed
[FidelityFX-SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK)
checkout (`Kits/FidelityFX/api/include` + `Kits/FidelityFX/upscalers/fsr4/`).

### 1. Build FSR 4.1.2 Lite (recommended — 10 passes, all 9 lanes)

```powershell
# List all builtin + plugin GPU targets:
python provider/scripts/build_412_lite_dll.py --list-targets

# Hardware-DP4A GPUs (NVIDIA Turing+/Ada, AMD RDNA2/3, Intel Arc):
python provider/scripts/build_412_lite_dll.py --target generic --dll <official_4.1.2_lite.dll> --ffx-sdk-root <SDK> --smoke

# AMD Vega / GCN5 (fastest — ~2x speedup, 100% bit-exact, zero dot4):
python provider/scripts/build_412_lite_dll.py --target vega-opt --dll <official_4.1.2_lite.dll> --ffx-sdk-root <SDK> --smoke
```

### 2. Verify bit-exactness & time every pass on your GPU

```powershell
python provider/scripts/verify_dll.py `
  --dll provider/host/build_lite_vega_opt/Release/amd_fidelityfx_upscaler_dx12.dll `
  --json-out gpu_report.json
```

`verify_dll.py` drives `ffx_oracle.exe` across a 12-case matrix (`1080p` / `720p`
/ `1055p` / `1440p` × Quality / UP / NativeAA / DRS / AE / all 4 colourspaces),
checks `badexp=0` and exact hashes (optionally byte-comparing against `--ref`),
and prints per-pass GPU timings in milliseconds.

### 3. Build FSR 4.1.1 / 4.1.2 Full (28 passes, pinned)

```powershell
python provider/scripts/build_411_dll.py --dll <official_4.1.1.dll> --ffx-sdk-root <SDK> --smoke
# Add --vega-fix for bit-exact AMD Vega / RDNA1 Windows D3D12 support
```

*(Full 4.1.2 INT8 uses the same 28-pass graph and `t18` weights as 4.1.1; on our
live Vega 8 suite, Vega-patched 4.1.1 and 4.1.2 Full output 100% bit-identical
frames.)*

---

## Optimize for Your GPU (`autoresearch/`)

Want to push FSR 4 even faster on your card — or let a coding agent do it for you?

- **Human quickstart:** [`autoresearch/README.md`](autoresearch/README.md) (works with **zero game captures** using built-in structured synthetic fixtures across all 10 passes).
- **Coding agents:** Point your agent (Antigravity, Claude Code, Codex, `omp`, Cursor) at [`AGENTS.md`](AGENTS.md) and [`.agents/skills/fsr4-autoresearch/SKILL.md`](.agents/skills/fsr4-autoresearch/SKILL.md) — includes `omp /autoresearch` hooks (`measure.sh`, `checks.sh`), cross-process GPU locking (`.gpu.lock`), and Windows/Linux clock-control guides for AMD, Intel Arc, and NVIDIA.
- **Contribute your speedup or GPU report:** Drop a new plugin target into `provider/shaders/targets/<arch>/` (`target.json` + HLSL + `README.md`) — `build_412_lite_dll.py` auto-discovers it with zero build-script edits — or submit a `verify_dll.py` JSON report. See [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## How an FSR 4 Frame Works

```mermaid
flowchart LR
  in["game inputs<br/>color, depth, motion,<br/>exposure, history"] --> AE["AE<br/>(optional)"]
  AE --> PRE
  in --> PRE["PRE<br/>reproject + pack<br/>network input"]
  PRE --> NN["INT8 U-Net<br/>Lite: 3 neural + 4 epi<br/>Full: 12 neural + 13 epi"]
  NN --> POST["POST<br/>filter + blend<br/>into output"]
  POST --> RCAS["RCAS sharpen<br/>(optional)"]
  RCAS --> out["upscaled frame"]
```

---

## Repository Layout

| Path | What it is |
|---|---|
| [`provider/host/`](provider/host/README.md) | FFX-compatible provider C++ host code, CMake build, CPU smoke test (`ffx411_smoke`), and synthetic GPU verifier (`ffx_oracle`) |
| [`provider/shaders/reimpl412_lite/`](docs/FSR412_LITE_NOTES.md) | Hardware-agnostic DP4A 10-pass **FSR 4.1.2 Lite** kernels (`1080/2160/4320 × Std/UP/DRS`) |
| [`provider/shaders/targets/`](provider/shaders/targets/vega_gfx9/README.md) | Auto-discovered per-GPU shader targets (`target.json` + HLSL + hardware notes) |
| [`provider/shaders/reimpl411/`](provider/shaders/reimpl411/README.md) | Pinned 28-pass **FSR 4.1.1 / 4.1.2 Full** kernels (`1080/2160/4320`, `*_up/`, `kernel_pins.json`) |
| `provider/scripts/` | Builders (`build_412_lite_dll.py`, `build_411_dll.py`), parallel DXC cache (`dxc_cache.py`), GPU verifier (`verify_dll.py`), Vega DXIL auditor |
| [`autoresearch/`](autoresearch/README.md) | D3D12 HLSL & pass-graph optimization loop (`chain_bench`, `eval.py`, `prepare_fixtures.py`, `pre_bench`, `post_bench`, `omp` hooks) |
| [`AGENTS.md`](AGENTS.md) & [`.agents/skills/`](.agents/skills/fsr4-autoresearch/SKILL.md) | Agent orientation and autonomous GPU kernel optimization skill |
| [`analysis/`](analysis/README.md) | Read-only PE/DXBC inspection utilities (never executes supplied DLLs) |
| [`docs/`](docs/README.md) | Verification evidence (`docs/evidence411/`), [`FSR412_LITE_NOTES.md`](docs/FSR412_LITE_NOTES.md), [`VEGA8_DOT4_NOTES.md`](docs/VEGA8_DOT4_NOTES.md), and lab notebook |
| [`legacy/`](legacy/flywheel_tu117/README.md) | Archived 4.0.2 single-pass flywheel & D3D12 harness |

## Validation Summary & Limits

- **4.1.2 Lite (10 passes, all 9 lanes):** **100% bit-exact** vs Vega-patched official 4.1.2 Lite on 1080p Quality, Performance, Ultra Performance, AE, and DRS `f0` (`99.999%` / `78–91 dB` at 2160p); `--target vega-opt` matches `--target vega-fix` **100% bit-exact** across all 12 `ffx_oracle` modes and verified live in `FidelityFX_FSR.exe` (Sponza). See [`docs/FSR412_LITE_NOTES.md`](docs/FSR412_LITE_NOTES.md).
- **4.1.1 / 4.1.2 Full (28 passes):** 27/27 passes + AE verified byte-exact against AMD's containers (`1080/2160/4320` + UP `9/9` per class, [`docs/evidence411/`](docs/evidence411/)); live-tested in Cyberpunk 2077 via OptiScaler ([`411_cyberpunk_preset_matrix_20260907.json`](docs/evidence411/411_cyberpunk_preset_matrix_20260907.json)).
- **Colour modes (`NON_LINEAR`, `sRGB`, `PQ`):** clean-room PRE/POST colour permutations verified for distribution/temporal parity and `badexp=0`, not byte-compared against AMD containers.
- **Research software:** use in single-player / offline testing only; never use modified DLLs in games with anti-cheat.

## Repo Policy & License

- **MIT License** — see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md) (retaining AMD's MIT notice for constants derived from MIT-licensed FidelityFX files).
- **What stays out of git:** bulky compiled binaries (`*.dll`, `*.exe`, `*.pdb`, `*.dxbc`), proprietary game captures, and personal paths. Permissively licensed (MIT / CC0 / CC-BY) source code, scripts, and attributed fixtures are welcome (large binary fixtures belong in Releases).
- See [`CONTRIBUTING.md`](CONTRIBUTING.md) to submit GPU reports or new optimization targets.
