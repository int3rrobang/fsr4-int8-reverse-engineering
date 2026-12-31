# Open FSR 4 INT8: Run & Speed Up FSR 4 on Your GPU

An open-source, from-scratch rewrite of AMD's **FSR 4** AI upscaler shaders
(the fast 10-step **FSR 4.1.2 Lite** and the full 28-step **FSR 4.1.1 / 4.1.2**),
packaged into buildable DirectX 12 and Vulkan provider DLLs — the DX12 provider
`amd_fidelityfx_upscaler_dx12.dll` and the Vulkan provider
`amd_fidelityfx_upscaler_vk.dll` (plus an `amd_fidelityfx_vk.dll` alias), whose
Vulkan entry points are resolved dynamically via `VK_NO_PROTOTYPES` with no
static `vulkan-1` dependency — plus a built-in benchmark & optimization harness.

The goal is simple: **run FSR 4 on almost any DirectX 12 or Vulkan GPU** (AMD,
NVIDIA, or Intel — including older cards where AMD's file gives a black screen),
and **make it as fast as your specific graphics card allows** — starting with
exact wins (layout/LDS/wave/schedule) and freely exploring `inexact`/`approximate`
wins (e.g. FP16 accumulators, algebraic reductions) whenever they unlock real
speed and pass the V3 verification ladder.

> [!TIP]
> **Want to make FSR 4 faster on your own GPU? Just point a coding agent at this repo.**
>
> Give your coding agent (Claude Code, Codex, Antigravity, Cursor, `omp`, etc.)
> the repo URL — https://github.com/int3rrobang/fsr4-int8-reverse-engineering — and
> ask it to optimize FSR 4.1.2 Lite for your GPU.
>
> Everything it needs is already wired in: [`AGENTS.md`](AGENTS.md) and
> [`.agents/skills/fsr4-autoresearch/SKILL.md`](.agents/skills/fsr4-autoresearch/SKILL.md)
> carry the authoritative workflow — zero-VS bootstrap (`python autoresearch/bootstrap.py --install`),
> profiling and hill-climbing all 10 passes (zero game captures needed), and the
> V3 verification ladder (`verify_dll.py` across `legacy`/`dev`/`real`/`heldout`
> + HDR-FLIP) that gates every candidate at its declared `accuracy_tier` in
> `target.json`. That workflow is how we achieved the **2× speedup on Vega 8** below!

### Why this exists

- **Clean-room open HLSL for Windows AMD Vega — running ~2× faster:**
  AMD's official FSR 4 DLL produces a black screen on Windows Vega / GCN5 cards
  due to a driver shader bug. Our rewrite fixes it cleanly, and our Vega-tuned
  shaders run **~2× faster** (**2.68× at 720p**) while producing the **exact same
  image, byte for byte**.
- **Faster on other GPUs too — and easy to tune for yours:**
  Even the generic build (`--target generic`) includes cross-GPU memory and
  thread-layout wins. Adding a custom target for a new card (RDNA 1/2/3, RTX,
  Intel Arc, etc.) is just dropping a folder into `provider/shaders/targets/<arch>/`.
- **Clean & self-contained:**
  No bulky AMD DLLs or proprietary game captures are stored in git. You point
  the build script at your own copy of AMD's official FSR 4 DLL to extract the
  trained network weights; everything else compiles from open HLSL in seconds.

Independent research. Not affiliated with, endorsed by, or supported by AMD,
NVIDIA, or Intel. Nearly all of the code and optimizations were produced by AI
coding agents under human direction.

---

## Performance & Modes

Optimized for older and non-FP8 GPUs (AMD GCN/Vega, NVIDIA Turing, and other
wave64/FP16-capable hardware) with these user-facing presets:

- **Default (Recommended for quality):** Near-exact reference quality with
  proper HDR/PQ and sharpening support — tuned packed-FP16 kernels instead of
  slow FP32 fallbacks.
- **Fast Grid (`fast_grid`, recommended performance mode, opt-in):** Runs PRE,
  the neural U-Net, and recurrent work on a 0.5× grid (`neural_grid=1`) while
  POST stays full-resolution. On Vega 8 it is **much faster with flat
  frame pacing: `5.94 ms`** with `ghost_guard=1` (`5.50 ms` with it off) vs
  `10.4 ms` (`13.4 ms` on fast pans) for `adaptive_checkerboard`, and `37.9 ms`
  sustained TDP vs `45.7 ms` normal / `57.0 ms` fast-pan fallback — **zero
  fast-pan fallback spike**. It is an honest speed mode: under
  [`docs/QUALITY_RUBRIC.md`](docs/QUALITY_RUBRIC.md) Rubric v2 (ColorVideoVDP,
  real clips, 2026-12-31) `fast_grid` grades **D** (`cvvdp_jod_min` `7.51–7.62`,
  `< 8.0`), while the 1× default grades **A** (provisional). Against
  `mode3_adapt` it cuts worst-case Sponza HDR-FLIP by ~20% (`0.1788` vs
  `0.2226`) and matches or beats `t_mae` on all 4 clips (`0.0362` vs
  `0.0363` max); the historical Rubric v1 FovVideoVDP ladder graded it **B**
  vs **C** for `mode3_adapt` (kept in the folded v1 table). Select the
  `fast_grid` preset in `fsr4_lite.ini` or the OptiScaler **FSR4 Reimpl** tab,
  or set `FSR411_NEURAL_GRID=1` directly. Available on `vega-fast`,
  `generic` (DP4A, standard `t18`) and `fp32-exact` (FP32 matmul,
  `vega_fp32` `t18`); approximate tier, zero retraining. `hist_filter=1`
  (lap5 sharp history) is the default whenever
  `neural_grid=1`; `ghost_guard` is **default OFF (`0`)** everywhere and is
  strictly opt-in (`ghost_guard=1` / `FSR411_GHOST_GUARD=1`).
- **Adaptive Checkerboard (`adaptive_checkerboard`, legacy opt-in):** Refreshes
  half the screen tiles every frame and falls back to the full chain on fast
  camera turns. `fast_grid` supersedes `MODE=3` checkerboard for general use
  (faster, flatter pacing, lower motion FLIP, better worst-case Sponza
  HDR-FLIP and `t_mae`); keep
  `MODE=3` only if you specifically want its static-camera sharpness (higher
  static FovVideoVDP JOD on untrained stock weights, `9.19` vs `8.84` avg).
  Select the `adaptive_checkerboard` preset in `fsr4_lite.ini` or the
  OptiScaler **FSR4 Reimpl** tab, or set `FSR411_REUSE_MODE=3
  FSR411_CHECKER_ADAPT=1 FSR411_CHECKER_FEATHER=2`.

### Benchmark Spotlight: AMD Vega 8 (`gfx902`, 720p → 1080p)

<p align="center">
  <img src="docs/img/vega8-benchmark.svg" width="720" alt="FSR 4.1.2 Lite 1080p benchmark on AMD Vega 8: HelixSR 22.23 ms, Default 13.27 ms (1.68x faster), Performance MODE=3 10.35 ms (2.15x faster)">
</p>

<details>
<summary><strong>Full numbers, quality ladder & methodology</strong></summary>

Measured on AMD Radeon Vega 8 (Windows D3D12, 1280×720 → 1920×1080) in
`ffx_oracle` (4 warmup frames excluded, 5 alternating paired runs, p50 boosted
clock; sustained 15 W TDP: default 55.0 ms vs. exact reference 73.7 ms = **1.34×**).

| Provider / Mode | 1080p p50 | Speed vs. HelixSR | Legacy (14) | Dev (6) | Real HDR-FLIP (4) | Held-out (10) |
|---|---:|---:|:---:|:---:|:---:|:---:|
| HelixSR 3.4.1 (`HLX FSR 4`)\* | 22.23 ms | 1.00× | 11/14 | 2/6 | 0/4 | 7/10 |
| **Default (`5f46955`)** | **13.27 ms** | **1.68×** | **14/14** | **5/6** | **3/4** | **9/10** |
| **Fast Grid (`fast_grid` v2 + `ghost_guard=1`, opt-in, DX12)** | **5.94 ms** (`5.50 ms` guard off) | **3.74×** | 13/14 | 3/6 | 0/4 | 4/10 |
| **Vulkan (`--backend vk`, `vega-fast`, `fast_grid` / 1×)** | **5.70 ms** (`14.80 ms` 1×) | **3.90×** (`1.50×`) | 14/14 *(1×)* | 3/6 *(1×)* | 3/4 *(1×; 4/4 FLIP)* | — |
| **Performance (`MODE=3`, opt-in)** | **10.35 ms** | **2.15×** | 7/14 | 0/6 | 0/4 | 0/10 |
| Performance + adaptive guard (`MODE=3`, `ADAPT=1`, `FEATHER=2`) | 10.4 ms (13.4 ms fast pan) | 2.14× | 13/14 | 2/6 | 0/4 | 4/10 |

\* *HelixSR 3.4.1 falls back to FP32 on Vega; `HLX FSR 4 Full` outputs all zeros on Vega (~66 ms/frame). More GPU targets (e.g. NVIDIA Turing) will be added to this section as verified. Full logs: [`scorecards/`](docs/scorecards/README.md), [`QUALITY_RUBRIC.md`](docs/QUALITY_RUBRIC.md).*

**Fast Grid vs. Checkerboard:** under historical Rubric v1 (FovVideoVDP)
`fast_grid` graded **B** vs **C** for `mode3_adapt`; under Rubric v2
(ColorVideoVDP, real clips) it grades **D** (`cvvdp_jod_min` `7.51–7.62`) —
an honest speed mode. It cuts worst-case Sponza HDR-FLIP by ~20% (`0.1788` vs
`0.2226`), matches or beats `t_mae` on all 4 clips (`0.0362` vs `0.0363` max),
and has zero fast-pan fallback. `adaptive_checkerboard` keeps only its
static-camera sharpness edge (`real_0` static FLIP `0.038` vs `0.133`; avg
FovVideoVDP JOD `9.19` vs `8.84`).

Quality ladder: `verify_dll.py --tier approximate` against the exact `fp32-exact`
(alias `vega-opt`) reference (matrix = sanity + absolute bar). Timing: paired `ffx_oracle` `wall_ms`
per frame (4 warmup excluded, 5 alternating pairs, boosted clock; HelixSR exports
no debug timestamps, so all three use the same wall harness). The adaptive guard
switches to the full chain on fast pans (13.4 ms on `real_1`), which is why its
quality row rises while normal-motion clips stay at ~10.4 ms. `fast_grid` and
`MODE=3` rows use the rubric's 1080p Quality GPU timings; sustained 15 W TDP
pacing (grid `37.9 ms` vs checkerboard `45.7 ms` normal / `57.0 ms` fast-pan
fallback) is from [`VEGA_FAST_TRACK2_GRID_SCORECARD.md`](docs/scorecards/VEGA_FAST_TRACK2_GRID_SCORECARD.md).

#### Versus AMD's original 4.1.2 Lite baseline (Vega-patched, byte-exact)

<p align="center">
  <img src="docs/img/vega8-speedup.svg" width="760" alt="FSR 4.1.2 Lite frame time speedup chart on AMD Radeon Vega 8: 2.08x at 1080p locked, 1.94x at 1080p boost, 2.68x at 720p boost, 100% bit-exact">
</p>

| Test | Original baseline | Generic wins (`--target vega-fix`) | Vega-tuned (`--target fp32-exact`, alias `vega-opt`) | Speedup & Picture |
|---|---:|---:|---:|---|
| **1080p Quality — fixed GPU clock (`SetStablePowerState`)** | `64.70 ms` | — | **`31.11 ms`** | **`2.08×` faster (`-51.9%`)**, 0 changed bytes (`PRE` 2.13×, neural 1.57×, `POST` 2.70×) |
| **1080p Quality — full upscaler DLL (`ffx_oracle`, boost)** | `41.08 ms` | `30.24 ms` (`1.36×`) | **`21.16 ms`** | **`1.94×` faster (`-48.5%`)**, 100% bit-exact |
| **720p Quality — full upscaler DLL (`ffx_oracle`, boost)** | `26.82 ms` | `14.53 ms` (`1.85×`) | **`10.01 ms`** | **`2.68×` faster (`-62.7%`)**, 100% bit-exact |
| **Real game demo (Sponza, 1080p Quality, FG off)** | `121.14 ms` (`8.26 FPS`) | `111.31 ms` (`8.98 FPS`) | **`99.65 ms` (`10.03 FPS`)** | **`-21.5 ms` / `+21.4%` total FPS**, identical look (`q_corr = 1.000`) |
| **Real game demo (Sponza, 720p Quality, FG off)** | `93.97 ms` (`10.64 FPS`) | `81.85 ms` (`12.22 FPS`) | **`76.98 ms` (`12.99 FPS`)** | **`-17.0 ms` / `+22.1%` total FPS**, identical look (`q_corr = 1.000`) |

*Other GPUs (NVIDIA Turing+, AMD RDNA 2/3, Intel Arc) automatically inherit the
generic wins in `--target generic` (shared-memory input tiling in `POST` to cut
register spills, zero-waste threadgroups in `pass2`/`pass3`, and scaling middle
passes down at sub-1080p resolutions like 720p).*

</details>

---

## Supported GPUs & Targets

Any DirectX 12 **Shader Model 6.6** GPU can run and optimize these shaders;
the same targets also build for **Vulkan** (`--backend vk`, SPIR-V):

| GPU Family | Recommended Target | Status | Notes |
|---|---|---|---|
| **AMD Vega / GCN5** (`Vega 8`, `RX Vega 56/64`, `Renoir/Cezanne`) | `--target vega-fast` *(approximate, fastest)* · `--target fp32-exact` *(exact, aliases `vega-opt`, `vega_gfx9`)* · `--target vega-fix` *(legacy exact)* | **Measured & verified** (`gfx902`) | Clean-room open HLSL running cleanly on Windows Vega (`badexp=0`). `fp32-exact`: zero-DP4a portable SM6.x FP32 matmul, `~2×` faster, `0` mismatches ([`targets/fp32_exact/`](provider/shaders/targets/fp32_exact/README.md)). `vega-fast`: packed-FP16 approximate tier (`13.27 ms` default, Grade A prov., `5.94 ms` with `fast_grid` + `ghost_guard=1` (Grade D under Rubric v2), legacy `MODE=3` checkerboard `10.35 ms`; [`targets/vega_fast/`](provider/shaders/targets/vega_fast/README.md)). Builds for DX12 and Vulkan (`--backend vk`). `vega-fix`: legacy dot4 workaround, superseded. |
| **AMD RDNA 1** (`RX 5600/5700 XT`) | `--target fp32-exact` (alias `vega-opt`) or `--target vega-fix` *(legacy)* | **Ready to test** | Same lack of hardware `v_dot4_i32_i8` & Windows `amdxc64.dll` bug as Vega — reports & tuning PRs welcome! |
| **AMD RDNA 2 / 3 / 3.5** (`RX 6000/7000`, `Steam Deck`, `780M/890M`) | `--target generic` | **Supported (reports welcome)** | Uses native hardware `dot4add_i8packed` + folded LDS/wave wins. Great candidate for dedicated `targets/rdna2` / `targets/rdna3` tuning! |
| **NVIDIA GeForce** (`GTX 16xx`, `RTX 20xx–50xx`) | `--target generic` | **Supported** | Uses native hardware DP4A (`dot4add_i8packed`). Historical 4.1.1/4.0.2 GTX 1650 evidence is preserved in [`docs/evidence411/`](docs/evidence411/). |
| **Intel Arc / Xe** (`Alchemist`, `Battlemage`, `Meteor/Lunar Lake`) | `--target generic` | **Supported (reports welcome)** | Native SM 6.6 DP4A; reports & dedicated `targets/arc_xe/` optimizations welcome! |
| **AMD RDNA 4** (`RX 9000`) | *(Not for this repo)* | — | Uses AMD's native FP8 FSR 4 pipeline rather than INT8. |

### Which DLL do I download? (OptiScaler install paths)

Prebuilt DLLs are attached to [GitHub Releases](https://github.com/int3rrobang/fsr4-int8-reverse-engineering/releases).
Pick the archive for your GPU family:

| GPU family | Archive | Accuracy / Notes |
| --- | --- | --- |
| **NVIDIA** GTX 16xx / RTX 20xx–50xx, **AMD** RDNA 2/3/3.5, **Intel** Arc / Xe (Lite) | `fsr4-lite-generic.zip` | 100% bit-exact (DP4A) |
| **NVIDIA** GTX 16xx / RTX 20xx–50xx, **AMD** RDNA 2/3, **Intel** Arc (Full 4.1.1) | `fsr4-full-411-turing-dp4a.zip` | 100% bit-exact, TU117/Turing-tuned (exact-only, no .ini/plugin tab) |
| **AMD** RDNA 1 (RX 5000), Polaris, or Vega exact (Lite) | `fsr4-lite-fp32-exact.zip` | Universal FP32 (no DP4A), 100% bit-exact |
| **AMD** Vega / GCN5 — fastest (Lite) | `fsr4-lite-vega-fast.zip` | Approximate ([rubric](docs/QUALITY_RUBRIC.md): Grade A default (prov.), Grade D `fast_grid`) |

**Install:** put the provider DLL at `custom\fsr4-reimpl\ffx\amd_fidelityfx_upscaler_dx12.dll`
and select `fsr4-reimpl`; or use the ASI at `plugins\fsr4_reimpl.asi` with the
provider DLL at `plugins\fsr4_reimpl\amd_fidelityfx_upscaler_dx12.dll` and select
`FSR4 Reimpl`. `fsr4_lite.ini` goes next to the DLL. Vulkan providers build as
`amd_fidelityfx_upscaler_vk.dll` with an `amd_fidelityfx_vk.dll` convenience
alias; `fsr4_lite.ini` goes next to whichever provider DLL you load.

**No Python? Run the standalone GPU report bundle:** grab `fsr4-bench-<tag>.zip`
from the release, unzip, double-click `run_report.bat`, and paste the generated
`gpu_report.md` into a new Issue.

---

## Runtime Configuration & OptiScaler Plugin

The Lite provider reads runtime settings from four layers, highest priority first:

1. **`FSR411_*` environment variables** — always win deterministically:
   `FSR411_REUSE_MODE` (`0`/`1`/`3`), `FSR411_CHECKER_ADAPT`,
   `FSR411_CHECKER_ADAPT_LOG`, `FSR411_CHECKER_ADAPT_THR`,
   `FSR411_CHECKER_FEATHER`, `FSR411_FRAME_SKIP`, `FSR411_NEURAL_GRID`
   (`0`/`1`), `FSR411_GHOST_GUARD` (`0`/`1`).
2. **OptiScaler plugin tab** (`FSR4 Reimpl`, live in-memory overrides).
3. **`fsr4_lite.ini`** next to the provider DLL
   (`amd_fidelityfx_upscaler_dx12.dll` or `amd_fidelityfx_upscaler_vk.dll`;
   optional sidecar; never auto-created; last-write time polled every 60 frames
   and reloaded between frames).
4. **Defaults** — `default` preset, all lossy modes off.

Copy [`provider/host/fsr4_lite.ini.example`](provider/host/fsr4_lite.ini.example)
next to the DLL as `fsr4_lite.ini` to use it. Presets:
`default`, `reuse` (MV reuse, mode 1), `checkerboard` (mode 3),
`adaptive_checkerboard` (mode 3 + adaptive guard + feather 2), and
`fast_grid` (`neural_grid=1`, recommended performance mode). Per-knob keys
(`reuse_mode`, `checker_adapt`, `checker_feather`, `checker_adapt_thr`,
`frame_skip`, `neural_grid`, `ghost_guard`, `hist_filter`) override the preset.
With `fast_grid`, `hist_filter=1` (lap5 sharp history) is the default and
`ghost_guard` is **default off (`0`)**; `ghost_guard=1` remains an opt-in
trade-off (user testing found it worsens temporal stability, so keep it off
unless you know what you're doing). `fast_grid` blobs are compiled for
`generic` (DP4A, standard `t18`, `FSR411_NEURAL_GRID=ON`), `fp32-exact`
(FP32 matmul, `vega_fp32` `t18`) and `vega-fast` (packed FP16); checkerboard
blobs are compiled for `generic`, `fp32-exact`, and `vega-fast`. `vega-fix`,
`vega-fp16`, and Full 4.1.1 builds fall back
safely to the full chain if mode 3 or `fast_grid` is requested.

### OptiScaler install

- **Custom provider folder:** copy the DLL to
  `custom\fsr4-reimpl\ffx\amd_fidelityfx_upscaler_dx12.dll` and select
  `fsr4-reimpl` as the upscaler. The DLL also exports `OptiPluginInit`, so its
  **FSR4 Reimpl** tab appears under **PLUGINS** in the OptiScaler menu.
- **ASI plugin:** copy `fsr4_reimpl.asi` (built alongside the host tools or
  included in release archives) to OptiScaler's `plugins\` folder, set
  `LoadAsiPlugins=true` in `OptiScaler.ini`, and place
  `amd_fidelityfx_upscaler_dx12.dll` in `plugins\fsr4_reimpl\` or directly next
  to the `.asi`. The ASI registers `FSR4 Reimpl` as an FFX provider and
  forwards `OptiPluginInit` to the DLL for the plugin tab.
- The **FSR4 Reimpl** tab exposes Preset (including **Fast Grid (0.5x)**),
  Neural grid, Ghost guard, Adaptive guard, Feather, Adapt threshold, Frame
  skip, and Reset (back to `fsr4_lite.ini` / env / defaults). Checkerboard and
  fast-grid options are greyed out on targets that do not compile them, and
  active `FSR411_*` environment variables are shown as locks.

---

## Quick Start

**Prerequisites:** Windows 10/11, Visual Studio (2019 / 2022 / 2026 Build Tools),
CMake, `dxc` on `PATH` (DXC `1.9.2602.17` for pinned Full 4.1.1 builds), an
official AMD FSR 4 DLL, and AMD's MIT-licensed
[FidelityFX-SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK)
checkout (`Kits/FidelityFX/api/include` + `Kits/FidelityFX/upscalers/fsr4/`).

> [!NOTE]
> **Linux / Steam Deck & prebuilt DLLs:** You can cross-compile everything on
> Linux with `mingw-w64` and run it through Proton + `vkd3d-proton` — see
> [`docs/LINUX.md`](docs/LINUX.md). Precompiled DLLs for the common targets are
> published on [GitHub Releases](https://github.com/int3rrobang/fsr4-int8-reverse-engineering/releases).
>
> **No Python? Run the standalone GPU report bundle:** grab `fsr4-bench-<tag>.zip`
> from the release, unzip, double-click `run_report.bat`, and paste the generated
> `gpu_report.md` into a new Issue. It bundles `ffx_oracle.exe` plus the `generic`,
> `fp32-exact`, and `vega-fast` DLLs and needs only Windows PowerShell.

### 1. Build FSR 4.1.2 Lite (recommended — 10 passes, all 9 lanes)

```powershell
# List all builtin + plugin GPU targets:
python provider/scripts/build_412_lite_dll.py --list-targets

# Hardware-DP4A GPUs (NVIDIA Turing+/Ada, AMD RDNA2/3, Intel Arc):
python provider/scripts/build_412_lite_dll.py --target generic --dll <official_4.1.2_lite.dll> --ffx-sdk-root <SDK> --smoke

# Zero-DP4a portable FP32 matmul (100% bit-exact; aliases vega-opt / vega_gfx9 still work):
python provider/scripts/build_412_lite_dll.py --target fp32-exact --dll <official_4.1.2_lite.dll> --ffx-sdk-root <SDK> --smoke

# Vulkan providers (SPIR-V; emits amd_fidelityfx_upscaler_vk.dll + amd_fidelityfx_vk.dll alias):
python provider/scripts/build_412_lite_dll.py --backend vk --target vega-fast --dll <official_4.1.2_lite.dll> --ffx-sdk-root <SDK> --vk-smoke
python provider/scripts/build_412_lite_dll.py --backend vk --target generic --dll <official_4.1.2_lite.dll> --ffx-sdk-root <SDK> --vk-smoke
```

The Vulkan counterparts to the DX12 tools are `ffx_vk_oracle.exe` (headless
Vulkan 1.3 end-to-end verifier, run by `--vk-oracle`) and `ffx_vk_smoke.exe`
(CPU-only exports/query smoke check, run by `--vk-smoke`).

### 2. Verify accuracy & time every pass on your GPU

```powershell
python eval/verify_dll.py `
  --dll provider/host/build_lite_vega_opt/Release/amd_fidelityfx_upscaler_dx12.dll `
  --json-out gpu_report.json
```

`verify_dll.py` drives `ffx_oracle.exe` across the V3/V6 suites: `legacy` (14
synthetic cases: `1080p` / `720p` / `1055p` / `1440p` × Quality / UP / NativeAA /
DRS / AE / all 4 colourspaces), `dev` (6) and `heldout` (10) synthetic
generalization cases, and `real` (4 HDR-FLIP clips) — 34 cases with
`--suite all`. It checks `badexp=0` and grades each case against the declared
tier (`--tier exact|inexact|approximate`; `exact` compares hashes/bytes,
optionally against `--ref`), reports the 3-verdict ladder (sanity / target /
`--baseline` no-regression), and prints per-pass GPU timings in milliseconds. Reports carry
`report_schema_version: 1`, `git_sha`, `release_tag`, `target_id`, `pci_id`,
`driver_version`, `vram_mb`, `uma`, `stable_power_active`, `warmup_frames`,
`measured_frames`, and a deterministic `suite_hash` over the case list; pass
`--target`, `--stable-power`, `--git-sha`, and `--release-tag` as needed.
`tools/report/validate_report.py gpu_report.json --markdown` renders the summary table.
Vulkan providers are checked by the same script via `ffx_vk_oracle.exe` (the
Vulkan counterpart to `ffx_oracle.exe`), alongside the CPU-only
`ffx_vk_smoke.exe` check.
No Python installed? Use the release's `fsr4-bench-<tag>.zip` (`run_report.bat`)
instead.

### 3. Build FSR 4.1.1 / 4.1.2 Full (28 passes, pinned)

```powershell
python provider/scripts/build_411_dll.py --dll <official_4.1.1.dll> --ffx-sdk-root <SDK> --smoke
# Vulkan provider (SPIR-V; --full-412 stamps 4.1.2 Full):
python provider/scripts/build_411_dll.py --backend vk --full-412 --dll <official_4.1.1.dll> --ffx-sdk-root <SDK> --vk-smoke
# Add --vega-fix for bit-exact AMD Vega / RDNA1 Windows D3D12 support
```

*(Full 4.1.2 INT8 uses the same 28-pass graph and `t18` weights as 4.1.1; on our
live Vega 8 suite, Vega-patched 4.1.1 and 4.1.2 Full output 100% bit-identical
frames.)*

---

## Optimize for Your GPU (`autoresearch/`)

Want to push FSR 4 even faster on your card — or let a coding agent do it for you?

**Easiest path:** give your coding agent the repo URL (`https://github.com/int3rrobang/fsr4-int8-reverse-engineering`) and ask it to optimize FSR 4.1.2 Lite for your GPU — [`AGENTS.md`](AGENTS.md) and [`.agents/skills/fsr4-autoresearch/SKILL.md`](.agents/skills/fsr4-autoresearch/SKILL.md) carry the authoritative workflow.

- **Accuracy bar:** start with exact wins (layout/LDS/wave/schedule) and freely explore `inexact`/`approximate` wins (e.g. FP16 accumulators, algebraic reductions) whenever they unlock real speed and pass the V3 verification ladder (`verify_dll.py` across `legacy`/`dev`/`real`/`heldout` + HDR-FLIP); declare `accuracy_tier` honestly in `target.json`.
- **Human quickstart:** [`autoresearch/README.md`](autoresearch/README.md) — works with **zero game captures** using built-in structured synthetic fixtures across all 10 passes, with zero-VS setup via `python autoresearch/bootstrap.py --install` and graceful `--stable-power` fallback when Windows Developer Mode is off.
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
| [`provider/host/`](provider/host/README.md) | FFX-compatible DX12 provider C++ host code, CMake build, CPU smoke test (`ffx411_smoke`), and synthetic GPU verifier (`ffx_oracle`) |
| [`provider/vk/`](provider/vk/) | Vulkan 1.3 (SPIR-V) provider host with dynamic entry points (`VK_NO_PROTOTYPES`), CPU smoke (`ffx_vk_smoke`), and headless GPU verifier (`ffx_vk_oracle`) |
| [`provider/shaders/reimpl412_lite/`](docs/FSR412_LITE_NOTES.md) | Hardware-agnostic DP4A 10-pass **FSR 4.1.2 Lite** kernels (`1080/2160/4320 × Std/UP/DRS`) |
| [`provider/shaders/targets/`](provider/shaders/targets/fp32_exact/README.md) | Auto-discovered per-GPU shader targets (`target.json` + HLSL + hardware notes) |
| [`provider/shaders/reimpl411/`](provider/shaders/reimpl411/README.md) | Pinned 28-pass **FSR 4.1.1 / 4.1.2 Full** kernels (`FULL_K=1/2/4` for `1080/2160/4320`, 36 parameterized sources, `*_up/`, `kernel_pins.json`) |
| `provider/common/` | Backend-agnostic provider host code (`runtime_config`, OptiScaler plugin/ASI loader, `weight_slots`, `frame_policy`, `oracle_common`) |
| `provider/scripts/` | Builders (`build_412_lite_dll.py`, `build_411_dll.py`), codegen (`gen_*.py`), parallel DXC cache (`dxc_cache.py`), target scaffolder (`new_target.py`), and Vega DXIL auditor |
| [`eval/`](eval/) | GPU verification (`verify_dll.py`), OOD matrix evaluation (`eval_ood_matrix.py`), rubric grader (`grade_model.py`), probes, and correctness taxonomy |
| [`tools/report/`](tools/report/) | End-user standalone GPU report bundle (`run_report.bat`/`run_report.ps1`, `validate_report.py`, `fsr4-bench-README.txt`) |
| [`autoresearch/`](autoresearch/README.md) | D3D12 HLSL & pass-graph optimization loop (`chain_bench`, `eval.py`, `prepare_fixtures.py`, `pre_bench`, `post_bench`, `omp` hooks) |
| [`AGENTS.md`](AGENTS.md) & [`.agents/skills/`](.agents/skills/fsr4-autoresearch/SKILL.md) | Agent orientation and autonomous GPU kernel optimization skill |
| [`analysis/`](analysis/README.md) | Read-only PE/DXBC inspection utilities (never executes supplied DLLs) |
| [`docs/`](docs/README.md) | Verification evidence (`docs/evidence411/`), [`scorecards/`](docs/scorecards/README.md), [`FSR412_LITE_NOTES.md`](docs/FSR412_LITE_NOTES.md), [`VEGA8_DOT4_NOTES.md`](docs/VEGA8_DOT4_NOTES.md), [`LINUX.md`](docs/LINUX.md) (MinGW cross-build + Wine/Proton), and lab notebook |
| [`legacy/`](legacy/flywheel_tu117/README.md) | Archived 4.0.2 single-pass flywheel & D3D12 harness |

## Validation Summary & Limits

- **4.1.2 Lite (10 passes, all 9 lanes):** **100% bit-exact** vs Vega-patched official 4.1.2 Lite on 1080p Quality, Performance, Ultra Performance, AE, and DRS `f0` (`99.999%` / `78–91 dB` at 2160p); `--target fp32-exact` (alias `vega-opt`) matches `--target vega-fix` **100% bit-exact** across all 12 `ffx_oracle` modes and verified live in `FidelityFX_FSR.exe` (Sponza). See [`docs/FSR412_LITE_NOTES.md`](docs/FSR412_LITE_NOTES.md).
- **4.1.1 / 4.1.2 Full (28 passes):** 27/27 passes + AE verified byte-exact against AMD's containers (`1080/2160/4320` + UP `9/9` per class, [`docs/evidence411/`](docs/evidence411/)); live-tested in Cyberpunk 2077 via OptiScaler ([`411_cyberpunk_preset_matrix_20260907.json`](docs/evidence411/411_cyberpunk_preset_matrix_20260907.json)).
- **Colour modes (`NON_LINEAR`, `sRGB`, `PQ`):** clean-room PRE/POST colour permutations verified for distribution/temporal parity and `badexp=0`, not byte-compared against AMD containers.
- **Research software:** use in single-player / offline testing only; never use modified DLLs in games with anti-cheat.

## Repo Policy & License

- **MIT License** — see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md) (retaining AMD's MIT notice for constants derived from MIT-licensed FidelityFX files).
- **What stays out of git:** bulky compiled binaries (`*.dll`, `*.exe`, `*.pdb`, `*.dxbc`), proprietary game captures, and personal paths. Permissively licensed (MIT / CC0 / CC-BY) source code, scripts, and attributed fixtures are welcome (large binary fixtures belong in Releases).
- See [`CONTRIBUTING.md`](CONTRIBUTING.md) to submit GPU reports or new optimization targets.
