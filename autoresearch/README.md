# FSR 4 Autoresearch (v2 — D3D12 HLSL & Pass-Graph Optimization)

## AI-Agent Starter Prompt

Copy the single block below into Claude Code / Cursor / Codex / Antigravity (or
any coding agent). It is self-contained — you do **not** need to clone the repo
or run Python scripts by hand first.

```text
You are helping me run and optimize the clean-room FSR 4 INT8 project at
https://github.com/int3rrobang/fsr4-int8-reverse-engineering on my Windows GPU.
Goal: build, profile, and optimize FSR 4.1.2 Lite (the 10-pass upscaler) on MY
GPU, keeping output 100% bit-exact by default.

1. Clone the repo (or use the current checkout) and read AGENTS.md plus
   .agents/skills/fsr4-autoresearch/SKILL.md before changing anything.
2. Probe my machine: run `python autoresearch/bootstrap.py --probe-only`.
   If tools or fixtures are missing, run `python autoresearch/bootstrap.py --install`
   (add `--with-rga` on AMD Windows; `--enable-dev-mode` is optional and only
   enables --stable-power). Never hard-fail if Windows Developer Mode is off.
3. Start hill-climbing immediately with `autoresearch/eval.py` against the
   `.fixtures/` that Step 2 generated for `chain_bench.exe` (for example
   `--baseline autoresearch/tracks/lite_1080_exact/chain.template.json --fixtures-dir .fixtures --all-fixtures --stable-power --pairs 5`).
   No Visual Studio, `build_412_lite_dll.py`, or manually-sourced stock DLL is
   needed to begin: `bootstrap.py --install` already fetched the official
   `FidelityFX-SDK v2.4.0` signedbin DLL to
   `.tools/ffx-sdk/amd_fidelityfx_upscaler_dx12.dll`.
4. Enforce the bit-exact gate while iterating: keep the baseline chain template
   bit-exact, and promote only verified wins into
   `provider/shaders/targets/<arch>/`.
5. Only at the end, when promoting a winner, pick my shipping target from the
   README "Which DLL do I download?" table (`generic` for NVIDIA Turing+ /
   AMD RDNA 2/3+ / Intel Arc; `fp32-exact` for AMD RDNA 1 / Polaris / Vega exact;
   `vega-fast` for AMD Vega/GCN5 fastest) and build + verify it:
   `python provider/scripts/build_412_lite_dll.py --target <target> --dll .tools/ffx-sdk/amd_fidelityfx_upscaler_dx12.dll --ffx-sdk-root <sparse FidelityFX-SDK v2.4.0 checkout> --smoke`
   (or submit the HLSL PR and let CI build it). Then run
   `python provider/scripts/verify_dll.py --dll <built dll> --target <target> --json-out gpu_report.json`
   which must pass all 14 legacy cases with `--tier exact` (0 mismatched bytes)
   unless I explicitly approve an approximate target; `--stable-power` is optional.
   Validate with `python provider/scripts/validate_report.py gpu_report.json --markdown`.
6. Report the final speedup, per-case pass counts, the validated gpu_report.json
   summary table, and any blockers. Never use modified DLLs in games with
   anti-cheat; this is research software for single-player/offline testing.
```

Workspace for direct HLSL → DXC → D3D12 kernel and pass-graph optimization across
FSR 4.1.2 Lite (and Full 4.1.1/4.1.2) on any DirectX 12 SM 6.6 GPU.

- **Zero DLL relink per edit:** hot-loads compiled DXBC pass graphs via `chain_bench.exe` with content-hash DXC caching (`.dxbc_cache/`).
- **Supports pass fusion:** grades end-to-end chain outputs rather than frozen intermediate passes.
- **Rigorous timing:** D3D12 per-pass GPU timestamps, interleaved A/B pairs (`paired_t_stat`), optional `SetStablePowerState(TRUE)` clock-locking, and cross-process `.gpu.lock` serialization for parallel agents.
- **Zero game captures required:** `prepare_fixtures.py`, `pre_bench`, and `post_bench` all support built-in structured synthetic inputs (and optionally accept permissively licensed or local real-scene frames).

## Quick Start

### Fast Path (Zero Visual Studio / CMake — Python 3 Only)

```powershell
python autoresearch/bootstrap.py --probe-only      # detect GPU, Developer Mode & profilers
python autoresearch/bootstrap.py --install         # fetch prebuilt chain_bench, vk_shader_stats, dxc & synthetic fixtures (add --with-rga on AMD Windows)
python autoresearch/bootstrap.py --enable-dev-mode # optional: opt-in UAC prompt to enable Developer Mode for --stable-power
```

Then jump straight to Step 3 with `--fixtures-dir .fixtures`.

### Manual / Local Build Path

1. **Build `chain_bench.exe`:**
   ```powershell
   cmake -S autoresearch/chain_bench -B autoresearch/chain_bench/build -A x64
   cmake --build autoresearch/chain_bench/build --config Release
   ```
2. **Prepare local disposable fixtures** (outside the repo; add `--expand-fp32` for Vega FP32 tracks, or `--pre-u11` for a real-scene dump):
   ```powershell
   python autoresearch/prepare_fixtures.py --dll <official_4.1.2_lite.dll> --out-dir <fixtures_dir>
   ```
3. **Profile baseline or A/B test a candidate:**
   ```powershell
   python autoresearch/eval.py `
     --baseline autoresearch/tracks/lite_1080_exact/chain.template.json `
     --candidate autoresearch/tracks/lite_1080_exact_w2/chain.template.json `
     --fixtures-dir <fixtures_dir> --all-fixtures --stable-power --pairs 5
   ```
   *(Enable Windows Developer Mode for `--stable-power` — e.g. `python autoresearch/bootstrap.py --enable-dev-mode` — or use `nvidia-smi -lgc <MHz>` on NVIDIA. If `--stable-power` is unavailable, `chain_bench` and `eval.py` warn once and keep running unlocked. Pass `--adapter <substring>` on multi-GPU systems.)*
4. **Promote winners** into `provider/shaders/targets/<arch>/` (see [`CONTRIBUTING.md`](../CONTRIBUTING.md) and [`.agents/skills/fsr4-autoresearch/SKILL.md`](../.agents/skills/fsr4-autoresearch/SKILL.md)) and verify end-to-end with `provider/scripts/verify_dll.py`.

### Live-driver proxy stats (`vk_shader_stats`)

Before touching the GPU, get live-driver register/spill/shared-memory/subgroup stats from the Vulkan driver's `VK_KHR_pipeline_executable_properties` (all vendors, no SDK):

```powershell
python autoresearch/vk_shader_stats/profile_hlsl.py provider/shaders/reimpl412_lite/lite_pass1.hlsl `
  -E fsr4_model_v07_fp8_no_scale_pass1 -T cs_6_6 -D LITE_K=1 [--enable-16bit-types] [--dump-ir out_dir]
```

See [`vk_shader_stats/README.md`](vk_shader_stats/README.md) for build steps, sanity notes vs RGA, and SPIR-V limitations.

## `omp /autoresearch` Hooks

`eval.py --omp-metrics` prints `METRIC <name>=<value>` lines compatible with `oh-my-pi`'s `/autoresearch` loop. Starter templates live in [`measure.sh`](measure.sh) and [`checks.sh`](checks.sh).

## Layout

- `chain_bench/` — Hot-reload D3D12 pass-graph runner & interleaved A/B timestamp harness (`chain_bench.exe`)
- `eval.py` — Parallel cached DXC compiler, GPU lock arbiter, A/B evaluator, and ledger recorder
- `prepare_fixtures.py` — Carves `t18` and generates structured/random/zero synthetic fixtures (plus optional `--expand-fp32` / `--pre-u11`)
- `bootstrap.py` — Zero-toolchain preflight + installer (`.tools/`, `.fixtures/`, optional portable RGA)
- `vk_shader_stats/` — Self-contained Vulkan `VK_KHR_pipeline_executable_properties` stats dumper (`profile_hlsl.py` HLSL → SPIR-V → JSON stats/ISA)
- `measure.sh`, `checks.sh` — Starter hooks for `omp /autoresearch`
- `tracks/` — Candidate shader/graph tracks (`lite_1080_pre/pre_bench`, `lite_1080_post/post_bench`, `lite_1080_exact_w2`, `lite_1080_winograd`, `lite_1080_weight_analysis`, etc.)
- `results/` — Append-only `results.jsonl` experiment ledger
