# Repository Guide (`AGENTS.md`)

Clean-room HLSL reimplementation, D3D12 FFX provider host, and kernel
autoresearch harness for AMD FSR 4.1.1 / 4.1.2 Full (28-pass) and
FSR 4.1.2 Lite (10-pass) INT8 upscalers.

## First Interaction With a User

Users opening this repo most often want to **profile, verify, or optimize FSR 4
for their own GPU**. Start by running silent preflight:

```powershell
python autoresearch/bootstrap.py --probe-only
```

Then recommend the best existing target (`--list-targets`) and offer to either:

1. Run a verification + per-pass timing report (`eval/verify_dll.py`), or
2. Launch an autoresearch optimization pass using
   [`.agents/skills/fsr4-autoresearch/SKILL.md`](.agents/skills/fsr4-autoresearch/SKILL.md)
   — using its **3-level setup prompt** (with **Level 2** as the recommended
   80/20 default) and `python autoresearch/bootstrap.py --install` so casual
   machines don't need Visual Studio or manual AMD DLL hunting to start
   (includes `vk_shader_stats` for live-driver register/spill/ISA stats on all
   vendors).

## Repository Map

- `provider/host/` — D3D12 C++ FFX provider host (`amd_fidelityfx_upscaler_dx12.dll`), CPU smoke test (`ffx411_smoke`), and GPU end-to-end synthetic verifier (`ffx_oracle`).
- `provider/common/` — Backend-agnostic host code shared by DX12 and Vulkan: runtime config, OptiScaler plugin/ASI loader, weight slots, frame policy, and oracle helpers.
- `provider/vk/` — Vulkan 1.3 (SPIR-V) provider host, CPU smoke test (`ffx_vk_smoke`), and GPU end-to-end verifier (`ffx_vk_oracle`).
- `provider/shaders/reimpl411/`, `reimpl411_up/` — Pinned Full 4.1.1 / 4.1.2 kernels, parameterized by `-DFULL_K=1|2|4` for 1080/2160/4320 (`kernel_pins.json`).
- `provider/shaders/reimpl412_lite/` — Hardware-agnostic DP4A 4.1.2 Lite kernels (canonical reference).
- `provider/shaders/targets/<arch>/` — Architecture-specific targets auto-discovered via `target.json` (`"pipeline": "full"|"both"` for Full 4.1.1, default `"lite"`). Put per-GPU hardware notes and compiler quirks inside each target's `README.md`, not here.
- `provider/scripts/` — Builders (`build_411_dll.py`, `build_412_lite_dll.py`), codegen (`gen_*.py`), parallel DXC cache (`dxc_cache.py`), target scaffolder (`new_target.py`), and Vega DXIL auditor.
- `eval/` — GPU verification (`verify_dll.py`), OOD matrix evaluation (`eval_ood_matrix.py`), rubric grading (`grade_model.py`), probes, clip builders, and correctness taxonomy.
- `tools/report/` — End-user standalone GPU report bundle (`run_report.bat`/`run_report.ps1`, `validate_report.py`, `fsr4-bench-README.txt`).
- `autoresearch/` — Hot-reload D3D12 pass-graph benchmark (`chain_bench/`), evaluator (`eval.py`), fixture generator (`prepare_fixtures.py`), zero-toolchain bootstrapper (`bootstrap.py`), live Vulkan driver stats (`vk_shader_stats/` + `profile_hlsl.py`), `omp` hook scripts (`measure.sh`, `checks.sh`), candidate `tracks/`, and `results/results.jsonl`.
- `analysis/` — Read-only PE/DXBC inspection utilities.
- `docs/` — Evidence records, architecture notes, and lab notebook.
- `legacy/` — Archived 4.0.2 TU117 tooling (do not mix new work here).

## Core Invariants

1. **Keep `reimpl412_lite/` hardware-agnostic.** Only promote optimizations that preserve standard `dot4add_i8packed` and the standard `t18` layout into `reimpl412_lite/`. Put architecture-specific rewrites (different `t18` layouts, non-DP4A math, vendor-specific scheduling) under `provider/shaders/targets/<arch>/` with a `target.json`.
2. **Do not break Full 4.1.1 pins.** `build_411_dll.py` fails closed against `provider/shaders/kernel_pins.json`.
3. **Three-tier accuracy policy (`exact` / `inexact` / `approximate`).** Start with exact wins (layout/LDS/wave/schedule), and freely explore `inexact`/`approximate` wins (e.g. FP16 accumulators, algebraic reductions) whenever they unlock real speed and pass the V3 verification ladder (`verify_dll.py` across `legacy`/`dev`/`real`/`heldout` + HDR-FLIP), declaring `accuracy_tier` honestly in `target.json`. `exact` means `0` mismatched bytes and `badexp=0`; `inexact` targets are first-class GPU targets when they pass the `psnr_db` / `max_abs_i8` / `signed_bias` / histogram gates and `badexp=0`; `approximate` targets require a `>=5%` speedup, the P1–P4 verification ladder, and mandatory visual side-by-side / real-scene proof in PRs. Never ship a kernel that fails its declared tier (`ffx_oracle` / `verify_dll.py` / `eval.py`).
4. **Repo hygiene & licensing.** Never commit proprietary game captures, personal paths/usernames, or bulky compiled binaries (`*.dll`, `*.exe`, `*.pdb`, `*.dxbc`, `*.bin` outside explicitly tracked fixtures). Permissively licensed (MIT / CC0 / CC-BY) source code, scripts, and attributed assets are welcome; host large binary fixtures in Releases rather than git history.
5. **Serialize live GPU runs.** Always acquire the cross-process lock (`autoresearch/.gpu.lock`, built into `eval.py` and `verify_dll.py`) before running GPU benchmarks or parallel subagents.

## Essential Commands

```powershell
# List available Lite targets (builtin + provider/shaders/targets/*/target.json)
python provider/scripts/build_412_lite_dll.py --list-targets

# Build FSR 4.1.2 Lite DLL + CPU smoke test (auto-detects Visual Studio x64)
python provider/scripts/build_412_lite_dll.py --target generic --dll <official_lite.dll> --ffx-sdk-root <SDK> --smoke

# Verify a built DLL on GPU across the V3/V6 suites (legacy 14 + dev 6 + real 4 HDR-FLIP + heldout 10) + per-pass timestamps
python eval/verify_dll.py --dll <built.dll> [--ref <ref.dll>] [--adapter <substr>] [--json-out report.json]
```

- **Graceful `--stable-power` fallback:** `--stable-power` never hard-fails. When Windows Developer Mode is off, `chain_bench` and `verify_dll.py` warn once and continue unlocked — lock a conservative clock with `nvidia-smi -lgc <MHz>` or use interleaved `--pairs 7` A/B instead.
- **V3 verification ladder:** `verify_dll.py --tier <exact|inexact|approximate>` runs `legacy` / `dev` / `real` / `heldout` plus HDR-FLIP on the 4 real clips, and grades against the target's declared `accuracy_tier`.

## Skills

- For kernel/pass-graph optimization loops, parallel GPU benchmarking, `omp /autoresearch` integration, and promoting a new GPU target, load [`.agents/skills/fsr4-autoresearch/SKILL.md`](.agents/skills/fsr4-autoresearch/SKILL.md).
