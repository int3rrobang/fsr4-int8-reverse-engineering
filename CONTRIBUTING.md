# Contributing

Contributions are welcome in two tracks — you don't even have to write shaders to help map performance across GPUs!

## Track 1: Submit a GPU Verification & Timing Report (No Shader Coding Needed)

If you have a D3D12 SM 6.6 GPU (AMD RDNA 1/2/3/4, Vega 56/64/VII, NVIDIA Turing/Ampere/Ada/Blackwell, Intel Arc, etc.):

1. Build the generic (or any relevant target) FSR 4.1.2 Lite DLL using your own copy of the official 4.1.2 Lite DLL and a FidelityFX-SDK checkout:
   ```powershell
   python provider/scripts/build_412_lite_dll.py --target generic --dll <official_lite.dll> --ffx-sdk-root <SDK> --smoke
   ```
2. Run the GPU verifier & per-pass timer (`ffx_oracle.exe` is built alongside `ffx411_smoke.exe`), optionally under the target's `--tier` (`exact` / `inexact` / `approximate`). Suites: `--suite legacy` (14 synthetic cases), `dev` (6), `heldout` (10), `real` (4 HDR-FLIP clips), or `all` (34). The JSON report auto-captures the GPU PCI ID, driver version, VRAM/UMA, OS/runtime and DXC version, plus `report_schema_version: 1`, `git_sha`, `release_tag`, `target_id`, `stable_power_active`, `warmup_frames`, `measured_frames`, and a deterministic `suite_hash` over the ordered case list:
   ```powershell
   python provider/scripts/verify_dll.py `
     --dll provider/host/build_lite_1080/Release/amd_fidelityfx_upscaler_dx12.dll `
     --target generic --stable-power `
     --json-out gpu_report.json
   ```
   **No Python installed?** Download `fsr4-bench-<tag>.zip` from the release, unzip, run `run_report.bat` (Windows PowerShell only), and attach the generated `gpu_report.md`.
3. Validate the report and generate a PR-ready Markdown table (also checks for leaked local paths, schema v1 fields, `suite_hash`, and tier/speedup compliance):
   ```powershell
   python provider/scripts/validate_report.py gpu_report.json --target generic --markdown
   ```
4. Open an Issue or PR sharing `gpu_report.json` and the summary table.

## Track 2: Contribute a Kernel Optimization or New GPU Target

Start with exact wins (layout/LDS/wave/schedule), and freely explore `inexact`/`approximate` wins (e.g. FP16 accumulators, algebraic reductions) whenever they unlock real speed and pass the V3 verification ladder (`verify_dll.py` across `legacy`/`dev`/`real`/`heldout` + HDR-FLIP); declare `accuracy_tier` honestly in `target.json`.

1. **Scaffold a new architecture-specific target in one command** (zero edits needed to build scripts or CI workflows — both `build_412_lite_dll.py` and GitHub Actions auto-discover `provider/shaders/targets/*/target.json`):
   ```bash
   python3 provider/scripts/new_target.py \
     --name rdna2-opt \
     --dir rdna2_gfx103 \
     --gpus "AMD Radeon RX 6600 (gfx1032)" \
     --tier exact \
     --copy-pass FFX_FSR4_PASS_2
   ```
   - `target.json` (`"schema": "fsr4_lite_target_v1"`, see [`provider/shaders/targets/vega_gfx9/target.json`](provider/shaders/targets/vega_gfx9/target.json), canonical name `fp32-exact`, aliases `vega-opt` / `vega_gfx9`) declares `"accuracy_tier": "exact" | "inexact" | "approximate"` and `"t18_layout": "std" | "vega_fp32" | "vega_fast"`.
   - **`release_default`:** scaffolded community/experimental targets default to `"release_default": false` — CI builds them, but `release-dlls.yml` ships only targets that explicitly opt in. Set `"release_default": true` only for verified shipping targets (builtins: `generic`, `fp32-exact`, `vega-fast`; non-release: `vega-fix` superseded, `vega-fp16` experimental).
   - Override HLSL files must support `LITE_K=1,2,4`, `LITE_UP=0,1`, `FFX_MLSR_COLORSPACE=0..3`, odd output heights, and NativeAA `1.0×`.
   - `README.md` records the target GPU(s), measured speedups, and any architecture-specific notes or compiler traps.
2. **Hardware-agnostic DP4A optimizations** that keep standard `dot4add_i8packed` and the 27 KB `t18` layout can go directly into `provider/shaders/reimpl412_lite/`.
3. **Run the fast CPU preflight before pushing** (~1 second, zero GPU required):
   ```bash
   python3 tests/preflight.py
   ```
   This runs `py_compile`, unit tests for `verify_dll.py` / `eval.py` / `dxc_cache.py` / `vega_dot4_dyn_dxil.py` / `correctness_taxonomy.py`, `target.json` contract checks, `kernel_pins.json` integrity, `mutation_test.py --check-anchors`, and repo-wide privacy/binary checks.
4. **Coding agents:** Point your agent at [`AGENTS.md`](AGENTS.md) and [`.agents/skills/fsr4-autoresearch/SKILL.md`](.agents/skills/fsr4-autoresearch/SKILL.md).

## PR Requirements

- **Accuracy tier:** Shipping targets must pass `provider/scripts/verify_dll.py` under their declared `--tier` (`matrix_passed=true`, `badexp=0`):
  - `exact` — `0` mismatched bytes vs baseline.
  - `inexact` — `psnr_db >= 48`, `|signed_bias| <= 0.005`, `q_corr >= 0.9999`, `p999_abs_diff <= 0.02`, `border_max_abs_diff <= 0.05`, plus temporal stability. First-class GPU target.
  - `approximate` — the V3/V6 **3-verdict ladder** (`sanity` / `target` / `--baseline` `no-regression`):
    - `sanity` (every case): `psnr_db >= 38`, `|signed_bias| <= 0.02`, `q_corr >= 0.995`, `q_resid <= 0.03`, `border_rmse <= max(2.5 * interior_rmse, 0.015)`, `border_p99_mulaw <= 0.08`, `nan_inf_count == 0`, temporal growth `<= 2.0x` on `temporal_mv_1080` (`border_max_rel` and `border_p99_rel` remain emitted as diagnostics).
    - `target` (absolute bar): the per-case gate above on every case of the suite.
    - `no-regression`: `--baseline <ref_report.json>` per-case metric envelope must not regress against the recorded baseline.
    - A `>= 5%` speedup, **mandatory visual side-by-side / real-scene comparison**, and HDR-FLIP on the 4 real clips (`--suite real`: `inexact` `flip_mean <= 0.035`, `flip_p99 <= 0.12`; `approximate` `flip_mean <= 0.065`, `flip_p99 <= 0.20`, aligned with Grade A in `docs/QUALITY_RUBRIC.md`).
- **Environment metadata (required in reports and PRs):** GPU name **and PCI ID** (`0xVVVV:0xDDDD`), **driver version** (`a.b.c.d`), **VRAM / UMA**, **OS / runtime** (Windows build, or Linux + Mesa / Proton / `vkd3d-proton`), **DXC version** (`dxc --version`), **stable-power state** (`stable_power_active`; `--stable-power` warns and continues unlocked when Developer Mode is off), **warmup / measured frames** (`warmup_frames` = per-case unmeasured warmup, `measured_frames` = total readback frames across correctness cases), and the **clock regime** (>= 4 warmup frames excluded, paired alternating A/B runs, boosted vs. sustained TDP). `ffx_oracle --json` and `verify_dll.py` capture the hardware fields automatically; `validate_report.py --markdown` prints them.
- **Default targets vs. opt-in lossy modes:** A target's default configuration must pass its declared tier. Experimental lossy modes (`reuse_mode=1/3`, `checker_adapt`, `frame_skip`, via `fsr4_lite.ini`, the OptiScaler **FSR4 Reimpl** tab, or `FSR411_*` env vars) must stay **default off**, be clearly labelled lossy, and report their full ladder grade plus HDR-FLIP numbers on the real clips when promoted. Opt-in checkerboard (`reuse_mode=3` / `adaptive_checkerboard`) is compiled for `generic`, `fp32-exact`, and `vega-fast`; targets without checker blobs (`vega-fix`, `vega-fp16`, Full 4.1.1) must clamp mode 3 back to the untouched full chain rather than dispatch missing blobs. Runtime precedence is `FSR411_*` env > plugin tab > `fsr4_lite.ini` > defaults (`provider/host/fsr4_lite.ini.example`); see [`provider/host/README.md`](provider/host/README.md) for the plugin/ASI build and install details.
- **Full 4.1.1 integrity:** Do not break `provider/shaders/kernel_pins.json` or `ffx411_smoke`. The Full kernels are parameterized by `-DFULL_K=1|2|4`; higher-class pins are keyed with `@2160` / `@4320`.
- **Licensing & repo hygiene:**
  - All new code must carry `SPDX-License-Identifier: MIT` (retaining AMD's MIT notice where derived from MIT-licensed FidelityFX files).
  - Do not commit bulky compiled binaries (`*.dll`, `*.exe`, `*.pdb`, `*.dxbc`), proprietary game captures, or personal absolute paths/usernames.
  - Permissively licensed (MIT / CC0 / CC-BY) reference scripts and attributed assets are welcome; large binary fixtures should be hosted in Releases rather than git history.
