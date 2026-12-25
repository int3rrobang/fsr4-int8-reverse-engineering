---
name: fsr4-autoresearch
description: Run rigorous, GPU-serialized HLSL and pass-graph optimization loops for FSR 4 (4.1.2 Lite and 4.1.1) on any D3D12 GPU, integrate with omp /autoresearch, and promote verified winners into provider/shaders/targets/<arch>/.
---

# FSR 4 Autoresearch Skill

Use this skill when optimizing FSR 4 HLSL kernels or pass graphs for a target GPU, running parallel optimization tracks, or promoting a verified winner into a buildable provider target.

Read the target's own `provider/shaders/targets/<arch>/README.md` (if one already exists) for GPU-specific microarchitecture notes and compiler quirks before writing candidates.

## 0. Setup & Profiling Ladder (Local Agent Protocol)

### 0. Silent Preflight (Always Run First)

Run `python autoresearch/bootstrap.py --probe-only` before prompting the user or editing shaders. Detect GPU vendor/name, OS, clock-lock readiness, and installed tools (`dxc`, `chain_bench`, `vk_shader_stats`, `ffx_oracle`, `rga`, `pixtool`, `ngfx`, `RadeonDeveloperServiceCLI`, `gpa-frame-analyzer`, `nvidia-smi`, `rocm-smi`).

### 1. Ask Once (Tailored to the Detected GPU Only)

**If Level 2 is NOT ready**, show only the lines matching the user's GPU:
> Detected **[GPU Name]** on **[OS]**. Pick a setup level for FSR 4.1.2 Lite optimization:
> 1. **Start now (Level 1 — zero UAC, ~50 MB):** Auto-download `chain_bench.exe`, `dxc`, `vk_shader_stats.exe`, and synthetic fixtures into `.tools/` / `.fixtures/`. Gives per-pass D3D12 timings, `--flush-mb` cache probes, DXIL inspection, and live-driver register/spill/subgroup stats on all vendors.
> 2. **Recommended 80/20 (Level 2 — saves tokens):** Same zero-VS bootstrap, plus:
>    - **NVIDIA (Win):** Conservative `nvidia-smi -lgc <MHz>,<MHz>` clock lock (**0 MB, ~5 sec**, well below max boost to avoid throttling).
>    - **Intel (Win):** Windows Developer Mode for `--stable-power` (**0 MB, ~10 sec** via `start ms-settings:developers` or admin `reg add`).
>    - **AMD (Win):** Windows Developer Mode (**0 MB**) + portable **AMD RGA** zip (**~250 MB**, zero admin, 1-sec exact `amdxc64.dll` DX12 ISA/spill stats).
>    - **Linux / Steam Deck:** Conservative clock lock (`profile_standard` / `nvidia-smi -lgc`) + free Mesa shader ISA dumps (**0 MB**).
> 3. **Full hardware counters & wave traces (Level 3 — capture-based):** Also set up **[NVIDIA: PIX (`winget install -e --id Microsoft.PIX` + NVIDIA Control Panel counter toggle) or Nsight Graphics (`ngfx`) / AMD: RGP or PIX / Intel: PIX or Intel GPA]** (plus optional VS Build Tools / MinGW for local DLL builds).

**If Level 2 IS already ready (and Level 3 is not)**, ask a 1-line step-up check:
> Detected **[GPU Name]** — Level 2 is ready. Start optimizing now, or step up to Level 3 (**[PIX / RGP / Nsight Graphics / Intel GPA]**) for hardware counters and wave/warp traces?

**Bootstrap without Visual Studio:** `python autoresearch/bootstrap.py --install` (add `--with-rga` on AMD Windows when Level 2 was approved) downloads prebuilt `chain_bench.exe`, `ffx_oracle.exe`, `vk_shader_stats.exe`, portable `dxc`, and the MIT `FidelityFX-SDK v2.4.0` `signedbin` DLL for `prepare_fixtures.py` into untracked `.tools/` and `.fixtures/`. `eval.py`, `dxc_cache.py`, and `profile_hlsl.py` auto-discover `.tools/`.

### 2. CLI Profiling Tiers (Use Highest Available; Avoid GUIs)

Profile thoroughly before editing! Print a short **Baseline Profile Summary** (GPU, clock-lock state, per-pass ms, % of frame, warm vs. cold `--flush-mb` delta, top 2 bottleneck passes) so hypotheses are grounded in real measurements rather than guesses.

- **Tier 0 (Level 1 — All Vendors, Zero Extra Installs):**
  1. **Per-pass D3D12 timings + barrier-gap check:** Run `eval.py` / `chain_bench`, `pre_bench`, and `post_bench` to see where every millisecond goes across all 10 passes (`PRE`, `pass1..3`, epilogues, `POST`). Compare `total_chain_us - sum(pass_us)` to spot inter-pass barrier/drain overhead.
  2. **Warm vs. cold-cache probe:** Run the baseline at `--flush-mb 0` vs. `--flush-mb 64` (or `128` on large-L2/Infinity-Cache GPUs) to separate L2/VRAM bandwidth pressure from ALU/latency/spill limits.
  3. **DXIL inspection (`dxc -dumpbin`):** Inspect compiled DXIL for structural red flags before and after edits (`alloca` indexable temp arrays, `dot4add_i8packed` counts, `GroupMemoryBarrierWithGroupSync` counts, transcendentals duplicated inside unrolled loops).
  4. **Live-driver proxy stats (`vk_shader_stats` via `dxc -spirv` + `VK_KHR_pipeline_executable_properties`):** Register count, local-memory spills, shared memory, subgroup size, IR/ISA:
     ```powershell
     python autoresearch/vk_shader_stats/profile_hlsl.py <shader.hlsl> -E <entry> -T cs_6_6 -D LITE_K=1 [--enable-16bit-types] [--dump-ir <dir>]
     ```
     See [`autoresearch/vk_shader_stats/README.md`](../../../autoresearch/vk_shader_stats/README.md) for sanity notes: stats match the driver's own ISA metadata and LDS/spills match RGA, while VGPR/ISA counts differ from RGA DX12 because the live Vulkan driver compiles SPIR-V rather than DXIL.
  5. **Targeted micro-ablations:** When hardware counters aren't installed, isolate memory loads vs. math vs. transcendental ops vs. barrier cost with quick diagnostic edits.
- **Tier 1 (Level 2 — Clock Lock + Exact Static ISA):**
  - Lock a **conservative sustained clock** (~60–75% of max boost, or `--stable-power`, or Linux `profile_standard`; never peak boost). Confirm flat clocks before trusting small deltas.
  - **AMD (Win):** `rga -s dx12 -c <gfx_target> --cs <file.hlsl> --cs-entry <entry> --cs-model cs_6_6 --isa out.isa --analysis out.csv` (or `.tools/rga/rga.exe`) for exact `amdxc64.dll` VGPR/SGPR/scratch/occupancy/ISA in ~1 sec per edit.
  - **Linux / Steam Deck (Proton / Wine + VKD3D):** Dump real compiled hardware ISA and spill stats via `VKD3D_SHADER_DUMP_PATH` + `RADV_DEBUG=shaders` (AMD) or `INTEL_DEBUG=cs` (Intel) — zero extra installs.
- **Tier 2 (Level 3 — Capture-Based Hardware Counters & Stall Traces):**
  - **All Win — PIX CLI (`pixtool.exe`):** Install via `winget install -e --id Microsoft.PIX`, then `pixtool launch chain_bench.exe ... take-capture --frames=1 save-capture out.wpix` to export timing/counter data via PIX's vendor counter plugins (L1/L2 hit rates, VALU utilization, occupancy). *(On NVIDIA, enable **NVIDIA Control Panel → Developer → Manage GPU Performance Counters → Allow access to all users** once so hardware counters aren't empty.)*
  - **NVIDIA — Nsight Graphics (`ngfx` / Range Profiler) & Nsight Systems (`nsys`):** Reports Speed-of-Light (**SOL%**: SM vs. L1/TEX vs. L2 vs. DRAM) and warp stall histograms (`Long Scoreboard`, `Barrier`, `Math Pipe Throttle`). *(Do **not** use Nsight Compute `ncu` — it is CUDA-only and cannot profile D3D12 HLSL.)*
  - **AMD — Radeon GPU Profiler (`RadeonDeveloperServiceCLI` / RGP):** SQTT wavefront occupancy timelines and instruction-level stall / barrier drain bubbles between passes.
  - **Intel — Intel GPA (`gpa-frame-analyzer`) & `iga64`:** EU Active/Stall/Idle %, SLM (LDS) throughput, SIMD16 vs. SIMD32 width.
  - **Clock/thermal sanity check:** Confirm clocks aren't drooping across long sweeps (`nvidia-smi dmon`, `rocm-smi`/`lact`, or `stable_power_enabled: true` in `chain_bench` JSON).

### 3. Guardrails
- **Never stall on missing optional tools** — degrade cleanly (e.g., unlocked clocks → `--pairs 7` interleaved A/B) and start optimizing.
- **Escalate at most once mid-run** — if Level 1 hits 3 consecutive `REJECT_NOISE` runs or an unexplained stall, pause once with concrete evidence and offer to step up.

### Diagnostic Signal → Bottleneck Class

Use these signals to classify *what* is limiting a pass, then reason from the target GPU's architecture and ISA:

| Diagnostic Signal | Bottleneck Class |
|---|---|
| Slows down sharply with `--flush-mb 64+` | L2 / VRAM bandwidth or cache capacity |
| `total_chain_us >> sum(pass_us)` | Inter-pass barrier drain or small-dispatch overhead |
| Flat under `--flush-mb`, DXIL `alloca` or RGA / `vk_shader_stats` scratch > 0 | Register pressure / VGPR spilling |
| Flat under `--flush-mb`, zero spills, high VALU / SM% | Compute / ALU or instruction throughput |
| Flat under `--flush-mb`, low VALU & low bandwidth | Occupancy, wave-size mismatch, or memory/barrier latency |

### Allowed Degrees of Freedom (Think Big)

You are not restricted to local syntax tweaks inside single passes. The harness grades end-to-end chain outputs, so you are free to:
- **Reshape the pass graph:** fuse consecutive passes or fold epilogues (`barrier_after` is configurable per pass).
- **Change per-target weight/bias layouts in `t18`** (e.g., expanded or repacked layouts declared via `target.json`).
- **Switch numeric domains when exact (or within the declared tier):** e.g., INT8 dot products in Lite stay strictly `< 2^24`, so FP32 FMA reproduces integer `dot4` bit-for-bit on GPUs without fast DP4A. Start with exact wins (layout/LDS/wave/schedule); freely explore `inexact`/`approximate` wins (e.g. FP16 accumulators, algebraic reductions) whenever they unlock real speed and pass the V3 verification ladder (`verify_dll.py` across `legacy`/`dev`/`real`/`heldout` + HDR-FLIP), declaring `accuracy_tier` honestly in `target.json`.
- **Redesign workgroup geometry, wave width, and LDS/register allocation** freely — `eval.py --all-fixtures` fails closed automatically on any mismatch beyond the declared tier.

## 1. One-Time Setup (Zero Game Captures Needed)

**Fast path (casual machines — no Visual Studio or CMake required):**

```powershell
python autoresearch/bootstrap.py --install          # add --with-rga on AMD Windows
```

This downloads prebuilt `chain_bench.exe`, `ffx_oracle.exe`, `vk_shader_stats.exe`, portable `dxc`, and the MIT `FidelityFX-SDK v2.4.0` `signedbin` DLL into `.tools/`, and generates local disposable fixtures in `.fixtures/` (`t18_lite_std.bin`, `cbv0_1080.bin`, `u11_synth_structured.bin`, `u11_synth_seed42.bin`, `u11_synth_zero.bin`).

**Manual / local build path (if building `chain_bench.exe` from source):**

```powershell
cmake -S autoresearch/chain_bench -B autoresearch/chain_bench/build -A x64
cmake --build autoresearch/chain_bench/build --config Release
python autoresearch/prepare_fixtures.py --dll <official_lite.dll> --out-dir <outside_repo_dir> [--expand-fp32] [--pre-u11 <real_dump>]
```

## 2. Clock Control & Statistical Gating

Always check `stable_power_enabled` in `chain_bench` JSON output (or verify locked clocks via `nvidia-smi` / `rocm-smi`) and record how clocks were controlled before treating small deltas as signal.

**Pick clocks conservatively — never lock near peak boost.** Locking at or near max boost causes power/thermal throttling mid-sweep (especially on laptops and iGPUs) and invalidates A/B comparisons. Pick a **sustainable mid/base clock** (~60–75% of max boost, or `profile_standard` rather than `profile_peak` on Linux AMD) and confirm it holds completely flat under sustained load.

| Platform / GPU | Recommended clock control | Notes |
|---|---|---|
| **NVIDIA GeForce (Windows / Linux)** | `nvidia-smi -lgc <MHz>,<MHz>` (admin/root; reset with `nvidia-smi -rgc`) — pick a **conservative sustained clock** well below max boost | Instant, no reboot, no Developer Mode needed. Confirm flat clocks with `nvidia-smi -q -d CLOCK,PERFORMANCE` or `nvidia-smi dmon`. (`--stable-power` also works.) |
| **Windows — AMD / Intel Arc (or NVIDIA fallback)** | Enable **Windows Developer Mode** and pass `--stable-power` (`start ms-settings:developers`, or Admin PowerShell: `reg add "HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\AppModelUnlock" /t REG_DWORD /f /v "AllowDevelopmentWithoutDevLicense" /d "1"`) | Calls `ID3D12Device::SetStablePowerState(TRUE)` without admin once enabled; normally applies immediately to new processes (no reboot needed; verify `stable_power_enabled: true` in JSON). |
| **AMD Radeon dGPU (Windows)** | `--stable-power`, or Adrenalin *Performance → Tuning → Manual* (pin a conservative sustained Min/Max frequency + fixed fan) | Verify clocks don't dip or thermal-throttle between A/B legs. |
| **AMD Ryzen APU / iGPU (Windows)** | `--stable-power`; optionally stabilize power/thermal budget with `ryzenadj` (`--stapm-limit`, `--fast-limit`, `--slow-limit`) | Prevents STAPM power throttling across long sweeps. |
| **AMD Radeon (Linux / VKD3D)** | `echo profile_standard > /sys/class/drm/card0/device/power_dpm_force_performance_level` (prefer `profile_standard` over `profile_peak` to avoid throttling), or `rocm-smi` / `lact` | Reset to `auto` after benchmarking. |
| **Intel Arc / Xe (Linux)** | Pin a conservative `min_freq` == `max_freq` in `/sys/class/drm/card0/device/tile0/gt0/freq0/` (`xe`) or `gt/gt0/rps_{min,max}_freq_mhz` (`i915`) | Reset after benchmarking. |
| **Fallback (no lock available)** | Interleaved A/B (`--pairs 5` to `7`, alternating `A→B` / `B→A`) + cooldown between runs | Cancels slow thermal/boost drift; never compare unlocked runs against locked runs. |

- **Graceful `--stable-power` fallback:** if Windows Developer Mode is off, `--stable-power` warns once and continues unlocked (never hard-fails); use `nvidia-smi -lgc <MHz>` or interleaved `--pairs 7` A/B instead.
- **Multi-GPU systems:** Always pass `--adapter <substring>` (or set `FSR411_ADAPTER`) so every leg targets the intended GPU.
- **Acceptance bar:** Interleaved A/B (`--pairs 5`, `--warmup 30`, `--iters 100`), requiring `speedup_pct >= 1.0` AND `paired_t_stat <= -2.5` for `EXACT`/`INEXACT`, and `speedup_pct >= 5.0` AND `paired_t_stat <= -2.5` for `APPROXIMATE`. Never compare unlocked boost runs against locked-clock runs.
- **Cold-cache confirmation:** Before promoting a memory/fusion win, confirm it holds under `--flush-mb 64` (or `128`) as well as `--flush-mb 0`.

## 3. Running Experiments (`eval.py` & `omp /autoresearch`)

Create an isolated track directory `autoresearch/tracks/<arch>_<scope>/` containing a `chain.template.json` and candidate HLSL files.

Evaluate candidate vs baseline (automatically acquires `autoresearch/.gpu.lock`, compiles via `.dxbc_cache`, verifies correctness, and runs interleaved A/B):

```powershell
python autoresearch/eval.py `
  --baseline autoresearch/tracks/lite_1080_exact/chain.template.json `
  --candidate autoresearch/tracks/<arch>_<scope>/chain.template.json `
  --fixtures-dir .fixtures `
  --all-fixtures --stable-power --pairs 5 --record --note "<hypothesis>"
```

### Standalone `PRE` and `POST` Benches

`PRE` (`autoresearch/tracks/lite_1080_pre/pre_bench/`) and `POST` (`autoresearch/tracks/lite_1080_post/post_bench/`) each support `--synthetic` (no captures required) as well as captured inputs, plus `--adapter` and `--stable-power`.

### `oh-my-pi` (`omp /autoresearch`) Integration

`eval.py --omp-metrics` emits standard `METRIC <key>=<value>` lines (`chain_ms`, `baseline_ms`, `speedup_pct`, `mismatch_bytes`) and exits nonzero on `REJECT_INCORRECT`. Starter scripts are provided at:

- `autoresearch/measure.sh` — timed A/B measurement emitting `METRIC chain_ms=...`
- `autoresearch/checks.sh` — `--all-fixtures --correctness-only` backpressure gate

Multiple parallel agents or worktrees may run independent loops concurrently across different passes (`PRE`, `pass1..3`, `POST`) — `eval.py` serializes GPU execution automatically on `.gpu.lock`.

## 4. Three-Tier Accuracy Policy (`exact` / `inexact` / `approximate`)

`eval.py --track` and `verify_dll.py --tier` share one three-tier accuracy system. The bar is not bit-exact-by-default: start with exact wins (layout/LDS/wave/schedule), and freely explore `inexact`/`approximate` wins (e.g. FP16 accumulators, algebraic reductions) whenever they unlock real speed and pass the V3 verification ladder (`verify_dll.py` across `legacy`/`dev`/`real`/`heldout` + HDR-FLIP), declaring `accuracy_tier` honestly in `target.json`.

- **`EXACT`** (`exact`): `mismatch_bytes == 0` across **all** available fixtures (`--all-fixtures`: structured, random, zero, plus real if present). Strictest tier and the usual starting point; `KEEP_EXACT`.
- **`INEXACT`** (`inexact`): `psnr_db >= 50.0` (override with `--min-psnr-db`), `max_abs_i8 <= 2`, `hist_gt4 == 0`, `abs(signed_bias) <= 0.05`, `hist_d2 / total_bytes <= 0.005`. End-to-end `verify_dll.py --tier inexact` additionally gates on `psnr_db >= 48`, `abs(signed_bias) <= 0.005`, `q_corr >= 0.9999`, `p999_abs_diff <= 0.02`, `border_max_abs_diff <= 0.05`, and temporal stability on `temporal_mv_1080`. `KEEP` verdict is `KEEP_INEXACT` at the normal `>= 1%` A/B bar. **First-class GPU targets** — promote into `provider/shaders/targets/<arch>/` with `"accuracy_tier": "inexact"` and attach a `verify_dll.py --tier inexact` report.
- **`APPROXIMATE`** (`approximate`): `psnr_db >= 40.0` (default when `--min-psnr-db` is unset), `abs(signed_bias) <= 0.5`; end-to-end gates `psnr_db >= 38`, `abs(signed_bias) <= 0.02`, `q_corr >= 0.995`, `q_resid <= 0.03`, and a looser temporal-stability bound. Requires `speedup_pct >= 5.0` AND `paired_t_stat <= -2.5` (`KEEP_APPROX`) to justify the quality trade, **and** the P1–P4 ladder (synthetic → multi-scene → temporal/RCAS → visual side-by-side / real-scene verification). Mandatory visual proof must be attached to any PR promoting an `approximate` target. (`APPROX_FAST` is a deprecated alias for `APPROXIMATE`.)

### Automated Mutation Test Suite

`autoresearch/tests/mutation_test.py` injects real shader bugs into temporary copies of the Lite kernels (never modifying tracked files) and verifies that the harnesses actually kill them, while calibrating that benign 1-LSB noise is rejected by `EXACT` but accepted by `INEXACT`/`APPROXIMATE`:

```powershell
# Chain-level mutants (needs fixtures + built chain_bench)
python autoresearch/tests/mutation_test.py --mode chain --fixtures-dir .fixtures

# End-to-end DLL mutants (needs official Lite DLL, reference DLL, SDK, oracle)
python autoresearch/tests/mutation_test.py --mode all `
  --fixtures-dir .fixtures --dll <official_lite.dll> --ref-dll <ref.dll> `
  --ffx-sdk-root <SDK> --oracle <ffx_oracle.exe> --json-out mutation_report.json
```

It prints a `Mutant | EXACT | INEXACT | APPROXIMATE | Status` table and exits `0` iff every expectation passes. Run it after changing any gate threshold or verification logic.

## 5. Promoting a Verified Winner to a Target

1. Decide scope:
   - **Hardware-agnostic DP4A + standard `t18` wins** that benefit all GPUs → update `provider/shaders/reimpl412_lite/` directly.
   - **GPU-specific wins** (custom `t18` layout, non-DP4A math, architecture-specific scheduling) → create `provider/shaders/targets/<arch>/`:
     - Add `target.json` (schema `"fsr4_lite_target_v1"`, see `provider/shaders/targets/vega_gfx9/target.json`).
     - Add the override HLSL files (ensure support for `LITE_K=1,2,4`, `LITE_UP=0,1`, `FFX_MLSR_COLORSPACE=0..3`, odd output heights, and NativeAA `1.0×`).
     - Document GPU-specific hardware findings and compiler traps in `provider/shaders/targets/<arch>/README.md`.
2. Build and smoke-test via auto-discovered `--target <name>` (if a local C++ toolchain is installed; otherwise open a PR with the `eval.py` ledger + verified HLSL and let GitHub Actions compile the DLL):
   ```powershell
   python provider/scripts/build_412_lite_dll.py --target <name> --dll <official_lite.dll> --ffx-sdk-root <SDK> --smoke
   ```
3. Run the GPU verification suites (`legacy` 14 + `dev` 6 + `real` 4 HDR-FLIP + `heldout` 10; `--suite all` = 34) + per-pass timestamps under the target's declared `accuracy_tier`:
   ```powershell
   python provider/scripts/verify_dll.py --dll <new.dll> --ref <generic_or_baseline.dll> `
     --tier exact --json-out <report.json>
   ```
   Confirm `matrix_passed=true`, `badexp=0`, and (for `exact`) `0` mismatched bytes vs reference. Declare `"accuracy_tier"` in `target.json` (`exact` / `inexact` / `approximate`); `--list-targets` prints it.
4. Run the privacy & binary audit before opening a PR (see `CONTRIBUTING.md`).
