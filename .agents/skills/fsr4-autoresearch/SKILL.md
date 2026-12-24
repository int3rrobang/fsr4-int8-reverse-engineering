---
name: fsr4-autoresearch
description: Run rigorous, GPU-serialized HLSL and pass-graph optimization loops for FSR 4 (4.1.2 Lite and 4.1.1) on any D3D12 GPU, integrate with omp /autoresearch, and promote verified winners into provider/shaders/targets/<arch>/.
---

# FSR 4 Autoresearch Skill

Use this skill when optimizing FSR 4 HLSL kernels or pass graphs for a target GPU, running parallel optimization tracks, or promoting a verified winner into a buildable provider target.

Read the target's own `provider/shaders/targets/<arch>/README.md` (if one already exists) for GPU-specific microarchitecture notes and compiler quirks before writing candidates.

## 0. Phase 0: Silent Preflight & 3-Level Setup Prompt

Before editing any shader or asking the user to install anything, run silent environment discovery:

```powershell
python autoresearch/bootstrap.py --probe-only
```

This reports the detected GPU(s), OS, Windows Developer Mode status (`--stable-power`), and whether `dxc`, `chain_bench.exe`, `ffx_oracle.exe`, AMD `rga`, `pixtool`, `ngfx`, `nvidia-smi`, `rocm-smi`, and a C++ compiler are present.

### Prompt the User Once (Tailored to Detected GPU)

- **If Level 2 is NOT ready:** Show one concise 3-level prompt containing only tools that match the user's detected GPU:
  > Detected **[GPU Name]** on **[OS]**. Ready to optimize FSR 4.1.2 Lite — pick a setup level:
  > 1. **Start now (Level 1 — zero UAC):** Auto-download prebuilt `chain_bench.exe` + `dxc.exe` + fixtures (~50 MB) into `.tools/` and start immediately using per-pass timings, `--flush-mb` cache-flush probes, and DXIL inspection.
  > 2. **Recommended 80/20 (Level 2 — saves tokens):** Same zero-VS bootstrap, plus:
  >    - **NVIDIA (Win):** Conservative `nvidia-smi -lgc` clock lock (**0 MB, ~5 sec**).
  >    - **Intel (Win):** Windows Developer Mode for `--stable-power` (**0 MB, ~10 sec**).
  >    - **AMD (Win):** Windows Developer Mode (**0 MB**) + portable **AMD RGA** zip (**~250 MB**, zero admin, 1-sec VGPR/spill/ISA stats).
  >    - **Linux / Steam Deck:** Clock lock + free Mesa shader ISA dumps (**0 MB**).
  > 3. **Full hardware counters & wave traces (Level 3):** Also set up **[AMD: RGP or PIX / NVIDIA: PIX (`winget install -e --id Microsoft.PIX` + NVIDIA Control Panel counter toggle) or Nsight Graphics / Intel: PIX or Intel GPA]** (plus optional VS Build Tools / MinGW for local DLL builds).
- **If Level 2 IS already ready (and Level 3 is not):** Still offer a 1-line step-up check for power users instead of silently skipping:
  > Detected **[GPU Name]** — Level 2 (**[clock lock + RGA/Mesa]**) is already ready. Start optimizing now, or step up to Level 3 (**[PIX / RGP / Nsight Graphics / Intel GPA]**) for hardware counters & wave traces?

**UX Guardrails:**
- **Never stall on missing optional tools.** If the user picks Level 1 (or declines an install), proceed immediately with what is available and note any measurement caveats (e.g., unlocked boost clocks → use `--pairs 7`).
- **Auto-bootstrap without Visual Studio.** Run `python autoresearch/bootstrap.py --install` (add `--with-rga` on AMD Windows if the user approved Level 2). It fetches prebuilt `chain_bench.exe`, `ffx_oracle.exe`, portable `dxc`, and the MIT `FidelityFX-SDK v2.4.0` `signedbin` DLL for `prepare_fixtures.py` into untracked `.tools/` and `.fixtures/`. Both `eval.py` and `dxc_cache.py` auto-discover `.tools/`.
- **Smart mid-run escalation (ask at most once):** If the user picked Level 1 and you hit **3 consecutive `REJECT_NOISE`** results (boost jitter) or a slow pass with no obvious DXIL cause, pause *once* with concrete evidence and offer to upgrade to Level 2.

## 1. Mindset & 3-Tier CLI Profiling Ladder

Profile thoroughly before editing! Print a short **Baseline Profile Summary** (GPU, clock-lock state, per-pass ms, % of frame, warm vs. cold `--flush-mb` delta, top 2 bottleneck passes) so hypotheses are grounded in real measurements rather than guesses.

Use the highest available **CLI-only** profiling tier (avoid driving GUI profilers):

### Tier 0 — Zero Extra Installs (Always Run First)
1. **Full per-pass timing + barrier-gap check:** Run `chain_bench` (via `eval.py`), `pre_bench`, and `post_bench` to see where every millisecond goes across all 10 passes (`PRE`, `pass1..3`, epilogues, `POST`). Compare `total_chain_us` against `sum(pass_us)` to spot inter-pass barrier/drain overhead.
2. **Warm vs. cold-cache bottleneck probe (`--flush-mb`):** Run the baseline at `--flush-mb 0` vs. `--flush-mb 64` (or `128` on large-L2/Infinity-Cache GPUs) to separate L2/VRAM bandwidth pressure from ALU/latency/spill limits.
3. **DXIL inspection (`dxc -dumpbin`):** Inspect compiled DXIL for structural red flags before and after edits (`alloca` indexable temp arrays, `dot4add_i8packed` counts, `GroupMemoryBarrierWithGroupSync` counts, transcendentals duplicated inside unrolled loops).
4. **Targeted micro-ablations:** When hardware counters aren't installed, isolate memory loads vs. math vs. transcendental ops vs. barrier cost with quick diagnostic edits.

### Tier 1 — Portable CLI Static ISA (Level 2 — Highest ROI)
- **AMD (Windows / Linux):** Run `rga -s dx12 -c <gfx_target> --cs <file.hlsl> --cs-entry <entry> --cs-model cs_6_6 --isa out.isa --analysis out.csv` (or `.tools/rga/rga.exe` if bootstrapped). Read exact **VGPRs, SGPRs, scratch spill bytes, LDS bytes, Wave32/Wave64 occupancy, and ISA** in ~1 second per edit—reject spilling candidates before touching the GPU.
- **Linux / Steam Deck (Proton / Wine + VKD3D):** Dump real compiled hardware ISA and spill stats via `VKD3D_SHADER_DUMP_PATH` + `RADV_DEBUG=shaders` (AMD) or `INTEL_DEBUG=cs` (Intel) — zero extra installs.

### Tier 2 — Hardware Performance Counters (Level 3 When Installed)
- **Windows (all vendors) — PIX CLI (`pixtool.exe`):** Install via `winget install -e --id Microsoft.PIX`, then `pixtool launch chain_bench.exe ... take-capture --frames=1 save-capture out.wpix` to export timing/counter data via PIX's vendor counter plugins (L1/L2 hit rates, VALU utilization, occupancy). *(On NVIDIA, enable **NVIDIA Control Panel → Developer → Manage GPU Performance Counters → Allow access to all users** once so hardware counters aren't empty.)*
- **NVIDIA — Nsight Graphics (`ngfx` / Range Profiler) & Nsight Systems (`nsys`):** Reports Speed-of-Light (**SOL%**: SM vs. L1/TEX vs. L2 vs. DRAM) and warp stall histograms (`Long Scoreboard`, `Barrier`, `Math Pipe Throttle`). *(Do **not** use Nsight Compute `ncu` — it is CUDA-only and cannot profile D3D12 HLSL.)*
- **AMD — Radeon GPU Profiler (`RadeonDeveloperServiceCLI` / RGP):** SQTT wavefront occupancy timelines and instruction-level stall / barrier drain bubbles between passes.
- **Intel — Intel GPA (`gpa-frame-analyzer`) & `iga64`:** EU Active/Stall/Idle %, SLM (LDS) throughput, SIMD16 vs. SIMD32 width.
- **Clock/thermal sanity check:** Confirm clocks aren't drooping across long sweeps (`nvidia-smi dmon`, `rocm-smi`/`lact`, or `stable_power_enabled: true` in `chain_bench` JSON).

### Diagnostic Signal → Bottleneck Class

Use these signals to classify *what* is limiting a pass, then reason from the target GPU's architecture and ISA:

| Diagnostic Signal | Bottleneck Class |
|---|---|
| Slows down sharply with `--flush-mb 64+` | L2 / VRAM bandwidth or cache capacity |
| `total_chain_us >> sum(pass_us)` | Inter-pass barrier drain or small-dispatch overhead |
| Flat under `--flush-mb`, DXIL `alloca` or RGA scratch > 0 | Register pressure / VGPR spilling |
| Flat under `--flush-mb`, zero spills, high VALU / SM% | Compute / ALU or instruction throughput |
| Flat under `--flush-mb`, low VALU & low bandwidth | Occupancy, wave-size mismatch, or memory/barrier latency |

### Allowed Degrees of Freedom (Think Big)

You are not restricted to local syntax tweaks inside single passes. The harness grades end-to-end chain outputs, so you are free to:
- **Reshape the pass graph:** fuse consecutive passes or fold epilogues (`barrier_after` is configurable per pass).
- **Change per-target weight/bias layouts in `t18`** (e.g., expanded or repacked layouts declared via `target.json`).
- **Switch numeric domains when exact (or within the declared tier):** e.g., INT8 dot products in Lite stay strictly `< 2^24`, so FP32 FMA reproduces integer `dot4` bit-for-bit on GPUs without fast DP4A.
- **Redesign workgroup geometry, wave width, and LDS/register allocation** freely — `eval.py --all-fixtures` fails closed automatically on any single-byte mismatch.

## 2. One-Time Setup (Zero Game Captures Needed)

**Fast path (casual machines — no Visual Studio or CMake required):**

```powershell
python autoresearch/bootstrap.py --install          # add --with-rga on AMD Windows
```

This downloads prebuilt `chain_bench.exe`, `ffx_oracle.exe`, portable `dxc`, and the MIT `FidelityFX-SDK v2.4.0` `signedbin` DLL into `.tools/`, and generates local disposable fixtures in `.fixtures/` (`t18_lite_std.bin`, `cbv0_1080.bin`, `u11_synth_structured.bin`, `u11_synth_seed42.bin`, `u11_synth_zero.bin`).

**Manual / local build path (if building `chain_bench.exe` from source):**

```powershell
cmake -S autoresearch/chain_bench -B autoresearch/chain_bench/build -A x64
cmake --build autoresearch/chain_bench/build --config Release
python autoresearch/prepare_fixtures.py --dll <official_lite.dll> --out-dir <outside_repo_dir> [--expand-fp32] [--pre-u11 <real_dump>]
```

## 3. Clock Control & Statistical Gating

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

- **Multi-GPU systems:** Always pass `--adapter <substring>` (or set `FSR411_ADAPTER`) so every leg targets the intended GPU.
- **Acceptance bar:** Interleaved A/B (`--pairs 5`, `--warmup 30`, `--iters 100`), requiring `speedup_pct >= 1.0` AND `paired_t_stat <= -2.5` for `EXACT`/`INEXACT`, and `speedup_pct >= 5.0` AND `paired_t_stat <= -2.5` for `APPROXIMATE`. Never compare unlocked boost runs against locked-clock runs.
- **Cold-cache confirmation:** Before promoting a memory/fusion win, confirm it holds under `--flush-mb 64` (or `128`) as well as `--flush-mb 0`.

## 4. Running Experiments (`eval.py` & `omp /autoresearch`)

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

## 5. Three-Tier Accuracy Policy (`exact` / `inexact` / `approximate`)

`eval.py --track` and `verify_dll.py --tier` share one three-tier accuracy system:

- **`EXACT`** (`exact`): `mismatch_bytes == 0` across **all** available fixtures (`--all-fixtures`: structured, random, zero, plus real if present). Default shipping bar; `KEEP_EXACT`.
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

## 6. Promoting a Verified Winner to a Target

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
3. Run the full 14-case GPU verification matrix + per-pass timestamps under the target's declared `accuracy_tier`:
   ```powershell
   python provider/scripts/verify_dll.py --dll <new.dll> --ref <generic_or_baseline.dll> `
     --tier exact --json-out <report.json>
   ```
   Confirm `14/14 PASS`, `badexp=0`, and (for `exact`) `0` mismatched bytes vs reference. Declare `"accuracy_tier"` in `target.json` (`exact` / `inexact` / `approximate`); `--list-targets` prints it.
4. Run the privacy & binary audit before opening a PR (see `CONTRIBUTING.md`).
