---
name: fsr4-autoresearch
description: Run rigorous, GPU-serialized HLSL and pass-graph optimization loops for FSR 4 (4.1.2 Lite and 4.1.1) on any D3D12 GPU, integrate with omp /autoresearch, and promote verified winners into provider/shaders/targets/<arch>/.
---

# FSR 4 Autoresearch Skill

Use this skill when optimizing FSR 4 HLSL kernels or pass graphs for a target GPU, running parallel optimization tracks, or promoting a verified winner into a buildable provider target.

Read the target's own `provider/shaders/targets/<arch>/README.md` (if one already exists) for GPU-specific microarchitecture notes and compiler quirks before writing candidates.

## 0. Mindset: Profile Properly First, Then Be Stupidly Ambitious

Do not settle for timid 2% syntax tweaks before you understand the hardware!

1. **Profile the target GPU thoroughly first:**
   - Run full per-pass timings (`verify_dll.py` / `chain_bench` / `pre_bench` / `post_bench`) to find where every millisecond actually goes across all 10 passes (`PRE`, `pass1..3`, epilogues, `POST`).
   - Inspect compiled DXIL/ISA, register pressure (VGPR/SGPR counts, occupancy, scratch spilling), wave size (Wave32 vs Wave64), LDS usage, and ALU vs bandwidth ceilings (using `dxc -dumpbin`, AMD RGA, Nsight Compute / RenderDoc / PIX / vendor profilers where available).
   - Run targeted micro-ablations when something looks suspicious (e.g. isolate memory loads vs math vs transcendental ops vs barrier cost) so hypotheses are grounded in real hardware counters, not guesses.
2. **Think big on algorithmic & representation wins:**
   - Once you know the real bottleneck, swing hard: cooperative LDS tiles to eliminate redundant texture/transcendental work or VGPR spills, exact algebraic/numeric domain transforms (e.g., exact FP32/FP16 math when integer bounds guarantee bit-exactness, Winograd, weight/bias layout transforms in `t18`), pass fusion (folding border-clear epilogues or fusing consecutive passes via LDS halos), wave/threadgroup reshaping, and dynamic dispatch clamping.
   - Let the oracle decide: every wild idea costs seconds to compile and test, and `eval.py --all-fixtures` fails closed automatically on any single-byte mismatch.

## 1. One-Time Setup (Zero Game Captures Needed)

Build the hot-reload D3D12 pass-graph runner once:

```powershell
cmake -S autoresearch/chain_bench -B autoresearch/chain_bench/build -A x64
cmake --build autoresearch/chain_bench/build --config Release
```

Generate local disposable fixtures outside the repo (works with just the user-supplied official 4.1.2 Lite DLL; pass `--pre-u11` if you also have a permissively licensed or local real-scene dump, and `--expand-fp32` if experimenting with expanded FP32 weights):

```powershell
python autoresearch/prepare_fixtures.py --dll <official_lite.dll> --out-dir <outside_repo_dir> [--expand-fp32]
```

This produces `t18_lite_std.bin`, `cbv0_1080.bin`, `u11_synth_structured.bin` (spatially varying edges/gradients/extremes), `u11_synth_seed42.bin`, and `u11_synth_zero.bin`.

## 2. Clock Control & Statistical Gating

Always check `stable_power_enabled` in `chain_bench` JSON output and record how clocks were controlled before treating small deltas as signal:

| Platform / GPU | Recommended clock control | Notes |
|---|---|---|
| **Windows — All GPUs (AMD / Intel Arc / NVIDIA)** | Enable **Windows Developer Mode** once (`Settings → System → For developers → Developer Mode`) and pass `--stable-power` | Calls `ID3D12Device::SetStablePowerState(TRUE)` without admin; typically `<1%` jitter. |
| **AMD Radeon dGPU (Windows)** | `--stable-power`, or Adrenalin *Performance → Tuning → Manual* (pin Min Frequency near Max Frequency + fixed fan) | Verify clocks don't dip between A/B legs. |
| **AMD Ryzen APU / iGPU (Windows)** | `--stable-power`; optionally stabilize power/thermal budget with `ryzenadj` (`--stapm-limit`, `--fast-limit`, `--slow-limit`) | Prevents STAPM power throttling across long sweeps. |
| **AMD Radeon (Linux / VKD3D)** | `echo profile_standard` (or `profile_peak`) `> /sys/class/drm/card0/device/power_dpm_force_performance_level`, or `rocm-smi` / `lact` | Reset to `auto` after benchmarking. |
| **Intel Arc / Xe (Windows)** | `--stable-power` (Windows Developer Mode); optionally pin power limit / fan in Intel Graphics Software | Intel's D3D12 driver supports `SetStablePowerState(TRUE)`. |
| **Intel Arc / Xe (Linux)** | Pin `min_freq` == `max_freq` in `/sys/class/drm/card0/device/tile0/gt0/freq0/` (`xe`) or `gt/gt0/rps_{min,max}_freq_mhz` (`i915`) | Reset after benchmarking. |
| **NVIDIA GeForce (Windows / Linux)** | `nvidia-smi -lgc <MHz>,<MHz>` (admin/root; reset with `nvidia-smi -rgc`), or `--stable-power` | Query `nvidia-smi -q -d CLOCK` to confirm Graphics/SM lock. |
| **Fallback (no lock available)** | Interleaved A/B (`--pairs 5` to `7`, alternating `A→B` / `B→A`) + cooldown between runs | Cancels slow thermal/boost drift; never compare unlocked runs against locked runs. |

- **Multi-GPU systems:** Always pass `--adapter <substring>` (or set `FSR411_ADAPTER`) so every leg targets the intended GPU.
- **Acceptance bar:** Interleaved A/B (`--pairs 5`, `--warmup 30`, `--iters 100`), requiring `speedup_pct >= 1.0` AND `paired_t_stat <= -2.5` for `EXACT`/`INEXACT`, and `speedup_pct >= 5.0` AND `paired_t_stat <= -2.5` for `APPROXIMATE`. Never compare unlocked boost runs against locked-clock runs.

## 3. Running Experiments (`eval.py` & `omp /autoresearch`)

Create an isolated track directory `autoresearch/tracks/<arch>_<scope>/` containing a `chain.template.json` and candidate HLSL files.

Evaluate candidate vs baseline (automatically acquires `autoresearch/.gpu.lock`, compiles via `.dxbc_cache`, verifies correctness, and runs interleaved A/B):

```powershell
python autoresearch/eval.py `
  --baseline autoresearch/tracks/lite_1080_exact/chain.template.json `
  --candidate autoresearch/tracks/<arch>_<scope>/chain.template.json `
  --fixtures-dir <fixtures_dir> `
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

`eval.py --track` and `verify_dll.py --tier` share one three-tier accuracy system:

- **`EXACT`** (`exact`): `mismatch_bytes == 0` across **all** available fixtures (`--all-fixtures`: structured, random, zero, plus real if present). Default shipping bar; `KEEP_EXACT`.
- **`INEXACT`** (`inexact`): `psnr_db >= 50.0` (override with `--min-psnr-db`), `max_abs_i8 <= 2`, `hist_gt4 == 0`, `abs(signed_bias) <= 0.05`, `hist_d2 / total_bytes <= 0.005`. End-to-end `verify_dll.py --tier inexact` additionally gates on `psnr_db >= 48`, `abs(signed_bias) <= 0.005`, `q_corr >= 0.9999`, `p999_abs_diff <= 0.02`, `border_max_abs_diff <= 0.05`, and temporal stability on `temporal_mv_1080`. `KEEP` verdict is `KEEP_INEXACT` at the normal `>= 1%` A/B bar. **First-class GPU targets** — promote into `provider/shaders/targets/<arch>/` with `"accuracy_tier": "inexact"` and attach a `verify_dll.py --tier inexact` report.
- **`APPROXIMATE`** (`approximate`): `psnr_db >= 40.0` (default when `--min-psnr-db` is unset), `abs(signed_bias) <= 0.5`; end-to-end gates `psnr_db >= 38`, `abs(signed_bias) <= 0.02`, `q_corr >= 0.995`, `q_resid <= 0.03`, and a looser temporal-stability bound. Requires `speedup_pct >= 5.0` AND `paired_t_stat <= -2.5` (`KEEP_APPROX`) to justify the quality trade, **and** the P1–P4 ladder (synthetic → multi-scene → temporal/RCAS → visual side-by-side / real-scene verification). Mandatory visual proof must be attached to any PR promoting an `approximate` target. (`APPROX_FAST` is a deprecated alias for `APPROXIMATE`.)

### Automated Mutation Test Suite

`autoresearch/tests/mutation_test.py` injects real shader bugs into temporary copies of the Lite kernels (never modifying tracked files) and verifies that the harnesses actually kill them, while calibrating that benign 1-LSB noise is rejected by `EXACT` but accepted by `INEXACT`/`APPROXIMATE`:

```powershell
# Chain-level mutants (needs fixtures + built chain_bench)
python autoresearch/tests/mutation_test.py --mode chain --fixtures-dir <fixtures_dir>

# End-to-end DLL mutants (needs official Lite DLL, reference DLL, SDK, oracle)
python autoresearch/tests/mutation_test.py --mode all `
  --fixtures-dir <fixtures_dir> --dll <official_lite.dll> --ref-dll <ref.dll> `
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
2. Build and smoke-test via auto-discovered `--target <name>`:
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
