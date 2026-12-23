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
- **Acceptance bar:** Interleaved A/B (`--pairs 5`, `--warmup 30`, `--iters 100`), requiring `speedup_pct >= 1.0` AND `paired_t_stat <= -2.5`. Never compare unlocked boost runs against locked-clock runs.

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

## 4. Two-Track Correctness Policy

- **Track A (`EXACT`):** `mismatch_bytes == 0` across **all** available fixtures (`--all-fixtures`: structured, random, zero, plus real if present). Required before promoting into `provider/shaders/`.
- **Track B (`APPROX_FAST`):** Measured against `--min-psnr-db` (default `40.0 dB`), plus end-to-end visual/temporal stability (`badexp=0`, `d_temp`). Stays inside `autoresearch/tracks/` unless explicitly introduced as an opt-in experimental target.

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
3. Run the full 12-case GPU verification matrix + per-pass timestamps:
   ```powershell
   python provider/scripts/verify_dll.py --dll <new.dll> --ref <generic_or_baseline.dll> --json-out <report.json>
   ```
   Confirm `12/12 PASS`, `badexp=0`, and `0` mismatched bytes vs reference.
4. Run the privacy & binary audit before opening a PR (see `CONTRIBUTING.md`).
