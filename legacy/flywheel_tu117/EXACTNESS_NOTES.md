# EXACTNESS_NOTES — FasterNetBlock<32,1> Backend-Native Exactness (TU117, sm_75)

**Semantic policy (2026-08-31 closure)**

- All three implementations represent the same operator: 480×270×32 NHWC, same weights `w0/w1/w2` + biases `b0/b1/b2` (FP16), same DP4A `int32` accumulations, same residual, same scales `quantScale0/1, actScale, outScale0/1, wScale`, same clamp/pack `[-128,127]` ( `[0,127]` after ReLU).
- **Exactness is backend-native:** `HLSL exact` = byte-identical to frozen HLSL baseline; `CUDA exact` = byte-identical to frozen CUDA `rintf` baseline; `Triton exact` = byte-identical to frozen Triton `libdevice.rint` baseline. SHA-256 exact (0 mismatches over 4147200 B per fixture) is the competition gate. `KEEP_EXACT` requires 20/20.
- `CUDA` and `Triton` intend byte-identical (same `RoundEven`, same left-to-right `float32`). They are byte-identical on all 20 fixtures after the fix.
- `HLSL` vs `CUDA/Triton` byte-identity is **intentionally not required** after the RoundEven fix. Sparse one-step differences remain due to HLSL `fast` evaluation.

**Proven rounding correction**

- Production HLSL uses `Round_ne` / round-to-nearest-even (`round`/`libdevice.rint`, HLSL `Round_ne` = `dx.op.unary.f32 26`). Earlier `roundf` / `libdevice.round` (away-from-zero) was a reconstruction error. Fixed:
  - CUDA: `rintf` (`round_half_to_int` uses `rintf`, not `roundf`)
  - Triton: `libdevice.rint` (not `round`), with `tl.full(..., dtype=tl.float32)` for all scales/reciprocals (`1/quantScale`, `quantScale*wScale`, etc.) kept `f32`, and `acc.to(tl.float32)*scale + bias` left as `f32` until `rint`.

**Residual backend-native FP difference (after RoundEven match)**

- HLSL DXIL marks arithmetic `fast` (`fadd`/`fmul` reassoc/contract permitted). NVIDIA D3D12 backend may reassociate ` (a*wScale)*actScale` → `a*(wScale*actScale)` and contract `a*wScale*actScale+bh` → `fma`, etc., context-sensitively. CUDA/Triton use different compiler lowering (`(float)acc * wScale * actScale` left-to-right, no contraction). This is documented as a backend-native evaluation difference, not a semantic bug.
- Measured over 20 fixtures (82944000 B total): `537` differing bytes HLSL vs CUDA/Triton (`0.000647%`), `max |Δ| = 1`, `100%` of diffs are `±1` (`-1:275, +1:262`), interior-dominated, sparse at final requant `±0.5` thresholds. Zero/ones/sequential/checker are 0 diff; seeded_random/edge 13–66 bytes per 4 MB (`0.0003–0.0016%`). Example `seeded_random 0` word 7 previously `±1` at ch 29 is now HLSL vs CUDA differs at different locations.
- Subtractive cancellation (`acc*wScale*actScale + bias + resid`) magnifies tiny pre-residual `~1 ULP` at ~1.8 to `~16–48 ULP` at ~0.05 before `round`, enough to cross `x.5`.
- Language: do not call final `int8` `±1` "1 ULP". It is a sparse one-quantization-step output difference caused by backend-native fast-math evaluation; upstream FP ULP and quantized byte delta are distinct. Use the compare tool for byte deltas, keep FP-ULP diagnostics separate.

**How to verify**

- Frozen baselines 20/20 exact vs own oracle via `harness/compare_output.py`:
  ```bash
  PYTHONPATH=bench/kernel_harness python bench/kernel_harness/harness/compare_output.py --backend hlsl --aggregate  # 20/20
  PYTHONPATH=bench/kernel_harness python bench/kernel_harness/harness/compare_output.py --backend cuda --aggregate  # 20/20, byte-identical to triton
  ```
- Full byte outputs stored compressed per backend: `bench/kernel_harness/results/reference/<hlsl|cuda|triton>/<family>-<seed>.bin.gz` (~83 MB raw → ~compressed). `expected_output_hashes.<backend>.json` holds SHA256. Legacy `expected_output_hashes.json` is now `hlsl`-native for backward compat.
- Diagnostic: `python harness/compare_output.py --ref results/reference/<backend>/seeded_random-0.bin.gz --cand /tmp/cand.bin` reports `differing_bytes`, `max_abs_delta`, `mean_abs_delta`, histogram, `per_channel`, `boundary vs interior`, first mismatches. `SHA remains gate; diagnostic is for SALVAGE_INEXACT`.

**Challenge outcome**

- `KEEP_EXACT`: 20/20 byte-identical + convincingly faster.
- `SALVAGE_INEXACT`: not exact but mechanism may be useful; record `speedup_pct, cases_failing, differing_bytes/fraction, max_abs_delta, abs1_fraction, likely cause`.
- `DROP`/`UNSURE`: otherwise. No automatic inexact acceptance by threshold.

**Provenance**

- Exactness proven 20/20 4147200 B via `generate_references.py` + `compare_output` 2026-08-31 after RoundEven fix. HLSL `c0e3386354b7742f` (seeded_random 0) vs CUDA `475ab67bc90a1cc1` diff 25 bytes sparse ±1. D3D12 microkernel archival shows `fast` reassoc `a*(w*act)` vs `(a*w)*act` 1 ULP pre-residual → 16 ULP post-cancellation. Triton currently CPU-proxy byte-identical to CUDA until Windows Triton JIT available; DP4A via `tl.inline_asm_elementwise("dp4a.s32.s32")`.
