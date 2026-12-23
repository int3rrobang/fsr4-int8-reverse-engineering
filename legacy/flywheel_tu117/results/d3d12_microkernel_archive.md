# D3D12 Microkernel Findings — Archive (2026-08-31)

**Context:** Investigation into HLSL vs CUDA sparse ±1 differences for FasterNetBlock<32,1> pass4 quality, focusing on `x=373 y=39 ch=29` (seeded_random 0) and related threshold cases.

**Key experiments:**
- Isolated D3D12 HLSL microkernels `micro_A_cb.hlsl` (`((a*w2)*act+bh)+resid`), `micro_B_cb.hlsl` (`a*(w2*act)+bh+resid`), `micro_C_cb.hlsl` (`precise` variant) compiled `cs_6_6 -O3 -enable-16bit-types` and run via custom D3D12 harness `C:/tmp/micro_harness.cpp` (CBV b0 256 + UAV u0, rootSig, etc.) on TU117.
- Micro A (source-order `(a*w)*act`) gave `prod 0x401fffdf` (`2.499992`), Micro B (`a*(w*act)` reassoc) and C (`precise`) gave `0x401ffff6` (`2.4999976`), stock HLSL diagnostic `prod 0x40200002` (`2.500000477`). None yet matched `0x40200002` with simple `float` variants; residual `res` `0x3d60d200` vs `0x3d60d220` delta 16 at 0.054, vs stock `0x3d60d230` delta 16 further, showing `fast` reassoc + contraction involves residual addition too.
- DXIL inspection: `fmul fast` / `fadd fast` with `reassoc+contract` permitted, no explicit `fma` in DXIL, but NVIDIA backend may contract `a*w*act+bh` → `fma` and reassociate `a*(w*act)` vs `(a*w)*act` (1 ULP at 1.867). Subtractive cancellation `1.867 + (-1.812) -> 0.054` magnifies ~1 ULP pre-residual to ~16-48 ULP post-residual, enough to cross `RoundEven` 2.5 threshold. After `*invOut` and `RoundEven`, final `int8` differs by `±1`.
- HLSL diagnostic perturbation proved: adding `asuint(prod.y)` store at `2503196` offset changed output SHA `c0e33` -> `5d8bc3f` (+1 byte) and altered `prod` materialization, so diagnostic intermediates are not authoritative for stock lowering. Isolated microkernel is required for trustworthy `fast` characterization.
- FLOAT32 sanity: `a*(w*act)` `0x3fef1041` vs `(a*w)*act` `0x3fef1040` 1 ULP at `1.867`, confirmed `w_act` `0x38836125` etc.

**Conclusions (policy per final closure):**
- `RoundEven` mismatch was real reconstruction bug (CUDA `roundf`/`libdevice.round` away-from-zero vs HLSL `Round_ne`/`rint` even) — fixed to `rintf`/`libdevice.rint`.
- Residual sparse `±1` after RoundEven fix is **backend-native fast-math evaluation difference**, not a bug. HLSL DXIL `fast` permits reassoc/contraction context-sensitively; CUDA/Triton use left-to-right `float` without contraction. Differences are `0.000647%` bytes, `max|Δ|=1`, `100% ±1`, interior-dominated, at requant thresholds — exactly what microkernel shows.
- Exact emulation of opaque D3D12 driver lowering is **not required** for competition. Backend-native exactness is adopted; HLSL vs CUDA/Triton byte-identity intentionally not required. CUDA and Triton intend byte-identical (same `rint` + `float` order) and are verified 0 diff after fix.
- Further `FMA` tree brute-force, algebraic mismatch mining, and compiler delta-debugging **stopped** per policy; microkernel findings archived here.

**Artifacts:** `C:/tmp/micro_A_cb.hlsl`, `micro_B_cb.hlsl`, `micro_C_cb.hlsl`, `micro_harness.cpp` (fixed `Readback` desc, `list->Reset` removal), built `micro_harness.exe`, DXBC `micro_*.dxbc`. `bench/kernel_harness/results/cross_backend_diff.json` quantifies residual.

**Provenance:** 2026-08-31 TU117 GTX 1650 `sm_75` no Tensor Cores, DXC `cs_6_6 -O3`, driver `610.62`, CUDA `13.2`.
