# Triton Turing Environment — TU117 GTX1650 (sm_75, NO Tensor Cores)

This is the **research** backend. Do NOT transplant Triton runtime into FidelityFX provider.

## Hardware fact

- GPU: NVIDIA GeForce GTX 1650 Mobile — TU117, `sm_75`, **NO Tensor Cores** (unlike TU116/117 1650 Super). Verified via `FidelityFX-SDK_WithFSR4_int8/Kits/FidelityFX/upscalers/fsr4/test/Measure-FSR4Int8.ps1` / native probe → compute 7.5, feature level 12_1, wave32, no Tensor Core.
- Useful execution path for FSR4 INT8 body is **SIMT DP4A** (`__dp4a` / `IDP.4A.S8.S8`), not `mma.sync` int8/int4.

Do NOT build Triton kernels around `mma.sync` — they will be unavailable on TU117.

## Environment location

Project-local `uv` env: `bench/kernel_harness/environments/triton/.venv` (or sibling). Created via `uv`, no global site-packages mutation.

## Target / toolchain

- Python version: pinned in `environment.json` (≥3.10, we use 3.11/3.12 for Triton compatibility)
- CUDA toolkit: 13.2 (`nvcc 13.2.78`, driver 610.62 UMD 13.3) — see `research/cuda_toolkit_status.json`
- PyTorch: version pinned in `environment.json` (CUDA 12.x/13.x wheel matching toolkit)
- Triton fork: **Chennesxu/triton-turing** (Turing-capable) or appropriate pinned `openai/triton` version with sm_75 support — record commit in `environment.json`
- GPU target: `sm_75` explicitly (`-arch=sm_75` for CUDA, `target="cuda:75"` or device capability for Triton)

## DP4A strategy

Triton generic `tl.dot(int8, int8)` may lower to Tensor Core on sm_80+ but on sm_75 should lower to DP4A **or be inefficient**. Inspect PTX/SASS to verify NO `mma.sync`.

Trusted helper: Triton kernels should use via helper abstraction:

```python
@triton.jit
def dp4a_i8x4(a, b, acc):
    # Hides PTX; LLM-facing kernel stays readable
    return tl.inline_asm_elementwise("dp4a.s32.s32 $0, $1, $2, $3;", "=r,r,r,r", [a,b,acc], dtype=tl.int32, is_pure=True)
```

Prefer presenting `dp4a_i8x4(a,b,acc)` to agents rather than raw `tl.inline_asm`. See `kernels/fasternet32/backends/triton/kernel.py` for sketch.

Verify with `ptxas -v` / `cuobjdump --dump-sass` — expect `IDP.4A.S8.S8`, NOT `HMMA`/`IMMA`.

## Setup (uv)

```bash
uv venv --python 3.11 bench/kernel_harness/environments/triton/.venv
uv pip install --python bench/kernel_harness/environments/triton/.venv torch --index-url https://download.pytorch.org/whl/cu121
# then triton-turing:
uv pip install --python bench/kernel_harness/environments/triton/.venv git+https://github.com/Chennesxu/triton-turing.git@<pinned-commit>
# record:
python bench/kernel_harness/environments/triton/record_env.py
```

See `record_env.py` (creates `environment.json`).

## environment.json

Records: python version, uv env path, torch version, triton commit, cuda toolkit vs runtime, sm_75 confirmed, Tensor Core avoided, DP4A strategy.

## Status

Triton env creation is **authorized** per task (§11) but **not yet executed** beyond probing — to be completed when cuda/triton work continues. Until then `harness/backends/triton/backend.py: detect()` reports unavailable with reason.
