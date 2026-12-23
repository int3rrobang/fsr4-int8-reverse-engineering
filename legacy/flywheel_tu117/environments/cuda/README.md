# CUDA Environment — TU117

- Toolkit: CUDA 13.2 (`nvcc 13.2.78`, `cuobjdump` present, driver 610.62 UMD 13.3) — installed 2026-08-29, see `research/cuda_toolkit_status.json`.
- Target: `sm_75` TU117 GTX1650, **NO Tensor Cores**.
- Primitive: `__dp4a` / `IDP.4A.S8.S8` via `dp4a_helper.cuh` abstraction `dp4a_i8x4(a,b,acc)`.
- Build: `nvcc -arch=sm_75 -O3 -std=c++17 kernels/fasternet32/backends/cuda/fasternet32.cu -o build/... --ptxas-options=-v -lineinfo`
- Registers / SASS verifiable via `cuobjdump --dump-sass` / `ptxas -v`.

See `harness/backends/cuda/backend.py` for detection.
