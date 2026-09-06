# TVM / TileLang — Investigation Notes (post-pilot)

## Why interested

- **TVM TensorIR / MetaSchedule**: structured loops/buffers/reductions, hardware-in-loop schedule search, possible DP4A tensorization.
- **TileLang**: LLM-friendly GPU DSL, current Turing/SM75 interest, TIR/TIRX foundation.

## Fasternet32 shape

- 480×270×32 spatial, partial 3×3 on 16 ch, pw 32→64, pw 64→32. Fits TIR block/grid mapping with `vi` loops.

## Integration sketch

1. **TVM**: Define `tir` prim func with `tir.Block` for each conv, match `te` compute, then `MetaSchedule` with `auto_tensorize` for `dp4a` if TIR has dp4a intrinsic. Need `tir.Intrin` for `__dp4a` similar to CUDA helper. Could reuse `tvm.target = cuda -arch=sm_75` with `tir.usmp`? Requires project-local uv env `bench/kernel_harness/environments/tvm/.venv`.

2. **TileLang**: Use `import tilelang.language as T`, define `T.Parallel(W*H)`, `T.Pipeline` for partial loops, `T.copy` for weights. TileLang already has TLX? Investigate `tilelang` SM75 example kernels.

## Dependency setup (uv)

```bash
uv venv --python 3.11 bench/kernel_harness/environments/tvm/.venv
uv pip install --python bench/kernel_harness/environments/tvm/.venv torch apache-tvm tilelang
```

Do NOT let dependency setup derail primary harness; treat as separate `task` after CUDA/Triton healthy.

## Blocker / Next

- Verify TVM `target= cuda -arch=sm_75 -mcpu=turing` supports DP4A custom tensorize.
- Verify TileLang sm_75 example compiles and lowers to `dp4a` not `mma`.
- Until then, this file is placeholder.
