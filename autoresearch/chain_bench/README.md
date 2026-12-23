<!-- SPDX-License-Identifier: MIT -->
# chain_bench

A C++17, Windows-only D3D12 pass-graph runner for hot-loaded DXBC compute
passes. It loads each shader blob at startup, builds PSOs on one hardware
adapter, resets scratch from an immutable GPU copy for each run, and can verify
an output slice or collect interleaved A/B GPU timestamp measurements.

## Build

```powershell
cmake -S . -B build -A x64
cmake --build build --config Release
```

`chain_bench.exe` is intentionally not launched by a build. It links only
Windows D3D12/DXGI and the C++ standard library. Adapter selection prefers a
GeForce 1650, then a hardware adapter matching `FSR411_ADAPTER`, then the first
hardware adapter.

## Chain manifest

Paths in a manifest are interpreted relative to the process working directory.
The manifest is strict JSON and requires `name`, `scratch_size`, `t18_bin`,
`cbv0_bin`, `u11_init_bin`, `compare_offset`, `compare_size`, and a nonempty
`passes` array. Each pass requires `name`, `dxbc`, `root`, and three positive
`dispatch` dimensions. `root` is `epi`, `compute`, or `nocbv`; optional
`barrier_after` defaults to `true`. Binary inputs may be smaller than scratch
or the 512-byte CBV allocation and are zero-padded where applicable. For A/B,
chains must share identical initial scratch, t18, CBV contents, and comparison
geometry so the shader graph is the changed variable.

Descriptor tables match the provider layout: 12 raw UAVs at u0-u11, 19 raw
SRVs at t0-t18, with scratch bound to u11 (heap slot 11) and the t18 binary
bound at t18 (heap slot 30). `epi` uses UAV12 plus root CBV b0; `compute` uses
UAV12, SRV19, and root CBV b0; `nocbv` uses UAV12 and SRV19.

## CLI

```text
chain_bench.exe --chain chain.json [--chain-b chain_b.json]
  [--ref-out reference.bin] [--dump-out output.bin]
  [--warmup 20] [--iters 50] [--pairs 5] [--flush-mb 0]
  [--stable-power] [--correctness-only] [--json-out result.json]
```

Correctness always runs once for A, and once for B when present, from a fresh
scratch reset. A/B output is compared bytewise; with `--ref-out`, B (or A in
single-chain mode) is compared with the reference slice. Reference files must
contain exactly `compare_size` bytes. `--dump-out` writes chain A's final
comparison slice. Timing resets scratch before each timestamped pass sequence;
pass and full-chain durations are reported in microseconds. `--flush-mb` clears
a separate raw UAV buffer before each measured iteration to perturb cache state;
it is outside the timestamp interval. `--stable-power` is best-effort and does
not fail the run when unavailable.

JSON output uses schema `chain_bench_v1`. Percentiles use nearest-rank order
statistics; standard deviation is population standard deviation. The paired
t-statistic uses sample standard deviation of per-pair B-minus-A medians.
Timing results are local measurements and should only be interpreted alongside
adapter/clock controls appropriate to the experiment.
