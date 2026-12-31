# Vega 8 (`gfx902`) packed-FP16 research tracks — `APPROXIMATE`

Status: **research tracks only. Not yet a buildable `--target`.** Each track is
benchmarked standalone through `chain_bench` / `pre_bench` / `post_bench` against its
exact-FP32 (`fp32-exact`, alias `vega-opt`) counterpart. Integration into a provider DLL (pass table,
unified `t18` layout, pass-count change) is the next step and is intentionally not
claimed here.

All numbers: AMD Radeon Vega 8 (`gfx902`, 8 CUs, DDR4), 1080p Lite Standard,
`SetStablePowerState(TRUE)` ("locked") and unlocked ("boost"), paired A/B, 5 pairs.

| Pass | `vega-opt` locked / boost | track locked / boost | speedup (locked) | quality vs exact |
|---|---:|---:|---:|---|
| PRE | 5.40 / 3.49 ms | **3.00 / 2.24 ms** | 1.80x | `u11` 55.6 dB, `u3` 51.6 dB |
| pass1 | 7.61 / 4.75 ms | **4.19 / 2.68 ms** | 1.82x | 43.8-44.6 dB (`synth_zero` exact) |
| pass2 | 2.99 / 1.89 ms | **1.94 / 1.39 ms** | 1.54x | 47.1-48.7 dB |
| pass3 (3a+3b) | 4.11 / 2.99 ms | **2.83 / 2.25 ms** | 1.45x | 47.1-48.7 dB |
| POST (a+b) | 10.89 / 6.77 ms | **7.09 / 4.56 ms** | 1.53x | `u2` 77-82 dB |

Sum of the table: ~19.9 ms locked / ~13.1 ms boost versus ~31 / ~20 ms for `vega-opt`.
Treat the sum as an estimate: passes were measured in separate harnesses, and
`pass2`/`pass3` were benchmarked with a stock `pass1` in the chain.

## Caveats you should know before building on this

- **Different `t18` layouts per track.** Each track has its own `gen_t18_*.py`; they
  all fit the stock 131,072 B initializer but place tables at *different offsets*
  (e.g. `pass2/3` use duplicated `(w,w)` dwords at 32768+, `POST` uses the same range
  for single FP16). A merged provider needs one reconciled layout.
- **PRE drops 3x3 depth dilation and uses bilinear history** to reach 3.0 ms
  (`u3` stays 51.6 dB on the fixture, but silhouette/temporal behaviour on moving
  content is unverified; restoring dilation costs ~0.4 ms).
- **Pass count changes** (`pass3` -> `3a`+`3b`, `POST` -> `a`+`b`); the provider's
  fixed 10-pass table and `POST` root-signature plumbing need updating.
- Quality was gated per pass on synthetic + one real fixture. No end-to-end
  `verify_dll.py --tier approximate` run exists yet, and the `approximate` tier
  requires visual side-by-side proof in a PR that promotes a target.

## Tooling notes

- **Radeon GPU Analyzer** (`rga`, MIT, not on winget; GitHub releases of
  `GPUOpen-Tools/radeon_gpu_analyzer`) disassembles a compiled DXBC to real `gfx902`
  ISA in ~2 s without taking the GPU lock:
  `rga -s dx12 -c gfx902 --cs-blob k.dxbc --isa k.isa -a k.csv`.
  It reports VGPRs, spills, LDS and ISA size. It found that most first-draft kernels
  used 84+ VGPRs and 60-87 KB of ISA (Vega's L1 I-cache is 32 KB).
- Vega 8 findings (also useful for `targets/vega_gfx9/README.md`):
  - `v_pk_fma_f16` only appears for `mad()` on `float16_t2` with a *broadcast scalar
    weight* and *two pixels packed per register*; `a*b+c`, channel-pair packing and
    `Load<float16_t*>` all lose (the last is a 16-25x driver trap).
  - `WaveReadLaneFirst(tid >> 6)` makes weight loads scalar (free); non-uniform
    weight addresses fall to the vector path (~3.5x slower).
  - Winograd F(2x2,3x3) did not pay off at 16 channels: transform + LDS reduction
    cost more than the 2.25x MAC saving.
  - Boost clocks do not help memory-latency-bound kernels (DDR4 is fixed); check
    unlocked as well as locked.

Each track directory has its own `RESULTS.md` with the full experiment log and a
reproduction command.
