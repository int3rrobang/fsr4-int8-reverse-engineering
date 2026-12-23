# Wave 2D — Track A (`EXACT`, 0 mismatched bytes): exact FP32 matmul on `pass1..3`

## Result

**KEEP_EXACT** — all three neural passes (`lite_pass1`, `lite_pass2`, `lite_pass3`) now
accumulate every int8×int8 dot product in IEEE-754 `float32` against a host-pre-expanded
float initializer bound as the read-only `t18` SRV (`t18_fixture: t18_lite_std_exact.bin`).
`mismatch_bytes == 0` on all 3 fixtures against **both** `lite_1080_exact` and
`lite_1080_exact_combined`.

| Benchmark (real fixture) | Baseline `lite_1080_exact` | Candidate `lite_1080_exact_w2` | Speedup |
|---|---:|---:|---:|
| 8-pair `--stable-power` | 22,217.8 µs | 14,190.7 µs | **+36.13%** (t = −48.5) |
| 8-pair `--stable-power` vs Wave 1 combined | 21,106.1 µs | 14,187.0 µs | **+32.78%** (t = −7182) |
| 5-pair unlocked (no `--stable-power`) | 13,056.8 µs | 9,227.5 µs | **+29.33%** (t = −33.4) |
| 5-pair unlocked vs Wave 1 combined | 12,414.1 µs | 9,236.6 µs | **+25.60%** (t = −35.3) |

Per-pass (clock-locked 8-pair, µs):

| Pass | Baseline | Wave 1 combined | Wave 2D | vs baseline |
|---|---:|---:|---:|---:|
| `pass0_post` | 5.9 | 6.1 | 6.1 | — |
| `lite_pass1` | 11,056.3 | ~10,975 | 7,305.0 | **1.51×** |
| `lite_pass2` | 4,756.6 | ~4,609 | 2,896.0 | **1.64×** |
| `lite_pass3` | 6,383.0 | ~6,208 | 3,968.5 | **1.61×** |
| epilogues (×3) | 16.0 | 16.0 | 16.0 | — |

## Why it is 100% bit-exact

Every weight and every activation in FSR 4.1.2 Lite is a signed int8 in `[-128, 127]`.
The largest dot product in the chain is the 3×3, 16-channel stage: `K = 9 × 16 = 144`
MACs, so every partial sum and every final sum is an integer with
`|v| ≤ 144 × 128 × 128 = 2,359,296 < 2^24 = 16,777,216`.

* each product `a·w` is an integer `≤ 16,384` → exact in float32;
* each FMA `acc = a·w + acc` has an exact integer result `< 2^24` → the single rounding
  is a no-op, so the result is exact regardless of summation order or FMA fusion;
* `unpack_s8s32` + `(float4)` converts int8 → float32 exactly; `fptosi` converts the
  exact integer float back to int exactly;
* requantization keeps the original integer formula
  `(v + 2^(s-1) - 1 + ((v >> s) & 1)) >> s` and the original `pack_clamp_s8` saturation.

The host generator (`gen_t18_exact.py`) reads `t18_lite_std.bin` and writes one mixed
fixture `t18_lite_std_exact.bin` (generated into the external fixtures dir, never
committed):

| Region | Offset | Layout |
|---|---:|---|
| original int8 t18 (verbatim, zero-padded to 128 KiB) | `0` | unchanged, used by any remaining int8 pass |
| float32 weights | `131072 + 4·X` | weight at original int8 byte offset `X` |
| float32 biases | `262144 + X` | bias int32 at original byte offset `X` (contiguous) |
| float16 weights (H2 experiment, unused) | `294912 + 2·X` | binary16 (exact for int8) |

Command used to create the fixture (paths supplied on the CLI; no paths in the script):

```
python gen_t18_exact.py --in <fixtures>/t18_lite_std.bin --out-dir <fixtures>
```

## Hardware bottleneck analysis (why this wins and where the ceiling is)

Probes (single-pass kernels timed through `eval.py`, same `--stable-power` state):

* Pure FMA throughput of this Vega 8 in the stable-power state: **≈ 332 G FMA/s**
  (16- and 32-accumulator probes both 2.50–2.56 ms for 829.4 M FMAs). This is the
  effective issue limit (~1 wave64 vector instruction per cycle per CU at the state's
  clock).
* Baseline `dot4add_i8packed` on Vega 8 lowers to 4× `v_mul_i32_i24_sdwa` + 3× `v_add`
  = **7 vector instructions per 4 MACs** (43.6 G dot4/s measured, ≈ 1.75 instr/MAC).
* Exact FP32 path = **4 `v_mad_f32`/`v_mac_f32` per 4 MACs** = 1.0 instr/MAC → the
  measured pass2 FMA time (2.50 ms) is literally the pure-FMA probe time; the residual
  per-pass gap is requantization + activation unpack + misc.

Probe experiments that shaped the design:

| # | Experiment | Outcome | Verdict |
|---:|---|---|---|
| 1 | H1: pass2+pass3 f32 matmul via `t18_f32` SRV | 0 mismatch, pass2 4760→2903, pass3 6385→4582, chain 22.23→18.14 ms (+18.4%) | **KEEP** |
| 2 | H1+H3: all three passes f32 | 0 mismatch, pass1 11.37→7.31, chain 22.91→14.73 ms (+35.7%) | **KEEP** |
| 3 | H4a: loop-order restructure (oc inner, 4-way interleave) | 2951 vs 2963 µs (no change) | REJECT_NOISE |
| 4 | Probe: weight loads → constants | invalid (DXC folded 60% of the FMAs; not a valid baseline) | — |
| 5 | Probe: 4× fewer weight loads (same FMAs) | 2904 vs 2944 µs → uniform scalar weight loads are essentially free | — |
| 6 | Probe: non-uniform (vector) weight address | 10,819 vs 3,041 µs (3.5× slower) → confirms scalar `s_load` | — |
| 7 | Probe: 64-byte weight window (L1-resident) | 2833 vs 2900 µs → cache misses are not the bottleneck | — |
| 8 | H2: LDS-staged weights (uniform broadcast reads) | 10,606 vs 3,044 µs (−49%): DXC scalarizes `groupshared float4` reads into 4× `load float` | REJECT |
| 9 | H2: f16 weights (`Load2` + 4× `f16tof32` per float4) | 0 mismatch, pass2 5436 vs 3063 µs (1.77× slower): conversion adds 4–6 instr/dot4 while loads are free | REJECT |
| 10 | H4: 2 horizontally adjacent pixels/thread (share weight loads, 12 vs 18 input loads) | 0 mismatch, pass2 4441 vs 2900 µs (register pressure / occupancy) | REJECT |
| 11 | H4: same with sequential stage 3 (lower VGPRs) | 0 mismatch, 3236 vs 2899 µs (still slower) | REJECT |
| 12 | Probe: rolled stage-1 tap loop (code size 1/3) | 2900 vs 2899 µs → I-cache is not a bottleneck | — |
| 13 | H1b: float requant via HLSL `round()` (`Round_ne`) | 0 mismatch, pass2 3127 vs 3060 µs (−1.5%): `v_rndne_f32` is quarter-rate | REJECT |
| 14 | H1c: float requant via 1.5·2^23 magic constant | 0 mismatch with `precise`, 3127 vs 3060 µs (−1.5%): two-literal `mad` cannot use `v_mac_f32` | REJECT |
| 15 | Magic requant verification probe | DXC folds `(y + M) − M` at −O3 even with `precise`; runtime `M` also folded → trick unusable | — |
| 16 | Pass3: remove mid-shader `tensorSizes[4]` guard branch (stage 4 was a separate basic block) | 0 mismatch, pass3 4538→3971 µs (−12.5%): stage 4 now schedules with stages 1–3 | **KEEP** |
| 17 | Pass3: prefetch the 4 CT2D skip loads to kernel entry | 0 mismatch, pass3 4544 vs 4538 µs (16 extra live VGPRs hurt) | REJECT |
| 18 | Pass2: remove dead `x >= 480 || y >= 270 || x >= sx || y >= sy` guard | 0 mismatch, neutral | **KEEP** (cleanup) |

## Files in this track

* `gen_t18_exact.py` — fixture generator (int8 t18 → mixed int8/f32/f16 fixture).
* `lite_pass1_f32.hlsl`, `lite_pass2_f32.hlsl`, `lite_pass3_f32.hlsl` — the three
  bit-exact FP32-matmul kernels (Wave 1 optimizations kept: exact wave-fill geometry,
  fully unrolled loops, no redundant clamp, AoS uint4 LDS for pass1's 2×2 downsample).
* `chain.template.json` — candidate chain template (`t18_fixture: t18_lite_std_exact.bin`,
  pass1/2/3 → `*_f32.hlsl`, `has_dot4: false`).
* `RESULTS.md` — this file.

## Verification commands (reproducible)

```powershell
# Correctness (all 3 fixtures, both baselines)
python public/autoresearch/eval.py --baseline public/autoresearch/tracks/lite_1080_exact/chain.template.json `
  --candidate public/autoresearch/tracks/lite_1080_exact_w2/chain.template.json `
  --fixtures-dir <fixtures> --fixture real --dxc <dxc> --vega-fix --correctness-only
# (repeat with --fixture synth_seed42 / synth_zero and with tracks/lite_1080_exact_combined)

# Clock-locked paired A/B (8 pairs)
python public/autoresearch/eval.py --baseline public/autoresearch/tracks/lite_1080_exact/chain.template.json `
  --candidate public/autoresearch/tracks/lite_1080_exact_w2/chain.template.json `
  --fixtures-dir <fixtures> --fixture real --dxc <dxc> --vega-fix --stable-power `
  --warmup 10 --iters 20 --pairs 8 --record --note "..."

# Unlocked 5-pair A/B: same without --stable-power, --warmup 10 --iters 10 --pairs 5
```

All four benchmark runs are appended to `public/autoresearch/results/results.jsonl`.
