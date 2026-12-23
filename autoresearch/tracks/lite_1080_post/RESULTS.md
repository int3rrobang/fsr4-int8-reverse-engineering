# Wave 2A — `lite_postpass.hlsl` optimization (FSR 4.1.2 Lite 1080p, Vega 8 `gfx902`)

## TL;DR

`lite_postpass` was 47.3% of the Lite 1080p frame on Vega 8 (locked baseline **30.71 ms**,
boost-clock **18.95 ms**). Two bit-exact shaders were produced, both with **0 mismatched
bytes** across `u1` (RGBA16F history), `u2` (R11G11B10F output color) and `u6` (RGBA8
recurrent) on the real Cyberpunk 2077 1080p POST fixture and 5 additional `u11` scratch
inputs (random / all-`0x80` extreme / zero / real-pre / synth):

| variant | t18 layout | locked (ms) | vs baseline | boost (ms) | vs baseline | exact |
|---|---|---:|---:|---:|---:|---|
| baseline `reimpl412_lite/lite_postpass.hlsl` | int8 | 30.71 | 1.00× | 18.95 | 1.00× | ref |
| `lite_postpass_opt_int8t18.hlsl` (drop-in) | int8 (unchanged) | 13.68 | **2.25×** (−55.5%) | 8.48 | **2.24×** (−55.3%) | 0/0/0 |
| **`lite_postpass_opt.hlsl`** (winner) | expanded `t18_f32` | **11.39** | **2.70×** (−62.9%) | **7.03** | **2.70×** (−62.9%) | 0/0/0 |
| `lite_postpass_approx.hlsl` (approx track) | expanded `t18_f32` | 11.27 | 2.73× | — | — | PSNR 86.3 dB (rejected) |

Both exact shaders compile with the pinned DXC flags and pass
`vega_dot4_dyn_dxil.py` (`unsafe_dot4_calls == 0`; the winner has **0** dot4 calls).

Locked numbers use `SetStablePowerState(TRUE)` (S_OK on this driver, low fixed clock);
boost numbers are the same 5-pair A/B without it. Paired t-stats are ≤ −1000 locked and
≈ −13 unlocked (see `experiments.jsonl`).

## Toolchain / fixture

- DXC 1.9.2602.17 (`cs_6_6`, `-E fsr4_model_v07_fp8_no_scale_postpass -O3 -enable-16bit-types
  -DLITE_K=1 -DLITE_UP=0 -DFFX_MLSR_COLORSPACE=0 -DFSR4_VEGA_DOT4_DYN=1`).
- Real fixture: 1080p POST (`t3` 1280×720 R11G11B10F, `t9` 1920×1080 RGBA16F, `t17` 2×1 R32F,
  `cbv1` 24,576 B, `u1/u2/u6_before`, `u11` 25,027,392 B pass-3 scratch, `t18_lite_std`).
  Dispatch `[60, 34, 1]`, 256 threads (`16×16` low-res pixels/workgroup, each thread writes a
  2×2 full-res block).
- `post_bench.exe` reproduces the provider's `rootPost_` contract (UAV12 + SRV19 + root CBV
  `b1`), uploads with `GetCopyableFootprints`, resets outputs from immutable copies, compares
  all three UAVs byte-for-byte (plus R11G11B10F PSNR when they differ), and times the single
  dispatch with `EndQuery(TIMESTAMP)` in interleaved A/B pairs.

## Experiment table (locked clock, `post_bench`, paired A/B)

| # | Hypothesis | Change | time (ms) | vs base | exact |
|---|---|---|---:|---:|---|
| E0 | baseline | `tile[4][4]` + XORs + clamp + 16×16 | 30.69 | 1.00× | ref |
| E1 | H2 only | drop `FSR4_DOT4_I8_BOTH` XORs + redundant rq `clamp()` | 28.91 | −5.8% | 0/0/0 |
| E2 | H1 only | cooperative LDS MuLaw tile (XOR/clamp kept) | 15.30 | −49.2% | 0/0/0 |
| E3 | H1a | direct 3×3 `r_input_color` loads + on-demand MuLaw (no tile) | 15.00 | −51.1% | 0/0/0 |
| E4 | H1+H2 | LDS tile + no XOR/clamp → **`lite_postpass_opt_int8t18.hlsl`** | 13.62 | −55.6% | 0/0/0 |
| E5 | H3 | geometry: 16×8 `[60,68,1]` / 8×16 `[120,34,1]` / 8×8 `[120,68,1]` / 16×4 `[60,135,1]` | 13.67 / 13.73 / 16.22 / 15.58 | −55.5 / −55.3 / −47.1 / −49.1% | 0/0/0 |
| E6 | H5 | `[loop]` instead of `[unroll]` on `pk` | 13.63 | ≈ E4 | 0/0/0 |
| E7 | H4 | **FP32 pre-expanded weights** in t18 (all stages) → **`lite_postpass_opt.hlsl`** | 11.31–11.39 | −62.9% | 0/0/0 |
| E7b | H4 hybrid | DW FP32 only, PW1/PW2/CT int dot4 | 12.50 | −59.2% | 0/0/0 |
| E7c | H4 hybrid | PW1 int only / PW2 int only / CT int only | 11.24 / 11.17 / 11.13 | ±1% | 0/0/0 |
| E8 | LDS stride | `OPT_TILE_STRIDE` 24→25/26/27/33 (bank padding) | ±1% | noise (25 kept) | 0/0/0 |
| E9 | Gaussian hoist | per-axis `xd/yd/xds/ydcc/yd2s` hoists (bit-exact) | 17.51 | **−52% regression** | 0/0/0 |
| E10 | code size | `[loop]` on DW `ky` / `ky+kx` | 11.52 / 11.43 | ≈0 | 0/0/0 |
| E11 | direct tile in f32 | 36 texture loads + 36 logs/thread instead of LDS | 17.51 | −54% regression | 0/0/0 |
| E12 | branchless Stage-1 | `inb ? Load4 : 0` instead of `continue` | 11.24 | +0.3% (noise) | 0/0/0 |
| E13 | register pressure | re-unpack `pv` inside `pk` loop | 11.45 | +0.2% (noise) | 0/0/0 |
| E14 | approx track | `exp2`/`log2`, `tanh`, round-half-up requant | 11.27 | +0.8% vs exact | PSNR 86.3 dB |

Verdicts: **H1 (LDS cooperative MuLaw tile) is the dominant win** (kills the dynamically
indexed `float3 tile[4][4]` VGPR spill to DDR4 local memory and reduces `ApplyMuLawLite`
logs from 16/thread to 2.25/thread); **H4 (FP32 expanded weights) is the second big win**
(replaces 961 quarter-rate-emulated dot4 chains); H2 is a free 5.8%; H3/H5/E8/E12/E13 are
noise-level; E9/E11 regress (compiler scheduling / texture latency); the approx track has
no meaningful headroom because transcendentals are only ~8% of the kernel.

## Where the remaining time goes (measured primitives)

Synthetic probes run through `post_bench` at the same dispatch (522,240 threads, locked):

| probe | work per thread | time (ms) | per-op |
|---|---|---:|---:|
| `probe_add` | 2304 FADD (16 chains × 144 iters) | 4.28 | 1.86 µs |
| `probe_fma` | 2304 `a*w + c` | 4.28 | identical → driver fuses mul+add to FMA |
| `probe_dot4b` | 3840 dependent `dot4add_i8packed` | 41.7 | **≈7.8× FADD** (four quarter-rate int muls + adds) |
| `probe_load1` | 960 uniform `Load4` + 960 adds | 3.02 | loads ≈ 1.24 ms (1.3 ns each) |
| `probe_exp` | 36 `exp` | 0.39 | ≈0.011 µs each |
| `probe_lds` | 36 float4 LDS reads + preload/barrier + 108 adds | 2.45 | — |

Estimated budget of the 11.4 ms winner:

- **3840 FP32 MACs (DW 2304 + PW1 512 + PW2 512 + CT2D 512) ≈ 7.1 ms (63%)** — at ~85% of
  Vega 8 FP32 peak; mathematically fixed by the model (the `pk` 2×2 amortizes ConvNeXt 4×).
- 960 uniform float4 weight loads ≈ 1.2 ms (11%).
- 36 LDS tile reads + preload/barrier ≈ 1.5–1.8 ms (14%).
- ~84 `exp` (CT2D sigmoids/tanh, 36 Gaussian, 12 RemoveMuLaw) ≈ 0.9 ms (8%; removing all
  `exp` only saved 0.53 ms in `fake_exp`).
- scratch/texture loads, rq arithmetic, stores ≈ 1 ms.

So the exact kernel is within ~7% of the sum of its measured primitive costs; further gains
would require fewer MACs or a 2×-rate arithmetic path, and exact FP16 accumulation is
impossible (products ≤ 16384 need 14 significand bits; sums reach 2.36 M).

## Correctness

- `post_bench` compares `u1` (16,588,800 B), `u2` (8,294,400 B), `u6` (8,294,400 B)
  byte-for-byte between baseline and candidate.
- Real fixture + 5 extra `u11` inputs (`u11_real_pre`, `u11_synth_seed42`,
  `u11_synth_zero`, 25 MB uniform random, 25 MB all-`0x80`): **0/0/0 mismatches** for both
  exact variants (the random/extreme inputs exercise the full int8 range in the FP32 sums).
- DXIL audit: `unsafe_dot4_calls = 0` for both (`lite_postpass_opt.hlsl`: 0 dot4 calls;
  `lite_postpass_opt_int8t18.hlsl`: 960 dot4 calls, all operands runtime loads/packs).

## Files

- `lite_postpass_opt.hlsl` — best exact kernel. Requires the expanded t18 buffer from
  `gen_t18_f32.py`; zero `dot4AddPacked`; same root signature/bindings.
- `lite_postpass_opt_int8t18.hlsl` — drop-in exact kernel, original int8 t18 (no host change).
- `lite_postpass_approx.hlsl` — approx-track experiment (PSNR 86.3 dB vs exact, only +0.8%;
  kept for the record, not recommended).
- `gen_t18_f32.py` — expands the 27,392-byte Lite t18 into the 49,152-byte `t18_f32` layout:
  original bytes at `[0,27392)` (biases unchanged) + FP32 weights at
  `32768` (DW 9×16×16), `41984` (PW1 32×16), `44032` (PW2 16×32), `46080` (CT2D 4×8×16).
  (Note: each CT2D row is **16** int8 weights = 4 dwords, 64 B after expansion.)
- `post_bench/post_bench.cpp` + `CMakeLists.txt` — standalone D3D12 A/B benchmark/verifier.
- `tools.py` — compile + audit + lock-guarded `post_bench` runner (paths passed as CLI args).
- `experiments.jsonl` — machine-readable A/B records.

## Host integration note (for `lite_postpass_opt.hlsl`)

The provider's t18 resource is already `kInitializerSize = 131072` B
(`public/provider/host/provider.h:56`) and the Lite t18 payload is uploaded once in
`frame.cpp` `UploadBuffer(initializer_, t18, 131072, ...)`. The expanded layout is only
49,152 B, and the original 27,392 B stay at offset 0, so other passes that read t18 below
27,392 are unaffected. Integration is therefore: expand the carved 27,392-byte t18 payload
into the 131,072-byte upload buffer (offsets `32768..48128`) at carve/init time and swap
the POST shader blob to `lite_postpass_opt.hlsl` — no new resource, descriptor, or root
signature changes. (Host edits are outside this track's ownership.)

## Reproduction (CLI, no hardcoded paths)

```text
# 1) build the bench
cmake -S post_bench -B post_bench/build -A x64
cmake --build post_bench/build --config Release

# 2) compile + audit the variants (paths via CLI; see tools.py BASE_FLAGS)
python tools.py  # or import tools.compile_shader(src, out)

# 3) expand t18 for the winner
python gen_t18_f32.py --src <t18_lite_std.bin> --out <t18_f32.bin>

# 4) locked 5-pair A/B (always under bench/.gpu-benchmark.lock via tools.run_bench)
post_bench.exe --dxbc-a <baseline.dxbc> --dxbc-b <opt.dxbc> \
  --dispatch-a 60,34,1 --dispatch-b 60,34,1 \
  --post-dir <fixture_post> --u11 <u11_after_pass3_full.bin> \
  --t18-a <t18_lite_std.bin> --t18-b <t18_f32.bin> \
  --warmup 3 --iters 10 --pairs 5 --stable-power
```
