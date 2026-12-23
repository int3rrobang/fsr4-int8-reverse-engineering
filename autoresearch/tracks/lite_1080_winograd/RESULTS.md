# Wave 3A — Winograd `F(2×2, 3×3)` on FSR 4.1.2 Lite Stage-1 (`lite_pass1/2/3`)

All GPU work ran through `public/autoresearch/eval.py` (arbiter-serialized on
`bench/.gpu-benchmark.lock`). Times are `chain_bench` per-pass medians in µs on
Vega 8 (gfx902), real Cyberpunk 1080p fixture unless noted.

## Result summary

| Track | Chain | vs original baseline (stable power) | vs original (unlocked) | vs Wave 1 combined (stable) | vs Wave 1 combined (unlocked) | Correctness |
|---|---|---:|---:|---:|---:|---|
| **EXACT** | **`chain.template.json`** (Winograd pass1 only) | **+8.51 %** (t = −937.9) | **+7.68 %** (t = −6.05) | **+3.67 %** (t = −33.2) | **+3.77 %** (t = −4.84) | **0 mismatched bytes** on `real`, `synth_seed42`, `synth_zero` |
| EXACT | `chain_all3.template.json` (Winograd pass1+2+3) | +7.81 % (t = −21.7) | — | +2.9 % (3-pair probe) | — | 0 mismatched bytes (all 3 fixtures) |
| APPROX | `chain_h4f16.template.json` (f16x2 accum, scale 1/32) | **−15.75 %** (slower) | — | — | — | PSNR **45.11 dB** (`real`) |

Final exact winner (`chain.template.json`): pass1 `lite_pass1_wino.hlsl`
(Winograd `F(2×2,3×3)` Stage-1, f32 exact), pass2/pass3 = Wave 1
`lite_1080_exact_p23` optimised kernels, `t18_fixture =
t18_lite_std_winograd.bin`.

Per-pass (stable power, 5 pairs): pass1 **11,055 → 9,847 µs (−10.9 %)**;
unlocked: 6,461 → 5,779 µs (−10.6 %).

## Exactness construction (bit-exact for every int8 input)

`G2 = 2·G = [[2,0,0],[1,1,1],[1,−1,1],[0,0,2]]` (integer), `U4 = G2 g G2ᵀ`
is an **exact integer** table (`|U4| ≤ 412` for pass1, 281 pass2, 195 pass3),
stored precomputed in the fixture (`gen_t18_winograd.py`):

- `[0, 131072)` original int8 `t18_lite_std.bin` (untouched)
- `[131072, 180224)` f32 `U4` tables, 16384 B per pass, layout `[v][oc][g][u][ic0]`
- `[180224, 204800)` f16 `U4` tables (exact, `|U4| ≤ 412 < 2048`), 8192 B per pass
- `[204800, 229376)` f16 `U4/32` tables (exact, for H4 f16 accumulation)

`V = Bᵀ d Bᵀᵀ` is exact integer (`|V| ≤ 512`); `M4 = V·U4` is an exact integer
in float32 FMA (`|M4| ≤ 16·512·1152 = 9.44 M < 2²⁴`); `Y4 = Aᵀ M4 A = 4·conv`
and `Y = Y4 >> 2` is an exact integer shift, so Stage 1 is **bit-exact for every
int8 input** (verified in Python on random/all-127/all-−128/checkerboard patches
and on the GPU on all three fixtures). `Y4` is folded in float32
(`|Y4| ≤ 9·869,376 < 2²⁴` for the real weights) and converted with `(int)`.

## Hardware findings (Vega 8 / gfx902, D3D12)

1. **AMD wave64 hardware quads are 2×2 in (GTID.x & 1, GTID.y)** — the wave
   covers 32 columns × 2 rows, and `WaveGetLaneIndex()` returns
   `4·(x>>1) + (x&1) + 2·y`. `QuadReadLaneAt/AcrossX/Y/Diagonal` work perfectly
   with quad lane `= (GTID.y<<1) | (GTID.x&1)` (verified field-by-field) and
   return garbage if lanes are 4 consecutive `GTID.x` in one row.
   `numthreads(32,4,1)` maps quads to `(GTID.x&1, GTID.y&1)` (verified).
2. **DXC scalarizes every `groupshared` vector load** (`uint4` → 4 dword
   `load i32, addrspace(3)`), with ~2–3 extra address ops per load. LDS weight
   delivery therefore costs 1024 dword loads/thread in the 4-lane design.
3. **Weight-table delivery dominates Winograd on this GPU.** With the weights
   hoisted out of the loop (measurement only), pass1 Stage 1 is **1.4 ms**
   (vs 6.6 ms baseline) — 4.7× faster. All the rest is feeding 16 KB of `U4`:
   - 16 KB table via L1 vector loads: 13.65 ms pass1 (L1 thrash, ~+7.7 ms)
   - 16 KB table staged in LDS (16 B/thread once): 10.33 ms (+4.3 ms, 1024 dword loads)
   - weights from a tiny hot window: 8.87 ms (+2.9 ms)
   - 1-thread-per-quad with wave-uniform scalar loads: 11.47 ms (Stage 2-4
     became 5.9 ms because 1 thread/quad unrolls Stage 2-3 4×; hot-weight floor
     6.0-7.2 ms)
4. **`dot2add` (`v_dot2_f32_f16`) is slow on gfx902**: f16 LDS table + dot2add
   gave 15.86 ms (vs 10.33 ms f32 LDS) even though it is exact and halves loads
   and MACs. `Load<float16_t4>` (`rawBufferLoad.f16`) is catastrophic (30.8 ms).
   `mad(float16_t2, …)` (H4) is also slower (15.24 ms) — no packed-f16 win here.
5. 128-thread groups (16 KB LDS table → 4 groups/CU = 2 waves/SIMD) are much
   better than 64-thread groups (1 wave/SIMD): pass2 4.72 ms vs 7.39 ms.
6. Pass2/pass3 Stage 1 is only 36 %/30 % of their dot4 work; the Winograd
   Stage 1 is ~11 % fewer instructions but the LDS staging + barrier + stalls
   make them neutral/slightly slower (pass2 4,457 → 4,719 µs, pass3
   6,002 → 6,470 µs). Pass1 (60 % Stage 1) is where Winograd wins.

## Experiment table (pass1 unless noted; stable power, µs)

| Variant | pass1 µs | vs W1 pass1 | Notes |
|---|---:|---:|---|
| Original baseline (`lite_pass1_opt`) | 11,055 | +4.0 % | 576 dot4 Stage 1 |
| Wave 1 combined pass1 | 10,624 | — | |
| **Winograd H1**: 4-lane quad, 16 KB U4 via L1 | 13,652 | −28.5 % | L1 thrash |
| Winograd + LDS U4 table (1024 dword loads) | 10,334 | +2.7 % | exact |
| **Winograd h2**: LDS + column-on-demand VGPR trim | **9,847** | **+7.3 %** | **winner** |
| Winograd h3: flat-float LDS array (fewer address ops) | 10,583 | +0.4 % | noise/neutral |
| Winograd h6: oc-split (8 oc at a time) | 18,222 | −71 % | driver spill/slow |
| Winograd h5: f16 LDS + `dot2add` (exact) | 15,856 | −49 % | dot2add slow |
| Winograd 4-lane + `Load<float16_t4>` f16 table | 30,789 | −190 % | rawBufferLoad.f16 slow |
| 1-thread-per-quad q1 (dp in regs) | 14,855 | −40 % | VGPR pressure |
| 1-thread-per-quad q1b (load per point) | 11,466 | −8 % | |
| 1-thread-per-quad q1c (input in LDS) | 12,525 | −18 % | |
| **H4** f16x2 accum scaled 1/32 (`chain_h4f16`) | 15,240 | −43 % | PSNR 45.11 dB, APPROX |
| *micro*: weights hoisted (floor) | 5,979 | +44 % | Stage 1 ≈ 1.4 ms |
| *micro*: no weight loads (4096 FMA kept) | 6,286 | | |
| *micro*: 1 of 4 weight loads | 9,839 | | |

Pass2/pass3 (stable power): pass2 4,457 → 4,719 (Winograd 128-thr) / 7,385
(64-thr); pass3 6,002 → 6,470 / 10,361.

## Files

- `gen_t18_winograd.py` — builds `t18_lite_std_winograd.bin` (int8 t18 + f32/f16/f16-scaled `U4` tables) and verifies the exact integer identity in Python.
- `lite_pass1_wino.hlsl` — exact Winograd pass1 (hardware-quad 4-lane, LDS U4 table, column-on-demand, `QuadReadLaneAt` Aᵀ transform), dispatch `15×270`, `numthreads(64,2,1)`.
- `lite_pass2_wino.hlsl`, `lite_pass3_wino.hlsl` — exact Winograd pass2/pass3 (`numthreads(32,4,1)`, dispatch `15×68`, tail-masked last row).
- `lite_pass1_wino_h4f16.hlsl` — H4 approximate f16x2-accumulator variant (PSNR 45.11 dB).
- `chain.template.json` — **final exact winner** (Winograd pass1 + Wave 1 p23).
- `chain_all3.template.json` — H3 all-three Winograd (exact).
- `chain_h4f16.template.json` — H4 approximate variant.
