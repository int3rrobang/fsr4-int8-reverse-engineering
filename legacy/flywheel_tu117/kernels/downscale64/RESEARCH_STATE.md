# downscale64 — Research State (FusedConv2D_k2s2b 32->64)

**Roofline (TU117 sm_75 892 cores, 1200MHz, 1 DP4A/core =1.23e12, 2/core=2.46e12, BW 100-128GB/s):**
- DP4A per thread 2048, total 70778880 (240*135*64*32*4/64? Actually 2048 per thread)
- Compute floor @1200MHz: 57.5us (1 DP4A/core), 28.8us (2/core)
- Memory floor: (4147200+2073600+8192+128) ~6.23 MB /100GB/s=62.5us, /128GB/s=48.8us
- Previous best in-pipeline (pass_rooflines.json) 311.264us, headroom 5.41x vs 1/core, 10.8x vs 2/core, memory not bound

## Baseline (Fresh Compute vs Oracle) — NOW EXACT 20/20 (prior unlocked timing: vectorized 274.93us → __ldg 215.858us)

- **Backend (exp008):** CUDA sm_75 dp4a_i8x4 via __dp4a, -O3, vectorized 2x uint4 loads for vs (8->2) and w (8->2 per f) *plus __ldg RO cache* for vs01/vs45 and w01/w45 via __ldg((uint4*)ptr), prod=w*in 0x387F466E, prodInv left-assoc 0x3B0E0EDB, inv0 0x4250A9E9/inv1 0x420E7620, rint even, pack_clamp_s8
- **Mechanism (exp008):** Same FP distributed prodInv as exp006/007, plus 128-bit LDs via __ldg (ld.global.nc.v4.u32) for vs and w via RO/texture cache, DP4A same 2048/thread, keeps exactness (RN per FMUL)
- **Exactness (fresh):** EXACT 20/20 — all fixtures 0 mism vs HLSL oracle (single gpu_lock hold for all 20). Zero 84c40d32, ones acae70..., sequential da2ca0..., seeded_random 0 9c662d5a..., etc.
- **GPU us (prior unlocked timing, exp008; provisional):** CUDA **215.858us** median (warmup 200 / iter 500) vs HLSL 329.728us (same hold) = **113.87us win (34.5%)**, vs prior vectorized 274.93us = **59.07us win (21.5%)**, vs in-pipeline best 311.264us = **95.4us win (30.6%)**. Headroom vs compute floor 57.5us = **3.75x (1core), 7.5x vs 28.8us (2core)**. Vs memory floor 48-62us still not bound. Historical best under prior unlocked timing.
- **Hash (zero):** 84c40d324a394836 (same across all exact variants)
- **Binary (exp008):** 558592 B sha16 0e737fecefb4d8f2 (vectorized+__ldg) — also 686080 variant with -lineinfo; both exact, 558K is current cached downscale64_stock.exe

## Best Exact (historical exactness record; calibrated timing below)

- **Prior exactness record (exp008, unlocked timing; provisional for performance) — 20/20 exact, 215.858us.** Prior vectorized 274.93us (exp007) superseded in that historical run. Triton remains CUDA-fallback exact (20/20 via downscale64.exe alias, 25s for 1 case); real JIT with same prodInv+__ldg is Next-4 but not blocking.
- **Previous INEXACT (exp001) 4/20 and prodInv baseline 301us now history. SRV alias (exp009) is DROP — proven SRV handle (t2 props 11, ld.global.nc.v4) but timing 313.344us vs stock 309.28us (+1.3% slower), no win, so original u1-only path preserved.**
- **Next headroom (prior unlocked timing):** 215.858us vs 57.5us floor = **3.75x (1core), 7.5x vs 28.8us (2core)**. Vs memory floor 48-62us still not bound (3-4x). Next-3..5 can aim for another 5-10% via prefetch/shared/occupancy, but HLSL RO-cache is now proven not the bottleneck (DROP).
## Calibrated exp007 vs exp008 paired resolution (exp010)

- **Classification: KEEP — select exp008 vectorized+`__ldg`; exp007 vectorized/no-`__ldg` is slower.** This is timing/model selection only; no visual or output-quality claim.
- **Artifacts:** exp007 temporary rebuild `~\AppData\Local\Temp\downscale64_exp007.exe` (669184 B, SHA-256 `d203b57aba13dc23e7ff8e9f074968e3b38c3385f0d3b4eb17658f2b70bafab1`); exp008 prebuilt `~\AppData\Local\Temp\downscale64_exp008.exe` (347136 B, SHA-256 `389c5b92ce5d42796dc93cef02fec550f74176816a78b08058b35241b52a497c`). Raw JSON: `~\AppData\Local\Temp\downscale64_exp010_lock_5plus3_raw.json`.
- **Protocol:** eight paired blocks (`5+3`), one held `bench/.gpu-benchmark.lock` plus global TU117Bench lock; each executable warmup 200 / iterations 500, 3 s cooldown, alternating order (odd exp007→exp008, even exp008→exp007).
- **Raw alternating medians (µs):** pair 1 exp007→exp008 `316.080 / 282.952`; pair 2 exp008→exp007 `281.252 / 317.052`; pair 3 exp007→exp008 `317.620 / 281.244`; pair 4 exp008→exp007 `280.474 / 317.070`; pair 5 exp007→exp008 `315.764 / 282.128`; pair 6 exp008→exp007 `281.133 / 317.407`; pair 7 exp007→exp008 `317.192 / 281.190`; pair 8 exp008→exp007 `282.932 / 314.139`.
- **Raw medians by binary (pair order):** exp007 `[316.080,317.052,317.620,317.070,315.764,317.407,317.192,314.139]`; exp008 `[282.952,281.252,281.244,280.474,282.128,281.133,281.190,282.932]`.
- **Median comparison:** exp007 `317.061 µs` (mean `316.5405`, min/max `314.139/317.620`, range `3.481`, stdev `1.163`); exp008 `281.248 µs` (mean `281.6631`, min/max `280.474/282.952`, range `2.478`, stdev `0.906`). exp008 is `35.813 µs` / `11.321%` faster by median; paired speedup mean `11.016%`.
- **Telemetry before→after each block (`graphics/SM MHz, °C, W`):** 1 `1200/1200,52,4.49`→`1200/1200,51,4.19`; 2 `1200/1200,51,4.48`→`1200/1200,51,4.48`; 3 `1200/1200,51,4.48`→`1200/1200,51,4.31`; 4 `1200/1200,51,4.31`→`1200/1200,51,4.23`; 5 `1200/1200,51,4.80`→`1200/1200,51,4.41`; 6 `1200/1200,51,4.72`→`1200/1200,51,4.35`; 7 `1200/1200,51,4.56`→`1200/1200,52,4.45`; 8 `1200/1200,52,4.50`→`1200/1200,52,4.28`.
- **Calibration:** all 16 telemetry samples stayed at graphics=SM `1200 MHz`; temperature `51–52 °C` (range 1 °C), power `4.19–4.80 W` (range 0.61 W), no material thermal/power change; calibrated.
- Correctness was intentionally not rerun for this timing probe. Existing 20/20 exactness for known binaries is not restated as new validation.

## Next 3-5 (One hypothesis at a time, ledger discipline: class exact/INEXACT/APPROXIMATE + outcome KEEP/DROP)

1. ~~**SRV alias RO-cache (t2) — DROP**~~ — Proven SRV handle (t2 props 11, ld.global.nc.v4 for input) but timing 313.344us vs stock 309.28us (+1.3% slower, 200/500), no win. Original u1-only path preserved. **DROP** (exp009).
2. **Unrolled f-loop with weight prefetch + ILP (Next)** — Pre-load next f's weights while computing current, hide latency, keep exact prodInv. Expect 3-7% (274→215 already hides some, but still 3.75x headroom).
3. **Shared memory for weights (8192 B) broadcast vs constant** — 8192 B fits shared, broadcast to warps, expect 1-3% if L1 is bottleneck (but RO-cache DROP suggests not).
4. **Real Triton JIT (not CUDA fallback) with same DP4A and libdevice.rint and prodInv left-assoc** — Implement downscale64_triton_kernel with true DP4A 8x, half bias, rint even, prodInv distributed, measure via TRITON_PYTHON, expect ~300us, log exactness 20/20 (currently CUDA fallback 20/20, 25s for 1 case).
5. **Occupancy tuning (BLOCK, num_warps, stages) + loop unroll** — Try BLOCK=64 vs 256, num_warps 4 vs 8, etc., keep exact. Current best is 64 threads/block, 4*135 dispatch, no shared, 80 regs.

## Notes

- **FP association resolved:** HLSL fast contracts `(acc*prod + bias)*inv` -> `acc*prodInv + bias*inv` with `prodInv = f32(f32(w*in)*inv)` left-assoc. Separate FMULs give -90.500007 (off by 1), distributed left gives -90.5 exact (even tie to -90). This is the 2-ULP prod difference on tie-boundary classic fused-vs-separate artifact. CONTRACT.md UNKNOWN for tie/prod now resolved to this distributed form; update CONTRACT.
- **DXBC evidence:** pass6_stock.dxbc disasm shows fmul fast 0x3F0FE8CDC..., fadd fast bias, fmul fast 0x404A153D/0x4041CEC, Round_ne. With fast, LLVM fuses to mad: acc*prod*inv + bias*inv. Proven by brute-force over 6 permutations of w*in*inv (prodInv) — only left-assoc (w*in)*inv = 0x3B0E0EDB gives -90.5, right-assoc gives 0x3B0E0EDC -> -90.500015 -> -91.
- **Ledger:** exp006 KEEP exact, exp002-004 DROP INEXACT (logged with class+max_delta), exp005 UNSURE pending.
- **Triton:** Still copy fast-path; next is real JIT with same prodInv.
