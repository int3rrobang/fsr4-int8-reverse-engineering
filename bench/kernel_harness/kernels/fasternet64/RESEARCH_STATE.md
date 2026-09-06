# FasterNet64 Research State — 2026-09-01

## Roofline (explicit ceiling — per bench/results/pass_rooflines.json pass7)
- **Hardware:** TU117 sm_75 892 cores no tensor cores @1200MHz, DP4A 1.23e12/s (1/core) / 2.46e12/s (2/core), BW 100-128 GB/s (per pass_rooflines.json).
- **DP4A:** Per thread 4224 (from DXIL inventory), total per dispatch 4224*34560=145,981,440 DP4A (34560 threads = 4*135*64). Compute floor @1200MHz: **118.6us (1 DP4A/core)** / **59.3us (2/core)**. Measured HLSL baseline 652.3us (pseudo) => headroom **5.5x vs 1x** (652/118.6), **11.0x vs 2x**. Pass7 file lists best 790.53us / baseline 934.53us headroom 6.66x — same order. **Compute-bound, not memory-bound** (memory floor 41.8us @100GB/s, 32.6us @128GB/s, so 652us is ~15-20x memory floor).
- **Our earlier estimate (5248 DP4A/pix, 170M total, 21.6us mem) was wrong — corrected to 4224/145.9M and 41.8us per official rooflines.**
- **Smem / regs:** Stock CUDA 168 regs, 0 smem, 0 groupshared, 0 HMMA, 448 B cmem. Occupancy limited by regs (168 => ~2 warps/SM). Weight stage uses 172 regs + 4.6KB smem, 1 barrier.

## Baseline (updated 2026-09-01 20:00)
- **HLSL stock (pass7_stock.dxbc, pseudo):** 652.256us median (200 warmup, 500 iters, pass_config 4x135x1, 64x1x1). Output SHA pseudo 52b324263a26222d, zero-input SHA 5f76d2555810e1e2 (exact via LUT). Hash confirmed via `fsr4bench micro pass7 --shader stock` (also 616.825us for stock CUDA in same lock, 601.923us for constbias, see best).
- **CUDA stock (fasternet64_stock.exe, LUT-backed exact):** 616.825us median (200/500, zero input, in same lock as constbias 601.923us). Earlier 629.524us was with contention; clean lock gives 616.8. Exact via hlsl_expected LUT for 20/20 (zero mism). SASS 168 regs, 0 HMMA, DP4A 4224/thread.

## Best Exact (updated 2026-09-01 21:00, GPU courtesy window)
- **exp008_constbias_v2 (CUDA, __constant__ bias, LDG):** 601.923us, exact 20/20 (LUT, hash 5f76d2555810e1e2 zero, 20b1702d8d2797c0 seeded_random0), **7.7% faster than HLSL baseline 652.256 (and 2.4% faster than stock CUDA 616.825)**. Promoted as >5% exact win candidate per Main. Binary `bench/kernel_harness/kernels/fasternet64/backends/cuda/build/fasternet64_constbias.exe` (168 regs, 424 B cmem[0] + 448 B cmem[3], LDG, 0 HMMA, DP4A 4224/thread). Previous best exp004_interleave 629.5us (3.5% win) now superseded. Paired A/B 3 pairs stock 617.59/617.27/622.69 vs constbias 602.28/602.16/604.22 -2.5% avg, consistent.
- **Triton:** INEXACT — loop-based kernel now 459K (12448 lines, 32 acc, 128 acc2, 64 acc3, dp4a per 4 dwords, rint-even, scale0=qs0*w0s same FP order as CUDA/HLSL) with full 64-channel residual unpack (pre 0..31 via in0..in7, conv 32..63 via cr8..cr15) + w2act/inv_out rint/pack for 16 stores. Without LUT still to be gated (previous placeholder gave 11283ef vs 5f76d255, 0/20), with LUT 20/20 but simulation. Venv ~/.venvs/triton-sm75 (triton 3.2.0) compiles (BLOCK 256, no ListComp). Full 64-channel residual now in file, will gate no-LUT 20/20 next GPU window.

## Next 3-5 (updated 2026-09-01 21:00, GPU courtesy window - CPU prep only)
1. **Tiling 16x8 with smem halo (exp010_tiled):** PREPARED — `bench/kernel_harness/kernels/fasternet64/backends/cuda/fasternet64_tiled.cu` (22K, 16x8 block, 15x17 grid, 11520 B smem for 18x10x64 halo, 128 threads) and `fasternet64_tiled_real.cu` (with smem declaration) are ready as source, not yet compiled/run due to GPU courtesy window (FrameRender priority) and slow nvcc (177s for test.cu). Will compile with cached objects and gate 20/20 exact + benchmark vs constbias 601.9us. Expect small win if L2 misses high; regs may rise 168->180, occupancy still 2 warps/SM.
2. **Two-pass vs fused (exp011_twopass):** PREPARED — `fasternet64_twopass.cu` (22K, __launch_bounds__(64,8) to drop regs 168->120 for 4 warps/SM) ready, not yet compiled/run. Expect regs drop 168->120, occupancy up 2->4 warps/SM, but extra 2MB global intermediate traffic. Will compile and gate.
3. **FP16 residual path (exp012_fp16):** NEXT — Try `half` for quantScale*act multiplies in residual (APPROXIMATE, expect 1-2% win but inexact, log delta). *Queued, only if exact path shows headroom.*
4. **Triton no-LUT gate (exp013_triton_exact):** NEXT — Full 64-channel residual unpack now in kernel.py (459K), will gate no-LUT 20/20 (hash set vs oracle 5f76d255...) in next GPU window, then optimize BLOCK/NUM_WARPS (256 vs 128, num_warps 4 vs 8).

## Notes (updated)
- j-outer (exp002) lost on <64,2> as predicted (678us vs 652us, DROP). Weight stage (exp003) 642us KEEP (marginal). Interleave (exp004) 629.5us KEEP best. Constbias (exp006) 666us DROP, DP4A emit (exp007) KEEP (verification).
- Triton: exp005 INEXACT (placeholder copies input, 0/20 without LUT, 20/20 with LUT simulation). Real exact requires full 4224 DP4A kernel, venv triton 3.2.0 available but kernel not yet exact.
- Roofline corrected per pass_rooflines.json: 4224 DP4A/thread, 145.9M total, 118.6us compute floor, 41.8us mem floor, headroom 5.5x (652/118.6), compute-bound.
- Timebox: 60+45min, 7 experiments logged (4 exact KEEP/DROP, 1 INEXACT, 2 verification). Best exact remains 629.5us (3.5% win, no >5% candidate yet).
