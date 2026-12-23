# Vega 8 (`gfx902`) `dot4AddPacked` Fix & Packed-FP16 Experiment

## Background

On AMD Vega (`gfx900`/`gfx902`/`gfx904`/`gfx90c`) and RDNA 1 (`gfx1010`), GPUs
lack native `v_dot4_i32_i8`, so Windows `amdxc64.dll` lowers
`dx.op.dot4AddPacked.i32` (opcode 163) to four `v_mul_i32_i24_sdwa` byte
products. When either packed operand is a compile-time immediate (e.g., baked
from a `static const` weight array), `amdxc64.dll` zero-extends the immediate
bytes (`0x80 -> +128`) instead of sign-extending (`-128`), causing `exp()`
overflow in POST → `NaN` → black screen (~99.5–100% black pixels on Vega 8).

Two compile-time build modes are provided in `provider/shaders/vega_dot4_fix.hlsli`
and wired across all 66 `dot4` shaders (all 6 lanes: Quality 1080/2160/4320 and
Ultra Performance 1080/2160/4320 + colour POST variants) in
`provider/scripts/build_411_dll.py`:

1. **`--vega-fix` (`-DFSR4_VEGA_DOT4_DYN=1`)**: XORs packed operands with
   `gid.x >> 31u` (always `0` at runtime since D3D12 max dispatch per dimension
   is `65535`). Forces the dynamic `v_mul_i32_i24_sdwa sext(BYTE_k)` lowering
   while keeping uniform weights in SGPRs.
2. **`--vega-fp16` (`-DFSR4_VEGA_FP16_DOT4=1 -enable-16bit-types`)**: Replaces
   `dot4add_i8packed` with manual sign-extending unpack into `float16_t4`,
   packed FP16 multiplies (`v_pk_mul_f16`), and FP32 accumulation. Note that
   while every `int8` in `[-128, 127]` is exact in IEEE-754 binary16, binary16
   is only integer-exact up to `2048` (`2^11`); products in `(2048, 16384]`
   round to multiples of 2/4/8 (e.g., `127 * 127 = 16129 -> 16128`), making
   this path **approximate**.

## Measured Results on AMD Radeon Vega 8 (`gfx902`, Windows D3D12)

Tested via `oracle411` (`1280×720 → 1920×1080` Quality and `640×360 → 1920×1080`
Ultra Performance, R11G11B10F output) against both the unpatched clean-room
build and the PR #66 DXIL-patched official AMD 4.1.1 provider on the same Vega 8
iGPU. All 109 kernels + 27 colour variants passed `vega_dot4_dyn_dxil.py --verify`
(`unsafe=0`) in both modes.

### Correctness

| Lane / Frame | Stock unpatched | PR #66 patched official 4.1.1 | `--vega-fix` | `--vega-fp16` |
|---|---|---|---|---|
| Quality 1080p `f0` (`reset=1`) | `0f7752776a1bc383` (`nz=0.000`) | `0734e40956cde754` (`nz=0.626559`) | **`0734e40956cde754`** (**bit-exact**) | `c19615853aa3ceb8` (99.63% exact, **56.85 dB** PSNR, max \|Δ\| `0.172`) |
| Quality 1080p `f1` (`reset=0`) | `7b7596013798038b` (`nz=0.005`) | `f8710c55959e783e` (`nz=0.626554`) | **`f8710c55959e783e`** (**bit-exact**) | `bbb21fd8b4b340ad` (99.59% exact, **57.28 dB** PSNR, max \|Δ\| `0.234`) |
| UP 1080p `f0` (`640×360 → 1080p`) | `0f7752776a1bc383` (`nz=0.000`) | `a034deffdc6215ce` (`nz=0.626271`) | **`a034deffdc6215ce`** (**bit-exact**) | `eef3cd03bcfebd1e` (`nz=0.626186`, `badexp=0`) |

### Paired Steady-State Frame Time (Directional A/B/A/B, Unlocked iGPU Clocks)

12 frames per leg, steady-state median over warmed frames 2–11 (includes
identical 8 MB readback + FNV overhead in both legs; PSO compilation measured
separately):

| Mode | Cold `ffxCreateContext` | Warm PSO cache | Run 0 / Run 1 median | Overall median | Speed vs `--vega-fix` |
|---|---:|---:|---:|---:|---:|
| **`--vega-fix`** | **43.1 s** | 0.27 s | `92.5 ms` / `91.1 ms` | **91.8 ms** (~10.9 fps) | **1.00×** |
| **`--vega-fp16`** | 131.6 s | 0.29 s | `269.9 ms` / `269.6 ms` | **269.8 ms** (~3.7 fps) | **0.34× (2.94× slower)** |

### Why `--vega-fp16` Did Not Work Out (and Why It Is Kept In-Tree)

- `amdxc64.dll` lowers dynamic `dot4add_i8packed` (`--vega-fix`) directly into
  4× `v_mul_i32_i24_sdwa` with inline `sext(BYTE_k)`: byte extraction and sign
  extension happen **for free** inside the multiply modifier, with zero unpack
  instructions and low register pressure.
- Naive HLSL packed-FP16 emulation (`_fsr4_dot4_i8_via_f16`) has to perform 8
  shift pairs + 8 `i32→f16` conversions + 2× `v_pk_mul_f16` + 4× `f16→f32`
  conversions + 3× `fadd` + `f32→i32` + `iadd` (~26 VALU ops per dot4) and
  inflates unrolled DXBC size ~2.4× (`reimpl_pass9`: 400 KB → 980 KB), causing
  heavy VGPR pressure/spilling and ~3× slower cold PSO compilation.
- **Recommendation:** Use **`--vega-fix`** for Vega / RDNA 1 builds (bit-exact,
  2.94× faster). **`--vega-fp16`** is intentionally retained in-tree as an
  experimental hook for future autoresearch / kernel-search experiments (e.g.,
  pre-unpacked FP16 weight tables or direct FP16-domain passes where the unpack
  overhead is amortized across tiles rather than paid per-dot4).
