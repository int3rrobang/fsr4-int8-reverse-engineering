# Vega / GCN5 (`gfx902` / `gfx900` / `gfx90c`) Target Shaders

Hardware-specific, **100% bit-exact** FSR 4.1.2 Lite shaders tuned for AMD GPUs
without native `v_dot4_i32_i8` (DP4A), such as Radeon Vega 8 (`gfx902`),
RX Vega 56/64 (`gfx900`), and Renoir/Cezanne (`gfx90c`).

Select this target with:

```powershell
python provider/scripts/build_412_lite_dll.py --target vega-opt --dll <4.1.2 Lite DLL> --ffx-sdk-root <SDK>
```

## Why this target is separate from generic `reimpl412_lite/`

| GPU class | Best target | Why |
|---|---|---|
| NVIDIA Turing+/Ada, AMD RDNA2/3/4, Intel Arc | `--target generic` (`reimpl412_lite/`) | Native hardware `dot4add_i8packed` is ~4× faster than FP32 FMA; keeps compact 27 KB `t18`. |
| AMD Vega / GCN5 / RDNA 1 (drop-in, original `t18`) | `--target vega-fix` (`reimpl412_lite/` + `FSR4_VEGA_DOT4_DYN`) | Works around the `amdxc64.dll` constant-`dot4` sign-extension bug while keeping the original 27 KB `t18`. |
| **AMD Vega / GCN5 (`gfx902` etc.) — fastest** | **`--target vega-opt` (`targets/vega_gfx9/`)** | Replaces software-emulated `dot4` (~7.8× FADD on Vega) with full-rate FP32 `v_mad_f32` (~4.0× FADD) against host-expanded FP32 weights in `t18` (**~2.0× full-frame speedup**, **0 mismatched bytes**, immune to the `dot4` bug). |

## Why FP32 matmul is 100% bit-exact for INT8

Every `int8 × int8` product is bounded by `|a × b| ≤ 128 × 128 = 16,384`, and every
dot-product partial sum in FSR 4.1.2 Lite is bounded by `144 × 16,384 = 2,359,296 < 2^24`.
All partial sums are exact integers in IEEE-754 `float32`, so `mad(a, w, acc)` reproduces
the integer `dot4add_i8packed` accumulator bit-for-bit across the entire `[-128, 127]` domain
(including all-`0x80` extreme inputs).

## Unified 294,912 B (`288 KiB`) `t18` initializer layout

| Byte range | Contents | Consumers |
|---|---|---|
| `[0, 27392)` | Original carved `t21_lite_std` / `t21_lite_up` verbatim | `pre_rev_411_vega.hlsl` (`0..1087`), `lite_postpass_vega.hlsl` int32 biases (`25344..27295`) |
| `[32768, 49152)` | Expanded FP32 `POST` weights (`DW` 32768, `PW1` 41984, `PW2` 44032, `CT2D` 46080) | `lite_postpass_vega.hlsl` |
| `[131072, 262144)` | Expanded FP32 `pass1..3` weights at `131072 + 4 * X` | `lite_pass{1,2,3}_vega.hlsl` |
| `[262144, 294912)` | Expanded FP32 `pass1..3` biases at `262144 + X` | `lite_pass{1,2,3}_vega.hlsl` |

## Measured Vega 8 (`gfx902`) standalone 1080p pass speedups (100% bit-exact)

- `PRE` (`pre_rev_411_vega.hlsl`): `11.74 → 5.50 ms` locked (**2.13×**) / `7.56 → 3.67 ms` boost (**2.06×**), 0 mismatches
- `Neural pass1..3` (`lite_pass{1,2,3}_vega.hlsl`): `22.22 → 14.19 ms` locked (**1.57×**) / `13.06 → 9.23 ms` boost (**1.42×**), 0 mismatches
- `POST` (`lite_postpass_vega.hlsl`): `30.71 → 11.39 ms` locked (**2.70×**) / `18.95 → 7.03 ms` boost (**2.70×**), 0 mismatches
- **Full 1080p frame total:** `64.70 → 31.11 ms` locked (**2.08×**) / `39.59 → 19.95 ms` boost (**1.98×**)
