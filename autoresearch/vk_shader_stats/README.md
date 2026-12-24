# `vk_shader_stats` — live Vulkan driver shader stats

Self-contained compute shader statistics dumper using `VK_KHR_pipeline_executable_properties`.
Zero Vulkan SDK required at build or runtime: it dynamically loads `vulkan-1.dll` (Windows) or
`libvulkan.so.1` (Linux), reflects descriptor bindings directly from the SPIR-V binary, creates a
compute pipeline on the live GPU driver, and prints JSON with the driver-reported statistics
(VGPR/SGPR, scratch/local-memory spills, LDS/shared memory, binary size, subgroup size) plus
optional internal representations (ISA).

## Build

```bash
cmake -S autoresearch/vk_shader_stats -B autoresearch/vk_shader_stats/build -A x64
cmake --build autoresearch/vk_shader_stats/build --config Release
```

`python autoresearch/bootstrap.py --install` installs `vk_shader_stats.exe` into
`.tools/fsr4-tools/` from the release bundle (or builds it from source when CMake is available).

## Usage

```bash
python autoresearch/vk_shader_stats/profile_hlsl.py provider/shaders/reimpl412_lite/lite_pass1.hlsl \
  -E fsr4_model_v07_fp8_no_scale_pass1 -T cs_6_6 -D LITE_K=1 [--enable-16bit-types] [--dump-ir out_dir]
```

The helper compiles HLSL to SPIR-V via `dxc -spirv` (register shifts: u=0, t=32, b=64, s=96),
runs `vk_shader_stats --spv <file> --entry <entry>`, and prints the JSON.

## Sanity notes (measured on AMD Radeon Vega 8, gfx902, driver 26.1.1)

- `vk_shader_stats` reports exactly what the live driver's compiled ISA metadata says
  (`NumVgprs`, `NumSgprs`, `ScratchSize`, `LDSByteSize`); e.g. `lite_pass1` (`LITE_K=1`):
  132 VGPR / 82 SGPR / 2048 B LDS / 0 scratch / 64 hardware subgroup size.
- Shared memory and spills match RGA DX12 (`rga -s dx12 -c gfx902`) exactly
  (2048 B LDS for `lite_pass1`, 0 for `lite_pass2`/`lite_pass3`, 0 spills everywhere).
- Register counts and ISA size differ from RGA DX12 because the live Vulkan driver compiles
  SPIR-V with its own compiler, while RGA DX12 uses `amdxc64.dll` on DXIL
  (`lite_pass1`: 132 VGPR / 13.0k instructions vs 43 VGPR / 7.6k instructions). Both lower the
  same 960 `OpSDot`/`dot4add` operations differently on GFX9 (no native DP4A). Use
  `vk_shader_stats` as a live-driver proxy for all vendors; use RGA DX12 for exact
  `amdxc64.dll` numbers.
- AMD Windows quirk: `VkPipelineExecutablePropertiesKHR.subgroupSize` mirrors the workgroup
  thread count (64 for a 64-thread group, 128 for a 128-thread group) rather than the hardware
  wave size. The JSON therefore also reports `device_subgroup_size` from
  `VkPhysicalDeviceSubgroupProperties` (64 on Vega).
- HLSL `Texture2D<half3>` / sub-32-bit sampled textures are rejected by DXC's SPIR-V backend
  (`The sampled type for textures cannot be a floating point type smaller than 32-bits...`), so
  `lite_postpass.hlsl` and `pre_rev_411.hlsl` cannot be profiled through this path. The neural
  passes (`lite_pass1/2/3`) and simple compute shaders work.
