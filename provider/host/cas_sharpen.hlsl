// Post-POST RCAS sharpen pass (stock FSR4 FFX_FSR4_RCAS_PASS, linear/no-AE
// variant). Thin wrapper over the public FidelityFX SDK source:
//
//   FidelityFX-SDK_WithFSR4_int8/Kits/FidelityFX/upscalers/fsr4/internal/shaders/rcas.hlsl
//   + include/gpu/fsr1/ffx_fsr1.h  (FsrRcasCon / FsrRcasF - Contrast Adaptive
//     Sharpening, PUBLIC algorithm, no reverse engineering)
//
// Compile (stock ffx_sc flags, from the repo root):
//
//   analysis/tools/dxc/bin/x64/dxc.exe bench/provider411/cas_sharpen.hlsl
//     -T cs_6_4 -E fsr_rcas_pass -O3 -HV 2021 -enable-16bit-types -no-warnings
//     -DFFX_MLSR_COLORSPACE=0 -DFFX_MLSR_AUTOEXPOSURE_ENABLED=0
//     -I FidelityFX-SDK_WithFSR4_int8/Kits/FidelityFX/api/internal/gpu
//     -I FidelityFX-SDK_WithFSR4_int8/Kits/FidelityFX/upscalers/fsr4/include/gpu
//     -I FidelityFX-SDK_WithFSR4_int8/Kits/FidelityFX/upscalers/fsr4/internal/shaders
//     -Fo bench/provider411/cas.dxbc
//
// or: python bench/tools/gen_411_cas_blob.py  (compiles + emits cas_blob.inc)
//
// Provenance: the emitted DXIL is instruction-identical to the stock 4.1.1
// official container analysis/extracted/4.1.1-official/
// 0006_000daa40_90c65c653fea05f3.dxbc
// (sha256 90c65c653fea05f328680deeb5196c9318bf8fdfe038ccaaeb8e171233d313a8,
//  LINEAR no-AE: cbRCAS b0 / r_input_exposure t6 / r_rcas_input t18 /
//  rw_rcas_output u11). Entry renamed to fsr_rcas_pass for parity; execution
// is unaffected by the entry name. See bench/results/cas_validation.json.

// Rename the entry point to the stock name before pulling in the SDK source.
#define main fsr_rcas_pass
#include "rcas.hlsl"
