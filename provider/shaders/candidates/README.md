# Candidate kernels

## What this is

This folder holds the auto-exposure (AE) kernels that were written while the
FSR 4.1.1 chain was being reverse-engineered. Only one of them is used. The
other is kept for history. The neural and epilogue kernels for 4.1.1 live in
`../reimpl411/` (parameterized by `FULL_K=1|2|4` for all three classes), not here.

Terms used below:

- **Oracle**: a trusted reference output that a kernel must match.
- **Provider**: the FSR DLL a game loads.

## Files

| Folder | File | Status | What it does | Needs private data or hardware? |
|---|---|---|---|---|
| `ae_411_ours/` | `ae_ours.hlsl` | Used. Proven. | Auto-exposure (SPD AE, pass 5091). Same body as the 4.1.1 SDK source, with a viewport bounds guard. Matches the oracle byte-for-byte in its DXIL instruction stream. | Needs your own FidelityFX-SDK headers to compile. The validation record is private. |
| `ae_411/` | `ae.hlsl` | Superseded. Approximation. | Earlier log-average-luminance stand-in. It is not AMD's algorithm. | No |

`ae_411_ours/ae_ours.hlsl` is the kernel the 4.1.1 provider uses. The
`ae_411/` file is marked superseded at the top and should not be compiled for
a real build.

The validation record for `ae_ours.hlsl` is `docs/evidence411/411_ae_ours_reimpl.json`.

## Run it

```powershell
# Compile the proven AE kernel (run from candidates/ae_411_ours)
dxc ae_ours.hlsl -T cs_6_4 -E main -HV 2021 -O3 `
    -D FFX_GPU=1 -D FFX_HLSL=1 `
    -I <your FidelityFX-SDK>\Kits\FidelityFX\api\internal\gpu `
    -I <your FidelityFX-SDK>\Kits\FidelityFX\upscalers\fsr4\include\gpu `
    -Fo ae_ours.dxbc
```

The AE kernel uses `cs_6_4` and does not need `-enable-16bit-types`.

## Limits

- `ae_411/` is not a reproduction of AMD's kernel. Do not use it for
  byte-exact work.
- `ae_ours.hlsl` needs the FidelityFX-SDK include tree to compile. Nothing in
  this repo provides it.
