# Reimplemented FSR 4.1.1 kernels (EXACT_411)

Eleven HLSL compute kernels reimplemented from the AMD FSR 4.1.1 provider and
validated **byte-exact** against AMD's own containers: identical output SHA
over the full 20.9 MB scratch arena on the same pre-state (two-leg replay:
our kernel ≡ AMD container; residuals vs. historical dumps are the documented
rematerialization-family noise, identical on both legs).

## Provenance (read before reuse)

- Semantics reconstructed from the AMD 4.1.1 provider
  (`Kits/FidelityFX/signedbin/amd_fidelityfx_upscaler_dx12.dll`,
  SHA-256 `d0dcccc74a43c44ba435b7a369b456e0970d8a4464e4bd683119b374f2c9fb46`),
  which AMD distributes under MIT (see `LICENSE` and `NOTICE.md`: SDK 2.0.0
  accidental publication + current `docs/license.md` carve-out naming this
  exact file). Constants (weights/biases/scales) are AMD's MIT-distributed
  model data; the HLSL expression is our reimplementation.
- Operator topology follows the FSR 4.0.2 ML2Code sources (same MIT story).
- Per-kernel validation records: `docs/evidence411/` (oracle SHAs, mismatch
  counts, cross-leg hashes). Evidence binds the algorithms as validated; the
  only difference vs. the validated files is the license header above.
- `manifest_411_quality_p4.json` is the machine-readable dispatch table
  (28 passes, root signatures, dispatch geometry, oracle hashes). Kernel
  paths were translated to this directory on export; `container_file` hashes
  identify AMD containers and resolve only in the private tree.

## Contents

| File | Pass | Operator |
|---|---|---|
| `reimpl_pass1.hlsl` | PASS_2 (logical 1) | ConvNextBlock 16ch, mirrored planes, tail ×64 |
| `reimpl_pass2.hlsl` | PASS_4 (logical 2) | ConvNextBlock 16ch, swapped requant, tail ×32 |
| `reimpl_pass3.hlsl` | PASS_6 (logical 3) | DownscaleStridedConv2x2 16→32, /2, runtime t18 weights |
| `reimpl_pass4.hlsl` | PASS_8 (logical 4) | FasterNetBlock 32ch, 3-stage + residual |
| `reimpl_pass5.hlsl` | PASS_10 (logical 5) | FasterNetBlock 32ch, zero-mismatch oracle |
| `pass0_post.hlsl` … `pass5_post.hlsl` | PASS_1…11 (odd) | Epilogue/move kernels after logical passes 1–5 |

NOT shipped (deliberately): `pass6_post`–`pass12_post` (logical passes 6–12,
UNVALIDATED_411 — no capture oracle; the manifest still lists them as
fail-closed). No PRE/POST kernels either (AMD containers, replay-only).

## Building

All kernels are `cs_6_6`. Entry points: `main` for the six `passN_post`
epilogues, `reimpl_passN` for the five neural passes. Bindings mirror the
measured roots: scratch arena UAV `u11`, initializer SRV `t18`, tensor
constants CBV `b0` (see manifest `root` fields: epi = UAV12+CBV b0,
compute = UAV12+SRV19+CBV b0). Example:

```powershell
dxc reimpl_pass1.hlsl -T cs_6_6 -E reimpl_pass1 -HV 2021 -O3 -Fo reimpl_pass1.dxbc
dxc pass0_post.hlsl -T cs_6_6 -E main -HV 2021 -O3 -Fo pass0_post.dxbc
```

Running a kernel needs the matching pre-state (scratch + t18 + tensor slice),
which is game-capture-derived and stays local-only. The evidence files record
the exact geometry each kernel was validated at.
