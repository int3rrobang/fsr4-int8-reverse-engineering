# 4.1.1 FFX-compatible provider DLL — integration plan

> **Historical plan (written 2026-09-06).** This records how the provider was
> brought up phase by phase (P1-P4). The coverage table below predates the fully
> homegrown chain, where all 27 dispatches plus autoexposure are our own kernels.
> Paths under `bench/results/` and `bench/inputs/` point at the author's private
> working tree and do not exist in this repo. For the current build and status,
> read [`bench/provider411/README.md`](../bench/provider411/README.md).

Status: P4 DONE (2026-09-06) - working FFX-compatible DLL built and verified on
the GTX 1650 (`bench/results/411_p4_dll.json`). P3 chain green
(`bench/results/411_chain_validation.json`); P2 selftest still PASSED.
Machine-readable pass table: `bench/inputs/411_quality_p4/provider_manifest.json`
(regenerate with `python bench/tools/build_411_provider_manifest.py`).

P4 result: `bench/provider411/build/Release/amd_fidelityfx_upscaler_dx12.dll`
(699392 B) exports `ffxConfigure(1)/ffxCreateContext(2)/ffxDestroyContext(3)/
ffxDispatch(4)/ffxQuery(5)` with FFX API signatures, wired to the measured
Quality-contract chain (`Provider::RecordFrameDispatch`: PRE -> PASS_1..25
numeric -> POST, ring-3 frame heaps, internal history/recurrent zeroed on
first frame/reset, CBVs from embedded measured exports). Verified:
`ffx411_smoke` (ordinals + version/ratio/refusal paths) PASS,
`ffx411_dispatch_test` (create/fail-closed-dispatch/full-frame-dispatch/
destroy on caller resources, no device removal) PASS. Fail-closed outside the
measured 1280x720->1920x1080 contract. Known limits: zeroed (not captured)
history bootstrap, AE/sharpen/reactive refused. P4.1 (2026-09-06,
`bench/results/411_p41_live_consts.json`): per-frame jitter/mv-scale/MVJC/
reset/preExposure now patched from the dispatch descriptor into ring-tripled
CBVs (embedded blobs had the captured frame's jitter baked into every live
frame - the white-blowout mechanism); reproj UAV/SRV invariant restored across
frames; first-dispatch diagnostics + device-removed poll via message callback.
P4.2 (2026-09-06): first-dispatch line reports actual D3D12 geometry (caught
the depth lie). P4.3: DLL-side file log `%TEMP%\fsr411_dispatch.log`
(independent of host callback). P4.4: reactive/transparency/sharpening
accept-and-ignore (the gate refused 3296/3296 live dispatches = stale output);
AUTO_EXPOSURE without provider AE -> ones fallback. P4.5: adaptive depth SRV
views (live depth is R32G8X24 declared as R32_FLOAT; fixed R32 view removed the
device -> crash) + real-format gate on all caller bindings. P4.6
(`bench/results/411_p46_ae.json`): approximate log-average AE kernel, gated
behind the AUTO_EXPOSURE dispatch flag, ahead of PRE with UAV/SRV invariants;
3-point validation incl. numpy cross-check. Depth-flip pass evaluated and
REJECTED (convention inherited from capture). 6-12 still BLOCKED_HUMAN.

P3 result: `fsr411_chain` (PRE 5093 -> PASS_1..PASS_25 numeric order -> POST 5132)
is live-identical to the harness/AMD containers end to end: PRE u11/u3 0-mismatch,
POST-input u11 (after PASS_25) 0/20880256 vs the captured POST input
(sha `1620fe53…`), POST u1/u2/u6 residuals (14320/793/72642) digit-identical to the
harness's own POST replay (oracle rematerialization noise, not a provider bug).
Bugs fixed along the way: immediate-list lifecycle (immOpen_ + COMMON-state
tracking), PRE root 26176 4-param -> harness-verbatim 3-param v1.1 DATA_STATIC
(b0 unbound), adapter nullptr-default (Vega iGPU) -> explicit GTX 1650 pick,
middle dispatch manifest-table-order -> numeric frame order (RecordOneMiddlePass).

**P2 artifacts:** `bench/provider411/provider.{h,cpp}` (five measured roots,
scratch/t18/CBV resources, PSO cache, manifest-driven dispatch loop with
fail-closed gate), `bench/provider411/pass_table.h` +
`bench/tools/gen_411_pass_table.py`, `bench/provider411/shader_blobs.{h,cpp}` +
`bench/tools/gen_411_shader_blobs.py` (28 DXBC blobs embedded: our EXACT_411
kernels + AMD containers), `bench/provider411/selftest.cpp`,
`bench/provider411/exports.cpp` (P4 placeholder DLL exports),
`bench/provider411/CMakeLists.txt`. P3 next: typed PRE/POST texture views +
frame chain validation from captured fixtures.

## Goal

Compile the campaign's reimplementation effort into an FFX-compatible provider DLL:
same five exported APIs (same ordinals) as `amd_fidelityfx_upscaler_dx12.dll`,
driving the measured 4.1.1 INT8 pass graph on TU117. Research artifact for this
workspace only — AMD's extracted containers remain AMD IP and are not for
redistribution; the fail-closed classification must survive into the DLL.

## Current coverage (provider manifest, Quality 960x540 transaction)

| class | count | passes |
|---|---:|---|
| EXACT_411 (our kernels) | 8 | epilogues PASS_1/3/5/7/9/11, neural logical 1 (5096), logical 2 (5099) |
| EXACT_411_REPLAY (AMD containers, 0-mism replayed) | 5 | PRE 5093, neural logical 3/4/5, POST 5132 |
| UNVALIDATED_411 | 15 | AE 5091, epilogues pass6..12_post, neural logical 6..12 (captures 5112-5128 absent) |

## Strategy: 4.0.2 MIT-licensed host + measured 4.1.1 deltas

The 4.0.2 SDK source already builds a complete provider
(`Build-FSR4Int8Provider.ps1`, 47.6 MB DLL, all 1,520 containers). The 4.1.1
deltas measured in this campaign are host-side portable:

1. **Shader set.** 4.1.1 ships 1,028 containers; entry names are preserved
   (`fsr4_model_v07_fp8_no_scale_passN`), so the 4.0.2 host-side selector
   (`internal/shader_selector.cpp`, `fsr4_permutations.h`) carries over with a
   new table. Two sources feed the table:
   - our EXACT_411 HLSL kernels (compiled at build time via dxc, `cs_6_6`);
   - AMD containers extracted from the AMD-signed 4.1.1 DLL
     (`analysis/extracted/4.1.1-official/`, hash-pinned in the manifest),
     embedded as blobs (same mechanism as the 4.0.2 initializers-as-TUs flow).
2. **Pass graph.** PASS_0..PASS_26 sequence with dispatches, roots and CBV
   slots exactly as in the manifest (measured, PIX Global-ID referenced).
3. **Root signatures.** All five are implemented in the harness
   (`bench/src/benchmark.cpp` m411: pre 26176 / epi 26033 / compute 26039 /
   nocbv 26044 / post 26065) — port those definitions verbatim.
4. **Resources.** Scratch arena 20,880,256 B (planes at 0 / 8,342,464, row
   stride 15,392), t18 initializer buffer 131,072 B composed at runtime
   (per-pass bias offsets measured: pass1 3456/4096/4736, pass2 7168/7808/8448),
   typed textures per the POST contract (t3 R11G11B10F 1280x720, t9 RGBA16F
   1920x1080, t17 R32F, u1/u2/u6 UAVs), 272 B CsTensorSizes CBV.
5. **Semantics references for the unvalidated passes.** 4.0.2 ML2Code HLSL
   source (`ml2code_runtime/operators/int8_NHWC/...`, ConvNextBlock.hlsli —
   already decoded logical passes 1-2 byte-exact) plus the 4.1.0 RE static
   analysis (`downloads/re-fsr410/`: architecture encoder/body/decoder
   7-16-32-64-128 pyramid, 78-tensor map, blob-format) map logical passes 6..12
   onto the deeper scales (dispatch geometry already known: [4,135,1], [8,270,1],
   [15,540,1]).

## Phases

- **P1 shader table** — generate `pass_table` (C header) from the manifest:
  per pass, {container blob symbol | our kernel DXBC}, root id, dispatch
  formula, CBV/tensor slot. Build script compiles our HLSL with dxc and
  bin2c's the AMD containers.
- **P2 host port** — provider init + context creation + resource creation +
  manifest-driven dispatch loop with the measured barrier placement
  (UAV barrier after PRE/each neural pass where PIX shows CL26019 barriers;
  POST chain has zero internal barriers).
- **P3 chain validation** — run the full frame in the harness from captured PRE
  inputs; compare scratch after every captured event (5093..5109) and POST
  outputs vs 5132 dumps. Uncaptured logical 6..12: per goal, validate by
  chaining against the next frame's PRE (needs a second frame capture —
  BLOCKED_HUMAN until supplied). Chain mismatch localizes to the first
  unvalidated pass, which then gets the pass1/pass2 decode pipeline.
- **P4 exports + fail-closed** — five exported APIs at published ordinals,
  `GetId` versioning, capability checks, and a hard fail-closed path: any pass
  whose classification is not EXACT_411/EXACT_411_REPLAY must refuse
  activation unless the research opt-in is set (mirrors the native-411
  provider policy).

## Known gaps / risks

- AE 5091 now has a recovered official container (`ebd1c205…`, 14,952 B),
  byte-identical to the generated SDK SPD AE shader. Standalone captured replay
  produces exact exposure/atomic outputs, with one intermediate-mip byte
  differing by 7 float32 ULPs (stable over three repeats). Full-pass exactness
  remains unproven; the provider still uses its approximate AE when requested.
  See `bench/results/411_ae_replay_summary.json` and master §28.7.
- Logical passes 6..12 semantics undecoded (containers available; no capture
  oracle). Geometry + ReBind structure suggest the same ConvNextBlock family
  at smaller scales plus the pass-12 tail.
- Dispatch-time values (tensorSizes CBV) are derived from render resolution —
  the manifest pins the Quality-960x540 instance; other presets/resolutions
  need the same transaction capture or selector-source derivation.
  P4.8 (2026-09-07, `bench/results/411_p48_multires.json`): the PRE/POST
  resolution header fields are now derived per dispatch (decoded from
  cbv1.bin); the tensor working class (960x540) and middle dispatches stay
  fixed. Balanced 1129x635 executes; Performance/UltraPerformance share the
  path but are not yet executed.
- t18 runtime composition: which host writes which t18 slice per frame is only
  partially observed (initializer copies retained in the corpus).
