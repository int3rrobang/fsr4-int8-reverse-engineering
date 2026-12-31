# Lab notebook

The project's raw lab notebook is two files. The coding agent that did most
of the work wrote them while working, as a chronological log of every
measurement, dead end and reversal. **It is not documentation.** Read it only
when you need to trace where a specific claim came from. For everything else,
start at the [repo README](../../README.md) and [`docs/README.md`](../README.md).

| File | Covers |
|---|---|
| `FSR4_TU117_MASTER.md` | §1-§29 in full (late August to early September 2026). Its §30-§33 are short summaries written for the first public release |
| `FSR4_TU117_MASTER_part2.md` | The original §30-§55 in full (2026-09-07 to 12-31), with its own numbering. This is the provider's later life: PRE/POST clean-room work, DRS, Ultra Performance, the in-game darkening bug, the colour-mode saga, the Vega 8 driver's `Dot4AddPacked` immediate bug, the 4.1.2 Lite port, and the trained OOD weight/eval campaigns |

Before you open it, a few things will trip you up:

- **The sections are not in numeric order.** The file runs §18 → §15.x → §16-17
  → more §15.x → §1-8 → more §15.x → §9-14 → §19-33. Some numbers appear twice
  (for example §15.60, §15.69 and §15.70). Use the map below, or search for
  `## <number>`.
- **Later entries correct earlier ones.** When two entries disagree, trust the
  later date in the heading.
- **Part 2's §52.6-§52.9 come after §53 in the file.** They were appended to
  §52 after §53 had been written. §54-§55 (late 2026) follow §52.9 at the end.
- **Most paths point at the author's private working tree.** That covers
  `bench/results/…`, `bench/inputs/…`, `cp_captures/…` and `D:/…`; `<home>`,
  `<game-dir>`, `<work>` and `<checkout>` stand in for personal paths. Those
  files are not in this repo; the evidence that is public lives in
  [`docs/evidence411/`](../evidence411/).

## Map of part 1 (`FSR4_TU117_MASTER.md`)

| Topic | Sections | What you'll find |
|---|---|---|
| Starting point (FSR 4.0.2 on a GTX 1650) | §1-§14 | Goal, the main conclusions, how the 4.0.2 pipeline runs per frame, the D3D12 benchmark harness, per-pass timings, the pass-6 slowdown in the community builds, the real PRE hotspot, repro commands, artifact hashes, caveats |
| Exact-only optimization loop on 4.0.2 | §15, §15.21-§15.83 | Hundreds of small experiments, each marked KEEP, UNSURE or DROP. Highlights: explicit `[unroll]` gives up to −41% on the FasterNet passes, a PIX capture replayed with 0 mismatches, and LDS staging wins in PRE |
| Evaluation method | §16, §17 | The workload corpus and fuzz harness, and the rule that keeps the EXACT and APPROXIMATE leaderboards separate |
| PRE deep dives | §18, §19 | A reset of the PRE investigation, and GPU-specific ideas from outside research that were then benchmarked |
| Pass 9 win, and why FSR 4 shows up on NVIDIA at all | §20, §21 | An exact −20% on pass 9. The finding that community builds patch out the provider's `IsSupported` check, which is why the upscaler is offered on NVIDIA in the first place |
| Background knowledge | §22, §23 | Consolidated outside research, and a re-benchmark across four presets |
| The 4.1.1 campaign | §24-§28 | Per-pass audit of 4.1.1 against 4.0.2, the two-track rule (validate 4.1.1 only against 4.1.1), the oracle-replay harness, and the start of the provider DLL |
| Kernel-optimization flywheel | §29 | CUDA and Triton as the place to iterate, with HLSL kept as the oracle. Measured results and the blind-challenge protocol |
| Where things ended up | §30-§33 | Fully homegrown 4.1.1 chain (27 exact dispatches plus AE), the 2160 and 4320 classes against synthetic oracles, and what is deliberately left out of this repo |

## Map of part 2 (`FSR4_TU117_MASTER_part2.md`)

| Topic | Sections | What you'll find |
|---|---|---|
| Rebuilding PRE and POST from source | §30-§34 | How AMD's PRE/POST containers relate to the published source, clean-room rebuilds that come out byte-identical, and two root causes in constant-buffer and permutation selection |
| A crash that was packaging, not code | §35 | The in-game crash came from a corrupt gate patch, not from the kernels |
| A fully homegrown provider | §36-§38 | Swapping in our PRE/POST and the last neural passes until the DLL holds no AMD shader bytes; automatic state extraction from PIX captures |
| Dynamic resolution (DRS) and Ultra Performance | §39-§48 | DRS at 1080/2160/4320, the finding that Ultra Performance uses its own weights **and** nine specialised shaders (so swapping weights alone would have been a band-aid), its reimplementation, and DRS persistent-context and stress tests |
| Running inside AMD's own sample | §49 | In-game DRS legs in the FidelityFX sample, and a crash caused by mixing DLL generations |
| The ~9.6x darkening bug | §50 | Solved: the output went through the MuLaw compression step twice. The provider never set the `rcas_enabled` flag that tells POST to leave the expansion to the sharpening pass |
| Colour modes (non-linear, sRGB, PQ) | §51, §52.1-§52.7, §52.9 | A long back-and-forth. §52.2-§52.4 conclude stock ignores the colour mode and delete the colour variants. **The end of §52.7 and §52.9 overturn that**: captures show stock does switch PRE, POST and sharpening per mode, and the provider now switches all three together. Read the whole arc before quoting any one part |
| Storage housekeeping | §53 | The author's capture-drive layout (it appears before §52.6 in the file) |
| Vega 8 driver bug and the 4.1.2 Lite port | §54 | Why FSR 4 runs black/NaN on the Vega 8 Windows D3D12 driver (`Dot4AddPacked` with immediate operands), the `--vega-fix` workaround, and the clean-room 4.1.2 Lite port across all 9 lane tables |
| Trained Lite models and the OOD matrix | §55 | Locked multi-mode OOD matrix, Ultra Performance 3x, weight soups / runs 8-14, multi-slot test DLL, ghost-guard A/B, and the fast-grid POST filter (`lap5seq`) |

## Vocabulary used in the notebook

| Term | Meaning |
|---|---|
| `MEASURED` / `OBSERVED` / `INFERENCE` | How much to trust a claim. A number from a run, something seen in a tool, or a reasoned guess |
| `KEEP` / `UNSURE` / `DROP` | Verdict on one experiment. A real, reproducible win, a result inside the noise, or a loss |
| `EXACT_402`, `EXACT_411` | Output is byte-identical to AMD's kernel for that model version, on the same inputs |
| `APPROX_*`, `UNVALIDATED_*` | Close but not byte-identical, or not yet compared against an oracle of the right version |
| `BLOCKED_HUMAN`, `BLOCKED_HLSL`, … | The agent needed something it could not do itself, such as a fresh game capture |
| `W01`, `DEV`, `REGRESSION`, `HOLDOUT` | Workloads and corpus splits used by `bench/workloads/` |
| `C2`, `H5`-`H7`, `seqN8`, `jouter` | Names of individual candidate optimizations. Search the notebook for the first use |
