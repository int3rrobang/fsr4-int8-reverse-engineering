# Vega 8 scorecards

Measurement logs for the Vega 8 (`gfx902`) `vega-fast` / FSR 4.1.2 Lite work:
per-pass timings, quality ladders and the grader verdicts behind the numbers in
the [repo README](../../README.md). Grading bars are in
[`QUALITY_RUBRIC.md`](../QUALITY_RUBRIC.md); the build itself is described in
[`FSR412_LITE_NOTES.md`](../FSR412_LITE_NOTES.md).

| Scorecard | Covers |
|---|---|
| [`VEGA_FAST_V3_SCORECARD.md`](VEGA_FAST_V3_SCORECARD.md) | V3: verification suite (per-frame metrics, gates, dev/real clips, held-out seeds) and the first paired speedups (crude temporal reuse) |
| [`VEGA_FAST_V4_SCORECARD.md`](VEGA_FAST_V4_SCORECARD.md) | V4: Track 1 POST_B edge-tap fix (`dev_4` PQ artifact) and Track 2 opt-in temporal reuse (`FSR411_REUSE_MODE=1`) |
| [`VEGA_FAST_V5_SCORECARD.md`](VEGA_FAST_V5_SCORECARD.md) | V5: fusion / PS-MRT / tile-skip / micro-optimization experiments (DROP), checkerboard `FSR411_REUSE_MODE=3` (KEEP opt-in), feature-space reuse (`MODE=2`, PARTIAL) |
| [`VEGA_FAST_V6_SCORECARD.md`](VEGA_FAST_V6_SCORECARD.md) | V6: 1080p timing + quality ladder (legacy/dev/real HDR-FLIP/held-out) for default, `MODE=3` and adaptive guard |
| [`VEGA_FAST_TRACK2_GRID_SCORECARD.md`](VEGA_FAST_TRACK2_GRID_SCORECARD.md) | Track 2.1 R&D scorecard: reduced neural grid (`0.5x` / `0.707x` / `0.75x` / jittered TAA) vs. `MODE=3` (sustained + turbo timing, masked FLIP, `t_mae`, FVVDP JOD; `varA_stride` promoted as opt-in `fast_grid`) |
| [`VEGA_FAST_RESEARCH.md`](VEGA_FAST_RESEARCH.md) | Vega 8 packed-FP16 research: per-pass design, RGA findings, measured speedups and traps |
| [`HELIXSR_VEGA_SCORE.md`](HELIXSR_VEGA_SCORE.md) | Head-to-head scoring of HelixSR 3.4.1 on Vega 8 against the same ladder and timing harness |
