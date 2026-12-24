## What does this PR change?
<!-- Describe what this PR changes (new GPU target, generic DP4A optimization, GPU verification report, harness/docs improvement). -->
- [ ] Track 1: GPU verification & timing report (`gpu_report.json`)
- [ ] Track 2: New GPU target (`provider/shaders/targets/<arch>/`)
- [ ] Hardware-agnostic kernel / host / harness improvement

## Target & Accuracy Tier
- **GPU tested:**
- **Driver / OS:**
- **Target (`--target`):**
- **Accuracy tier (`accuracy_tier`):** [ ] exact (`0` mismatches)  [ ] inexact (PSNR/quantile/temporal gates)  [ ] approximate (visual comparison attached)  [ ] Docs / Tooling

## Verification Summary
Paste the output of `python3 provider/scripts/validate_report.py <gpu_report.json> --target <name> --markdown` below:

<!-- paste Markdown table here -->

- [ ] `python3 tests/preflight.py` passes locally
- [ ] `ffx411_smoke` PASS
- [ ] `python provider/scripts/verify_dll.py --tier <exact|inexact|approximate>` (`14/14 PASS`, `badexp=0`)
- [ ] Before/after per-pass timings attached (note whether `--stable-power` / locked clocks or boost)
- [ ] For `approximate`: `>=5%` speedup, P1–P4 verification ladder, and visual side-by-side / real-scene comparison attached
- [ ] New files carry `SPDX-License-Identifier: MIT`
- [ ] Privacy & binary check clean (no personal paths, no proprietary captures, no `.dll`/`.exe`/`.dxbc` committed)
