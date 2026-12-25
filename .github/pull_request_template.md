## What does this PR change?
<!-- Describe what this PR changes (new GPU target, generic DP4A optimization, GPU verification report, harness/docs improvement). -->
- [ ] Track 1: GPU verification & timing report (`gpu_report.json`)
- [ ] Track 2: New GPU target (`provider/shaders/targets/<arch>/`)
- [ ] Hardware-agnostic kernel / host / harness improvement

## Target & Accuracy Tier
- **GPU tested:**
- **PCI ID (`0xVVVV:0xDDDD`):**
- **Driver version (`a.b.c.d`):**
- **OS / runtime (Windows build, or Linux + Mesa/Proton/`vkd3d-proton`):**
- **DXC version (`dxc --version`):**
- **Clock regime (>= 4 warmup frames excluded, paired alternating A/B, boosted vs. sustained TDP):**
- **Target (`--target`):**
- **Accuracy tier (`accuracy_tier`):** [ ] exact (`0` mismatches)  [ ] inexact (PSNR/quantile/temporal gates)  [ ] approximate (V3/V6 ladder + visual comparison attached)  [ ] Docs / Tooling

## Verification Summary
Paste the output of `python3 provider/scripts/validate_report.py <gpu_report.json> --target <name> --markdown` below (the Markdown table includes adapter, PCI ID, driver, OS/runtime and DXC version):

<!-- paste Markdown table here -->

- [ ] `python3 tests/preflight.py` passes locally
- [ ] `ffx411_smoke` PASS
- [ ] `python provider/scripts/verify_dll.py --tier <exact|inexact|approximate> --suite <legacy|dev|heldout|real|all>` (`matrix_passed=true`, `badexp=0`)
- [ ] Before/after per-pass timings attached (state boosted vs. sustained TDP / locked clocks)
- [ ] For `approximate`: V3/V6 3-verdict ladder — `sanity` + `target` + `--baseline` `no-regression` (`border_p99_rel <= 0.04`, `border_max_rel <= 0.75`, `nan_inf_count == 0`), `>= 5%` speedup, HDR-FLIP on the 4 real clips, and visual side-by-side / real-scene comparison attached
- [ ] Default target passes its declared tier; any opt-in lossy mode (`FSR411_REUSE_MODE`, `FSR411_CHECKER_ADAPT`, ...) is default off, labelled lossy, and reports its full ladder grade + HDR-FLIP
- [ ] New files carry `SPDX-License-Identifier: MIT`
- [ ] Privacy & binary check clean (no personal paths, no proprietary captures, no `.dll`/`.exe`/`.dxbc` committed)
