## Summary
<!-- Describe what this PR changes (new GPU target, generic DP4A optimization, GPU verification report, harness/docs improvement). -->

## GPU & Target
- **GPU tested:**
- **Driver / OS:**
- **Target (`--target`):**
- **Accuracy tier (`accuracy_tier`):** [ ] exact (`0` mismatches)  [ ] inexact (PSNR/quantile/temporal gates)  [ ] approximate (visual comparison attached)  [ ] Docs / Tooling

## Verification
- [ ] `ffx411_smoke` PASS
- [ ] `python provider/scripts/verify_dll.py --tier <exact|inexact|approximate>` (`14/14 PASS`, `badexp=0`)
- [ ] Before/after per-pass timings attached (note whether `--stable-power` / locked clocks or boost)
- [ ] For `approximate`: `>=5%` speedup, P1–P4 verification ladder, and visual side-by-side / real-scene comparison attached
- [ ] Privacy & binary check clean (no personal paths, no proprietary captures, no `.dll`/`.exe`/`.dxbc` committed)
