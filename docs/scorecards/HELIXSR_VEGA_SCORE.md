# HelixSR on Vega 8 — quality & speed ladder (2026-12-25)

Source: HelixSR 3.4.1 release `HelixSR-3.4.1.zip` (sha256 `31ab3fcee0aa3857…`, matches
official `SHA256SUMS.txt`), extracted to `<work>/helixsr/extracted/`.
DLLs (all export the FFX API `ffxQuery/ffxCreateContext/ffxDispatch/ffxDestroyContext/ffxConfigure`):

| DLL | provider_version | note |
|---|---|---|
| `HLX-FSR4/amd_fidelityfx_upscaler_dx12.dll` (58,185,808 B) | `HLX FSR 4 (4.1.2)` | the Vega DLL (readme: Radeon Vega experimental, 64-lane shaders auto). Log: `wave64-only GPU (GCN), PCI device 15d8: Vega, fp32 set first`, `own runtime active: w32-s-std-k00 (tier 5)`. |
| `custom/HLX FSR 4 Full/ffx/amd_fidelityfx_upscaler_dx12.dll` (22,876,979 B) | `4.1.2` | Full network — runs on Vega (`create_rc 0`) but outputs **all-zero** (`nz_ratio 0.0`, constant fnv) at ~66 ms/frame → not usable on Vega (readme table: Full = `–` for Vega). |
| `OptiScaler/amd_fidelityfx_upscaler_dx12.amd.dll` (57,664,272 B) | `3.1.6` | AMD's own FSR 3.1.6 fallback DLL (OwnRuntime=0), ~8–12.5 ms/frame, valid output. |

All runs through our `ffx_oracle.exe` (`<work>/vf_v6_build/Release`, 1280x720 → 1920x1080,
Vega 8, under `bench/.gpu-benchmark.lock`), reference = exact `fp32-exact` (alias `vega-opt`) provider.
JSONs: `verify_helix_{legacy,dev,real,heldout,exact_legacy}.json`, `helix_timing.json`,
log `helix_verify.log`.

## Quality ladder (approximate tier, vs exact fp32-exact (alias vega-opt); `verify_dll.py`)

| suite | **HelixSR HLX FSR 4** | our v6 default (`e125a89`) | our mode 3 checker | our mode 3 + P6 (adapt+seam2) |
|---|---|---|---|---|
| legacy (14) | **11/14** | 14/14 | 7/14 | 13/14 |
| dev (6) | **2/6** | 5/6 | 0/6 | 2/6 |
| real (4, clips+HDR-FLIP) | **0/4** | 3/4 | 0/4 | 0/4 |
| heldout (10) | **7/10** | 9/10 | 0/10 | 4/10 |
| exact legacy | 0/14 (as expected) | 14/14 vs 899eaf1 (bit-identical) | — | — |

HelixSR real-clip numbers vs ours:

| clip | HelixSR PSNR / FLIP max | our v6 default PSNR / FLIP max | our mode 3 PSNR / FLIP max |
|---|---|---|---|
| real_0 | 45.0 / **0.0478** | 49.3 / 0.0437 | 37.4 / 0.1597 |
| real_1 | 60.1 / **0.1124** | 65.2 / 0.0524 | 46.5 / 0.2287 |
| real_2 | 50.0 / **0.0572** | 54.7 / 0.0487 | 37.2 / 0.2232 |
| real_3 | 46.0 / **0.0353** | 47.7 / 0.0338 | 35.1 / 0.1313 |

HelixSR failures: `cs_pq` PSNR 15.6 / b99 8.5 (PQ colorspace broken); `std_1080_rcas` q_corr < 0.995;
`temporal_mv_1080` b99 0.053; dev_4 PSNR 4.1 / b99 15.7 (PQ dark-end), dev_3 20.4 dB, dev_0 b99 0.117,
dev_2 border_rmse; real_* fail only the border checks (border_rmse / border_max_rel) — FLIP itself is
close to our default (real_1 is the weak clip: 0.112 vs 0.052); heldout fails 102/105/108.

**Ladder read:** HelixSR HLX FSR 4 sits *between* our mode 3 reuse and our default vega-fast:
it matches our default on real_0/2/3 FLIP (0.035–0.057) and beats our mode 3 on every clip, but is
slightly behind our default on real_1 (0.112 vs 0.052), and on the synthetic suites it loses the
PQ colorspace (`cs_pq`, `dev_4`) and the border/RCAS checks. It does not pass any suite outright.

## Speed (oracle `wall_ms` per frame, 4 warmup excluded, 5 alternating pairs, boosted clock)

HelixSR has no `fsr411_debug_ts` export → no per-pass GPU timestamps; `wall_ms` = QPC around
submit→fence wait per frame (same harness for all three, comparable within the session).

| case | our v6 default p50 | our mode 3 p50 | **HelixSR HLX FSR 4 p50** | HelixSR / our default |
|---|---:|---:|---:|---:|
| synthetic (18 f) | 13.33 ms | 10.39 ms | **21.31 ms** | 1.60× |
| clip0 | 13.28 ms | 10.41 ms | **22.30 ms** | 1.68× |
| clip1 | 13.24 ms | 10.35 ms | **22.19 ms** | 1.68× |
| clip2 | 13.27 ms | 10.37 ms | **22.23 ms** | 1.68× |
| clip3 | 13.27 ms | 10.33 ms | **22.23 ms** | 1.68× |

p95: ours default 13.97–14.15 ms, mode 3 11.05–11.17 ms, HelixSR 22.24–23.16 ms.
(HelixSR Full: ~66 ms/frame, zero output; AMD 3.1.6 fallback: 8.0–12.5 ms/frame.)

**Speed read:** HelixSR's HLX FSR 4 (fp32 runtime on Vega, tier 5 w32-s-std-k00) is **~1.6–1.7× slower
than our vega-fast default** (13.3 ms) and **~2.1× slower than our mode 3** (10.4 ms) at 1080p.
