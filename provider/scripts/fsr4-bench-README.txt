FSR 4.1.2 Lite — standalone GPU report bundle (fsr4-bench)
==========================================================

No Python, compiler, or SDK is needed. Everything required is in this folder.

Quick start
-----------
1. Extract the zip to any folder.
2. Double-click run_report.bat (or run it from a terminal).
3. It writes two files next to the script:
     gpu_report.json  — machine-readable report (fsr4_gpu_verify_v1, schema v1)
     gpu_report.md    — copy-pasteable Markdown summary
4. Paste the contents of gpu_report.md into a new GitHub Issue:
     https://github.com/int3rrobang/fsr4-int8-reverse-engineering/issues

What it runs
------------
run_report.bat calls run_report.ps1 (Windows PowerShell 5.1), which drives the
bundled ffx_oracle.exe across the 14-case legacy verification matrix plus two
per-pass GPU timing legs (1080p Quality and 720p Quality).

Bundled DLLs (in dll\<target>\amd_fidelityfx_upscaler_dx12.dll):
  generic     NVIDIA Turing+, AMD RDNA 2/3+, Intel Arc/Xe (exact tier)
  fp32-exact  AMD RDNA 1 / Polaris and Vega/GCN5 exact (aliases vega-opt/vega_gfx9)
  vega-fast   AMD Vega/GCN5 approximate, fastest (compares against fp32-exact)

Target selection
----------------
By default the runner auto-selects:
  * vega-fast  if the primary display adapter looks like Vega / GCN5
  * generic    otherwise

Override it explicitly:
  run_report.bat -Target generic
  run_report.bat -Target fp32-exact
  run_report.bat -Target vega-fast

Other options:
  -Dll <path>          run a custom provider DLL instead of a bundled one (with no
                       -Target, generic/exact is assumed; pass -Target vega-fast
                       to use the approximate fp32-exact reference gate)
  -Ref <path>          reference DLL (vega-fast defaults to bundled fp32-exact)
  -Warmup <N>          unmeasured warmup dispatches per case (default 0)
  -NoStablePower       do not request SetStablePowerState(TRUE)
  -OutDir <dir>        write gpu_report.json / gpu_report.md to another folder
  -GitSha <sha>        override the git SHA recorded in the report
  -ReleaseTag <tag>    override the release tag recorded in the report

Stable power / clock locking
----------------------------
The runner requests --stable-power by default. Windows only allows
SetStablePowerState(TRUE) when Developer Mode is enabled; if it is off the
oracle prints a warning and keeps running unlocked (stable_power_active=false
in the report). You can enable Developer Mode in Settings -> System ->
For developers, or with: python autoresearch/bootstrap.py --enable-dev-mode

Accuracy gates
--------------
  * generic / fp32-exact: exact tier — hard checks only (all frames run,
    rc=0, removed=0, badexp=0). Pass -Ref <dll> to byte-compare against a
    reference DLL.
  * vega-fast: approximate tier vs the bundled fp32-exact DLL — psnr >= 38 dB,
    |signed_bias| <= 0.02, q_corr >= 0.995, q_resid <= 0.03,
    border_rmse <= max(2.5*interior_rmse, 0.015), border_p99_mulaw <= 0.08,
    nan_inf_count == 0, plus temporal stability (border_max_rel and
    border_p99_rel are emitted as diagnostics).

Notes
-----
* Research software — use in single-player / offline testing only. Never use
  modified DLLs in games with anti-cheat.
* Requires Windows 10/11 and a DirectX 12 Shader Model 6.6 GPU.
* The report contains basenames only (no local paths) and is safe to share.
