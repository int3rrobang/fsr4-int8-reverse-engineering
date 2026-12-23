# Build, compile, measure, and capture scripts

PowerShell and C++ helpers for the FSR 4 INT8 provider (the FSR DLL a game
loads, called the "provider" here). They build the provider from shader
source, compile single passes, collect static and hardware facts, log game
frame timings, and summarize those logs.

## Where they must live

Several scripts are written to sit in a FidelityFX-SDK checkout, not in this
repo:

```
<SDK root>/
  Kits/FidelityFX/
    tools/ffx_sc/bin/FidelityFX_SC.exe      # shader compiler
    upscalers/
      dx12/                                 # provider solution (Build-* use it)
      fsr4/
        internal/shaders/<preset>/...       # FSR 4 HLSL source
        test/                               # copy the scripts here
```

Copy `Build-FSR4Int8Provider.ps1`, `Compile-FSR4Int8.ps1`, and
`Measure-FSR4Int8.ps1` into `Kits/FidelityFX/upscalers/fsr4/test/`. The
relative paths in those scripts assume that location:

| Expression (from the script's folder) | Resolves to | Used by |
|---|---|---|
| `..` | `fsr4/` (FSR 4 root) | all three: shader sources, `include/gpu/fsr4`, `dx12/` |
| `..\..` (from the FSR 4 root) | `FidelityFX/` (SDK root) | Build: `tools/ffx_sc/bin/FidelityFX_SC.exe`, `api/internal/dx12` |
| `..\..\..` | `FidelityFX/` (SDK root) | Compile: default `FidelityFX_SC.exe` path |
| `..\dx12` (from the FSR 4 root) | `upscalers/dx12/` | Build: solution and output |

Running them from this repo's `tools/` folder will not find the compiler or
the solution. Pass explicit paths, or copy them into the SDK layout above.

`Capture-FSR4GameRun.ps1` and `Build-ProbeD3D12.ps1` also compute a "repo
root" five levels up from their own folder. The guard uses it to refuse
output locations inside the repo. See limits.

## Scripts

| Script | What it does | Inputs | Touches a game or GPU? |
|---|---|---|---|
| `Build-FSR4Int8Provider.ps1` | Builds the provider DLL with MSBuild and Visual Studio. Optionally regenerates shader containers first (via `FidelityFX_SC`). Output goes to `upscalers/dx12/x64/<Configuration>-<BuildName>/`. | `-Configuration`, `-BuildName`, `-ProviderVersion` (e.g. `4.0.2tu`), `-UseInt8_411`, `-VisualStudioPath`, `-SkipDependencyInstall`, `-SkipShaderCompilation` | No GPU. Runs `vcpkg install` (network) unless `-SkipDependencyInstall`. |
| `Compile-FSR4Int8.ps1` | Compiles one pass (0-13) of one preset and resolution with `FidelityFX_SC`. | `-Preset`, `-Resolution`, `-Pass`, `-TargetProfile` (default `cs_6_6`), `-OutDir`, `-CompilerPath`, `-PrintOnly` | No. Output dir defaults to a temp folder and must be outside the repository it guards (see limits). |
| `Measure-FSR4Int8.ps1` | Collects facts about the shader tree (`-Mode Static`), and about the machine (`-Mode Hardware`: WMI, `nvidia-smi`, and the probe exe you pass). Writes a JSON report. | `-Mode Static/Hardware/All`, `-ShaderRoot`, `-NvidiaSmiPath`, `-D3D12ProbePath`, `-OutFile` | `Hardware` and `All` query the GPU (read-only). Static mode does not. |
| `Capture-FSR4GameRun.ps1` | Attaches PresentMon (a frame-timing logger) to a running game process, samples `nvidia-smi`, and writes a run folder with a manifest. Optionally checks the provider hash. | `-Label`, `-ProcessName` (default `Cyberpunk2077.exe`), `-DurationSeconds`, `-WarmupSeconds`, `-OutputRoot`, `-PresentMonPath`, `-NvidiaSmiPath`, `-ExpectedProviderHash`, `-Preflight` (checks only) | **Yes.** Needs a running game, PresentMon, and an NVIDIA GPU. |
| `Summarize-FSR4GameRuns.ps1` | Reads run folders written by `Capture-FSR4GameRun.ps1` and writes one summary JSON. Offline. | `-InputRoot`, `-OutFile` (default: `fsr4-game-run-summary.json` in `InputRoot`), `-IncludeWarmupSeconds` | No. |
| `Build-ProbeD3D12.ps1` | Compiles `ProbeD3D12.cpp` with `cl.exe` (Visual Studio C++ tools). | `-VsInstallPath`, `-OutDir` (outside the repo) | No GPU use. Builds only. |
| `ProbeD3D12.cpp` | Standalone probe: lists DXGI adapters and reports D3D12 capabilities as JSON on stdout. Reports hardware facts only; it does not say FSR 4 is supported. Takes no arguments. | Built by `Build-ProbeD3D12.ps1` | **Yes.** Creates a D3D12 device on each adapter. |

## Run it

From `Kits/FidelityFX/upscalers/fsr4/test/`, after your SDK checkout is
in place. Replace the angle-bracket placeholders with your own paths.

```powershell
# Build a provider DLL named for a test build
.\Build-FSR4Int8Provider.ps1 -BuildName my-test -ProviderVersion 4.0.2tu

# Print (do not run) the compile command for pass 0 of the quality preset
.\Compile-FSR4Int8.ps1 -Preset quality -Resolution 1080 -Pass 0 -PrintOnly

# Static shader-tree report only (no GPU)
.\Measure-FSR4Int8.ps1 -Mode Static -OutFile <your-folder>\measure-static.json

# Build the probe outside the repo, then run it
.\Build-ProbeD3D12.ps1 -OutDir <your-folder>\probe
<your-folder>\probe\ProbeD3D12.exe

# Hardware report (queries the GPU, read-only)
.\Measure-FSR4Int8.ps1 -Mode Hardware -NvidiaSmiPath <path>\nvidia-smi.exe -D3D12ProbePath <your-folder>\probe\ProbeD3D12.exe

# Game run: check first, then capture
.\Capture-FSR4GameRun.ps1 -Label baseline -Preflight -OutputRoot <your-folder>\runs -PresentMonPath <path>\PresentMon.exe
.\Capture-FSR4GameRun.ps1 -Label baseline -DurationSeconds 60 -WarmupSeconds 30 -OutputRoot <your-folder>\runs -PresentMonPath <path>\PresentMon.exe

# Summarize the run folders
.\Summarize-FSR4GameRuns.ps1 -InputRoot <your-folder>\runs
```

Run `Get-Help .\<script>.ps1` or read the `param(...)` block for the
full list of options.

## Limits

- `Capture-FSR4GameRun.ps1` and `Measure-FSR4Int8.ps1 -Mode Hardware` need
  a machine with an NVIDIA GPU. The capture script also needs a game you own
  and a PresentMon binary you install yourself. Nothing here ships either.
- `-OutputRoot` (capture) and `-OutDir` (compile, probe) must be outside the
  repository. Each guard derives "the repository" from the script's own
  location: capture and probe use five levels up, and compile uses the SDK
  root. When a script runs from this repo's `tools/`, those roots resolve to
  the drive root, so output on the same drive is refused. The probe's default
  temp folder is usually on the same drive. Pass a folder on another drive, or
  run the scripts from the SDK location.
- Run captures and reports in your own folders, and do not commit them.
  `.gitignore` covers common capture and output names, but check `git status`.
