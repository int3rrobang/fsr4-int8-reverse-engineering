[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [string] $VsInstallPath,

    [Parameter(Mandatory = $false)]
    [string] $OutDir
)

$ErrorActionPreference = 'Stop'

function Fail-Build([string] $Message) {
    [Console]::Error.WriteLine("Build-ProbeD3D12: $Message")
    exit 1
}

function Get-VisualStudioInstallPath {
    param([string] $RequestedPath)

    if (-not [string]::IsNullOrWhiteSpace($RequestedPath)) {
        try {
            $explicitPath = [System.IO.Path]::GetFullPath($RequestedPath)
        }
        catch {
            Fail-Build "invalid -VsInstallPath: $RequestedPath"
        }
        if (-not (Test-Path -LiteralPath $explicitPath -PathType Container)) {
            Fail-Build "Visual Studio installation was not found at $explicitPath"
        }
        return $explicitPath
    }

    $vswhereCandidates = @()
    foreach ($programFilesRoot in @(${env:ProgramFiles(x86)}, $env:ProgramFiles, $env:ProgramW6432)) {
        if (-not [string]::IsNullOrWhiteSpace($programFilesRoot)) {
            $vswhereCandidates += Join-Path $programFilesRoot 'Microsoft Visual Studio\Installer\vswhere.exe'
        }
    }
    $vswhereCandidates = @($vswhereCandidates | Select-Object -Unique)

    foreach ($vswhere in $vswhereCandidates) {
        if (-not (Test-Path -LiteralPath $vswhere -PathType Leaf)) {
            continue
        }
        $installLines = @(& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null)
        $whereExitCode = [int]$LASTEXITCODE
        if ($whereExitCode -ne 0) {
            continue
        }
        foreach ($installLine in $installLines) {
            if ($null -eq $installLine) {
                continue
            }
            $installPath = ([string]$installLine).Trim()
            if ($installPath.Length -gt 0 -and (Test-Path -LiteralPath $installPath -PathType Container)) {
                return $installPath
            }
        }
    }

    Fail-Build 'Visual Studio with the x64 C++ tools was not found; pass -VsInstallPath or install vswhere'
}

$sourcePath = Join-Path $PSScriptRoot 'ProbeD3D12.cpp'
if (-not (Test-Path -LiteralPath $sourcePath -PathType Leaf)) {
    Fail-Build "probe source was not found at $sourcePath"
}

if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path ([System.IO.Path]::GetTempPath()) ("fsr4-probe-d3d12-{0}" -f $PID)
}
try {
    $resolvedOutDir = [System.IO.Path]::GetFullPath($OutDir)
    $repositoryRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\..\..\..'))
}
catch {
    Fail-Build "invalid output directory $OutDir : $($_.Exception.Message)"
}

$repositoryRootPrefix = $repositoryRoot.TrimEnd([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar) + [System.IO.Path]::DirectorySeparatorChar
if ($resolvedOutDir.Equals($repositoryRoot, [System.StringComparison]::OrdinalIgnoreCase) -or
    $resolvedOutDir.StartsWith($repositoryRootPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    Fail-Build "output directory must be outside the repository source tree: $resolvedOutDir"
}

try {
    New-Item -ItemType Directory -Path $resolvedOutDir -Force | Out-Null
}
catch {
    Fail-Build "could not create output directory $OutDir : $($_.Exception.Message)"
}

$installPath = Get-VisualStudioInstallPath $VsInstallPath
$vcvarsPath = Join-Path $installPath 'VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path -LiteralPath $vcvarsPath -PathType Leaf)) {
    Fail-Build "vcvars64.bat was not found at $vcvarsPath"
}

$exePath = Join-Path $resolvedOutDir 'ProbeD3D12.exe'
$objPath = Join-Path $resolvedOutDir 'ProbeD3D12.obj'

# vcvars64 changes the environment of cmd.exe, so it and cl.exe must run in
# one command shell. The compiler's object and executable outputs stay in the
# caller-selected (or temporary) output directory.
$compileCommand = 'cd /d "{0}" && call "{1}" && cl.exe /nologo /W4 /EHsc /std:c++17 /Fo:"{2}" /Fe:"{3}" "{4}" d3d12.lib dxgi.lib' -f `
    $resolvedOutDir, $vcvarsPath, $objPath, $exePath, $sourcePath

& $env:ComSpec /d /s /c $compileCommand
$compilerExitCode = [int]$LASTEXITCODE
if ($compilerExitCode -eq 0) {
    Write-Output $exePath
}
exit $compilerExitCode
