[CmdletBinding()]
param(
    [ValidateSet('quality', 'balanced', 'performance', 'native', 'drs', 'ultraperf')]
    [string]$Preset = 'quality',

    [ValidateSet('1080', '2160', '4320')]
    [string]$Resolution = '1080',

    [ValidateRange(0, 13)]
    [int]$Pass = 0,

    [string]$OutDir,

    [string]$CompilerPath,

    [ValidatePattern('^cs_[0-9]+_[0-9]+$')]
    [string]$TargetProfile = 'cs_6_6',

    [switch]$PrintOnly
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

function Get-CanonicalPath {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path
    )

    if ([string]::IsNullOrWhiteSpace($Path)) {
        throw 'Path arguments must not be empty.'
    }

    try {
        if ([System.IO.Path]::IsPathRooted($Path)) {
            return [System.IO.Path]::GetFullPath($Path)
        }

        $basePath = (Get-Location).ProviderPath
        return [System.IO.Path]::GetFullPath((Join-Path -Path $basePath -ChildPath $Path))
    }
    catch {
        throw ("Unable to resolve path '{0}': {1}" -f $Path, $_.Exception.Message)
    }
}

function Test-PathWithin {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path,
        [Parameter(Mandatory = $true)]
        [string]$Root
    )

    $normalizedPath = $Path.TrimEnd('\', '/')
    $normalizedRoot = $Root.TrimEnd('\', '/')

    if ($normalizedPath.Equals($normalizedRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
        return $true
    }

    return $normalizedPath.StartsWith($normalizedRoot + '\', [System.StringComparison]::OrdinalIgnoreCase)
}

function Quote-ProcessArgument {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Argument
    )

    if ($Argument -notmatch '[\s"]') {
        return $Argument
    }

    $builder = New-Object System.Text.StringBuilder
    [void]$builder.Append('"')
    $backslashes = 0

    foreach ($character in $Argument.ToCharArray()) {
        if ($character -eq [char]92) {
            $backslashes++
            continue
        }

        if ($character -eq [char]34) {
            for ($i = 0; $i -lt (($backslashes * 2) + 1); $i++) {
                [void]$builder.Append([char]92)
            }
            [void]$builder.Append([char]34)
            $backslashes = 0
            continue
        }

        for ($i = 0; $i -lt $backslashes; $i++) {
            [void]$builder.Append([char]92)
        }
        [void]$builder.Append($character)
        $backslashes = 0
    }

    for ($i = 0; $i -lt ($backslashes * 2); $i++) {
        [void]$builder.Append([char]92)
    }
    [void]$builder.Append('"')
    return $builder.ToString()
}

function Get-ProcessArgumentString {
    param(
        [Parameter(Mandatory = $true)]
        [object[]]$Arguments
    )

    $parts = New-Object System.Collections.Generic.List[string]
    foreach ($argument in $Arguments) {
        [void]$parts.Add((Quote-ProcessArgument -Argument ([string]$argument)))
    }
    return ($parts -join ' ')
}

function Get-CommandLine {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Executable,
        [Parameter(Mandatory = $true)]
        [object[]]$Arguments
    )

    $argumentString = Get-ProcessArgumentString -Arguments $Arguments
    if ([string]::IsNullOrEmpty($argumentString)) {
        return (Quote-ProcessArgument -Argument $Executable)
    }
    return ((Quote-ProcessArgument -Argument $Executable) + ' ' + $argumentString)
}
function Get-Sha256 {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path
    )

    $stream = $null
    $sha256 = $null
    try {
        $stream = [System.IO.File]::Open(
            $Path,
            [System.IO.FileMode]::Open,
            [System.IO.FileAccess]::Read,
            [System.IO.FileShare]::Read)
        $sha256 = [System.Security.Cryptography.SHA256]::Create()
        $hashBytes = $sha256.ComputeHash($stream)
        return [System.BitConverter]::ToString($hashBytes).Replace('-', '').ToLowerInvariant()
    }
    finally {
        if ($null -ne $sha256) {
            $sha256.Dispose()
        }
        if ($null -ne $stream) {
            $stream.Dispose()
        }
    }
}


function Get-OutputArtifactSnapshot {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Directory,
        [Parameter(Mandatory = $true)]
        [string]$NamePrefix
    )

    $snapshot = @{}
    $files = @(Get-ChildItem -LiteralPath $Directory -File -Filter ($NamePrefix + '*'))

    foreach ($file in $files) {
        $fullPath = [System.IO.Path]::GetFullPath($file.FullName)
        $snapshot[$fullPath] = [ordered]@{
            sizeBytes         = [int64]$file.Length
            lastWriteTimeUtc  = $file.LastWriteTimeUtc.Ticks
            sha256            = Get-Sha256 -Path $fullPath
        }
    }

    return ,$snapshot
}

function Get-OutputArtifacts {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Directory,
        [Parameter(Mandatory = $true)]
        [string]$NamePrefix,
        [Parameter(Mandatory = $true)]
        [hashtable]$Snapshot
    )

    $records = New-Object System.Collections.Generic.List[object]
    $files = @(Get-ChildItem -LiteralPath $Directory -File -Filter ($NamePrefix + '*') | Sort-Object -Property Name)

    foreach ($file in $files) {
        $fullPath = [System.IO.Path]::GetFullPath($file.FullName)
        $hash = Get-Sha256 -Path $fullPath
        $previous = $Snapshot[$fullPath]
        if (($null -ne $previous) -and
            ($previous.sizeBytes -eq [int64]$file.Length) -and
            ($previous.lastWriteTimeUtc -eq $file.LastWriteTimeUtc.Ticks) -and
            ($previous.sha256 -eq $hash)) {
            continue
        }

        [void]$records.Add([ordered]@{
                path      = $fullPath
                sizeBytes = [int64]$file.Length
                sha256    = $hash
            })
    }

    return $records.ToArray()
}

function Invoke-FidelityFXCompiler {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Executable,
        [Parameter(Mandatory = $true)]
        [object[]]$Arguments,
        [Parameter(Mandatory = $true)]
        [string]$WorkingDirectory
    )

    $startInfo = New-Object System.Diagnostics.ProcessStartInfo
    $startInfo.FileName = $Executable
    $startInfo.Arguments = (Get-ProcessArgumentString -Arguments $Arguments)
    $startInfo.WorkingDirectory = $WorkingDirectory
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true

    $process = New-Object System.Diagnostics.Process
    $process.StartInfo = $startInfo

    try {
        if (-not $process.Start()) {
            throw 'The compiler process did not start.'
        }

        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        $process.WaitForExit()

        return [ordered]@{
            exitCode = [int]$process.ExitCode
            stdout   = $stdoutTask.Result
            stderr   = $stderrTask.Result
        }
    }
    finally {
        $process.Dispose()
    }
}

try {
    $fsr4Root = Get-CanonicalPath -Path (Join-Path -Path $PSScriptRoot -ChildPath '..')
    $sdkRoot = Get-CanonicalPath -Path (Join-Path -Path $PSScriptRoot -ChildPath '..\..\..')
    $repoRoot = Get-CanonicalPath -Path (Join-Path -Path $sdkRoot -ChildPath '..\..')

    $sourceDirectory = Get-CanonicalPath -Path (Join-Path -Path $fsr4Root -ChildPath ('internal\shaders\fsr4_model_v07_i8_{0}' -f $Preset))
    $sourcePath = Get-CanonicalPath -Path (Join-Path -Path $sourceDirectory -ChildPath ('passes_{0}.hlsl' -f $Resolution))
    $includeRoots = @(
        (Get-CanonicalPath -Path (Join-Path -Path $fsr4Root -ChildPath 'dx12')),
        (Get-CanonicalPath -Path (Join-Path -Path $sdkRoot -ChildPath 'api\internal\dx12'))
    )

    if (-not (Test-Path -LiteralPath $sourceDirectory -PathType Container)) {
        throw ("The preset source directory does not exist: {0}" -f $sourceDirectory)
    }
    if (-not (Test-Path -LiteralPath $sourcePath -PathType Leaf)) {
        throw ("The generated source file does not exist: {0}" -f $sourcePath)
    }
    foreach ($includeRoot in $includeRoots) {
        if (-not (Test-Path -LiteralPath $includeRoot -PathType Container)) {
            throw ("The required include directory does not exist: {0}" -f $includeRoot)
        }
    }

    if ([string]::IsNullOrWhiteSpace($CompilerPath)) {
        $CompilerPath = Join-Path -Path $sdkRoot -ChildPath 'tools\ffx_sc\bin\FidelityFX_SC.exe'
    }
    $compilerPath = Get-CanonicalPath -Path $CompilerPath
    if (-not (Test-Path -LiteralPath $compilerPath -PathType Leaf)) {
        throw ("The FidelityFX shader compiler does not exist: {0}" -f $compilerPath)
    }

    if ([string]::IsNullOrWhiteSpace($OutDir)) {
        $OutDir = Join-Path -Path ([System.IO.Path]::GetTempPath()) -ChildPath 'fsr4-int8-compile'
    }
    $outputDirectory = Get-CanonicalPath -Path $OutDir

    # Keep every generated file out of the checkout, including the report itself.
    if (Test-PathWithin -Path $outputDirectory -Root $repoRoot) {
        throw ("OutDir must be outside the repository so source directories are never modified: {0}" -f $outputDirectory)
    }
    if (Test-Path -LiteralPath $outputDirectory -PathType Leaf) {
        throw ("OutDir names an existing file, not a directory: {0}" -f $outputDirectory)
    }
    if (-not (Test-Path -LiteralPath $outputDirectory -PathType Container)) {
        [void](New-Item -ItemType Directory -Path $outputDirectory -Force)
    }

    $sourceSha256 = Get-Sha256 -Path $sourcePath
    $passMacro = 'MLSR_PASS_{0}' -f $Pass
    $entryPoint = 'fsr4_model_v07_i8_pass{0}' -f $Pass
    $shaderName = 'fsr4_model_v07_i8_{0}_{1}_pass{2}_{3}' -f $Preset, $Resolution, $Pass, $TargetProfile

    # This is the single regular generated pass. The generated file also contains
    # *_post entrypoints; they are intentionally not selected by this investigation wrapper.
    $compilerArguments = @(
        ('-name={0}' -f $shaderName),
        ('-output={0}' -f $outputDirectory),
        '-deps=gcc',
        '-enable-16bit-types',
        '-HV',
        '2021',
        '-O3',
        '-T',
        $TargetProfile,
        '-no-warnings',
        '-embed-arguments',
        '-reflection',
        ('-D{0}=1' -f $passMacro),
        '-E',
        $entryPoint,
        '-I',
        $includeRoots[0],
        '-I',
        $includeRoots[1],
        $sourcePath
    )
    $commandLine = Get-CommandLine -Executable $compilerPath -Arguments $compilerArguments
    $expectedPermutationHeader = Join-Path -Path $outputDirectory -ChildPath ($shaderName + '_permutations.h')

    $exitCode = $null
    $stdout = ''
    $stderr = ''
    $operationStatus = 'not-run'
    $invoked = $false
    $artifactSnapshot = $null
    if (-not $PrintOnly) {
        $invoked = $true
        try {
            $artifactSnapshot = Get-OutputArtifactSnapshot -Directory $outputDirectory -NamePrefix $shaderName
            $result = Invoke-FidelityFXCompiler -Executable $compilerPath -Arguments $compilerArguments -WorkingDirectory $outputDirectory
            $exitCode = $result.exitCode
            $stdout = [string]$result.stdout
            $stderr = [string]$result.stderr
            $operationStatus = if ($exitCode -eq 0) { 'succeeded' } else { 'failed' }
        }
        catch {
            $exitCode = 1
            $stderr = $_.Exception.Message
            $operationStatus = 'start-failed'
        }
    }

    $artifacts = @()
    if ($invoked -and ($null -ne $artifactSnapshot)) {
        $artifacts = @(Get-OutputArtifacts -Directory $outputDirectory -NamePrefix $shaderName -Snapshot $artifactSnapshot)
    }

    $reportPath = Join-Path -Path $outputDirectory -ChildPath 'compile-report.json'
    $report = [ordered]@{
        schemaVersion       = 1
        operationStatus     = $operationStatus
        invoked             = $invoked
        exitCode            = $exitCode
        parameters          = [ordered]@{
            preset        = $Preset
            resolution    = $Resolution
            pass          = $Pass
            outDir        = $outputDirectory
            compilerPath  = $compilerPath
            targetProfile = $TargetProfile
            printOnly     = [bool]$PrintOnly
        }
        source              = [ordered]@{
            path       = $sourcePath
            sha256     = $sourceSha256
            entrypoint = $entryPoint
            passMacro  = $passMacro
        }
        sourceSha256        = $sourceSha256
        includeRoots        = @($includeRoots)
        command             = [ordered]@{
            executable = $compilerPath
            arguments  = @($compilerArguments)
            line       = $commandLine
        }
        stdout              = $stdout
        stderr              = $stderr
        expectedOutputPaths = @($expectedPermutationHeader)
        outputArtifacts     = $artifacts
        runtimeSupport      = [ordered]@{
            status    = 'not_evaluated'
            statement = 'Compilation feasibility is independent of runtime support; this report does not claim FSR4 or INT8 support on GTX/NVIDIA hardware.'
        }
    }

    $json = $report | ConvertTo-Json -Depth 8
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($reportPath, $json, $utf8NoBom)
    Write-Output $json

    if ($null -ne $exitCode) {
        exit $exitCode
    }
    exit 0
}
catch {
    [Console]::Error.WriteLine(('Compile-FSR4Int8.ps1: {0}' -f $_.Exception.Message))
    exit 1
}
