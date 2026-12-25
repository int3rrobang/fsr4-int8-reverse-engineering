# SPDX-License-Identifier: MIT
# Standalone FSR 4.1.2 Lite GPU report runner (Windows PowerShell 5.1, no Python).
#
# Runs the bundled ffx_oracle.exe across the 14-case legacy matrix + 2 timing
# legs against the bundled shipping DLLs, then writes gpu_report.json
# (fsr4_gpu_verify_v1 + report_schema_version 1) and gpu_report.md next to
# this script (or -OutDir).
param(
    [string]$Target = "",
    [string]$Dll = "",
    [string]$Ref = "",
    [string]$GitSha = "",
    [string]$ReleaseTag = "",
    [int]$Warmup = 0,
    [switch]$NoStablePower,
    [string]$OutDir = ""
)

$ErrorActionPreference = 'Stop'

$ScriptDir = $PSScriptRoot
if ([string]::IsNullOrEmpty($ScriptDir)) {
    $ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
}
if ([string]::IsNullOrEmpty($OutDir)) {
    $OutDir = $ScriptDir
}
$Oracle = Join-Path $ScriptDir 'ffx_oracle.exe'

# Canonical legacy matrix (must match verify_dll.py CASES order).
$Cases = @(
    @{ name = 'std_1080_q';       render = '1280x720';  output = '1920x1080'; frames = 2;  flags = @() },
    @{ name = 'up_1080';          render = '640x360';   output = '1920x1080'; frames = 2;  flags = @() },
    @{ name = 'std_720_q';        render = '853x480';   output = '1280x720';  frames = 2;  flags = @() },
    @{ name = 'up_720';           render = '427x240';   output = '1280x720';  frames = 2;  flags = @() },
    @{ name = 'std_1055_q';       render = '1280x703';  output = '1920x1055'; frames = 2;  flags = @() },
    @{ name = 'std_1080_naa';     render = '1920x1080'; output = '1920x1080'; frames = 2;  flags = @() },
    @{ name = 'std_2160_q';       render = '1706x960';  output = '2560x1440'; frames = 2;  flags = @() },
    @{ name = 'drs_1080';         render = '1280x720';  output = '1920x1080'; frames = 2;  flags = @('--drs') },
    @{ name = 'ae_1080';          render = '1280x720';  output = '1920x1080'; frames = 2;  flags = @('--ae') },
    @{ name = 'cs_nonlin';        render = '1280x720';  output = '1920x1080'; frames = 1;  flags = @('--colorspace', '1') },
    @{ name = 'cs_srgb';          render = '1280x720';  output = '1920x1080'; frames = 1;  flags = @('--colorspace', '2') },
    @{ name = 'cs_pq';            render = '1280x720';  output = '1920x1080'; frames = 1;  flags = @('--colorspace', '3') },
    @{ name = 'std_1080_rcas';    render = '1280x720';  output = '1920x1080'; frames = 2;  flags = @('--sharpen', '0.8') },
    @{ name = 'temporal_mv_1080'; render = '1280x720';  output = '1920x1080'; frames = 16; flags = @('--mv', '4.5,-2.25') }
)

$TimingLegs = @(
    @{ name = '1080p_q'; render = '1280x720'; output = '1920x1080'; frames = 3 },
    @{ name = '720p_q';  render = '853x480';  output = '1280x720';  frames = 3 }
)

$RefMetricKeys = @(
    'mismatch_bytes', 'max_abs_diff', 'rmse', 'psnr_db', 'signed_bias',
    'p999_abs_diff', 'q_corr', 'q_resid', 'border_max_abs_diff',
    'border_p99_rel', 'border_p99_mulaw', 'border_rmse', 'interior_rmse',
    'border_max_rel', 'nan_inf_count'
)

function ConvertTo-CanonicalJsonString {
    param([string]$Value)
    if ($null -eq $Value) { return 'null' }
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append('"')
    foreach ($ch in $Value.ToCharArray()) {
        $code = [int]$ch
        switch ($code) {
            34 { [void]$sb.Append('\"') }
            92 { [void]$sb.Append('\\') }
            8  { [void]$sb.Append('\b') }
            12 { [void]$sb.Append('\f') }
            10 { [void]$sb.Append('\n') }
            13 { [void]$sb.Append('\r') }
            9  { [void]$sb.Append('\t') }
            default {
                if ($code -lt 32) { [void]$sb.Append(('\u{0:x4}' -f $code)) }
                else { [void]$sb.Append($ch) }
            }
        }
    }
    [void]$sb.Append('"')
    return $sb.ToString()
}

function Get-SuiteHash {
    param($CaseList)
    $parts = New-Object System.Collections.ArrayList
    foreach ($c in $CaseList) {
        $flagStrings = New-Object System.Collections.ArrayList
        foreach ($fl in @($c['flags'])) {
            [void]$flagStrings.Add((ConvertTo-CanonicalJsonString ([string]$fl)))
        }
        $flagJson = '[' + ($flagStrings.ToArray() -join ',') + ']'
        $part = '{"flags":' + $flagJson +
                ',"frames":' + ([int]$c['frames']) +
                ',"name":' + (ConvertTo-CanonicalJsonString ([string]$c['name'])) +
                ',"output":' + (ConvertTo-CanonicalJsonString ([string]$c['output'])) +
                ',"render":' + (ConvertTo-CanonicalJsonString ([string]$c['render'])) + '}'
        [void]$parts.Add($part)
    }
    $canon = '[' + ($parts.ToArray() -join ',') + ']'
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($canon)
        $hash = $sha.ComputeHash($bytes)
        return ([System.BitConverter]::ToString($hash) -replace '-', '').ToLowerInvariant()
    } finally {
        $sha.Dispose()
    }
}

function Test-IsNumber {
    param($Value)
    if ($null -eq $Value) { return $false }
    return ($Value -is [int] -or $Value -is [long] -or $Value -is [double] -or
            $Value -is [single] -or $Value -is [decimal])
}

function Get-FieldArray {
    param($FrameList, [string]$Key)
    $arr = New-Object System.Collections.ArrayList
    foreach ($f in @($FrameList)) {
        if ($null -ne $f) { [void]$arr.Add($f.$Key) }
    }
    return ,$arr.ToArray()
}

function Invoke-Oracle {
    param(
        [string]$OraclePath,
        [string]$DllPath,
        [string]$Render,
        [string]$Output,
        [int]$Frames,
        [string[]]$Extra,
        [string]$RefPath,
        [bool]$RequestStablePower,
        [int]$WarmupFrames
    )
    $argList = New-Object System.Collections.ArrayList
    [void]$argList.Add('--dll');    [void]$argList.Add($DllPath)
    [void]$argList.Add('--render'); [void]$argList.Add($Render)
    [void]$argList.Add('--output'); [void]$argList.Add($Output)
    [void]$argList.Add('--frames'); [void]$argList.Add([string]$Frames)
    [void]$argList.Add('--json')
    if (-not [string]::IsNullOrEmpty($RefPath)) {
        [void]$argList.Add('--ref'); [void]$argList.Add($RefPath)
    }
    if ($RequestStablePower) { [void]$argList.Add('--stable-power') }
    if ($WarmupFrames -gt 0) {
        [void]$argList.Add('--warmup'); [void]$argList.Add([string]$WarmupFrames)
    }
    if ($Extra) {
        foreach ($e in $Extra) { [void]$argList.Add([string]$e) }
    }
    $argsArray = $argList.ToArray()
    $outText = ''
    $exitCode = -1
    try {
        $outText = (& $OraclePath @argsArray 2>$null) -join "`n"
        $exitCode = $LASTEXITCODE
    } catch {
        return @{ exit_code = -1; data = $null; error = "oracle launch failed: $($_.Exception.Message)" }
    }
    $data = $null
    $errorMsg = $null
    if ([string]::IsNullOrWhiteSpace($outText)) {
        $errorMsg = 'empty oracle output'
    } else {
        try {
            $data = $outText | ConvertFrom-Json
        } catch {
            $errorMsg = 'invalid JSON from oracle'
        }
    }
    if ($null -eq $errorMsg -and ($null -eq $data -or $data.schema -ne 'ffx_oracle_v1')) {
        $errorMsg = 'unsupported oracle schema'
    }
    return @{ exit_code = $exitCode; data = $data; error = $errorMsg }
}

function Update-MetaState {
    param($State, $Data)
    if ($null -eq $Data) { return }
    if ([string]::IsNullOrEmpty($State['adapter']) -and $Data.adapter) {
        $State['adapter'] = [string]$Data.adapter
    }
    if ([string]::IsNullOrEmpty($State['pci_id']) -and $Data.pci_id) {
        $State['pci_id'] = [string]$Data.pci_id
    }
    if ([string]::IsNullOrEmpty($State['driver_version']) -and $Data.driver_version) {
        $State['driver_version'] = [string]$Data.driver_version
    }
    if ([int]$State['vram_mb'] -eq 0 -and $null -ne $Data.vram_mb) {
        $State['vram_mb'] = [int]$Data.vram_mb
    }
    if ($Data.uma -eq $true) { $State['uma'] = $true }
    if ($Data.stable_power_active -eq $true) { $State['stable_power_active'] = $true }
    if ([string]::IsNullOrEmpty($State['provider_version']) -and $Data.provider_version) {
        $State['provider_version'] = [string]$Data.provider_version
    }
    if ($null -eq $State['provider_version_id'] -and $null -ne $Data.provider_version_id) {
        $State['provider_version_id'] = $Data.provider_version_id
    }
    if ($null -ne $Data.warmup_frames) {
        $State['warmup_frames'] = [int]$Data.warmup_frames
    }
}

function Build-Case {
    param(
        [string]$Name, [string]$Render, [string]$Output, [int]$Frames, [string[]]$Flags,
        $Run, [string]$Tier, [bool]$HaveRef
    )
    $exitCode = [int]$Run.exit_code
    $data = $Run.data
    $flagsArr = @()
    if ($Flags) { $flagsArr = @($Flags) }
    if ($null -eq $data) {
        $err = $Run.error
        if ([string]::IsNullOrEmpty($err)) { $err = "oracle exit code $exitCode" }
        $failed = [ordered]@{
            name = $Name; render = $Render; output = $Output; frames = $Frames; flags = $flagsArr
            passed = $false; exit_code = $exitCode
            fnv = @(); badexp = @(); removed = @(); nz_ratio = @(); d_temp = @()
            exact = $false; tier = $Tier
            flip_mean = @(); flip_p99 = @()
            sanity_passed = $false; target_passed = $false
            sanity_error = $err; target_error = $null; error = $err
        }
        foreach ($k in $RefMetricKeys) { $failed[$k] = @() }
        return $failed
    }
    $frameList = @($data.frames)
    $haveRefFrames = ($null -ne $data.ref)
    $refFrames = @()
    if ($haveRefFrames) { $refFrames = @($data.ref.frames) }

    $exact = $true
    if ($haveRefFrames) {
        $exact = ($refFrames.Count -eq $frameList.Count)
        if ($exact) {
            foreach ($rf in $refFrames) {
                if ($rf.exact -ne $true) { $exact = $false; break }
            }
        }
    }
    $hardOk = ($exitCode -eq 0) -and ($data.ok -eq $true) -and ($frameList.Count -eq $Frames)
    if ($hardOk) {
        foreach ($fr in $frameList) {
            if ($fr.rc -ne 0 -or $fr.removed -ne 0 -or $fr.badexp -ne 0) {
                $hardOk = $false
                break
            }
        }
    }

    $sanityOk = $true
    $sanityError = $null
    $targetOk = $true
    $targetError = $null
    if ($Tier -eq 'exact') {
        if (-not $exact) {
            $sanityOk = $false; $sanityError = 'reference mismatch'
            $targetOk = $false; $targetError = 'reference mismatch'
        }
    } elseif (-not $haveRefFrames -or $refFrames.Count -ne $frameList.Count) {
        $msg = "$Tier tier requires --ref with matching frames"
        $sanityOk = $false; $sanityError = $msg
        $targetOk = $false; $targetError = $msg
    } else {
        foreach ($f in $refFrames) {
            if ($sanityOk) {
                if (-not (Test-IsNumber ($f.psnr_db)) -or [double]($f.psnr_db) -lt 38.0) {
                    $sanityOk = $false; $sanityError = 'psnr_db < 38.0'
                } elseif (-not (Test-IsNumber ($f.signed_bias)) -or [math]::Abs([double]($f.signed_bias)) -gt 0.02) {
                    $sanityOk = $false; $sanityError = '|signed_bias| > 0.02'
                } elseif (-not (Test-IsNumber ($f.q_corr)) -or [double]($f.q_corr) -lt 0.995) {
                    $sanityOk = $false; $sanityError = 'q_corr < 0.995'
                } elseif (-not (Test-IsNumber ($f.q_resid)) -or [double]($f.q_resid) -gt 0.03) {
                    $sanityOk = $false; $sanityError = 'q_resid > 0.03'
                } elseif (-not (Test-IsNumber ($f.border_rmse)) -or -not (Test-IsNumber ($f.interior_rmse)) -or
                          [double]($f.border_rmse) -gt [math]::Max(2.5 * [double]($f.interior_rmse), 0.015)) {
                    $sanityOk = $false; $sanityError = 'border_rmse > max(2.5*interior_rmse, 0.015)'
                } elseif (-not (Test-IsNumber ($f.border_max_rel)) -or [double]($f.border_max_rel) -gt 0.75) {
                    $sanityOk = $false; $sanityError = 'border_max_rel > 0.75'
                } elseif (-not (Test-IsNumber ($f.nan_inf_count)) -or [double]($f.nan_inf_count) -ne 0) {
                    $sanityOk = $false; $sanityError = 'nan_inf_count != 0'
                }
            }
            if ($targetOk) {
                if (-not (Test-IsNumber ($f.border_p99_rel)) -or [double]($f.border_p99_rel) -gt 0.04) {
                    $targetOk = $false; $targetError = 'border_p99_rel > 0.04'
                }
            }
            if (-not $sanityOk) { break }
        }
        if ($sanityOk -and $Frames -ge 4) {
            $rmse = Get-FieldArray $refFrames 'rmse'
            if ($rmse.Count -ge 2 -and (Test-IsNumber ($rmse[1])) -and (Test-IsNumber ($rmse[$rmse.Count - 1]))) {
                if ([double]($rmse[$rmse.Count - 1]) -gt [math]::Max(2.0 * [double]($rmse[1]), 5e-4)) {
                    $sanityOk = $false; $sanityError = 'temporal error amplification'
                }
            } else {
                $sanityOk = $false; $sanityError = 'temporal metrics missing'
            }
        }
    }
    $sanityOk = $sanityOk -and $hardOk
    $passed = $sanityOk -and $targetOk
    $tierError = $sanityError
    if ([string]::IsNullOrEmpty($tierError)) { $tierError = $targetError }
    $errorMsg = $Run.error
    if ([string]::IsNullOrEmpty($errorMsg)) { $errorMsg = $tierError }

    $result = [ordered]@{
        name = $Name; render = $Render; output = $Output; frames = $Frames; flags = $flagsArr
        passed = $passed; exit_code = $exitCode
        fnv = (Get-FieldArray $frameList 'fnv')
        badexp = (Get-FieldArray $frameList 'badexp')
        removed = (Get-FieldArray $frameList 'removed')
        nz_ratio = (Get-FieldArray $frameList 'nz_ratio')
        d_temp = (Get-FieldArray $frameList 'd_temp')
        exact = $exact; tier = $Tier
        flip_mean = @(); flip_p99 = @()
        sanity_passed = $sanityOk; target_passed = $targetOk
        sanity_error = $sanityError; target_error = $targetError; error = $errorMsg
    }
    foreach ($k in $RefMetricKeys) {
        $result[$k] = (Get-FieldArray $refFrames $k)
    }
    return $result
}

function Build-Timing {
    param([string]$Name, [string]$Render, [string]$Output, [int]$Frames, $Run)
    $exitCode = [int]$Run.exit_code
    $data = $Run.data
    if ($null -eq $data) {
        $err = $Run.error
        if ([string]::IsNullOrEmpty($err)) { $err = "oracle exit code $exitCode" }
        return [ordered]@{
            name = $Name; render = $Render; output = $Output; frames = $Frames
            passed = $false; exit_code = $exitCode; passes_ms = @(); total_ms = $null; error = $err
        }
    }
    $frameList = @($data.frames)
    $passesUs = @()
    if ($frameList.Count -gt 0) {
        $last = $frameList[$frameList.Count - 1]
        $passesUs = @($last.passes_us)
    }
    $passesMs = New-Object System.Collections.ArrayList
    $total = 0.0
    foreach ($v in $passesUs) {
        if ($null -ne $v) {
            $ms = [double]$v / 1000.0
            [void]$passesMs.Add([math]::Round($ms, 4))
            $total += $ms
        }
    }
    $totalVal = $null
    if ($passesMs.Count -gt 0) { $totalVal = [math]::Round($total, 4) }
    $passed = ($exitCode -eq 0) -and ($data.ok -eq $true) -and ($frameList.Count -eq $Frames)
    return [ordered]@{
        name = $Name; render = $Render; output = $Output; frames = $Frames
        passed = $passed; exit_code = $exitCode
        passes_ms = $passesMs.ToArray()
        total_ms = $totalVal
        error = $null
    }
}

function Get-Summary {
    param($CaseList)
    $psnrs = New-Object System.Collections.ArrayList
    $absdiffs = New-Object System.Collections.ArrayList
    $biases = New-Object System.Collections.ArrayList
    $qcorrs = New-Object System.Collections.ArrayList
    $bp99s = New-Object System.Collections.ArrayList
    $brmse = New-Object System.Collections.ArrayList
    foreach ($c in $CaseList) {
        foreach ($v in @($c['psnr_db'])) { if (Test-IsNumber $v) { [void]$psnrs.Add([double]$v) } }
        foreach ($v in @($c['max_abs_diff'])) { if (Test-IsNumber $v) { [void]$absdiffs.Add([double]$v) } }
        foreach ($v in @($c['signed_bias'])) { if (Test-IsNumber $v) { [void]$biases.Add([math]::Abs([double]$v)) } }
        foreach ($v in @($c['q_corr'])) { if (Test-IsNumber $v) { [void]$qcorrs.Add([double]$v) } }
        foreach ($v in @($c['border_p99_rel'])) { if (Test-IsNumber $v) { [void]$bp99s.Add([double]$v) } }
        foreach ($v in @($c['border_rmse'])) { if (Test-IsNumber $v) { [void]$brmse.Add([double]$v) } }
    }
    function Get-MinVal {
        param($List)
        if ($List.Count -gt 0) { return ($List | Measure-Object -Minimum).Minimum }
        return $null
    }
    function Get-MaxVal {
        param($List)
        if ($List.Count -gt 0) { return ($List | Measure-Object -Maximum).Maximum }
        return $null
    }
    $growth = $null
    $temporal = $null
    foreach ($c in $CaseList) {
        if ($c['name'] -eq 'temporal_mv_1080') { $temporal = $c; break }
    }
    if ($null -ne $temporal) {
        $rmse = @($temporal['rmse'])
        if ($rmse.Count -ge 2 -and (Test-IsNumber ($rmse[1])) -and (Test-IsNumber ($rmse[$rmse.Count - 1]))) {
            $growth = [double]($rmse[$rmse.Count - 1]) / [math]::Max([double]($rmse[1]), 1e-9)
        }
    }
    return [ordered]@{
        min_psnr_db = (Get-MinVal $psnrs)
        max_abs_diff = (Get-MaxVal $absdiffs)
        max_signed_bias = (Get-MaxVal $biases)
        min_q_corr = (Get-MinVal $qcorrs)
        max_border_p99_rel = (Get-MaxVal $bp99s)
        max_border_rmse = (Get-MaxVal $brmse)
        max_flip_mean = $null
        max_flip_p99 = $null
        temporal_growth_ratio = $growth
    }
}

function Get-PrimaryGpuName {
    try {
        $gpus = @(Get-CimInstance Win32_VideoController -ErrorAction Stop |
                  Where-Object { $_.Name -notmatch 'Microsoft Basic|Remote Display' })
        if ($gpus.Count -gt 0) { return ([string]$gpus[0].Name) }
    } catch {
        return ''
    }
    return ''
}

function Resolve-TargetName {
    param([string]$Value)
    $v = $Value.ToLowerInvariant()
    if ($v -eq '' -or $v -eq 'auto') {
        $gpu = Get-PrimaryGpuName
        if ($gpu -match 'Vega|GCN|Renoir|Cezanne|gfx9') { return 'vega-fast' }
        return 'generic'
    }
    if ($v -eq 'generic') { return 'generic' }
    if ($v -eq 'fp32-exact' -or $v -eq 'vega-opt' -or $v -eq 'vega_gfx9' -or $v -eq 'vega-fix') {
        return 'fp32-exact'
    }
    if ($v -eq 'vega-fast' -or $v -eq 'vega_fast') { return 'vega-fast' }
    return $v
}

function Find-BundledDll {
    param([string]$Dir, [string]$TargetName)
    $names = New-Object System.Collections.ArrayList
    [void]$names.Add($TargetName)
    if ($TargetName -eq 'fp32-exact') {
        [void]$names.Add('vega-opt')
        [void]$names.Add('vega_gfx9')
    }
    if ($TargetName -eq 'vega-fast') { [void]$names.Add('vega_fast') }
    foreach ($n in $names) {
        $candidates = @(
            (Join-Path (Join-Path (Join-Path $Dir 'dll') $n) 'amd_fidelityfx_upscaler_dx12.dll'),
            (Join-Path (Join-Path (Join-Path $Dir 'dlls') $n) 'amd_fidelityfx_upscaler_dx12.dll'),
            (Join-Path (Join-Path $Dir $n) 'amd_fidelityfx_upscaler_dx12.dll')
        )
        foreach ($p in $candidates) {
            if (Test-Path -LiteralPath $p) { return $p }
        }
    }
    return ''
}

if (-not (Test-Path -LiteralPath $Oracle)) {
    Write-Host '[fatal] ffx_oracle.exe not found next to run_report.ps1'
    exit 2
}
if ($Warmup -lt 0) { $Warmup = 0 }
$RequestStablePower = -not $NoStablePower

if ([string]::IsNullOrEmpty($Target) -and -not [string]::IsNullOrEmpty($Dll)) {
    # Custom DLL with no explicit -Target: assume exact/generic (pass -Target vega-fast to opt into the approximate ref gate).
    $targetId = 'generic'
} else {
    $targetId = Resolve-TargetName $Target
}
$dllPath = $Dll
if ([string]::IsNullOrEmpty($dllPath)) {
    $dllPath = Find-BundledDll $ScriptDir $targetId
    if ([string]::IsNullOrEmpty($dllPath)) {
        Write-Host ("[fatal] no bundled DLL for target '{0}' (expected dll\{0}\amd_fidelityfx_upscaler_dx12.dll; " -f $targetId)
        Write-Host '        pass -Target generic|fp32-exact|vega-fast or -Dll <path>)'
        exit 2
    }
}
if (-not (Test-Path -LiteralPath $dllPath)) {
    Write-Host ("[fatal] DLL not found: {0}" -f $dllPath)
    exit 2
}

$tier = 'exact'
$refPath = $Ref
if ($targetId -eq 'vega-fast') {
    $tier = 'approximate'
    if ([string]::IsNullOrEmpty($refPath)) {
        $refPath = Find-BundledDll $ScriptDir 'fp32-exact'
        if ([string]::IsNullOrEmpty($refPath)) { $refPath = Find-BundledDll $ScriptDir 'generic' }
    }
} elseif (-not [string]::IsNullOrEmpty($refPath) -and -not (Test-Path -LiteralPath $refPath)) {
    Write-Host ("[fatal] reference DLL not found: {0}" -f $refPath)
    exit 2
}
$haveRef = -not [string]::IsNullOrEmpty($refPath)
if ($haveRef -and -not (Test-Path -LiteralPath $refPath)) {
    Write-Host ("[fatal] reference DLL not found: {0}" -f $refPath)
    exit 2
}

$metaState = @{
    adapter = ''
    pci_id = ''
    driver_version = ''
    vram_mb = 0
    uma = $false
    stable_power_active = $false
    provider_version = ''
    provider_version_id = $null
    warmup_frames = $Warmup
}

# NOTE: PowerShell variable names are case-insensitive. Keep the result list
# distinct from the canonical $Cases matrix ($caseResults, not $cases).
$caseResults = New-Object System.Collections.ArrayList
$timings = New-Object System.Collections.ArrayList
$measuredFrames = 0

foreach ($c in $Cases) {
    $extra = @($c['flags'])
    if ($tier -ne 'exact') { $extra += '--report-diff' }
    $run = Invoke-Oracle -OraclePath $Oracle -DllPath $dllPath -Render $c['render'] `
        -Output $c['output'] -Frames ([int]$c['frames']) -Extra $extra -RefPath $refPath `
        -RequestStablePower $RequestStablePower -WarmupFrames $Warmup
    Update-MetaState $metaState $run.data
    $caseObj = Build-Case -Name $c['name'] -Render $c['render'] -Output $c['output'] `
        -Frames ([int]$c['frames']) -Flags @($c['flags']) -Run $run -Tier $tier -HaveRef $haveRef
    [void]$caseResults.Add($caseObj)
    $measuredFrames += @($caseObj['fnv']).Count
}

foreach ($leg in $TimingLegs) {
    $extra = @('--stages')
    if ($tier -ne 'exact') { $extra += '--report-diff' }
    $run = Invoke-Oracle -OraclePath $Oracle -DllPath $dllPath -Render $leg['render'] `
        -Output $leg['output'] -Frames ([int]$leg['frames']) -Extra $extra -RefPath $refPath `
        -RequestStablePower $RequestStablePower -WarmupFrames $Warmup
    Update-MetaState $metaState $run.data
    [void]$timings.Add((Build-Timing -Name $leg['name'] -Render $leg['render'] `
        -Output $leg['output'] -Frames ([int]$leg['frames']) -Run $run))
}

if ($RequestStablePower -and -not $metaState['stable_power_active']) {
    Write-Host '[warn] --stable-power requested but unavailable (Developer Mode off?); clocks unlocked, expect higher variance' -ForegroundColor Yellow
}

$timingsHash = [ordered]@{}
foreach ($t in $timings) { $timingsHash[$t['name']] = $t }

$matrixPassed = ($Cases.Count -gt 0) -and ($caseResults.Count -eq $Cases.Count)
$targetPassed = ($Cases.Count -gt 0) -and ($caseResults.Count -eq $Cases.Count)
foreach ($c in $caseResults) {
    if ($c['passed'] -ne $true) { $matrixPassed = $false }
    if ($c['target_passed'] -ne $true) { $targetPassed = $false }
}
$timingsPassed = ($TimingLegs.Count -gt 0) -and ($timings.Count -eq $TimingLegs.Count)
foreach ($t in $timings) {
    if ($t['passed'] -ne $true) { $timingsPassed = $false }
}
$allPassed = $matrixPassed -and $timingsPassed

if ([string]::IsNullOrEmpty($GitSha) -and $env:GITHUB_SHA) { $GitSha = $env:GITHUB_SHA }
if ([string]::IsNullOrEmpty($GitSha)) {
    try {
        $git = Get-Command git -ErrorAction SilentlyContinue
        if ($git) {
            $sha = & git -C $ScriptDir rev-parse --short HEAD 2>$null
            if ($LASTEXITCODE -eq 0 -and $sha) { $GitSha = ([string]$sha).Trim() }
        }
    } catch { }
}
if ([string]::IsNullOrEmpty($ReleaseTag) -and $env:GITHUB_REF_NAME -and $env:GITHUB_REF_NAME -match '^v') {
    $ReleaseTag = $env:GITHUB_REF_NAME
}

$osName = 'Windows'
$osVersion = [System.Environment]::OSVersion.VersionString
try {
    $osInfo = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop
    if ($osInfo.Caption) { $osName = [string]$osInfo.Caption }
    if ($osInfo.Version) { $osVersion = [string]$osInfo.Version }
} catch { }

$suiteHash = Get-SuiteHash $caseResults
$summary = Get-Summary $caseResults
$refInfo = $null
if ($haveRef) {
    $refInfo = [ordered]@{ dll = (Split-Path -Leaf $refPath); version = $null }
}

$report = [ordered]@{
    report_schema_version = 1
    schema = 'fsr4_gpu_verify_v1'
    generated_utc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    git_sha = $GitSha
    release_tag = $ReleaseTag
    target_id = $targetId
    adapter = [string]$metaState['adapter']
    pci_id = [string]$metaState['pci_id']
    driver_version = [string]$metaState['driver_version']
    vram_mb = [int]$metaState['vram_mb']
    uma = [bool]$metaState['uma']
    stable_power_active = [bool]$metaState['stable_power_active']
    warmup_frames = [int]$metaState['warmup_frames']
    measured_frames = [int]$measuredFrames
    suite_hash = $suiteHash
    environment = [ordered]@{
        os = $osName
        os_version = $osVersion
        runtime = 'native'
        dxc_version = $null
    }
    provider = [ordered]@{
        dll = (Split-Path -Leaf $dllPath)
        version = [string]$metaState['provider_version']
        version_id = $metaState['provider_version_id']
    }
    ref = $refInfo
    suite = 'legacy'
    tier = $tier
    all_passed = $allPassed
    matrix_passed = $matrixPassed
    timings_passed = $timingsPassed
    target_passed = $targetPassed
    regression_passed = $null
    baseline = $null
    summary = $summary
    cases = $caseResults.ToArray()
    timings = $timingsHash
}

# Markdown summary (mirrors validate_report.py --markdown rows + case table).
$adapterDisplay = [string]$metaState['adapter']
if ([string]::IsNullOrEmpty($adapterDisplay)) { $adapterDisplay = '(unknown)' }
$pciDisplay = [string]$metaState['pci_id']
if ([string]::IsNullOrEmpty($pciDisplay)) { $pciDisplay = '(unknown)' }
$driverDisplay = [string]$metaState['driver_version']
if ([string]::IsNullOrEmpty($driverDisplay)) { $driverDisplay = '(unknown)' }
$gitDisplay = $GitSha
if ([string]::IsNullOrEmpty($gitDisplay)) { $gitDisplay = '-' }
$releaseDisplay = $ReleaseTag
if ([string]::IsNullOrEmpty($releaseDisplay)) { $releaseDisplay = '-' }
$refDisplay = 'none'
if ($haveRef) { $refDisplay = Split-Path -Leaf $refPath }
$providerDisplay = Split-Path -Leaf $dllPath
$passedCount = 0
foreach ($c in $caseResults) { if ($c['passed'] -eq $true) { $passedCount++ } }
$timingPassCount = 0
foreach ($t in $timings) { if ($t['passed'] -eq $true) { $timingPassCount++ } }
$minPsnr = '-'
if (Test-IsNumber ($summary['min_psnr_db'])) {
    $minPsnr = ([string]([math]::Round([double]($summary['min_psnr_db']), 2))) + ' dB'
}
$maxAbs = '-'
if (Test-IsNumber ($summary['max_abs_diff'])) {
    $maxAbs = [string]([math]::Round([double]($summary['max_abs_diff']), 4))
}
$t1080 = $null
$t720 = $null
if ($timingsHash.Contains('1080p_q')) { $t1080 = $timingsHash['1080p_q']['total_ms'] }
if ($timingsHash.Contains('720p_q')) { $t720 = $timingsHash['720p_q']['total_ms'] }
$t1080s = '-'
if (Test-IsNumber ($t1080)) { $t1080s = [string]([math]::Round([double]($t1080), 3)) + ' ms' }
$t720s = '-'
if (Test-IsNumber ($t720)) { $t720s = [string]([math]::Round([double]($t720), 3)) + ' ms' }
$umaS = 'false'
if ($metaState['uma'] -eq $true) { $umaS = 'true' }
$stableS = 'false'
if ($metaState['stable_power_active'] -eq $true) { $stableS = 'true' }
$overall = 'FAIL'
if ($allPassed) { $overall = 'PASS' }

$mdLines = New-Object System.Collections.ArrayList
[void]$mdLines.Add('# FSR 4.1.2 Lite GPU report')
[void]$mdLines.Add('')
[void]$mdLines.Add('| Field | Value |')
[void]$mdLines.Add('| --- | --- |')
[void]$mdLines.Add('| Report Schema | `fsr4_gpu_verify_v1` (report_schema_version 1) |')
[void]$mdLines.Add('| Generated (UTC) | `' + $report['generated_utc'] + '` |')
[void]$mdLines.Add('| Git SHA / Release | `' + $gitDisplay + '` / `' + $releaseDisplay + '` |')
[void]$mdLines.Add('| Target | `' + $targetId + '` |')
[void]$mdLines.Add('| Adapter | `' + $adapterDisplay + '` |')
[void]$mdLines.Add('| PCI ID | `' + $pciDisplay + '` |')
[void]$mdLines.Add('| Driver | `' + $driverDisplay + '` |')
[void]$mdLines.Add('| VRAM / UMA | `' + [string]$metaState['vram_mb'] + ' MB` / `' + $umaS + '` |')
[void]$mdLines.Add('| Stable Power | `' + $stableS + '` |')
[void]$mdLines.Add('| Warmup / Measured Frames | ' + [string]$metaState['warmup_frames'] + ' / ' + [string]$measuredFrames + ' |')
[void]$mdLines.Add('| Suite Hash | `' + $suiteHash + '` |')
[void]$mdLines.Add('| OS / Runtime | `' + $osName + ' (native)` |')
[void]$mdLines.Add('| DXC | `-` |')
[void]$mdLines.Add('| Provider / Ref | `' + $providerDisplay + '` vs `' + $refDisplay + '` |')
[void]$mdLines.Add('| Accuracy Tier | `' + $tier + '` |')
[void]$mdLines.Add('| Matrix | **' + [string]$passedCount + '/' + [string]$caseResults.Count + ' PASS** |')
[void]$mdLines.Add('| Timings | **' + [string]$timingPassCount + '/' + [string]$timings.Count + ' PASS** |')
[void]$mdLines.Add('| Min PSNR / Max Abs Diff | ' + $minPsnr + ' / ' + $maxAbs + ' |')
[void]$mdLines.Add('| 1080p Quality | ' + $t1080s + ' |')
[void]$mdLines.Add('| 720p Quality | ' + $t720s + ' |')
[void]$mdLines.Add('')
[void]$mdLines.Add('## Cases')
[void]$mdLines.Add('')
[void]$mdLines.Add('| Case | Geometry | Frames | Result | Notes |')
[void]$mdLines.Add('| --- | --- | ---: | --- | --- |')
foreach ($c in $caseResults) {
    $res = 'FAIL'
    if ($c['passed'] -eq $true) { $res = 'PASS' }
    $note = ''
    if ($c['error']) { $note = ([string]$c['error']).Replace('|', '/') }
    [void]$mdLines.Add('| `' + $c['name'] + '` | ' + $c['render'] + ' -> ' + $c['output'] +
        ' | ' + [string]$c['frames'] + ' | **' + $res + '** | ' + $note + ' |')
}
[void]$mdLines.Add('')
[void]$mdLines.Add('## Per-pass GPU timings (last frame, ms)')
[void]$mdLines.Add('')
[void]$mdLines.Add('| Leg | Geometry | Total ms | Passes ms | Result |')
[void]$mdLines.Add('| --- | --- | ---: | --- | --- |')
foreach ($t in $timings) {
    $totalS = '-'
    if (Test-IsNumber ($t['total_ms'])) { $totalS = [string]([math]::Round([double]($t['total_ms']), 3)) }
    $passesS = '-'
    if (@($t['passes_ms']).Count -gt 0) {
        $passesS = ((@($t['passes_ms']) | ForEach-Object { [string]([math]::Round([double]($_), 3)) }) -join ', ')
    }
    $res = 'FAIL'
    if ($t['passed'] -eq $true) { $res = 'PASS' }
    [void]$mdLines.Add('| `' + $t['name'] + '` | ' + $t['render'] + ' -> ' + $t['output'] +
        ' | ' + $totalS + ' | ' + $passesS + ' | **' + $res + '** |')
}
[void]$mdLines.Add('')
[void]$mdLines.Add('Generated by the standalone fsr4-bench runner (no Python). Overall: **' + $overall + '**.')

if (-not (Test-Path -LiteralPath $OutDir)) {
    New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
}
$jsonPath = Join-Path $OutDir 'gpu_report.json'
$mdPath = Join-Path $OutDir 'gpu_report.md'
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($jsonPath, (ConvertTo-Json -InputObject $report -Depth 12), $utf8NoBom)
[System.IO.File]::WriteAllText($mdPath, (($mdLines.ToArray()) -join "`n") + "`n", $utf8NoBom)

Write-Host ("adapter: {0}  target: {1}  tier: {2}" -f $adapterDisplay, $targetId, $tier)
Write-Host ("matrix: {0}/{1} passed  timings: {2}/{3} passed" -f $passedCount, $caseResults.Count, $timingPassCount, $timings.Count)
Write-Host ("overall: {0}" -f $overall)
Write-Host ("report: {0}" -f $jsonPath)
Write-Host ("summary: {0}" -f $mdPath)
Write-Host 'Please paste gpu_report.md into a new GitHub Issue at https://github.com/int3rrobang/fsr4-int8-reverse-engineering/issues'
exit 0
