[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][ValidateNotNullOrEmpty()][string]$InputRoot,
    [string]$OutFile,
    [ValidateRange(0.0, 2147483647.0)][double]$IncludeWarmupSeconds = 0
)

# PresentMon 2.x names the displayed interval `DisplayedTime` and the application interval
# `FrameTime`; older v1/v2 spellings (MsBetweenDisplayChange, DisplayedFrameTime,
# MsDisplayedFrameTime, DisplayFrameTime, MsBetweenPresents, ApplicationFrameTime,
# PresentFrameTime) are recognized as well. Frame time selection is deliberate: displayed
# frame intervals win, then application present intervals. Frame percentiles use
# nearest-rank (ceil(n * p)) over ascending frame times; 1%/0.1% lows are 1000 divided by
# p99/p99.9 frame time, respectively (the slowest-frame convention).
# Runs contribute comparison metrics only when their manifest reports a completed capture,
# the manifest carries qualified provider/artifact-hash/config/model/module evidence, and
# the observed sample span/count clears the coverage minimum (>=80% of requested duration,
# >=120 frames). Incomplete, evidence-free, or coverage-failing runs retain evidence and
# warnings but expose null performance.
Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

function Resolve-FullPath([string]$Path) {
    try { return (Resolve-Path -LiteralPath $Path -ErrorAction Stop).Path } catch { return [IO.Path]::GetFullPath($Path) }
}

function Get-PropertyValue([object]$Object, [string[]]$Names) {
    if ($null -eq $Object) { return $null }
    foreach ($name in $Names) {
        foreach ($property in @($Object.PSObject.Properties)) {
            if ($property.Name -ieq $name) { return $property.Value }
        }
    }
    return $null
}

function Get-ColumnName([object[]]$Rows, [string[]]$Candidates) {
    if ($Rows.Count -eq 0) { return $null }
    foreach ($candidate in $Candidates) {
        foreach ($property in @($Rows[0].PSObject.Properties)) {
            if (($property.Name -replace '[^a-zA-Z0-9]', '').ToLowerInvariant() -eq $candidate) { return $property.Name }
        }
    }
    return $null
}

function Convert-Number([object]$Value) {
    if ($null -eq $Value) { return $null }
    $text = ([string]$Value).Trim()
    if ([string]::IsNullOrWhiteSpace($text) -or $text -match '^(?i:n/?a|not supported|unknown)$') { return $null }
    $number = 0.0
    if ([double]::TryParse($text, [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$number)) { return $number }
    $match = [regex]::Match($text, '[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')
    if ($match.Success -and [double]::TryParse($match.Value, [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$number)) { return $number }
    return $null
}

function Convert-Boolean([object]$Value) {
    if ($null -eq $Value) { return $null }
    $text = ([string]$Value).Trim().ToLowerInvariant()
    if ($text -in @('1', 'true', 'yes', 'y')) { return $true }
    if ($text -in @('0', 'false', 'no', 'n')) { return $false }
    return $null
}

function Get-Percentile([double[]]$Values, [double]$Percent) {
    if ($null -eq $Values -or $Values.Count -eq 0) { return $null }
    $sorted = @($Values | Sort-Object)
    $index = [int][Math]::Ceiling($sorted.Count * $Percent) - 1
    if ($index -lt 0) { $index = 0 }
    if ($index -ge $sorted.Count) { $index = $sorted.Count - 1 }
    return [double]$sorted[$index]
}

function Get-Mean([double[]]$Values) {
    if ($null -eq $Values -or $Values.Count -eq 0) { return $null }
    $sum = 0.0; foreach ($value in $Values) { $sum += $value }; return $sum / $Values.Count
}

function Get-PopulationStdev([double[]]$Values) {
    if ($null -eq $Values -or $Values.Count -eq 0) { return $null }
    $mean = Get-Mean $Values
    $sum = 0.0; foreach ($value in $Values) { $delta = $value - $mean; $sum += $delta * $delta }
    return [Math]::Sqrt($sum / $Values.Count)
}

function Get-Maximum([double[]]$Values) {
    if ($null -eq $Values -or $Values.Count -eq 0) { return $null }
    $max = $Values[0]
    foreach ($value in $Values) { if ($value -gt $max) { $max = $value } }
    return [double]$max
}

function Get-Distribution([double[]]$Values) {
    if ($null -eq $Values -or $Values.Count -eq 0) { return $null }
    return [ordered]@{
        count = $Values.Count
        max = Get-Maximum $Values
        median = Get-Percentile $Values 0.5
        p95 = Get-Percentile $Values 0.95
        p99 = Get-Percentile $Values 0.99
        p99_9 = Get-Percentile $Values 0.999
    }
}

function Add-Warning([System.Collections.ArrayList]$Warnings, [string]$Code, [string]$Message, [string]$Path) {
    [void]$Warnings.Add([ordered]@{ code = $Code; message = $Message; path = $Path })
}

function Test-EvidencePath([string]$Path) {
    if ([string]::IsNullOrWhiteSpace($Path)) { return $false }
    foreach ($segment in ($Path -split '[.\[]')) {
        if ($segment -match '(?i)^schema') { return $false }
    }
    return [bool]($Path -match '(?i)(provider|hash|sha256|checksum|config|model|module)')
}

function Get-ManifestEvidence([object]$Manifest) {
    $evidence = New-Object System.Collections.ArrayList
    function Visit-Evidence([object]$Value, [string]$Path, [int]$Depth) {
        if ($null -eq $Value -or $Depth -gt 8) { return }
        if ($Value -is [string] -or $Value -is [ValueType]) {
            if (Test-EvidencePath $Path) { [void]$evidence.Add([ordered]@{ path = $Path; value = $Value }) }
            return
        }
        if ($Value -is [System.Collections.IEnumerable] -and -not ($Value -is [PSCustomObject])) {
            $index = 0
            foreach ($item in $Value) { Visit-Evidence $item ($Path + '[' + $index + ']') ($Depth + 1); $index++ }
            return
        }
        foreach ($property in @($Value.PSObject.Properties)) { Visit-Evidence $property.Value ($Path + '.' + $property.Name) ($Depth + 1) }
    }
    Visit-Evidence $Manifest 'manifest' 0
    return @($evidence)
}

function Get-NvidiaSummary([string]$Path, [System.Collections.ArrayList]$Warnings) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $null }
    try { $rows = @(Import-Csv -LiteralPath $Path -ErrorAction Stop) } catch { Add-Warning $Warnings 'NVIDIA_SMI_CSV_UNREADABLE' $_.Exception.Message $Path; return $null }
    if ($rows.Count -eq 0) { Add-Warning $Warnings 'NVIDIA_SMI_CSV_EMPTY' 'nvidia-smi CSV contains no samples.' $Path; return $null }
    $fields = [ordered]@{
        utilizationPercent = @('utilizationgpu', 'gpuutilization', 'utilizationgpupercent')
        graphicsClockMHz = @('clocksgr', 'graphicsclock', 'graphicsclockmhz', 'clocksgraphics')
        memoryClockMHz = @('clocksmem', 'memoryclock', 'memoryclockmhz')
        powerW = @('powerdraw', 'powerdraww', 'powerdrawwatts')
        temperatureC = @('temperaturegpu', 'gputemperature', 'temperaturec')
        memoryUsedMiB = @('memoryused', 'memoryusedmib', 'usedmemory')
        memoryTotalMiB = @('memorytotal', 'memorytotalmib', 'totalmemory')
    }
    $result = [ordered]@{ source = $Path; sampleCount = $rows.Count; metrics = [ordered]@{} }
    $timestampColumn = Get-ColumnName $rows @('timestamputc', 'timestamp', 'time', 'timeutc')
    foreach ($name in $fields.Keys) {
        $column = Get-ColumnName $rows $fields[$name]
        if ($null -eq $column) { continue }
        $values = New-Object System.Collections.ArrayList
        $timestamps = New-Object System.Collections.ArrayList
        $rowIndex = 0
        foreach ($row in $rows) {
            $rowIndex++
            $value = Convert-Number (Get-PropertyValue $row @($column))
            if ($null -ne $value) {
                [void]$values.Add([double]$value)
                [void]$timestamps.Add($(if ($null -ne $timestampColumn) { [string](Get-PropertyValue $row @($timestampColumn)) } else { $null }))
            }
        }
        if ($values.Count -gt 0) {
            $distribution = Get-Distribution ([double[]]$values.ToArray()); $distribution['column'] = $column; $result.metrics[$name] = $distribution
            if ($name -eq 'memoryUsedMiB') {
                $maxValue = Get-Maximum ([double[]]$values.ToArray())
                $peakIndex = -1
                for ($i = 0; $i -lt $values.Count; $i++) { if ([double]$values[$i] -eq $maxValue) { $peakIndex = $i; break } }
                $result.memoryPeakMiB = [ordered]@{
                    valueMiB = $maxValue
                    row = if ($peakIndex -ge 0) { $peakIndex + 1 } else { $null }
                    timestamp = if ($peakIndex -ge 0 -and -not [string]::IsNullOrWhiteSpace([string]$timestamps[$peakIndex])) { [string]$timestamps[$peakIndex] } else { $null }
                }
            }
        }
    }
    if ($result.metrics.Count -eq 0) { Add-Warning $Warnings 'NVIDIA_SMI_COLUMNS_UNRECOGNIZED' 'nvidia-smi CSV had no recognized utilization, clock, power, temperature, or memory columns.' $Path }
    return $result
}

function Get-PresentMonSummary([string]$Path, [double]$WarmupSeconds, [System.Collections.ArrayList]$Warnings, [double]$RequestedDurationSeconds = -1, [double]$ManifestDurationSeconds = -1) {
    $MinimumCoverageRatio = 0.8
    $MinimumFrameCount = 120
    try { $rows = @(Import-Csv -LiteralPath $Path -ErrorAction Stop) } catch { Add-Warning $Warnings 'PRESENTMON_CSV_UNREADABLE' $_.Exception.Message $Path; return $null }
    if ($rows.Count -eq 0) { Add-Warning $Warnings 'PRESENTMON_CSV_EMPTY' 'PresentMon CSV contains no rows.' $Path; return $null }
    $displayColumn = Get-ColumnName $rows @('displayedtime', 'msbetweendisplaychange', 'displayedframetime', 'msdisplayedframetime', 'displayframetime')
    $applicationColumn = Get-ColumnName $rows @('frametime', 'msbetweenpresents', 'applicationframetime', 'presentframetime')
    $metricColumn = $null; $metricKind = $null
    foreach ($candidate in @([ordered]@{ column = $displayColumn; kind = 'displayed'; precedence = 1 }, [ordered]@{ column = $applicationColumn; kind = 'application'; precedence = 2 })) {
        if ($null -eq $candidate.column) { continue }
        $usable = $false
        foreach ($row in $rows) { $number = Convert-Number (Get-PropertyValue $row @($candidate.column)); if ($null -ne $number -and $number -gt 0) { $usable = $true; break } }
        if ($usable) { $metricColumn = $candidate.column; $metricKind = $candidate.kind; break }
    }
    if ($null -eq $metricColumn) { Add-Warning $Warnings 'PRESENTMON_FRAME_TIME_UNAVAILABLE' 'No recognized usable displayed or application frame-time column was found.' $Path; return $null }
    $timeColumn = Get-ColumnName $rows @('timeinseconds', 'time', 'qpctime')
    $droppedColumn = Get-ColumnName $rows @('dropped', 'isdropped', 'wasdropped')
    $displayedFlagColumn = Get-ColumnName $rows @('displayed', 'isdisplayed', 'wasdisplayed')
    $gpuBusyColumn = Get-ColumnName $rows @('msgpubusy', 'gpubusyms', 'gpubusy')
    $firstTime = $null
    if ($null -ne $timeColumn) { foreach ($row in $rows) { $time = Convert-Number (Get-PropertyValue $row @($timeColumn)); if ($null -ne $time) { $firstTime = $time; break } } }
    if ($WarmupSeconds -gt 0 -and $null -eq $firstTime) { Add-Warning $Warnings 'WARMUP_NOT_APPLIED' 'Warmup exclusion requested but the CSV has no usable time column.' $Path }
    $frames = New-Object System.Collections.ArrayList; $gpuBusy = New-Object System.Collections.ArrayList
    $excludedDropped = 0; $excludedNonDisplayed = 0; $excludedWarmup = 0; $invalidMetric = 0
    $minTime = $null; $maxTime = $null
    foreach ($row in $rows) {
        if ($null -ne $droppedColumn -and (Convert-Boolean (Get-PropertyValue $row @($droppedColumn))) -eq $true) { $excludedDropped++; continue }
        if ($null -ne $displayedFlagColumn -and (Convert-Boolean (Get-PropertyValue $row @($displayedFlagColumn))) -eq $false) { $excludedNonDisplayed++; continue }
        if ($null -ne $firstTime -and $WarmupSeconds -gt 0) { $time = Convert-Number (Get-PropertyValue $row @($timeColumn)); if ($null -eq $time -or ($time - $firstTime) -lt $WarmupSeconds) { $excludedWarmup++; continue } }
        if ($null -ne $timeColumn) {
            $time = Convert-Number (Get-PropertyValue $row @($timeColumn))
            if ($null -ne $time) { if ($null -eq $minTime -or $time -lt $minTime) { $minTime = $time }; if ($null -eq $maxTime -or $time -gt $maxTime) { $maxTime = $time } }
        }
        $frameTime = Convert-Number (Get-PropertyValue $row @($metricColumn))
        if ($null -eq $frameTime -or $frameTime -le 0) { $invalidMetric++; continue }
        [void]$frames.Add([double]$frameTime)
        if ($null -ne $gpuBusyColumn) { $busy = Convert-Number (Get-PropertyValue $row @($gpuBusyColumn)); if ($null -ne $busy -and $busy -ge 0) { [void]$gpuBusy.Add([double]$busy) } }
    }
    if ($frames.Count -eq 0) { Add-Warning $Warnings 'PRESENTMON_NO_VALID_FRAMES' 'All frame-time samples were missing, non-positive, excluded, dropped, or non-displayed.' $Path; return $null }
    $frameValues = [double[]]$frames.ToArray(); $sumMs = 0.0; foreach ($frame in $frameValues) { $sumMs += $frame }
    $p99 = Get-Percentile $frameValues 0.99; $p999 = Get-Percentile $frameValues 0.999
    $hitch333 = 0; $hitch50 = 0; $hitch100 = 0
    foreach ($frame in $frameValues) { if ($frame -gt 33.3) { $hitch333++ }; if ($frame -gt 50.0) { $hitch50++ }; if ($frame -gt 100.0) { $hitch100++ } }
    $observedSpanSeconds = if ($null -ne $minTime -and $null -ne $maxTime) { $maxTime - $minTime } else { $sumMs / 1000.0 }
    $expectedDurationSeconds = if ($RequestedDurationSeconds -gt 0) { $RequestedDurationSeconds } elseif ($ManifestDurationSeconds -gt 0) { $ManifestDurationSeconds } else { -1.0 }
    $coverageRatio = if ($expectedDurationSeconds -gt 0) { $observedSpanSeconds / $expectedDurationSeconds } else { $null }
    $coverage = [ordered]@{
        observedSpanSeconds = $observedSpanSeconds
        requestedDurationSeconds = if ($RequestedDurationSeconds -gt 0) { $RequestedDurationSeconds } else { $null }
        manifestActualDurationSeconds = if ($ManifestDurationSeconds -gt 0) { $ManifestDurationSeconds } else { $null }
        expectedDurationSeconds = if ($expectedDurationSeconds -gt 0) { $expectedDurationSeconds } else { $null }
        coverageRatio = $coverageRatio
        minimumCoverageRatio = $MinimumCoverageRatio
        minimumFrameCount = $MinimumFrameCount
        frameCount = $frameValues.Count
    }
    $valid = $true
    if ($expectedDurationSeconds -le 0) {
        $valid = $false
        Add-Warning $Warnings 'PRESENTMON_DURATION_UNSPECIFIED' 'No requested or manifest-observed capture duration was available, so the observed sample span cannot be validated against a defensible minimum.' $Path
    } elseif ($null -eq $coverageRatio -or $coverageRatio -lt $MinimumCoverageRatio) {
        $valid = $false
        Add-Warning $Warnings 'PRESENTMON_COVERAGE_INSUFFICIENT' ('Observed sample span {0:N1}s covers {1:P0} of the expected {2:N1}s; minimum is {3:P0}. Performance metrics are suppressed.' -f $observedSpanSeconds, $coverageRatio, $expectedDurationSeconds, $MinimumCoverageRatio) $Path
    } elseif ($frameValues.Count -lt $MinimumFrameCount) {
        $valid = $false
        Add-Warning $Warnings 'PRESENTMON_COVERAGE_INSUFFICIENT' ('Observed frame count {0} is below the minimum of {1}. Performance metrics are suppressed.' -f $frameValues.Count, $MinimumFrameCount) $Path
    }
    return [ordered]@{
        source = $Path
        valid = [bool]$valid
        coverage = $coverage
        metric = [ordered]@{ column = $metricColumn; kind = $metricKind; precedence = if ($metricKind -eq 'displayed') { 'displayed: DisplayedTime/MsBetweenDisplayChange/displayed frame-time; application fallback: FrameTime/MsBetweenPresents/application frame-time' } else { 'application: FrameTime/MsBetweenPresents/application frame-time (no usable displayed metric)' } }
        frameCount = $frameValues.Count
        durationSeconds = $sumMs / 1000.0
        averageFps = if ($sumMs -gt 0) { 1000.0 * $frameValues.Count / $sumMs } else { $null }
        lowFps = [ordered]@{ onePercent = if ($null -ne $p99 -and $p99 -gt 0) { 1000.0 / $p99 } else { $null }; pointOnePercent = if ($null -ne $p999 -and $p999 -gt 0) { 1000.0 / $p999 } else { $null }; convention = '1000 / nearest-rank p99 or p99.9 frame time' }
        frameTimeMs = [ordered]@{ median = Get-Percentile $frameValues 0.5; p95 = Get-Percentile $frameValues 0.95; p99 = $p99; p99_9 = $p999; stdev = Get-PopulationStdev $frameValues; percentileMethod = 'nearest-rank: sorted[ceil(n*p)-1], clamped for tiny samples' }
        hitches = [ordered]@{ over33_3ms = $hitch333; over50ms = $hitch50; over100ms = $hitch100 }
        gpuBusyMs = Get-Distribution ([double[]]$gpuBusy.ToArray())
        exclusions = [ordered]@{ dropped = $excludedDropped; nonDisplayed = $excludedNonDisplayed; warmup = $excludedWarmup; invalidMetric = $invalidMetric; warmupSecondsRequested = $WarmupSeconds; droppedColumn = $droppedColumn; displayedColumn = $displayedFlagColumn; timeColumn = $timeColumn }
    }
}

$input = Resolve-FullPath $InputRoot
if (-not (Test-Path -LiteralPath $input -PathType Container)) { throw "InputRoot does not exist or is not a directory: $input" }
if ([string]::IsNullOrWhiteSpace($OutFile)) { $output = Join-Path $input 'fsr4-game-run-summary.json' } else { $output = Resolve-FullPath $OutFile }
$outputParent = Split-Path -Parent $output
if (-not [string]::IsNullOrWhiteSpace($outputParent)) { [IO.Directory]::CreateDirectory($outputParent) | Out-Null }
$csvOutput = [IO.Path]::ChangeExtension($output, '.csv')

$topWarnings = New-Object System.Collections.ArrayList
$runResults = New-Object System.Collections.ArrayList
$manifestFiles = @(); try { $manifestFiles = @(Get-ChildItem -LiteralPath $input -Filter 'manifest.json' -File -Recurse -ErrorAction Stop | Sort-Object FullName) } catch { throw "Cannot enumerate manifests below ${input}: $($_.Exception.Message)" }
if ($manifestFiles.Count -eq 0) { Add-Warning $topWarnings 'NO_MANIFESTS_FOUND' 'No manifest.json files were found under InputRoot.' $input }
$manifestDirectories = @{}
foreach ($manifestFile in $manifestFiles) {
    $runWarnings = New-Object System.Collections.ArrayList
    $runDirectory = $manifestFile.DirectoryName; $manifestDirectories[$runDirectory.ToLowerInvariant()] = $true
    $manifest = $null
    try { $manifest = [IO.File]::ReadAllText($manifestFile.FullName, [Text.Encoding]::UTF8) | ConvertFrom-Json -ErrorAction Stop } catch { Add-Warning $runWarnings 'MANIFEST_UNREADABLE' $_.Exception.Message $manifestFile.FullName }
    $runStatus = if ($null -ne $manifest) { Get-PropertyValue $manifest @('status') } else { $null }
    $captureObject = if ($null -ne $manifest) { Get-PropertyValue $manifest @('capture') } else { $null }
    $captureStatus = if ($null -ne $captureObject) { Get-PropertyValue $captureObject @('status') } else { $null }
    $failure = if ($null -ne $manifest) { Get-PropertyValue $manifest @('failure') } else { $null }
    $completed = ($null -ne $manifest -and ($runStatus -eq 'completed' -or $captureStatus -eq 'completed'))
    $completion = [ordered]@{ completed = [bool]$completed; manifestStatus = $runStatus; captureStatus = $captureStatus; failure = $failure }
    if (-not $completed) {
        $statusText = if ([string]::IsNullOrWhiteSpace([string]$runStatus)) { 'unknown' } else { [string]$runStatus }
        $captureText = if ([string]::IsNullOrWhiteSpace([string]$captureStatus)) { 'unknown' } else { [string]$captureStatus }
        Add-Warning $runWarnings 'RUN_NOT_COMPLETED' ("Run is not a completed capture (manifest status '{0}', capture status '{1}'); evidence is retained but performance metrics are null." -f $statusText, $captureText) $manifestFile.FullName
    }
    $requestedDurationSeconds = -1.0; $manifestDurationSeconds = -1.0
    if ($null -ne $manifest) {
        $parameters = Get-PropertyValue $manifest @('parameters')
        $requested = Convert-Number (Get-PropertyValue $parameters @('durationSeconds'))
        if ($null -ne $requested -and $requested -gt 0) { $requestedDurationSeconds = [double]$requested }
        $timestamps = Get-PropertyValue $manifest @('timestamps')
        $startedText = [string](Get-PropertyValue $timestamps @('captureStartedUtc'))
        $endedText = [string](Get-PropertyValue $timestamps @('captureEndedUtc'))
        if (-not [string]::IsNullOrWhiteSpace($startedText) -and -not [string]::IsNullOrWhiteSpace($endedText)) {
            $startedUtc = [DateTime]::MinValue; $endedUtc = [DateTime]::MinValue
            if ([DateTime]::TryParse($startedText, [Globalization.CultureInfo]::InvariantCulture, [Globalization.DateTimeStyles]::RoundtripKind, [ref]$startedUtc) -and [DateTime]::TryParse($endedText, [Globalization.CultureInfo]::InvariantCulture, [Globalization.DateTimeStyles]::RoundtripKind, [ref]$endedUtc)) {
                $manifestDurationSeconds = [double]($endedUtc - $startedUtc).TotalSeconds
            }
        }
    }
    $evidence = if ($null -ne $manifest) { Get-ManifestEvidence $manifest } else { @() }
    if ($evidence.Count -eq 0) { Add-Warning $runWarnings 'MANIFEST_CONFIG_EVIDENCE_UNAVAILABLE' 'No provider/artifact-hash/config/model/module evidence was readable from manifest; the run cannot be verified as a comparable completed cell, so performance metrics are null.' $manifestFile.FullName }
    $comparable = ($completed -and $evidence.Count -gt 0)
    $presentMonFiles = @(); try { $presentMonFiles = @(Get-ChildItem -LiteralPath $runDirectory -File -ErrorAction Stop | Where-Object { $_.Name -match '(?i)^presentmon(?:[-_].+)?\.csv$' } | Sort-Object Name) } catch { Add-Warning $runWarnings 'RUN_DIRECTORY_UNREADABLE' $_.Exception.Message $runDirectory }
    if ($presentMonFiles.Count -eq 0) { Add-Warning $runWarnings 'PRESENTMON_CSV_MISSING' 'No PresentMon CSV named presentmon*.csv exists beside this manifest.' $runDirectory }
    $presentMon = $null
    if ($presentMonFiles.Count -gt 0) {
        if ($comparable) { $presentMon = Get-PresentMonSummary $presentMonFiles[0].FullName $IncludeWarmupSeconds $runWarnings $requestedDurationSeconds $manifestDurationSeconds }
        if ($presentMonFiles.Count -gt 1) { Add-Warning $runWarnings 'MULTIPLE_PRESENTMON_CSVS' ('Using lexically first PresentMon CSV: ' + $presentMonFiles[0].Name) $runDirectory }
    }
    $smiFiles = @(); try { $smiFiles = @(Get-ChildItem -LiteralPath $runDirectory -File -ErrorAction Stop | Where-Object { $_.Name -match '(?i)^nvidia-smi(?:[-_].+)?\.csv$' } | Sort-Object Name) } catch { }
    $nvidia = $null
    if ($smiFiles.Count -gt 0) { if ($comparable) { $nvidia = Get-NvidiaSummary $smiFiles[0].FullName $runWarnings }; if ($smiFiles.Count -gt 1) { Add-Warning $runWarnings 'MULTIPLE_NVIDIA_SMI_CSVS' ('Using lexically first nvidia-smi CSV: ' + $smiFiles[0].Name) $runDirectory } } else { Add-Warning $runWarnings 'NVIDIA_SMI_CSV_MISSING' 'No nvidia-smi CSV named nvidia-smi*.csv exists beside this manifest.' $runDirectory }
    $label = Get-PropertyValue $manifest @('label', 'runLabel', 'name')
    if ([string]::IsNullOrWhiteSpace([string]$label)) { $label = $manifestFile.Directory.Name; Add-Warning $runWarnings 'MANIFEST_LABEL_MISSING' 'Manifest did not provide a caller label; directory name is used only as an identifier.' $manifestFile.FullName }
    [void]$runResults.Add([ordered]@{ label = [string]$label; runDirectory = $runDirectory; manifestPath = $manifestFile.FullName; manifest = $manifest; completion = $completion; evidence = @($evidence); presentMon = $presentMon; nvidiaSmi = $nvidia; warnings = @($runWarnings) })
}

$orphanPresentMon = @(); try { $orphanPresentMon = @(Get-ChildItem -LiteralPath $input -File -Recurse -ErrorAction Stop | Where-Object { $_.Name -match '(?i)^presentmon(?:[-_].+)?\.csv$' -and -not $manifestDirectories.ContainsKey($_.DirectoryName.ToLowerInvariant()) } | Sort-Object FullName) } catch { }
foreach ($file in $orphanPresentMon) { Add-Warning $topWarnings 'ORPHAN_PRESENTMON_CSV' 'PresentMon CSV has no manifest.json in the same directory and was not summarized as a run.' $file.FullName }

$orderedRuns = @($runResults | Sort-Object @{ Expression = { $_.label } }, @{ Expression = { $_.runDirectory } })
$report = [ordered]@{ schemaVersion = 1; report = 'FSR4 game-run comparison'; inputRoot = $input; includeWarmupSeconds = $IncludeWarmupSeconds; percentileMethod = 'nearest-rank: sorted[ceil(n*p)-1], clamped to valid index'; frameTimePrecedence = @('displayed: DisplayedTime, MsBetweenDisplayChange, DisplayedFrameTime, MsDisplayedFrameTime, DisplayFrameTime', 'application fallback: FrameTime, MsBetweenPresents, ApplicationFrameTime, PresentFrameTime'); coveragePolicy = 'Runs contribute comparison metrics only when the manifest reports a completed capture, qualified provider/artifact-hash/config/model/module evidence is present, and the observed sample span covers at least 80% of the requested (or manifest-observed) capture duration with at least 120 frames; otherwise performance is null and a blocking warning is emitted.'; evidencePolicy = 'Evidence qualification is restricted to explicit provider, artifact hash (sha256/checksum), config, model, and module paths; schema and general version fields are excluded.'; runs = $orderedRuns; warnings = @($topWarnings) }
$json = $report | ConvertTo-Json -Depth 30
[IO.File]::WriteAllText($output, $json, (New-Object Text.UTF8Encoding($false)))

$comparison = foreach ($run in $orderedRuns) {
    $pm = $run.presentMon; $gpu = $run.nvidiaSmi
    $pmValid = ($null -ne $pm -and $null -ne $pm.valid -and [bool]$pm.valid)
    if (-not $pmValid) { $pm = $null }
    [PSCustomObject][ordered]@{
        Label = $run.label
        RunDirectory = $run.runDirectory
        RunCompleted = [bool]$run.completion.completed
        PerformanceValid = $pmValid
        FrameMetric = if ($null -ne $pm) { $pm.metric.column } else { $null }
        FrameMetricKind = if ($null -ne $pm) { $pm.metric.kind } else { $null }
        Frames = if ($null -ne $pm) { $pm.frameCount } else { $null }
        DurationSeconds = if ($null -ne $pm) { $pm.durationSeconds } else { $null }
        AverageFps = if ($null -ne $pm) { $pm.averageFps } else { $null }
        OnePercentLowFps = if ($null -ne $pm) { $pm.lowFps.onePercent } else { $null }
        PointOnePercentLowFps = if ($null -ne $pm) { $pm.lowFps.pointOnePercent } else { $null }
        P50FrameMs = if ($null -ne $pm) { $pm.frameTimeMs.median } else { $null }
        P95FrameMs = if ($null -ne $pm) { $pm.frameTimeMs.p95 } else { $null }
        P99FrameMs = if ($null -ne $pm) { $pm.frameTimeMs.p99 } else { $null }
        P99_9FrameMs = if ($null -ne $pm) { $pm.frameTimeMs.p99_9 } else { $null }
        StdevFrameMs = if ($null -ne $pm) { $pm.frameTimeMs.stdev } else { $null }
        HitchesOver33_3Ms = if ($null -ne $pm) { $pm.hitches.over33_3ms } else { $null }
        HitchesOver50Ms = if ($null -ne $pm) { $pm.hitches.over50ms } else { $null }
        HitchesOver100Ms = if ($null -ne $pm) { $pm.hitches.over100ms } else { $null }
        GpuBusyMedianMs = if ($null -ne $pm -and $null -ne $pm.gpuBusyMs) { $pm.gpuBusyMs.median } else { $null }
        GpuBusyP95Ms = if ($null -ne $pm -and $null -ne $pm.gpuBusyMs) { $pm.gpuBusyMs.p95 } else { $null }
        GpuUtilizationMedianPercent = if ($null -ne $gpu -and $gpu.metrics.Contains('utilizationPercent')) { $gpu.metrics.utilizationPercent.median } else { $null }
        GraphicsClockMedianMHz = if ($null -ne $gpu -and $gpu.metrics.Contains('graphicsClockMHz')) { $gpu.metrics.graphicsClockMHz.median } else { $null }
        PowerMedianW = if ($null -ne $gpu -and $gpu.metrics.Contains('powerW')) { $gpu.metrics.powerW.median } else { $null }
        TemperatureMedianC = if ($null -ne $gpu -and $gpu.metrics.Contains('temperatureC')) { $gpu.metrics.temperatureC.median } else { $null }
        MemoryUsedMedianMiB = if ($null -ne $gpu -and $gpu.metrics.Contains('memoryUsedMiB')) { $gpu.metrics.memoryUsedMiB.median } else { $null }
        MemoryPeakMiB = if ($null -ne $gpu -and $null -ne $gpu.memoryPeakMiB) { $gpu.memoryPeakMiB.valueMiB } else { $null }
        WarningCount = @($run.warnings).Count
    }
}
$comparison | Export-Csv -LiteralPath $csvOutput -NoTypeInformation -Encoding UTF8
Write-Verbose ('JSON comparison written to ' + $output)
Write-Verbose ('CSV comparison written to ' + $csvOutput)
