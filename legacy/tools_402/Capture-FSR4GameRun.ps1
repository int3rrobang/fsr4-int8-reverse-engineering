[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][ValidateNotNullOrEmpty()][string]$Label,
    [string]$ProcessName = 'Cyberpunk2077.exe',
    [Nullable[int]]$ProcessId,
    [ValidateRange(1, 86400)][int]$DurationSeconds = 60,
    [ValidateRange(0, 86400)][int]$WarmupSeconds = 30,
    [string]$OutputRoot = (Join-Path ([IO.Path]::GetTempPath()) 'FSR4GameRuns'),
    [string]$PresentMonPath = 'presentmon',
    [string]$NvidiaSmiPath,
    [ValidateNotNullOrEmpty()][string]$NvidiaGpuId = '0',
    [string]$OptiScalerDirectory,
    [string]$ExpectedProviderHash,
    [switch]$Preflight
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
$processWaitTimeoutSeconds = 600
$nvidiaHeaders = @('timestampUtc','index','uuid','name','driverVersion','graphicsClockMHz','memoryClockMHz','gpuUtilizationPercent','memoryUtilizationPercent','powerDrawWatts','temperatureCelsius','memoryUsedMiB','memoryTotalMiB')
$nvidiaQuery = 'index,uuid,name,driver_version,clocks.current.graphics,clocks.current.memory,utilization.gpu,utilization.memory,power.draw,temperature.gpu,memory.used,memory.total'

function Get-UtcTimestamp { [DateTime]::UtcNow.ToString('o') }
function Get-CanonicalPath([string]$Path) { [IO.Path]::GetFullPath($Path) }
function Test-PathInside([string]$ChildPath, [string]$ParentPath) {
    $child = (Get-CanonicalPath $ChildPath).TrimEnd([char[]]'\\/')
    $parent = (Get-CanonicalPath $ParentPath).TrimEnd([char[]]'\\/')
    if ($child.Equals($parent, [StringComparison]::OrdinalIgnoreCase)) { return $true }
    $child.StartsWith($parent + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)
}
function Resolve-Executable([string]$Value, [string]$Description, [bool]$Required) {
    $result = [ordered]@{ requested=$Value; resolvedPath=$null; status='unknown'; message=$null; versionInfo=$null }
    if ([string]::IsNullOrWhiteSpace($Value)) {
        if ($Required) { throw "$Description was not supplied." }
        $result.status='not-requested'; $result.message="$Description was not supplied."; return $result
    }
    try {
        if (Test-Path -LiteralPath $Value -PathType Leaf) { $result.resolvedPath=(Resolve-Path -LiteralPath $Value -ErrorAction Stop).Path }
        else {
            $command=Get-Command -Name $Value -ErrorAction SilentlyContinue
            if ($null -ne $command -and $command.CommandType -eq 'Alias') { $command=Get-Command -Name $command.Definition -ErrorAction SilentlyContinue }
            if ($null -ne $command) {
                $candidate=$command.Path; if ([string]::IsNullOrWhiteSpace($candidate)) { $candidate=$command.Source }; if ([string]::IsNullOrWhiteSpace($candidate)) { $candidate=$command.Definition }
                if (-not [string]::IsNullOrWhiteSpace($candidate) -and (Test-Path -LiteralPath $candidate -PathType Leaf)) { $result.resolvedPath=(Resolve-Path -LiteralPath $candidate -ErrorAction Stop).Path }
            }
        }
        if ([string]::IsNullOrWhiteSpace($result.resolvedPath)) { $result.status='unavailable'; $result.message="$Description was not found: $Value"; if ($Required) { throw $result.message }; return $result }
        $result.status='available'
        try { $v=(Get-Item -LiteralPath $result.resolvedPath -ErrorAction Stop).VersionInfo; $result.versionInfo=[ordered]@{fileVersion=[string]$v.FileVersion;productVersion=[string]$v.ProductVersion;originalFilename=[string]$v.OriginalFilename} } catch { $result.versionInfo=[ordered]@{fileVersion=$null;productVersion=$null;originalFilename=$null} }
    } catch { if ($Required) { throw }; $result.status='unavailable'; $result.message=$_.Exception.Message }
    $result
}
function Get-OsEvidence {
    $r=[ordered]@{status='unknown';caption=$null;version=$null;buildNumber=$null;architecture=$null;error=$null}
    try { $os=if($null -ne(Get-Command Get-CimInstance -ErrorAction SilentlyContinue)){Get-CimInstance Win32_OperatingSystem -ErrorAction Stop}else{Get-WmiObject Win32_OperatingSystem -ErrorAction Stop};$r.status='available';$r.caption=[string]$os.Caption;$r.version=[string]$os.Version;$r.buildNumber=[string]$os.BuildNumber;$r.architecture=[string]$os.OSArchitecture } catch { $r.error=$_.Exception.Message }
    $r
}
function Get-ProcessEvidence([Diagnostics.Process]$Process) {
    $r=[ordered]@{status='available';pid=$Process.Id;name=$Process.ProcessName;startTimeUtc=$null;path=$null;versionInfo=$null;pathError=$null}
    try{$r.startTimeUtc=$Process.StartTime.ToUniversalTime().ToString('o')}catch{}
    try{$path=$Process.Path;if(-not [string]::IsNullOrWhiteSpace($path)){$r.path=$path;$v=(Get-Item -LiteralPath $path -ErrorAction Stop).VersionInfo;$r.versionInfo=[ordered]@{fileVersion=[string]$v.FileVersion;productVersion=[string]$v.ProductVersion;productName=[string]$v.ProductName;originalFilename=[string]$v.OriginalFilename}}}catch{$r.pathError=$_.Exception.Message}
    $r
}
function Find-TargetProcess([string]$ImageName,[Nullable[int]]$ExplicitProcessId) {
    $baseName=[IO.Path]::GetFileNameWithoutExtension($ImageName)
    if([string]::IsNullOrWhiteSpace($baseName)){throw 'ProcessName must name an executable.'}
    if($null -ne $ExplicitProcessId) {
        try{$process=Get-Process -Id ([int]$ExplicitProcessId) -ErrorAction Stop}catch{throw "ProcessId $ExplicitProcessId was not found."}
        if(-not $process.ProcessName.Equals($baseName,[StringComparison]::OrdinalIgnoreCase)){throw "ProcessId $ExplicitProcessId image '$($process.ProcessName)' does not match ProcessName '$ImageName'."}
        return $process
    }
    $matches=@(Get-Process -Name $baseName -ErrorAction SilentlyContinue | Where-Object{$_.ProcessName.Equals($baseName,[StringComparison]::OrdinalIgnoreCase)} | Sort-Object Id)
    if($matches.Count -gt 1){$ids=($matches|ForEach-Object{$_.Id}) -join ', ';throw "Multiple processes match ProcessName '$ImageName' (PIDs: $ids). Specify -ProcessId."}
    if($matches.Count -eq 1){return $matches[0]}
    $null
}
function Initialize-Csv([string]$Path,[string[]]$Headers) {
    $headerObject=[ordered]@{};foreach($header in $Headers){$headerObject[$header]=$null};$line=(@([pscustomobject]$headerObject)|ConvertTo-Csv -NoTypeInformation)[0]
    [IO.File]::WriteAllText($Path,$line+[Environment]::NewLine,(New-Object Text.UTF8Encoding($false)))
}
function Add-NvidiaSample([string]$Executable,[string]$CsvPath,[string]$GpuId) {
    $r=[ordered]@{status='unknown';sampleCount=0;firstGpu=$null;gpuIdentities=@();error=$null;exitCode=$null}
    if([string]::IsNullOrWhiteSpace($Executable)){$r.status='not-requested';return $r}
    try {
        $rawLines=@(& $Executable '--id' $GpuId ("--query-gpu="+$nvidiaQuery) '--format=csv,noheader,nounits' 2>$null);$r.exitCode=[int]$LASTEXITCODE
        if($r.exitCode -ne 0){$r.status='failed';$r.error="nvidia-smi returned exit code $($r.exitCode) for GPU id '$GpuId'.";return $r}
        $validRows=@()
        foreach($rawLine in $rawLines){$text=[string]$rawLine;if([string]::IsNullOrWhiteSpace($text)){continue};$parsed=@($text|ConvertFrom-Csv -Header $nvidiaHeaders[1..($nvidiaHeaders.Count-1)]);if($parsed.Count -eq 1){$validRows+=$parsed[0]}}
        if($validRows.Count -ne 1){$r.status='failed';$r.error="nvidia-smi returned $($validRows.Count) GPU rows for selected GPU id '$GpuId'; exactly one is required.";return $r}
        $parsed=$validRows[0];$row=[ordered]@{timestampUtc=Get-UtcTimestamp};foreach($header in $nvidiaHeaders[1..($nvidiaHeaders.Count-1)]){$row[$header]=[string]$parsed.$header}
        if([string]::IsNullOrWhiteSpace($row.index) -or [string]::IsNullOrWhiteSpace($row.uuid)){$r.status='failed';$r.error="nvidia-smi did not return an index and UUID for selected GPU id '$GpuId'.";return $r}
        $csvLine=(@([pscustomobject]$row)|ConvertTo-Csv -NoTypeInformation)[1];[IO.File]::AppendAllText($CsvPath,$csvLine+[Environment]::NewLine,(New-Object Text.UTF8Encoding($false)));$r.sampleCount=1
        $identity=[ordered]@{index=$row.index;uuid=$row.uuid};$r.gpuIdentities=@($identity);$r.firstGpu=[ordered]@{index=$row.index;uuid=$row.uuid;name=$row.name;driverVersion=$row.driverVersion;graphicsClockMHz=$row.graphicsClockMHz;memoryClockMHz=$row.memoryClockMHz;memoryTotalMiB=$row.memoryTotalMiB}
        $r.status='available'
    } catch {$r.status='failed';$r.error=$_.Exception.Message}
    $r
}
function Copy-FileEvidence([string]$Source,[string]$SourceRoot,[string]$EvidenceRoot) {
    $relative=$Source.Substring($SourceRoot.TrimEnd([char[]]'\\/').Length).TrimStart([char[]]'\\/');$destination=Join-Path $EvidenceRoot $relative;[IO.Directory]::CreateDirectory((Split-Path -Parent $destination))|Out-Null;Copy-Item -LiteralPath $Source -Destination $destination -Force -ErrorAction Stop;$item=Get-Item -LiteralPath $destination -ErrorAction Stop;$v=$item.VersionInfo
    [ordered]@{sourcePath=$Source;copiedPath=$relative;sha256=(Get-FileHash -LiteralPath $destination -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant();sizeBytes=[int64]$item.Length;versionInfo=[ordered]@{fileVersion=[string]$v.FileVersion;productVersion=[string]$v.ProductVersion;productName=[string]$v.ProductName;originalFilename=[string]$v.OriginalFilename}}
}
function Collect-OptiScalerEvidence([string]$Directory,[string]$RunDirectory,[string]$ExpectedHash) {
    $r=[ordered]@{status='unknown';sourceDirectory=$Directory;copiedFiles=@();errors=@();providerHashExpectation=$null}
    if([string]::IsNullOrWhiteSpace($Directory)){$r.status='not-requested';$r.errors=@('OptiScalerDirectory was not supplied; provider, version, and model evidence are unknown.');return $r}
    if(-not(Test-Path -LiteralPath $Directory -PathType Container)){$r.status='unavailable';$r.errors=@("OptiScalerDirectory was not found: $Directory. Provider, version, and model evidence are unknown.");return $r}
    $sourceRoot=(Resolve-Path -LiteralPath $Directory -ErrorAction Stop).Path;$r.sourceDirectory=$sourceRoot;$evidenceRoot=Join-Path $RunDirectory 'evidence'
    $files=@(Get-ChildItem -LiteralPath $sourceRoot -Recurse -File -ErrorAction Stop|Where-Object{$_.Name.Equals('OptiScaler.ini',[StringComparison]::OrdinalIgnoreCase)-or $_.Extension.Equals('.log',[StringComparison]::OrdinalIgnoreCase)-or ($_.Extension.Equals('.dll',[StringComparison]::OrdinalIgnoreCase)-and $_.Name -match '(?i)(fsr|fidelityfx|ffx)')})
    foreach($file in $files){try{$r.copiedFiles+=Copy-FileEvidence $file.FullName $sourceRoot $evidenceRoot}catch{$r.errors+="Could not archive $($file.FullName): $($_.Exception.Message)"}}
    $matches=@();if(-not [string]::IsNullOrWhiteSpace($ExpectedHash)){$matches=@($r.copiedFiles|Where-Object{$_.sha256.Equals($ExpectedHash,[StringComparison]::OrdinalIgnoreCase)}|ForEach-Object{$_.copiedPath})};$r.providerHashExpectation=[ordered]@{expectedSha256=$ExpectedHash;matchingCopiedFiles=$matches};$r.status=if($r.errors.Count -gt 0){'partial'}else{'available'};$r
}
function Write-Manifest([object]$Manifest,[string]$Path){[IO.File]::WriteAllText($Path,($Manifest|ConvertTo-Json -Depth 20)+[Environment]::NewLine,(New-Object Text.UTF8Encoding($false)))}
function Get-PresentMonCaptureEvidence([string]$Path,[int]$TargetProcessId) {
    if(-not (Test-Path -LiteralPath $Path -PathType Leaf)){throw "PresentMon CSV was not created: $Path"}
    $text=[IO.File]::ReadAllText($Path)
    $lines=@([IO.File]::ReadAllLines($Path))
    $nonEmpty=@($lines|Where-Object{-not [string]::IsNullOrWhiteSpace([string]$_ )})
    if($nonEmpty.Count -lt 2){throw 'PresentMon CSV must contain a header and at least one data row.'}
    if([string]::IsNullOrWhiteSpace([string]$nonEmpty[0])){throw 'PresentMon CSV header is empty.'}
    try{$rows=@(ConvertFrom-Csv -InputObject $text -ErrorAction Stop)}catch{throw "PresentMon CSV could not be parsed: $($_.Exception.Message)"}
    if($rows.Count -lt 1){throw 'PresentMon CSV contains no parsed data rows.'}
    $processColumns=@($rows[0].PSObject.Properties.Name|Where-Object{(([string]$_)-replace '[^A-Za-z0-9]','').ToLowerInvariant() -in @('processid','pid','processidentifier')})
    $matchingRows=0
    if($processColumns.Count -gt 0){
        foreach($row in $rows){$matchesTarget=$true;foreach($column in $processColumns){if(([string]$row.$column).Trim() -ne $TargetProcessId.ToString()){$matchesTarget=$false;break}};if($matchesTarget){$matchingRows++}}
        if($matchingRows -lt 1){throw "PresentMon CSV contains no data row attributable to selected PID $TargetProcessId."}
    } else {$matchingRows=$rows.Count}
    [ordered]@{headerPresent=$true;dataRows=[int]$rows.Count;processIdColumns=@($processColumns);rowsForTargetPid=[int]$matchingRows}
}

$runDirectory=$null;$manifestPath=$null;$presentMonProcess=$null;$presentMonStarted=$false;$captureAttempted=$false;$captureStartedAt=$null;$captureEndedAt=$null;$targetAliveThroughInterval=$false;$exitCode=0;$failure=$null;$manifest=$null
try {
    if(-not [string]::IsNullOrWhiteSpace($ExpectedProviderHash)){$ExpectedProviderHash=$ExpectedProviderHash.Trim().ToLowerInvariant();if($ExpectedProviderHash -notmatch '^[0-9a-f]{64}$'){throw 'ExpectedProviderHash must be a 64-character SHA-256 hexadecimal value.'}}
    if([string]::IsNullOrWhiteSpace($NvidiaGpuId)){throw 'NvidiaGpuId must not be empty.'}
    $repositoryRoot=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\\..\\..\\..\\..') -ErrorAction Stop).Path;$resolvedOutputRoot=Get-CanonicalPath $OutputRoot
    if(Test-PathInside $resolvedOutputRoot $repositoryRoot){throw "OutputRoot must be outside the repository: $repositoryRoot"};[IO.Directory]::CreateDirectory($resolvedOutputRoot)|Out-Null;$resolvedOutputRoot=(Resolve-Path -LiteralPath $resolvedOutputRoot -ErrorAction Stop).Path;if(Test-PathInside $resolvedOutputRoot $repositoryRoot){throw "OutputRoot resolves inside the repository: $repositoryRoot"}
    $safeLabel=($Label.Trim() -replace '[<>:"/\\|?*\x00-\x1F]','_') -replace '\s+','_';$safeLabel=$safeLabel.Trim([char[]]' .');if([string]::IsNullOrWhiteSpace($safeLabel)){$safeLabel='run'};if($safeLabel.Length -gt 64){$safeLabel=$safeLabel.Substring(0,64)};$runName='{0}-{1}-{2}' -f $safeLabel,[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ'),[Guid]::NewGuid().ToString('N').Substring(0,8);$runDirectory=Join-Path $resolvedOutputRoot $runName;[IO.Directory]::CreateDirectory($runDirectory)|Out-Null
    $manifestPath=Join-Path $runDirectory 'manifest.json';$presentMonCsvPath=Join-Path $runDirectory 'presentmon.csv';$nvidiaCsvPath=Join-Path $runDirectory 'nvidia-smi.csv';[IO.File]::WriteAllText($presentMonCsvPath,'',(New-Object Text.UTF8Encoding($false)));Initialize-Csv $nvidiaCsvPath $nvidiaHeaders
    $presentMon=Resolve-Executable $PresentMonPath 'PresentMon' $true;$nvidiaSmi=Resolve-Executable $NvidiaSmiPath 'nvidia-smi' $false;$optiScaler=[ordered]@{requestedDirectory=$OptiScalerDirectory;status='not-requested';resolvedDirectory=$null;message=$null};if(-not [string]::IsNullOrWhiteSpace($OptiScalerDirectory)){if(Test-Path -LiteralPath $OptiScalerDirectory -PathType Container){$optiScaler.status='available';$optiScaler.resolvedDirectory=(Resolve-Path -LiteralPath $OptiScalerDirectory -ErrorAction Stop).Path}else{$optiScaler.status='unavailable';$optiScaler.message="OptiScalerDirectory was not found: $OptiScalerDirectory"}}
    $manifest=[ordered]@{schemaVersion=1;status=if($Preflight){'preflight-ok'}else{'pending'};label=$Label;runDirectory=$runDirectory;timestamps=[ordered]@{createdUtc=Get-UtcTimestamp;processDetectedUtc=$null;warmupStartedUtc=$null;captureStartedUtc=$null;captureEndedUtc=$null;completedUtc=$null};parameters=[ordered]@{processName=$ProcessName;processId=$ProcessId;durationSeconds=$DurationSeconds;warmupSeconds=$WarmupSeconds;processWaitTimeoutSeconds=$processWaitTimeoutSeconds;outputRoot=$resolvedOutputRoot;presentMonPath=$PresentMonPath;nvidiaSmiPath=$NvidiaSmiPath;nvidiaGpuId=$NvidiaGpuId;optiScalerDirectory=$OptiScalerDirectory;expectedProviderHash=$ExpectedProviderHash;preflight=[bool]$Preflight};paths=[ordered]@{manifest=$manifestPath;presentMonCsv=$presentMonCsvPath;nvidiaSmiCsv=$nvidiaCsvPath;evidenceDirectory=(Join-Path $runDirectory 'evidence')};tools=[ordered]@{presentMon=$presentMon;nvidiaSmi=$nvidiaSmi;optiScaler=$optiScaler};os=Get-OsEvidence;game=[ordered]@{status=if($Preflight){'not-checked-preflight'}else{'waiting'};pid=$null;name=$null;path=$null;versionInfo=$null;pathError=$null};gpu=[ordered]@{status=if($nvidiaSmi.status -eq 'available'){'pending-capture-sampling'}else{'unknown'};requestedId=$NvidiaGpuId;primary=$null;identities=@()};commands=[ordered]@{presentMon=$null;nvidiaSmi=if($nvidiaSmi.status -eq 'available'){[ordered]@{executable=$nvidiaSmi.resolvedPath;arguments=@('--id',$NvidiaGpuId,"--query-gpu=$nvidiaQuery",'--format=csv,noheader,nounits');samplingIntervalSeconds=1}}else{$null}};capture=[ordered]@{status=if($Preflight){'not-run-preflight'}else{'not-started'};presentMonExitCode=$null;nvidiaSmiExitCodes=@();nvidiaSamples=0;cleanupStoppedPresentMon=$false;actualCapturedDurationSeconds=$null;requestedDurationReached=$false;targetAliveThroughInterval=$false;csvHeaderPresent=$false;csvDataRows=0;csvProcessIdColumns=@();csvRowsForTargetPid=0};evidence=[ordered]@{activeFsrConfiguration=[ordered]@{status='unknown';provider=$null;version=$null;model=$null};optiScaler=$null;limitations=@('FSR provider, version, and model are unknown unless established by archived runtime configuration or log evidence.','Labels, DLL file names, and DLL hashes do not by themselves prove the FSR provider, version, or model active in the captured game.','The harness does not modify or launch the game; the target process must be launched manually.')};warnings=@();failure=$null}
    if($nvidiaSmi.status -ne 'available'){$manifest.warnings+='NVIDIA telemetry is unavailable; GPU evidence is unknown.'};if($optiScaler.status -ne 'available'){$manifest.warnings+='OptiScaler evidence is unavailable; FSR provider, version, and model are unknown.'};Write-Manifest $manifest $manifestPath
    if(-not $Preflight){
        $deadline=[DateTime]::UtcNow.AddSeconds($processWaitTimeoutSeconds);$targetProcess=$null;while($null -eq $targetProcess -and [DateTime]::UtcNow -lt $deadline){$targetProcess=Find-TargetProcess $ProcessName $ProcessId;if($null -eq $targetProcess){Start-Sleep -Seconds 1}};if($null -eq $targetProcess){throw "Timed out after $processWaitTimeoutSeconds seconds waiting for manually launched $ProcessName."}
        $manifest.timestamps.processDetectedUtc=Get-UtcTimestamp;$processEvidence=Get-ProcessEvidence $targetProcess;$manifest.game=$processEvidence;$manifest.game.status='detected';Write-Manifest $manifest $manifestPath
        if($WarmupSeconds -gt 0){$manifest.timestamps.warmupStartedUtc=Get-UtcTimestamp;$manifest.game.status='warming-up';Write-Manifest $manifest $manifestPath;Start-Sleep -Seconds $WarmupSeconds}
        try{$targetProcess.Refresh()}catch{throw "The manually launched $ProcessName exited before capture began."};if($targetProcess.HasExited){throw "The manually launched $ProcessName exited before capture began."}
        $presentMonArguments=@('--v2_metrics','--process_id',$targetProcess.Id.ToString(),'--timed',$DurationSeconds.ToString(),'--terminate_after_timed','--no_console_stats','--output_file',('"{0}"' -f $presentMonCsvPath));$manifest.commands.presentMon=[ordered]@{executable=$presentMon.resolvedPath;arguments=$presentMonArguments;processId=$targetProcess.Id};$manifest.capture.status='running';$captureStartedAt=[DateTime]::UtcNow;$manifest.timestamps.captureStartedUtc=$captureStartedAt.ToString('o');Write-Manifest $manifest $manifestPath
        $captureAttempted=$true;$presentMonProcess=Start-Process -FilePath $presentMon.resolvedPath -ArgumentList ($presentMonArguments -join ' ') -PassThru -ErrorAction Stop;$presentMonStarted=$true;$nvidiaFailureReported=$false;$captureDeadline=$captureStartedAt.AddSeconds($DurationSeconds)
        while(-not $presentMonProcess.HasExited){
            try{$targetProcess.Refresh()}catch{throw "The manually launched $ProcessName exited during capture."}
            if($targetProcess.HasExited){$targetExitUtc=$null;try{$targetExitUtc=$targetProcess.ExitTime.ToUniversalTime()}catch{};if($null -eq $targetExitUtc -or $targetExitUtc -lt $captureDeadline){throw "The manually launched $ProcessName exited before the requested $DurationSeconds-second capture interval."};$targetAliveThroughInterval=$true}
            elseif([DateTime]::UtcNow -ge $captureDeadline){$targetAliveThroughInterval=$true}
            if($nvidiaSmi.status -eq 'available'){$sample=Add-NvidiaSample $nvidiaSmi.resolvedPath $nvidiaCsvPath $NvidiaGpuId;if($null -ne $sample.exitCode){$manifest.capture.nvidiaSmiExitCodes+=$sample.exitCode};$manifest.capture.nvidiaSamples+=$sample.sampleCount;if($null -ne $sample.firstGpu){if($null -eq $manifest.gpu.primary){$manifest.gpu.primary=$sample.firstGpu;$manifest.gpu.status='sampled'}elseif(-not $manifest.gpu.primary.index.Equals($sample.firstGpu.index,[StringComparison]::OrdinalIgnoreCase) -or -not $manifest.gpu.primary.uuid.Equals($sample.firstGpu.uuid,[StringComparison]::OrdinalIgnoreCase)){throw "NVIDIA GPU identity changed during capture; mixed-GPU telemetry is not valid."};$manifest.gpu.identities+=$sample.gpuIdentities};if($sample.status -eq 'failed' -and -not $nvidiaFailureReported){$manifest.warnings+="NVIDIA telemetry sampling failed: $($sample.error)";$nvidiaFailureReported=$true}}
            Start-Sleep -Seconds 1;$presentMonProcess.Refresh()
        }
        $presentMonProcess.WaitForExit();$captureEndedAt=[DateTime]::UtcNow;$manifest.capture.presentMonExitCode=[int]$presentMonProcess.ExitCode;$manifest.timestamps.captureEndedUtc=$captureEndedAt.ToString('o');$manifest.capture.actualCapturedDurationSeconds=[Math]::Round(($captureEndedAt-$captureStartedAt).TotalSeconds,3);$manifest.capture.requestedDurationReached=($manifest.capture.actualCapturedDurationSeconds -ge $DurationSeconds)
        try{$targetProcess.Refresh()}catch{throw "The manually launched $ProcessName could not be refreshed after capture."}
        if(-not $targetProcess.HasExited -and $manifest.capture.requestedDurationReached){$targetAliveThroughInterval=$true}
        if($targetProcess.HasExited -and -not $targetAliveThroughInterval){$targetExitUtc=$null;try{$targetExitUtc=$targetProcess.ExitTime.ToUniversalTime()}catch{};if($null -eq $targetExitUtc -or $targetExitUtc -lt $captureDeadline){throw "The manually launched $ProcessName exited before the requested $DurationSeconds-second capture interval."};$targetAliveThroughInterval=$true}
        $manifest.capture.targetAliveThroughInterval=$targetAliveThroughInterval
        if($manifest.capture.presentMonExitCode -ne 0){throw "PresentMon returned exit code $($manifest.capture.presentMonExitCode)."}
        if(-not $manifest.capture.requestedDurationReached){throw "PresentMon ended before the requested $DurationSeconds-second capture interval was reached."}
        if(-not $targetAliveThroughInterval){throw "The target process was not alive through the requested capture interval."}
        $csvEvidence=Get-PresentMonCaptureEvidence $presentMonCsvPath $targetProcess.Id;$manifest.capture.csvHeaderPresent=$csvEvidence.headerPresent;$manifest.capture.csvDataRows=$csvEvidence.dataRows;$manifest.capture.csvProcessIdColumns=$csvEvidence.processIdColumns;$manifest.capture.csvRowsForTargetPid=$csvEvidence.rowsForTargetPid
        if($nvidiaSmi.status -ne 'available' -or $manifest.capture.nvidiaSamples -lt 1 -or $null -eq $manifest.gpu.primary){throw "A completed capture requires one sampled NVIDIA GPU with index and UUID evidence."}
        $manifest.capture.status='completed'
    }
} catch {$exitCode=1;$failure=$_.Exception.Message;if($null -ne $manifest){$manifest.status='failed';$manifest.capture.status=if($captureAttempted){'failed'}else{'not-started'};$manifest.failure=$failure}}
finally {
    if($null -ne $captureStartedAt -and $null -eq $captureEndedAt){$captureEndedAt=[DateTime]::UtcNow}
    if($null -ne $presentMonProcess -and $presentMonStarted){try{$presentMonProcess.Refresh();if(-not $presentMonProcess.HasExited){Stop-Process -Id $presentMonProcess.Id -Force -ErrorAction Stop;if($null -ne $manifest){$manifest.capture.cleanupStoppedPresentMon=$true}}}catch{}}
    if($null -ne $manifest){if($null -ne $captureStartedAt){$manifest.timestamps.captureEndedUtc=$captureEndedAt.ToString('o');$manifest.capture.actualCapturedDurationSeconds=[Math]::Round(($captureEndedAt-$captureStartedAt).TotalSeconds,3);$manifest.capture.targetAliveThroughInterval=$targetAliveThroughInterval;$manifest.capture.requestedDurationReached=($manifest.capture.actualCapturedDurationSeconds -ge $DurationSeconds)};if($captureAttempted){try{$manifest.evidence.optiScaler=Collect-OptiScalerEvidence $OptiScalerDirectory $runDirectory $ExpectedProviderHash;if($manifest.evidence.optiScaler.status -ne 'available'){$manifest.warnings+='OptiScaler archive is incomplete or unavailable; FSR configuration remains unknown.'}}catch{$manifest.evidence.optiScaler=[ordered]@{status='failed';sourceDirectory=$OptiScalerDirectory;copiedFiles=@();errors=@($_.Exception.Message);providerHashExpectation=$null};$manifest.warnings+='OptiScaler evidence could not be archived; FSR configuration remains unknown.'}}elseif($Preflight){$manifest.evidence.optiScaler=[ordered]@{status='not-collected-preflight';sourceDirectory=$OptiScalerDirectory;copiedFiles=@();errors=@();providerHashExpectation=[ordered]@{expectedSha256=$ExpectedProviderHash;matchingCopiedFiles=@()}}};if($null -eq $manifest.evidence.optiScaler){$manifest.evidence.optiScaler=[ordered]@{status='not-collected';sourceDirectory=$OptiScalerDirectory;copiedFiles=@();errors=@('No capture completed, so OptiScaler evidence was not collected.');providerHashExpectation=[ordered]@{expectedSha256=$ExpectedProviderHash;matchingCopiedFiles=@()}}};$manifest.timestamps.completedUtc=Get-UtcTimestamp;if($exitCode -eq 0 -and -not $Preflight){$manifest.status='completed'};Write-Manifest $manifest $manifestPath}
}
if($exitCode -ne 0){Write-Error $failure;exit $exitCode}
Write-Output $runDirectory
