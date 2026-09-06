[CmdletBinding()]
param(
    [ValidateSet('Static','Hardware','All')][string]$Mode = 'All',
    [string]$ShaderRoot = (Join-Path $PSScriptRoot '..\internal\shaders'),
    [string]$OutFile,
    [string]$NvidiaSmiPath,
    [string]$D3D12ProbePath
)
Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$presetDefinitions = @(
    [ordered]@{Name='quality';Directory='fsr4_model_v07_i8_quality'},
    [ordered]@{Name='balanced';Directory='fsr4_model_v07_i8_balanced'},
    [ordered]@{Name='performance';Directory='fsr4_model_v07_i8_performance'},
    [ordered]@{Name='native';Directory='fsr4_model_v07_i8_native'},
    [ordered]@{Name='drs';Directory='fsr4_model_v07_i8_drs'},
    [ordered]@{Name='ultraperf';Directory='fsr4_model_v07_i8_ultraperf'}
)
$resolutions = @(
    [ordered]@{Name='1080';File='passes_1080.hlsl'},
    [ordered]@{Name='2160';File='passes_2160.hlsl'},
    [ordered]@{Name='4320';File='passes_4320.hlsl'}
)

function Resolve-PathSafe([string]$Path) {
    try { $p = Resolve-Path -LiteralPath $Path -ErrorAction SilentlyContinue; if ($null -ne $p) { return $p.Path } } catch { }
    try { return [IO.Path]::GetFullPath($Path) } catch { return $Path }
}
function Read-TextSafe([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $null }
    try { return [IO.File]::ReadAllText($Path) } catch { return $null }
}
function Regex-Values([string]$Text,[string]$Pattern) {
    $v=@(); foreach ($m in [regex]::Matches($Text,$Pattern)) { $v += $m.Groups[1].Value }; return ,@($v | Select-Object -Unique)
}
function Define-Value([string]$Text,[string]$Name) {
    $m=[regex]::Match($Text,'(?m)^\s*#define\s+'+[regex]::Escape($Name)+'\s+([-+]?[0-9]+)\b'); if($m.Success){return [int]$m.Groups[1].Value}; return $null
}
function Get-ReportField([object]$Record,[string]$Name) {
    if($null -eq $Record){return $null}
    if($Record -is [System.Collections.IDictionary]){if($Record.Contains($Name)){return $Record[$Name]};return $null}
    $property=$Record.PSObject.Properties[$Name];if($null -ne $property){return $property.Value};return $null
}
function Get-ReportValues([object]$Records,[string]$Name) {
    if($null -eq $Records){return @()}
    $items=if($Records -is [System.Collections.IDictionary]){@(,$Records)}else{@($Records)}
    $values=@();foreach($item in $items){$value=Get-ReportField $item $Name;if($null -ne $value){$values+=@($value)}}
    return @($values)
}
function Get-ShaderMetrics([string]$Path,[string]$Preset,[string]$Role,[string]$Resolution) {
    $r=[ordered]@{preset=$Preset;role=$Role;resolution=$Resolution;file=$Path;exists=$false;bytes=$null;scratchBytes=$null;generatedTarget=@();generatedSku=$null;flags=[ordered]@{WMMA_ENABLED=$null;FP8_ENABLED=$null;DOT4_ENABLED=$null};entrypoints=@();numthreads=@();includes=@();tensorEvidence=[ordered]@{int8=$false;float8=$false;tensorIncludes=@();tensorTypes=@()};dot4Evidence=[ordered]@{present=$false;flag=$null;tokens=@()};error=$null}
    if(-not(Test-Path -LiteralPath $Path -PathType Leaf)){return $r}
    $r.exists=$true
    try {
        $r.bytes=[int64](Get-Item -LiteralPath $Path).Length; $t=[IO.File]::ReadAllText($Path)
        $m=[regex]::Match($t,'(?im)^\s*//\s*Scratch\s+memory\s+size\s+needed:\s*([0-9][0-9,]*)'); if($m.Success){$r.scratchBytes=[int64]($m.Groups[1].Value -replace ',','')}
        $r.generatedTarget=Regex-Values $t '(?i)(?:-T\s+|target\s+profile\s+)(cs_[0-9]+_[0-9]+)\b'
        $m=[regex]::Match($t,'(?im)^\s*//\s*This\s+file\s+was\s+generated\s+for\s+(.+?)\s+SKU\s*$'); if($m.Success){$r.generatedSku=$m.Groups[1].Value.Trim()}
        foreach($n in @('WMMA_ENABLED','FP8_ENABLED','DOT4_ENABLED')){$r.flags[$n]=Define-Value $t $n}
        $es=@(); $ep='(?ms)\[numthreads\s*\(\s*([0-9]+)\s*,\s*([0-9]+)\s*,\s*([0-9]+)\s*\)\s*\]\s*(?:\r?\n\s*)*void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\('
        foreach($e in [regex]::Matches($t,$ep)){ $x=[int]$e.Groups[1].Value;$y=[int]$e.Groups[2].Value;$z=[int]$e.Groups[3].Value; $es += [ordered]@{name=$e.Groups[4].Value;numthreads=[ordered]@{x=$x;y=$y;z=$z;threads=$x*$y*$z}} }
        $r.entrypoints=@($es);$r.numthreads=@($es|ForEach-Object{$_.numthreads});$r.includes=Regex-Values $t '(?im)^\s*#include\s+["<]([^">]+)[">]'
        $r.tensorEvidence=[ordered]@{int8=[bool]($t -match '(?i)tensor[_A-Za-z0-9]*int8|Tensor[0-9A-Za-z_]*i8');float8=[bool]($t -match '(?i)tensor[_A-Za-z0-9]*float8|Tensor[0-9A-Za-z_]*f8');tensorIncludes=@($r.includes|Where-Object{$_ -match '(?i)tensor|ml2code_runtime'});tensorTypes=(Regex-Values $t '(?i)\b(Tensor[0-9A-Za-z_]*?(?:int8|float8|f8|i8)[0-9A-Za-z_]*)\b')}
        $d=Regex-Values $t '(?i)\b(DOT4[_A-Za-z0-9]*|dot4|dot[_ ]?product)\b';$r.dot4Evidence=[ordered]@{present=($d.Count -gt 0);flag=$r.flags.DOT4_ENABLED;tokens=@($d)}
    } catch { $r.error=$_.Exception.Message }
    return $r
}
function Get-Scratch([object[]]$Files) {
    $by=[ordered]@{};$all=@()
    foreach($q in $resolutions){
        $v=@($Files|ForEach-Object{
            $role=Get-ReportField $_ 'role';$resolution=Get-ReportField $_ 'resolution';$scratch=Get-ReportField $_ 'scratchBytes'
            if($role -eq 'passes' -and $resolution -eq $q.Name -and $null -ne $scratch){[int64]$scratch}
        })
        $all+=$v
        $by[$q.Name]=[ordered]@{knownFiles=$v.Count;values=@($v);minimum=if($v.Count){($v|Measure-Object -Minimum).Minimum}else{$null};maximum=if($v.Count){($v|Measure-Object -Maximum).Maximum}else{$null}}
    }
    return [ordered]@{knownPassFiles=$all.Count;expectedPassFiles=18;allKnown=($all.Count -eq 18);totalBytes=if($all.Count){[int64](($all|Measure-Object -Sum).Sum)}else{$null};byResolution=$by}
}
function Get-Static([string]$Root) {
    $files=@();$matrix=@();$missingPresets=@();$missingFiles=@();$pc=0;$rc=0;$fc=0
    foreach($p in $presetDefinitions){$dir=Join-Path $Root $p.Directory;$de=Test-Path -LiteralPath $dir -PathType Container;if($de){$pc++}else{$missingPresets+=$p.Name};$states=[ordered]@{}
        foreach($q in $resolutions){$path=Join-Path $dir $q.File;$e=Test-Path -LiteralPath $path -PathType Leaf;$states[$q.Name]=$e;if($e){$rc++;$fc++}else{$missingFiles+=Join-Path $p.Directory $q.File};$files+=Get-ShaderMetrics $path $p.Name 'passes' $q.Name}
        foreach($a in @([ordered]@{Name='pre';File='pre.hlsl'},[ordered]@{Name='post';File='post.hlsl'})){$path=Join-Path $dir $a.File;$e=Test-Path -LiteralPath $path -PathType Leaf;if($e){$fc++}else{$missingFiles+=Join-Path $p.Directory $a.File};$files+=Get-ShaderMetrics $path $p.Name $a.Name $null}
        $matrix+=[ordered]@{preset=$p.Name;directory=$p.Directory;exists=$de;resolutions=$states}
    }
    $targets=@(Get-ReportValues $files 'generatedTarget'|Select-Object -Unique);$skus=@(Get-ReportValues $files 'generatedSku'|Select-Object -Unique);$flags=[ordered]@{}
    foreach($n in @('WMMA_ENABLED','FP8_ENABLED','DOT4_ENABLED')){$v=@($files|ForEach-Object{Get-ReportField (Get-ReportField $_ 'flags') $n}|Where-Object{$null -ne $_}|Select-Object -Unique);$flags[$n]=if($v.Count -eq 1){$v[0]}elseif($v.Count){@($v)}else{$null}}
    return [ordered]@{root=$Root;expectedPresetCount=6;expectedResolutionPassFiles=18;expectedShaderFiles=30;coverage=[ordered]@{expectedMatrix='6x3';presetsExpected=6;presetsPresent=$pc;resolutionPassFilesExpected=18;resolutionPassFilesPresent=$rc;filesExpected=30;filesPresent=$fc;complete=($missingFiles.Count -eq 0);missingPresets=@($missingPresets);missingFiles=@($missingFiles);matrix=@($matrix)};scratchBytes=Get-Scratch $files;generatedTargetProfiles=@($targets);generatedSkus=@($skus);flags=$flags;files=@($files)}
}
function New-Check([string]$Name,[string]$Path,[bool]$Pass,[string]$Expected,[string]$Observed,[string]$Message){return [ordered]@{name=$Name;path=$Path;status=if($Pass){'pass'}else{'warning'};expected=$Expected;observed=$Observed;message=$Message}}
function Get-Checks([string]$Root,[object]$Static) {
    $b=Join-Path $Root 'dx12\BuildFSR4UpscalerShaders.bat';$s=Join-Path $Root 'internal\shader_selector.cpp';$p=Join-Path $Root 'internal\fsr4_permutations.h';$g=Join-Path $Root 'dx12\ffx_provider_fsr4_dx12.cpp';$bt=Read-TextSafe $b;$st=Read-TextSafe $s;$pt=Read-TextSafe $p;$gt=Read-TextSafe $g
    $fp8=($null -ne $bt -and $bt -match '(?i)FFX_MODEL_NAME_WMMA\s*=\s*fsr4_model_v07_fp8_no_scale' -and $bt -notmatch '(?i)fsr4_model_v07_i8');$targets=@(Get-ReportValues $Static 'generatedTargetProfiles'|Select-Object -Unique);$hasTargetEvidence=$targets.Count -gt 0;$mis=($null -ne $bt -and $bt -match '(?i)-T\s+cs_6_4\b' -and $targets -contains 'cs_6_6');$cs64Pass=($null -ne $bt -and $hasTargetEvidence -and -not $mis);$guard=($null -ne $st -and $st -match '(?i)#if\s+FSR4_ENABLE_DOT4' -and $null -ne $pt -and $pt -match '(?i)#if\s+FSR4_ENABLE_DOT4');$gate=($null -ne $gt -and $gt -match '(?i)bool\s+EnableAMDExtensions' -and $gt -match '(?i)EnableAMDExtensions\(GetDevice\(header\)\)')
    return [ordered]@{
        fp8OnlyBuildHook=New-Check 'fp8OnlyBuildHook' $b (-not $fp8) 'INT8 and FP8 build paths are represented' $(if($null -eq $bt){'unknown (hook missing)'}elseif($fp8){'FP8 no-scale WMMA only'}else{'not FP8-only'}) 'The hook selects FP8 no-scale and does not compile the INT8 family.'
        cs64Mismatch=New-Check 'cs64Mismatch' $b $cs64Pass 'build profile matches generated shader profile' $(if($null -eq $bt){'unknown (hook missing)'}elseif(-not $hasTargetEvidence){'unknown (generated profile evidence unavailable)'}elseif($mis){'hook cs_6_4; generated cs_6_6'}else{'mismatch not observed'}) 'The hook target is cs_6_4 while generated INT8 comments request cs_6_6.'
        fsr4EnableDot4Guard=New-Check 'fsr4EnableDot4Guard' $s $guard 'FSR4_ENABLE_DOT4 guards INT8 selector and permutations' $(if($guard){'guard present'}else{'guard missing or source unavailable'}) 'DOT4 is the compile-time INT8 gate.'
        amdExtensionProviderGate=New-Check 'amdExtensionProviderGate' $g $gate 'ordinary provider requires AMD extension support' $(if($gate){'IsSupported/context calls EnableAMDExtensions'}else{'AMD gate unavailable'}) 'NVIDIA runtime support is not claimed because ordinary FSR4 requires the AMD extension provider.'
    }
}
function Get-Wmi {
    $r=[ordered]@{status='unknown';adapters=@();capabilities=[ordered]@{fsr4RuntimeSupport=$null;amdExtensions=$null;int8Dot4=$null;fp8=$null;wmma=$null};error=$null};try{$d=if($null -ne(Get-Command Get-CimInstance -ErrorAction SilentlyContinue)){@(Get-CimInstance Win32_VideoController -ErrorAction Stop)}else{@(Get-WmiObject Win32_VideoController -ErrorAction Stop)};foreach($x in $d){$r.adapters+=[ordered]@{name=[string]$x.Name;adapterCompatibility=[string]$x.AdapterCompatibility;driverVersion=[string]$x.DriverVersion;videoProcessor=[string]$x.VideoProcessor;pnpDeviceId=[string]$x.PNPDeviceID;currentResolution=[ordered]@{width=$x.CurrentHorizontalResolution;height=$x.CurrentVerticalResolution}}};$r.status='ok'}catch{$r.error=$_.Exception.Message};return $r
}
function Get-Smi([string]$Path) {
    $r=[ordered]@{status='unknown';path=$Path;gpus=@();raw=@();error=$null};if([string]::IsNullOrWhiteSpace($Path)){$r.error='optional nvidia-smi path was not supplied';return $r};try{if($null -eq(Get-Command $Path -ErrorAction SilentlyContinue)-and -not(Test-Path -LiteralPath $Path -PathType Leaf)){$r.error='nvidia-smi executable was not found';return $r};$l=@(& $Path '--query-gpu=name,driver_version,pci.device_id,compute_cap' '--format=csv,noheader,nounits' 2>&1|ForEach-Object{$_.ToString()});$c=[int]$LASTEXITCODE;$r.raw=@($l);if($c -ne 0){$r.error='nvidia-smi returned exit code '+$c;return $r};foreach($z in $l){if(-not [string]::IsNullOrWhiteSpace($z)-and $z -notmatch '(?i)^error'){$v=@($z -split '\s*,\s*');$r.gpus+=[ordered]@{name=if($v.Count -gt 0){$v[0].Trim()}else{$null};driverVersion=if($v.Count -gt 1){$v[1].Trim()}else{$null};pciDeviceId=if($v.Count -gt 2){$v[2].Trim()}else{$null};computeCapability=if($v.Count -gt 3){$v[3].Trim()}else{$null}}}};$r.status='ok'}catch{$r.error=$_.Exception.Message};return $r
}
function Get-Probe([string]$Path) {
    $r=[ordered]@{status='unknown';path=$Path;report=$null;error=$null};if([string]::IsNullOrWhiteSpace($Path)){$r.error='optional native D3D12 probe path was not supplied';return $r};try{if(-not(Test-Path -LiteralPath $Path -PathType Leaf)){$r.error='native D3D12 probe executable was not found';return $r};$o=@(& $Path 2>&1|ForEach-Object{$_.ToString()});$c=[int]$LASTEXITCODE;if($c -ne 0){$r.error='native D3D12 probe returned exit code '+$c;return $r};$t=($o -join [Environment]::NewLine).Trim();if([string]::IsNullOrWhiteSpace($t)){$r.error='native probe returned no JSON';return $r};$r.report=$t|ConvertFrom-Json;$r.status='ok'}catch{$r.error=$_.Exception.Message};return $r
}
function Get-Hardware([string]$Smi,[string]$Probe){$w=Get-Item -LiteralPath 'Env:MLSR-WMMA' -ErrorAction SilentlyContinue;return [ordered]@{wmi=Get-Wmi;nvidiaSmi=Get-Smi $Smi;nativeD3D12Probe=Get-Probe $Probe;mlsrWmma=[ordered]@{environmentVariable='MLSR-WMMA';configured=($null -ne $w);value=if($null -ne $w){[string]$w.Value}else{$null};note='FSR4_ENABLE_DOT4 checks this after the AMD extension gate.'};capabilities=[ordered]@{fsr4RuntimeSupport=$null;amdExtensions=$null;int8Dot4=$null;fp8=$null;wmma=$null;note='Unknown hardware capabilities remain null; adapter identity is not a support claim.'}}}

$root=Resolve-PathSafe $ShaderRoot;$upscaler=Split-Path -Parent $PSScriptRoot;$static=$null;$hardware=$null;$checks=$null
if($Mode -eq 'Static' -or $Mode -eq 'All'){$static=Get-Static $root;$checks=Get-Checks $upscaler $static};if($Mode -eq 'Hardware' -or $Mode -eq 'All'){$hardware=Get-Hardware $NvidiaSmiPath $D3D12ProbePath}
$blocker=[ordered]@{code='AMD_EXTENSION_PROVIDER_GATE';status='blocking-unless-provider-gate-is-satisfied';message='The ordinary FSR4 provider calls EnableAMDExtensions(device) from IsSupported; no NVIDIA runtime support is claimed.';evidence='upscalers/fsr4/dx12/ffx_provider_fsr4_dx12.cpp';requiredForRuntime=@('AMD D3D extension provider','device support reported by EnableAMDExtensions')}
$experiments=@([ordered]@{rank=1;name='AMD native provider and D3D12 dispatch smoke test';prerequisite='AMD adapter with required D3D extension provider, ProbeD3D12.exe, and FSR4 harness';metric='EnableAMDExtensions, IsSupported, first-frame GPU time, output checksum';successCriterion='Provider support is true and repeated dispatches have stable checksum with no device removal';risk='Driver or extension revision differences make results non-portable'},[ordered]@{rank=2;name='Compile and dispatch all INT8 DOT4 resolution permutations';prerequisite='Compiler accepting generated cs_6_6 and FSR4_ENABLE_DOT4 enabled';metric='18 resolution-pass compile results, reflection, dispatch time, and image error';successCriterion='All six presets have 1080/2160/4320 binaries and valid frames';risk='Checked-in hook selects FP8 no-scale and cs_6_4'},[ordered]@{rank=3;name='Compare INT8 DOT4 against FP8 WMMA with MLSR-WMMA';prerequisite='AMD device passing provider gate, both shader families built, MLSR-WMMA configured';metric='Median GPU milliseconds, scratch residency, image quality error';successCriterion='INT8 meets quality threshold while reducing memory or time versus FP8 WMMA';risk='Quantization and wave-matrix scheduling vary by GPU generation'})
$report=[ordered]@{schemaVersion=1;report='FSR4 INT8 static and hardware measurement';mode=$Mode;shaderRoot=$root;static=$static;hardware=$hardware;checks=$checks;runtimeBlocker=$blocker;experiments=$experiments};$json=$report|ConvertTo-Json -Depth 20
if(-not [string]::IsNullOrWhiteSpace($OutFile)){try{$out=Resolve-PathSafe $OutFile;$parent=Split-Path -Parent $out;if($parent){[IO.Directory]::CreateDirectory($parent)|Out-Null};[IO.File]::WriteAllText($out,$json,(New-Object Text.UTF8Encoding($false)));Write-Verbose ('Report written to '+$out)}catch{Write-Verbose ('Report file write failed; JSON is still emitted: '+$_.Exception.Message)}}
if($null -ne $static){$coverage=Get-ReportField $static 'coverage';if($null -ne $coverage){Write-Verbose ('Static coverage: {0}/{1} resolution pass files; {2}/{3} total shader files.' -f (Get-ReportField $coverage 'resolutionPassFilesPresent'),(Get-ReportField $coverage 'resolutionPassFilesExpected'),(Get-ReportField $coverage 'filesPresent'),(Get-ReportField $coverage 'filesExpected'))}};if($null -ne $hardware){$wmi=Get-ReportField $hardware 'wmi';$smi=Get-ReportField $hardware 'nvidiaSmi';$probe=Get-ReportField $hardware 'nativeD3D12Probe';$wmma=Get-ReportField $hardware 'mlsrWmma';Write-Verbose ('Hardware probes: WMI={0}, nvidia-smi={1}, native D3D12={2}, MLSR-WMMA={3}.' -f (Get-ReportField $wmi 'status'),(Get-ReportField $smi 'status'),(Get-ReportField $probe 'status'),(Get-ReportField $wmma 'configured'))};Write-Verbose ('Runtime blocker: '+(Get-ReportField $blocker 'message'));Write-Output $json
