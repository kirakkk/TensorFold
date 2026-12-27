<#
.SYNOPSIS
Preview or start a single-stream Flash Next server on Windows HIP.
.DESCRIPTION
Builds a local PowerShell command for Qwen4 EXL3. Preview is the default.
Only -Serve validates the files, creates cold storage and invokes the engine.
A preview can use example paths on a machine without an SDK or GPU.
.PARAMETER ModelPath
Local EXL3 checkpoint directory. Required unless TF_MODEL_DIR is set.
.PARAMETER DrafterPath
Local 4-bit DFlash2 checkpoint directory. Required for GraphDraft unless TF_DRAFTER_DIR is set.
.PARAMETER ColdDir
Local direct-I/O directory. Defaults to TF_HKV_DIR or tensorfold-hkv-cold under the system temp directory.
.PARAMETER ExePath
Path to tensorfold-native.exe. Searches zig-out/native-hip/bin and then zig-out/bin.
.PARAMETER Mode
Off disables HKV. Graph uses INT8 and resident graph replay. GraphDraft adds linear DFlash2 verification.
.PARAMETER Window
Context capacity in units of 1024 tokens. Choose 32, 64, 128, 256, 400 or 1024.
.PARAMETER HostAddr
Bind address. Defaults to 127.0.0.1. A non-loopback bind may expose the server on your network.
.PARAMETER Port
TCP port from 1 to 65535. Defaults to 8910.
.PARAMETER Serve
Run the server in the foreground. Incompatible with -PrintCommand.
.PARAMETER PrintCommand
Print the complete command and environment settings without launching programs or creating directories.
.EXAMPLE
.\scripts\start_hkv_windows.ps1 -Mode GraphDraft -Window 32 -ModelPath .\model -DrafterPath .\draft -PrintCommand
.EXAMPLE
.\scripts\start_hkv_windows.ps1 -Mode Graph -Window 1024 -ModelPath .\model -ColdDir .\cold -Serve
.OUTPUTS
A PowerShell command string in preview mode, otherwise the server's console output.
#>
[CmdletBinding(DefaultParameterSetName='Preview')]
param(
    [string]$ModelPath = $env:TF_MODEL_DIR,
    [string]$DrafterPath = $env:TF_DRAFTER_DIR,
    [string]$ColdDir = $env:TF_HKV_DIR,
    [string]$ExePath,
    [ValidateSet('Off','Graph','GraphDraft')][string]$Mode = 'Off',
    [ValidateSet(32,64,128,256,400,1024)][int]$Window = 32,
    [ValidateScript({ $_ -eq 'localhost' -or [Net.IPAddress]::TryParse($_, [ref]$null) })]
    [string]$HostAddr = '127.0.0.1',
    [ValidateRange(1,65535)][int]$Port = 8910,
    [Parameter(ParameterSetName='Serve',Mandatory)][switch]$Serve,
    [Parameter(ParameterSetName='Preview')][switch]$PrintCommand
)
$ErrorActionPreference = 'Stop'

function Resolve-HkvPath([string]$Value, [string]$Label) {
    if ([string]::IsNullOrWhiteSpace($Value) -or $Value -match '[\x00-\x1F"*?<>|]') {
        throw "$Label needs a local path without wildcards."
    }
    $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Value)
}

function Format-HkvArgument([string]$Value) {
    if ($Value -match '^[a-zA-Z0-9_.-]+$') { return $Value }
    "'" + $Value.Replace("'", "''") + "'"
}

$withDraft = $Mode -eq 'GraphDraft'
$enabled = $Mode -ne 'Off'
if ($Window -eq 1024 -and $withDraft) { throw 'Use Graph without a drafter at 1M.' }
if ($Window -eq 400 -and $withDraft) {
    Write-Warning 'Only 90 of 512 greedy IDs matched plain decoding at 400K. Prefer Graph.'
}
if ($Window -ge 400 -and !$enabled) {
    Write-Warning 'The native admission limit on the reference card was 371146 tokens.'
}
$ModelPath = Resolve-HkvPath $ModelPath 'ModelPath or TF_MODEL_DIR'
if ($withDraft) { $DrafterPath = Resolve-HkvPath $DrafterPath 'DrafterPath or TF_DRAFTER_DIR' }
if (!$ExePath) {
    $root = Split-Path -Parent $PSScriptRoot
    $ExePath = Join-Path $root 'zig-out\native-hip\bin\tensorfold-native.exe'
    $flat = Join-Path $root 'zig-out\bin\tensorfold-native.exe'
    if (!(Test-Path -LiteralPath $ExePath -PathType Leaf) -and (Test-Path -LiteralPath $flat -PathType Leaf)) {
        $ExePath = $flat
    }
}
$ExePath = Resolve-HkvPath $ExePath 'ExePath'
if ([IO.Path]::GetExtension($ExePath) -ne '.exe') { throw 'ExePath must identify a Windows executable.' }

$policy = 'kv=device,graphs=off,prefill_step=1024,fill_rows=512,exl3_int8=on,hc_i8=on,head_screen=on,fuse=auto,ple_io=mmap'
if ($enabled) {
    if (!$ColdDir) { $ColdDir = Join-Path ([IO.Path]::GetTempPath()) 'tensorfold-hkv-cold' }
    $ColdDir = Resolve-HkvPath $ColdDir 'ColdDir'
    if ([Text.Encoding]::UTF8.GetByteCount($ColdDir) -ge 160) { throw 'ColdDir must fit in 159 UTF-8 bytes.' }
    $index = if ($Window -ge 400) { 'int8' } else { 'bf16' }
    $policy += ",hkv=int8,hkv_index_mode=$index,hkv_hot_tokens=512,hkv_refresh_interval=32,hkv_layer_mask=all,hkv_graphs=nonrefresh"
} else {
    $policy += ',hkv=off'
}
$flags = if ($withDraft) { '--drafter', $DrafterPath, '--drafter-bits', '4' } else { '--no-drafts' }
$arguments = @(
    'serve', $ModelPath, '--host', $HostAddr, '--port', [string]$Port, '--name', 'qwen4-35b-a3b',
    '--context', [string]($Window * 1024), '--parallel', '1', '--no-update-check', '--no-thinking'
) + @($flags) + @(
    '--mtp-drafts', '0', '--temperature', '0', '--prompt-cache-gib', '0', '--checkpoint-slots', '0', '--policy', $policy
)

# The engine applies these variables after --policy. Isolate only the settings that can change this profile.
$settings = [ordered]@{ HF_HUB_OFFLINE='1'; TF_POLICY=$null }
foreach ($suffix in 'MODE','DIR','HOT_TOKENS','REFRESH_INTERVAL','INDEX_MODE','LAYER_MASK','TRACE','GRAPHS') {
    $settings["TF_HKV_$suffix"] = $null
}
if ($enabled) { $settings['TF_HKV_DIR'] = $ColdDir }
if ($PrintCommand -or !$Serve) {
    $lines = foreach ($key in $settings.Keys) {
        $value = if ($null -eq $settings[$key]) { '$null' } else { Format-HkvArgument $settings[$key] }
        '$env:' + $key + ' = ' + $value
    }
    $words = @($ExePath) + $arguments | ForEach-Object { Format-HkvArgument $_ }
    return ($lines + ('& ' + ($words -join ' '))) -join [Environment]::NewLine
}

if (!(Test-Path -LiteralPath $ExePath -PathType Leaf)) { throw "Build native-hip first or set ExePath. Missing $ExePath" }
$models = @($ModelPath)
if ($withDraft) { $models += $DrafterPath }
foreach ($dir in $models) {
    if (!(Test-Path -LiteralPath (Join-Path $dir 'config.json') -PathType Leaf)) { throw "No config.json in $dir" }
}
if ($enabled) {
    $volume = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($ColdDir))
    if ($volume.DriveType -eq 'Network') { throw 'ColdDir requires a local volume.' }
    if ($Window -eq 1024 -and $volume.AvailableFreeSpace -lt 25GB) { throw 'Reserve 25 GiB on the 1M cold volume.' }
    [void][IO.Directory]::CreateDirectory($ColdDir)
}
$saved = @{}
try {
    foreach ($key in $settings.Keys) {
        $saved[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
        [Environment]::SetEnvironmentVariable($key, $settings[$key], 'Process')
    }
    & $ExePath @arguments
    if ($LASTEXITCODE) { throw "Server exited with code $LASTEXITCODE" }
} finally {
    foreach ($key in $saved.Keys) { [Environment]::SetEnvironmentVariable($key, $saved[$key], 'Process') }
}
