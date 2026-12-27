# Exercise only the preview path. No model directories, binaries or HIP runtime are required.
$ErrorActionPreference = 'Stop'
$scriptPath = Join-Path $PSScriptRoot 'start_hkv_windows.ps1'
$demo = Join-Path ([IO.Path]::GetTempPath()) ("hkv-preview-" + [guid]::NewGuid().ToString('N'))
$paths = @{
    ModelPath = Join-Path $demo "model 'one'"
    DrafterPath = Join-Path $demo 'draft model'
    ExePath = Join-Path $demo 'server.exe'
    ColdDir = Join-Path $demo 'cold'
}
$passed = 0
foreach ($window in 32,64,128,256,400,1024) {
    foreach ($mode in 'Off','Graph','GraphDraft') {
        if ($mode -eq 'GraphDraft' -and $window -eq 1024) { continue }
        $line = & $scriptPath @paths -Window $window -Mode $mode -PrintCommand -WarningAction SilentlyContinue
        $problems = $null
        [void][Management.Automation.Language.Parser]::ParseInput($line, [ref]$null, [ref]$problems)
        if ($problems.Count -or !$line.Contains("model ''one''") -or !$line.Contains("--context $($window * 1024) --parallel 1") -or
            !$line.Contains('--host 127.0.0.1 --port 8910') -or !$line.Contains('--temperature 0')) { throw $line }
        $index = if ($window -ge 400) { 'int8' } else { 'bf16' }
        if ($mode -eq 'Off') {
            if (!$line.Contains('hkv=off') -or $line.Contains('hkv_graphs=')) { throw $line }
        } elseif (!$line.Contains("hkv=int8,hkv_index_mode=$index,hkv_hot_tokens=512,hkv_refresh_interval=32,hkv_layer_mask=all,hkv_graphs=nonrefresh") -or
                  !$line.Contains($paths.ColdDir)) { throw $line }
        if ($mode -eq 'GraphDraft') {
            if (!$line.Contains('--drafter-bits 4') -or !$line.Contains($paths.DrafterPath) -or $line.Contains('--no-drafts')) { throw $line }
        } elseif (!$line.Contains('--no-drafts') -or $line.Contains('--drafter')) { throw $line }
        $passed++
        "PASS $mode $window context=$($window * 1024)"
    }
}
$bad = @(
    @{Mode='GraphDraft'; Window=1024}, @{Window=12}, @{Port=0}, @{Port=65536},
    @{HostAddr='invalid address'}, @{Mode='unknown'}, @{ModelPath=' '}, @{Mode='GraphDraft'; DrafterPath=' '}
)
foreach ($spec in $bad) {
    $params = $paths.Clone()
    foreach ($k in $spec.Keys) { $params[$k] = $spec[$k] }
    $rejected = $false
    try { $null = & $scriptPath @params -PrintCommand } catch { $rejected = $true }
    if (!$rejected) { throw "Expected rejection of $($spec.Keys)" }
}
$save = @{}
try {
    foreach ($k in 'TF_MODEL_DIR','TF_DRAFTER_DIR','TF_HKV_DIR','TF_POLICY') {
        $save[$k] = [Environment]::GetEnvironmentVariable($k, 'Process')
    }
    $env:TF_MODEL_DIR = $paths.ModelPath
    $env:TF_DRAFTER_DIR = $paths.DrafterPath
    $env:TF_HKV_DIR = $paths.ColdDir
    $env:TF_POLICY = 'graphs=off'
    $line = & $scriptPath -Mode GraphDraft -Port 8123 -Window 128
    if (!$line.Contains('--port 8123') -or !$line.Contains($paths.ColdDir) -or !$line.Contains($paths.DrafterPath) -or
        $env:TF_POLICY -ne 'graphs=off' -or $line -notmatch 'zig-out\\(native-hip\\)?bin\\tensorfold-native\.exe') { throw $line }
} finally {
    foreach ($k in $save.Keys) { [Environment]::SetEnvironmentVariable($k, $save[$k], 'Process') }
}
if (Test-Path -LiteralPath $demo) { throw 'Preview created files' }
"PASS $passed previews, $($bad.Count) rejections, environment defaults and no writes"
