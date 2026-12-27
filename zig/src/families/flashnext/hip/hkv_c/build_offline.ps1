[CmdletBinding()]
param([string]$HipRoot = $env:HIP_PATH)
$ErrorActionPreference = 'Stop'
if (-not $HipRoot) {
    $HipRoot = Split-Path (Split-Path (Get-Command hipcc.exe -ErrorAction Stop).Source)
}
$HipRoot = (Resolve-Path -LiteralPath $HipRoot).Path
$bin = Join-Path $HipRoot 'bin'
$out = Join-Path $PSScriptRoot 'out'
[void][System.IO.Directory]::CreateDirectory($out)
$oldPath, $oldHip, $oldTmp, $oldTemp = $env:PATH, $env:HIP_PATH, $env:TMP, $env:TEMP
$oldPlatform, $oldTargets = $env:HIP_PLATFORM, $env:AMDGPU_TARGETS

function Invoke-HkvBuildStep([string]$Tool, [string[]]$Arguments) {
    Write-Host "$Tool $($Arguments -join ' ')"
    & (Join-Path $bin $Tool) @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Tool failed with exit $LASTEXITCODE" }
}

function Read-HkvDeviceImage([string]$Path) {
    $data = [IO.File]::ReadAllBytes($Path)
    $text = [Text.Encoding]::ASCII.GetString($data)
    $start = $text.IndexOf('__CLANG_OFFLOAD_BUNDLE__', [StringComparison]::Ordinal)
    if ($start -lt 0) { throw "Missing clang offload bundle in $Path" }
    $count = [BitConverter]::ToUInt64($data, $start + 24)
    $pos = $start + 32
    for ($i = 0; $i -lt $count; $i++) {
        $offset = [int][BitConverter]::ToUInt64($data, $pos)
        $size = [int][BitConverter]::ToUInt64($data, $pos + 8)
        $length = [int][BitConverter]::ToUInt64($data, $pos + 16)
        $target = $text.Substring($pos + 24, $length)
        $pos += 24 + $length
        if (-not $target.EndsWith('amdgcn-amd-amdhsa--gfx1201')) { continue }
        $elf = [byte[]]::new($size)
        [Array]::Copy($data, $start + $offset, $elf, 0, $size)
        if ([BitConverter]::ToUInt32($elf, 0) -ne 0x464c457f -or [BitConverter]::ToUInt16($elf, 18) -ne 224) {
            throw "Invalid AMDGPU ELF in $Path"
        }
        return ,$elf
    }
    throw "Missing gfx1201 target in $Path"
}

Push-Location -LiteralPath $PSScriptRoot
try {
    $env:TMP = $env:TEMP = $out
    $env:HIP_PATH = $HipRoot
    $env:HIP_PLATFORM = 'amd'
    $env:AMDGPU_TARGETS = 'gfx1201'
    $env:PATH = "$bin;$oldPath"
    $cpu = @('-std=c++17', '-O2', '-ffp-contract=off', '-Wall', '-Wextra', '-Werror')
    $gpu = @('-std=c++17', '--offload-arch=gfx1201', '-O3', '-ffp-contract=off', '-fdenormal-fp-math=ieee')
    foreach ($layout in 'amdgcn\bitcode', 'lib\llvm\amdgcn\bitcode') {
        $bc = Join-Path $HipRoot $layout
        if (Test-Path -LiteralPath (Join-Path $bc 'ocml.bc')) {
            $gpu += "--hip-device-lib-path=$bc"
            break
        }
    }
    Invoke-HkvBuildStep 'clang.exe' @('-std=c11', '-Werror', '-x', 'c', '-fsyntax-only', 'hkv_abi.h')
    foreach ($name in 'hkv_store', 'hkv_cpu') {
        Invoke-HkvBuildStep 'clang++.exe' ($cpu + @('-c', "$name.cpp", '-o', "out/$name.obj"))
    }
    Invoke-HkvBuildStep 'clang++.exe' ($cpu + @('test_bridge.cpp', 'out/hkv_store.obj', 'out/hkv_cpu.obj',
        '-o', 'out/test_bridge.exe'))
    foreach ($name in 'hkv_gpu', 'test_qwen_gpu') {
        Invoke-HkvBuildStep 'clang++.exe' ($gpu + @('-x', 'hip', '-c', "$name.hip", '-o', "out/$name.obj"))
    }
    Invoke-HkvBuildStep 'llvm-lib.exe' @('/out:out/hkv.lib', 'out/hkv_store.obj', 'out/hkv_cpu.obj', 'out/hkv_gpu.obj')
    Invoke-HkvBuildStep 'clang++.exe' ($gpu + @('out/test_qwen_gpu.obj', 'out/hkv.lib',
        (Join-Path $HipRoot 'lib\amdhip64.lib'), '-o', 'out/test_qwen_gpu.exe'))
    $device = Read-HkvDeviceImage (Join-Path $out 'hkv_gpu.obj')
    foreach ($file in 'hkv.lib', 'test_qwen_gpu.exe') {
        $image = Read-HkvDeviceImage (Join-Path $out $file)
        if (-not [Linq.Enumerable]::SequenceEqual($device, $image)) { throw "Device image mismatch in $file" }
    }
    $elfPath = Join-Path $out 'hkv_gfx1201.hsaco'
    [IO.File]::WriteAllBytes($elfPath, $device)
    $headers = & (Join-Path $bin 'llvm-readobj.exe') --file-headers $elfPath
    if ($LASTEXITCODE -ne 0 -or -not ($headers -match 'EF_AMDGPU_MACH_AMDGCN_GFX1201')) {
        throw 'Unexpected device ELF architecture'
    }
    Write-Host "PASS embedded gfx1201 ELF identical across object, archive and executable ($($device.Length) bytes)"
    Invoke-HkvBuildStep 'clang++.exe' ($gpu + @('-x', 'hip', '-c', 'test_kernels_gpu.hip', '-o', 'out/test_kernels_gpu.obj'))
    Invoke-HkvBuildStep 'clang++.exe' ($gpu + @('out/test_kernels_gpu.obj', 'out/hkv_cpu.obj',
        (Join-Path $HipRoot 'lib\amdhip64.lib'), '-o', 'out/test_kernels_gpu.exe'))
    $images = Read-HkvDeviceImage (Join-Path $out 'test_kernels_gpu.exe')
    if (-not [Linq.Enumerable]::SequenceEqual($images, (Read-HkvDeviceImage (Join-Path $out 'test_kernels_gpu.obj')))) {
        throw 'HKV device image mismatch'
    }
    [IO.File]::WriteAllBytes((Join-Path $out 'test_kernels_gfx1201.elf'), $images)
    Invoke-HkvBuildStep 'clang++.exe' ($gpu + @('-x', 'hip', '-c', 'test_graph_gpu.hip', '-o', 'out/test_graph_gpu.obj'))
    Invoke-HkvBuildStep 'clang++.exe' ($gpu + @('out/test_graph_gpu.obj', 'out/hkv_cpu.obj',
        (Join-Path $HipRoot 'lib\amdhip64.lib'), '-o', 'out/test_graph_gpu.exe'))
    $graph = Read-HkvDeviceImage (Join-Path $out 'test_graph_gpu.exe')
    if (-not [Linq.Enumerable]::SequenceEqual($graph, (Read-HkvDeviceImage (Join-Path $out 'test_graph_gpu.obj')))) {
        throw 'graph device image mismatch'
    }
    [IO.File]::WriteAllBytes((Join-Path $out 'test_graph_gfx1201.elf'), $graph)
    Invoke-HkvBuildStep 'clang++.exe' ($gpu + @('-x', 'hip', '-c', 'test_1m_gpu.hip', '-o', 'out/test_1m_gpu.obj'))
    Invoke-HkvBuildStep 'clang++.exe' ($gpu + @('out/test_1m_gpu.obj',
        (Join-Path $HipRoot 'lib\amdhip64.lib'), '-o', 'out/test_1m_gpu.exe'))
    $longWindow = Read-HkvDeviceImage (Join-Path $out 'test_1m_gpu.exe')
    if (-not [Linq.Enumerable]::SequenceEqual($longWindow, (Read-HkvDeviceImage (Join-Path $out 'test_1m_gpu.obj')))) {
        throw '1M device image mismatch'
    }
    [IO.File]::WriteAllBytes((Join-Path $out 'test_1m_gfx1201.elf'), $longWindow)
    Get-ChildItem -LiteralPath $out -File | Where-Object { $_.Extension -in '.obj','.lib','.exe','.hsaco' } |
        Select-Object Name,Length
    Write-Host 'PASS offline gfx1201 build. No tests launched.'
} finally {
    Pop-Location
    $env:PATH, $env:HIP_PATH, $env:TMP, $env:TEMP = $oldPath, $oldHip, $oldTmp, $oldTemp
    $env:HIP_PLATFORM, $env:AMDGPU_TARGETS = $oldPlatform, $oldTargets
}
