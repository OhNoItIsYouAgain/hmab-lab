param(
    # Mirrors the Makefile targets of this folder. d3d12-lab is one diagnostic, not a lab:
    # only all (build), diag, help and clean exist (README.md).
    [ValidateSet('all','build','diag','help','clean')]
    [string]$Action = 'all',
    [ValidateSet('d3d12copy','info')]
    [string]$Step = 'd3d12copy'
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
foreach ($v in @('MAKEFLAGS','MFLAGS','MAKELEVEL','MAKEOVERRIDES')) { Remove-Item -Path "Env:$v" -ErrorAction SilentlyContinue }
$build = Join-Path $PSScriptRoot 'build'
if ($Action -eq 'clean') {
    Remove-Item -Recurse -Force -LiteralPath $build -ErrorAction SilentlyContinue
    exit 0
}
if ($Action -eq 'help') {
    Write-Output 'd3d12-lab: one diagnostic (README.md). make diag LAB=d3d12-lab [STEP=d3d12copy|info]'
    exit 0
}
# clang-cl links with the MSVC toolset and the Windows SDK: load their environment.
if (-not $env:INCLUDE -or -not $env:LIB) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $candidates = @('C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat')
    if (Test-Path -LiteralPath $vswhere) {
        $install = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($install) { $candidates = @((Join-Path $install 'VC\Auxiliary\Build\vcvars64.bat')) + $candidates }
    }
    $vcvars = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (-not $vcvars) { throw 'MSVC x64 tools not found. Run from an x64 Native Tools PowerShell or install C++ Build Tools.' }
    $environment = & $env:ComSpec /d /c "call `"$vcvars`" >nul 2>nul && set"
    if ($LASTEXITCODE -ne 0) { throw 'vcvars64 failed' }
    foreach ($line in $environment) {
        if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') }
    }
}
$clang = Get-Command clang-cl -ErrorAction SilentlyContinue
$clangPath = if ($clang) { $clang.Source } else {
    @("$env:VCINSTALLDIR\Tools\Llvm\x64\bin\clang-cl.exe", 'C:\BuildTools\VC\Tools\Llvm\x64\bin\clang-cl.exe') |
        Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
}
if (-not $clangPath) { throw 'clang-cl not found: install the Visual Studio component "C++ Clang tools for Windows"' }
# The CPU phase is cuda-lab's (shared, as in vulkan-lab), built with the clang-cl lines of
# cuda-lab/cpu-flags.txt so that it is the same code as in hmab.exe.
$root = Split-Path -Parent $PSScriptRoot
$flags = @{}
foreach ($line in Get-Content -LiteralPath (Join-Path $root 'cuda-lab\cpu-flags.txt')) {
    $l = ($line -split '#', 2)[0].Trim()
    if ($l -match '^([^:]+):(.*)$') { $flags[$matches[1].Trim()] = @($matches[2].Trim() -split '\s+' | Where-Object { $_ }) }
}
foreach ($n in @('clang-cl', 'clang-cl-isa')) { if (-not $flags.ContainsKey($n)) { throw "cuda-lab/cpu-flags.txt: missing $n line" } }
New-Item -ItemType Directory -Force -Path $build | Out-Null
$exe = Join-Path $build 'd3d12copy.exe'
$cargs = @('/nologo', '/std:c++17') + $flags['clang-cl'] + @('/MT', '/DNDEBUG') + $flags['clang-cl-isa'] +
    @("-I$(Join-Path $root 'common')", "-I$(Join-Path $root 'cuda-lab\src')",
      (Join-Path $PSScriptRoot 'diag\d3d12copy.cpp'), (Join-Path $root 'cuda-lab\src\cpu_phase.cpp'),
      "/Fe$exe", "/Fo$build\", '/link', 'd3d12.lib', 'dxgi.lib', 'd3dcompiler.lib')
& $clangPath @cargs
if ($LASTEXITCODE -ne 0) { throw 'd3d12copy build failed' }
if ($Action -eq 'diag') {
    $env:D3D12COPY_BIN = $exe
    & python (Join-Path $PSScriptRoot 'scripts\diag.py') $Step
    if ($LASTEXITCODE -ne 0) { throw "diag failed: $Step (exit $LASTEXITCODE)" }
}
