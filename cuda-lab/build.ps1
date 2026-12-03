param(
    [ValidateSet('build','check','sweep','sweep-all','run','help')]
    [string]$Action = 'build',
    [ValidateSet('ab','rounds','state','recomp','dispatches','crossover','latency')]
    [string]$Preset = 'ab',
    [string[]]$RunArgs = @(),
    [int]$Frames = 60,
    [int]$Warmup = 10
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
# CUDA's host compiler requires the MSVC and Windows SDK environment, not just cl.exe on PATH.
if (-not $env:INCLUDE -or -not $env:LIB) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $candidates = @('C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat')
    if (Test-Path -LiteralPath $vswhere) {
        $install = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($install) { $candidates = @((Join-Path $install 'VC\Auxiliary\Build\vcvars64.bat')) + $candidates }
    }
    $vcvars = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (-not $vcvars) { throw 'MSVC x64 tools not found. Run from an x64 Native Tools PowerShell or install C++ Build Tools.' }
    $environment = & $env:ComSpec /d /c "call `"$vcvars`" >nul && set"
    if ($LASTEXITCODE -ne 0) { throw 'vcvars64 failed' }
    foreach ($line in $environment) {
        if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') }
    }
}
foreach ($tool in @('nvcc','cl','cmake','nmake','python')) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "Required tool missing from PATH: $tool" }
}
$build = Join-Path $PSScriptRoot 'build'
& cmake -S $PSScriptRoot -B $build -G 'NMake Makefiles' -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed' }
& cmake --build $build --config Release
if ($LASTEXITCODE -ne 0) { throw 'CUDA build failed' }
$binary = Join-Path $build 'hmab.exe'
$driver = Join-Path $PSScriptRoot 'scripts\hmab.py'
$env:HMAB_BIN = $binary
switch ($Action) {
    'check' { & python $driver check }
    'sweep' { & python $driver sweep $Preset --frames $Frames --warmup $Warmup }
    'sweep-all' {
        foreach ($p in @('ab','rounds','state','recomp','dispatches','crossover','latency')) {
            & python $driver sweep $p --frames $Frames --warmup $Warmup
            if ($LASTEXITCODE -ne 0) { throw "Sweep failed: $p" }
        }
    }
    'run' { & $binary @RunArgs }
    'help' { & $binary --help }
}
if ($LASTEXITCODE -ne 0) { throw "HMAB action failed: $Action (exit $LASTEXITCODE)" }
