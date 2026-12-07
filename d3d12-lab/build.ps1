param(
    # Mirrors the Makefile targets; 'build' is kept as an alias of 'all'.
    [ValidateSet('all','build','check','sweep','sweep-all','run','diag','help','clean')]
    [string]$Action = 'all',
    [ValidateSet('ab','rounds','state','recomp','dispatches','crossover','latency','blockfill','tracking','gpureads','gather','rebar','rebar-threads','inflight','inflight-wide')]
    [string]$Preset = 'crossover',
    [string[]]$RunArgs = @(),
    [int]$Frames = 60,
    [int]$Warmup = 10,
    [ValidateSet('block','spin')]
    [string]$Wait = 'block',
    # make diag: the CopyBufferRegion cost diagnostic (diag/d3d12copy.cpp)
    [ValidateSet('d3d12copy','info')]
    [string]$Step = 'd3d12copy'
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
# When started from GNU make, MAKEFLAGS/MFLAGS are inherited; NMake parses MAKEFLAGS
# too and rejects GNU syntax (U1065), so drop them before CMake runs NMake.
foreach ($v in @('MAKEFLAGS','MFLAGS','MAKELEVEL','MAKEOVERRIDES')) { Remove-Item -Path "Env:$v" -ErrorAction SilentlyContinue }
if ($Action -eq 'clean') {
    Remove-Item -Recurse -Force -LiteralPath (Join-Path $PSScriptRoot 'build') -ErrorAction SilentlyContinue
    exit 0
}
# clang-cl links with the MSVC toolset and the Windows SDK, and dxc is the SDK's: load their environment.
if (-not $env:INCLUDE -or -not $env:LIB -or -not $env:WindowsSdkVerBinPath) {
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
foreach ($tool in @('cmake','nmake','python')) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "Required tool missing from PATH: $tool" }
}
$build = Join-Path $PSScriptRoot 'build'
& cmake -S $PSScriptRoot -B $build -G 'NMake Makefiles' -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_COMPILER=$($clangPath.Replace([char]92,[char]47))"
if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed' }
& cmake --build $build --config Release
if ($LASTEXITCODE -ne 0) { throw 'D3D12 build failed' }
$binary = Join-Path $build 'hmab.exe'
$driver = Join-Path $PSScriptRoot 'scripts\hmab.py'
$env:HMAB_BIN = $binary
switch ($Action) {
    'check' { & python $driver check }
    'sweep' { & python $driver sweep $Preset --frames $Frames --warmup $Warmup --wait $Wait }
    'sweep-all' {
        # Same list as PRESETS in d3d12-lab/Makefile; keep the two in sync.
        foreach ($p in @('ab','rounds','state','recomp','dispatches','crossover','latency','blockfill','tracking','gpureads','gather','rebar','rebar-threads','inflight','inflight-wide')) {
            & python $driver sweep $p --frames $Frames --warmup $Warmup --wait $Wait
            if ($LASTEXITCODE -ne 0) { throw "Sweep failed: $p" }
        }
    }
    'run' { & $binary @RunArgs }
    'diag' {
        $env:D3D12COPY_BIN = Join-Path $build 'd3d12copy.exe'
        & python (Join-Path $PSScriptRoot 'scripts\diag.py') $Step
    }
    'help' { & $binary --help }
}
if ($LASTEXITCODE -ne 0) { throw "HMAB action failed: $Action (exit $LASTEXITCODE)" }
