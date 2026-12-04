param(
    # Mirrors the Makefile targets; 'build' is kept as an alias of 'all'.
    [ValidateSet('all','build','check','sweep','sweep-all','run','help','diag','profile','clean','usecase')]
    [string]$Action = 'all',
    [ValidateSet('ab','rounds','state','recomp','dispatches','crossover','latency','blockfill','tracking','gpureads','gather','inflight','inflight-wide')]
    [string]$Preset = 'ab',
    # hmab.py rejects an unknown name. Keep the default in sync with tools/usecases.py.
    [string]$Usecase = 'scattered',
    [string[]]$RunArgs = @(),
    [int]$Frames = 60,
    [int]$Warmup = 10,
    [ValidateSet('block','spin')]
    [string]$Wait = 'block',
    [ValidateSet('all','build','cpu','mem','gpu','pattern','sched','rebar','nvapi')]
    [string]$Step = 'all',
    # Host compiler of the CPU phase in the binary that run/check/sweep/help use:
    # clang = build\hmab.exe (main), msvc = build\hmab-msvc.exe (reference). Both are always built.
    [ValidateSet('clang','msvc')]
    [string]$CpuBuild = 'clang',
    # profile: Nsight Systems (nsys) or Nsight Compute (ncu); hmab flags as one string
    [ValidateSet('nsys','ncu')]
    [string]$Profiler = 'nsys',
    [string]$Kernel = '',
    [string]$ProfileArgs = ''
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
    $environment = & $env:ComSpec /d /c "call `"$vcvars`" >nul 2>nul && set"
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
$binary = Join-Path $build $(if ($CpuBuild -eq 'msvc') { 'hmab-msvc.exe' } else { 'hmab.exe' })
$driver = Join-Path $PSScriptRoot 'scripts\hmab.py'
$env:HMAB_BIN = $binary
switch ($Action) {
    'check' { & python $driver check }
    'sweep' { & python $driver sweep $Preset --frames $Frames --warmup $Warmup --wait $Wait }
    'usecase' { & python $driver usecase $Usecase --frames $Frames --warmup $Warmup --wait $Wait }
    'sweep-all' {
        # Same list as PRESETS in cuda-lab/Makefile; keep the two in sync.
        foreach ($p in @('ab','rounds','state','recomp','dispatches','crossover','latency','blockfill','tracking','gpureads','gather','inflight','inflight-wide')) {
            & python $driver sweep $p --frames $Frames --warmup $Warmup --wait $Wait
            if ($LASTEXITCODE -ne 0) { throw "Sweep failed: $p" }
        }
    }
    'run' { & $binary @RunArgs }
    'help' { & $binary --help }
    'diag' { & python (Join-Path $PSScriptRoot 'scripts\diag.py') $Step }
    'profile' {
        $extra = @('--profiler', $Profiler, "--args=$ProfileArgs")
        if ($Kernel) { $extra += @('--kernel', $Kernel) }
        & python $driver profile @extra
    }
}
if ($LASTEXITCODE -ne 0) { throw "HMAB action failed: $Action (exit $LASTEXITCODE)" }
