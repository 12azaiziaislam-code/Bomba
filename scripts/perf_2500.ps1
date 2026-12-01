# Genesis 2D - 2,500-citizen real-time frame benchmark (Windows PowerShell)
#
# Runs the ignored release benchmark over seeds [1, 42, 2026]. Each seed builds
# a real 2,500+ citizen world, warms it up, then switches to time_scale=1.0 and
# advances 300 frames of 0.0167 s. It prints full frame simulation ms,
# beings/fauna step ms, RNN/NEAT census, courtship pairs/bursts, pregnancy and
# trace row counts, and the estimated FPS with a 6 ms draw budget.
#
# This is deliberately NOT part of the normal test suite: three 2,500-citizen
# worlds plus warmup take a while even in release mode.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\perf_2500.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\perf_2500.ps1 -TargetDir D:\cargo-target
#
# Normal integrity tests:
#   cargo test --release perf_2500 -- --test-threads=1

[CmdletBinding()]
param(
    # Optional cargo target directory. Defaults to the sibling
    # w_perf_2500_target used by this worktree, then to cargo's normal target.
    [string]$TargetDir = '',

    # libtest name filter. The default is the exact ignored benchmark.
    [string]$Filter = 'perf_2500_headless_benchmark'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if ($TargetDir -ne '') {
    $env:CARGO_TARGET_DIR = $TargetDir
} elseif (-not $env:CARGO_TARGET_DIR) {
    $sibling = Join-Path (Split-Path -Parent $root) 'w_perf_2500_target'
    if (Test-Path (Split-Path -Parent $sibling)) {
        $env:CARGO_TARGET_DIR = $sibling
    }
}

if (Get-Command sccache -ErrorAction SilentlyContinue) {
    $env:RUSTC_WRAPPER = 'sccache'
    if (-not $env:SCCACHE_DIR) {
        $env:SCCACHE_DIR = Join-Path $env:LOCALAPPDATA 'sccache-genesis'
    }
    # Already-running servers report "Address in use" on stderr; route it
    # through cmd so PowerShell's Stop preference does not treat it as fatal.
    & cmd.exe /c "sccache --start-server >nul 2>nul"
}

Write-Host "cargo test --release --bin genesis_sim_gpu $Filter -- --ignored --nocapture --test-threads=1" -ForegroundColor Cyan
& cargo test --release --quiet --bin genesis_sim_gpu $Filter -- --ignored --nocapture --test-threads=1
if ($LASTEXITCODE -ne 0) {
    throw "2,500-citizen benchmark failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "Record the per-seed min/median/max lines in docs\PERF_2500.md" -ForegroundColor Green
