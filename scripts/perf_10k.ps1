# Genesis 2D - 10,000-citizen bounded-cognition benchmark (Windows PowerShell)
#
# Runs the ignored release benchmark over seeds [1, 42, 2026]. Each seed builds
# a real 10,000-citizen world, caps fully simulated cognition at 2,400 citizens,
# warms the world up, then switches to time_scale=1.0 and advances 300 frames of
# 0.0167 s. Dormant citizens remain in regional cohorts and still integrate
# elapsed time. The benchmark prints total/active/dormant population, sim ms,
# active think ms, memory, RNN/NEAT split, births/deaths and FPS.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\perf_10k.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\perf_10k.ps1 -TargetDir D:\cargo-target
#
# Normal integrity tests:
#   cargo test --release perf_10k -- --test-threads=1

[CmdletBinding()]
param(
    [string]$TargetDir = '',
    [string]$Filter = 'perf_10k_headless_benchmark'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if ($TargetDir -ne '') {
    $env:CARGO_TARGET_DIR = $TargetDir
} elseif (-not $env:CARGO_TARGET_DIR) {
    $sibling = Join-Path (Split-Path -Parent $root) 'w_perf_10k_live_target'
    if (Test-Path (Split-Path -Parent $sibling)) {
        $env:CARGO_TARGET_DIR = $sibling
    }
}

if (Get-Command sccache -ErrorAction SilentlyContinue) {
    $env:RUSTC_WRAPPER = 'sccache'
    if (-not $env:SCCACHE_DIR) {
        $env:SCCACHE_DIR = Join-Path $env:LOCALAPPDATA 'sccache-genesis'
    }
    & cmd.exe /c "sccache --start-server >nul 2>nul"
}

Write-Host "cargo test --release --bin genesis_sim_gpu $Filter -- --ignored --nocapture --test-threads=1" -ForegroundColor Cyan
& cargo test --release --quiet --bin genesis_sim_gpu $Filter -- --ignored --nocapture --test-threads=1
if ($LASTEXITCODE -ne 0) {
    throw "10,000-citizen benchmark failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "Record the per-seed lines in docs\PERF_10K.md" -ForegroundColor Green
