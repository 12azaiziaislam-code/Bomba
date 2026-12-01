# Genesis 2D - v12 world save/load benchmark (Windows PowerShell)
#
# Runs the ignored release benchmark over seeds [1, 42, 2026]. For each seed it
# builds a live world at time_scale=200, advances 120 frames, then performs
# three save -> fresh-load roundtrips. It prints population, NEAT/RNN census,
# elapsed days, mutation gene, RNN genome hash, and save/load wall-clock
# min/median/max plus checkpoint size in MB.
#
# This is deliberately NOT part of the normal test suite: the 120-frame world
# build and three roundtrips take about a minute on a desktop CPU.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\save_bench.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\save_bench.ps1 -TargetDir D:\cargo-target
#
# Normal (fast) integrity tests:
#   cargo test --release save_ -- --test-threads=1

[CmdletBinding()]
param(
    # Optional cargo target directory. Defaults to the sibling
    # w_save_bench_target used by this worktree, then to cargo's normal target.
    [string]$TargetDir = '',

    # libtest name filter. The default is the exact ignored benchmark.
    [string]$Filter = 'save_bench_v12_roundtrip_reports_cost'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if ($TargetDir -ne '') {
    $env:CARGO_TARGET_DIR = $TargetDir
} elseif (-not $env:CARGO_TARGET_DIR) {
    $sibling = Join-Path (Split-Path -Parent $root) 'w_save_bench_target'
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
    throw "save benchmark failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "Measurements are also summarised in docs\SAVE_BENCH.md" -ForegroundColor Green
