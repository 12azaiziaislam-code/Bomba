# Genesis 2D - repeatable 10k-agent performance gate (Windows PowerShell)
#
# Runs the real perf_10k world (10,000 total citizens, 300 release frames at
# time_scale=1.0) through the ignored `perf_gate_10k_release` test. The test
# prints the measured mean/median/p95/max frame time and peak memory, then
# fails if the mean exceeds 33 ms or memory exceeds 1 GiB. Those bounds are
# tripwires with ~2.4x headroom over the documented ~13.5 ms/frame result, not
# a 60 FPS guarantee.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\perf_gate.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\perf_gate.ps1 -TargetDir D:\cargo-target
#
# Normal CI stays fast because the test is #[ignore]; this script opts in.

[CmdletBinding()]
param(
    [string]$TargetDir = ''
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if ($TargetDir -ne '') {
    $env:CARGO_TARGET_DIR = $TargetDir
} elseif (-not $env:CARGO_TARGET_DIR) {
    $env:CARGO_TARGET_DIR = Join-Path $env:TEMP 'genesis_perf_gate_target'
}

if (Get-Command sccache -ErrorAction SilentlyContinue) {
    $env:RUSTC_WRAPPER = 'sccache'
    if (-not $env:SCCACHE_DIR) {
        $env:SCCACHE_DIR = Join-Path $env:LOCALAPPDATA 'sccache-genesis'
    }
    & cmd.exe /c "sccache --start-server >nul 2>nul"
}

Write-Host "CARGO_TARGET_DIR=$env:CARGO_TARGET_DIR" -ForegroundColor DarkGray
Write-Host "cargo test --release --bin genesis_sim_gpu perf_gate_10k_release -- --ignored --nocapture --test-threads=1" -ForegroundColor Cyan

& cargo test --release --quiet --bin genesis_sim_gpu perf_gate_10k_release -- --ignored --nocapture --test-threads=1
$code = $LASTEXITCODE
if ($code -ne 0) {
    Write-Host "Performance gate FAILED with exit code $code" -ForegroundColor Red
    exit $code
}

Write-Host "Performance gate PASSED" -ForegroundColor Green
exit 0
