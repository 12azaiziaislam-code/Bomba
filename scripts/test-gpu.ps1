# Genesis 2D - GPU parity / performance tests (opt-in)
#
# This does NOT speed up rustc. It exercises the optional `gpu` feature so the
# agent/cohort math can run on the GPU and be compared against the CPU path.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\test-gpu.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\test-gpu.ps1 -Bench

param(
    [switch]$Bench
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not $env:CARGO_TARGET_DIR) {
    $env:CARGO_TARGET_DIR = Join-Path $env:LOCALAPPDATA 'genesis-target'
}

Write-Host "GPU characteristics:" -ForegroundColor Cyan
$nvsmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvsmi) { & nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader } else { Write-Host "nvidia-smi not found (non-NVIDIA GPU or no driver)." }

Write-Host ""
Write-Host "Running GPU parity tests (must match the CPU path within tolerance)..." -ForegroundColor Cyan
cargo test --release --features gpu gpu_ -- --test-threads=1
if ($LASTEXITCODE -ne 0) { throw "GPU parity tests failed" }

if ($Bench) {
    Write-Host ""
    Write-Host "Running GPU benchmark..." -ForegroundColor Cyan
    cargo test --release --features gpu -- --ignored --nocapture gpu_bench
}

Write-Host ""
Write-Host "Note: the default (non-feature) build always uses the CPU fallback." -ForegroundColor Green
