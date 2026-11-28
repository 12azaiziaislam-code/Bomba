# Genesis 2D - fast test runner (Windows PowerShell)
#
# Uses cargo-nextest when available, otherwise falls back to cargo test.
# Reuses a shared target dir + sccache when present.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\test-fast.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\test-fast.ps1 -Filter transport

param(
    [string]$Filter = "",
    [switch]$Ignored,
    [switch]$NoCapture
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (Get-Command sccache -ErrorAction SilentlyContinue) {
    $env:RUSTC_WRAPPER = 'sccache'
    if (-not $env:SCCACHE_DIR) {
        $env:SCCACHE_DIR = Join-Path $env:LOCALAPPDATA 'sccache-genesis'
    }
}
if (-not $env:CARGO_TARGET_DIR) {
    $env:CARGO_TARGET_DIR = Join-Path $env:LOCALAPPDATA 'genesis-target'
}

$hasNextest = [bool](Get-Command cargo-nextest -ErrorAction SilentlyContinue)
$args = @('run', '--release')
if ($hasNextest) {
    if ($Filter -ne "") { $args += @('-E', "test(/$Filter/)") }
    if ($Ignored) { $args += '--run-ignored' }
    Write-Host "cargo nextest $($args -join ' ')" -ForegroundColor Cyan
    & cargo nextest @args
} else {
    $args = @('test', '--release')
    if ($Filter -ne "") { $args += $Filter }
    if ($Ignored) { $args += '--' } else { $args += @('--', '--test-threads=1') }
    if ($Ignored) { $args += '--ignored' }
    if ($NoCapture) { $args += '--nocapture' }
    Write-Host "cargo $($args -join ' ')" -ForegroundColor Cyan
    & cargo @args
}
