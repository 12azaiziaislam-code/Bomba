# Genesis 2D - fast test runner (Windows PowerShell)
#
# Default: `testfast` cargo profile (release optimisations, no thin LTO) which
# links far faster and avoids LLVM OOM on this machine.
# Use -Full for the real `release` profile (final verification only).
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\test-fast.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\test-fast.ps1 -Filter transport
#   powershell -ExecutionPolicy Bypass -File scripts\test-fast.ps1 -Full
#   powershell -ExecutionPolicy Bypass -File scripts\test-fast.ps1 -Ignored

param(
    [string]$Filter = "",
    [switch]$Ignored,
    [switch]$Full,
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
$cargoProfileArgs = if ($Full) { @('--release') } else { @('--cargo-profile', 'testfast') }

if ($hasNextest) {
    $args = @('run') + $cargoProfileArgs
    if ($Filter -ne "") { $args += @('-E', "test(/$Filter/)") }
    if ($Ignored) { $args += '--run-ignored' }
    Write-Host "cargo nextest $($args -join ' ')" -ForegroundColor Cyan
    & cargo nextest @args
} else {
    $args = @('test')
    if ($Full) { $args += '--release' } else { $args += @('--profile', 'testfast') }
    if ($Filter -ne "") { $args += $Filter }
    if ($Ignored) { $args += @('--', '--ignored') } else { $args += @('--', '--test-threads=1') }
    if ($NoCapture) { $args += '--nocapture' }
    Write-Host "cargo $($args -join ' ')" -ForegroundColor Cyan
    & cargo @args
}
