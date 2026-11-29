# Genesis 2D - portable mind export + cross-world evaluation (Windows PowerShell)
#
# Runs one mind through three scenarios:
#   baseline  (same world seed)
#   new_seed  (same food/hazard, new world seed)
#   variant   (same world seed, scarcer food, stronger hazards)
# and prints survival / energy / accuracy plus the transfer gap.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\mind_transfer.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\mind_transfer.ps1 -Seed 11 -Agents 256 -Ticks 500
#   powershell -ExecutionPolicy Bypass -File scripts\mind_transfer.ps1 -Export lab_out\best.mind
#   powershell -ExecutionPolicy Bypass -File scripts\mind_transfer.ps1 -Mind lab_out\best.mind
#   powershell -ExecutionPolicy Bypass -File scripts\mind_transfer.ps1 -TargetDir D:\cargo-target

param(
    [uint64]$Seed = 7,
    [int]$Agents = 128,
    [int]$Ticks = 300,
    [int]$World = 64,
    [double]$Food = 0.35,
    [double]$Hazard = 1.0,
    [int]$Hidden = 16,
    [string]$Mind = "",
    [string]$Export = "",
    [switch]$NoGpu,
    [string]$TargetDir = ""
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
if ($TargetDir -ne "") {
    $env:CARGO_TARGET_DIR = $TargetDir
} elseif (-not $env:CARGO_TARGET_DIR) {
    # Sibling target dir used by this wave's worktree, if present.
    $sibling = Join-Path (Split-Path -Parent $root) 'w_mind_transfer_target'
    if (Test-Path (Split-Path -Parent $sibling)) {
        $env:CARGO_TARGET_DIR = $sibling
    }
}

$fmt = [System.Globalization.CultureInfo]::InvariantCulture
$argv = @(
    "--seed", "$Seed",
    "--agents", "$Agents",
    "--ticks", "$Ticks",
    "--world", "$World",
    "--food", $Food.ToString("0.######", $fmt),
    "--hazard", $Hazard.ToString("0.######", $fmt),
    "--hidden", "$Hidden"
)
if ($Mind -ne "") { $argv += @("--mind", $Mind) }
if ($Export -ne "") { $argv += @("--export", $Export) }
if ($NoGpu) { $argv += "--no-gpu" }

Write-Host ("cargo run --release --bin mind_transfer -- " + ($argv -join ' ')) -ForegroundColor Cyan
& cargo run --release --quiet --bin mind_transfer -- @argv
if ($LASTEXITCODE -ne 0) {
    throw "mind_transfer failed with exit code $LASTEXITCODE"
}
