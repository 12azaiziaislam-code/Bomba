# Genesis 2D - cognitive A/B experiments (Windows PowerShell)
#
# Runs the paired cognitive sweep (baseline / language / culture / tools / all)
# over a preset's seeds, writes CSVs plus summary.json/report.md under
# lab_out\cog, and prints the measured A/B rows.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\cog_experiment.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\cog_experiment.ps1 -Config micro
#   powershell -ExecutionPolicy Bypass -File scripts\cog_experiment.ps1 -Config tiny -TargetDir D:\cargo-target
#
# Presets: micro (2 seeds, 14 generations, 20 founders),
#          tiny (3 seeds, 24 generations, 32 founders),
#          baseline (6 seeds, 32 generations, 48 founders).

param(
    [string]$Config = "tiny",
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
    $sibling = Join-Path (Split-Path -Parent $root) 'w_cog_exp_target'
    if (Test-Path (Split-Path -Parent $sibling)) {
        $env:CARGO_TARGET_DIR = $sibling
    }
}

$env:GENESIS_COG_PRESET = $Config
Write-Host "cargo test --release --bin genesis_sim_gpu -- --ignored --nocapture cog_exp::tests::run_preset" -ForegroundColor Cyan
cargo test --release --quiet --bin genesis_sim_gpu -- --ignored --nocapture cog_exp::tests::run_preset
if ($LASTEXITCODE -ne 0) {
    throw "cognitive experiment '$Config' failed with exit code $LASTEXITCODE"
}

$out = Join-Path $root "lab_out\cog"
Write-Host ""
Write-Host "Output: $out" -ForegroundColor Green
Write-Host "Summary: $(Join-Path $out 'summary.json')"
Write-Host "Report:  $(Join-Path $out 'report.md')" -ForegroundColor Green
