# Genesis 2D - reproducible lab experiment sweep (Windows PowerShell)
#
# Runs a named experiment preset over its seeds x variants, writes the CSVs and
# summary under lab_out\<name>, and prints that output path.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\lab_experiment.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\lab_experiment.ps1 -Config baseline
#   powershell -ExecutionPolicy Bypass -File scripts\lab_experiment.ps1 -Config tiny -TargetDir D:\cargo-target
#
# Presets: tiny (2 seeds x 3 variants, 40 ticks), baseline (8 seeds x 3 variants).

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
    # Sibling target dir used by the wave worktrees, if present.
    $sibling = Join-Path (Split-Path -Parent $root) 'w_lab_experiments_target'
    if (Test-Path (Split-Path -Parent $sibling)) {
        $env:CARGO_TARGET_DIR = $sibling
    }
}

Write-Host "cargo run --release --bin lab_experiment -- --config $Config" -ForegroundColor Cyan
cargo run --release --quiet --bin lab_experiment -- --config $Config
if ($LASTEXITCODE -ne 0) {
    throw "lab experiment '$Config' failed with exit code $LASTEXITCODE"
}

$out = Join-Path $root "lab_out\$Config"
Write-Host ""
Write-Host "Output: $out" -ForegroundColor Green
Write-Host "Summary: $(Join-Path $out 'summary.json')"
