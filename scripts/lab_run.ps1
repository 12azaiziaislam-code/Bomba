# Genesis 2D - Phase 0 headless evolution lab (Windows PowerShell)
#
# Runs the ignored `lab_run_smoke` experiment (200 agents x 500 ticks) and
# prints the CSV path it wrote.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\lab_run.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\lab_run.ps1 -TargetDir D:\cargo-target

param(
    [string]$TargetDir = "",
    [string]$Filter = "lab_run_smoke"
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
    $sibling = Join-Path (Split-Path -Parent $root) 'w_lab_runner_target'
    if (Test-Path (Split-Path -Parent $sibling)) {
        $env:CARGO_TARGET_DIR = $sibling
    }
}

Write-Host "cargo test --release $Filter -- --ignored --nocapture" -ForegroundColor Cyan
# Merge all streams through a file: PowerShell treats native stderr as an
# error record otherwise (cargo prints warnings there), which would abort the
# script before the CSV path is parsed.
$log = Join-Path $env:TEMP "genesis_lab_run_$PID.log"
# Run through cmd.exe so cargo's stderr (warnings) never becomes a PowerShell
# error record; capture everything in the log file, then parse it.
& cmd.exe /c "cargo test --release $Filter -- --ignored --nocapture > `"$log`" 2>&1"
$exit = $LASTEXITCODE
$output = Get-Content -Path $log
$output | ForEach-Object { Write-Host $_ }
Remove-Item -Path $log -ErrorAction SilentlyContinue
if ($exit -ne 0) { exit $exit }

$csv = $output |
    Select-String -Pattern 'csv = (.+)$' |
    ForEach-Object { $_.Matches[0].Groups[1].Value.Trim() } |
    Select-Object -Last 1
if ($csv) {
    Write-Host ""
    Write-Host "CSV: $csv" -ForegroundColor Green
} else {
    Write-Host "note: CSV path was not found in the test output" -ForegroundColor Yellow
}
