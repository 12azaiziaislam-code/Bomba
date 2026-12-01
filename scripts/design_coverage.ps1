# design_coverage.ps1 - regenerate the design atlas coverage report.
#
# Reads design/atlas_manifest.json, validates it against the packed-atlas
# constants in src/ui/pixel_sprites.rs, and rewrites:
#   docs/DESIGN_COVERAGE.md
#   design/atlas_coverage.json
#
# The underlying tests also enforce unique ids, known categories/sources,
# in-range slots, summary totals, deterministic output and the 98.00%
# implemented-design-slot threshold. Running this script is the only supported
# way to refresh the two committed report files.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\design_coverage.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\design_coverage.ps1 -TargetDir ..\w_design_coverage_target

[CmdletBinding()]
param(
    # Optional cargo target directory. When empty, cargo's normal target dir or
    # an existing $env:CARGO_TARGET_DIR is used.
    [string]$TargetDir = ''
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if ($TargetDir -ne '') {
    $env:CARGO_TARGET_DIR = $TargetDir
}

$env:GENESIS_WRITE_DESIGN_COVERAGE = '1'
Write-Host 'cargo test --release --bin genesis_sim_gpu design_coverage -- --test-threads=1 --nocapture' -ForegroundColor Cyan
& cargo test --release --bin genesis_sim_gpu design_coverage -- --test-threads=1 --nocapture
$code = $LASTEXITCODE
Remove-Item Env:GENESIS_WRITE_DESIGN_COVERAGE -ErrorAction SilentlyContinue

if ($code -eq 0) {
    Write-Host 'Wrote docs\DESIGN_COVERAGE.md and design\atlas_coverage.json.' -ForegroundColor Green
    Write-Host 'Review the diff before committing; the report is intentionally timestamp-free.' -ForegroundColor DarkGray
} else {
    Write-Host 'Coverage audit failed; report files were not treated as valid.' -ForegroundColor Red
}

exit $code
