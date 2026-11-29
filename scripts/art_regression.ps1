# art_regression.ps1 - headless golden-hash check for procedural pixel art.
#
# Renders seven deterministic contact sheets (humanoids, animals, buildings,
# construction stages, fire, ruins, terrain), hashes each PPM with SHA-256 and
# compares the digest against tests/golden_art.txt. No GPU, window or display
# is required.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\art_regression.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\art_regression.ps1 -Update
#   powershell -ExecutionPolicy Bypass -File scripts\art_regression.ps1 -TargetDir ..\w_visual_regression_target
#
# -Update rewrites tests/golden_art.txt. Only do that when the art change is
# intentional, then commit the updated golden file with the art.

[CmdletBinding()]
param(
    # Refresh the committed hashes instead of comparing against them.
    [switch]$Update,

    # libtest name filter. The default runs every visual_regression test.
    [string]$Filter = 'visual_regression',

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

if ($Update) {
    $env:GENESIS_UPDATE_GOLDEN = '1'
    Write-Host 'Updating tests\golden_art.txt from the current renderer...' -ForegroundColor Yellow
} else {
    Remove-Item Env:GENESIS_UPDATE_GOLDEN -ErrorAction SilentlyContinue
}

Write-Host "cargo test --release $Filter -- --test-threads=1 --nocapture" -ForegroundColor Cyan
& cargo test --release $Filter -- --test-threads=1 --nocapture
$code = $LASTEXITCODE

if ($Update -and $code -eq 0) {
    Write-Host 'Goldens updated. Review the diff of tests\golden_art.txt before committing.' -ForegroundColor Green
}

exit $code
