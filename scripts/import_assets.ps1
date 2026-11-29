# Genesis 2D - import external pixel art into assets/ai (Windows PowerShell)
#
# Validates PNGs named after design/atlas_manifest.json ids, then writes
# assets/ai/<id>.png plus assets/ai/imported.json. Never edits the manifest or
# the packed atlas. See docs/AI_ASSETS.md for the full contract.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\import_assets.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\import_assets.ps1 -Source C:\art\drop
#   powershell -ExecutionPolicy Bypass -File scripts\import_assets.ps1 -Source drop -Quantize -Downscale
#   powershell -ExecutionPolicy Bypass -File scripts\import_assets.ps1 -DryRun

param(
    [string]$Source = "tools\fixtures\ai_sample",
    [string]$Out = "assets\ai",
    [string]$Manifest = "",
    [int]$MaxColours = 16,
    [switch]$Quantize,
    [switch]$Downscale,
    [switch]$PadToCell,
    [switch]$Strict,
    [switch]$DryRun,
    [switch]$Quiet,
    [string]$Python = "python"
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$tool = Join-Path $repo "tools\import_assets.py"
if (-not (Test-Path $tool)) {
    throw "importer not found: $tool"
}
if (-not (Test-Path $Source)) {
    throw "input folder not found: $Source"
}

$arguments = @($tool, "--input", $Source, "--out", $Out, "--max-colours", "$MaxColours")
if ($Manifest -ne "") {
    $arguments += @("--manifest", $Manifest)
}
if ($Quantize) { $arguments += "--quantize" }
if ($Downscale) { $arguments += "--downscale" }
if ($PadToCell) { $arguments += "--pad-to-cell" }
if ($Strict) { $arguments += "--strict" }
if ($DryRun) { $arguments += "--dry-run" }
if ($Quiet) { $arguments += "--quiet" }

& $Python @arguments
$code = $LASTEXITCODE
if ($code -ne 0) {
    # 2 = bad arguments/manifest, 1 = rejected files or strict warnings.
    throw "import_assets.py failed with exit code $code"
}

if (-not $DryRun) {
    $report = Join-Path $Out "imported.json"
    if (Test-Path $report) {
        Write-Host ""
        Write-Host "Report: $(Resolve-Path -LiteralPath $report)" -ForegroundColor Green
    }
}
