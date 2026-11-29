# Genesis 2D - static lab dashboard (Windows PowerShell)
#
# Builds lab_out\report.html from the per-run CSVs and summary.json files under
# a results tree. Pure Python standard library; nothing else to install.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\lab_dashboard.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\lab_dashboard.ps1 -Root lab_out\baseline
#   powershell -ExecutionPolicy Bypass -File scripts\lab_dashboard.ps1 -Root tools\fixtures\lab_sample
#
# The report is a single self-contained HTML file (inline SVG, no JavaScript).

param(
    [string]$Root = "lab_out",
    [string]$Out = "",
    [string]$Title = "",
    [string]$Python = "python"
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$tool = Join-Path $repo "tools\lab_dashboard.py"
if (-not (Test-Path $tool)) {
    throw "dashboard tool not found: $tool"
}

if ($Out -eq "") {
    $Out = Join-Path $Root "report.html"
}

$arguments = @($tool, "--root", $Root, "--out", $Out)
if ($Title -ne "") {
    $arguments += @("--title", $Title)
}

& $Python @arguments
$exit = $LASTEXITCODE
if ($exit -ne 0) {
    throw "lab_dashboard.py failed with exit code $exit"
}

Write-Host ""
Write-Host "Report: $(Resolve-Path -LiteralPath $Out)" -ForegroundColor Green
