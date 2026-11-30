# build_bulk_assets.ps1 - render and import the full 5,947-entry pixel-art pack.
#
# The deterministic exporter is src/bin/export_ai_assets.rs. This wrapper runs
# it, feeds the result through tools/import_assets.py, and writes
# assets/ai/bulk/checksums.json. Pass -Check to rebuild in a temp directory and
# compare against the committed checksums without writing into assets/.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\build_bulk_assets.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\build_bulk_assets.ps1 -Check
#   powershell -ExecutionPolicy Bypass -File scripts\build_bulk_assets.ps1 -Out target\bulk_pack

[CmdletBinding()]
param(
    [string]$Out = '',
    [string]$Source = '',
    [int]$MaxColours = 16,
    [switch]$NoQuantize,
    [switch]$Check,
    [switch]$Keep,
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$arguments = @('tools\build_bulk_assets.py', '--max-colours', "$MaxColours")
if ($Out -ne '') { $arguments += @('--out', $Out) }
if ($Source -ne '') { $arguments += @('--src', $Source) }
if ($NoQuantize) { $arguments += '--no-quantize' }
if ($Check) { $arguments += '--check' }
if ($Keep) { $arguments += '--keep' }

& $Python @arguments
exit $LASTEXITCODE
