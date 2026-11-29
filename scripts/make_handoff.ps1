# make_handoff.ps1 - package the code-only character handoff kit.
#
# Creates handoff/characters_code_ai.zip with:
#   README.md                  (from handoff/README.md)
#   spec.md, rubric.md, ...    (from handoff/characters/)
#   full/, preview/            (exact source copies and before.png)
#
# It contains no raster assets: all art is procedural Rust.
#
# Usage
#   powershell -File scripts/make_handoff.ps1
#   powershell -File scripts/make_handoff.ps1 -Out C:\temp\chars.zip
#
# The zip is verified after writing (entry count + required members).

[CmdletBinding()]
param(
    [string]$Out = 'handoff/characters_code_ai.zip',
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$source = Join-Path $repo 'handoff/characters'
$readme = Join-Path $repo 'handoff/README.md'
if (-not (Test-Path $source)) { throw "Missing handoff source directory: $source" }
if (-not (Test-Path $readme)) { throw "Missing handoff README: $readme" }

if ([System.IO.Path]::IsPathRooted($Out)) { $zipPath = $Out }
else { $zipPath = Join-Path $repo $Out }

New-Item -ItemType Directory -Force (Split-Path -Parent $zipPath) | Out-Null
if (Test-Path $zipPath) { Remove-Item $zipPath -Force }

$staging = Join-Path ([System.IO.Path]::GetTempPath()) ('handoff_' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force $staging | Out-Null

try {
    Copy-Item $readme (Join-Path $staging 'README.md') -Force
    Copy-Item (Join-Path $source '*') $staging -Recurse -Force

    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        $staging,
        $zipPath,
        [System.IO.Compression.CompressionLevel]::Optimal,
        $false)

    $required = @(
        'README.md',
        'spec.md',
        'rubric.md',
        'patch_protocol.md',
        'build_and_test.md',
        'source.rs',
        'deps.md',
        'tests.rs',
        'improve_tasks.md',
        'full/pixel_sprites.rs',
        'full/outfit_variants.rs',
        'full/related_enums.rs',
        'preview/before.png'
    )

    $zip = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
    try {
        $names = $zip.Entries | ForEach-Object { $_.FullName.Replace('\', '/') }
        $missing = @()
        foreach ($r in $required) {
            if (-not ($names -contains $r)) { $missing += $r }
        }
        if ($missing.Count -gt 0) {
            throw "Zip is missing required members: $($missing -join ', ')"
        }
        $count = $zip.Entries.Count
    }
    finally { $zip.Dispose() }

    $sizeKb = [math]::Round((Get-Item $zipPath).Length / 1KB, 1)
    Write-Host "[make_handoff] wrote $zipPath"
    Write-Host "[make_handoff] entries: $count, size: ${sizeKb} KB, required members: $($required.Count)/$($required.Count)"
}
finally {
    if (Test-Path $staging) { Remove-Item -Recurse -Force $staging -ErrorAction SilentlyContinue }
}
