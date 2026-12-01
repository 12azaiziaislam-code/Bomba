# clean_release.ps1 - keep target\release focused on the shipped game binary.
#
# A plain `cargo build --release` also builds the developer tools
# (lab_experiment, mind_transfer, export_ai_assets). Those are useful while
# working, but they clutter the release folder. This script removes every
# top-level artifact except the game executable and the Cargo bookkeeping
# directories, so the folder contains exactly:
#
#   genesis_sim_gpu.exe
#   .cargo-lock, .fingerprint\, build\, deps\, examples\, incremental\
#
# The Cargo directories are kept so the next build stays incremental. Pass
# -PurgeCargo to remove them as well (the next build will then be a full one).
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\clean_release.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\clean_release.ps1 -PurgeCargo

param(
    [string]$TargetDir = "",
    [switch]$PurgeCargo,
    [switch]$Quiet
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot

if ([string]::IsNullOrWhiteSpace($TargetDir)) {
    if (-not [string]::IsNullOrWhiteSpace($env:CARGO_TARGET_DIR)) {
        $TargetDir = Join-Path $repo $env:CARGO_TARGET_DIR
    } else {
        $TargetDir = Join-Path $repo 'target'
    }
}
$release = Join-Path $TargetDir 'release'
if (-not (Test-Path $release)) {
    throw "release directory not found: $release"
}

$gameExe = 'genesis_sim_gpu.exe'
$keepDirs = @('.fingerprint', 'build', 'deps', 'examples', 'incremental')
$keepFiles = @('.cargo-lock')

foreach ($item in Get-ChildItem $release -Force) {
    if ($item.PSIsContainer) {
        if ($PurgeCargo -and ($keepDirs -contains $item.Name)) {
            Remove-Item $item.FullName -Recurse -Force
            if (-not $Quiet) { Write-Host "[clean_release] removed $($item.Name)\" }
        }
        continue
    }
    if ($keepFiles -contains $item.Name) { continue }
    if ($item.Name -eq $gameExe) { continue }
    try {
        Remove-Item $item.FullName -Force
        if (-not $Quiet) { Write-Host "[clean_release] removed $($item.Name)" }
    } catch {
        Write-Warning "[clean_release] could not remove $($item.Name): $($_.Exception.Message)"
    }
}

if (-not (Test-Path (Join-Path $release $gameExe))) {
    Write-Warning "[clean_release] $gameExe is missing; run: cargo build --release --bin genesis_sim_gpu"
} elseif (-not $Quiet) {
    Write-Host "[clean_release] kept $release\$gameExe" -ForegroundColor Green
}
