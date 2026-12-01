# release_package.ps1 - build and package a Windows release of Genesis 2D.
#
# Produces, under dist/ by default:
#   Genesis2D-<version>-win64.zip
#   Genesis2D-<version>-win64.zip.sha256
#
# The zip contains a single top-level folder with the executable, README.md,
# LICENSE, assets/ and docs/. assets/data is the runtime override pack (the
# game also embeds a copy, but shipping it keeps modding and data fixes
# possible without a rebuild).
#
# Usage
#   powershell -ExecutionPolicy Bypass -File scripts/release_package.ps1
#   powershell -ExecutionPolicy Bypass -File scripts/release_package.ps1 -SkipBuild
#   powershell -ExecutionPolicy Bypass -File scripts/release_package.ps1 -OutDir out -Jobs 2
#
# The script is compatible with Windows PowerShell 5.1 and PowerShell 7+. It
# only overwrites its own dist output and never removes unrelated files.

[CmdletBinding()]
param(
    [switch]$SkipBuild,
    [string]$OutDir = 'dist',
    [int]$Jobs = 4
)

$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Fail([string]$Message) {
    throw "[release_package] $Message"
}

# --- Version -------------------------------------------------------------

$cargoToml = Join-Path $root 'Cargo.toml'
if (-not (Test-Path $cargoToml)) { Fail "Missing $cargoToml" }

$cargoText = Get-Content -Raw $cargoToml
$versionMatch = [regex]::Match(
    $cargoText,
    '(?ms)^\[package\][^\[]*?^version\s*=\s*"([^"]+)"')
if (-not $versionMatch.Success) {
    Fail 'Could not read [package] version from Cargo.toml'
}
$version = $versionMatch.Groups[1].Value
if ($version -notmatch '^[0-9A-Za-z.+-]+$') {
    Fail "Unsafe package version for a file name: '$version'"
}

$packageName = "Genesis2D-$version-win64"
Write-Host "[release_package] version $version" -ForegroundColor Cyan

# --- Build ---------------------------------------------------------------

$targetDir = $env:CARGO_TARGET_DIR
if ([string]::IsNullOrWhiteSpace($targetDir)) {
    $targetDir = Join-Path $root 'target'
}
$exe = Join-Path (Join-Path $targetDir 'release') 'genesis_sim_gpu.exe'

if (-not $SkipBuild) {
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        Fail 'cargo was not found on PATH'
    }
    if (-not $env:CARGO_BUILD_JOBS) { $env:CARGO_BUILD_JOBS = "$Jobs" }

    Write-Host "[release_package] cargo build --release --locked --bin genesis_sim_gpu (CARGO_TARGET_DIR=$targetDir)" -ForegroundColor Cyan
    & cargo build --release --locked --bin genesis_sim_gpu
    if ($LASTEXITCODE -ne 0) { Fail "cargo build failed with exit code $LASTEXITCODE" }
}

if (-not (Test-Path $exe)) {
    Fail "Release executable not found: $exe (run without -SkipBuild or check CARGO_TARGET_DIR)"
}
$exeSizeMb = [math]::Round((Get-Item $exe).Length / 1MB, 1)
Write-Host "[release_package] executable: $exe ($exeSizeMb MB)"

# --- Stage ---------------------------------------------------------------

if ([System.IO.Path]::IsPathRooted($OutDir)) {
    $distDir = $OutDir
} else {
    $distDir = Join-Path $root $OutDir
}
if (Test-Path $distDir -PathType Leaf) {
    Fail "Output path exists and is a file: $distDir"
}
New-Item -ItemType Directory -Force $distDir | Out-Null

$zipName = "$packageName.zip"
$zipPath = Join-Path $distDir $zipName
$shaPath = "$zipPath.sha256"

$staging = Join-Path ([System.IO.Path]::GetTempPath()) ('genesis_release_' + [Guid]::NewGuid().ToString('N'))
$appDir = Join-Path $staging $packageName
New-Item -ItemType Directory -Force $appDir | Out-Null

try {
    Write-Host "[release_package] staging $packageName" -ForegroundColor Cyan
    Copy-Item $exe (Join-Path $appDir 'genesis_sim_gpu.exe') -Force
    Copy-Item (Join-Path $root 'README.md') $appDir -Force
    Copy-Item (Join-Path $root 'LICENSE') $appDir -Force

    foreach ($dirName in @('assets', 'docs')) {
        $src = Join-Path $root $dirName
        if (-not (Test-Path $src -PathType Container)) { Fail "Missing $dirName directory: $src" }
        Copy-Item $src $appDir -Recurse -Force
    }

    # Only our own generated output is replaced.
    if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
    if (Test-Path $shaPath) { Remove-Item $shaPath -Force }

    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    # includeBaseDirectory is false: the staged package folder itself is the
    # single top-level directory inside the archive.
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        $staging,
        $zipPath,
        [System.IO.Compression.CompressionLevel]::Optimal,
        $false)

    # Verify the archive actually contains what a user needs to run it.
    $required = @(
        "$packageName/genesis_sim_gpu.exe",
        "$packageName/README.md",
        "$packageName/LICENSE",
        "$packageName/assets/data/goods.json",
        "$packageName/docs/ARCHITECTURE.md"
    )
    $zip = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
    try {
        $names = @($zip.Entries | ForEach-Object { $_.FullName.Replace('\', '/') })
        $missing = @()
        foreach ($entryName in $required) {
            if (-not ($names -contains $entryName)) { $missing += $entryName }
        }
        if ($missing.Count -gt 0) {
            Fail "Zip is missing required members: $($missing -join ', ')"
        }
        $entryCount = $zip.Entries.Count
    }
    finally {
        $zip.Dispose()
    }

    $hash = (Get-FileHash -Path $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $checksumLine = "$hash  $zipName"
    Set-Content -Path $shaPath -Value $checksumLine -Encoding ASCII

    # Re-read the checksum file so a truncated write cannot pass silently.
    $written = (Get-Content -Raw $shaPath).Trim()
    if ($written -ne $checksumLine) { Fail 'Checksum file verification failed' }

    $zipBytes = (Get-Item $zipPath).Length
    $zipMb = [math]::Round($zipBytes / 1MB, 2)
    Write-Host "[release_package] wrote $zipPath" -ForegroundColor Green
    Write-Host "[release_package] wrote $shaPath" -ForegroundColor Green
    Write-Host "[release_package] entries: $entryCount, zip size: $zipMb MB ($zipBytes bytes)"
    Write-Host "[release_package] sha256: $hash"
}
finally {
    if (Test-Path $staging) {
        Remove-Item -Recurse -Force $staging -ErrorAction SilentlyContinue
    }
}
