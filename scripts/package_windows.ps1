# package_windows.ps1 - build the portable zip and the Windows installer.
#
# Usage (Windows PowerShell 5.1 or newer):
#   powershell -ExecutionPolicy Bypass -File scripts\package_windows.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\package_windows.ps1 -SkipBuild
#   powershell -ExecutionPolicy Bypass -File scripts\package_windows.ps1 -RequireInstaller
#
# Outputs:
#   dist\Genesis2D-<version>-win64.zip             portable package
#   dist\Genesis2D-<version>-win64-setup.exe       Inno Setup installer (optional)
#   dist\SHA256SUMS.txt                            hashes of the generated files
#
# Inno Setup is optional. When ISCC.exe is not installed the script still
# produces the portable zip and exits successfully, unless -RequireInstaller
# is given. No network download is performed for packaging.
#
# The version comes from [package] in Cargo.toml. CARGO_TARGET_DIR is honoured
# exactly as cargo honours it; otherwise target\ is used.

[CmdletBinding()]
param(
    [switch]$SkipBuild,
    [switch]$RequireInstaller
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path -LiteralPath (Join-Path $repo 'Cargo.toml'))) {
    throw "Cargo.toml not found next to scripts\. Run this script from a Genesis 2D checkout."
}
Set-Location -LiteralPath $repo

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

function Get-CargoPackageVersion {
    param([Parameter(Mandatory = $true)][string]$ManifestPath)

    $inPackage = $false
    foreach ($line in Get-Content -LiteralPath $ManifestPath) {
        $trimmed = $line.Trim()
        if ($trimmed -eq '[package]') {
            $inPackage = $true
            continue
        }
        if ($inPackage -and $trimmed.StartsWith('[')) {
            break
        }
        if ($inPackage -and $trimmed -match '^version\s*=\s*"([^"]+)"') {
            return $Matches[1]
        }
    }
    throw "Could not read [package] version from $ManifestPath"
}

function Assert-InDist {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$DistRoot
    )

    $full = [System.IO.Path]::GetFullPath($Path)
    $root = [System.IO.Path]::GetFullPath($DistRoot).TrimEnd('\', '/')
    $prefix = $root + [System.IO.Path]::DirectorySeparatorChar
    if (-not $full.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to modify a path outside dist\: $full"
    }
    return $full
}

function Remove-DistPath {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$DistRoot
    )

    $safe = Assert-InDist -Path $Path -DistRoot $DistRoot
    if (Test-Path -LiteralPath $safe) {
        Remove-Item -LiteralPath $safe -Recurse -Force
    }
}

function Get-Sha256 {
    param([Parameter(Mandatory = $true)][string]$Path)
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Find-Iscc {
    $candidates = New-Object System.Collections.Generic.List[string]

    if ($env:ProgramFiles) {
        $candidates.Add((Join-Path $env:ProgramFiles 'Inno Setup 6\ISCC.exe'))
    }
    $programFilesX86 = [Environment]::GetEnvironmentVariable('ProgramFiles(x86)')
    if ($programFilesX86) {
        $candidates.Add((Join-Path $programFilesX86 'Inno Setup 6\ISCC.exe'))
    }
    if ($env:LOCALAPPDATA) {
        $candidates.Add((Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 6\ISCC.exe'))
    }

    $command = Get-Command iscc.exe -ErrorAction SilentlyContinue
    if ($null -ne $command) {
        $candidates.Add([string]$command.Source)
    }

    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate)) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }
    return $null
}

# ---------------------------------------------------------------------------
# Paths and version
# ---------------------------------------------------------------------------

$version = Get-CargoPackageVersion -ManifestPath (Join-Path $repo 'Cargo.toml')
if ($version -notmatch '^[0-9A-Za-z][0-9A-Za-z.+-]*$') {
    throw "Cargo.toml version '$version' is not safe for file names."
}

$dist = Join-Path $repo 'dist'
$stageRoot = Join-Path (Join-Path $dist 'stage') ("Genesis2D-$version-win64")
$zipPath = Join-Path $dist ("Genesis2D-$version-win64.zip")
$installerPath = Join-Path $dist ("Genesis2D-$version-win64-setup.exe")
$sumsPath = Join-Path $dist 'SHA256SUMS.txt'

if ($env:CARGO_TARGET_DIR) {
    if ([System.IO.Path]::IsPathRooted($env:CARGO_TARGET_DIR)) {
        $targetRoot = $env:CARGO_TARGET_DIR
    } else {
        $targetRoot = Join-Path $repo $env:CARGO_TARGET_DIR
    }
} else {
    $targetRoot = Join-Path $repo 'target'
}
$exePath = Join-Path (Join-Path $targetRoot 'release') 'genesis_sim_gpu.exe'

Write-Host "Genesis 2D packaging" -ForegroundColor Cyan
Write-Host "  version: $version"
Write-Host "  repo:    $repo"
Write-Host "  cargo target: $targetRoot"

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

if ($SkipBuild) {
    Write-Host "Skipping cargo build (-SkipBuild)." -ForegroundColor Yellow
} else {
    if ($null -eq (Get-Command cargo -ErrorAction SilentlyContinue)) {
        throw "cargo was not found on PATH. Install Rust (https://rustup.rs/) or use -SkipBuild with an existing release executable."
    }
    Write-Host "Running cargo build --release --bin genesis_sim_gpu ..." -ForegroundColor Cyan
    & cargo build --release --bin genesis_sim_gpu
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build --release failed with exit code $LASTEXITCODE."
    }
}

if (-not (Test-Path -LiteralPath $exePath)) {
    throw "Release executable not found: $exePath. Build it first with: cargo build --release --bin genesis_sim_gpu"
}
$exeInfo = Get-Item -LiteralPath $exePath
if ($exeInfo.Length -le 0) {
    throw "Release executable is empty: $exePath"
}

# ---------------------------------------------------------------------------
# Stage
# ---------------------------------------------------------------------------

New-Item -ItemType Directory -Force -Path $dist | Out-Null
Remove-DistPath -Path $stageRoot -DistRoot $dist
Remove-DistPath -Path $zipPath -DistRoot $dist
Remove-DistPath -Path $installerPath -DistRoot $dist
Remove-DistPath -Path $sumsPath -DistRoot $dist
New-Item -ItemType Directory -Force -Path $stageRoot | Out-Null

try {
    Copy-Item -LiteralPath $exePath -Destination $stageRoot -Force

    $requiredRootFiles = @('LICENSE', 'README.md')
    foreach ($name in $requiredRootFiles) {
        $source = Join-Path $repo $name
        if (-not (Test-Path -LiteralPath $source)) {
            throw "Required packaging file is missing: $source"
        }
        Copy-Item -LiteralPath $source -Destination $stageRoot -Force
    }

    $assetsSource = Join-Path $repo 'assets'
    if (-not (Test-Path -LiteralPath (Join-Path $assetsSource 'data\goods.json'))) {
        throw "Runtime content pack is missing: assets\data\goods.json"
    }
    Copy-Item -LiteralPath $assetsSource -Destination $stageRoot -Recurse -Force

    $docsStage = Join-Path $stageRoot 'docs'
    New-Item -ItemType Directory -Force -Path $docsStage | Out-Null
    $docs = @('INSTALL.md', 'MODDING.md', 'GAMEPLAY.md', 'ARCHITECTURE.md')
    foreach ($name in $docs) {
        $source = Join-Path (Join-Path $repo 'docs') $name
        if (-not (Test-Path -LiteralPath $source)) {
            throw "Required documentation file is missing: $source"
        }
        Copy-Item -LiteralPath $source -Destination $docsStage -Force
    }

    # -----------------------------------------------------------------------
    # Portable zip (top-level folder so extraction is self-contained)
    # -----------------------------------------------------------------------

    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem

    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        $stageRoot,
        $zipPath,
        [System.IO.Compression.CompressionLevel]::Optimal,
        $true)

    $zip = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
    try {
        $entryNames = @($zip.Entries | ForEach-Object { $_.FullName.Replace('\', '/') })
        $requiredEntries = @(
            "Genesis2D-$version-win64/genesis_sim_gpu.exe",
            "Genesis2D-$version-win64/LICENSE",
            "Genesis2D-$version-win64/assets/data/goods.json",
            "Genesis2D-$version-win64/docs/INSTALL.md"
        )
        foreach ($entry in $requiredEntries) {
            if (-not ($entryNames -contains $entry)) {
                throw "Portable zip is missing required entry: $entry"
            }
        }
        $entryCount = $zip.Entries.Count
    }
    finally {
        $zip.Dispose()
    }

    $zipInfo = Get-Item -LiteralPath $zipPath
    $zipMb = [math]::Round($zipInfo.Length / 1MB, 2)
    Write-Host "Portable zip: $zipPath" -ForegroundColor Green
    Write-Host "  entries: $entryCount, size: $zipMb MB"

    # -----------------------------------------------------------------------
    # Installer
    # -----------------------------------------------------------------------

    $iscc = Find-Iscc
    if ($null -eq $iscc) {
        $message = "Inno Setup 6 (ISCC.exe) was not found. The portable zip was created successfully; no installer was compiled."
        Write-Host $message -ForegroundColor Yellow
        Write-Host "Install Inno Setup 6 from https://jrsoftware.org/isdl.php and rerun, or omit -RequireInstaller to publish the zip only."
        if ($RequireInstaller) {
            throw "-RequireInstaller was given, but Inno Setup 6 (ISCC.exe) is not installed."
        }
    } else {
        Write-Host "Compiling installer with: $iscc" -ForegroundColor Cyan
        $iss = Join-Path (Join-Path $repo 'installer') 'genesis2d.iss'
        if (-not (Test-Path -LiteralPath $iss)) {
            throw "Installer script is missing: $iss"
        }

        # Quote each /D argument as one PowerShell argument; ISCC keeps the
        # value (including spaces) together.
        & $iscc "/DMyAppVersion=$version" "/DStageDir=$stageRoot" "/DOutputDir=$dist" $iss
        if ($LASTEXITCODE -ne 0) {
            throw "ISCC.exe failed with exit code $LASTEXITCODE."
        }
        if (-not (Test-Path -LiteralPath $installerPath)) {
            throw "ISCC.exe reported success but the expected installer was not created: $installerPath"
        }
        $installerMb = [math]::Round((Get-Item -LiteralPath $installerPath).Length / 1MB, 2)
        Write-Host "Installer: $installerPath" -ForegroundColor Green
        Write-Host "  size: $installerMb MB"
    }

    # -----------------------------------------------------------------------
    # Checksums
    # -----------------------------------------------------------------------

    $sumLines = New-Object System.Collections.Generic.List[string]
    $sumLines.Add(("{0}  {1}" -f (Get-Sha256 -Path $zipPath), (Split-Path -Leaf $zipPath)))
    if (Test-Path -LiteralPath $installerPath) {
        $sumLines.Add(("{0}  {1}" -f (Get-Sha256 -Path $installerPath), (Split-Path -Leaf $installerPath)))
    }
    Set-Content -LiteralPath $sumsPath -Value $sumLines -Encoding ASCII

    Write-Host "SHA-256:" -ForegroundColor Cyan
    foreach ($line in $sumLines) {
        Write-Host "  $line"
    }
    Write-Host "Checksums written to: $sumsPath"
}
catch {
    Write-Host "Packaging failed: $($_.Exception.Message)" -ForegroundColor Red
    throw
}
