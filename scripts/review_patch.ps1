# Genesis 2D - review an incoming coding-AI patch (Windows PowerShell)
#
# Creates a temporary worktree, applies the unified diff, runs the pixel tests
# and renders an "after" contact sheet. NOTHING is merged automatically.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\review_patch.ps1 `
#       -Patch handoff\incoming\T1.patch
#
# Options:
#   -Family characters   preview family (default characters)
#   -Branch name         review branch (default review/patch-<timestamp>)
#   -Jobs 2              cargo parallelism

param(
    [Parameter(Mandatory = $true)][string]$Patch,
    [string]$Family = 'characters',
    [string]$Branch = '',
    [int]$Jobs = 2
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$patchPath = if ([IO.Path]::IsPathRooted($Patch)) { $Patch } else { Join-Path $root $Patch }
if (-not (Test-Path $patchPath)) { throw "patch not found: $patchPath" }
if (-not $Branch) { $Branch = 'review/patch-' + (Get-Date -Format 'yyyyMMdd-HHmmss') }

$wt = Join-Path $env:TEMP ('genesis_' + ($Branch -replace '[^A-Za-z0-9_-]', '_'))
if (Test-Path $wt) { git worktree remove --force $wt 2>$null; Remove-Item -Recurse -Force $wt -ErrorAction SilentlyContinue }

Write-Host "Creating review worktree $wt on $Branch" -ForegroundColor Cyan
git worktree add -b $Branch $wt main
if ($LASTEXITCODE -ne 0) { throw "could not create worktree" }

Write-Host "Checking patch..." -ForegroundColor Cyan
git -C $wt apply --check --whitespace=nowarn $patchPath
if ($LASTEXITCODE -ne 0) { throw "git apply --check failed (context mismatch?)" }
git -C $wt apply --whitespace=nowarn $patchPath
if ($LASTEXITCODE -ne 0) { throw "git apply failed" }

$env:CARGO_TARGET_DIR = Join-Path $env:TEMP 'genesis_review_target'
$env:CARGO_BUILD_JOBS = "$Jobs"
if (Get-Command sccache -ErrorAction SilentlyContinue) { $env:RUSTC_WRAPPER = 'sccache' }

Push-Location $wt
try {
    Write-Host "cargo check (release)..." -ForegroundColor Cyan
    cargo check --release -j $Jobs
    if ($LASTEXITCODE -ne 0) { throw "cargo check failed" }

    Write-Host "pixel tests (testfast)..." -ForegroundColor Cyan
    cargo test --profile testfast pixel_sprites -- --test-threads=1
    if ($LASTEXITCODE -ne 0) { throw "pixel tests failed" }

    $after = Join-Path $root "handoff\$Family\preview\after.png"
    Write-Host "Rendering after sheet -> $after" -ForegroundColor Cyan
    & powershell -ExecutionPolicy Bypass -File (Join-Path $wt 'scripts\pixel_lab.ps1') `
        -Family $Family -Out $after -TargetDir $env:CARGO_TARGET_DIR
    if ($LASTEXITCODE -ne 0) { Write-Warning "pixel_lab failed; inspect the worktree manually" }
} finally {
    Pop-Location
}

Write-Host ""
Write-Host "PASS: patch compiles and pixel tests are green." -ForegroundColor Green
Write-Host "Review worktree kept at: $wt (branch $Branch)" -ForegroundColor Green
Write-Host "Compare handoff\$Family\preview\before.png vs after.png, then merge manually if approved." -ForegroundColor Green
