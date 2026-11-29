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
# The source files are CRLF on Windows while a patch pasted from a chat is LF;
# --ignore-whitespace lets git accept the CR difference without changing code.
git -C $wt apply --check --ignore-whitespace --whitespace=nowarn $patchPath
if ($LASTEXITCODE -ne 0) {
    git -C $wt apply --check --whitespace=nowarn $patchPath
}
if ($LASTEXITCODE -ne 0) { throw "git apply --check failed (context mismatch?)" }
git -C $wt apply --ignore-whitespace --whitespace=nowarn $patchPath
if ($LASTEXITCODE -ne 0) { throw "git apply failed" }

$sharedTarget = Join-Path $env:LOCALAPPDATA '..\AppData\Local\Temp\opencode\target_gpu'
$sharedTarget = [IO.Path]::GetFullPath((Join-Path $env:LOCALAPPDATA '..\AppData\Local\Temp\opencode\target_gpu'))
if (Test-Path $sharedTarget) {
    $env:CARGO_TARGET_DIR = $sharedTarget
} else {
    $env:CARGO_TARGET_DIR = Join-Path $env:TEMP 'genesis_review_target'
}
$env:CARGO_BUILD_JOBS = "$Jobs"
# Large release test binaries can exhaust LLVM; thin LTO + 16 units is safe and
# reuses the already-compiled dependency graph in the shared target dir.
$env:CARGO_PROFILE_RELEASE_LTO = 'thin'
$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = '16'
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
