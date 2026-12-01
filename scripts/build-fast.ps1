# Genesis 2D - fast release build (Windows PowerShell)
#
# GPU is the default feature set now, so this produces the single shipped
# binary with wgpu rendering + GPU compute.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\build-fast.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\build-fast.ps1 -Jobs 4

param([int]$Jobs = 4)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (Get-Command sccache -ErrorAction SilentlyContinue) {
    $env:RUSTC_WRAPPER = 'sccache'
    if (-not $env:SCCACHE_DIR) {
        $env:SCCACHE_DIR = Join-Path $env:LOCALAPPDATA 'sccache-genesis'
    }
    sccache --start-server 2>$null | Out-Null
}
if (-not $env:CARGO_TARGET_DIR) {
    $env:CARGO_TARGET_DIR = Join-Path $env:LOCALAPPDATA 'genesis-target'
}
$env:CARGO_BUILD_JOBS = "$Jobs"

Write-Host "Building release (GPU default) with $Jobs jobs..." -ForegroundColor Cyan
cargo build --release --bin genesis_sim_gpu -j $Jobs
if ($LASTEXITCODE -ne 0) { throw "build failed" }

$exe = Join-Path $env:CARGO_TARGET_DIR 'release\genesis_sim_gpu.exe'
$dst = Join-Path $root 'target\release\genesis_sim_gpu.exe'
if (Test-Path $exe) {
    Get-Process genesis_sim_gpu -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep -Milliseconds 500
    Copy-Item $exe $dst -Force
    Get-Item $dst | Select-Object LastWriteTime, Length | Format-List
}

# Keep target\release focused on the shipped game binary. Developer tools are
# rebuilt on demand and are not part of the release folder.
$clean = Join-Path $root 'scripts\clean_release.ps1'
if (Test-Path $clean) {
    & $clean -TargetDir (Join-Path $root 'target') -Quiet
}
