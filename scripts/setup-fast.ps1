# Genesis 2D - fast build/test setup (Windows PowerShell)
#
# Why this exists:
#   Rust compilation (rustc) is CPU-bound. A GPU cannot speed it up.
#   The biggest wins are a shared compiler cache, a faster test runner,
#   and not running dozens of rustc processes at once.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\setup-fast.ps1
#   . .\scripts\setup-fast.ps1   # (dot-source to keep env vars)

$ErrorActionPreference = 'Continue'

function Have($name) { return [bool](Get-Command $name -ErrorAction SilentlyContinue) }

Write-Host "== Genesis 2D fast toolchain ==" -ForegroundColor Cyan

# 1) sccache: shared compilation cache across worktrees/agents.
if (-not (Have 'sccache')) {
    Write-Host "sccache not found. Installing (one-time, may take a few minutes)..." -ForegroundColor Yellow
    cargo install sccache --locked
}
if (Have 'sccache') {
    $env:RUSTC_WRAPPER = 'sccache'
    $env:SCCACHE_DIR = Join-Path $env:LOCALAPPDATA 'sccache-genesis'
    New-Item -ItemType Directory -Force -Path $env:SCCACHE_DIR | Out-Null
    Write-Host "sccache enabled (RUSTC_WRAPPER=sccache)" -ForegroundColor Green
    sccache --start-server | Out-Null
} else {
    Write-Host "sccache unavailable; continuing without it." -ForegroundColor Yellow
}

# 2) cargo-nextest: faster, process-per-test runner with retries.
if (-not (Have 'cargo-nextest')) {
    Write-Host "cargo-nextest not found. Installing..." -ForegroundColor Yellow
    cargo install cargo-nextest --locked
}

# 3) Do not let every agent spawn `cores` rustc jobs. Reserve some CPU.
$cores = [Environment]::ProcessorCount
$jobs = [Math]::Max(2, [Math]::Min(8, [int]([Math]::Floor($cores / 2))))
$env:CARGO_BUILD_JOBS = "$jobs"
Write-Host "CARGO_BUILD_JOBS=$jobs (of $cores logical cores)" -ForegroundColor Green

# 4) A dedicated shared target dir keeps OneDrive from locking the repo target.
$shared = Join-Path $env:LOCALAPPDATA 'genesis-target'
New-Item -ItemType Directory -Force -Path $shared | Out-Null
$env:CARGO_TARGET_DIR = $shared
Write-Host "CARGO_TARGET_DIR=$shared" -ForegroundColor Green

Write-Host ""
Write-Host "Next:" -ForegroundColor Cyan
Write-Host "  cargo nextest run --release          # fast serial-safe test run"
Write-Host "  cargo check --release                # quick type check"
Write-Host "  .\scripts\test-gpu.ps1               # GPU parity/perf tests (opt-in)"
