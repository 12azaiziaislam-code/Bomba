# pixel_lab.ps1 - headless before/after contact sheet for character pixel art.
#
# Reuses the existing ignored preview dump in `src/ui/pixel_sprites.rs`
# (`dump_art_preview_ppm`), which renders the packed 20x24 humanoid cells at 3x
# and writes a PPM to the process temp directory. This script points TMP/TEMP
# at a scratch folder, runs the test, then converts the PPM to PNG.
#
# Headless: `cargo test` never opens a window. No GPU or display is required.
#
# Examples
#   powershell -File scripts/pixel_lab.ps1 -Family characters
#   powershell -File scripts/pixel_lab.ps1 -Family characters -Out handoff/characters/preview/before.png
#   powershell -File scripts/pixel_lab.ps1 -Family characters -Out handoff/characters/preview/check.png -After handoff/characters/preview/candidate.png
#
# Conversion order: Python + Pillow, then .NET System.Drawing, then keep the
# PPM next to the requested output and print the manual conversion command.

[CmdletBinding()]
param(
    [ValidateSet('characters')]
    [string]$Family = 'characters',

    [string]$Out = 'handoff/characters/preview/before.png',

    # Optional candidate sheet. When set, before and after are composed
    # side-by-side (before on the left) with a gutter and separator.
    [string]$After = '',

    # Reuse an existing PPM instead of running cargo (useful when iterating on
    # conversion). The path must point at a P6 PPM.
    [string]$ReusePpm = '',

    # Cargo target directory. Defaults to a sibling of the repo so worktrees do
    # not fight over the default `target/`.
    [string]$TargetDir = '',

    [switch]$SkipBuild
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

function Resolve-RepoPath([string]$Path, [string]$RepoRoot) {
    if ([string]::IsNullOrWhiteSpace($Path)) { return $Path }
    if ([System.IO.Path]::IsPathRooted($Path)) { return $Path }
    return (Join-Path $RepoRoot $Path)
}

$repo = Split-Path -Parent $PSScriptRoot
$ppmName = switch ($Family) {
    'characters' { 'genesis_humanoids_preview.ppm' }
    default { throw "Unsupported -Family '$Family'" }
}

if (-not $TargetDir) {
    $TargetDir = Join-Path (Split-Path -Parent $repo) ((Split-Path -Leaf $repo) + '_target')
}
$outPath = Resolve-RepoPath $Out $repo
$afterPath = Resolve-RepoPath $After $repo
New-Item -ItemType Directory -Force (Split-Path -Parent $outPath) | Out-Null

$scratch = Join-Path ([System.IO.Path]::GetTempPath()) ('pixel_lab_' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force $scratch | Out-Null

try {
    if ($ReusePpm) {
        $ppm = Resolve-RepoPath $ReusePpm $repo
        if (-not (Test-Path $ppm)) { throw "PPM not found: $ppm" }
    }
    else {
        $env:CARGO_TARGET_DIR = $TargetDir
        $oldTmp = $env:TMP
        $oldTemp = $env:TEMP
        $env:TMP = $scratch
        $env:TEMP = $scratch
        try {
            if (-not $SkipBuild) {
                Write-Host "[pixel_lab] cargo test --release --bin genesis_sim_gpu dump_art_preview_ppm -- --ignored --nocapture"
                Push-Location $repo
                try {
                    & cargo test --release --bin genesis_sim_gpu dump_art_preview_ppm -- --ignored --nocapture
                    if ($LASTEXITCODE -ne 0) { throw "cargo test failed with exit code $LASTEXITCODE" }
                }
                finally { Pop-Location }
            }
        }
        finally {
            $env:TMP = $oldTmp
            $env:TEMP = $oldTemp
        }
        $ppm = Join-Path $scratch $ppmName
        if (-not (Test-Path $ppm)) {
            throw "Preview dump did not produce $ppmName. Re-run with -SkipBuild removed and check the test output."
        }
    }

    $havePillow = $false
    try {
        & python -c "import PIL" 2>$null
        $havePillow = ($LASTEXITCODE -eq 0)
    }
    catch { $havePillow = $false }

    if ($havePillow) {
        $py = @'
import sys
from PIL import Image, ImageDraw

src, dst = sys.argv[1], sys.argv[2]
after = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else ""
before = Image.open(src).convert("RGBA")

if not after:
    before.save(dst)
    print("wrote", dst, before.size)
else:
    cand = Image.open(after).convert("RGBA")
    gutter = 12
    w = before.width + gutter + cand.width
    h = max(before.height, cand.height)
    canvas = Image.new("RGBA", (w, h), (18, 16, 22, 255))
    canvas.alpha_composite(before, (0, 0))
    canvas.alpha_composite(cand, (before.width + gutter, 0))
    draw = ImageDraw.Draw(canvas)
    x = before.width + gutter // 2
    draw.line([(x, 0), (x, h - 1)], fill=(64, 58, 54, 255), width=1)
    draw.rectangle([0, 0, w - 1, h - 1], outline=(42, 32, 32, 255), width=1)
    canvas.save(dst)
    print("wrote", dst, canvas.size, "(before | after)")
'@
        $pyArgs = @('-', $ppm, $outPath)
        if ($afterPath) {
            if (-not (Test-Path $afterPath)) { throw "After sheet not found: $afterPath" }
            $pyArgs += $afterPath
        }
        $py | & python @pyArgs
        if ($LASTEXITCODE -ne 0) { throw "Python/Pillow conversion failed" }
        Write-Host "[pixel_lab] wrote $outPath"
        return
    }

    # Fallback: .NET System.Drawing. Reads P6 PPM, writes 32bpp ARGB PNG.
    Write-Host '[pixel_lab] Pillow not available; falling back to System.Drawing'
    Add-Type -AssemblyName System.Drawing
    $bytes = [System.IO.File]::ReadAllBytes($ppm)
    $pos = 0
    function Read-Token {
        while ($pos -lt $bytes.Length -and [char]::IsWhiteSpace([char]$bytes[$pos])) { $script:pos++ }
        if ($bytes[$pos] -eq 35) { # '#'
            while ($pos -lt $bytes.Length -and $bytes[$pos] -ne 10) { $script:pos++ }
            return (Read-Token)
        }
        $start = $pos
        while ($pos -lt $bytes.Length -and -not [char]::IsWhiteSpace([char]$bytes[$pos])) { $script:pos++ }
        return [System.Text.Encoding]::ASCII.GetString($bytes, $start, $pos - $start)
    }
    $magic = Read-Token
    if ($magic -ne 'P6') { throw "Unsupported PPM magic '$magic' (expected P6)" }
    $w = [int](Read-Token); $h = [int](Read-Token); $max = [int](Read-Token)
    if ($max -ne 255) { throw "Unsupported PPM max '$max'" }
    while ($pos -lt $bytes.Length -and [char]::IsWhiteSpace([char]$bytes[$pos])) { $pos++ }

    $bmp = New-Object System.Drawing.Bitmap($w, $h, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    for ($y = 0; $y -lt $h; $y++) {
        for ($x = 0; $x -lt $w; $x++) {
            $i = $pos + (($y * $w + $x) * 3)
            $c = [System.Drawing.Color]::FromArgb(255, $bytes[$i], $bytes[$i + 1], $bytes[$i + 2])
            $bmp.SetPixel($x, $y, $c)
        }
    }
    if ($afterPath) {
        $bmp.Dispose()
        throw 'Side-by-side composition needs Python + Pillow. Install Pillow or omit -After.'
    }
    $bmp.Save($outPath, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
    Write-Host "[pixel_lab] wrote $outPath"
}
catch {
    # Last resort: keep the PPM so the dump is never lost.
    if ($ppm -and (Test-Path $ppm)) {
        $fallback = [System.IO.Path]::ChangeExtension($outPath, '.ppm')
        Copy-Item $ppm $fallback -Force
        Write-Warning "Conversion failed ($($_.Exception.Message)). Kept raw PPM: $fallback"
        Write-Host "Convert manually with: python -c `"from PIL import Image; Image.open(r'$fallback').save(r'$outPath')`""
    }
    throw
}
finally {
    if (Test-Path $scratch) { Remove-Item -Recurse -Force $scratch -ErrorAction SilentlyContinue }
}
