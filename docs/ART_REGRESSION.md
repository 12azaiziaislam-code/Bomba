# Art regression (golden hashes)

`src/ui/visual_regression.rs` renders deterministic contact sheets from the
procedural pixel-art code and stores only a SHA-256 digest per sheet in
`tests/golden_art.txt`. Full images are never committed, so the golden file is a
few hundred bytes and every art change shows up as a one-line diff.

## What is covered

| Sheet | Coverage |
| --- | --- |
| `humanoids` | all 8 `TechEra`s x 4 `CitizenRole`s x 3 `WealthTier`s; body, head, hair/hat and tool layers; cultures cycled across the grid |
| `animals` | all 14 `Species` x 4 walk frames |
| `buildings` | all 11 building kinds x 8 materials x 4 cultures; wealth cycled |
| `construction_stages` | all 12 construction kinds x 6 `BuildingStage`s x 3 `ConstructionFamily`s, including finished frames |
| `fire` | small/large flames (8 frames each), crown fire, ground fire, embers, smoke, ember beds and all char overlays |
| `ruins` | all 11 kinds x 4 `RuinCause`s x 3 decay levels (materials/cultures rotated) plus all 13 remnant props |
| `terrain` | all 23 `GroundDetail` frames plus the 3 tree kinds |

Rendering uses the same pure `PixelCanvas` code as the game. It needs no
`egui::Context`, GPU adapter or window, and is small enough (roughly a thousand
small canvases) for a normal test run.

## Running it

```powershell
# Compare against the committed goldens
powershell -ExecutionPolicy Bypass -File scripts\art_regression.ps1

# Equivalent direct invocation
cargo test --release visual_regression -- --test-threads=1
```

The filter isolates four tests:

- `golden_contact_sheets_match` - the real comparison.
- `repeated_renders_are_deterministic` - the same sheet hashes identically twice.
- `changed_pixel_fails_golden_comparison` - flips one pixel and asserts the
  comparison reports a mismatch.
- `missing_golden_is_reported_and_update_can_create_it` - a missing file or
  entry produces a clear diagnostic instead of a panic, and update mode creates
  the file.

On a mismatch the test prints the sheet name and both digests, writes the new
PPM sheets to `target/visual_regression/` for inspection, and exits non-zero.

## Updating the goldens

Only update after confirming the visual change is intentional:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\art_regression.ps1 -Update

# Direct invocation (PowerShell)
$env:GENESIS_UPDATE_GOLDEN = "1"
cargo test --release visual_regression -- --test-threads=1
Remove-Item Env:GENESIS_UPDATE_GOLDEN
```

`GENESIS_UPDATE_GOLDEN=1` rewrites `tests/golden_art.txt`. Commit the golden
file together with the art change so reviewers can see which sheets moved.

## Notes

- The hashes cover the PPM bytes (header + RGB pixels) at a fixed integer scale
  and fixed background, so a one-pixel change is detectable.
- Floating-point flame shading is deterministic on a given platform/toolchain.
  If a cross-platform digest difference ever appears, regenerate the golden on
  the same platform CI uses; do not loosen the comparison.
- The old ignored `dump_art_preview_ppm` test remains available for generating
  full preview images for manual review.
