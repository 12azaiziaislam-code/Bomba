# AI asset import fixtures

Three hand-authored PNGs used by `tools/import_assets.py` and
`tools/test_import_assets.py`. They exercise a single-frame icon, a
two-frame horizontal strip, and a building with a transparent margin against
the real `design/atlas_manifest.json` (5,938 entries).

| File | Manifest id | PNG | Frames | Colours |
|---|---|---|---:|---:|
| `ui__view__solar_system.png` | `ui/view/solar_system` | 16×16 | 1 | 5 |
| `animal__deer.png` | `animal/deer` | 36×16 (18×16 each) | 2 | 5 |
| `building__hearth__hide__timberland__humble.png` | `building/hearth/hide/timberland/humble` | 32×32 | 1 | 10 |

All three have a binary alpha channel, transparent margins where the category
requires them, and palettes well under 16 colours. They are deliberately tiny
and simple so a diff or a failed import is easy to inspect.

## Naming

Filenames flatten the manifest id with `__` (double underscore) because ids use
`/` separators. Mirroring the id as folders works too:

```
ui__view__solar_system.png
ui/view/solar_system.png     # same id, if the folders exist
```

Multi-frame entries are one left-to-right strip with no gutters, so an
18×16 two-frame animal is a 36×16 PNG.

## Run

From the repository root:

```powershell
python tools\import_assets.py --input tools\fixtures\ai_sample
# or
powershell -ExecutionPolicy Bypass -File scripts\import_assets.ps1
```

Expected result (committed under `assets/ai/`):

```
ok   animal/deer                                      5 colours   36x16
ok   building/hearth/hide/timberland/humble          10 colours   32x32
ok   ui/view/solar_system                             5 colours   16x16
imported 3 ok, 0 warning(s), 0 rejected
```

`assets/ai/imported.json` records the manifest SHA-256 and each asset's path,
status, colour count and SHA-256. Because these fixtures are already exact
size with binary alpha, the output PNG bytes are identical to the inputs —
their hashes are a handy check that the deterministic encoder round-trips.

## Validation demos

The test suite creates variations in a temp directory instead of committing
bad art. Quick manual checks:

```powershell
# reject an opaque or wrong-size file
python tools\import_assets.py --input <drop> --dry-run

# nearest-downscale oversized sources to the manifest size
python tools\import_assets.py --input <drop> --downscale

# reduce palettes above 16 colours, and treat padding warnings as errors
python tools\import_assets.py --input <drop> --quantize --strict
```

See `docs/AI_ASSETS.md` for the complete rule table and the loader contract.
