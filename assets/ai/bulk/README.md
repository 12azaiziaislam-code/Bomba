# Bulk pixel-art pack (5,954 designs)

This directory pins the deterministic bulk pack for every entry in
`design/atlas_manifest.json`. It is the real external-PNG path for the
5,000-design plan: the pack is rendered as ordinary RGBA PNGs, one file per
design id, and then ingested by the same validator used for hand-supplied art.

## Why the PNGs are not committed

The pack is 5,954 files and about **30.3 MB** of importer-normalised PNG data
(28.9 MiB). The repository keeps the deterministic generator, this checksum
manifest and the importer test instead of shipping a second copy of a pack that
can be rebuilt exactly on demand.

`checksums.json` records, for every id:

- the manifest id and output path (`<id>.png`),
- the exact strip size (`size`) and frame count,
- importer status (`ok` or `warn`), visible colour count and SHA-256,
- the manifest SHA-256 and whole-pack PNG byte count.

## Build and import

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_bulk_assets.ps1
```

or directly:

```bash
python tools/build_bulk_assets.py
```

The wrapper runs `src/bin/export_ai_assets.rs`, then
`tools/import_assets.py --quantize --max-colours 16`, writes
`assets/ai/bulk/<id>.png` plus `imported.json`, and refreshes
`checksums.json`. The staging copies live in `target/bulk_assets_src` and are
removed afterwards. Generated PNGs and `imported.json` are ignored by git; the
checksum file is committed.

To verify a checkout without writing into `assets/`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_bulk_assets.ps1 -Check
```

`--check` rebuilds the pack in a temporary directory and compares every
SHA-256, size, frame count, colour count, status and the total pack size with
the committed checksums.

## Current result

| Measure | Value |
|---|---:|
| Manifest entries rendered | 5,954 |
| PNG files | 5,954 |
| Imported PNG bytes | 30,293,019 (28.9 MiB) |
| Importer status | 5,954 `ok`, 0 `warn`, 0 rejected |
| Categories | 14 |

All files pass without warnings: each PNG keeps a transparent background,
has more than one visible colour and stays inside the importer's 16-colour
target. The build still passes `--quantize` so a future richer sprite is
reduced rather than rejected; the current pack needs no quantisation.

The three genuine `missing` manifest slots
(`hat/stone_and_fire/{forager,builder,scholar}`) are rendered too, but the
manifest status is intentionally unchanged: an external override does not
rewrite the design inventory. See `docs/AI_ASSETS.md` and
`docs/DESIGN_COVERAGE.md` for the remaining gap.
