# External AI / third-party pixel art

This document is the contract for importing outside pixel art into the design
manifest (`design/atlas_manifest.json`) without touching the packed sprite
atlas. The pipeline lives in `tools/import_assets.py`; it validates source
PNGs and writes a machine-readable report under `assets/ai/`.

The short version:

```bash
python tools/import_assets.py --input tools/fixtures/ai_sample
```

or on Windows:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\import_assets.ps1
```

Neither command edits `design/`, `src/` or an existing atlas texture. A failed
import can only leave rejected files out of `assets/ai/imported.json`; it can
never corrupt a shipped sheet.

## 1. Source contract

Each PNG maps to exactly one manifest entry by id. The id is a path such as
`building/hearth/hide/timberland/humble`, so either mirror it as folders or
flatten it with a double underscore:

```
<drop>/building/hearth/hide/timberland/humble.png
<drop>/building__hearth__hide__timberland__humble.png
```

The entry's `size` is the **per-frame content size**. Multi-frame entries
(`frames > 1`) are a single horizontal strip, frames left to right, with no
gutters:

```
width  = size[0] * frames
height = size[1]
```

Examples:

| Manifest entry | `size` | `frames` | Accepted PNG |
|---|---|---:|---|
| `ui/view/solar_system` | 16×16 | 1 | 16×16 |
| `animal/deer` | 18×16 | 2 | 36×16 |
| `character/outfit/...` | 16×22 | 2 | 32×22 |
| `tool/stone_and_fire/forager` | 16×22 | 4 | 64×22 |
| `road/trail` | 32×32 | 16 | 512×32 |

The importer accepts every `status` (`exists`, `procedural`, `missing`); it is
also the path for quality passes on already-shipped art.

## 2. Validation rules

All rules run before an image is written. Errors reject the file; warnings
keep the file but set its report `status` to `warn` so review can see it.
`--strict` turns warnings into errors.

| Check | Rule | Result |
|---|---|---|
| PNG | Valid signature, CRCs and decodable pixel data | error |
| Size | Exactly `size[0] * frames` × `size[1]` | error |
| Oversized | `--downscale` nearest-resizes only larger images; nothing is ever upscaled | error without flag |
| Alpha | Must have an alpha channel and at least one transparent pixel | error |
| Opaque | An all-alpha-255 image is rejected (no background cut-out) | error |
| Padding | Each frame keeps >=1 fully transparent pixel on every edge | warning |
| Palette | Distinct visible colours are counted; <=16 is the target | warning over 16 |
| Quantisation | `--quantize` median-cuts to `--max-colours` (default 16) | optional |
| Watermark | Stock-agency markers in PNG text metadata | error |
| Semi-transparency | >25% translucent pixels suggests a preview or smoothed source | warning |
| Filename | Must resolve to a manifest id | error |
| Duplicates | Two files cannot target the same id | error |

Details that matter:

- **Full-bleed categories.** `road`, `bridge`, `terrain`, `fire`, `space`,
  `effect` and `ui` intentionally fill or tile their frame, so the padding
  warning is skipped for them. Buildings, characters, ruins, tools, animals,
  construction and hats should keep the transparent margin described in
  `design/README.md`.
- **Palette limit.** Pixel art is expected to be small-palette. The report
  always records the real count, so 20-colour art can be spot-fixed rather
  than silently quantised. `--max-colours 0` disables the target.
- **Watermarks.** Metadata checks catch the usual stock markers
  (`Shutterstock`, `Getty`, `Adobe Stock`, …) but this is a gate, not an image
  classifier. Manually review anything that looks like a preview. Heavy
  semi-transparency is the practical signal for a scaled or watermarked image.
- **Image size cap.** Images above 16,777,216 decoded pixels are rejected to
  avoid decompression bombs.
- **Pillow.** Decoding uses Pillow when installed (16-bit, interlaced and
  unusual palettes included). Without Pillow, a stdlib decoder handles the
  common 8-bit non-interlaced variants and fails with an explicit
  "install Pillow" message otherwise. Transforms and the encoder are stdlib,
  so the pipeline works in a bare Python install for ordinary pixel art.

## 3. Outputs

```
assets/ai/<id>.png          # accepted, cleaned image (id includes its category)
assets/ai/imported.json     # report: id -> path, status, colours, sha256, ...
```

`path` is relative to `imported.json`, so a checkout can be moved or zipped
without rewriting the report. Fully transparent pixels in quantised output are
normalised to `(0, 0, 0, 0)`.

Report shape (sorted keys, no timestamps, byte-stable for identical input):

```json
{
  "schema_version": 1,
  "generated_by": "tools/import_assets.py",
  "manifest": {
    "path": "design/atlas_manifest.json",
    "sha256": "19da…",
    "entry_count": 5938
  },
  "settings": {
    "max_colours": 16,
    "quantize": false,
    "downscale": false,
    "pad_to_cell": false,
    "strict": false,
    "dry_run": false
  },
  "counts": { "ok": 3, "warn": 0, "error": 0, "total": 3 },
  "assets": {
    "animal/deer": {
      "category": "animal",
      "path": "animal/deer.png",
      "source": "animal__deer.png",
      "status": "ok",
      "colours": 5,
      "sha256": "6891…",
      "size": [36, 16],
      "frames": 2,
      "output_size": [36, 16],
      "warnings": []
    }
  },
  "failures": [
    { "source": "bad.png", "id": null, "errors": ["filename does not match …"] }
  ]
}
```

- `size` is the imported strip size; `frames` and the manifest size let a
  consumer slice it.
- `output_size` differs from `size` only with `--pad-to-cell`, which centres
  each frame inside its sheet cell (useful when generating atlas cells later).
- `status` is `ok` or `warn` for accepted assets. Rejected files are only in
  `failures`, never in `assets`.
- Stale files from an earlier import are not deleted automatically; consumers
  must treat `imported.json` as the source of truth.

## 4. Game loader contract

The loader is **optional and additive**. The game must keep working with no
`assets/ai/` directory at all: every render path already has a procedural or
packed-sheet implementation. The import report only lets a build prefer an
external override when one exists.

Contract:

1. On startup (or when entering a world), try to read
   `assets/ai/imported.json`. Any I/O, JSON or schema failure is logged once
   and treated as "no overrides". This must never panic or block the game.
2. Accept only `schema_version == 1` and assets whose `status` is `ok` or
   `warn`.
3. Key by the manifest id exactly as it appears in `design/atlas_manifest.json`
   (for example `animal/deer`). Resolve `path` relative to the report file,
   not the process working directory.
4. Slice multi-frame images as `width / frames` per frame, left to right.
   `output_size == size` for the default import; if `pad_to_cell` was used,
   the frame cell is `output_size / frames` and the content is centred.
5. On any per-asset failure (missing file, bad dimensions, decode error), fall
   back to the existing procedural/sheet art for that id. Do not blank the
   sprite.
6. Never feed these files into `SpriteAtlas::build` implicitly. Packing an
   imported image into an atlas cell stays a separate, manifest-driven step
   so `design/atlas_manifest.json` and the Rust cell constants remain the
   single source of atlas truth.

Sketch (not compiled in-tree today; add a PNG decoder dependency such as
`png` or `image` only when the loader is actually wired in):

```rust
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(serde::Deserialize)]
struct Report {
    schema_version: u32,
    assets: HashMap<String, Asset>,
}

#[derive(serde::Deserialize)]
struct Asset {
    path: String,
    status: String,
    frames: u32,
    size: [u32; 2],
    output_size: [u32; 2],
    sha256: String,
}

pub struct ImportedAssets {
    root: PathBuf,
    assets: HashMap<String, Asset>,
}

impl ImportedAssets {
    /// Never fails: a missing or malformed report means "no overrides".
    pub fn load(report_path: &Path) -> Self {
        let Some(root) = report_path.parent() else {
            return Self::empty();
        };
        let Ok(text) = std::fs::read_to_string(report_path) else {
            return Self::empty();
        };
        let Ok(report) = serde_json::from_str::<Report>(&text) else {
            return Self::empty();
        };
        if report.schema_version != 1 {
            return Self::empty();
        }
        let assets = report
            .assets
            .into_iter()
            .filter(|(_, asset)| asset.status == "ok" || asset.status == "warn")
            .collect();
        Self { root: root.to_path_buf(), assets }
    }

    pub fn empty() -> Self {
        Self { root: PathBuf::new(), assets: HashMap::new() }
    }

    /// `None` means: draw the procedural/sheet fallback for this id.
    pub fn frame_path(&self, id: &str, _frame: u32) -> Option<&Path> {
        let asset = self.assets.get(id)?;
        // Validate size/frames and decode elsewhere; any failure -> fallback.
        Some(&self.root.join(&asset.path))
    }
}
```

The atlas-side invariant is unchanged: **the manifest and
`src/ui/pixel_sprites.rs` own indices; imported art only overrides how an id
is drawn.** A PR that changes packed cell layouts still needs the manifest and
Rust budget tests updated together, as described in `design/README.md`.

## 5. Operating notes

- Run `--dry-run` first on a new drop to see palette/padding warnings without
  writing.
- `--pad-to-cell` output is for a later atlas-cell step; leave it off when the
  consumer draws the texture directly.
- Output is deterministic: the encoder writes fixed stored-deflate blocks and
  no timestamps or ancillary chunks, so re-running the same input produces
  identical PNG and JSON bytes. Verify with the test suite.
- Tests: `python tools/test_import_assets.py` (30 cases covering size, alpha,
  opacity, oversized/downscale, padding, palette/quantise, watermark
  metadata, duplicates, bad manifests and determinism).
