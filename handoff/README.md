# Character art handoff (code-only)

This kit lets an external **coding AI** improve the procedural humanoid pixel
art in Genesis 2D and return a reviewable patch. Every sprite is drawn by Rust
functions in `src/ui/pixel_sprites.rs`; there are no raster source assets.

Base commit: `8e7c539`
Primary file: `src/ui/pixel_sprites.rs`
Optional file: `src/ui/outfit_variants.rs` (only when a task requires it)

## What is in the kit

```text
handoff/
  README.md                       this brief
  characters/
    spec.md                       invariants: sizes, palette, outline, padding,
                                  layer order, era rules, atlas budgets
    rubric.md                     measurable PASS/FAIL review gates A-H
    patch_protocol.md             exact diff format and rejection rules
    build_and_test.md             commands, preview tool, acceptance steps
    improve_tasks.md              ten concrete improvements with acceptance
    source.rs                     focused excerpt of the humanoid generators
    deps.md                       helpers/constants the excerpt needs
    tests.rs                      the pixel tests that must stay green
    full/
      pixel_sprites.rs            exact copy of the real file
      outfit_variants.rs          exact copy of the real file
      related_enums.rs            TechEra / CitizenRole / WealthTier /
                                  CultureStyle copied with source paths
    preview/
      before.png                  contact sheet of the current art
```

Exact copies (SHA-256):

| File | SHA-256 |
| --- | --- |
| `full/pixel_sprites.rs` | `88ED63EC38FE28AC563D78427C2553308FDA4847B31C8180EBE6583E2D931019` |
| `full/outfit_variants.rs` | `95048473F3683251B7C1AE4324A94CDDAB2ECFF4A7B8B589B7B1BD29D48E429C` |

If the repository file hash differs, the diff must be rebased by the
maintainer; do not patch against a stale copy.

## Task for the external coding AI

You are improving hand-placed pixel art that is generated entirely in Rust.

1. Read `characters/spec.md`, then `characters/deps.md`, then the exact file
   copy `characters/full/pixel_sprites.rs`.
2. Pick **one** task from `characters/improve_tasks.md`.
3. Change only the allowed files. Keep every function signature, atlas index,
   enum order and cell size exactly as they are.
4. Run the commands in `characters/build_and_test.md`.
5. Return the package described in `characters/patch_protocol.md`: summary,
   before/after, measured palette counts, **full unified diff**, tests run,
   preview note, risks.

Do not return a rewritten file, a diff against the kit copies, or a
description without a patch. Do not add dependencies. Do not touch simulation,
rendering order, saves or UI layout.

## Hard constraints (short list)

* Cell sizes unchanged: humanoid layer **16 x 22**, atlas cell **20 x 24**,
  building cell **32 x 32**, fauna **18 x 16**.
* **1 px outline**, canonical `#2A2020`; no double outline.
* **<= 16 distinct opaque RGB colours** per touched frame, never above that
  frame's baseline.
* **>= 1 px transparent padding** in the packed cell (2 px left/right, 1 px
  top/bottom), feet on **row 21**.
* Atlas budgets unchanged: **1056** building variants, **499** humanoid
  frames, **192** outfit recipes, **23**-frame outfit tail (`<= 32`).
* **No new dependencies**, no `Cargo.toml`/`Cargo.lock` edits.
* **No signature changes** and no index/enum reordering.
* No game-behaviour change. Additions and art edits only.
* No anti-aliasing, text, watermark, gradient or glow.
* One improvement theme per patch.

Full detail and edge cases: `characters/spec.md`.

## Workflow

```text
maintainer selects a task
        |
        v
external AI reads full/ + spec + rubric + deps + tasks
        |
        v
AI returns patch.diff + report
        |
        v
maintainer: git apply --check patch.diff && git apply patch.diff
        |
        v
cargo check --release
        |
        v
pixel tests (7 commands, see build_and_test.md)
        |
        v
scripts/pixel_lab.ps1 -Family characters -Out .../candidate.png
        |
        v
rubric.md gates A-H
        |
   PASS -> merge, refresh preview/before.png, repackage zip
   FAIL -> return gate IDs + failing output; one resubmission
```

## Apply a returned patch

From the repository root:

```text
git apply --check patch.diff
git apply patch.diff
cargo check --release
cargo test --release --bin genesis_sim_gpu pixel_sprites::tests
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/pixel_lab.ps1 -Family characters
```

Then review `handoff/characters/preview/before.png` against the candidate at
1x, 2x and 4x and walk the rubric.

## Preview and packaging

```powershell
# Current art contact sheet (writes handoff/characters/preview/before.png)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/pixel_lab.ps1 -Family characters

# Before | after comparison
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/pixel_lab.ps1 `
  -Family characters `
  -Out handoff/characters/preview/compare.png `
  -After handoff/characters/preview/candidate.png

# Zip this kit for the external AI
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/make_handoff.ps1
```

`pixel_lab.ps1` is headless. It reuses the ignored `dump_art_preview_ppm` test,
redirects the process temp directory to a scratch folder, and converts the
humanoid PPM to PNG with Python/Pillow, then .NET `System.Drawing`, then keeps
the PPM with a printed conversion command.

`make_handoff.ps1` writes `handoff/characters_code_ai.zip` and verifies that
every required member is present.

## What "before" looks like

`preview/before.png` is a 12 x 4 contact sheet of 20 x 24 cells at 3x:

* rows: visual tiers 0-3 (StoneAndFire, Agriculture/Medicine,
  Metallurgy/WritingAndSchools, Engineering/Computing/Aerospace)
* columns: Forager, Builder, Scholar, Healer x Humble, Comfortable, Wealthy
* culture: Timberland (reference), adult, walk frame 0
* composited: body, head, hat-or-hair, tool

It is generated from the real generators, not drawn by hand. Refresh it after
every accepted merge.

## Limitations

* The preview covers one culture and one age. Culture-specific details
  (Timberland strap, Sunstone sash, Verdant leaf pin, Highland fur mantle) and
  child/elder/garment/disaster overlays need the inspector or additional dump
  variants to judge fully.
* `before.png` shows the humanoid sheet only; buildings, fauna, fire and
  remnants are out of scope for this kit.
* The 16-colour budget is a target for touched frames. The current baseline
  exceeds it on several frames; a patch must not make this worse (see
  `spec.md` section 12).
* Outline colour in the shipping atlas is `#362A2A`, not the canonical
  `#2A2020`; unifying it is optional task T7.
* The release test build is slow the first time. Use `--profile testfast` for
  iteration; final acceptance uses `--release`.
* A patch cannot be auto-approved: readability gates C1-C8 and the
  before/after review are human judgements backed by measurable sub-checks.

## Reporting a rejected patch

Return:

1. failing gate IDs (`A3`, `C3`, ...),
2. the exact command and output that failed,
3. the smallest change that would pass,
4. whether the direction is worth resubmitting.

A resubmission is a complete new diff against `8e7c539`, not a delta on top of
the rejected diff.
