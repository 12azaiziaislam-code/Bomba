# Build, test and preview

All commands run from the repository root. This is a **binary** crate
(`genesis_sim`), so tests are run with `--bin genesis_sim_gpu`, not `--lib`.

## 0. One-time setup

Rust stable toolchain + PowerShell 7+ recommended. Headless use is supported:
no GPU, window or display is needed for `cargo check` or `cargo test`.

Optional, for iteration: the repo defines a `testfast` profile (release
optimisations without thin LTO). It links much faster:

```text
cargo test --profile testfast --bin genesis_sim_gpu pixel_sprites::tests
```

Final acceptance still uses `--release`.

## 1. Apply a returned patch

```text
git status --short
git apply --check patch.diff
git apply patch.diff
```

If `--check` fails, stop. Do not hand-merge a mismatched diff; ask for a new
diff against `8e7c539`.

## 2. Compile

```text
cargo check --release
```

Expected: exit 0. No new warnings in `src/ui/pixel_sprites.rs` or
`src/ui/outfit_variants.rs`.

## 3. Run the pixel tests

```text
cargo test --release --bin genesis_sim_gpu packed_sheet_budgets_fit
cargo test --release --bin genesis_sim_gpu legacy_humanoid_frames_are_readable_and_budget_holds
cargo test --release --bin genesis_sim_gpu portrait_sprites_are_centred_padded_and_fill_their_cells
cargo test --release --bin genesis_sim_gpu outfit_catalog_has_100_distinct_outfits_and_deterministic_selection
cargo test --release --bin genesis_sim_gpu every_outfit_silhouette_is_nonempty_padded_and_not_a_white_box
cargo test --release --bin genesis_sim_gpu packed_sheet_cells_never_bleed_into_neighbours
```

Or run the whole module:

```text
cargo test --release --bin genesis_sim_gpu pixel_sprites::tests -- --nocapture
```

Expected: every listed test passes. `--nocapture` prints the outfit count line
(`outfits: 192 recipes, ... unique sprites, ... descriptors`). Save the output
for the patch report.

Useful single-command acceptance sweep (PowerShell):

```powershell
cargo check --release
if ($LASTEXITCODE -ne 0) { throw 'cargo check failed' }
cargo test --release --bin genesis_sim_gpu pixel_sprites::tests
if ($LASTEXITCODE -ne 0) { throw 'pixel tests failed' }
```

## 4. Preview (headless contact sheet)

`scripts/pixel_lab.ps1` reuses the ignored `dump_art_preview_ppm` test. That test
renders the humanoid layer stack into a PPM in the process temp directory; the
script redirects `TMP`/`TEMP` to a scratch folder, runs the test, then converts
PPM -> PNG (Python + Pillow, else .NET `System.Drawing`, else keeps the PPM).

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/pixel_lab.ps1 -Family characters
```

Default output: `handoff/characters/preview/before.png`.

Parameters:

| Parameter | Meaning | Default |
| --- | --- | --- |
| `-Family` | preview family; only `characters` is implemented | `characters` |
| `-Out` | output PNG path, relative to the repo root or absolute | `handoff/characters/preview/before.png` |
| `-After` | optional candidate PNG; composes `before | after` side by side | none |
| `-ReusePpm` | convert an existing PPM instead of running cargo | none |
| `-TargetDir` | cargo target dir | sibling `<repo>_target` |
| `-SkipBuild` | skip cargo and use the expected PPM from a fresh scratch dir (normally paired with `-ReusePpm`) | off |

Candidate review:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/pixel_lab.ps1 `
  -Family characters `
  -Out handoff/characters/preview/compare.png `
  -After handoff/characters/preview/candidate.png
```

The sheet is 12 columns x 4 rows of 20 x 24 cells at 3x: four visual tiers x
four roles x three wealth tiers, Timberland culture, adult frame 0, with head,
hat-or-hair and tool composited. Read it at 1x, 2x and 4x. Dark background
`#16161A`; the sprite colours are unmodified except for the compositing tint of
the head layer (skin `#DEB290`).

Notes:

* The dump test always writes `genesis_humanoids_preview.ppm` plus three other
  previews (buildings, industry/farm, construction). Only the humanoid one is
  copied into the kit.
* `-ReusePpm` skips cargo entirely:

```powershell
powershell -File scripts/pixel_lab.ps1 -Family characters -ReusePpm C:\temp\genesis_humanoids_preview.ppm -Out handoff/characters/preview/before.png
```

* If Pillow and `System.Drawing` are both unavailable, the script keeps
  `before.ppm` next to `-Out` and prints the manual conversion command.

## 5. Acceptance steps (reviewer)

1. `git apply --check patch.diff` -> pass.
2. `cargo check --release` -> exit 0.
3. Run the six focused pixel tests plus the `pixel_sprites::tests` sweep in section 3 -> all pass.
4. Run `pixel_lab.ps1` for the patched tree (or `-After` with the candidate).
5. Walk `rubric.md` gates A-H. Record each gate ID as PASS/FAIL.
6. Confirm `git diff --stat` only touches the allowed files.
7. Confirm the patch report includes palette counts and pasted test output.

Any BLOCKER gate failing -> reject with the gate ID and the failing command
output.

## 6. Regenerate before.png after a merge

From the new baseline commit:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/pixel_lab.ps1 -Family characters -Out handoff/characters/preview/before.png -TargetDir C:\Users\1\AppData\Local\Temp\opencode\w_handoff_chars_target
```

Commit the refreshed PNG with the art change.

## 7. Package the kit

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/make_handoff.ps1
```

Output: `handoff/characters_code_ai.zip` with `README.md`, the brief/invariants,
`full/` source copies and `preview/before.png`. The script verifies that every
required member is present and prints the entry count and size.

Custom destination:

```powershell
powershell -File scripts/make_handoff.ps1 -Out C:\temp\characters_code_ai.zip
```

## 8. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `no library targets found` | old command used `--lib` | add `--bin genesis_sim_gpu` |
| `git apply` rejects hunks | patch based on another commit | request a diff against `8e7c539` |
| preview PPM missing | test panicked or wrote elsewhere | run without `-SkipBuild`; the script prints the scratch path on failure |
| PNG not created | no Pillow and `System.Drawing` unavailable | use the retained `.ppm`; convert with Pillow or ImageMagick |
| very slow first run | release build of a large binary crate | use `--profile testfast` while iterating |
| target dir shared with other worktrees | `CARGO_TARGET_DIR` not set | pass `-TargetDir` to `pixel_lab.ps1` or export it yourself |
