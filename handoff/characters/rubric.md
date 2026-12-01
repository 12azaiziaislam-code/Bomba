# Character patch review rubric

Every returned patch is reviewed against these gates. A gate is **PASS** or
**FAIL**; there is no partial credit. `BLOCKER` means the patch is rejected
outright. Where a gate is automatable, the exact test or command is listed.

Baseline: `8e7c539`. Review the patch **against the base commit**, not against a
previous candidate.

## A. Build and behaviour (BLOCKER)

| ID | Gate | How to check | Pass condition |
| --- | --- | --- | --- |
| A1 | Compiles in release | `cargo check --release` | exit 0, no new warnings in touched files |
| A2 | No dependency changes | `git diff -- Cargo.toml Cargo.lock` | empty |
| A3 | No gameplay change | `git diff --stat` | only `src/ui/pixel_sprites.rs` and, if justified, `src/ui/outfit_variants.rs` |
| A4 | Signatures unchanged | diff of `fn make_humanoid_*`, `humanoid_hat_index`, `outfit_spec`, `select_outfit` | identical signatures and return types |
| A5 | Indices unchanged | diff of all `*_index` fns and atlas constants | identical |
| A6 | Deterministic | run the suite twice | identical test output; no time/RNG added |
| A7 | Tests not weakened | diff of `#[cfg(test)] mod tests` | no deleted/relaxed assertion; additions allowed |

## B. Geometry (BLOCKER)

| ID | Gate | How to check | Pass condition |
| --- | --- | --- | --- |
| B1 | Layer canvas 16 x 22 | `portrait_sprites_are_centred_padded_and_fill_their_cells` / diff | unchanged `PixelCanvas::new(16, 22)` |
| B2 | Atlas cell 20 x 24 | `packed_sheet_budgets_fit` | `(HUMAN_CELL_W, HUMAN_CELL_H) == (20, 24)` |
| B3 | Padding | `every_outfit_silhouette_is_nonempty_padded_and_not_a_white_box` + visual | packed cell keeps >= 1 px transparent on every edge (2 px left/right, 1 px top/bottom); layer keeps left/right/top margin; feet on row 21 |
| B4 | Ground line | same test | `max_y >= canvas.h - 2` (feet at row 20/21), no floating figure |
| B5 | Silhouette fill | `portrait_sprites_are_centred_padded_and_fill_their_cells` | body content >= 13 x 18 px; head/body/legs distinct |
| B6 | No cell bleed | `packed_sheet_cells_never_bleed_into_neighbours` | all 499 UVs inside their own cell |

## C. Readability (BLOCKER for touched frames)

Inspect `preview/before.png` against the candidate sheet at 1x, 2x and 4x
nearest-neighbour. The contact sheet is 12 columns x 4 rows of 20 x 24 cells at
3x, covering the four visual tiers x four roles x three wealth tiers.

| ID | Gate | Pass condition |
| --- | --- | --- |
| C1 | Silhouette at 1x | head, torso, two arms, two legs, feet and tool are separable from the outline alone |
| C2 | Role read at 1x | Forager green/pouch, Builder brown/apron, Scholar blue/stole, Healer pale/red cross remain identifiable |
| C3 | Hat read | brim/height differs from hair and from the other role hats; no hat merges into the head outline |
| C4 | Tool read | tool is separated from the body by >= 1 transparent pixel or an outline; shape is recognizable at 1x |
| C5 | Hands and cuffs | hands are visible skin pixels, not merged into the sleeve; 2 px minimum |
| C6 | Feet | both boots read as separate feet; no merged single blob |
| C7 | 4x detail | no stray single pixels, no holes inside the silhouette, no accidental 2 px lines |
| C8 | No text/watermark | zero letters, numbers, logos or UI marks anywhere |

## D. Colour and outline

| ID | Gate | How to check | Pass condition |
| --- | --- | --- | --- |
| D1 | Outline width | visual + `apply_outline` diff | exactly 1 px, no double outline |
| D2 | Outline colour | diff | `#2A2020` for new/edited edge pixels, or the unchanged call-site colour with an explicit note |
| D3 | Palette budget | count distinct opaque RGB values on touched frames | <= 16 per touched frame and not higher than baseline |
| D4 | Contrast | `legacy_humanoid_frames_are_readable_and_budget_holds` | `<= 10%` near-black (luma < 35), `>= 25%` lit (luma >= 90) |
| D5 | Colour separation | `portrait_sprites_are_centred_padded_and_fill_their_cells` | `>= 8` distinct colours on the composed figure |
| D6 | Light direction | visual | lit rim upper-left, shadow lower-right, one tone each |
| D7 | Alpha | scan touched frames | alpha is 0 or 255 except pre-existing semi-transparent overlays |
| D8 | No anti-aliasing | visual at 4x | hard edges only; no intermediate blend pixels on the silhouette |

## E. Era / role / wealth correctness

| ID | Gate | Pass condition |
| --- | --- | --- |
| E1 | Tier mapping | StoneAndFire=0; Agriculture/Medicine=1; Metallurgy/WritingAndSchools=2; Engineering/Computing/Aerospace=3 |
| E2 | Garment cut | tier 0 Pelt; tier 1 Tunic (Builder Apron); tier 2 Tunic (Builder Apron, Scholar/Healer Robe); tier 3 Coat (Builder/Forager) or Robe (Scholar/Healer) |
| E3 | Hat table | matches `humanoid_hat_index` exactly (spec section 7); no hat where the function returns `None` |
| E4 | Tool table | matches the role/tier tool in spec section 7; `has_tool=false` variant still readable |
| E5 | Wealth | Humble dull/no cape; Comfortable gold-ish trim; Wealthy sheen, bright trim, cape rule, piping |
| E6 | Culture | Timberland strap, Sunstone sash, Verdant leaf pin, Highland fur mantle; palette within the documented ramps |
| E7 | No modern leakage | tiers 0-1 contain no steel, neon, plastic or circuit motifs |

## F. Atlas budget (BLOCKER)

| ID | Gate | How to check | Pass condition |
| --- | --- | --- | --- |
| F1 | Humanoid budget | `packed_sheet_budgets_fit` | `HUMAN_SHEET_FRAMES == 499`, `<= 51 * 16` |
| F2 | Outfit budget | same | `OUTFIT_VARIANTS == 192`, `HUMAN_BODY_FRAMES == 384` |
| F3 | Tail budget | same | `HUMAN_OUTFIT_TAIL_FRAMES == 23` and `<= 32` |
| F4 | Building budget | same | `BUILDING_VARIANT_FRAMES == 1056`, plus 12 overlays <= 1152 |
| F5 | No new frames | diff of sheet builders | no new blit/index range |

## G. Tests (BLOCKER)

Run and paste the command plus result line for each:

```text
cargo check --release
cargo test --release --bin genesis_sim_gpu packed_sheet_budgets_fit
cargo test --release --bin genesis_sim_gpu legacy_humanoid_frames_are_readable_and_budget_holds
cargo test --release --bin genesis_sim_gpu portrait_sprites_are_centred_padded_and_fill_their_cells
cargo test --release --bin genesis_sim_gpu outfit_catalog_has_100_distinct_outfits_and_deterministic_selection
cargo test --release --bin genesis_sim_gpu every_outfit_silhouette_is_nonempty_padded_and_not_a_white_box
cargo test --release --bin genesis_sim_gpu packed_sheet_cells_never_bleed_into_neighbours
cargo test --release --bin genesis_sim_gpu pixel_sprites::tests
```

| ID | Gate | Pass condition |
| --- | --- | --- |
| G1 | Pixel commands | all six focused tests plus the `pixel_sprites::tests` sweep exit 0 |
| G2 | Full pixel module | `cargo test --release --bin genesis_sim_gpu pixel_sprites::tests` exit 0 |
| G3 | Test count | no test removed; added tests are named and meaningful |
| G4 | Flakiness | two consecutive runs produce the same pass/fail set |

## H. Patch hygiene

| ID | Gate | Pass condition |
| --- | --- | --- |
| H1 | Diff applies cleanly | `git apply --check patch.diff` at the base commit |
| H2 | Scope | no unrelated formatting churn, no reordering, no renamed symbols |
| H3 | Explanation | before/after describes what changes on screen and why |
| H4 | Measured palette | per-touched-frame colour count before/after is reported |
| H5 | Preview | `scripts/pixel_lab.ps1 -Family characters -Out ... -After <candidate.png>` runs and the sheet shows the improvement |
| H6 | Known gaps | patch names the baseline gap it addresses (spec section 12) and does not worsen another |

## Scoring

A patch is **accepted** only when every BLOCKER gate passes and no non-blocker
gate regresses. Otherwise it is **rejected** with:

1. the failing gate IDs,
2. the exact command/output that failed,
3. the smallest change that would pass,
4. whether the direction is worth a resubmission.

One improvement theme per patch. Mixed patches (e.g. hats + palette + new
tests) are rejected for reviewability even if every gate passes.
