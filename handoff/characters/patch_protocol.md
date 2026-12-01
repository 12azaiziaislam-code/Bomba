# Patch protocol (code-only handoff)

The external coding AI returns **one unified diff** against the base commit.
No zip of edited files, no prose-only description, no rewritten modules.

Base commit: `8e7c539`
Primary file: `src/ui/pixel_sprites.rs`
Optional second file: `src/ui/outfit_variants.rs`

The kit contains exact copies of both files under `full/`. They are the context
of record; the diff must apply to the files in the repository, not to the
copies.

## 1. Allowed edits

You may edit:

* `src/ui/pixel_sprites.rs` - the humanoid layer generators, `outfit_spec`,
  `humanoid_hat_index`, and additive tests in the existing
  `#[cfg(test)] mod tests`.
* `src/ui/outfit_variants.rs` - **only** if the improvement genuinely needs an
  age/climate/season/disaster overlay change. State why in the summary.

You must not edit:

* `src/ui/render_world.rs` (layer order is fixed)
* `src/sim/**` (gameplay, simulation, saves)
* `src/ui/*` other than the two files above
* `Cargo.toml`, `Cargo.lock`, CI config, docs outside this kit
* The tests to weaken a threshold.

If an improvement seems to require another file, stop and explain the blocker
instead of editing it.

## 2. Hard constraints (repeat)

* Cell sizes unchanged: humanoid layer **16 x 22**, atlas cell **20 x 24**,
  building cell **32 x 32**, fauna **18 x 16**.
* **1 px outline**, canonical `#2A2020`; no second outline pass.
* **<= 16 distinct opaque RGB colours** on each touched frame (do not exceed
  the frame's baseline count; report both).
* **>= 1 px transparent padding** in the packed cell (2 px left/right, 1 px
  top/bottom). The 16 x 22 layer keeps left/right/top margin; both feet sit on
  the ground line, row 21.
* Feet on **row 21** of the 16 x 22 layer, no floating figure.
* Atlas budgets: **1056** building variants, **499** humanoid frames, **192**
  outfit recipes, **23**-frame outfit tail (`<= 32`).
* **No new dependencies**, no new crates, no new features.
* **No signature changes** for the frozen functions in `spec.md` section 11.
* **No index or enum reordering.** Save data and UVs depend on it.
* No RNG, time, allocation-order or platform-dependent behaviour.
* No anti-aliasing, text, watermark, gradient or glow.
* One improvement theme per patch.

## 3. Diff format

Generate the diff from the repository root at the base commit:

```text
git diff --no-color --src-prefix=a/ --dst-prefix=b/ -- src/ui/pixel_sprites.rs src/ui/outfit_variants.rs > patch.diff
```

Requirements:

* Unified diff (`--- a/...`, `+++ b/...`, `@@` hunks). No `--stat`-only output.
* Paths exactly `a/src/ui/pixel_sprites.rs` and
  `b/src/ui/pixel_sprites.rs` (plus the outfit file if used).
* Include **3 lines of context** (git default). Do not use `-U0`.
* No binary hunks, no mode changes, no renames.
* No CRLF-only churn. Keep the file's existing line endings.
* The diff must apply with:

```text
git apply --check patch.diff
git apply patch.diff
```

* If the diff is larger than ~400 changed lines for one theme, split the theme
  or justify the size.

## 4. Required return package

Return these sections in this order:

### 4.1 Summary
One paragraph: the visual problem, the chosen approach, and the files touched.

### 4.2 Before / after
* What the sprite looked like before (which pixels/silhouette read wrong).
* What it looks like after, in concrete pixel terms (e.g. "hat brim widened
  from 1 px to 2 px at rows 3-4; hands moved from x=2 to x=1 with 1 px gap").
* Which eras/roles/wealths are affected, and which are intentionally untouched.

### 4.3 Measured palette
For each touched generator, report:
`frame/tier/role -> distinct opaque RGB before -> after`.
If the count did not drop, explain why the frame still complies.

### 4.4 Patch
The full unified diff in a fenced `diff` block. Nothing elided. No "..." in the
middle of a hunk.

### 4.5 Tests run
Exact commands and the final result line. Minimum:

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

If a test could not run, say so and why. "Should pass" is not a result.

### 4.6 Preview
State that `scripts/pixel_lab.ps1 -Family characters` was run, and attach or
describe the candidate sheet. The reviewer will compose before/after with
`-After`.

### 4.7 Risks
Anything the reviewer should eyeball: tier-specific exceptions, cape overlap,
hat/tool collisions, colour-count trade-offs.

## 5. Rejection rules

The patch is rejected without a full review if any of these is true:

1. It edits a file outside the allowed scope.
2. It adds/removes a dependency or changes `Cargo.toml`/`Cargo.lock`.
3. It changes a frozen signature, return type or index formula.
4. It reorders enum variants, atlas bases or the layer order.
5. It adds atlas frames or exceeds 499/192/1056.
6. It weakens, deletes or skips a test, or adds `#[ignore]`.
7. It makes content touch a cell edge, float above the ground line, or exceed
   the palette budget on a touched frame.
8. It is not a unified diff, cannot apply with `git apply --check`, or elides
   hunks.
9. It mixes unrelated themes (e.g. hands + hats + palette refactor).
10. It introduces anti-aliasing, text, watermarks, gradients or glow.
11. It breaks `cargo check --release` or any required test.
12. It changes behaviour outside art (simulation, saves, inputs, UI layout).
13. It claims tests passed without pasting the command and result.

## 6. Review loop

```text
base commit
   |
   v
[1] external AI returns patch.diff + report
   |
   v
[2] maintainer: git apply --check && git apply
   |
   v
[3] cargo check --release
   |
   v
[4] required pixel tests
   |
   v
[5] scripts/pixel_lab.ps1 -Family characters -Out handoff/characters/preview/candidate.png
   |    (or -Out .../compare.png -After .../candidate.png)
   v
[6] rubric.md gates A-H
   |
   +--> PASS: merge, regenerate before.png from the new baseline
   |
   +--> FAIL: return gate IDs + command output; one resubmission
```

A resubmission must be a complete new diff against the **same base commit**,
not a delta on top of the rejected diff.
