# Improvement tasks

Pick **one** task per patch. Each task lists the exact file, the visual problem,
allowed approach, and measurable acceptance criteria. Criteria are phrased so a
reviewer can mark PASS/FAIL with `rubric.md` gates and the test suite.

Tasks are ordered by value/risk. T1-T5 are the best first handoffs.

Global rules for every task:

* Only `src/ui/pixel_sprites.rs` (and `src/ui/outfit_variants.rs` if the task
  says so).
* No new atlas frames, no signature changes, no dependency changes.
* Keep `cargo check --release` and all pixel tests green.
* Include a before/after sheet and the measured palette count for touched
  frames.

---

## T1 - Hands and cuffs survive 1x

**Problem.** Hands are 2 px and sit directly under a 1 px cuff. At 1x the skin
pixels merge into the sleeve and the arm reads as a stump. On the far arm, the
shade tone drops the hand into the outline.

**Where.** `make_humanoid_body_layer`, sleeves/hands block (~lines 8860-8890).

**Approach.** Keep the sleeve length logic. Give the hand a 2x1 or 2x2 skin
block with at least one transparent or outline pixel separating it from the
cuff. Keep the near/far arm shading (near `light`, far `shade(base, 0.82)`).
Do not lengthen arms past row 16; the tool layer overlaps at x=2 and x=12.

**Acceptance.**
* At 1x, both hands are visible skin-coloured clusters and are not adjacent to
  a cuff pixel of the same colour.
* Hand pixels are inside rows 12..17 and x in {1,2,3} / {12,13,14}.
* `every_outfit_silhouette_is_nonempty_padded_and_not_a_white_box` passes.
* `legacy_humanoid_frames_are_readable_and_budget_holds` still reports
  `<= 10%` near-black and `>= 25%` lit.
* Touched frames use no more colours than before (target <= 16).
* No change to legs, torso or tool positions.

**Reject if.** Hands float detached from the arm, or the far hand becomes a
second outline blob.

Rubric: B3, B4, C5, D3, D4, G1-G2.

---

## T2 - Hat brims that read against dark ground

**Problem.** Hats 0-7 are 1-2 px tall at the brim. Hard hat (0), straw (2) and
felt (7) lose their brim when the sprite is over dark terrain, so the role hat
looks like hair. Hood (4) can swallow the face.

**Where.** `make_humanoid_hat_layer` (all eight arms) and
`humanoid_hat_index` mapping (do not change the mapping unless the task is
explicitly about selection).

**Approach.** Widen the defining brim by 1 px on each side, add one lit top edge
and one dark underside row. Keep the total hat inside rows 0..4 and x 2..13.
Do not cover the eyes (rows 3-5); the face is drawn on the head layer below the
hat and must remain visible. Hood (4) should frame x=3..12 but leave x=5..10,
rows 3..6 open.

**Acceptance.**
* Each hat has a unique silhouette at 1x: hard hat flat+wide, leather cap
  rounded, straw/felt wide asymmetric brim, scholar cap tall with a band, hood
  open oval, healer cap white with a red cross.
* Hat bbox differs from hair style 0 by >= 2 px in width or height.
* Eyes (head pixels at x=6/9, row 4-5) remain visible for every hat.
* `portrait_sprites_are_centred_padded_and_fill_their_cells` passes (centred,
  padded, >= 8 colours).
* Outline stays 1 px and no hat pixel touches row 0 or the canvas edge.
* Palette count per hat frame <= 16.

**Reject if.** A hat covers the whole face, or hats become indistinguishable
from each other at 1x.

Rubric: B1-B3, C1, C3, D1-D4, E3, G1-G2.

---

## T3 - Tools read as the role, not a stick

**Problem.** At 1x the tier-1 sickle and tier-2 scythe collapse into the same
diagonal; the builder hammer head merges with the hand; the scholar scroll and
book are both small rectangles; the healer bag and case read as a generic box.

**Where.** `make_humanoid_tool_layer` (four role arms x four tiers x
`has_tool`).

**Approach.** Keep the anchor at x=10..15 (right hand) and x=1..5 (left-hand
healer/forager props). Differentiate by silhouette, not colour:
* Forager: sickle = short hooked blade; scythe = long shaft + long blade;
  hook = open C at the tip.
* Builder: increase the head/handle contrast (2 px head, 1 px handle); powered
  driver gets a visible chuck and a 1 px cyan bit.
* Scholar: tablet = square + stylus; scroll = horizontal roll with two end
  caps; book = spine + page block; datapad = screen inset with 2 px glow.
* Healer: bundle = leafy top; satchel = flap + clasp; bag = handle + cross;
  case = handle + latch + cross.
Do not increase the tool's occupied rows beyond 9..18; it must not cover the
head or feet.

**Acceptance.**
* For each role, all four tiers have pairwise different tool bounding boxes or
  a >= 8 px pixel diff between adjacent tiers.
* `has_tool=false` remains visually distinct from `has_tool=true` for Forager
  (basket) and changes the Builder head tone.
* Tool never touches the head region (rows 0..7) or the ground row (21).
* Every tool has >= 1 transparent pixel of separation from the torso, or a
  clean outline between them.
* All pixel tests pass; no new colours above the frame baseline.

**Reject if.** A tier is only recoloured, or the tool overlaps the face.

Rubric: B3-B4, C1, C4, D2-D4, E4, G1-G2.

---

## T4 - Child and elder silhouettes at scaled size

**Problem.** The renderer scales the whole sprite by `height_scale` (child
0.78, elder 0.94) and `width_scale` (0.86 / 0.97), but the body rig keeps adult
proportions. The age overlay is then squeezed: child overalls sit too low and
the elder shawl can cover the tool hand.

**Where.** `make_humanoid_age_layer`; optionally the scale values in
`src/ui/outfit_variants.rs` (`AgeStage::height_scale/width_scale`) **only** if
the task explicitly includes it.

**Approach.** Redesign the overlay to be scale-aware:
* Child: raise the overall bib to rows 9-13, keep bright straps at x=5 and
  x=10, shorten the hem so boots remain visible after 0.78x scaling.
* Adult: keep the belt buckle minimal (current behaviour).
* Elder: lower the shawl one row, keep the long robe hem above row 20 so the
  boots still read, and do not draw a walking stick over the tool hand (x>=12).
No new frames: only the three existing age cells may change.

**Acceptance.**
* At 0.78x/0.86x (child) and 0.94x/0.97x (elder), head, hands, boots and tool
  remain visible in the candidate sheet.
* Child overlay does not cover the face or the tool anchor.
* Elder overlay does not cover row 21 (ground) and does not touch x=14.
* `HUMAN_AGE_FRAMES == 3` and `HUMAN_OUTFIT_TAIL_FRAMES == 23` unchanged.
* All pixel tests pass; no atlas constant changes.

**Reject if.** The patch changes the atlas layout or adds an age-specific body
frame, or changes gameplay/simulation scale.

Rubric: B3-B5, C1, C5-C6, D3, E1, F1-F5, G1-G2.

---

## T5 - Feet, boots and the ground line

**Problem.** Boots are a 2x2 block plus a sole pixel; at 1x they can merge into
one dark mass, especially with tier-2/3 `lower` colours that are close to the
boot colour. The stride frame moves both legs by 1 px and can break the ground
contact.

**Where.** `make_humanoid_body_layer`, legs/boots block.

**Approach.** Keep the two-frame stride. Give each boot a distinct toe pixel,
one lit top row and a dark sole on row 21. Increase leg/boot value contrast for
tiers 2-3 without going near-black. Ensure both frames keep at least one boot
pixel on row 21.

**Acceptance.**
* At 1x both boots are separate and each has a lit top and a dark sole.
* Row 21 has opaque boot pixels in both walk frames for all 192 outfits.
* `max_y >= canvas.h - 2` in
  `every_outfit_silhouette_is_nonempty_padded_and_not_a_white_box`.
* Boot colours differ from `lower` by at least one visible step (not equal).
* Near-black stays `<= 10%` of opaque pixels.
* No leg pixel above row 14 (torso hem stays clean).

**Reject if.** The figure floats, the stride disappears, or legs become a
single 4 px column.

Rubric: B3-B5, C1, C6, D3-D4, G1-G2.

---

## T6 - Palette consolidation to the 16-colour budget

**Problem.** Frames use `shade`/`mix` ramps plus many literal colours. Several
frames exceed 16 distinct opaque RGB values, which makes the sprite noisy and
hard to harmonise across eras.

**Where.** `make_humanoid_body_layer` primarily; other generators only if the
task scope is widened.

**Approach.** Define a small local ramp per material (base, lit, shadow) and
reuse it. Replace one-off literals with existing spec colours where possible.
Do not change the hue identity of a role/culture. Keep skin, hair, trim and
outline distinct.

**Acceptance.**
* For every touched frame: distinct opaque RGB <= 16.
* For every touched frame: count after <= count before.
* Report a table `tier/role/wealth/frame: before -> after`.
* Role read and culture read unchanged at 1x (subjective gate C2/E6 still
  passes).
* `>= 8` colours remain (do not flatten the sprite).
* All pixel tests pass, especially the `>= 25%` lit and `<= 10%` near-black
  checks.

**Reject if.** The patch achieves 16 by deleting shading entirely, or changes
palette identity (e.g. healer stops being pale).

Rubric: C2, D3-D5, E5-E6, G1-G2.

---

## T7 - Outline unification to #2A2020 (optional, higher risk)

**Problem.** Humanoids and fauna are generated with `[54, 42, 42]` (`#362A2A`)
while the canonical kit outline is `#2A2020`. The difference is small but makes
edge contrast inconsistent with newer art.

**Where.** `SpriteAtlas::new` call site in `src/ui/pixel_sprites.rs` plus the
two test call sites that pass `[54, 42, 42, 255]`.

**Approach.** Change the humanoid/creature outline constant in one place. Do
not introduce a second outline pass. Update only the test fixtures that
hard-code the old colour.

**Acceptance.**
* Humanoid and fauna edges use `#2A2020`; buildings keep `#121016`.
* No double outline, no outline inside the silhouette.
* All pixel tests pass with the updated fixtures.
* Before/after sheet shows equal or better edge contrast at 1x and 4x.
* Diff is limited to the outline constant and test fixtures; no generator
  geometry changes.

**Reject if.** The patch also restyles sprites, or changes the atlas layout.

Rubric: D1-D2, C1, G1-G2.

---

## T8 - Cape, sash, pauldron and insignia readability

**Problem.** Wealthy capes are two 2x7 strips that can look like extra arms.
Sashes and pauldrons add single pixels that disappear at 1x. The insignia pixel
can collide with the tool.

**Where.** `make_humanoid_body_layer`, cape/wealth/role detail blocks;
`outfit_spec` flags (do not change the flag logic unless the task says so).

**Approach.** Make the cape read as fabric: connect it at the shoulders, taper
the bottom, and keep it behind the arms (x=1..2 and x=13..14). Sash: a 2 px
diagonal with a lit top pixel. Pauldron: 2x2 with a 1 px trim, only tier >= 2
Builder. Keep insignia at x=10, rows 10-11, away from the tool anchor x=12.

**Acceptance.**
* Cape silhouette is connected to the shoulder line and never reads as a third
  arm (>= 2 px gap from the hand).
* Sash/pauldron/insignia are visible at 1x for the exact flag combinations in
  `outfit_spec`.
* No flag logic change (diff of `outfit_spec` shows colour-only edits unless
  the task explicitly widens scope).
* Cape only for `wealth == Wealthy` and (`tier >= 1` or Highland), matching the
  spec table.
* Palette count per touched frame <= baseline.
* All pixel tests pass.

**Reject if.** Capes are drawn in front of the torso, or every wealth tier gets
a cape.

Rubric: C1-C2, D3-D4, E5-E6, G1-G2.

---

## T9 - Hair and hat transitions

**Problem.** Hair styles 0-7 are only drawn when no hat exists, but several
styles occupy the same rows as hat brims. In the preview, a hat can look like a
hair style and vice versa, especially for Forager tier 1 (straw hat) vs hair 6
(curly cloud).

**Where.** `make_humanoid_hair_layer` (8 arms) and the hat arms they collide
with.

**Approach.** Pull hair silhouettes inward at the crown (rows 0-2) so any hat
has a clean cap line. Keep sideburns/ponytails below row 5. Differentiate hair
6 from straw hat 2 by height and brim shape, not colour.

**Acceptance.**
* For every hat, the composited frame differs from the same frame with each of
  the 8 hair styles by >= 6 px in the head region.
* Hair never paints above row 0 or outside x=3..13.
* Hats always paint over the crown; no hair pixel is visible through a hat.
* All pixel tests pass; palette count not increased.

**Reject if.** Hair is hidden for hatless roles, or hats are made taller than
row 4.

Rubric: C1, C3, D3, E3, G1-G2.

---

## T10 - Modern tiers must not look medieval

**Problem.** Tier 3 (Engineering/Computing/Aerospace) reuses the Robe/Coat cut
and warm trim. At 1x a tier-3 Scholar can read as a tier-2 Scholar, and a
tier-3 Forager coat can read as a Builder coat. The only modern cues are the
datapad and hard hat.

**Where.** `outfit_spec` tier >= 3 branch (colour only) and the tier-3 arms of
the body/tool/hat generators.

**Approach.** Use the existing desaturation and cool trim. Add one structural
cue per role that does not add frames: angled technical collar, reflective
chest strip (1 px), tool holster, or visor-free headset pixel. Keep the
silhouette in the same bbox. Do not add neon except the existing cyan tool
accents.

**Acceptance.**
* At 1x, every tier-3 role is distinguishable from the same role at tier 2
  without reading the tool.
* No warm gold trim remains on tier 3 except the existing insignia rule.
* No new colours above the frame baseline; <= 16 on touched frames.
* Garment cut and hat/tool mapping unchanged.
* All pixel tests pass.

**Reject if.** The patch changes tier mapping, adds sci-fi armour to tier 2, or
uses more than one neon accent.

Rubric: C1-C2, D3-D4, E1-E2, E7, G1-G2.

---

## Suggested order

1. **T1** hands (smallest, highest readability win).
2. **T2** hats (role read).
3. **T5** feet (grounding).
4. **T3** tools (role read).
5. **T4** age overlays.
6. **T6** palette (after geometry settles).
7. **T8** wealth details.
8. **T9** hair/hat collision.
9. **T10** modern tier.
10. **T7** outline unification last (touches every frame and the call site).

## Definition of done (any task)

* One theme, one diff, applies with `git apply --check`.
* `cargo check --release` exit 0.
* All seven required test commands pass.
* Candidate sheet reviewed at 1x/2x/4x against `preview/before.png`.
* Palette table included.
* No BLOCKER gate in `rubric.md` fails.
