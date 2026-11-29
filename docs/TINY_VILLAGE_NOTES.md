# TinyVillage study notes

Source: [dhar174/tiny_village](https://github.com/dhar174/tiny_village).
The README states MIT, but this checkout has no root `LICENSE` file (only
licenses inside bundled agent skills). We therefore copied **no code, JSON or
image**. The visual direction below was studied and applied as independent
design principles.

## What it is

A Python/Pygame village simulation with autonomous characters, GOAP + utility
planning, an optional TinyLlama decision layer, graph state, memories, building
interiors, jobs and an observer UI. The repository is large and includes design
specs, screenshots and generated palette concept boards.

## Most valuable material: the design specs

* `docs/superpowers/specs/2026-10-20-issue-728-visual-design.md` — pixel-art
  direction: angled top-down, 32×32 ground tiles, taller characters, warm
  "Meadow & Terracotta" palette, quiet panels, selected-villager ring/outline,
  local foreground fading, 4 px spacing grid, readable text over decorative
  pixel lettering.
* `.../issue-729-ui-design.md` — wireframes: persistent top bar, map left,
  right sidebar with entity browser + inspector, bottom event drawer; stable
  selection/focus; separate Paused/Running/Finished/Recovering states.
* `.../issue-727-ux-design.md` — journeys: selection never pauses; one consumed
  input per key; blocked states explained; save/load guard; honest evidence.
* `.../references/issue-728-palette-comparison.png` — three palette concepts,
  "Meadow & Terracotta" recommended (greens, clay roofs, cream plaster, timber,
  sandy paths, restrained teal).

These are **planning documents**, not shipped implementation. The palette board
was generated as a concept, not a screenshot or production asset.

## What was adopted

* **Ground-plane selection.** The selected citizen now gets a flat ellipse with
  a dark halo and white ring, matching the top-down camera. It is readable on
  snow, sand and pale roofs without relying on colour alone.
* **Local occlusion exception.** Foreground roofs/trees are no longer repainted
  over the selected citizen, so the inspector target cannot disappear behind
  scenery.
* **Spacing/contrast checklist.** The existing 4 px spacing scale and dark HUD
  were audited against the spec's 4/8/12/16 rhythm and non-colour cues.
* **Clade colour in the inspector and at the feet**, so identity is visible
  without opening a panel (see `LIFEENGINE_NOTES.md` for the cross-project
  visual language).

## Considered but not applied yet

* The warm Meadow & Terracotta palette as an optional **settlement theme**. Our
  current identity is a dark scientific HUD; replacing it globally would break
  the existing art direction. A future optional "Village" skin could use clay
  roofs, cream plaster, timber and sandy paths.
* 18/16/24 logical-pixel type scale: our HUD uses small pixel fonts for density;
  raising the base size needs a full responsive pass, not a silent font swap.
* Named-save/quicksave UX and focus traversal: our save-slot panel already
  exists; the spec's guard/state matrix is a good reference for a later pass.
* LLM/GOAP characters: our agents learn and evolve rather than call a language
  model, which is the stronger research platform for this project.

## Note on assets

No TinyVillage PNG, JSON, font or Python source was copied. The concepts above
are reimplemented in Rust/egui with our procedural pixel art.
