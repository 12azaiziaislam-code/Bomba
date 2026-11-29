# LifeEngine study notes

Source: [MaxRobinsonTheGreat/LifeEngine](https://github.com/MaxRobinsonTheGreat/LifeEngine).
The repository is **GPL-3.0**. No source code, shader, asset or palette file from
it was copied into Genesis 2D. Only visual/interaction ideas were studied and
independently reimplemented.

## What it is

A browser artificial-life grid: organisms are made of cell types (mouth,
producer, mover, killer, armor, eye), mutate their anatomy, and a tiny eye/brain
maps observed cell types to chase/retreat/ignore. Rendering is a Canvas 2D grid
with flat cell colours, highlights, an organism editor, and population/species/
mutation charts.

## Comparison

| Dimension | LifeEngine | Genesis 2D |
|---|---|---|
| Brain | 3 reactions mapped from observed cell type | 256-neuron recurrent genome and dynamic NEAT, both with lifetime learning |
| World | grid cellular automaton | pixel-art planet with terrain, settlements, economy, politics, space |
| Art | flat coloured cells | procedural sprites, 4-frame walks, layered portraits, 2.5D terrain |
| Strength | readability of every cell and lineage | depth, scale and emergent civilization |

Its AI is far simpler; replacing our brains with it would be a downgrade. Its
visual strength is that **state is readable at a glance**: distinct cell colours,
vision rays, selection highlights and a species/fossil record.

## What was adopted (ideas, reimplemented)

* **Selected-citizen vision rays.** Five forward rays sampled from the real
  planet (biomass, water, fire, buildings) are drawn only for the selected
  citizen. Green = food, blue = water, red = fire, amber = structure, faint grey
  = nothing in range. This makes the brain's actual sensing inspectable instead
  of decorative.
* **Clade colour identity.** The heritable hue now drives a one-pixel accent at
  a citizen's feet, the inspector header accent, and a `Clade colour` row. The
  same lineage reads consistently across the world and the UI.
* **Selection that survives terrain.** The selected citizen uses a flat ground
  ellipse with a dark halo plus a white ring, and foreground roofs/trees are not
  repainted over it. Selection is never lost under scenery.
* **Ground-plane UI language.** Ellipse rings, contact shadows and foot accents
  all sit on the ground, matching the top-down/2.5D camera instead of floating
  screen-space bubbles.

## Deliberately not adopted

* Flat single-colour cells: our sprites and buildings carry more identity.
* A three-action eye brain: weaker than both Genesis architectures.
* GPL code/assets: incompatible with copying into this repository.

## Possible follow-ups

1. A species/fossil record panel with anatomy/lineage classification.
2. A mutation-rate chart (the gene landed with the LittleWorld port).
3. An in-game organism/building editor; LifeEngine's editor is a good reference
   for a minimal palette + paint + validate loop.
