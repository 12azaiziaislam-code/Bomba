# KeeperRL study notes

Source: [miki151/keeperrl](https://github.com/miki151/keeperrl).
License: **GPL-2.0** for code. Media in `data/` is restricted to the official
binary; `data_free/` media is CC BY-SA 2.0. No KeeperRL code, tile, icon, font
or UI image was copied into Genesis 2D. Only design ideas were studied and
independently reimplemented.

## What it is

A C++/SDL dungeon-management roguelike. The renderer is a layered 2D tile
engine; the UI is a skinned panel system with a minimap, icon deck, team/spell
icons, bars and scrollbars.

## The most valuable graphics ideas

### Layered tile grammar (`tile.h` / `tileset.cpp`)

A tile is not one sprite. It composes:

* a base sprite plus a **background** layer;
* **directional connection variants** for roads/walls/water (15 masks:
  `n`, `e`, `s`, `w`, `ne`, `nw`, `se`, `sw`, `ns`, `ew`, `nes`, `new`,
  `nsw`, `esw`, `nesw`);
* **corner pieces** and **extra borders** for cliffs, mountains and coastlines;
* **translucency**, **round shadow**, **wall shadow**, **move-up** (tall props),
  **floor borders**, **highlights**, **FX** and **animation** flags;
* an ASCII fallback with per-state colours (hidden / invisible / planned).

This is the right mental model for pixel maps: terrain, structure, decoration
and effects are separate layers, and autotiling is a mask lookup, not a pile of
special cases.

### UI skin

KeeperRL ships a real skin: 9-slice window corners, horizontal/vertical bars,
scrollbar marks, button backgrounds, minimap icons, team icons and spell icons.
Panels feel physical because the frame is drawn from corners + edges, not a
single flat rectangle.

### Minimap

A small terrain thumbnail with settlement/icon dots and a camera rectangle.
This is the one feature adopted now (see below).

## What was adopted

* **Live minimap in the control rail.** A 160×80 terrain thumbnail is baked
  every 2.5 seconds from the real planet (biome base colour + biomass + fire),
  then overlaid with tribal centres in their real tribe colours, the selected
  citizen, and the current camera rectangle. Click or drag the thumbnail to
  jump the surface camera; it never mutates the simulation. This gives the
  player KeeperRL's "where am I / where is everyone" read without opening the
  full atlas.
* **Layered mental model.** The existing terrain/road/building/sprite passes
  already follow this separation; the minimap now makes the strategic layer
  legible from the HUD.

## Considered, not applied yet

1. **9-slice panel frames** for cards: corner + edge textures instead of a flat
   `rect_stroke`. Our egui theme is flat and dark by design; a restrained
   corner-bracket pass is the compatible next step.
2. **Autotile corner variants** for roads/cliffs beyond the current connection
   masks. Our roads are already terrain-aware, but dedicated outer corners and
   extra-border pieces would remove the remaining hard edges.
3. **Minimap icons** (fort, mine, market, danger) using the existing procedural
   icon atlas. The current minimap uses coloured dots; icons would need a small
   legend to avoid ambiguity.
4. **Fog/known-tile memory.** KeeperRL dims remembered tiles. Genesis is an
   omniscient civilization sim, so this is a scenario option, not a default.

## AI comparison

KeeperRL's AI is a mature task/priority system for dungeon management (jobs,
equipment, quarters, tribes) but it is authored behaviour, not learned. Genesis
keeps learned/evolved brains; the useful transfer is **task legibility** (show
the current job, its target and blockers), not the planner itself.
