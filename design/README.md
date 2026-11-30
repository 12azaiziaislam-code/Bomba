# Design Atlas Manifest

This directory is the art-side counterpart to the packed sprite atlas in
`src/ui/pixel_sprites.rs`. It is a mechanical inventory of **every art slot**
the game's sprite layout implies, plus the slots the 5000+ asset upgrade plan
adds. It is generated, not hand-edited.

- `atlas_manifest.json` — 5,954 entries covering 9,975 frame slots.
- `atlas_manifest.schema.json` — JSON Schema for the manifest.
- `tools/gen_atlas_manifest.py` — the generator and validator.

The manifest is intentionally independent of game code. It only reads the
documented layout constants and enum names, so the art team can plan work
without changing `src/`.

## Regenerate

From the repository root:

```bash
python tools/gen_atlas_manifest.py
```

The script writes both JSON files, prints per-category counts, and exits
non-zero if any invariant fails. Regeneration is deterministic: there are no
timestamps, ids are stable, and entry order follows a fixed category order.
The only diff should be an actual inventory change.

Current exact totals:

```
entries: 5,954
slots:   9,975
aliases: 16
sheets:  21
```

## Categories

Every entry has exactly one of these categories:

| Category | Entries | Slots | What it covers | ID shape |
|---|---:|---:|---|---|
| `character` | 244 | 4,061 | 192 outfits × 4 walk frames, 20 heads, 12 hairs, age/climate overlay tail | `character/outfit/{era}/{culture}/{role}/{wealth}` |
| `animal` | 19 | 96 | 14 `Species` × 4 frames, plus 5 livestock kinds | `animal/{species}` |
| `building` | 1,068 | 1,068 | 11 art kinds × 8 materials × 4 cultures × 3 wealth, plus 12 overlays | `building/{kind}/{material}/{culture}/{wealth}` |
| `construction` | 2,160 | 2,160 | 5 stages × 12 kinds × 3 families × 4 cultures × 3 wealth | `construction/{kind}/{family}/{culture}/{wealth}/{stage}` |
| `ruin` | 2,125 | 2,125 | 2,112 ruin frames (11 × 8 × 2 tones × 4 causes × 3 decays) + 13 props | `ruin/{kind}/{material}/tone_{tone}/{cause}/decay_{n}` |
| `fire` | 48 | 48 | 8 small + 8 large flames, crown/ground fire, embers, smoke, coal beds, char | `fire/{layer}/{frame}` |
| `terrain` | 52 | 52 | 23 ground details, 11 biomes, 7 height classes, 5 relief classes, 6 side walls | `terrain/{group}/{name}` |
| `road` | 6 | 96 | 6 `RoadSurface` classes × 16 four-bit autotile masks | `road/{surface}` |
| `bridge` | 24 | 24 | 4 `CrossingKind` × 3 spans × 2 orientations | `bridge/{kind}/{span}/{axis}` |
| `tool` | 21 | 74 | 16 era/role tool sets (4 frames each) + caravan and 4 haulers | `tool/{era}/{role}` |
| `hat` | 31 | 15 | 15 real hat styles + 16 era/role mappings (all aliases); Stone & Fire roles now have packed bands | `hat/{era}/{role}`, `hat/style_{n}_{name}` |
| `ui` | 65 | 65 | View, inspector, menu, emote, item, goods, building, resource and HUD icons | `ui/{group}/{name}` |
| `space` | 61 | 61 | 8 planets, Mars terra overlay, 2 rockets, 7×4 terraform surfaces, colony/mission/body icons | `space/{group}/{name}` |
| `effect` | 30 | 30 | 8 emotes, 6 weather intensities, 12 disaster phases, 4 selection rings | `effect/{group}/{name}` |
| **Total** | **5,954** | **9,975** | | |

`Slots` counts actual atlas cells (or frames) owned. `Entries` also counts
`alias_of` entries, which point at another entry's slot and consume no new
cell. The hat category is the only place this happens today.

## Sheets

`sizes` are the authored sprite/content size in the entry; `cell` is the packed
atlas cell. Content is centred inside the cell with transparent margins so
`NEAREST` sampling never bleeds a neighbour.

| Sheet | Cell | Grid | Used / Capacity | Status |
|---|---|---:|---:|---|
| `humanoid_parts` | 20×24 | 64×16 | 966 / 1,024 | exists |
| `building_variants` | 32×32 | 32×36 | 1,068 / 1,152 | exists |
| `construction_stages` | 32×32 | 48×46 | 2,160 / 2,208 | exists |
| `remnants` | 32×32 | 32×67 | 2,125 / 2,144 | exists |
| `fire` | 24×32 | 8×6 | 48 / 48 | exists |
| `ground_details` | 16×20 | 16×4 | 23 / 64 | exists |
| `wildlife` | 18×16 | 14×4 | 56 / 56 | exists |
| `vehicles` | 20×16 | 8×2 | 10 / 16 | unpacked |
| `emotes` | 10×10 | 8×1 | 8 / 8 | unpacked |
| `celestial` | 48×48 | 4×3 | 9 / 12 | unpacked |
| `rockets` | 16×24 | 2×1 | 2 / 2 | unpacked |
| `character_expansion` | 20×24 | 32×16 | 0 / 512 | planned |
| `livestock` | 20×16 | 8×5 | 40 / 40 | exists |
| `terrain_tiles` | 32×32 | 16×16 | 29 / 256 | planned |
| `roads_planned` | 32×32 | 8×16 | 96 / 128 | planned |
| `bridges_planned` | 32×48 | 8×8 | 24 / 64 | planned |
| `ui_icons_planned` | 16×16 | 16×8 | 65 / 128 | planned |
| `offworld_surfaces` | 64×64 | 8×8 | 32 / 64 | planned |
| `offworld_buildings` | 32×32 | 8×4 | 18 / 32 | planned |
| `weather_effects` | 64×64 | 8×8 | 22 / 64 | planned |

Sheet status:

- `exists` — packed into a real texture by `SpriteAtlas::build` today.
- `unpacked` — implemented as individual GPU textures. The row is the logical
  packing target, not a texture that exists yet.
- `planned` — no current art; slots are reserved by this plan.

## Statuses

Each entry's `status` describes the current source of truth, not the target:

- `exists` — the slot is implemented and packed in an existing sheet.
- `procedural` — the concept is implemented, but drawn at runtime as an
  individual texture, shader, primitive or glyph. The `sheet`/`atlas_index`
  fields are the proposed atlas home, so converting it is a contained change.
- `missing` — the slot is reserved but has no implementation yet.

Current status split:

| Status | Entries | Slots |
|---|---:|---:|
| `exists` | 5,715 | 9,564 |
| `procedural` | 239 | 411 |
| `missing` | 0 | 0 |

Start art work with `missing`, then convert `procedural` where an atlas slot
already exists. `exists` entries are already shippable art and mainly need
quality passes, not new slots.

## Sizes and anchors

- Humanoid pieces (`character`, `hat`, `tool`) are authored at 16×22 inside a
  20×24 cell. Feet baseline is the bottom of the 22 px content box.
- Buildings, construction stages, ruins and remnant props are 32×32. A ruin
  or overlay must register exactly with the finished building footprint.
- Animals and livestock are 18×16, two frames, feet on the bottom row.
- Ground details are 16×20 and ground-hugging; snow-tree frames align with the
  legacy 16×20 tree sprites.
- Fire cells are 24×32. Small flames occupy 16×24, particles and coal beds are
  smaller content centred in the cell.
- Roads are 32×32 autotiles; bridges are 32×48 and oriented NS/EW.
- Planets are 48×48; rockets 16×24; offworld surfaces 64×64; UI icons 16×16.
- Always leave at least one fully transparent pixel of margin. Never let
  content touch the cell edge: the atlas samples UVs with a quarter-texel
  inset and relies on that margin at high zoom.

## Index math

The generator mirrors the Rust formulas exactly. Do not reorder a sheet
without bumping its capacity and the corresponding Rust constants.

- Outfit body: `(((tier*4 + culture)*4 + role)*3 + wealth)*4`
  - `tier` 0..4, `culture` Timberland/Sunstone/Verdant/Highland,
    `role` Forager/Builder/Scholar/Healer, `wealth` Humble/Comfortable/Wealthy.
- Humanoid blocks:
  `body 0..768`, `heads 768..788`, `hair 788..800`, `tools 800..928`,
  `hats 928..943`, `age 943..946`, `garments 946..962`, `disasters 962..966`.
- Tool set: `800 + ((tier*4 + role)*2 + carried)*4 + frame`; each set owns four
  consecutive cells.
- Building: `((kind*8 + material)*4 + culture)*3 + wealth`, with 11 art kinds
  (`Barn` shares `FarmPlot`) followed by 12 overlays at 1056..1068.
- Construction: `((((stage*12 + kind)*3 + family)*4 + culture)*3 + wealth)`,
  stage-major, 12 kinds including `Barn`.
- Ruin: `(((kind*8 + material)*2 + tone)*4 + cause)*3 + decay`, tone 0 =
  warm (Timberland/Sunstone), tone 1 = cool (Verdant/Highland).
- Fire bases: small 0, large 8, crown 16, ground 22, embers 28, smoke 34,
  coal bed 40, char 44.
- Roads: `surface*16 + mask`, mask bits `N=1, E=2, S=4, W=8`.

## How new assets plug into the atlas

1. **Find or claim a slot.** Filter the manifest by category and status. For a
   new asset, add a generator entry in the owning `add_*` function and give it
   a stable id, size, frame count, sheet and source function. Use an existing
   planned sheet when possible; add a new sheet entry only when cell size or
   ownership differs.
2. **Author to spec.** Match the row's `size`, transparent margin, outline
   style and baseline. Keep the silhouette readable at map zoom and in the
   4–8× inspector portrait.
3. **Place it at `atlas_index`.** For packed sheets, the cell index is the
   contract. For unpacked sheets, pack into the logical cell order shown here
   when the conversion happens.
4. **Update status and source.** Change `missing`/`procedural` to `exists`
   once the generator or packed sheet draws it, and point `source` at the real
   Rust function (or the content file for data-driven art).
5. **Run the generator.** It rejects duplicate ids, overlapping slots,
   out-of-capacity indices and any drift from the known sheet usage.
6. **Run the sprite budget tests.** `cargo test pixel_sprites` guards the
   packed-sheet layouts. If an axis changes, update the Rust constants and
   the generator's `expected_used` in the same commit.

Do not hand-edit `atlas_manifest.json`; it will be overwritten.

### Importing external / AI pixel art

Third-party art enters through `tools/import_assets.py`, not by editing this
manifest or an atlas texture. It maps PNGs named after entry ids, validates
exact frame size, alpha, palette, padding and watermark metadata, and writes
accepted images to `assets/ai/<id>.png` plus `assets/ai/imported.json`. The
manifest stays the single source of atlas truth: imported files are overrides
that a renderer may use, with the existing procedural/packed art as fallback.
See `docs/AI_ASSETS.md` for the naming, validation table and loader contract.
Fixtures live in `tools/fixtures/ai_sample/`.

## How the manifest drives art work

- **Sprint planning.** Group by `category`, then rank `missing` and
  `procedural`. The summary block is the burn-down baseline.
- **Budgeting.** `sheets[].free` shows exactly how many cells remain before a
  new texture is needed. The current tight sheets are `fire` (0 free),
  `rockets` (0 free), `emotes` (0 free), `building_variants` (84 free) and
  `remnants` (19 free).
- **Wiring map.** `source` names the Rust function or content file that must
  consume the finished asset, so an artist and a programmer can split a task
  without reading the whole renderer.
- **Consistency.** Shared art is explicit: `alias_of` plus notes cover hats;
  FarmPlot/Barn sharing is called out in the building notes.
- **Review.** A PR that changes art should show a manifest diff only when
  entries, counts or statuses change. A PR that changes the atlas layout
  without a manifest diff is incomplete.

Useful queries:

```bash
# Everything still missing, grouped by category
python -c "import json,collections; d=json.load(open('design/atlas_manifest.json',encoding='utf-8')); print(collections.Counter(e['category'] for e in d['entries'] if e['status']=='missing'))"

# All procedural slots that already have an atlas home
python -c "import json; d=json.load(open('design/atlas_manifest.json',encoding='utf-8')); [print(e['id'], e['sheet'], e['atlas_index']) for e in d['entries'] if e['status']=='procedural']"
```

## Validation rules

`tools/gen_atlas_manifest.py` fails if any of the following is true:

- a required field is missing or has the wrong type
- an id is duplicated
- a category or status is outside the allowed set
- an index plus its frame count exceeds the sheet capacity
- two non-alias entries overlap on the same `(sheet, atlas_index)` cell
- an alias points at a different sheet, index or frame count
- a known sheet's used-cell count differs from its Rust constant
- an expected axis product differs (192 outfits, 1,068 buildings, 2,160
  construction frames, 2,125 ruins, 48 fire frames, and so on)
- total slots fall below 5,000
- the emitted JSON does not round-trip through `json.loads`
