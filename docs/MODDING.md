# Modding and content packs

Genesis 2D loads its long-lived game tables from a seven-file JSON content pack. No recompilation
is needed when a mutable pack is present at runtime. On top of the base pack, optional **content
packs (mods)** can add goods, recipes, building statistics, technologies, crops, animals and biomes.

This document describes both layers, the manifest, the validation rules and — importantly — what
JSON can and cannot change in the current build.

The authoritative loader is `src/sim/defs.rs`; pack discovery, manifests, enable/disable state and
zip reading live in `src/sim/mod_pack.rs`. If this document and the code disagree, the code is
authoritative.

## Content-pack mods (folder and zip)

A mod is a folder or `.zip` directly under the mods directory. It contains `mod.json` plus a
`data/` directory with any subset of the seven content files:

```text
mods/
  example/
    mod.json
    data/goods.json
    data/recipes.json
    data/buildings.json
  glassworks.zip                 # optional wrapper folder inside is fine
```

The repository ships two reference packs: `mods/example` (clay, bricks, kiln) and
`mods/glassworks` (sand -> glass -> lenses plus a glassworks building). The second pack declares an
optional dependency on the first to exercise ordering.

### `mod.json`

```json
{
  "id": "glassworks",
  "name": "Glassworks",
  "version": "1.0.0",
  "format": 1,
  "game_version": "0.1.0",
  "author": "Genesis 2D contributors",
  "description": "A sand -> glass -> lenses chain and a glassworks building.",
  "dependencies": [],
  "optional_dependencies": ["example"]
}
```

| Field | Required | Rules |
| --- | --- | --- |
| `id` | yes | Stable 1-64 character id: lowercase letters, digits, `-` and `_`; starts with a letter or digit. `base`, `core`, `game` and `genesis` are reserved. |
| `name` | yes | Display name, 1-80 characters. |
| `version` | yes | `MAJOR[.MINOR[.PATCH]]`, numeric components only. |
| `format` | yes | Must be `1` in this build. Any other value rejects the pack as incompatible. |
| `game_version` | no | Minimum running game version, e.g. `0.1.0`. A newer requirement rejects the pack. |
| `author` | no | Up to 200 characters. |
| `description` | no | Up to 2000 characters. |
| `dependencies` | no | Pack ids that must exist and be enabled. Missing/disabled required dependencies reject the dependent. |
| `optional_dependencies` | no | Present packs are ordered before this pack; missing or disabled ones are ignored. |

`mod.json` is strict JSON: comments, unknown fields, self-dependencies, duplicate entries and an id
listed in both dependency arrays are rejected. Folder and zip packs without `mod.json` still load
as legacy packs (id from the folder/archive name, version `0.0.0`, marked `(legacy)` in the report);
new packs should always include the manifest.

### Installing, enabling and disabling

1. Copy the folder or `.zip` into `mods/` (or the directory chosen with `--mods`).
2. Packs are enabled by default. To disable one, edit `%APPDATA%/Genesis2D/settings.ini`
   (`$HOME/.local/share/genesis2d/settings.ini` on Unix):

   ```ini
   [mods]
   content_packs_enabled = true
   disabled_mods = example,glassworks
   mod_load_order = example,glassworks
   ```

3. Restart the game. Content is loaded once and is immutable afterwards; there is no hot reload.

`disabled_mods` and `mod_load_order` are comma-separated pack ids. `content_packs_enabled = false`
turns off scanning entirely. Disabling a pack removes all entries it would append; the base game
still loads exactly as before.

The mods directory itself is selected in this order: `--mods <dir>` / `--mods=<dir>`,
`$GENESIS_MODS_DIR`, then `mods/` relative to the working directory.

### Deterministic load order

The loader never depends on filesystem iteration order. It sorts by folder/archive name, then
resolves:

1. required dependencies first;
2. optional dependencies that are present and enabled;
3. ids listed in `mod_load_order`, in that order;
4. remaining packs by ascending id.

Dependency cycles and missing required dependencies reject the affected packs with an English
reason. Duplicate pack ids reject **all** packs claiming that id rather than choosing a winner.

### Zip limits and path safety

Zip packs support stored (method 0) and deflate (method 8) entries. ZIP64, encryption, multi-volume
archives and unsupported compression methods are rejected. Entry names must be relative UTF-8 paths
using `/`; absolute paths, drive prefixes, `..`, `.`, empty segments, backslashes and duplicate names
are rejected before data is read. The archive is capped at 64 MiB compressed and 128 MiB expanded,
each data file at 16 MiB and `mod.json` at 64 KiB. CRC-32 is checked for every entry the loader reads.

### Content report

```text
genesis_sim --mods my_packs --content-report
```

prints and writes `genesis_content_report.txt` (falling back to the temp directory). It lists the
base source, loaded packs with id/version and appended counts, disabled packs, rejected packs with
their exact reasons, and final registry sizes. The same persisted enable/disable state used by the
GUI is applied to the report.

## Base pack location and load order

The loader looks for content in this order:

1. `$GENESIS_DATA_DIR` / `%GENESIS_DATA_DIR%` — a directory containing all seven files.
2. `assets/data` relative to the process working directory.
3. `assets/data` next to the executable.
4. The pack embedded in the binary at compile time.

The base pack is all-or-nothing. If a directory is selected, all seven files must be readable and
valid; there is no per-file or per-entry fallback to the embedded copy. If no mutable base pack is
found, the embedded pack is used. Mod packs are separate and may contribute any subset of the seven
files.

### Validating a pack without recompiling

The game validates the selected pack during startup. If loading fails, `defs::content()` reports the
complete error list (file, key and message) and the application panics rather than silently using
different data.

A practical workflow:

```powershell
# Copy the stock pack somewhere writable
Copy-Item -Recurse assets/data "$env:TEMP\genesis-pack"
$env:GENESIS_DATA_DIR = "$env:TEMP\genesis-pack"

# Start the game; a bad pack prints every validation error before the window opens
cargo run --release
```

The loader and validator tests are also useful while editing:

```powershell
cargo test --release defs
```

Note that those tests normally exercise the embedded pack and the repository's `assets/data`
directory. Set `GENESIS_DATA_DIR` when starting the application to force your own pack through the
same runtime path.

### Editing an installed build

Place the seven JSON files in an `assets/data` directory beside `genesis_sim_gpu.exe`, or point
`GENESIS_DATA_DIR` at them, then restart. If the build is using its embedded pack, rebuild once
(`cargo build --release`) to bake the new files into the executable.

## Base pack layout

```text
<data-dir>/
  goods.json
  recipes.json
  buildings.json
  tech.json
  crops.json
  animals.json
  biomes.json
```

All files are UTF-8 JSON arrays. Unknown fields are rejected; there are no JSON comments and no
partial-file overrides. An entry's numeric `id` is its **zero-based position** in the array and is
assigned by the loader, not written in the file.

## Schemas

### `goods.json`

```json
[
  {
    "key": "food",
    "name": "Food",
    "class": "food",
    "base_price": 1.0,
    "perishable": true,
    "rarity": "common"
  }
]
```

| Field | Type | Rules |
| --- | --- | --- |
| `key` | string | Unique, non-empty, stable. Cross-references use keys. |
| `name` | string | Display name. |
| `class` | string | `food`, `raw_material`, `manufactured` or `capital`. |
| `base_price` | number | Finite, `>= 0`. |
| `perishable` | bool | Whether the good spoils. |
| `rarity` | string | `common`, `uncommon`, `rare` or `legendary`. |

Goods and recipes are live economy data: the `ItemRegistry` and `default_recipes()` are built from
this pack, including entries appended by mods. New goods and recipes are usable by the generic
market/production code; there is no separate mod-only list.

Required engine keys: `food`, `wood`, `ore`, `goods`, `tools`.

### `recipes.json`

```json
[
  {
    "key": "craft_goods",
    "name": "Craft goods",
    "output": "goods",
    "output_qty": 3.0,
    "inputs": [
      { "good": "wood", "qty": 2.0 },
      { "good": "ore", "qty": 1.0 }
    ],
    "labor_days": 1.0
  }
]
```

| Field | Type | Rules |
| --- | --- | --- |
| `key` | string | Unique, non-empty. |
| `name` | string | Display name. |
| `output` | string | Must reference an existing good key. |
| `output_qty` | number | Finite, `>= 0`. |
| `inputs` | array | May be empty. Each entry has `good` (existing key) and `qty` (finite, `> 0`). No duplicate input goods in one recipe. |
| `labor_days` | number | Finite, `> 0`. |

Recipe dependency cycles are rejected. Required engine keys: `grow_food`, `cut_wood`, `mine_ore`,
`craft_goods`, `make_tools`.

### `buildings.json`

```json
[
  {
    "key": "hut",
    "name": "Hut",
    "category": "housing",
    "cost": 12.0,
    "build_days": 2.0,
    "footprint": 2.0,
    "home_capacity": 3,
    "workplace_capacity": 0,
    "upgrade_to": "house",
    "upgrade_cost": 10.0,
    "tech": "shelter_craft"
  }
]
```

| Field | Type | Rules |
| --- | --- | --- |
| `key` | string | Unique, non-empty. |
| `name` | string | Display name. |
| `category` | string | Free-form category label. |
| `cost` | number | Finite, `>= 0`. Materials cost. |
| `build_days` | number | Finite, `> 0`. |
| `footprint` | number | Finite, `> 0`; world-tile footprint. |
| `home_capacity` | integer | Defaults to `0`. |
| `workplace_capacity` | integer | Defaults to `0`. |
| `upgrade_to` | string or `null` | Must reference an existing building; cannot self-reference. |
| `upgrade_cost` | number | Required `> 0` when `upgrade_to` is set; must be `0`/absent when it is `null`. |
| `tech` | string or `null` | Must reference an existing tech key. |

Building upgrade cycles are rejected. Required engine keys: `hearth`, `hut`, `house`, `estate`,
`farm_plot`, `clinic`, `academy`, `workshop`, `lab`, `market`, `launchpad`.

For the eleven engine buildings, cost, build time, footprint, home/workplace capacity, upgrade
path and upgrade cost are read from this file at runtime. Adding a twelfth key validates and is
visible in the same `ContentDb`/content report — mod packs use exactly this path — but it does not
create a new placeable building: `BuildingKind` in `src/sim/civilization.rs` is a closed enum with
matching construction, rendering and behaviour. A new placeable kind still needs a Rust variant and
save support.

### `tech.json`

```json
[
  {
    "key": "rocketry",
    "name": "Rocketry",
    "era": 7,
    "prerequisites": ["engineering", "computing", "chemistry"],
    "cost": 64.0
  }
]
```

| Field | Type | Rules |
| --- | --- | --- |
| `key` | string | Unique, non-empty. |
| `name` | string | Display name used for the legacy discovery. |
| `era` | integer | `0..=7`. |
| `prerequisites` | array of strings | Existing tech keys; no duplicates; no cycles. |
| `cost` | number | Finite, `>= 0`. |

Required engine keys: `fire`, `flint_tools`, `shelter_craft`, `agriculture`, `herbalism`, `masonry`,
`smelting`, `writing`, `architecture`, `engineering`, `electricity`, `computing`, `chemistry`,
`rocketry`.

Important limitation: this file describes the **legacy discovery graph** used for names and
prerequisite masks in `sim/brain.rs`. The authoritative institutional technology DAG — costs,
institutions, industrial requirements and the 22 research nodes — is defined in `src/sim/tech.rs`.
Adding a new `tech.json` entry does not add a researchable node, and changing its `cost`/`era` does
not retune the DAG. To add a real technology, add a `TechId` variant and a `TechNode` in
`src/sim/tech.rs`; the content key must still exist for the legacy discovery layer.

### `crops.json`

```json
[
  {
    "key": "wheat",
    "name": "Wheat",
    "biomes": ["grassland", "savanna"],
    "good": "food",
    "rarity": "common",
    "growth_days": 90.0,
    "yield_per_day": 0.55,
    "water_need": 0.45
  }
]
```

| Field | Type | Rules |
| --- | --- | --- |
| `key` | string | Unique, non-empty. |
| `name` | string | Display name. |
| `biomes` | array | At least one existing biome key; no duplicates. |
| `good` | string | Existing good key. |
| `rarity` | string | Standard rarity set. |
| `growth_days` | number | Finite, `> 0`. |
| `yield_per_day` | number | Finite, `> 0`. |
| `water_need` | number | `0..=1`. |

Current limitation: crop entries are validated content and document the intended farm data, but
the live agriculture simulation uses the closed `CropKind` enum and built-in crop behaviour.
Adding a crop here does not create a plantable crop or change growth.

### `animals.json`

```json
[
  {
    "key": "deer",
    "name": "Forest Deer",
    "biomes": ["forest", "taiga", "grassland"],
    "diet": "herbivore",
    "domesticable": false,
    "good": "food",
    "rarity": "common",
    "yield_per_day": 0.0
  }
]
```

| Field | Type | Rules |
| --- | --- | --- |
| `key` | string | Unique, non-empty. |
| `name` | string | Display name. |
| `biomes` | array | At least one existing biome key; no duplicates. |
| `diet` | string | `herbivore`, `carnivore`, `omnivore`, `aquatic` or `aerial`. |
| `domesticable` | bool | Metadata flag. |
| `good` | string or `null` | If set, an existing good key. |
| `rarity` | string | Standard rarity set. |
| `yield_per_day` | number | Finite, `>= 0`. |

Current limitation: the live fauna simulation uses the closed `Species` enum and built-in
behaviour. Adding an animal here does not spawn it or change its ecology.

### `biomes.json`

```json
[
  {
    "key": "deep_ocean",
    "name": "Deep Ocean",
    "carrying_capacity": 0.0,
    "color": [16, 48, 102],
    "water": true
  }
]
```

| Field | Type | Rules |
| --- | --- | --- |
| `key` | string | Unique, non-empty. |
| `name` | string | Non-empty display name. |
| `carrying_capacity` | number | `0..=1`. |
| `color` | array of 3 integers | RGB, each `0..=255`. |
| `water` | bool | Water flag. |

Biomes are **ordered** and must match the `Biome` enum in `src/sim/planet.rs`:

```text
deep_ocean, shallow_water, beach, desert, savanna, grassland,
forest, taiga, tundra, mountain, snow_peak
```

The first eleven entries must stay in exactly that order. At least eleven entries are required.
`carrying_capacity`, `color` and `water` are live for existing biomes; adding a twelfth biome does
not create a new terrain class because the renderer and simulation index by the enum ordinal.

## ID and key rules

- **IDs are positional.** An entry's id is its zero-based index in its own file. Appending new
  entries at the end preserves existing ids. Inserting, deleting or reordering shifts every later
  id and can invalidate saves.
- **Keys are stable strings.** Cross-references use keys, never ids. Keys must be unique within a
  file and non-empty.
- **Required keys must remain present.** The engine has hard-coded dependencies on the required
  goods, recipes, buildings and technology keys listed above, and on the eleven biome keys in
  order.

## Validation rules

Loading rejects the whole pack with a file/key/message error list when it finds:

- invalid JSON or unknown fields (serde uses `deny_unknown_fields`);
- duplicate or empty keys;
- missing required engine keys;
- a missing, reordered or renamed biome in the required eleven (extra biome entries are accepted by
  the validator but are not used by the enum-driven simulation);
- a recipe output/input, building upgrade/tech, technology prerequisite, crop good/biome or animal
  good/biome that does not exist;
- duplicate recipe inputs, biome references or technology prerequisites;
- recipe dependency cycles, building upgrade cycles or technology prerequisite cycles;
- unknown rarity, good class or animal diet;
- non-finite numbers, negative costs, non-positive build/growth/yield values where a positive value
  is required, out-of-range water/capacity values, or an era outside `0..=7`;
- a building with `upgrade_cost` set but no `upgrade_to`, or `upgrade_to` set without a positive
  `upgrade_cost`.

## What JSON cannot do yet

The content pack is deliberately a **tuning and data layer**, not a scripting system.

| Change | Supported without Rust? |
| --- | --- |
| Tune existing good prices, perishability, rarity. | Yes, live. |
| Add goods and production recipes. | Yes, usable by the generic economy. |
| Tune existing building cost, build time, footprint, capacity, upgrade cost. | Yes, live. |
| Add a validated building definition (cost/capacity/tech metadata). | Yes, it appears in the same `ContentDb` and content report. |
| Add a new placeable building with new behaviour/art. | No. Requires `BuildingKind`, construction logic, rendering and save support. |
| Tune legacy discovery names/prerequisite masks. | Yes, for the legacy discovery layer. |
| Add a new institutional technology node. | No. Requires `TechId`/`TechNode` in `src/sim/tech.rs`. |
| Add a crop or animal with new ecology. | No. Runtime uses closed `CropKind`/`Species` enums. |
| Tune existing biome carrying capacity/colour/water flag. | Yes, live (order fixed). |
| Add a new biome ordinal. | No. Requires the `Biome` enum and renderer support. |
| Add names, descriptions, localisation strings. | Partially; most narrative text is in Rust, not in the pack. |
| Add new save fields or change save layout. | No. Requires versioned persistence changes. |

There is no hot reload. Restart the application after editing the pack.

## Save compatibility

Because ids are positional, appending data is safer than inserting. Adding goods or recipes at the
end preserves existing ids; inserting one in the middle shifts every later id and can make a saved
world refer to the wrong item. Back up `world.bin` before experimenting with a reordered pack.

The content pack itself is not embedded in `world.bin`, and neither are mod packs. A save therefore
depends on the same base pack **and the same enabled mod packs in the same order** being available
when it is loaded. Keep `mod.json` ids and entry order stable across versions; do not reuse a retired
id. If required keys disappear, the loader fails before the world is read, which is preferable to
silently substituting different content.

## Design checklist for a content mod

1. Copy all seven files to a new directory.
2. Validate the untouched copy first.
3. Append new entries at the end only.
4. Keep every required engine key and the eleven biomes in order.
5. Use keys for every cross-reference.
6. Keep all numeric values finite and within the stated ranges.
7. Restart and check the startup log for validation errors.
8. Save a disposable test world before loading an old one.
9. If the change needs new behaviour rather than new numbers, stop: that is a Rust change, not a
   content change.
