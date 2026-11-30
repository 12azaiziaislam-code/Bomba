# Game content data

This directory is the content pack. The simulation does not hard-code item,
recipe, building, technology, crop, animal or biome tables any more; it loads
and validates these files through `src/sim/defs.rs`.

| File | Registry | Used by |
| --- | --- | --- |
| `goods.json` | tradeable goods | `ItemRegistry`, markets, recipes |
| `recipes.json` | production recipes | firms, farms, workshops, tests |
| `buildings.json` | building stats | construction, housing, workplaces, upgrades |
| `tech.json` | discoveries and prerequisites | research mask / era progression |
| `crops.json` | crop metadata | validated content (farm integration point) |
| `animals.json` | animal metadata | validated content (fauna integration point) |
| `biomes.json` | biome stats and colours | planet carrying capacity and rendering |

## Adding content without editing Rust

The loader looks for content in this order:

1. `$GENESIS_DATA_DIR` (a directory containing all seven JSON files),
2. `assets/data` relative to the working directory,
3. `assets/data` next to the executable,
4. the copy embedded into the binary at compile time.

So for a running game or an installed copy, edit or replace the JSON files and
restart the game. No recompile is needed when the mutable pack is found. If the
game falls back to the embedded pack, rebuild once (`cargo build --release`) to
bake the new data into the executable, still without changing any code.

Content can also be extended without touching this base pack: folder packs or
`.zip` packs under `mods/` append validated entries in deterministic dependency
and id order. Each pack has a `mod.json` manifest plus `data/*.json`. See
[`../../mods/README.md`](../../mods/README.md) for the manifest, enable/disable
settings, validation, `--mods`/`GENESIS_MODS_DIR` selection and the content
report.

A content pack is all-or-nothing: all seven files must be present and valid.

## Rules

* **Ids are positional.** An entry's id is its zero-based index in its file.
  Append new entries at the end. Inserting or reordering changes every later id
  and can invalidate saves. All existing engine keys must remain present:
  `REQUIRED_GOODS`, `REQUIRED_RECIPES`, `REQUIRED_BUILDINGS`, `REQUIRED_TECH`
  in `src/sim/defs.rs`.
* **Keys are stable strings.** Cross references use keys, never ids. Keys must
  be unique and non-empty.
* **Biomes are ordered** exactly like the `Biome` enum in `sim/planet.rs`
  (`deep_ocean`, `shallow_water`, `beach`, `desert`, `savanna`, `grassland`,
  `forest`, `taiga`, `tundra`, `mountain`, `snow_peak`). The first eleven
  entries must stay in that order.
* **Add, do not remove engine entries.** New goods and recipes are usable by
  the generic `ItemRegistry`/`Economy` APIs. New buildings and technologies
  need a matching enum variant in code before they can be placed or researched.
* Rarity must be `common`, `uncommon`, `rare` or `legendary`.
* Good class must be `food`, `raw_material`, `manufactured` or `capital`.
* Animal diet must be `herbivore`, `carnivore`, `omnivore`, `aquatic` or
  `aerial`.
* Prices, costs, build times, footprints, yields and growth times must be
  finite; where required they must be positive. `water_need` and
  `carrying_capacity` are in `0..=1`.

## Validation

Loading rejects the whole pack with a precise error list when it finds:

* invalid or unknown JSON fields, duplicate keys, duplicate inputs or biome
  entries,
* a recipe output/input, building upgrade/tech, technology prerequisite, crop
  good/biome or animal good/biome that does not exist,
* recipe dependency cycles, building upgrade cycles or technology prerequisite
  cycles,
* unknown rarities/classes/diets, negative costs, bad eras, out-of-range
  capacities, or missing required engine entries.

Run the validation and integration tests with:

```text
cargo test --release defs
cargo test --release
```

`defs::content()` panics with the same detailed list if a release build is
started with a broken pack.
