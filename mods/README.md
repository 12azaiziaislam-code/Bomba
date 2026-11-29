# Content packs (mods)

This directory holds **content packs**. A pack is a folder under `mods/` with a
`data/` subdirectory containing any subset of the game's seven JSON content
files:

```text
mods/
  example/
    data/
      goods.json
      recipes.json
      buildings.json
      tech.json       (optional)
      crops.json      (optional)
      animals.json    (optional)
      biomes.json     (optional)
```

The `example` pack is a working reference: it adds two goods (`clay`,
`bricks`), one recipe (`fire_bricks`) and one building (`kiln`). It loads by
default when the game runs from the repository root.

## Loading order

1. The **base pack** is read from `$GENESIS_DATA_DIR`, then `assets/data` in the
   working directory, then `assets/data` next to the executable, and finally the
   copy embedded in the binary.
2. Pack directories under `mods/` (or the directory selected below) are sorted
   by **directory name** (byte order) and appended in that order.

A pack's arrays are appended to the base arrays. Missing files are simply not
contributed; they do **not** replace the base files. There is no per-entry
override and no merge-by-key: the loader is strictly append-only. This keeps
ids deterministic for saves.

## Ids

Ids remain positional:

```text
goods.json:    base entries, then pack A entries, then pack B entries, ...
recipes.json:  same rule
```

Append new entries at the end of each pack file. Never reorder pack files:
inserting or moving an entry changes every later id. Cross references always use
stable string keys, never ids.

## Validation and rejection

Every candidate pack is validated exactly like the embedded pack, against the
base plus all previously accepted packs. A pack is rejected as a whole (and
rolled back) when it:

* contains invalid JSON, an unknown JSON filename in `data/`, or unknown fields;
* redefines an existing key (duplicates are not allowed);
* references a missing good, biome, technology or upgrade target;
* creates a recipe dependency cycle, a technology prerequisite cycle or a
  building upgrade cycle;
* uses an unknown rarity/class/diet, a non-finite number, a bad era or cost, or
  any other rule enforced by `src/sim/defs.rs`;
* is missing its `data/` directory or contains no JSON files.

Rejected packs are listed in the content report with their exact reasons. The
base game and all other accepted packs continue to run; ids contributed by a
rejected pack are never committed. A broken **base** pack is still fatal.

## Selecting packs

Precedence for the mods directory:

1. `--mods <dir>` on the command line,
2. `$GENESIS_MODS_DIR`,
3. `mods/` relative to the working directory.

The report is available through `sim::defs::content_report()` and from the CLI:

```text
genesis_sim --mods my_packs --content-report
```

That prints the base source, every accepted pack with appended entry counts,
final registry sizes, and every rejected pack with its reasons. It also writes
`genesis_content_report.txt` (falling back to the temp directory) and exits
without opening the UI. GUI builds have no console, so check that file.

## Safety

Packs are **data only**: no Rust, no scripts, no dynamic libraries. Loading is
immutable after startup; there is no hot reload. Restart the game after editing
a pack. Validation failures never panic the game for mod packs — only an
invalid base pack does.

## Testing

```text
cargo check --release
cargo test --release defs -- --test-threads=1
```
