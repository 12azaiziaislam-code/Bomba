# Content packs (mods)

This directory holds **content packs**. A pack adds goods, recipes, building
statistics, technologies, crops, animals or biomes to the validated content
database. Packs are data only: no Rust, no scripts and no dynamic libraries.

Two reference packs are included:

| Pack | What it demonstrates |
| --- | --- |
| `example/` | Clay and bricks, a fire-brick recipe and a kiln building. |
| `glassworks/` | A sand -> glass -> lenses chain and a glassworks building; it also declares an optional dependency on `example`. |

## Pack layouts

A pack is either a folder or a `.zip` file directly under the mods directory.

```text
mods/
  example/
    mod.json
    data/
      goods.json
      recipes.json
      buildings.json
  glassworks.zip          # same files, optionally under one wrapper folder
    glassworks/
      mod.json
      data/
        goods.json
        recipes.json
        buildings.json
```

`data/` may contain any subset of the seven content files:

```text
goods.json  recipes.json  buildings.json  tech.json
crops.json  animals.json  biomes.json
```

Unknown JSON filenames, nested directories inside `data/` and missing `data/`
reject the whole pack. Non-JSON files such as `README.md` or `LICENSE` may sit
beside `mod.json`; they are ignored.

A zip may store entries uncompressed (method 0) or with deflate (method 8).
ZIP64 and encrypted archives are rejected. The loader refuses absolute paths,
drive prefixes, `..` segments, backslashes and duplicate entry names, and caps
the archive at 64 MiB compressed and 128 MiB expanded.

## `mod.json` reference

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
| `id` | yes | Stable pack id, 1-64 characters. Lowercase letters, digits, `-` and `_` only; must start with a letter or digit. `base`, `core`, `game` and `genesis` are reserved. Used by settings and dependency lists. |
| `name` | yes | Human-readable name, 1-80 characters. |
| `version` | yes | Pack version as `MAJOR[.MINOR[.PATCH]]`, numeric components only. |
| `format` | yes | Manifest/data layout version. This build supports **1**. Any other value rejects the pack. |
| `game_version` | no | Minimum game version required, e.g. `0.1.0`. A value newer than the running build rejects the pack. |
| `author` | no | Up to 200 characters. |
| `description` | no | Up to 2000 characters. |
| `dependencies` | no | Pack ids that must be present and enabled. A missing or disabled required dependency rejects the dependent pack. |
| `optional_dependencies` | no | Pack ids used for load ordering when present. Missing or disabled optional dependencies are ignored. |

A pack may not depend on itself, list a dependency twice, or list the same id in
both dependency arrays. `mod.json` uses strict JSON: comments and unknown fields
are rejected.

### Legacy folder packs

For backwards compatibility, a folder or zip without `mod.json` still loads
with a synthesised manifest: the folder/archive name (lowercased) becomes the
id, the version is `0.0.0`, and no dependencies are declared. The content report
marks these packs as `(legacy)`. New packs should always ship `mod.json`.

## Installing and enabling packs

1. Copy the pack folder or `.zip` into `mods/` next to the game (or into the
   directory selected with `--mods`).
2. Packs are enabled by default. To disable one, edit `settings.ini` in the
   Genesis 2D user-data directory (`%APPDATA%/Genesis2D/settings.ini` on
   Windows) and add its id:

   ```ini
   [mods]
   content_packs_enabled = true
   disabled_mods = example,glassworks
   mod_load_order = example,glassworks
   ```

3. Restart the game. Content is loaded once at startup and is immutable
   afterwards; there is no hot reload.

`content_packs_enabled = false` skips the mods directory entirely. `disabled_mods`
and `mod_load_order` are comma-separated pack ids; spaces are trimmed, ids are
lowercased and duplicates are removed. Changing these settings never affects
the base game, and a disabled pack appends no entries.

The mods directory is selected in this order:

1. `--mods <dir>` (or `--mods=<dir>`) on the command line,
2. `$GENESIS_MODS_DIR` / `%GENESIS_MODS_DIR%`,
3. `mods/` relative to the working directory.

## Load order

The order is deterministic and stable across platforms:

1. Required dependencies load before the packs that need them.
2. Optional dependencies that are present and enabled are ordered the same way.
3. Otherwise, ids listed in `mod_load_order` come first, in that order.
4. Remaining packs follow in ascending id order (byte order).

Dependency cycles and unresolved required dependencies reject every affected
pack with a readable reason. Directory iteration order is never used.

## Ids

Ids remain positional: base entries, then pack entries in load order, appended
per file. Append new entries at the end of each pack file. Never reorder pack
files: inserting or moving an entry changes every later id. Cross references
always use stable string keys, never ids.

## Validation and rejection

Every candidate pack is validated as a whole against the base plus all
previously accepted packs. A pack is rejected and rolled back when it:

* has a malformed or incompatible `mod.json`, an invalid/reserved id, a
  duplicate pack id (all packs claiming that id are rejected), an unsupported
  `format`, or a `game_version` newer than this build;
* uses unsafe paths in a zip, an unsupported compression method, an encrypted
  entry or a failed CRC-32 check;
* contains invalid JSON, an unknown JSON filename in `data/`, nested `data/`
  paths, unknown fields, or no content files;
* redefines an existing key (duplicates are not allowed across the base and all
  enabled packs);
* references a missing good, biome, technology or upgrade target;
* creates a recipe dependency cycle, a technology prerequisite cycle or a
  building upgrade cycle;
* uses an unknown rarity/class/diet, a non-finite number, a bad era or cost, or
  any other rule enforced by `src/sim/defs.rs`;
* requires a missing or disabled pack, or participates in a dependency cycle.

A broken base pack is fatal. Rejected mod packs never abort startup: the base
game and all accepted packs continue with unchanged ids.

## Content report

The report lists the base source, every loaded pack with its id/version and
appended entry counts, every disabled pack, every rejected pack with reasons,
and the final registry sizes:

```text
genesis_sim --mods my_packs --content-report
```

The same report is written to `genesis_content_report.txt` (falling back to the
temp directory) before the game exits. GUI builds have no console, so check that
file. The persisted `settings.ini` enable/disable state is applied to this
report as well.

## Versioning

* Bump the pack `version` whenever entries change.
* Keep `format` at `1` for this build. Bump it only for an incompatible manifest
  or data-layout change; older builds will reject newer formats instead of
  loading them with missing behaviour.
* Raise `game_version` when a pack needs content or behaviour introduced by a
  newer game build.
* Do not reuse a retired pack id; saves and settings refer to ids.
* Save compatibility depends on the same pack entries and order being present
  when a world is loaded.

## Testing

```text
cargo test --release mod -- --test-threads=1
cargo test --release defs -- --test-threads=1
cargo check --release
```

The tests cover folder and zip loading, manifest/format/version rejection,
path traversal, duplicate ids, dependency order, disabled packs, base content
unchanged without mods, and an end-to-end check that modded goods, recipes and
building statistics reach the economy.
