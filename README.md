# Genesis 2D

**A living-world simulation of neural citizens, invented language and emergent civilisation.**

Genesis 2D is a native 2D simulation sandbox written in Rust with `egui`/`eframe`. It is not a
scripted strategy campaign: a procedural Earth, its wildlife and a population of neural-network
citizens are simulated continuously. Villages form, languages drift, institutions rise and fall,
economies trade, wars break out, and — after a long technological climb — civilisations reach
orbit and settle other worlds.

The project is a research-grade sandbox at version `0.1.0`. Simulation rules and save formats are
still evolving; back up interesting `world.bin` checkpoints before updating.

## Screenshots

Screenshot files are intentionally left as placeholders in this repository. Add PNG captures under
`docs/images/` using the names below; see [`docs/images/README.md`](docs/images/README.md).

| Screen | Placeholder file |
| --- | --- |
| Main menu | `docs/images/main-menu.png` |
| Solar system / orbital view | `docs/images/solar-system.png` |
| Earth surface with villages and citizens | `docs/images/earth-surface.png` |
| Inspector and language panel | `docs/images/inspector-language.png` |
| Off-world colony surface | `docs/images/colony-surface.png` |

## What is simulated

### World and environment

- A deterministic **1280 x 640 tile Earth** with oceans, continents, rivers, elevation, moisture,
  temperature, ore and eleven biomes.
- A **miniature solar system** with real orbital periods and axial seasons. Earth's season factor
  drives temperature, biomass and agriculture.
- **Weather and climate**: seasonal rainfall, soil moisture, drought, floods, wildfires,
  desertification pressure and weather episodes.
- **Hazards and disease**: volcanoes, droughts, blizzards, meteor strikes, pathogen outbreaks and
  injuries. Disasters mutate the terrain and the population.
- **2.5D relief rendering**, day/night shadows and three map overlays (biomes, temperature,
  biomass).
- A **multi-scale world hierarchy** above the home region, with streamed chunks, named landmarks
  and discovery records, plus a **3D-cell underground** of caves, ore veins, mines, supports and
  collapses.
- **Procedural wildlife**: herbivores, pack predators, apex predators, birds and fish with
  foraging, hunting, reproduction and population cycles.

### Minds, language and society

- **Neural citizen brains** with mutable topology, lifetime synaptic plasticity and reward-driven
  learning.
- An **autonomy layer** above the reflex brain: learned goals (survive, learn, family, wealth,
  status, explore), small plans, bounded memories of places/people/events, and emergent
  aspirations.
- **Invented proto-languages**: each citizen associates its own sound sequences with situations
  (food, predators, kin, hazards, technology, sickness). Nearby listeners ground heard sounds
  against their own state, so vocabulary spreads, drifts and can become shared.
- A legacy **16-syllable diplomacy tracker** with word meanings, purity, use counts and a global
  consensus score.
- **Social policies** learned from outcomes, plus trade, gifts, teaching, offers, threats, war
  declarations, peace proposals, wills and other inter-tribe utterances.

### Civilisation, economy and institutions

- Groups of **eight or more humanoids settle organically** into villages with names, colours and
  culture styles.
- **Construction** of multi-tile homes, farms, barns, clinics, academies, workshops, markets, labs
  and launchpads, including construction stages, material delivery, upgrades and enterable
  building interiors.
- An **institutional technology DAG** of 22 nodes across eight eras. Research requires real
  schools, labs, workshops, literacy, materials and industrial capacity — a discovery bit or a UI
  flag cannot complete a node.
- **Physical knowledge**: books are written in a tribe's current sound language, stored on library
  shelves, copied, translated, stolen, burned or lost to decay. When the last copy and living
  memory disappear, knowledge can regress.
- **Agriculture**: persistent fields with crops, growth stages, soil nutrients, moisture, pests,
  rotation history; livestock herds with breeds, feed, disease and products; barns where grain
  spoils.
- **Economy**: items, recipes, inventories, firms, markets, integer-cent money, taxes, trade
  routes and caravans.
- **Infrastructure**: road, water, sewer, power, telecom and sea networks as explicit graphs with
  capacity, condition, maintenance and service coverage.
- **Institutions and politics**: government tiers, elections, approval, laws, courts, police,
  prisons, corruption, inequality, coups, revolutions and emergency rule.
- **Media and espionage**: settlement-owned print, radio, telephone, television and internet stacks
  that propagate stories, plus emergent agents who observe, steal books or copy techniques and may
  be accused.

### War and space

- **Conflict** is emergent: war pressure is computed from resource scarcity, fear, political
  ambition, relative power, trust, treaties and deterrence. Wars bring raids, occupations,
  reparations, refugees, economic damage and famine pressure.
- **Nuclear weapons** are a late-game capability gated by chemistry, rocketry, computing, labs and
  an arms industry. Their use is catastrophic and leaves persistent fallout and nuclear winter.
- **Spaceflight** requires the complete institutional chain: Rocketry, Aerospace and Launch
  Infrastructure research, an operational launchpad, a university, workshops, crews, fuel, food,
  materials and a surveyed landing site. The simulation's space programme then flies missions to
  the Moon, Mars, the gas giants and other landable bodies.
- **Colonies** track population, supplies, equipment, industry, biodomes and terraforming.
  Off-world surfaces are real tile maps with resources, hazards, landing sites and animated
  astronauts.

## Build and run (Windows)

### Prerequisites

- Windows 10 or 11.
- [Rust](https://rustup.rs/) stable using the MSVC toolchain (the default on Windows; check with
  `rustup show`).
- Visual Studio Build Tools with the "Desktop development with C++" workload.
- A GPU/driver capable of OpenGL (the default renderer is `eframe`/`glow`).

### Commands

```powershell
# From the repository root
cargo build --release
cargo run --release
```

The executable is written to `target\release\genesis_sim.exe`. The first build downloads and
compiles dependencies, so it takes noticeably longer than subsequent builds.

For a development build with faster compile times:

```powershell
cargo run
```

To compile the optional wgpu compute backend (CPU remains the default and always works):

```powershell
cargo build --release --features gpu
```

The GPU path is opt-in at the library level (`Simulation::set_gpu_enabled(true)`) and is never
initialised during startup. There is currently no in-game GPU toggle; the simulation uses the
deterministic CPU kernels unless an embedding caller explicitly enables it.

The application also builds on Linux; the CI workflow installs the required Wayland/X11/OpenGL
development packages. macOS is not covered by CI but uses the same `eframe` stack.

## Controls

### Main menu

| Input | Action |
| --- | --- |
| `Enter` | Start a new world with the current seed |
| `C` | Continue the existing `world.bin` checkpoint (when present) |
| `S` | Open/close world settings |
| `Esc` | Close settings |

The settings panel edits the world seed, initial population cap, starting speed and default visual
layers. Settings are stored automatically.

### In game

| Input | Action |
| --- | --- |
| `Space` | Pause / resume the simulation |
| Left-drag | Pan the current view |
| Mouse wheel | Zoom in/out at the cursor |
| Left-click | Inspect a citizen, animal, building, village or map tile |

The top bar provides:

- **PAUSE / RESUME** and **MENU** (saves the world and returns to the menu).
- **SOLAR**, **EARTH** and **SURFACES** view tabs. `SURFACES` lists non-Earth bodies with landable
  surfaces.
- **LAYERS**: biome/temperature/biomass overlay, villages/buildings, speech and vision, 2.5D
  relief, and the day/night cycle.
- **WARP**: `1x`, `10x`, `50x`, `250x`, `1000x`, `5000x`, `25000x`. These are simulation-time
  multipliers; `1x` equals **0.2 simulated days per real second**, and `25000x` equals 5000
  simulated days per real second. The engine automatically reduces effective work under CPU
  pressure, so the selected multiplier remains a target rather than a guarantee.

The left telemetry rail has camera shortcuts (**Smartest Citizen**, **Zoom Village**, **Deep Zoom
Interior**), disaster and spawning sandbox controls, population ceilings, layer toggles, a live LOD
readout, and **New Earth Seed**.

The right **SCIENTIFIC INSPECTOR** is the main reading surface:

| Tab | What it shows |
| --- | --- |
| `CITIZEN` | Selected building, citizen, animal or tile. Citizen dossiers include needs, personality, goals, skills, health, family and biography; building dossiers include construction, stockpiles, rooms and occupants; tile readout includes biome, temperature, ore, elevation, moisture, biomass and 2.5D relief. |
| `LEXICON` | Proto-language size, invented vs. learned sounds, silent lexicons, and the legacy 16-syllable dictionary with meaning, purity and usage. |
| `SOCIETY` | Village list, era, government, policy, leader/approval, taxes and election timer, stocks, technology progress, buildings, agriculture, media, libraries/books, public events, covert networks, diplomacy, war and language statistics. |
| `SPACE` | Launch count, colonies, off-world population, ships in transit and the space chronicle. |
| `EVENTS` | World event and civilisation logs. |

Clicking the map with nothing selected focuses the tile readout. At high zoom the renderer switches
from aggregate settlement markers to individual sprites and finally to building cutaways with rooms
and occupants.

## Saving and save location

Genesis 2D stores user data outside the repository:

| Platform | Directory |
| --- | --- |
| Windows | `%APPDATA%\Genesis2D\` |
| Linux/macOS fallback | `$HOME/.local/share/genesis2d/` |
| Last-resort fallback | the current working directory |

Files:

| File | Contents |
| --- | --- |
| `world.bin` | Full dynamic world checkpoint: time, planet layers, beings, fauna, civilisation, economy, conflict, space, climate, knowledge, autonomy, infrastructure, agriculture and underground state. Static terrain, solar-body definitions and off-world maps are regenerated from the seed. |
| `learning.bin` | Versioned learning checkpoint: citizen brains, social policies, social word maps, private proto-lexicons and last heard/spoken sounds. |
| `settings.ini` | Hand-editable menu settings (seed, population cap, starting speed, layer defaults). |

The learning checkpoint is saved every 60 seconds while playing. The full world is saved when you
press **MENU** and when the application exits normally. **Continue** loads `world.bin` when it
exists; **New World** starts a clean world without inheriting saved brains. Deleting `world.bin`
therefore removes the resumed civilisation, while deleting `learning.bin` clears learned minds on the
next start.

World checkpoints use format `GENWRLD1` version 8 in this tree (a separate save-health
wave raises it to version 9) and remain readable back to version 1. Learning
checkpoints use `GENLRN02` version 3 and remain readable back to version 2. See
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for migration details.

## Content modding

Game content tables live in `assets/data/*.json` and are loaded and validated by `src/sim/defs.rs`.
Some behaviour remains in Rust — most notably the institutional technology DAG and the enum-driven
crop, animal and biome types — as described in the modding guide. The pack contains seven files:
`goods.json`, `recipes.json`, `buildings.json`, `tech.json`, `crops.json`, `animals.json` and
`biomes.json`.

At runtime the loader searches, in order:

1. `$GENESIS_DATA_DIR` / `%GENESIS_DATA_DIR%` — a directory containing all seven files.
2. `assets/data` relative to the current working directory.
3. `assets/data` next to the executable.
4. The copy embedded into the binary at compile time.

A mutable pack found at runtime is used without recompiling; edit the files and restart the game.
If the game falls back to the embedded pack, rebuild once to bake in the changes. A pack is
all-or-nothing: all seven files must be present and valid, or loading fails with a precise error
list.

See [`docs/MODDING.md`](docs/MODDING.md) and [`assets/data/README.md`](assets/data/README.md) for
the schema, validation rules and current limitations.

## Testing

```powershell
# Recommended: long simulation tests run without competing for CPU
cargo test --release -- --test-threads=1

# Content loader and validator tests
cargo test --release defs

# Compile-only check of the binary
cargo check --release

# Golden-hash visual regression for procedural art (no GPU/window needed)
cargo test --release visual_regression -- --test-threads=1
```

Visual changes to pixel art are caught by stored SHA-256 digests in
`tests/golden_art.txt`. See [docs/ART_REGRESSION.md](docs/ART_REGRESSION.md) and
`scripts/art_regression.ps1` (`-Update` refreshes the goldens after an
intentional change).

The suite exercises procedural generation, ecosystem balance, neural learning, language
compositionality, civilisation formation, the technology/prerequisite chain, spaceflight,
save/load round-trips and scenario invariants. Several tests are deliberately long-running
simulation scenarios; single-threaded execution keeps their timing measurements meaningful.

On a memory-constrained machine, the large release test binary can exhaust LLVM. CI raises codegen
units for the test build; the same workaround can be used locally:

```powershell
$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = "16"
cargo test --release --locked -- --test-threads=1
```

Formatting is advisory in CI and currently does not block merges:

```powershell
cargo fmt --all -- --check
```

## CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on pushes and pull requests against
`windows-latest` and `ubuntu-latest`:

- `cargo check --release --locked`
- `cargo test --release --locked -- --test-threads=1` (thin LTO kept, with higher codegen units,
  debug info disabled and two build jobs to keep LLVM within runner memory)
- `cargo fmt --all -- --check` on Linux, marked non-blocking
- Rust dependency caching via `Swatinem/rust-cache`

Tag pushes matching `v*` (and manual runs of the Release workflow) build, test
and package a Windows zip with a SHA-256 checksum. See
[`docs/RELEASE.md`](docs/RELEASE.md) for the release layout and
`scripts/release_package.ps1` for the local equivalent.

## Project structure

```text
src/
  main.rs              application entry point and window setup
  sim/
    mod.rs             Simulation orchestrator and frame pipeline
    solar_system.rs    orbital bodies and seasons
    planet.rs          procedural home world, biomes, overlays
    planetary_map.rs   procedural off-world surfaces
    terrain_25d.rs     2.5D relief shading data
    world_map.rs       multi-scale chunk hierarchy and landmarks
    weather.rs         climate, rainfall, soil, wildfire
    hazards.rs         disasters, pathogens, incidents
    underground.rs     mining regions, caves, supports, collapses
    fauna.rs           wildlife agents and population dynamics
    beings.rs          neural citizens, genomes, health, LOD
    brain.rs           neural network topology and plasticity
    autonomy.rs        goals, plans and bounded memory
    language.rs        legacy syllable lexicon
    proto_language.rs  invented sound sequences and grounding
    social.rs          tribe languages, concepts and speech acts
    cohorts.rs         regional statistical LOD
    civilization.rs    tribes, construction, technology, politics
    agriculture.rs     fields, crops, livestock, barns
    economy.rs         items, firms, markets, money, trade
    infrastructure.rs  road/utility/transport graphs
    knowledge.rs       physical books, libraries, translation
    innovation.rs      experiments and invention
    institutions.rs    regimes, laws, corruption, revolutions
    media.rs           settlement communication stacks
    espionage.rs       agents, theft, accusations
    tech.rs            authoritative 22-node technology DAG
    prerequisites.rs   government/institution/structure gates
    conflict.rs        war pressure, diplomacy, nuclear weapons
    space.rs           launches, colonies, terraforming
    injury.rs          wounds, distress and massacres
    dossier.rs         narrative dossier helpers
    defs.rs            data-driven content pack loader/validator
    persistence.rs     learning checkpoint format
    world_save.rs      versioned full-world checkpoint format
    gpu.rs             optional wgpu batch accelerator
    scenario_checks.rs test-only scenario invariants
  ui/
    mod.rs             application shell, views, inspector tabs
    render_world.rs    world rendering and agent LOD
    inspector_panels.rs citizen/fauna dossier panels
    pixel_sprites.rs   procedural pixel-art atlas
    outfit_variants.rs clothing and appearance variants
    theme.rs           colours, fonts, widget styles
    menu.rs            persistent menu settings
    arabic.rs          Arabic text shaping helper
assets/
  data/                content pack (seven JSON files + schema notes)
  fonts/               bundled fonts and licence texts
docs/
  ARCHITECTURE.md      simulation loop, modules, save versioning
  GAMEPLAY.md          player guide and progression reference
  MODDING.md           content-pack format and limitations
  PERFORMANCE.md       LOD, cohorts and GPU notes
.github/workflows/
  ci.yml               Windows/Linux build and test CI
```

## License and third-party assets

Project source is released under the [MIT License](LICENSE).

The `Silkscreen` and Noto Emoji font files are distributed under the SIL Open Font License; their
original licence texts are in `assets/fonts/OFL-Silkscreen.txt` and
`assets/fonts/OFL-NotoEmoji.txt`. `ArabicUI.ttf` is bundled for Arabic glyph coverage; consult its
source/embedded metadata for redistribution terms. Third-party Rust crates keep their own licences
as published in their crate metadata; versions are pinned by `Cargo.lock`.
