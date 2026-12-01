# Genesis 2D

**A living-world simulation of neural citizens, invented language and emergent civilisation.**

[![Version](https://img.shields.io/badge/version-1.0.0-blue)](CHANGELOG.md)
[![Save format](https://img.shields.io/badge/save%20format-v18-informational)](docs/RELEASE_NOTES_1.0.md#save-compatibility-v1-to-v18)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-lightgrey)](docs/INSTALL.md)
[![CI](https://github.com/12azaiziaislam-code/Bomba/actions/workflows/ci.yml/badge.svg)](https://github.com/12azaiziaislam-code/Bomba/actions/workflows/ci.yml)

Genesis 2D is a native 2D simulation sandbox written in Rust with `egui`/`eframe`. It is not a
scripted strategy campaign: a procedural Earth, its wildlife and a population of neural-network
citizens are simulated continuously. Villages form, languages drift, institutions rise and fall,
economies trade, wars break out, and, after a long technological climb, civilisations reach orbit
and settle other worlds.

The project is at version `1.0.0`, its first stable release. Save formats are versioned (the current
world writer is v18 and reads v1-v18); back up interesting `world.bin` checkpoints before updating.
This README describes the release tree and prefers measured numbers over promises. Where a target is
not met, it says so.

**Start here:** [1.0 release notes](docs/RELEASE_NOTES_1.0.md) for what shipped and how to run it,
[install guide](docs/INSTALL.md) for the portable zip and installer, and
[CHANGELOG.md](CHANGELOG.md) for the changes in this release.

## Screenshots

No screenshot PNGs are committed to this repository yet. The recommended capture list and naming
scheme live in [`docs/images/README.md`](docs/images/README.md). In short: `main-menu.png`,
`solar-system.png`, `earth-surface.png`, `inspector-language.png` and `colony-surface.png` under
`docs/images/`.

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
- **2.5D relief rendering**, day/night shadows, a continuous terrain tint and a strategic planet
  map with eight toggleable layers.
- A **multi-scale world hierarchy** above the home region, with streamed chunks, named landmarks
  and discovery records, plus a **3D-cell underground** of caves, ore veins, mines, supports and
  collapses.
- **Procedural wildlife**: herbivores, pack predators, apex predators, birds and fish with
  foraging, hunting, reproduction, carrion and population cycles. Wildlife emotes and smooth
  weather-ground response are presentation-only additions.
- **Deterministic off-world surfaces**: 320 x 160 tile maps for every landable body, including
  resources, hazards, landing sites and colony sites.

### Minds, language and society

- **Neural citizen brains** with mutable topology, lifetime synaptic plasticity and reward-driven
  learning. Both NEAT-style and recurrent (RNN) citizens coexist in the same world.
- An **autonomy layer** above the reflex brain: learned goals (survive, learn, family, wealth,
  status, explore), small plans, bounded memories of places/people/events, curiosity-driven
  exploration and emergent aspirations.
- **Invented proto-languages**: each citizen associates its own sound sequences with situations
  (food, predators, kin, hazards, technology, sickness). Nearby listeners ground heard sounds
  against their own state, so vocabulary spreads, drifts and can become shared.
- **Emergent grammar (save v16)**: learned word classes, semantic roles, word order, case markers
  and listener parsing on top of the sound lexicon. The older 16-syllable diplomacy tracker is
  still available as a coarse convergence measure.
- **Schools and literacy**: real teachers, curriculum and literacy drive what a tribe can research
  and record.
- **Social policies** learned from outcomes, plus trade, gifts, teaching, offers, threats, war
  declarations, peace proposals, wills and other inter-tribe utterances.
- **Mind portability and open-ended births**: live citizen minds can be exported/imported for
  cross-world evaluation, and births carry novelty/MAP-Elites pressure.

### Civilisation, economy, politics and war

- Groups of **eight or more humanoids settle organically** into villages with names, colours and
  culture styles (**Timberland**, **Sunstone**, **Verdant**, **Highland**).
- **Construction** of multi-tile homes, farms, barns, clinics, academies, workshops, markets, labs
  and launchpads, including construction stages, material delivery, upgrades and enterable
  building interiors.
- An **institutional technology DAG** of 22 nodes across eight eras. Research requires real
  schools, labs, workshops, literacy, materials and industrial capacity; a discovery bit or a UI
  flag cannot complete a node.
- **Physical knowledge**: books are written in a tribe's current sound language, stored on library
  shelves, copied, translated, stolen, burned or lost to decay. When the last copy and living
  memory disappear, knowledge can regress.
- **Agriculture**: persistent fields with crops, growth stages, soil nutrients, moisture, pests and
  rotation history; livestock herds with breeds, feed, disease and products; barns where grain
  spoils.
- **Economy**: items, recipes, inventories, firms, markets, integer-cent money, taxes, trade
  routes, caravans, dynamic prices and firm health.
- **Infrastructure**: road, water, sewer, power, telecom and sea networks as explicit graphs with
  capacity, condition, maintenance and service coverage.
- **Institutions and politics**: government tiers, elections, approval, laws, courts, police,
  prisons, corruption, inequality, coups, revolutions and emergency rule. Parties, legitimacy and
  policy effects add depth.
- **Culture and faith**: emergent beliefs, rites, festivals, artworks, priests, sacred sites and
  faith movements with real adherents.
- **Media and espionage**: settlement-owned print, radio, telephone, television and internet stacks
  that propagate stories, plus emergent agents who observe, steal books or copy techniques and may
  be accused.
- **War**: war pressure is computed from resource scarcity, fear, political ambition, relative
  power, trust, treaties and deterrence. Wars bring armies, battles, fronts, sieges, occupations,
  reparations, refugees, economic damage and famine pressure.
- **Nuclear weapons** are a late-game capability gated by chemistry, rocketry, computing, labs and
  an arms industry. Their use is catastrophic and leaves persistent fallout and nuclear winter.

### Space, colonies and terraforming

- **Spaceflight** requires the complete institutional chain: Rocketry, Aerospace and Launch
  Infrastructure research, an operational launchpad, a university, workshops, crews, fuel, food,
  materials and a surveyed landing site. Missions can be planned and launched from the **COLONIES**
  panel once those conditions are met.
- **Mission kinds**: Lunar Outpost, Mars Colony, Belt Mining Rig, Orbital Habitat, Surface
  Expedition and Supply Run.
- **Ship design (save v18)**: ship classes, modules, mass/delta-v/life-support statistics,
  blueprints, physical hulls, build orders and mission fit. A hull must be built before it can
  launch.
- **Colonies** track population, supplies, oxygen, water, food, fuel, parts, equipment, industry,
  biodomes and landing quality. Industry is derived from equipment, derated by fuel/parts
  shortages and lost with the population.
- **Space events**: hazards, distress, rescue missions and a transient space-event log.
- **Terraforming (save v17)**: per-body staged atmosphere, warming, water and biomass progress,
  volatile stock and habitability effects. Progress comes only from working colonies, consumes
  real volatiles and fuel power, and is gated by the previous physical stage.

### Art and UI

- A **procedural pixel-art pipeline** with nine packed atlas sheets, 5,954 manifest design entries
  and 9,975 design slots. Current measured design coverage is **100.00%** (9,975 of 9,975 slots).
- **Runtime-synthesized audio** through `cpal`: seven rate-limited UI/simulation cues plus optional
  wind-and-bird ambience, generated from oscillators with no sound files. Settings expose mute,
  master volume and ambience; a missing output device falls back to a silent engine.
- **Eight inspector tabs**: `CITIZEN`, `LEXICON`, `SOCIETY`, `TECH`, `SPACE`, `EVENTS`,
  `CHRONICLE` and `SYSTEMS`.
- **Strategic map** with biomes, rivers/lakes, roads/bridges, settlements, state borders, ore
  deposits, hazards/weather and charted chunks.
- **Technology DAG screen**, in-game **RESEARCH** lab panel, and a pixel **design editor**.
- Display and accessibility settings: UI scale, font size, high contrast, colour-blind palettes
  and reduced motion.
- **Procedural audio**, synthesised at runtime: seven event cues plus optional wind/bird ambience,
  with volume and mute controls. No music or voice.

## Build and run (Windows)

### Prerequisites

- Windows 10 or 11.
- [Rust](https://rustup.rs/) stable using the MSVC toolchain (the default on Windows; check with
  `rustup show`).
- Visual Studio Build Tools with the "Desktop development with C++" workload.
- A GPU/driver capable of DirectX 12 (the default build uses `eframe`/`wgpu`) or OpenGL (the
  runtime glow fallback).

### Commands

```powershell
# From the repository root — one game artifact, no duplicated exe
cargo build --release --bin genesis_sim_gpu
cargo run --release --bin genesis_sim_gpu
```

The executable is written to `target\release\genesis_sim_gpu.exe`. A plain
`cargo build --release` also builds the developer tools (`lab_experiment`, `mind_transfer`,
`export_ai_assets`); run `scripts\clean_release.ps1` to keep only the game executable in the
release folder. The first build downloads and compiles dependencies, including wgpu, so it takes
noticeably longer than subsequent builds.

Release packaging for Windows (portable zip and an optional Inno Setup installer) is documented in
[`docs/INSTALL.md`](docs/INSTALL.md) and automated by `scripts/package_windows.ps1`.

For a development build with faster compile times:

```powershell
cargo run
```

The default feature set is `gpu` + `gpu-render`: the UI renders through wgpu (DX12 preferred on
Windows) and the optional compute accelerator is enabled at startup when an adapter is available.
Useful variants:

```powershell
# Force the OpenGL renderer
$env:GENESIS_RENDERER = "glow"
cargo run --release

# Build without wgpu rendering or GPU compute (CPU/OpenGL only)
cargo build --release --no-default-features
```

The application also builds on Linux; the CI workflow installs the required Wayland/X11/OpenGL
development packages. macOS is not covered by CI but uses the same `eframe` stack.

### GPU notes

- GPU compute is an accelerator for one workload only: the batched nearest-context distance kernel
  used by language grounding. It is not a general neural-network or rendering backend.
- The default runtime enables it if an adapter opens; otherwise the game continues on the CPU with
  no simulation change. Adapter detection is bounded and cached, and failures fall back instead of
  panicking.
- The toggle is in the left rail under **PERFORMANCE > GPU TELEMETRY**. The top bar shows a
  `GPU ACTIVE` / `GPU READY` / `CPU FALLBACK` chip.
- Current bounded batch: 65,536 queries and 262,144 entries per dispatch; parity with the CPU
  reference is tested within `1e-3`. Small batches stay on the CPU.
- The lab-scale 100k-agent GPU benchmarks are separate from the live tick. See
  [`docs/GPU.md`](docs/GPU.md) and [`docs/GPU_100K.md`](docs/GPU_100K.md).

### Performance expectations

60 FPS is a target, not a guarantee. The published measurements are:

| Workload | Result |
| --- | --- |
| 2,500 fully active citizens | 14.49 ms median simulation, **48.8 estimated FPS** with a 6 ms draw budget; 10 ms target not met. |
| 10,000 total citizens, capped at 1,600 active citizens and 800 active animals | 13.23-13.49 ms across-seed median, **51-52 estimated FPS**; slowest seed 15.5-16.3 ms, borderline against 16 ms. |

The 6 ms draw budget in those benchmarks is an assumption, not a measured render time. See
[`docs/PERFORMANCE.md`](docs/PERFORMANCE.md), [`docs/PERF_2500.md`](docs/PERF_2500.md) and
[`docs/PERF_10K.md`](docs/PERF_10K.md).

## Controls

### Main menu

| Input | Action |
| --- | --- |
| `Enter` | Start **Free Play**: a fresh world with the current seed (does not load saved brains). |
| `T` | Start the guided **Tutorial** on a fresh world at 1000× speed or the chosen speed, whichever is higher. |
| `C` | Continue the existing checkpoint or learned state (when present). |
| `L` | Open/close the save archive. |
| `S` | Open/close world settings. |
| `D` | Open/close the design editor. |
| `Esc` | Close settings or the save archive. |

### In game

| Input | Action |
| --- | --- |
| `Space` | Pause / resume the simulation. |
| `F1` | Open/close display, accessibility and keybinding settings. |
| Left-drag | Pan the current view. |
| Mouse wheel | Zoom in/out at the cursor. |
| Left-click | Inspect a citizen, building, village, animal or map tile. |

The top bar exposes the view tabs (`SOLAR`, `EARTH`, `COLONIES`, `MAP`, `TECH`, `RESEARCH`), the
`SURFACES` menu, `LAYERS`, zoom buttons and the `WARP` presets. The left rail holds the camera
shortcuts, disaster/spawn sandbox controls, population ceilings, layer toggles and the GPU
telemetry section. The right inspector holds the eight tabs listed above.

See [`docs/CONTROLS.md`](docs/CONTROLS.md) for the complete, source-verified control reference,
including the strategic map, technology tree, space panel and save archive.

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
| `world.bin` | Full dynamic world checkpoint: time, planet layers, beings, fauna, civilisation, economy, conflict, space, climate, knowledge, autonomy, infrastructure, agriculture, underground state, terraforming and shipyard state. Static terrain, solar-body definitions and off-world maps are regenerated from the seed. |
| `learning.bin` | Versioned learning checkpoint: citizen brains, social policies, social word maps, private proto-lexicons and last heard/spoken sounds. |
| `settings.ini` | Hand-editable menu settings (seed, population cap, starting speed, layer defaults, display/accessibility options). |
| `saves\<id>.gsv` | A named full-world save from the save archive. |
| `saves\<id>.meta` | Compact metadata for fast archive listing; it is validated against the `.gsv` size. |

The learning checkpoint is saved every 60 seconds while playing. The full world is saved when you
press **MENU**, when you use the top-bar save/load buttons, and when the application exits
normally. **Continue** loads `world.bin` when it exists; **Free Play** starts a clean world without
inheriting saved brains. **Tutorial** starts the same fresh world with a guided objective card; its
steps are checked against live simulation state and only the final completion flag is written to
`settings.ini`. The save archive (`saves\`) holds named slots that can be created,
overwritten, loaded and deleted independently of the rolling checkpoint.

### Save compatibility (v1 to v18)

The full-world format uses magic `GENWRLD1`. The current writer is **version 18** and the reader
accepts **v1 through v18**. Loading is migration-aware: the static world is rebuilt from the saved
seed, then the dynamic sections are streamed into it and derived state is rebuilt.

| Version | Main addition |
| --- | --- |
| 1 | Base world, planet, fauna, beings and civilisation. |
| 2 | Per-being proto-language lexicons and last heard/spoken sounds. |
| 3 | Multi-tile buildings: footprints, rooms, stockpiles. |
| 4 | Economy accounts, institutions and the conflict/war layer. |
| 5 | Institutional technology DAG per tribe; prison counts in polities. |
| 6 | Planetary surface maps, generic per-body structures, ship cargo and colony equipment/knowledge. |
| 7 | Climate episodes and the physical library/book knowledge layer. |
| 8 | Per-tile road surface class, autonomy minds, infrastructure graph, agriculture and underground mining. |
| 9 | Health/injuries, bridge/ford crossings, persisted grammar evidence, citizen belief books, kinship, culture, society/classes, formal law, deeper wildlife ecology and colony anchor kinds. |
| 10 | Remnant ledger, aftermath chronicle and active courtship pairs. |
| 11 | Optional deep recurrent (RNN) brain per citizen. |
| 12 | Heritable mutation-rate gene. |
| 13 | Per-colony oxygen/water/food/fuel/parts stocks and surveyed landing quality. |
| 14 | Mint auditing, market depth, firm bottlenecks, trade-route risk, war formations/fronts/sieges/peace terms and faith movements. |
| 15 | Lossless packed planet layers (smaller file, faster load; v1-v14 raw layers still readable). |
| 16 | Persisted semantic roles, role order, case markers and listener parse counters. |
| 17 | Per-body multi-stage terraforming state. |
| 18 | Ship blueprints, physical hulls, build orders and per-ship design links; combined terraforming + shipyard format. |

The committed tests exercise representative migrations and round-trips (v2, v7-v16, the v15
bit-exact packed-layer path, and current v18 terraforming/shipyard state). Corrupt,
truncated and future-version files are rejected with an `io::Error` instead of panicking. Version
1 is accepted by the reader range but has no dedicated committed test fixture. See
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/SAVE_BENCH.md`](docs/SAVE_BENCH.md).

Learning checkpoints use magic `GENLRN02`, writer version **4**, minimum readable version **2**.
Version 2 files load with empty proto-lexicons; version 4 adds the recurrent brain state.

## Content modding

Game content tables live in `assets/data/*.json` and are loaded and validated by
`src/sim/defs.rs`. Some behaviour remains in Rust, most notably the institutional technology DAG
and the enum-driven crop, animal and biome types, as described in the modding guide. The pack
contains seven files: `goods.json`, `recipes.json`, `buildings.json`, `tech.json`, `crops.json`,
`animals.json` and `biomes.json`.

At runtime the loader searches, in order:

1. `$GENESIS_DATA_DIR` / `%GENESIS_DATA_DIR%`: a directory containing all seven files.
2. `assets/data` relative to the current working directory.
3. `assets/data` next to the executable.
4. The copy embedded into the binary at compile time.

The CLI also accepts `--mods <dir>` (or `GENESIS_MODS_DIR`) for the mod-pack path, and
`--content-report` prints a validation report without starting the UI. A mutable pack found at
runtime is used without recompiling; edit the files and restart the game. If the game falls back
to the embedded pack, rebuild once to bake in the changes. A pack is all-or-nothing: all seven
files must be present and valid, or loading fails with a precise error list.

See [`docs/MODDING.md`](docs/MODDING.md) and [`assets/data/README.md`](assets/data/README.md) for
the schema, validation rules and current limitations.

## Testing and CI

```powershell
# Recommended: long simulation tests run without competing for CPU
cargo test --release -- --test-threads=1

# Content loader and validator tests
cargo test --release defs

# Save/load migrations and round-trips
cargo test --release save_ -- --test-threads=1

# Compile-only check of the binary
cargo check --release

# Golden-hash visual regression for procedural art (no GPU/window needed)
cargo test --release visual_regression -- --test-threads=1
```

Convenience scripts:

| Script | Purpose |
| --- | --- |
| `scripts\test-fast.ps1` | Fast `testfast` profile test run (use `-Full` for the release profile). |
| `scripts\art_regression.ps1` | Golden-hash art check; `-Update` refreshes goldens after an intentional change. |
| `scripts\design_coverage.ps1` | Regenerates and validates `docs\DESIGN_COVERAGE.md`. |
| `scripts\save_bench.ps1` | Legacy v12 save benchmark (the v15 command is documented in `docs\SAVE_BENCH.md`). |
| `scripts\perf_2500.ps1` | Ignored 2,500-citizen frame benchmark. |
| `scripts\perf_10k.ps1` | Ignored 10,000-total-citizen benchmark. |
| `scripts\test-gpu.ps1` | GPU parity tests; `-Bench` adds the ignored GPU benchmark. |

Visual changes to pixel art are caught by stored SHA-256 digests in `tests/golden_art.txt`. See
[`docs/ART_REGRESSION.md`](docs/ART_REGRESSION.md) and [`docs/DESIGN_COVERAGE.md`](docs/DESIGN_COVERAGE.md).

CI is split across [`.github/workflows/ci.yml`](.github/workflows/ci.yml),
`.github/workflows/fast-ci.yml` and `.github/workflows/gpu-nightly.yml`. The main workflow runs on
`windows-latest` and `ubuntu-latest`: release check, release tests single-threaded, and a
non-blocking formatting check. The fast workflow is CPU-only and also compiles the GPU feature and
benchmarks. The GPU nightly is schedule/manual only and requires a self-hosted `gpu` runner.

## Honest limitations and current gaps

- **60 FPS is not guaranteed.** The published 2,500-active-citizen run is 14.49 ms median
  simulation time (about 48.8 estimated FPS) and the 10k-total run is about 51-52 estimated FPS at
  its across-seed median. See the performance section above.
- **No recorded audio assets.** Sound is synthesized at runtime through `cpal`; there is no
  positional mixer or per-tribe music, and a machine with no output device stays silent. The audio
  unit tests prove the bus and mixer, not what a physical speaker sounds like.
- **External PNG import is real but built on demand.** `assets/ai/imported.json` still records
  three importer fixtures/overrides (`animal/deer`, one hearth and
  `ui/view/solar_system`). Separately, `src/bin/export_ai_assets.rs` deterministically renders
  every manifest id as category-specific PNGs, and the normal importer accepts all of them. The
  generated pack is not committed; run `python tools/build_bulk_assets.py` to build it, or
  `python tools/build_bulk_assets.py --check` to verify `assets/ai/bulk/checksums.json`. The
  optional runtime override loader is still not wired to a built pack, so the default game
  continues to draw its procedural/packed art.
- **GPU compute only accelerates language grounding.** The live tick does not route batched mind
  inference, evolution or perception through the GPU; those are lab/benchmark paths. The 100k GPU
  numbers are not end-to-end simulation tick times.
- **The saved-world benchmark page is partly historical.** `docs/SAVE_BENCH.md` leads with v15
  packing numbers and keeps v12 as a baseline. `scripts\save_bench.ps1` still targets the v12
  ignored benchmark. Use the v15 command in that document for current save measurements.
- **Audio is procedural and small.** All sound is synthesised at runtime: UI, build, discovery,
  birth, death, raid and launch cues plus optional wind/bird ambience. No music, voice or sound
  files are shipped, and the game stays silent when no output device is available. Volume and the
  ambient toggle are in the menu settings.
- **External design import is procedural/pack-based.** The 5,947-entry design inventory is
  generated and packed from code; `assets/ai/imported.json` holds three sample importer
  fixtures/overrides, not a production image import.
- **Climate is deliberately capped.** Weather advances at most one simulated day per rendered
  advance, so at extreme warp the climate layer lags the calendar. This is documented bounded work,
  not hidden.
- **Release packages are not code-signed.** Windows SmartScreen may warn on first launch; verify
  the published SHA-256 before running. See [`docs/INSTALL.md`](docs/INSTALL.md).

The release gate is [`docs/RELEASE_CHECKLIST.md`](docs/RELEASE_CHECKLIST.md); the remaining honest
gaps and their evidence live in [`docs/CURRENT_GAPS.md`](docs/CURRENT_GAPS.md).

For the full gameplay and progression reference, see [`docs/GAMEPLAY.md`](docs/GAMEPLAY.md). The
guided tutorial is documented there under **Starting a world > Guided tutorial**.

Tag pushes matching `v*` (and manual runs of the Release workflow) build, test and package the
`Genesis2D-1.0.0-win64` zip with a SHA-256 checksum; `scripts/package_windows.ps1` also builds the
optional Inno Setup installer (`Genesis2D-1.0.0-win64-setup.exe`) when ISCC is installed. See
[`docs/RELEASE_NOTES_1.0.md`](docs/RELEASE_NOTES_1.0.md) for install and run instructions,
[`docs/RELEASE.md`](docs/RELEASE.md) for the release layout and `scripts/release_package.ps1` for
the local equivalent.

## Project structure

```text
src/
  main.rs              application entry point, renderer selection, content CLI
  sim/
    mod.rs             Simulation orchestrator and frame pipeline
    solar_system.rs    orbital bodies and seasons
    planet.rs          procedural home world, biomes, overlays
    planetary_map.rs   deterministic off-world surfaces
    terrain_25d.rs     2.5D relief shading data
    world_map.rs       multi-scale chunk hierarchy and landmarks
    weather.rs         climate, rainfall, soil, wildfire
    hazards.rs         disasters, pathogens, incidents
    underground.rs     mining regions, caves, supports, collapses
    fauna.rs           wildlife agents and population dynamics
    beings.rs          neural citizens, genomes, health, LOD
    brain.rs           neural network topology and plasticity
    rnn_brain.rs       recurrent brain state and export
    autonomy.rs        goals, plans, memories
    language.rs        grammar, lexicon and parsing
    proto_language.rs  invented sound sequences and grounding
    social.rs          tribe languages, concepts and speech acts
    schools.rs         teachers, curriculum and literacy
    cohorts.rs         regional statistical LOD
    civilization.rs    tribes, construction, technology, politics
    agriculture.rs     fields, crops, livestock, barns
    economy.rs         items, firms, markets, money, trade
    infrastructure.rs  road/utility/transport graphs
    knowledge.rs       physical books, libraries, translation
    institutions.rs    regimes, laws, corruption, revolutions
    media.rs           settlement communication stacks
    espionage.rs       agents, theft, accusations
    culture.rs         beliefs, rites, festivals and art
    faith.rs           emergent faith movements
    tech.rs            authoritative 22-node technology DAG
    conflict.rs        war pressure, diplomacy, nuclear weapons
    space.rs           launches, colonies, terraforming
    ships.rs           ship classes, modules, hulls, build orders
    space_events.rs    hazards, distress and rescue log
    save_slots.rs      named save archive
    world_save.rs      versioned full-world checkpoint
    persistence.rs     learning checkpoint format
  ui/
    mod.rs             application shell, views, inspector tabs
    render_world.rs    world rendering and agent LOD
    left_panel.rs      telemetry rail and sandbox controls
    inspector_panels.rs citizen/fauna dossier panels
    space_panel.rs     space programme, shipyard and colonies
    map_screen.rs      strategic planet map
    tech_tree.rs       institutional technology DAG screen
    pixel_sprites.rs   procedural pixel-art atlas
    settings_panel.rs  accessibility settings and keybindings
    menu.rs            persistent menu settings
assets/
  data/                content pack (seven JSON files + schema notes)
  fonts/               bundled fonts and licence texts
docs/
  CONTROLS.md          complete source-verified control reference
  ARCHITECTURE.md      simulation loop, modules, save versioning
  GAMEPLAY.md          player guide and progression reference
  MODDING.md           content-pack format and limitations
  PERFORMANCE.md       LOD, cohorts and performance notes
  RELEASE_CHECKLIST.md pre-tag verification and packaging steps
CHANGELOG.md           recent batches and measured changes
```

## License and third-party assets

Project source is released under the [MIT License](LICENSE).

The `Silkscreen` and `Noto Emoji` font files are distributed under the SIL Open Font License; their
original licence texts are in `assets/fonts/OFL-Silkscreen.txt` and
`assets/fonts/OFL-NotoEmoji.txt`. `ArabicUI.ttf` is bundled for Arabic glyph coverage; consult its
source/embedded metadata for redistribution terms. Third-party Rust crates keep their own licences
as published in their crate metadata; versions are pinned by `Cargo.lock`.
