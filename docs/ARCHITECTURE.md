# Architecture

This document describes how Genesis 2D is put together: the frame pipeline, ownership of
simulation state, module boundaries, level-of-detail strategy and the two persistent file formats.
It is based on the 1.0.0 release source. No gameplay rules or save-format bytes changed in 1.0.0;
the current world writer is **v18** and the reader accepts **v1-v18**.

## Runtime shape

Genesis 2D is a single native binary (`genesis_sim`) built with `eframe`/`egui`.

- `src/main.rs` configures a 1480 x 880 viewport, asks hybrid-graphics drivers for the discrete GPU
  through the `NvOptimusEnablement` and `AmdPowerXpressRequestHighPerformance` exports, and starts
  `GenesisApp`.
- `src/ui/mod.rs` owns the application shell. It has two screens: `Menu` and `Playing`. The menu
  edits persistent settings; the playing screen draws the top bar, telemetry rail, inspector and
  the central 2D viewport.
- `src/sim/mod.rs` owns `Simulation`, the single authoritative owner of all simulated state. The
  UI reads snapshots and only mutates view state and explicit sandbox controls.

There is no render thread and no ECS. The UI thread advances the simulation and then draws it in
the same frame.

## Frame pipeline

`GenesisApp::update` does the following each frame:

1. Advance the animation clock and, on the menu, draw the menu and return.
2. Accumulate up to 60 seconds of learning-save timer; when it expires, write `learning.bin`.
3. Toggle pause if `Space` was pressed.
4. Call `Simulation::advance(real_dt)`.
5. Update the Earth or off-world texture when the cache is stale.
6. Point the cognition focus at the camera so off-screen agents can be parked.
7. Draw panels and the viewport, then request another repaint.

`Simulation::advance` is the authoritative simulation order:

```text
if paused: return 0

target_days = min(real_dt, 0.05 s) * time_scale
if cpu_pressure > 0.5:
    target_days = min(target_days, 6 substeps * 0.45 days)

cohort_budget = 4 / 8 / 16 regions depending on CPU pressure
set being/fauna cohort transition and reconciliation budgets
cohorts.step(planet, elapsed_days, target_days, being_cap, fauna_cap)

solar.step(target_days)
planet.update(target_days, earth_season_factor)
weather.step(planet, target_days, year, season_factor)
hazards.step_with_weather(planet, weather, target_days, year, population)

sub_steps = ceil(target_days / 0.45).clamp(1, 6 or 14)
for each substep:
    fauna.step_lod(planet, dt_day, max_population, cohorts, focus, budget)
    beings.step(planet, fauna, hazards, dt_day, year, day_fraction,
                max_beings, cohorts)
    elapsed_days += dt_day
    total_ticks += 1

civ.step(planet, beings, underground, target_days, year)
conflict.step(planet, civ, beings, hazards, weather, space, target_days, year)
space.step(solar, civ, conflict, target_days, year)
cohorts.sync_buildings(...)
record telemetry every 2 simulated days
measure frame cost and adjust cpu_pressure
```

Important consequences:

- **Fauna and citizens use substeps.** Long frame intervals are split so each agent integration
  step is at most about 0.45 simulated days, capped at 14 substeps normally and 6 under load.
- **Civilisation, conflict and space run once per rendered frame**, using the full targeted
  interval. They are not substep-driven.
- **Weather runs once per advance and internally caps itself at one simulated day per call**
  (`MAX_WEATHER_STEPS_PER_ADVANCE = 1`). At very high warp, climate therefore advances more slowly
  than wall-clock simulated days. This is a deliberate bounded-work trade-off, documented in
  `src/sim/weather.rs`.
- **The selected speed is a target.** When a frame costs more than 30 ms, `cpu_pressure` rises and
  the next frame simulates fewer days. Between 8 and 30 ms it drifts gradually; below 8 ms it
  decays. The UI keeps showing the selected multiplier so the player can see the target.
- **Cohort budgets adapt to load.** The off-camera statistical layer processes fewer regions per
  frame under pressure and catches up when it is visited, preserving long-run rates.

## Ownership and data flow

`Simulation` owns the world and every subsystem:

```text
Simulation
  solar          SolarSystem
  planet         Planet (authoritative high-resolution home region)
  fauna          FaunaWorld
  beings         BeingsWorld (citizens, brains, health, language, autonomy)
  cohorts        CohortSystem    (off-camera statistical population)
  hazards        HazardsSystem
  weather        WeatherSystem
  civ            CivilizationSystem
  conflict       ConflictSystem
  space          SpaceProgram
  world_map      WorldMap
  underground    UndergroundWorld
  history        bounded telemetry ring
  elapsed_days, total_ticks, time_scale, paused,
  max_population, max_beings, cpu_pressure, gpu
```

Subsystem boundaries are intentional:

- `Planet` owns terrain arrays (biome, elevation, moisture, temperature, ore, biomass, rivers,
  roads, occupancy). Climate and civilisation write into it; the renderer only reads it.
- `BeingsWorld` owns its arrays of citizens, brains, genomes, health, social policies, private
  proto-lexicons and the embedded `AutonomySystem`.
- `CivilizationSystem` owns tribes, buildings, caravans, the economy, agriculture, infrastructure,
  institutions, media, espionage, physical knowledge and the technology state of every tribe.
- `ConflictSystem` owns war, treaties, occupations, reparations and nuclear state.
- `SpaceProgram` owns ships, colonies, off-world buildings and surface colonists.
- `CohortSystem` owns coarse regional aggregates for population that is off-camera.
- `WorldMap` and `UndergroundWorld` own their streamed/generated layers.
- The UI owns only view state: camera, selection, inspector tab, overlays and render caches.

Snapshots (`snapshot_by_id`, `body_surface_summary`, `war_pressure_between`, etc.) give the UI stable
read-only views without duplicating simulation authority.

## Module map

| Area | Modules | Responsibility |
| --- | --- | --- |
| Orchestration | `sim/mod.rs` | Owns `Simulation`; defines `advance`, save/load, reset, telemetry and GPU entry points. |
| Astronomy | `sim/solar_system.rs` | Celestial bodies, orbital motion, real periods, seasons and habitability metadata. |
| Home world | `sim/planet.rs` | 1280 x 640 procedural planet, biomes, temperature, moisture, biomass, rivers, roads, occupancy, overlays, rendering buffers. |
| Other worlds | `sim/planetary_map.rs` | 320 x 160 tile surfaces for every landable body, landing sites, resources, hazards, habitability. |
| Relief | `sim/terrain_25d.rs` | Height/relief classification used by the 2.5D renderer and tile inspector. |
| Scale | `sim/world_map.rs` | Planet/region/settlement/local chunk hierarchy, landmarks, discovery records, `ZoomTier`. |
| Climate | `sim/weather.rs` | Seasonal rainfall, soil water, fertility, floods, drought and wildfire. |
| Disasters | `sim/hazards.rs` | Volcanoes, droughts, blizzards, meteors, pathogens, incident logs. |
| Underground | `sim/underground.rs` | Lazy 3D regions, caves, ore, water/gas pockets, mining faces, supports and collapse. |
| Wildlife | `sim/fauna.rs` | Agent-based herbivores/predators/birds/fish, spatial grid, LOD partition. |
| Citizens | `sim/beings.rs` | Neural citizens, genomes, personalities, needs, energy, health, reproduction, death, LOD. |
| Brains | `sim/brain.rs` | Node/connection genes, topology mutation, forward pass, plasticity, legacy discoveries. |
| Autonomy | `sim/autonomy.rs` | Goal hierarchy, bounded plans and memories, aspirations, society observations. |
| Language | `sim/language.rs`, `sim/proto_language.rs`, `sim/social.rs` | Legacy syllable lexicon; invented sounds and context grounding; tribe languages, concepts, speech acts and social policy. |
| LOD demographics | `sim/cohorts.rs` | 16 x 8 regional cohorts, closed-form births/deaths/migration, active/dormant reconciliation. |
| Civilisation | `sim/civilization.rs` | Tribes, settlement formation, building construction, interiors, roles, elections, government, technology state, trade caravans and logs. |
| Agriculture | `sim/agriculture.rs` | Persistent fields, crops, soil, pests, rotation, livestock breeds/herds/products, barns. |
| Economy | `sim/economy.rs` | Item registry, inventories, recipes, firms, markets, integer-cent money, taxes, trade routes. |
| Infrastructure | `sim/infrastructure.rs` | Road/water/sewer/power/telecom/sea graphs, flow solver, condition and maintenance. |
| Knowledge | `sim/knowledge.rs` | Physical books, library shelves, language snapshots, readability, translation, loss. |
| Innovation | `sim/innovation.rs` | Experiments, needs and discovery of new techniques. |
| Institutions | `sim/institutions.rs` | Regimes, laws, courts, police, prisons, corruption, inequality, coups, revolutions. |
| Media | `sim/media.rs` | Settlement communication stacks, stories, trust, censorship and mood. |
| Espionage | `sim/espionage.rs` | Emergent agents, travel, observation, book theft, suspicion and accusations. |
| Technology | `sim/tech.rs` | Authoritative 22-node DAG, eras, research progress and institutional/industry gates. |
| Prerequisites | `sim/prerequisites.rs` | Government tiers, institution gates, structure gates, war and rocket permission. |
| Conflict | `sim/conflict.rs` | War pressure, casus belli, battles, raids, treaties, occupation, reparations, nuclear weapons and fallout. |
| Space | `sim/space.rs` | Travel plans, launch assessment, ships, colonies, supplies, terraforming, off-world structures and colonists. |
| Injury | `sim/injury.rs` | Wounds by body location, distress, treatment and massacre records. |
| Dossiers | `sim/dossier.rs` | Narrative helpers for UI dossiers. |
| Content | `sim/defs.rs` | Loads, validates and caches the seven-file JSON content pack. |
| Persistence | `sim/persistence.rs` | Versioned learning checkpoint (`learning.bin`). |
| Persistence | `sim/world_save.rs` | Versioned full-world checkpoint (`world.bin`). |
| GPU | `sim/gpu.rs` | Optional bounded wgpu nearest-context kernel with CPU fallback. |
| Tests | `sim/scenario_checks.rs` | End-to-end scenario invariants: no space without the chain, extinction, era gating, autonomy, save round-trip. |
| UI shell | `ui/mod.rs` | Screens, viewport, camera, inspector tabs, sandbox controls, telemetry. |
| World rendering | `ui/render_world.rs` | Terrain, buildings, agents, sprites, 2.5D relief and agent LOD. |
| Inspector | `ui/inspector_panels.rs` | Citizen/fauna dossiers and portrait details. |
| Pixel art | `ui/pixel_sprites.rs`, `ui/outfit_variants.rs` | Procedural sprite atlas, building/agent art and clothing variants. |
| Theme | `ui/theme.rs` | Fonts, palette, panel frames, badges, tabs and typography. |
| Menu | `ui/menu.rs` | Persistent `settings.ini` parsing and normalisation. |
| Text | `ui/arabic.rs` | Arabic shaping helper for UI strings. |

## Technology and prerequisite authority

Two technology representations coexist deliberately:

1. **Legacy discovery bits** (`sim/brain.rs`) are a 14-bit individual knowledge mask. They answer
   questions such as "has this citizen heard of fire or writing?" and still drive some personal
   behaviour and old save compatibility.
2. **Institutional technology** (`sim/tech.rs`) is the authority for a tribe's era, research,
   buildings and spaceflight. It is a 22-node DAG stored as a `u64` completion mask plus bounded
   research progress. A node completes only when its prerequisites, era gate, institutions,
   literacy, materials and industrial base are satisfied.

`sim/prerequisites.rs` derives a `CivProfile` from the real tribe every civilisation tick and checks
government/institution/structure gates against it. These gates cannot be satisfied by a UI flag or
a saved counter. `Tribe::launch_ready` and `TechState::permits_launch` require Rocketry, Aerospace,
Launch Infrastructure, an operational launchpad, a university and at least two workshops.

Content-pack `tech.json` supplies names and legacy prerequisite masks for the discovery bits. New
entries in that file are validated, but they do not extend the institutional DAG; adding a DAG node
requires a `TechId` variant and a `TechNode` entry in `src/sim/tech.rs`.

## Level of detail

Genesis 2D uses several independent LOD systems.

### Camera and world chunks

`ZoomTier::from_zoom` maps pixels per world unit to five presentation tiers:

| Zoom (px per tile) | Tier | Presentation |
| --- | --- | --- |
| `< 0.75` | Planet | Whole home region; aggregate settlement markers |
| `0.75 .. 3.0` | Region | Regional terrain and villages |
| `3.0 .. 12.0` | Settlement | Buildings, simplified agents |
| `12.0 .. 48.0` | Person | Full agent sprites |
| `>= 48.0` | Close-up | Finished exterior shell; interior opens in the inspector |

`WorldMap` materialises only chunks intersecting the camera. The resident set is capped at
`MAX_ACTIVE_CHUNKS = 64`; every chunk value is a pure function of `(seed, level, chunk, cell)`, so
streaming order does not change results. The hierarchy is planet chunk (5120 x 2560 world units),
region (1280 x 640), settlement (320 x 160) and local (80 x 40).

### Agents

- **Cognition focus**: while the Earth view is active, `BeingsWorld::cognition_focus` is set to the
  Earth camera position and a radius of `(420 / earth_zoom).clamp(45, 900)` tiles. Agents outside
  the radius are retired into regional cohorts; agents inside are hydrated back. In the orbital and
  off-world views the focus becomes `(0, 0, 1_000_000)`, so the whole home map remains active
  instead of being parked behind an unrelated camera.
- **Rendering**: below 2.6 px/tile no individual agents are drawn; 2.6-4.0 px/tile draws
  deterministically subsampled markers; above 4.0 px/tile draws full sprites. Hard per-frame caps
  are 320 citizens and 160 fauna (90 markers/180 dots in the lower tier). A selected agent bypasses
  the cap so the inspector target is never hidden.
- **Spatial grid**: fauna and citizens use spatial grids for nearby-agent queries rather than
  all-pairs scans.

### Cohorts

- The surface is divided into `16 x 8 = 128` regions of `80 x 80` tiles.
- `CohortSystem` keeps per-region population, births, deaths, migration, energy and production for
  beings, herbivores, predators, other fauna and buildings.
- Each being/fauna array is partitioned into an **active prefix** and a **dormant suffix**. A
  dormant record is still counted by `len()`; only the cohort aggregate simulates it. Hydration
  reads the aggregate back, so a being is never counted twice.
- The region budget per layer is 4, 8 or 16 regions per frame depending on CPU pressure. The
  scheduler uses a dirty-region priority queue and a stable round-robin cursor, so work is bounded
  and regions eventually catch up with full elapsed time.
- Transition and reconciliation budgets (96/384 transitions, 256/1024 reconciliations under
  normal/loaded conditions) prevent a large catch-up from stalling a frame.

### Rendering caches

The Earth/off-world texture is cached between updates and regenerated at most about every 65 ms,
or immediately when the overlay or day/night state changes. Sprite drawing uses a generated atlas,
and the 2.5D relief path is optional from the layer menu.

## Persistence and save versioning

### `world.bin` — full-world checkpoint

- Magic: `GENWRLD1`; current version: **18**; minimum readable version: **1**; end marker `ENDW`.
- Static terrain, solar-body definitions and off-world maps are **not serialised**. They are
  regenerated deterministically from the saved seed, which keeps the file compact and self-contained
  for a running civilisation.
- Dynamic sections: header, history, solar state, planet layers, fauna, beings, civilisation,
  world extensions (economy, institutions and conflict), space, hazards, weather, knowledge,
  autonomy, infrastructure, agriculture and underground state. The exact stream order is versioned.
- Every collection is bounded on read. Corrupt, truncated or future-version files return an
  `io::Error` instead of panicking.

Version history:

| Version | Added state |
| --- | --- |
| 1 | Base world, planet, fauna, beings and civilisation. |
| 2 | Per-being proto-language lexicons and last heard/spoken sounds. |
| 3 | Real multi-tile buildings: footprints, rooms, stockpiles. |
| 4 | Economy accounts, institutions and the conflict/war layer. |
| 5 | Institutional technology DAG per tribe. |
| 6 | Planetary surface maps, generic per-body structures, ship cargo and colony equipment/knowledge. |
| 7 | Climate episodes and the physical library/book knowledge layer. |
| 8 | Per-tile road surface class, autonomy minds, infrastructure graph, agriculture and underground mining. |
| 9 | Per-being health/injuries, bridge/ford crossings, persisted grammar evidence, citizen belief books, kinship, culture, society/classes, formal law, deeper wildlife ecology and colony anchor kinds. |
| 10 | Remnant ledger, aftermath chronicle and active courtship pairs. |
| 11 | Optional deep recurrent (RNN) brain per citizen. |
| 12 | Heritable mutation-rate gene. |
| 13 | Per-colony oxygen/water/food/fuel/parts stocks and surveyed landing quality. |
| 14 | Mint/source auditing, market depth, firm bottlenecks, trade-route risk, war formations/fronts/sieges/peace terms and faith movements. |
| 15 | Lossless packed planet layers (Paeth bit-delta varints, repeated-word RLE and PackBits); v1-v14 raw layers remain readable. |
| 16 | Persisted semantic roles, role order, case markers and listener parse counters. |
| 17 | Per-body multi-stage terraforming state (atmosphere, warming, water, biomass, volatiles). |
| 18 | Ship blueprints, physical hulls, build orders and per-ship design links; combined terraforming + shipyard tail. |

Older files load with the missing systems empty or re-derived: v1-v8 roads come from wear strength,
v1-v9 files have no v10 remnants/aftermath/courtship; v1-v11 files use the neutral mutation rate;
v1-v17 files start with an empty shipyard; v1-v16 files have no terraforming stages. v15 is a
strict superset of v14 for the planet block: the packed rows reconstruct the original `f32` bits and
`u8` values exactly.

Loading is migration-aware rather than a raw struct copy:

1. Read the seed from the checkpoint.
2. Build a fresh world from that seed (`Simulation::new_fresh`), regenerating static layers.
3. Stream the saved dynamic sections into the fresh world.
4. Rebuild derived state: building occupancy, health arrays, innovation sync, LOD layout,
   government tiers from saved government types and the authoritative era from real technology and
   operational institutions.
5. Old roads are re-derivable from wear strength; missing extensions start empty; old saves
   re-derive technology conservatively.

When changing the format, bump `WORLD_VERSION`, keep the previous minimum readable version where
possible, add a new version-gated reader branch and make every new collection bounded. Never store
caches as authority: era, occupancy and LOD metadata are examples of state that is rebuilt after
loading.

### `learning.bin` — learning checkpoint

- Magic: `GENLRN02`; current version: **4**; minimum readable version: **2**.
- Stores learned citizen state only: id, age, energy, discoveries, neural topology and weights,
  plasticity, social policy weights, social word maps, proto-lexicon entries, last sound/context and
  the optional recurrent brain export.
- On load, records are applied only to living citizens with matching ids. Missing ids are ignored.
- Version 2 files are readable; their citizens start with empty proto-lexicons.
- `Simulation::new` loads the checkpoint unless compiled as a test or explicitly built with
  `new_fresh`/`load_world`. The UI saves it every 60 seconds, on return to the menu and on exit.

### `settings.ini`

A tiny hand-editable INI in the same user-data directory. It stores the menu seed, population cap,
starting speed and initial layer toggles. The saved seed is updated to the running world's seed when
you return to the menu. Values are clamped on load and save.

## Content pipeline

`sim/defs.rs` embeds all seven JSON files with `include_str!` and optionally loads a mutable
directory at runtime. Lookup order is `GENESIS_DATA_DIR`, `assets/data` in the working directory,
`assets/data` beside the executable, then the embedded copy.

The loader parses with `serde` using `deny_unknown_fields`, validates cross-references, cycles,
ranges and required engine keys, then publishes immutable registries through a `OnceLock`. A broken
pack aborts with a precise error list; there is no silent per-file fallback. See
[`MODDING.md`](MODDING.md) for the schema and limitations.

## Determinism

The simulation is seed-driven. Each subsystem owns a seeded RNG (`StdRng`) and procedural terrain,
surfaces, chunks and caves are pure functions of the seed and coordinates. Tests assert invariants
and bounded outcomes rather than exact trajectories, so floating-point differences between
platforms or compiler versions are not treated as part of the public contract.

## Testing architecture

Tests live beside their modules and in `src/main.rs`/`src/sim/scenario_checks.rs`. They cover:

- orbital motion and seasons;
- planet generation (land/ocean balance, biomass);
- fauna performance and water/land constraints;
- neural forward passes, mutation bounds, reward learning and checkpoint round-trips;
- compositional language learning and social-policy updates;
- high-speed bounded simulation;
- civilisation formation, inventions, elections and trade;
- the full space prerequisite chain and colony creation;
- extinction, era gating, autonomy behaviour and save/load stability.

CI runs the release test binary single-threaded so long-running simulation and timing-sensitive
tests do not compete for CPU.
