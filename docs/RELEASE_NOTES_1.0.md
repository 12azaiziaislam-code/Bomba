# Genesis 2D 1.0.0 release notes

Released 2026-11-30. This is the first stable, versioned release of the project.

## What Genesis 2D is

Genesis 2D is a native 2D simulation sandbox written in Rust with `egui`/`eframe`. You do not
command units or issue build orders. You choose a seed, a population ceiling and a warp speed, and
watch a procedural Earth and its neural-network citizens find their own way from stone tools to
orbit.

The world is simulated continuously: villages form organically, languages drift, institutions rise
and fall, economies trade, wars break out, and civilisations that survive the climb eventually
reach space. The release is a research-grade sandbox, not a scripted campaign, and the documentation
states where a target is not met instead of hiding it.

## Headline systems

### World and environment

- A deterministic **1280 x 640 tile Earth** with oceans, continents, rivers, elevation, moisture,
  temperature, ore and eleven biomes.
- A **miniature solar system** with real orbital periods and axial seasons, plus deterministic
  surface maps for every landable body.
- **Weather and climate**: seasonal rainfall, soil moisture, drought, floods, wildfires and
  desertification pressure.
- **Hazards and disease**: volcanoes, blizzards, meteor strikes, pathogen outbreaks and injuries.
- **Procedural wildlife** with foraging, hunting, reproduction, carrion and population cycles.
- **2.5D relief rendering**, day/night shadows, a strategic planet map with eight toggleable layers,
  a streamed multi-scale chunk hierarchy and a 3D-cell underground of caves, ore and mines.

### Minds, language and society

- **Neural citizen brains** with mutable topology, lifetime synaptic plasticity and reward-driven
  learning. NEAT-style and recurrent (RNN) citizens coexist in the same world.
- An **autonomy layer** with learned goals, small plans, bounded memories of places and people,
  curiosity-driven exploration and emergent aspirations.
- **Invented proto-languages**: citizens associate sound sequences with situations, and nearby
  listeners ground heard sounds against their own state. Vocabulary spreads and drifts.
- **Emergent grammar** (save v16): learned word classes, semantic roles, word order, case markers
  and listener parsing on top of the sound lexicon.
- **Schools, teachers and literacy** gate research and record keeping.
- **Social policies**, trade, gifts, teaching, threats, war declarations and peace proposals.

### Civilisation, economy, politics and war

- Groups of eight or more humanoids **settle organically** into villages with names, colours and
  culture styles.
- **Construction** of multi-tile homes, farms, barns, clinics, academies, workshops, markets, labs
  and launchpads, with construction stages, material delivery, upgrades and enterable interiors.
- An **institutional technology DAG** of 22 nodes across eight eras. Research requires real schools,
  labs, workshops, literacy, materials and industrial capacity.
- **Physical knowledge**: books are written in a tribe's current language, stored on shelves,
  copied, translated, stolen, burned or lost to decay. Knowledge can regress.
- **Agriculture** with fields, crops, soil nutrients, moisture, pests, livestock and spoiling grain.
- **Economy**: items, recipes, inventories, firms, markets, integer-cent money, taxes, trade routes,
  caravans, dynamic prices and firm health.
- **Infrastructure** graphs for roads, water, sewer, power and telecom.
- **Institutions and politics**: government tiers, elections, approval, laws, courts, police,
  prisons, corruption, inequality, coups and revolutions.
- **Culture, faith and media**: emergent beliefs, rites, festivals, artworks, priests, sacred sites
  and settlement-owned print/radio/television/internet stacks.
- **War** with armies, battles, fronts, sieges, occupations, reparations, refugees and famine.
- **Nuclear weapons** as a late-game capability with catastrophic, persistent consequences.

### Space, colonies and terraforming

- **Spaceflight** requires the complete institutional chain: Rocketry, Aerospace and Launch
  Infrastructure research, an operational launchpad, a university, workshops, crews, fuel, food,
  materials and a surveyed landing site.
- **Ship design (save v18)**: classes, modules, mass/delta-v/life-support statistics, blueprints,
  physical hulls, build orders and mission fit. A hull must be built before it can launch.
- **Colonies** track population, supplies, oxygen, water, food, fuel, parts, equipment, industry and
  landing quality.
- **Space events**: hazards, distress, rescue missions and a transient event log.
- **Terraforming (save v17)**: per-body staged atmosphere, warming, water and biomass progress,
  volatile stock and habitability effects.

### Art and UI

- A procedural pixel-art pipeline with nine packed atlas sheets, 5,947 manifest design entries and
  9,971 design slots. Measured design coverage is **99.97%** (9,968 of 9,971 slots).
- Eight inspector tabs (`CITIZEN`, `LEXICON`, `SOCIETY`, `TECH`, `SPACE`, `EVENTS`, `CHRONICLE`,
  `SYSTEMS`), a technology DAG screen, a research lab and a pixel design editor.
- Display and accessibility settings: UI scale, font size, high contrast, colour-blind palettes and
  reduced motion.
- **Procedural audio** synthesised at runtime: seven event cues plus optional wind/bird ambience,
  with volume and mute controls. No music or voice.

## Installing and running

Both packages contain the same executable and data. The game has no external runtime dependency.

### Portable zip

1. Download `Genesis2D-1.0.0-win64.zip` and verify it against the published checksum
   (`Genesis2D-1.0.0-win64.zip.sha256` from CI, or `SHA256SUMS.txt` from
   `scripts/package_windows.ps1`).
2. Extract the whole zip to a writable folder, for example `C:\Games\Genesis2D`.
3. Run `genesis_sim_gpu.exe`. Keep `assets\data` next to the executable so the content pack loads.

No installer, registry entry or administrator permission is used. To remove the portable copy,
delete the extracted folder. Saves live in `%APPDATA%\Genesis2D` and are not deleted with it.

### Installer

Run `Genesis2D-1.0.0-win64-setup.exe`.

- The default installation is per-user and needs **no administrator rights**. It installs to
  `%LOCALAPPDATA%\Programs\Genesis 2D`.
- Setup creates a Start Menu entry and an uninstall entry; a desktop shortcut is optional.
- The installer is unsigned, so Windows SmartScreen may ask for confirmation on first run. Verify
  the SHA-256 first, then choose **More info > Run anyway**.
- The uninstaller removes program files and shortcuts but deliberately leaves
  `%APPDATA%\Genesis2D` so saves survive an uninstall or reinstall.

Full instructions, including unattended installs, troubleshooting and checksum verification, are in
[`INSTALL.md`](INSTALL.md).

### From source

```powershell
cargo build --release
cargo run --release
```

The executable is written to `target\release\genesis_sim_gpu.exe`. Requirements are Windows 10/11,
Rust stable with the MSVC toolchain, Visual Studio Build Tools with the C++ workload, and a
DirectX 12-capable GPU (OpenGL fallback is available with `GENESIS_RENDERER=glow`). Building on
Linux is supported by CI; macOS uses the same `eframe` stack but is not covered by CI.

## Controls

The main menu uses `Enter` (new world), `C` (continue), `L` (save archive), `S` (settings),
`D` (design editor) and `Esc`. In game, `Space` pauses, `F1` opens display/accessibility settings,
left-drag pans, the mouse wheel zooms and left-click inspects. The top bar exposes the view tabs,
`SURFACES`, `LAYERS`, zoom and `WARP` presets.

See [`CONTROLS.md`](CONTROLS.md) for the complete, source-verified reference.

## Save compatibility (v1 to v18)

The full-world format uses magic `GENWRLD1`. The current writer is **version 18** and the reader
accepts **v1 through v18**. Loading is migration-aware: the static world is rebuilt from the saved
seed, then dynamic sections are streamed into it and derived state is rebuilt.

| Version | Main addition |
| --- | --- |
| 1 | Base world, planet, fauna, beings and civilisation. |
| 2 | Per-being proto-language lexicons and last heard/spoken sounds. |
| 3 | Multi-tile buildings: footprints, rooms, stockpiles. |
| 4 | Economy accounts, institutions and the conflict/war layer. |
| 5 | Institutional technology DAG per tribe; prison counts in polities. |
| 6 | Planetary surface maps, per-body structures, ship cargo and colony equipment. |
| 7 | Climate episodes and the physical library/book knowledge layer. |
| 8 | Road surface class, autonomy minds, infrastructure, agriculture and underground mining. |
| 9 | Health/injuries, crossings, grammar evidence, beliefs, kinship, culture, law and ecology. |
| 10 | Remnant ledger, aftermath chronicle and courtship pairs. |
| 11 | Optional deep recurrent (RNN) brain per citizen. |
| 12 | Heritable mutation-rate gene. |
| 13 | Per-colony oxygen/water/food/fuel/parts stocks and landing quality. |
| 14 | Mint auditing, market depth, firm bottlenecks, trade-route risk, war depth and faith. |
| 15 | Lossless packed planet layers (v1-v14 raw layers still readable). |
| 16 | Persisted semantic roles, role order, case markers and listener parse counters. |
| 17 | Per-body multi-stage terraforming state. |
| 18 | Ship blueprints, physical hulls, build orders and per-ship design links. |

Committed tests exercise representative migrations and round-trips (v2, v7-v16, the v15 bit-exact
packed-layer path, and current v18 terraforming/shipyard state). Corrupt, truncated and
future-version files are rejected with an `io::Error` instead of panicking. Version 1 is inside the
accepted reader range but has no dedicated committed test fixture.

Learning checkpoints use magic `GENLRN02`, writer version **4**, minimum readable version **2**.
Downgrading to an older game build may not read a newer checkpoint; back up
`%APPDATA%\Genesis2D` before updating a world you care about.

## Performance expectations

**60 FPS is a target, not a guarantee.** These are the published measured results, not projections:

| Workload | Result |
| --- | --- |
| 2,500 fully active citizens | 14.49 ms median simulation, **48.8 estimated FPS** with a 6 ms draw budget; the 10 ms simulation target is not met. |
| 10,000 total citizens, capped at 1,600 active citizens and 800 active animals | 13.23-13.49 ms across-seed median, **51-52 estimated FPS**; the slowest seed measured 15.5-16.3 ms, which is borderline against a 16 ms frame. |

The 6 ms draw budget used for the FPS estimate is an assumption, not a measured render time. The
10k total-citizen case normally runs around 13.5 ms per simulation step. Lower active-population
ceilings and the built-in LOD tiers are the supported way to raise frame rate. See
[`PERFORMANCE.md`](PERFORMANCE.md), [`PERF_2500.md`](PERF_2500.md) and [`PERF_10K.md`](PERF_10K.md)
for the full methodology and per-seed tables.

## Known limitations

- **Audio is procedural and small.** Seven synthesised cues (UI, build complete, discovery, birth,
  death, war raid, launch) and optional wind/bird ambience are generated at runtime; no music, voice
  or sound files ship. If no output device opens, the game stays silent and continues normally.
  Volume and the ambient toggle are in the menu settings.
- **60 FPS is not guaranteed** at the highest populations. See the measured table above.
- **The 100k GPU numbers are lab-scale.** GPU compute accelerates only the batched language-grounding
  distance kernel. Mind inference, evolution and perception in the live tick stay on the CPU.
- **External design import is procedural/pack-based.** `assets/ai/imported.json` records three
  importer fixtures/overrides; it is not a 5,000-image production import and does not change the
  manifest. The 5,947-entry asset inventory is generated and packed from code.
- **Three design slots have no dedicated art.** The three Stone & Fire hat slots are deliberately
  bare-headed and draw hair instead. Coverage is 99.97%, not 100%.
- **Version 1 saves have no dedicated committed fixture.** They are inside the accepted reader
  range, but migration coverage is strongest from v2 onward.
- **Climate is deliberately capped.** Weather advances at most one simulated day per rendered
  advance, so at extreme warp the climate layer lags the calendar. This is documented bounded work.
- **Release packages are not code-signed.** SmartScreen may warn on first launch; the published
  SHA-256 is the authoritative integrity check.

Recent fixes and the exact contents of each development batch are listed in
[`../CHANGELOG.md`](../CHANGELOG.md). The remaining honest gaps and their evidence are in
[`CURRENT_GAPS.md`](CURRENT_GAPS.md).

## License and credits

Project source is released under the [MIT License](../LICENSE).
Copyright (c) 2026 Genesis 2D contributors.

- `Silkscreen` and `Noto Emoji` are distributed under the SIL Open Font License; licence texts are
  in `assets/fonts/OFL-Silkscreen.txt` and `assets/fonts/OFL-NotoEmoji.txt`.
- `ArabicUI.ttf` is bundled for Arabic glyph coverage; consult its source/embedded metadata for
  redistribution terms.
- Third-party Rust crates keep their own licences as published in their crate metadata; versions
  are pinned by `Cargo.lock`.

Genesis 2D is built with Rust, `eframe`/`egui`, `wgpu`, `glam`, `rand`, `rayon` and `serde`. Thanks
to the maintainers of those projects.
