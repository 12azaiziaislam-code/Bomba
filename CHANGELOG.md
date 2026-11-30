# Changelog

Reverse-chronological notes for the recent development batches. Entries describe what is present in
this tree and cite measured values where they exist; they are not a promise of future work.
`1.0.0` is the first stable, versioned release.

## 1.0.0 - first stable release (2026-11-30)

- Version bumped from `0.1.0` to `1.0.0`. No gameplay rules or save-format bytes changed in this
  release; the world writer remains **v18** and the reader accepts **v1-v18**.
- Added [`docs/RELEASE_NOTES_1.0.md`](docs/RELEASE_NOTES_1.0.md): what the game is, headline
  systems, portable-zip and installer instructions, save compatibility, measured performance,
  known limitations, license and credits.
- The packaging scripts read the version from `Cargo.toml` and pass it to Inno Setup; the installer
  fallback is now `1.0.0` and the output name is `Genesis2D-1.0.0-win64-setup.exe`.
- README and the release checklist now describe the 1.0 tree: installer present, save v18,
  99.97% design coverage, and the measured 2,500-citizen and 10k-total performance figures.
- Procedural audio is present and on by default: seven runtime-synthesised cues plus optional
  ambient wind/birds, with volume/mute controls. No sound files are shipped and the game falls
  back to silence when no output device exists.
- [`docs/CURRENT_GAPS.md`](docs/CURRENT_GAPS.md) rewritten for 1.0 with current evidence: 60 FPS
  not guaranteed, procedural/pack-based external import, minimal synthesized-only audio, and three
  intentionally bare hat slots.
- Verification for this release: `cargo check --release`, the release test subset and
  `cargo build --release` all pass; the built executable reports version `1.0.0`.

## Art and audio audit (2026-11-30)

### Stone & Fire headwear

- Added three real packed hat frames at the existing 16 x 22 authoring size:
  a stitched leather brow band for builders, a woven reed/leaf band for foragers and a
  feather/tally band for scholars. Each has a dark outline, transparent atlas margin and a
  silhouette distinct from the hair fallback and from the other two bands.
- `humanoid_hat` now maps every Stone & Fire role to a packed style, so the three
  `hat/stone_and_fire/*` manifest slots are `exists` aliases instead of missing slots.
- Corrected the hat inventory: the manifest now lists all fifteen authored styles and mirrors
  the current `humanoid_hat` era/role mapping. The humanoid sheet grows from 963 to 966 used cells
  (58 spare), and design coverage is 9,975 implemented slots out of 9,975 (100.00%).

### Audio audit

- The tree already has a working audio backend: `cpal = "0.18"` in `Cargo.toml`,
  `src/audio.rs` (procedural synth, bounded sound bus, device layer) and the menu/HUD wiring in
  `src/ui/mod.rs`. There is no missing "audio system" to build.
- Remaining limits are documented honestly: all cues are synthesized (no recorded or licensed
  assets), the game stays silent when no output device opens, and the audio unit tests exercise
  the mixer/bus without a speaker. There is no per-tribe music or positional audio mixer.
## Batch 20 - guided tutorial (2026-11-30)

### Tutorial and free play

- The main menu now offers **Free Play** (`Enter`) and **Tutorial** (`T`). Tutorial launches a fresh
  world at 1000x speed or the configured starting speed, whichever is higher.
- A compact, collapsible English tutorial card shows six ordered objectives, the exact live values
  behind each one, and the next action: inspect a living citizen's needs, read carried food and
  nearby natural water, wait for an operational home, complete a first technology node, wait for an
  operational farm, and keep a village with residents, food and shelter for 10 simulated days.
- Every objective is a predicate over real simulation state (`BeingsWorld` incl. autonomy needs and
  inventory, `Planet` water tiles, `Tribe::operational_buildings`, `TechState`, village population
  and food). Skip and restart never complete an objective, and the tutorial never mutates the
  simulation to fake progress.
- Progress is in memory and re-derived from the live world. Only `tutorial_done = true` is written
  to the existing `settings.ini`; the world save format is unchanged. Restart clears the flag, skip
  leaves it unchanged, and completion is idempotent.
- Top-bar **GUIDE** toggles the card; it can also be collapsed, so the telemetry rail and inspector
  are not permanently covered.
- Headless coverage: constructed-world ordering, unrelated-state rejection (Hearth vs home, planned
  vs operational farm, legacy discovery bits vs completed tech), idempotent completion, restart
  reset, free-play no-op, and a bounded real-world reachability run.

## Batch 18 - space, terraforming and shipyards (2026-11-30)

### Space bodies and landing maps

- Deterministic per-body surfaces and landing maps for every destination except the Sun. The space
  panel previews body class, habitability, gravity, temperature, colony count, resource and hazard
  overlays, and landing-site quality.
- Expanded space programme UI: travel windows, crew and package readouts, arrival risk, explicit
  launch blockers and the space chronicle.
- A map/space visual pass adds coasts, forests, village roofs, planetary rings and planet albedo.

### Space events

- Deep-space hazards, distress and rescue events with damage, cargo/crew loss, rescue cost and a
  bounded event log. The event log is transient session state: older saves load with a clean,
  deterministic event log.

### Terraforming (save v17)

- Per-body multi-stage terraforming state: atmosphere, warming, water, biomass, volatile stock,
  trends and derived habitability/hazard effects.
- Progress comes only from working colonies on a terraformable body, consumes real volatile stock
  and fuel power, and is gated by the previous physical stage.

### Ships and colony industry (save v18)

- Ship classes, modules, mass/delta-v/life-support statistics, blueprints, physical hulls, build
  orders and mission fit. Construction pays the full module cost up front; only a finished hull can
  launch.
- Colony industry is derived from equipment, derated by fuel and parts shortages, and lost when the
  population reaches zero. Mining outposts report ore yield and lifetime extraction.
- Save format v18 combines the terraforming tail (v17) and the shipyard tail. A v17 file has only
  the terraforming tail, so its shipyard starts empty on load.

### Visual and test fixes

- Continuous terrain tint instead of a visible tint grid.
- Smooth weather-ground response (wetness, snow, drought tint and flood puddles) painted before
  actors.
- Wildlife reaction emotes added to the packed sprite path.
- SpaceShip test fixtures now carry design and hull ids.

## Batch 17 - language, schools, curiosity and live minds (2026-11-30)

### Emergent grammar (save v16)

- Learned semantic roles, role order, case markers and listener parse counters on top of the sound
  lexicon.
- Grammar evidence is persisted in save v16. Older saves load with the prior lexicon behavior and
  re-learn roles from live speech.

### Schools, teachers and literacy

- Real teachers, curriculum and literacy in `src/sim/schools.rs`, wired into citizen and
  civilisation ticks.
- Literacy and school capacity now gate research and book use rather than acting as a UI flag.

### Curiosity and emergent goals

- Learning-progress tracking, exploration pressure and curiosity-driven goals in the autonomy
  layer and citizen brain.
- Inspector and left-rail readouts expose the live curiosity state.

### Open-ended births and mind portability

- Live births carry novelty and MAP-Elites pressure through `src/sim/openended.rs`.
- Live citizen minds can be exported, imported and evaluated across worlds through
  `src/live_mind.rs`.
- UI fixes for the far-zoom territory disc and inspector text overflow.

## Batch 16 - scale, GPU benchmarks and save compaction (2026-11-30)

### 10k live-population benchmark

- Added `src/sim/perf_10k.rs` and `scripts/perf_10k.ps1`: a real 10,000-total-citizen world with
  hard caps of 1,600 fully simulated citizens and 800 fully simulated animals; the rest remain in
  regional cohorts.
- Measured across seeds 1, 42 and 2026: **13.23-13.49 ms across-seed median simulation time**,
  **51-52 estimated FPS** at the benchmark's 6 ms draw assumption. The slowest seed measured
  15.5-16.3 ms, so the 16 ms target is borderline rather than guaranteed.
- Deterministic active/dormant partitioning, active-only cognition work and cheaper wake scans were
  added without changing the default unlimited-camera LOD for normal play.

### GPU 100k and 10k batched benchmarks

- `src/gpu_mind.rs`, `src/gpu_evolution.rs`, `src/lab_gpu.rs` and `src/lab_scale.rs` gained bounded
  100k-agent chunking and benchmark coverage.
- On an RTX 3070 Laptop GPU (DX12): 100k-agent mind inference measured 25.72-35.87 ms CPU versus
  11.54-14.38 ms GPU (**2.11-2.58x**); mutation measured 105.25-118.36 ms versus
  53.52-68.96 ms (**1.63-2.12x**) in the lab bridge.
- The 10,000-agent mind-inference case measured 2.53-3.66 ms CPU versus 0.99-2.36 ms GPU
  (**1.48-2.70x**). The GPU loses below roughly 1k-2k agents because upload/dispatch/readback
  dominate. These are lab paths, not live simulation tick times.

### Save format v15

- The v15 checkpoint packs the nine dynamic `f32` planet layers and three `u8` road layers with
  lossless delta/RLE/PackBits encoding. Every planet bit and persisted field round-trips exactly.
- At 2,500 citizens: **35.5% smaller** (50.51 MB to 32.60 MB) and **12.2% faster to load**
  (229.44 ms to 201.36 ms). Save time rose from 71.87 ms to 96.63 ms because the writer tests the
  encodings per layer.
- v1-v14 keep the raw layer layout and load unchanged; v15 reload is byte-identical.

### Stability and memory

- 200-year multi-seed stability run with economy, war and faith.
- 100k lab memory budget and allocation audit.
- Post-merge test and golden-art stabilization.
