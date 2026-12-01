# Current gaps (1.0.0)

This page records what Genesis 2D `1.0.0` does **not** do, with evidence from the release tree.
It replaces the earlier pre-release audit. The project is no longer described as "50/100 agents";
that program numbering belongs to development history, not to this release.

Evidence was collected on 2026-11-30 from branch `wave/final_release` (based on commit `583a533`),
with `CARGO_TARGET_DIR` pointed at a separate build directory.

## Release verification

| Command | Result |
|---|---|
| `cargo check --release` | **PASS.** Finished the release profile in 53.29 s with warnings only (no errors). |
| `cargo test --release release -- --test-threads=1` | **PASS.** 1 passed, 0 failed, 1 ignored (`perf_gate_10k_release` is ignored by design), 1,246 filtered out in the main binary. Other test binaries matched 0 tests. |
| `cargo test --release save_ -- --test-threads=1` | **PASS.** 24 passed, 0 failed, 2 ignored (the v12/v15 benchmarks), 13.10 s in the main binary. Covers save slots, corruption rejection, packed planet layers, and v10-v16 migration paths. |
| `cargo build --release` | **PASS.** Finished in 6 m 26 s. `genesis_sim_gpu.exe` (18,850,304 bytes) contains the `1.0.0` version strings used by the menu/footer. No Windows `VersionInfo` resource is embedded (the crate has no `build.rs`). |
| Executable smoke test | **PASS.** `genesis_sim_gpu.exe --content-report` in a clean directory exited 0 and loaded the embedded pack (goods=5, recipes=5, buildings=12, tech=14, crops=5, animals=7, biomes=11). |
| Relative Markdown link check | **PASS.** 30 Markdown files, 48 relative links, 0 missing. |
| Full single-threaded release suite | **Not run during this documentation pass.** CI and the Release workflow run `cargo test --release --locked -- --test-threads=1`. |
| Art goldens and design-coverage script | **Not re-run during this documentation pass.** The committed report is `docs/DESIGN_COVERAGE.md`. |
| Manual menu/in-game/space smoke test | **Not run during this documentation pass.** The checklist for it is `docs/RELEASE_CHECKLIST.md`. |

A green subset is not a claim that every long-running scenario was re-run on every machine. Run the
full checklist before tagging a build.

## Honest limitations

| Area | State |
|---|---|
| Frame rate | **60 FPS is not guaranteed.** See the measured table below. |
| Audio | **Procedural and small.** Seven runtime-synthesised cues plus optional wind/bird ambience. No music, no voice, no shipped sound files. Silent fallback when no output device opens. |
| External design import | **Packed art plus an on-demand PNG pipeline.** The default atlas is generated from code; `src/bin/export_ai_assets.rs` also renders every manifest id as a category-specific PNG and the importer accepts the whole pack. The ~30 MiB pack is not committed, and the runtime still prefers procedural/packed art. |
| Missing dedicated art | **None.** All 5,954 manifest entries have packed or procedural art; the three Stone & Fire hat slots landed as packed frames. Design coverage is 100.00%. |
| GPU scope | GPU compute accelerates only the batched language-grounding distance kernel. Live-tick mind inference, evolution and perception stay on the CPU. 100k GPU figures are lab/benchmark numbers, not end-to-end tick times. |
| Version 1 saves | Accepted by the reader (`MIN_WORLD_VERSION = 1`) but there is no dedicated committed v1 fixture. Migration coverage is strongest from v2 onward. |
| Save benchmark document | `docs/SAVE_BENCH.md` leads with v15 packing numbers and keeps v12 as a historical baseline. `scripts\save_bench.ps1` still targets the v12 ignored benchmark. Use the v15 command in that document for current measurements. |
| Climate at extreme warp | Weather advances at most one simulated day per rendered advance, so the climate layer lags the calendar at the highest warp speeds. This is deliberate bounded work. |
| Code signing | Release packages are unsigned. Windows SmartScreen may warn on first launch; the published SHA-256 is the integrity check. |
| Platform coverage | Windows is the shipped target. Linux is built and tested in CI. macOS uses the same `eframe` stack but is not covered by CI. |

## Save compatibility

- Full-world format: magic `GENWRLD1`, writer **version 18**, reader accepts **v1-v18**.
  `WORLD_VERSION = 18`, `MIN_WORLD_VERSION = 1` in `src/sim/world_save.rs`.
- Version 18 is the combined terraforming (v17) and shipyard format. A v17 file loads its
  terraforming tail and starts with an empty shipyard.
- Corrupt, truncated and future-version files are rejected with an `io::Error`; they do not panic.
- Learning checkpoints: magic `GENLRN02`, writer version **4**, minimum readable version **2**
  (`src/sim/persistence.rs`).
- Downgrading to an older build may not read a newer checkpoint. Back up `%APPDATA%\Genesis2D`
  before updating a world you care about.

Representative migration and round-trip tests cover v2, v7-v16, the v15 bit-exact packed-layer
path and current v18 terraforming/shipyard state. There is no dedicated committed v1 fixture.

## Design coverage

Committed report: [`DESIGN_COVERAGE.md`](DESIGN_COVERAGE.md). It is generated from
`design/atlas_manifest.json` by `src/design_coverage.rs`; regenerate with
`scripts/design_coverage.ps1`.

| | Entries | Slots |
|---|---:|---:|
| Manifest | 5,954 | |
| Design slots | | 9,975 |
| Packed art (`exists`) | 5,715 | 9,564 |
| Procedural runtime art | 239 | 411 |
| Missing dedicated art | 0 | 0 |
| **Implemented coverage** | | **100.00%** (threshold 98.00%) |

The three Stone & Fire hat slots now have packed art, so no missing slots remain. External PNG
import is a deterministic bulk pipeline: `src/bin/export_ai_assets.rs` renders every manifest id
and the importer accepts the whole pack on demand; the ~30 MiB pack is not committed.
This is a source-level coverage audit, not a pixel-by-pixel review; it does not prove that every
sprite reads at 8-14 px.

## Performance

Measurements are from the committed benchmark runs on the documented test machine. The 6 ms draw
budget used for the FPS estimate is an assumption, not a measured render time.

| Workload | Result |
|---|---|
| 2,500 fully active citizens | 14.49 ms median simulation, **48.8 estimated FPS** with a 6 ms draw budget; the 10 ms simulation target is not met. |
| 10,000 total citizens, capped at 1,600 active citizens and 800 active animals | 13.23-13.49 ms across-seed median, **51-52 estimated FPS**. The slowest seed measured 15.5-16.3 ms, borderline against a 16 ms frame. |

Lower population ceilings, the four LOD systems and the WARP presets are the supported ways to
trade simulation depth for frame rate. The live FPS badge, substeps and LOD line are the in-game
telemetry. See [`PERFORMANCE.md`](PERFORMANCE.md), [`PERF_2500.md`](PERF_2500.md) and
[`PERF_10K.md`](PERF_10K.md).

## Corrections to earlier notes

- Save format is **v18**, not v12.
- Design coverage is **100.00%** with 3 missing slots, not 98.47% with 96 missing slots.
- The installer and Windows packaging scripts are present (`installer\genesis2d.iss`,
  `scripts\package_windows.ps1`); the earlier "no installer in this tree" note was stale.
- Audio is implemented and enabled by default. The honest audio gap is scope (synthesised cues and
  ambience only), not absence.
- Live cumulative culture and live signaling are wired into `src/sim/beings.rs` through
  `src/sim/live_culture.rs` and `src/sim/live_signal.rs`, so the earlier "citizens never call the
  lab mechanisms" note no longer applies to those two systems. The standalone lab experiments and
  their benchmark figures remain separate from the live tick.