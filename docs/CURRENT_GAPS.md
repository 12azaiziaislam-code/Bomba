# Current gaps

Status of the 100-agent program: **50/100 agents (batches 1–10 recorded)**. This is not 100/100.
Batch 11 has not started.

Evidence for this page was collected on 2026-11-30 against HEAD `7ab936a`
(`Normalize report line endings in design coverage test`), with one extra commit
since `9321c24`: `e4f0fda` (construction golden hash). Commands:

| Command | Result |
|---|---|
| `cargo test --release --bin genesis_sim -- --test-threads=1` | **FAIL.** 913 passed, 1 failed, 25 ignored, 617.00 s. The release *test* binary finished compiling in 6 m 03 s. |
| `scripts/art_regression.ps1` | **PASS.** 4 `visual_regression` tests, 0.13 s. Other binaries in the workspace matched the filter name and ran 0 tests. |
| `scripts/design_coverage.ps1` | **PASS.** 8 `design_coverage` tests, 0.06 s. Rewrote nothing that `git diff` could see (line-ending checkout noise was restored). |
| `scripts/save_bench.ps1 -TargetDir <repo>/target` | **PASS.** 38.68 s. Numbers below. `docs/SAVE_BENCH.md` was **not** updated and its older table does not match this run. |
| `cargo build --release` for `target/release/genesis_sim.exe` on `7ab936a` | **Not run this session.** Do not treat an older exe as current. |

The single failure:

```text
sim::scenario_checks::no_rocket_in_a_normal_world_for_fifty_years
src/sim/scenario_checks.rs:556
"no village survived 50 years"
```

Seed `0x5CA7_0050`, `max_beings = 260`, one simulated year per `advance(0.05)` with
`cpu_pressure` forced to 0. The rocket/era assertions below that line were not reached.
Cause not investigated in this pass.

At report time `src/sim/courtship.rs` also has an **uncommitted** edit (toroidal
courtship midpoint, animal celebration anchored on the mother). It is not part of
`7ab936a`. Whether the test binary compiled it is unknown. It is not counted as verified.

`main` is **not green**.

## Verified already present (do not rebuild)

Checked by reading the source and by the suite above (these tests were not the failure):

| Claim | Where | Evidence |
|---|---|---|
| Culture gait, idle settle, work weight-shift | `src/ui/pixel_sprites.rs` `WalkPose`, `src/sim/beings.rs` `settle_gait` / `advance_gait` | `a_stopped_citizen_eases_out_of_a_mid_stride` is in the suite and was not the failing test. Art regression passed after `e4f0fda`. |
| Plan follow is a learned blend | `follow_heading` / `plan_trust`; `autonomy.rs` urgency from goal weight | Same beings test covers the blend helpers. No separate long-run A/B that the weight changes outcomes. |
| Proto-language confidence and resistance to a weak speaker | `src/sim/proto_language.rs` | `meaning_confidence_rises_with_grounded_exposure_and_fades_without_it`, `prestige_bias_spreads_a_successful_speakers_variant` are in the suite. |
| Indoor citizens drawn as layered sprites | `draw_building_interiors` in `src/ui/render_world.rs` | Code path exists. **No test** asserts activity frames. |
| Courtship pose, pregnancy, animal birth flash | `src/sim/courtship.rs`, fauna | `courtship_pose_faces_partner_and_closes_distance` checks facing, approach, and embrace at 60% of the duration. It does **not** assert the kiss/forehead band. `animal_pair_follows_the_herd_and_never_emits_a_delayed_birth` checks the herd follow and the empty-ground animal case. |
| Vivarium RNN in the live world | `src/sim/rnn_brain.rs`, `docs/VIVARIUM_PORT.md` | One seed (42) reported there. Not re-measured this session. |
| Save v12, v10/v11 load, corrupt file | `src/sim/world_save.rs` | Those tests passed in the 913. Fresh bench numbers are below. |

## P0 — stability and honesty

| Item | State | Evidence | Not measured / fake |
|---|---|---|---|
| Full release suite | **Red** | 913 pass / 1 fail / 25 ignored | The 25 ignored tests were not run, except the save bench below. |
| Village survives 50 fast years | **Fail** | Panic quoted above | No profile of *why* tribes hit zero. |
| Art goldens | Pass | `art_regression.ps1` | Does not cover livestock, UI icons, or offworld-only sprites. |
| Design coverage audit | Pass at **100.00%** | `docs/DESIGN_COVERAGE.md`, script re-run | Audit checks generators and slots, not whether a sprite reads at 8–14 px. |
| Save bench this session | Pass, **docs stale** | See table | Not a 2,500-citizen or FPS measurement. |

This session's save bench (warp 200, 120 frames, three round-trips, seeds 1 / 42 / 2026):

| seed | pop | NEAT | RNN | days | save ms min/med/max | load ms min/med/max | size MB |
| ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 823 | 494 | 329 | 345.90 | 84.14 / 89.77 / 102.26 | 282.93 / 287.70 / 290.53 | 38.40 |
| 42 | 1245 | 661 | 584 | 345.90 | 58.91 / 64.42 / 77.60 | 224.14 / 235.80 / 251.69 | 42.95 |
| 2026 | 1232 | 736 | 496 | 345.90 | 61.06 / 64.74 / 79.07 | 226.45 / 241.30 / 246.09 | 42.47 |

`docs/SAVE_BENCH.md` still lists pop 641 / 707 / 815 and sizes 36.77–38.68 MB from an earlier run. Those figures are not this machine's current result.

Advance wall time for those 120 frames was 14.3 s, 10.8 s, and 10.2 s (about **85–119 ms per `advance` call** at populations 823–1245). That is not the P0 target (≤10 ms sim, ≥60 FPS at 2,500–3,000 rendered citizens). No egui frame-time sample was taken.

## Audio audit

The brief for this branch assumed there was no audio backend. That is not true in this tree, and the
audit below records the real state instead of inventing a gap:

| Check | Result |
|---|---|
| Dependency | `cpal = "0.18"` in `Cargo.toml` (Windows WASAPI backend on this target). |
| Backend | `src/audio.rs`: pure `SoundBus`/`AudioWatcher`/`Mixer` plus a `cpal` device layer. Seven one-shot cues (`UiClick`, `BuildComplete`, `Discovery`, `Birth`, `Death`, `WarRaid`, `Launch`) and optional wind/bird ambience are synthesized from oscillators; no sound files are loaded. |
| Wiring | `src/ui/mod.rs` creates `AudioEngine`, resets counters after load, observes simulation counters each frame, and exposes mute/volume/ambience in menu settings. The HUD has a SOUND/MUTED toggle. |
| Failure mode | No output device, a busy endpoint or a driver panic leaves the engine silent (`available() == false`); the game does not block or crash. |
| Tests | `src/audio.rs` unit tests cover mute/volume, cooldown, bounded queues, load-burst suppression, voice stealing, finite/bounded output, retirement and quiet ambience. They do not need a speaker. |
| Honest limits | No recorded/licensed assets, no positional mixer, no per-tribe music, and no measured latency or loudness on a physical device in this audit. The tests prove the DSP and bus, not what a room hears. |

## P0 — the 5,954 designs

From the committed coverage report, re-validated by the script:

| | Entries | Slots |
|---|---:|---:|
| Manifest | 5954 | |
| Design slots | | 9975 |
| Packed `exists` | 5715 | 9564 |
| Procedural | 239 | 411 |
| **Missing** | **0** | **0** |
| Implemented | | **100.00%** (9975/9975), threshold 98% |

Missing breakdown: **none**. The three Stone & Fire hat slots landed as packed frames; the UI, space and livestock categories were already authored before this audit. Stand-ins are no longer counted as missing slots anywhere in the manifest.

| Gap | State |
|---|---|
| Livestock cattle/sheep/goat/pig/chicken, juvenile+adult, 4 walk frames | **Present** in `packed_livestock`: 5 kinds × 2 ages × 4 walk frames (40 cells), not aliased onto wildlife. |
| 65 UI icons | **Runtime-drawn, not a packed atlas.** `icon_atlas::render_icon` draws 65 16×16 glyphs individually. |
| 18 space/colony/mission/body icons | **Runtime-drawn, not a packed atlas.** `space_icons::draw_icon` draws 18 20×20 icons; offworld buildings still reuse Earth frames. |
| 3 stone-age hats | **Present.** `hat/stone_and_fire/{forager,builder,scholar}` now alias packed styles 13/12/14. They are not `None` plus hair. |
| Manifest `atlas_index` | **Aligned.** `humanoid_parts` is 64x16 / 966 used and wildlife 14x4 / 56 used, matching the runtime sheets. 0 stale humanoid and 0 stale wildlife entries. |
| External PNG import | **Deterministic bulk pipeline, built on demand.** The top-level `assets/ai/imported.json` records three sample overrides; separately, `src/bin/export_ai_assets.rs` renders and imports every manifest id with 0 rejects. The pack is not committed; see `docs/AI_ASSETS.md` section 6 and `assets/ai/bulk/checksums.json`. |

## P0 — live learning

`lab_signaling`, `lab_culture`, `lab_tools`, and `cog_core` are compiled in the binary and tested on their own. **`src/sim` does not reference them.** Citizens do not call those labs.

What the live sim does have: NEAT and the Vivarium RNN with eligibility traces, autonomy goal weights, proto-language grounding (GPU nearest-context when the batch is large enough). That is not the lab MI / culture-ratchet / tool-wear loop.

| Metric asked for in-game | State |
|---|---|
| Mutual information per generation or tribe | Computed inside `cog_core` / `lab_signaling` only. Not stored on a live tribe. |
| Signal accuracy | Lab tests only. |
| Culture level | No live counter fed by `lab_culture`. |
| Tool success | No live counter fed by `lab_tools`. |
| Fixed-seed improvement plus a real A/B | **Not run** for those four modules inside `Simulation::advance`. |

GPU mandate in `docs/ROADMAP.md` (batched mind inference, evolution, perception for every live agent) is **not what the live tick does**. `Simulation::set_gpu_enabled` turns on the language-distance kernel in `src/sim/gpu.rs`. `gpu_mind`, `gpu_perception`, and `gpu_evolution` are not called from `src/sim`. No 10k/100k live-game figure was taken this session. Lab-scale numbers, if they exist, were not re-measured here.

## P0 — reproduction and animals

| Item | State |
|---|---|
| Approach, face partner, step inward | Tested at the start of a pair. |
| Embrace | Tested after 60% of `HUMAN_COURTSHIP_DAYS`. |
| Forehead / kiss band (`smoothstep` 0.68–0.88) | Implemented in `pose_for`. **No assertion.** |
| Human marker removed when both ids are gone | **No test.** Animal path has `follow_animals`. |
| Hearts on empty ground | Animal delayed-birth case is tested. Uncommitted courtship diff tries to anchor the animal marker on the mother; unverified. |
| Visible pregnancy, nest, newborn scale/fade | Present in the reproduction commit. Not re-audited frame by frame this session. |
| Pop-in / static hearts | Not measured in a capture. |

## P0 — performance

| Target | State |
|---|---|
| 2,500–3,000 live citizens, RNN + gait + pregnancy + neighbours, ≥60 FPS, p95 ≥55, sim ≤10 ms | **Not measured.** |
| Nearest related number | Save-bench `advance` ≈ 85–119 ms/frame at 823–1245 citizens and warp 200. Different workload. Not a pass. |
| 10k and 100k lab re-measure, GPU/CPU parity | **Not run this session.** |

## P1 — UI and graphics

| Item | State | Source |
|---|---|---|
| 9-slice panel frames | Not applied | `docs/KEEPERRL_NOTES.md` |
| Autotile outer corners for roads/coasts/walls | Roads have connection masks; corner pieces not applied | same |
| In-game 16×16 / 32×32 design editor | Not applied | `docs/LIFEENGINE_NOTES.md` follow-up |
| English-only UI, 1024×768 and 1280×720, disabled/error states, non-colour cues | Not re-checked in a window this session. Theme contrast tests passed inside the 913. | |
| Optional village palette, larger type scale | Not applied | `docs/TINY_VILLAGE_NOTES.md` |

## P1 — space and civilisation

Not re-tested in play this session. Known from code and the coverage report:

- Offworld buildings reuse Earth `building_variant` frames.
- Colony, mission, and body-kind icons are text/vector stand-ins or missing.
- `no_rocket_before_the_full_chain` **passed**. The 50-year scenario that should also prove "no early rocket in a normal world" **failed earlier**, because the village died.
- Colony logistics (oxygen, food, fuel, parts) and political effects on launch were not measured.

## P2 — release

| Item | State |
|---|---|
| Save format v12, load v10/v11, corrupt file | Tests passed. |
| Save size / time documented for *this* tree | Measured above; `SAVE_BENCH.md` is stale. |
| CI, installer, README, operator guide | Not audited this session. |
| Push | Not done. Suite is red. `cargo build --release` was not re-run on `7ab936a`. |

## Batch 11 — not started

Five isolated worktrees, no push from a worker. File ownership is exclusive so the merges do not collide. Live-lab wiring and the 2,500-citizen probe edit `src/sim/beings.rs` / `src/sim/mod.rs`, which the survival fix also has to touch, so they are **not** in this parallel batch.

| # | Task | Files | Acceptance |
|---|---|---|---|
| 1 | Make a normal 50-year world keep a village, without weakening the rocket or era asserts | `src/sim/scenario_checks.rs` only if the assert is wrong; otherwise the survival path in `src/sim/civilization.rs`, `src/sim/beings.rs`, `src/sim/cohorts.rs` | `no_rocket_in_a_normal_world_for_fifty_years` passes. Tribes non-empty, era in Agriculture..=Engineering, no pad and no launch. Full `cargo test --release --bin genesis_sim -- --test-threads=1` is 0 failed. |
| 2 | Make `atlas_index` a real cell on the current sheets | `design/atlas_manifest.json`, `src/design_coverage.rs` | Humanoid grid 64×16, wildlife 14×4, 0 stale humanoid indices, `design_coverage` pass. Missing count stays honest until tasks 3–4 land. No alias of livestock onto deer. |
| 3 | Real livestock sprites, wired into the world draw | New `src/ui/livestock_sprites.rs`, the livestock draw call in `src/ui/render_world.rs` only | 5 species × juvenile/adult × 4 frames. Pairwise distinct, deterministic, non-empty. A herd renders those frames. Not an alias of `Species`. |
| 4 | Real UI, space, and stone-age hat symbols | New `src/ui/ui_icons.rs`, new `src/ui/space_icons.rs`, hat cells in `src/ui/pixel_sprites.rs` | 65 UI + 18 space canvases, unique hashes, fixed size. Three stone-age hats are actual frames, not `None` plus hair. Manifest status is updated only in task 2's file after these exist, or this task does not edit the manifest. |
| 5 | Deterministic courtship stages and empty-ground guards | `src/sim/courtship.rs` and its tests only | Fixed-seed asserts for approach, face, embrace, and kiss bands. A human pair with no living ids leaves no marker. Existing animal empty-ground test stays green. Include or drop the uncommitted wrap edit only with a test. |

Out of this batch on purpose: wiring `lab_signaling` / `lab_culture` / `lab_tools` / `cog_core` into `Simulation::advance`, and the 2,500-citizen FPS probe. They share files with task 1. They stay P0.
