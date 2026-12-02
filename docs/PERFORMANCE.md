# Performance and scale

Genesis 2D targets a playable desktop simulation with thousands of active agents and a larger
statistical population of off-camera ones. It does not use an ECS, a separate simulation thread or
a fixed 60 Hz physics contract. The design is a frame-budgeted pipeline with explicit hard caps and
several independent levels of detail.

All numbers below are constants from the current source. They describe the engine's budgets, not a
promise of a particular frame rate on a particular machine.

## The frame budget

The UI calls `Simulation::advance(real_dt)` once per rendered frame. The simulation converts real
time into simulated days:

```text
target_days = min(real_dt, 0.05 s) * time_scale
```

The 0.05 s clamp prevents a long stall (debugger pause, window drag) from turning into a huge
simulation jump. The selected WARP multiplier is applied after the clamp.

The frame is then divided into agent substeps:

```text
sub_steps = ceil(target_days / 0.45).clamp(1, max_substeps)
max_substeps = 14 normally, 6 when cpu_pressure > 0.5
```

Fauna and citizens integrate at most about 0.45 simulated days per substep. Civilisation, conflict
and space run once per frame with the full interval.

### CPU pressure

After each advance the engine measures its own elapsed time:

| Frame cost | Response |
| --- | --- |
| `> 30 ms` | `cpu_pressure += 0.25` (capped at 1.0) |
| `16 .. 30 ms` | `cpu_pressure += 0.08` |
| `< 8 ms` | `cpu_pressure -= 0.04` (floored at 0.0) |

Under pressure (`> 0.5`) the engine also caps `target_days` at `6 * 0.45 = 2.7` simulated days per
frame. The UI still displays the selected multiplier; the effective rate silently falls until the
machine catches up. This is a safety valve, not a content change.

## Level-of-detail systems

Genesis 2D has four separate LOD mechanisms. They are independent and can be tuned separately.

### 1. World chunks

The hierarchy above the home region is streamed:

| Level | Size (world units) |
| --- | --- |
| Planet chunk | 5120 x 2560 |
| Region chunk | 1280 x 640 |
| Settlement chunk | 320 x 160 |
| Local chunk | 80 x 40 |

Only chunks intersecting the camera are materialised. The resident set is hard-capped at
`MAX_ACTIVE_CHUNKS = 64`. Every value is a pure function of `(seed, level, chunk, cell)`, so
evicting and regenerating a chunk produces the same data. The left rail reports resident/available
chunks and an estimated memory figure.

Camera presentation tiers (`ZoomTier`) are based on pixels per world unit:

| Zoom | Tier | Typical content |
| --- | --- | --- |
| `< 0.75` | Planet | Whole home region |
| `0.75 .. 3.0` | Region | Terrain and village clusters |
| `3.0 .. 12.0` | Settlement | Buildings and simplified agents |
| `12.0 .. 48.0` | Person | Full sprites |
| `>= 48.0` | Close-up | Finished exterior shell |

### 2. Agent cognition and population LOD

`BeingsWorld::cognition_focus` is set from the Earth camera while the Earth view is active:

```text
focus = (camera_x, camera_y, (420 / earth_zoom).clamp(45, 900))
```

Orbital and off-world views use a global `(0, 0, 1_000_000)` focus so the home map stays active.

Citizens outside the focus radius can be retired into regional cohorts; citizens entering it are
hydrated back. A retired citizen is still counted by `len()` but is no longer processed by the
per-agent neural loop. The aggregate cohort continues its births, deaths, migration and production.

The same active/dormant partition is used for fauna. Transition and reconciliation work per tick is
capped:

| Budget | Normal | Pressure |
| --- | --- | --- |
| Citizen/fauna cohort transitions | 384 | 96 |
| Citizen/fauna cohort reconciliation | 1,024 | 256 |

A large catch-up therefore cannot stall a single frame; the remainder is deferred.

### 3. Regional cohorts

The surface is divided into **16 x 8 = 128** coarse regions of **80 x 80** tiles.

`CohortSystem` keeps separate layers for:

- citizens,
- herbivores,
- predators,
- other fauna (aquatic/aerial),
- buildings.

Each layer has closed-form per-capita rates, per-region accumulators, a dirty-region priority queue
and a stable round-robin cursor. The number of regions processed per layer per frame is:

| CPU pressure | Regions per layer per frame |
| --- | --- |
| `<= 0.2` | 16 |
| `0.2 .. 0.5` | 8 |
| `> 0.5` | 4 |

A region integrates the full elapsed time when it is eventually visited, so reducing the budget
lowers temporal resolution rather than changing long-run rates. The order is deterministic for a
given schedule.

When an agent is hydrated, its state is reconstructed from the cohort aggregate. When it is
retired, its state is folded back in. The active prefix + dormant suffix invariant prevents
double-counting.

### 4. Rendering LOD

Agent rendering uses three tiers:

| Zoom (px/tile) | Tier | Citizens | Fauna |
| --- | --- | --- | --- |
| `< 2.6` | Aggregate | 0 individuals; settlement markers | 0 individuals |
| `2.6 .. 4.0` | Markers | up to 180 dots | up to 90 dots |
| `>= 4.0` | Sprites | up to 320 sprites | up to 160 sprites |

Subsampling uses a deterministic stride over the depth-sorted visible list, so the same view draws
a stable subset rather than flickering. The currently selected citizen or animal bypasses the cap
so the inspector target is never hidden. Only agents actually on screen count toward the stride;
using the total population would silently drop most visible agents.

Other rendering costs:

- The planet/off-world texture is cached between updates and regenerated at most about every
  **65 ms**, or immediately when the overlay or day/night state changes. It is not rebuilt every
  rendered frame.
- The sprite atlas is generated once and reused.
- 2.5D relief, day/night shadows, speech and vision markers can each be disabled from the layer
  UI. They are visual costs, not simulation costs.
- Buildings and villages use separate rendering passes, so settlements remain visible even when
  individual agents are aggregated away.

## Parallelism

Rayon is used for batchable work:

- citizen decision evaluation (`beings.rs`, `par_iter_mut` over the active set),
- fauna decisions (`fauna.rs`, `into_par_iter`),
- weather field updates (`weather.rs`),
- parts of planet generation (`planet.rs`).

The simulation does not spawn a persistent worker pool of its own; it uses Rayon's global pool.
Single-threaded CI therefore measures a different performance profile from a normal desktop run.

## GPU compute and rendering

The shipped default feature set is `gpu` + `gpu-render`:

```powershell
cargo build --release              # wgpu rendering + GPU compute (default)
cargo build --release --no-default-features   # CPU/OpenGL-only build
```

The UI renders through wgpu (DX12 preferred on Windows) and asks for the high-performance adapter.
Set `GENESIS_RENDERER=glow` to force the OpenGL path at runtime.

The optional compute accelerator is enabled at startup when an adapter opens. The toggle is in the
left rail under **PERFORMANCE > GPU TELEMETRY**. It accelerates one workload only: the batched
nearest-context distance kernel in `src/sim/gpu.rs` used by language grounding.

Design constraints:

- **CPU fallback always works.** Without an adapter, or without the `gpu` feature, the same API
  serves the request from the CPU kernel.
- **Bounded buffers.** One dispatch accepts at most **65,536 queries** and **262,144 entries**.
  Larger batches fall back to the CPU kernel, and small batches stay on the CPU because dispatch
  overhead dominates.
- **Automatic fallback.** No adapter, initialisation failure, oversize batch, execution error or
  timeout returns the CPU result instead of panicking.
- **Parity tested.** The GPU and CPU kernels are compared within `1e-3` absolute tolerance.

What it accelerates is a regular `queries x entries` distance problem, unlike the branchy per-citizen
neural forward pass. Live mind inference, evolution and perception are not routed through this
kernel; their GPU paths are lab/benchmark code (`docs/GPU_100K.md`). Treat the live accelerator as a
language-grounding facility, not a switch that speeds up every tick.

## Measuring performance

In the running application:

- **FPS badge**: smoothed render FPS in the top bar. Green at 45+, amber at 25-44, red below 25.
- **Render FPS / Substeps**: how many substeps the last frame used.
- **Step (Wild / AI)**: last fauna and citizen step time in milliseconds.
- **LOD line**: current zoom tier, resident/available chunks and estimated chunk memory.
- **History charts**: long-run population and biomass trends; useful for spotting a simulation
  that is technically running but demographically collapsing.

To profile a suspected bottleneck:

1. Pause and resume to see whether cost is continuous or triggered by a periodic save.
2. Lower the human and wildlife population ceilings.
3. Disable 2.5D relief, day/night and speech/vision.
4. Switch from `25000x` to `1000x` or lower and compare `Step` times.
5. Check whether the camera is at close-up zoom, where more building and agent detail is drawn.
6. Run the release binary; debug builds are much slower even with `opt-level = 2`.

## Known bounded-work caveats

- **Climate is capped at one simulated day per advance.** At extreme warp the weather and wildfire
  layers lag the calendar. The UI does not hide this; it is a deliberate cost bound.
- **Civilisation, conflict and space are per-frame, not per-substep.** Very high warp advances them
  in large increments; their internal cooldowns still gate decisions.
- **Cohort regions catch up asynchronously.** Off-camera statistics may lag the focused region, but
  they integrate the full elapsed time when visited.
- **The selected WARP value is not a guarantee.** CPU pressure lowers effective simulated days per
  frame.
- **Save size is bounded, not constant.** The world checkpoint uses hard caps for autonomy minds,
  infrastructure, agriculture and underground diffs; a mature world is larger than a young one.
- **GPU acceleration is batch-specific.** It is not a general renderer or neural-network backend.

## Test-time performance contracts

The test suite contains explicit performance bounds, for example:

- a fauna tick with thousands of agents must stay under 50 ms in the release test build;
- a high-speed scenario must complete its frame budget without unbounded growth or extinction.

These are regression guards with generous margins, not benchmarks. CI runs release tests with
`--test-threads=1` so long simulations and timing checks do not compete with each other. Results on
a shared CI runner are expected to be slower and noisier than on a desktop.
