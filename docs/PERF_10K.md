# 10,000-citizen live-world performance benchmark

Status: measured on `wave/perf_10k_live` (release, Windows desktop CPU, 16
logical cores). A real 10,000-total world now runs at a **13.23-13.49 ms
across-seed median simulation time** with **1,600 fully simulated citizens**
and **800 fully simulated animals**. At the benchmark's 6 ms draw assumption
that is **51-52 estimated FPS**. The 16 ms simulation target is met on the
across-seed median; the slowest individual seed (42) measured 15.5-16.3 ms, so
it is borderline rather than comfortably inside the target. No success on a
per-seed worst-case guarantee is claimed.

The host was shared with other workloads during the two full runs (about
19-32% total CPU busy). World totals are deterministic across runs; timings
vary by up to roughly 0.8 ms per seed with host load.

## What is measured

`src/sim/perf_10k.rs` builds a real world with **10,000 total citizens**
(founders created through `BeingsWorld::spawn_proto_beings`), then applies hard
cognition caps of **1,600 fully simulated citizens** and **800 fully simulated
animals**. The remaining rows are parked in regional cohorts. The world gets an
accelerated warmup (18 frames at `time_scale = 200`) so real partnerships,
pregnancies, courtships and decision traces exist, then switches to
`time_scale = 1.0` and advances **300 frames** of `0.0167 s` (5.01 simulated
days) at three deterministic seeds: `1`, `42`, and `2026`.

The cognition focus is the whole map, so this is the "entire 10k world visible"
case: without the explicit caps all 10,000 citizens and all ~2,700-5,000
animals would think every tick. Each cap parks the farthest rows first, so the
rows kept fully simulated are the ones nearest the focus centre. Dormant
cohorts are not frozen: they still integrate elapsed time at their 3-day cohort
cadence and produce statistical births/deaths/migration.

`cpu_pressure` is pinned to zero inside the benchmark (warmup and measured
frames). The adaptive CPU valve is a real-time UI safety feature; leaving it on
made the simulated population depend on host wall-clock contention. Pinning it
makes the benchmark world reproducible without changing gameplay behaviour.

Per frame the benchmark records:

- wall-clock `Simulation::advance` time,
- `beings.last_step_ms` and `fauna.last_step_ms`,
- active cognition time (intents + kin + beliefs + decisions + reward),
- the RNN/NEAT census,
- births/deaths, including cohort-applied births/deaths,
- courtship pairs/bursts, pregnancy rows and active decision-trace rows,
- process working-set memory (Windows),
- the estimated FPS using `1000 / (sim_ms + 6 ms draw budget)`.

The 6 ms draw budget is an assumption for the renderer, not a measured render
time.

## Acceptance contract

| Check | Bound | Result |
| --- | --- | --- |
| Total citizens at build | >= 10,000 | 10,000 (measurement start 10,000-10,277 after real warmup births) |
| Fully active citizens | 1,500-3,000 (cap 1,600) | **1,600** every seed |
| Dormant cohort citizens | `total - active`, cohort-matched | 8,406-8,770 |
| Active + dormant | equals live population | met |
| Fully active animals | bounded by cap 800 | 800-802 |
| Cognition honesty | active rows think every tick; dormant rows do not | `full_think=1600`, `skipped_think=0` |
| No extinction | population > 0 after 300 frames | met (10,006-10,370 final) |
| Brain mix | both RNN and NEAT present | ~50/50 every seed |
| Sim target | <= 16 ms/frame across-seed median | **met: 13.23-13.49 ms** |
| Slowest seed median | <= 16 ms (stretch) | **borderline: 15.5-16.3 ms** |

The ignored benchmark asserts the total-population floor, the active budget,
active+dormant conservation, dormant presence, both brain architectures, live
cognition and no extinction. The normal suite checks the bounded configuration,
the 10k active/dormant partition after a real step, deterministic cap
transitions and the existence of this report.

## Results (two full runs, 300 frames per seed)

Run A (primary):

| Seed | Start -> end | Active | Dormant | Fauna active | NEAT | RNN | Memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10,000 -> 10,040 | 1,600 | 8,440 | 802 | 4,971 | 5,069 | 244.0 MB |
| 42 | 10,277 -> 10,370 | 1,600 | 8,770 | 800 | 5,097 | 5,273 | 253.1 MB |
| 2026 | 10,000 -> 10,006 | 1,600 | 8,406 | 800 | 5,040 | 4,966 | 248.7 MB |

Seed 42 starts above 10,000 because real warmup births are never suppressed;
the benchmark starts from 10,000 founders.

Births/deaths during the measured 5 simulated days:

| Seed | Births | Deaths | Cohort births | Cohort deaths | Pregnancies | Trace rows | New courtships | Birth flashes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 63 | 23 | 19 | 9 | 30 | 152,538 | 265 | 256 |
| 42 | 113 | 20 | 21 | 8 | 46 | 151,944 | 355 | 348 |
| 2026 | 52 | 46 | 48 | 25 | 11 | 153,233 | 150 | 148 |

Dormant cohorts therefore produced real births/deaths while their citizens
were not thinking, and the active population still formed courtships and had
births. RNN and NEAT both remain live.

| Seed | Sim median | p95 | Max | Beings median | Fauna median | Active think median | Est. FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13.493 ms | 16.713 ms | 27.429 ms | 8.007 ms | 0.985 ms | 2.254 ms | 51.3 |
| 42 | 15.508 ms | 19.199 ms | 31.073 ms | 8.804 ms | 0.835 ms | 2.443 ms | 46.5 |
| 2026 | 11.804 ms | 14.756 ms | 32.303 ms | 7.006 ms | 0.817 ms | 2.095 ms | 56.2 |

Across the three seed medians: **min 11.804, median 13.493, max 15.508 ms**;
estimated FPS at the median **51.3**.

Run B on the same build and machine load range: seed medians **13.233 /
16.326 / 12.584 ms**, across-seed median **13.233 ms**, **52.0 FPS**. Population,
active/dormant counts and all demographic totals were bit-identical to run A;
only wall-clock timings moved.

"Active think" is the sum of autonomy intents, real-kin perception, belief
perception, the parallel brain decision pass and reward application. It does
not include the sequential body/apply pass or world ticks.

## Optimization surface (feature-preserving)

- **Hard active cognition caps.** `BeingsWorld::max_active_cognition` and
  `FaunaWorld::max_active_cognition` bound fully simulated rows. The farthest
  active rows are parked first using their regional cohort; dormant rows are
  never woken past the cap. `0` keeps the historical unlimited camera LOD for
  normal play, so no default behaviour changed.
- **Active-only cognition work.** Autonomy planning and real-kin proximity now
  run only over the active prefix. Dormant rows keep their registry links and
  statistics but perform no per-citizen perception or planning.
- **Cheaper wake scans.** Both beings and fauna precompute one per-region near
  table instead of doing coordinate math for every dormant row. The scan stops
  as soon as the cap or transition budget is reached. Region-centre tests are
  identical to the previous per-row tests.
- **Bounded cohorts.** Parked regions integrate the full elapsed interval when
  visited, so sleeping rows age, reproduce and die statistically without
  per-frame cost. Statistical births/deaths are reconciled into the dormant
  suffix with an existing bounded budget.
- **Deterministic benchmark.** The adaptive `cpu_pressure` valve is pinned off
  in the benchmark only, removing wall-clock-dependent substep clamping.

## Remaining bottlenecks (run B, worst seed 42)

1. **Sequential citizen apply loop: 4.1 ms** (2.8-3.3 ms on the other seeds).
   Hearing/beliefs, innovation, interior/movement, reproduction and inventory
   bookkeeping remain one deterministic pass. This is the largest single cost.
2. **Civilization tick: 1.3-4.1 ms.** Seed 42 hit 4.1 ms in this run (tribe
   economy/wills/media passes over the full 10k row set); the other seeds were
   1.3-2.1 ms. Dormant citizens still participate in civilization bookkeeping,
   which is correct socially but is a real cost.
3. **Parallel decision pass: 1.0-1.4 ms** and **personal space: 0.7-0.8 ms**.
4. **Planet/weather: 1.5-1.7 ms**, unchanged and independent of population.
5. Fauna is now **0.8-0.9 ms** thanks to the fauna cap; it is no longer a top
   cost.

Reaching a comfortable per-seed 16 ms guarantee would need a parallel citizen
apply pass with deterministic per-citizen RNG, or moving more civilization
bookkeeping for dormant citizens onto a coarse cadence. Neither is implemented
here.

## Repeatable performance gate

`src/sim/perf_gate.rs` turns the 10k path into a regression tripwire. It reuses
the real `perf_10k` world (seed 42, the slowest documented seed, 300 release
frames), prints mean/median/p95/max frame time and peak memory, and fails when:

| Check | Budget | Typical measurement |
| --- | ---: | ---: |
| Mean simulation step | < 33 ms | ~13.5-16.3 ms |
| Peak process working set | < 1,024 MB | 244-253 MB |
| Live population | >= 10,000 | 10,000+ |

The 33 ms and 1 GiB bounds are deliberately generous (roughly 2.4x and 4x
headroom) so a busy CI host does not produce false failures. This is a
regression gate, not a 60 FPS guarantee. The test is `#[ignore]`, so normal CI
stays fast.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\perf_gate.ps1
# or directly:
cargo test --release --bin genesis_sim_gpu perf_gate_10k_release -- --ignored --nocapture --test-threads=1
```

## How to reproduce

```powershell
powershell -ExecutionPolicy Bypass -File scripts\perf_10k.ps1
```

Normal integrity checks:

```powershell
cargo test --release perf_10k -- --test-threads=1
cargo test --release perf_2500 -- --test-threads=1
cargo test --release no_rocket_in_a_normal_world_for_fifty_years -- --test-threads=1
```

The ignored benchmark runs in release and should not be added to ordinary CI.
Wall-clock numbers are sensitive to other work on the machine; both reported
runs were taken with the same build and the host otherwise shared with other
workloads.
