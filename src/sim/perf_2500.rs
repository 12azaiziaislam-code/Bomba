//! Headless 2,500-citizen frame-budget benchmark.
//!
//! The benchmark is deliberately a real world: citizens are created through
//! the same founder path as normal gameplay, then advanced through the public
//! `Simulation::advance` pipeline. No synthetic per-agent timings and no fake
//! population counters are used.
//!
//! `perf_2500_headless_benchmark` is `#[ignore]` because it advances three
//! 2,500+ citizen worlds for 300 frames each. Run it through
//! `scripts/perf_2500.ps1` in release mode.

use super::planet::{GRID_H, GRID_W};
use super::Simulation;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

/// Minimum active citizens required by the benchmark contract.
pub(crate) const TARGET_CITIZENS: usize = 2_500;
/// Population ceiling used while warming up; the benchmark may end above the
/// target because real births are never suppressed.
pub(crate) const POPULATION_CEILING: usize = 3_200;
/// Measured frames and real-time delta. At `time_scale = 1.0` this is 5.01
/// simulated days.
pub(crate) const BENCH_FRAMES: usize = 300;
pub(crate) const FRAME_DT: f32 = 0.0167;
/// A short accelerated warmup gives the run real partnerships, pregnancies and
/// trace rows before the real-time measurement starts. It is not measured.
pub(crate) const WARMUP_FRAMES: usize = 24;
pub(crate) const WARMUP_SCALE: f64 = 200.0;
/// The acceptance target assumes a 6 ms draw budget for the 60 FPS frame.
pub(crate) const DRAW_BUDGET_MS: f64 = 6.0;
pub(crate) const SEEDS: [u64; 3] = [1, 42, 2026];

#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameSample {
    pub full_sim_ms: f64,
    pub reported_advance_ms: f64,
    pub beings_ms: f64,
    pub fauna_ms: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct PerfRun {
    pub seed: u64,
    pub active_citizens: usize,
    pub total_citizens: usize,
    pub neat: usize,
    pub recurrent: usize,
    pub courtship_pairs: usize,
    pub courtship_bursts: usize,
    pub total_courtships: u64,
    pub total_birth_flashes: u64,
    pub pregnancies: usize,
    pub trace_rows: usize,
    pub full_think: usize,
    pub skipped_think: usize,
    pub samples: Vec<FrameSample>,
    pub phases: Vec<Vec<(&'static str, f64)>>,
}

/// Build a real 2,500+ citizen world. Founders are spawned through
/// `BeingsWorld::spawn_proto_beings`, which is the same path used by the
/// nursery and by tests; no rows are fabricated directly.
pub(crate) fn build_perf_world(seed: u64) -> Simulation {
    let mut sim = Simulation::new_fresh(seed);
    sim.max_beings = POPULATION_CEILING;
    sim.time_scale = WARMUP_SCALE;
    sim.paused = false;
    sim.cpu_pressure = 0.0;
    // Keep every row fully simulated: this is the 2,500-active-citizen case,
    // not the regional-cohort LOD case.
    sim.beings.cognition_focus = (GRID_W as f32 * 0.5, GRID_H as f32 * 0.5, 1_000_000.0);
    ensure_target_population(&mut sim);

    for _ in 0..WARMUP_FRAMES {
        sim.advance(FRAME_DT);
    }
    // Real deaths during the accelerated warmup may leave the world slightly
    // below target; top it up with new founders through the public spawn API.
    ensure_target_population(&mut sim);

    sim.time_scale = 1.0;
    sim.cpu_pressure = 0.0;
    sim
}

fn ensure_target_population(sim: &mut Simulation) {
    sim.beings.ensure_lod_layout();
    let active = sim.beings.active_len();
    if active < TARGET_CITIZENS {
        let missing = TARGET_CITIZENS - active;
        sim.beings.spawn_proto_beings(&sim.planet, missing);
    }
    sim.beings.ensure_lod_layout();
}

pub(crate) fn trace_rows(sim: &Simulation) -> usize {
    sim.beings
        .traces
        .iter()
        .take(sim.beings.len())
        .map(|trace| trace.len())
        .sum()
}

/// Run the measured 300 real-time frames for one seed.
pub(crate) fn run_perf_seed(seed: u64) -> PerfRun {
    let mut sim = build_perf_world(seed);
    let start_courtships = sim.courtship.total_courtships;
    let start_flashes = sim.courtship.total_birth_flashes;
    let mut samples = Vec::with_capacity(BENCH_FRAMES);
    let mut phases = Vec::with_capacity(BENCH_FRAMES);

    for _ in 0..BENCH_FRAMES {
        crate::sim::perf_probe::reset();
        let frame_start = Instant::now();
        sim.advance(FRAME_DT);
        let wall_ms = frame_start.elapsed().as_secs_f64() * 1_000.0;
        phases.push(crate::sim::perf_probe::snapshot());
        samples.push(FrameSample {
            full_sim_ms: wall_ms,
            reported_advance_ms: f64::from(sim.last_advance_ms),
            beings_ms: f64::from(sim.beings.last_step_ms),
            fauna_ms: f64::from(sim.fauna.last_step_ms),
        });
    }

    let active = sim.beings.active_len();
    let (neat, recurrent) = sim.beings.architecture_census();
    PerfRun {
        seed,
        active_citizens: active,
        total_citizens: sim.beings.len(),
        neat,
        recurrent,
        courtship_pairs: sim.courtship.len(),
        courtship_bursts: sim.courtship.active_bursts().len(),
        total_courtships: sim
            .courtship
            .total_courtships
            .saturating_sub(start_courtships),
        total_birth_flashes: sim
            .courtship
            .total_birth_flashes
            .saturating_sub(start_flashes),
        pregnancies: sim.beings.pregnancies.len(),
        trace_rows: trace_rows(&sim),
        full_think: sim.beings.full_think_count,
        skipped_think: sim.beings.skipped_think_count,
        samples,
        phases,
    }
}

/// Nearest-rank percentile over frame times (0..=1).
pub(crate) fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let idx = ((sorted.len() as f64 - 1.0) * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx]
}

pub(crate) fn median(values: &[f64]) -> f64 {
    percentile(values, 0.5)
}

impl PerfRun {
    pub fn full_sim_times(&self) -> Vec<f64> {
        self.samples.iter().map(|s| s.full_sim_ms).collect()
    }

    pub fn beings_times(&self) -> Vec<f64> {
        self.samples.iter().map(|s| s.beings_ms).collect()
    }

    pub fn fauna_times(&self) -> Vec<f64> {
        self.samples.iter().map(|s| s.fauna_ms).collect()
    }

    pub fn median_full_sim_ms(&self) -> f64 {
        median(&self.full_sim_times())
    }

    pub fn estimated_fps(&self) -> f64 {
        1_000.0 / (self.median_full_sim_ms() + DRAW_BUDGET_MS).max(0.001)
    }

    pub fn print_summary(&self) {
        let full = self.full_sim_times();
        let beings = self.beings_times();
        let fauna = self.fauna_times();
        println!(
            "perf_2500: seed={} citizens={} (active={}) neat={} rnn={} pregnancies={} trace_rows={}",
            self.seed,
            self.total_citizens,
            self.active_citizens,
            self.neat,
            self.recurrent,
            self.pregnancies,
            self.trace_rows
        );
        println!(
            "perf_2500: seed={} courtship_pairs={} bursts={} new_courtships={} new_flashes={} full_think={} skipped_think={}",
            self.seed,
            self.courtship_pairs,
            self.courtship_bursts,
            self.total_courtships,
            self.total_birth_flashes,
            self.full_think,
            self.skipped_think
        );
        println!(
            "perf_2500: seed={} full_ms min={:.3} median={:.3} p95={:.3} max={:.3} | beings_ms median={:.3} max={:.3} | fauna_ms median={:.3} max={:.3} | reported_advance_ms={:.3}",
            self.seed,
            percentile(&full, 0.0),
            median(&full),
            percentile(&full, 0.95),
            percentile(&full, 1.0),
            median(&beings),
            percentile(&beings, 1.0),
            median(&fauna),
            percentile(&fauna, 1.0),
            self.samples.last().map(|s| s.reported_advance_ms).unwrap_or(0.0)
        );
        println!(
            "perf_2500: seed={} estimated_fps={:.1} (budget={:.1}ms draw + {:.3}ms sim median)",
            self.seed,
            self.estimated_fps(),
            DRAW_BUDGET_MS,
            self.median_full_sim_ms()
        );
        let mut by_phase: HashMap<&'static str, Vec<f64>> = HashMap::new();
        for frame in &self.phases {
            for (name, ms) in frame {
                by_phase.entry(name).or_default().push(*ms);
            }
        }
        let mut rows: Vec<(&'static str, f64, f64)> = by_phase
            .into_iter()
            .map(|(name, values)| (name, median(&values), percentile(&values, 0.95)))
            .collect();
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (name, mid, p95) in rows {
            println!(
                "perf_2500_phase: seed={} {name} median={mid:.3}ms p95={p95:.3}ms",
                self.seed
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perf_2500_config_is_bounded() {
        assert_eq!(SEEDS.len(), 3, "the benchmark must run exactly three seeds");
        assert_eq!(BENCH_FRAMES, 300);
        assert_eq!(FRAME_DT, 0.0167);
        assert_eq!(TARGET_CITIZENS, 2_500);
        assert!(POPULATION_CEILING >= TARGET_CITIZENS);
        assert!(DRAW_BUDGET_MS > 0.0 && DRAW_BUDGET_MS <= 8.0);
        let _: [u64; 3] = SEEDS;
    }

    #[test]
    fn perf_2500_world_reaches_target_without_panic() {
        let mut sim = build_perf_world(SEEDS[0]);
        let (neat, recurrent) = sim.beings.architecture_census();
        assert_eq!(neat + recurrent, sim.beings.len());
        assert!(
            neat > 0 && recurrent > 0,
            "both RNN and NEAT brains must be present (neat={neat} rnn={recurrent})"
        );
        assert!(
            neat + recurrent >= TARGET_CITIZENS,
            "benchmark world only has {} citizens",
            neat + recurrent
        );
        assert!(
            sim.beings.active_len() >= TARGET_CITIZENS,
            "benchmark world only exposes {} fully active citizens",
            sim.beings.active_len()
        );
        assert!(sim.beings.pregnancies.len() <= TARGET_CITIZENS);
        assert!(trace_rows(&sim) > 0, "real decisions must be traced");
        // A few measured frames are enough to prove the configuration does not
        // panic; the ignored benchmark owns the full 300-frame run.
        for _ in 0..3 {
            sim.advance(FRAME_DT);
        }
        assert!(sim.beings.last_step_ms.is_finite());
        assert!(sim.last_advance_ms.is_finite());
    }

    #[test]
    fn perf_2500_seed_is_deterministic() {
        // Build twice from the same seed and compare the stable pre-measurement
        // state. The helper only uses the simulation's seeded RNG.
        let a = build_perf_world(SEEDS[1]);
        let b = build_perf_world(SEEDS[1]);
        assert_eq!(a.beings.len(), b.beings.len());
        assert_eq!(
            a.beings.architecture_census(),
            b.beings.architecture_census()
        );
        assert_eq!(a.beings.ids, b.beings.ids);
        assert_eq!(a.beings.pregnancies.len(), b.beings.pregnancies.len());
        assert_eq!(a.courtship.total_courtships, b.courtship.total_courtships);
        assert_eq!(
            a.beings.traces.iter().map(|t| t.len()).sum::<usize>(),
            b.beings.traces.iter().map(|t| t.len()).sum::<usize>()
        );
    }

    #[test]
    fn perf_2500_report_file_exists() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/PERF_2500.md");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("missing {}: {e}", path.display()));
        assert!(text.contains("2,500"), "report must name the population");
        assert!(text.contains("FPS"), "report must include FPS numbers");
        assert!(text.contains("6 ms") || text.contains("6.0 ms"));
    }

    #[test]
    #[ignore = "2,500-citizen frame benchmark; run via scripts/perf_2500.ps1 in release mode"]
    fn perf_2500_headless_benchmark() {
        println!(
            "perf_2500: seeds={:?} frames={} dt={}s time_scale=1.0 target={} draw_budget_ms={}",
            SEEDS, BENCH_FRAMES, FRAME_DT, TARGET_CITIZENS, DRAW_BUDGET_MS
        );
        let mut runs = Vec::new();
        for seed in SEEDS {
            let run = run_perf_seed(seed);
            assert!(
                run.active_citizens >= TARGET_CITIZENS,
                "seed {seed}: only {} active citizens",
                run.active_citizens
            );
            assert!(run.neat + run.recurrent >= TARGET_CITIZENS);
            assert!(
                run.samples.len() == BENCH_FRAMES,
                "seed {seed}: sampled {} frames",
                run.samples.len()
            );
            assert!(run.samples.iter().all(|s| s.full_sim_ms.is_finite()));
            // Feature census: both brain architectures must still be live in
            // the measured mix, and real courtships/births must still occur.
            assert!(
                run.neat > 0 && run.recurrent > 0,
                "seed {seed}: one brain architecture disappeared (neat={} rnn={})",
                run.neat,
                run.recurrent
            );
            assert!(
                run.total_courtships > 0,
                "seed {seed}: no courtships formed during the measured frames"
            );
            assert!(
                run.total_birth_flashes > 0,
                "seed {seed}: no real births occurred during the measured frames"
            );
            run.print_summary();
            runs.push(run);
        }

        let medians: Vec<f64> = runs.iter().map(|r| r.median_full_sim_ms()).collect();
        let mut sorted = medians.clone();
        sorted.sort_by(f64::total_cmp);
        let min = sorted[0];
        let mid = median(&medians);
        let max = sorted[sorted.len() - 1];
        let fps = 1_000.0 / (mid + DRAW_BUDGET_MS);
        println!(
            "perf_2500: across_seeds median_full_ms min={min:.3} median={mid:.3} max={max:.3} | estimated_fps_at_median={fps:.1}"
        );
    }
}
