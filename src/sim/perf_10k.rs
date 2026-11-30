//! Headless 10,000-citizen frame-budget benchmark with bounded cognition.
//!
//! The live world keeps every citizen in the same `BeingsWorld`: rows
//! `[0..active_len)` are fully simulated, rows `[active_len..len)` are parked
//! in regional cohorts. This benchmark builds a real 10,000-citizen world
//! through the public founder path, sets a hard active cognition cap, and then
//! advances 300 real-time frames at `time_scale = 1.0`. Dormant cohorts still
//! integrate elapsed time, so elapsed days and statistical demography keep
//! running for the whole population.
//!
//! `perf_10k_headless_benchmark` is `#[ignore]` because it builds three real
//! 10,000-citizen worlds. Run it through `scripts/perf_10k.ps1` in release
//! mode; the normal suite only checks the bounded config and the LOD contract.

use super::perf_2500::{median, percentile, DRAW_BUDGET_MS};
use super::planet::{GRID_H, GRID_W};
use super::Simulation;
use std::path::Path;
use std::time::Instant;

/// Population the benchmark starts with. Real births/deaths may move the final
/// count; the contract is enforced at build time and reported honestly.
pub(crate) const TARGET_TOTAL: usize = 10_000;
/// Hard ceiling on fully simulated citizens. The rest are dormant cohorts.
pub(crate) const ACTIVE_CAP: usize = 1_600;
/// Hard ceiling on fully simulated animals. Bounds the fauna side of the same
/// live-world cognition budget.
pub(crate) const FAUNA_CAP: usize = 800;
/// Whole-world focus. The explicit caps, not camera geometry, choose which
/// rows stay fully simulated, so this is the "entire 10k world visible" case.
pub(crate) const FOCUS_RADIUS: f32 = 1_000_000.0;
/// Benchmark contract band for the measured active population.
pub(crate) const MIN_ACTIVE: usize = 1_500;
pub(crate) const MAX_ACTIVE: usize = 3_000;
/// Start-of-run population ceiling. Natural growth is never suppressed, but a
/// runaway accelerated warmup is bounded so the benchmark stays a 10k case.
pub(crate) const POPULATION_CEILING: usize = 12_000;
/// Measured frames and real-time delta (5.01 simulated days at 1x).
pub(crate) const BENCH_FRAMES: usize = 300;
pub(crate) const FRAME_DT: f32 = 0.0167;
/// Accelerated warmup gives the world real partnerships, pregnancies and
/// courtship records before the measured real-time frames start.
pub(crate) const WARMUP_FRAMES: usize = 18;
pub(crate) const WARMUP_SCALE: f64 = 200.0;
pub(crate) const SEEDS: [u64; 3] = [1, 42, 2026];

#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameSample {
    pub full_sim_ms: f64,
    pub beings_ms: f64,
    pub fauna_ms: f64,
    pub active_think_ms: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct Perf10kRun {
    pub seed: u64,
    pub start_total: usize,
    pub total_citizens: usize,
    pub active_citizens: usize,
    pub dormant_citizens: usize,
    pub neat: usize,
    pub recurrent: usize,
    pub fauna_active: usize,
    pub fauna_dormant: usize,
    pub births: u64,
    pub deaths: u64,
    pub cohort_births: u64,
    pub cohort_deaths: u64,
    pub courtship_pairs: usize,
    pub total_courtships: u64,
    pub total_birth_flashes: u64,
    pub pregnancies: usize,
    pub trace_rows: usize,
    pub full_think: usize,
    pub skipped_think: usize,
    pub working_set_mb: Option<f64>,
    pub cohorts_updated_regions: usize,
    pub samples: Vec<FrameSample>,
    pub phases: Vec<Vec<(&'static str, f64)>>,
}

/// Build the real 10k-total world. Founders use the same public spawn path as
/// normal gameplay and the tests; no rows are fabricated in place.
pub(crate) fn build_perf_10k_world(seed: u64) -> Simulation {
    let mut sim = Simulation::new_fresh(seed);
    sim.max_beings = POPULATION_CEILING;
    sim.max_population = sim.max_population.max(10_000);
    sim.paused = false;
    sim.cpu_pressure = 0.0;
    // Whole-world focus: without the caps every citizen and every animal would
    // think every tick. The caps park the farthest rows first, so the rows kept
    // fully simulated are the ones nearest the focus centre.
    sim.beings.cognition_focus = (GRID_W as f32 * 0.5, GRID_H as f32 * 0.5, FOCUS_RADIUS);
    sim.beings.max_active_cognition = ACTIVE_CAP;
    sim.fauna.max_active_cognition = FAUNA_CAP;
    sim.beings.cohort_lod_enabled = true;
    sim.beings.cohort_transition_budget = 4_096;
    sim.beings.cohort_reconcile_budget = 4_096;
    ensure_total_population(&mut sim);

    sim.time_scale = WARMUP_SCALE;
    for _ in 0..WARMUP_FRAMES {
        // Pin the adaptive CPU valve off so wall-clock contention cannot change
        // the benchmark's simulated days or population. The UI keeps it on.
        sim.cpu_pressure = 0.0;
        sim.advance(FRAME_DT);
    }
    if sim.beings.len() < TARGET_TOTAL {
        ensure_total_population(&mut sim);
    }

    sim.time_scale = 1.0;
    sim.cpu_pressure = 0.0;
    sim
}

fn ensure_total_population(sim: &mut Simulation) {
    sim.beings.ensure_lod_layout();
    let total = sim.beings.len();
    if total < TARGET_TOTAL {
        sim.beings.spawn_proto_beings(&sim.planet, TARGET_TOTAL - total);
    }
    sim.beings.ensure_lod_layout();
}

fn phase_ms(frame: &[(&'static str, f64)], names: &[&str]) -> f64 {
    frame
        .iter()
        .filter(|(name, _)| names.contains(name))
        .map(|(_, ms)| *ms)
        .sum()
}

fn active_trace_rows(sim: &Simulation) -> usize {
    let active = sim.beings.active_len();
    sim.beings.traces.iter().take(active).map(|t| t.len()).sum()
}

/// Run the measured 300 real-time frames for one seed.
pub(crate) fn run_perf_10k_seed(seed: u64) -> Perf10kRun {
    let mut sim = build_perf_10k_world(seed);
    let start_total = sim.beings.len();
    let start_births = sim.beings.total_births;
    let start_deaths = sim.beings.total_deaths;
    let start_cohort_births = sim.beings.cohort_births;
    let start_cohort_deaths = sim.beings.cohort_deaths;
    let start_courtships = sim.courtship.total_courtships;
    let start_flashes = sim.courtship.total_birth_flashes;
    let mut samples = Vec::with_capacity(BENCH_FRAMES);
    let mut phases = Vec::with_capacity(BENCH_FRAMES);
    let mut peak_working_set_mb: Option<f64> = None;

    for _ in 0..BENCH_FRAMES {
        crate::sim::perf_probe::reset();
        // Fixed benchmark configuration: no adaptive throttle, so the same
        // seed produces the same world regardless of machine load.
        sim.cpu_pressure = 0.0;
        let frame_start = Instant::now();
        sim.advance(FRAME_DT);
        let wall_ms = frame_start.elapsed().as_secs_f64() * 1_000.0;
        let frame_phases = crate::sim::perf_probe::snapshot();
        let think_ms = phase_ms(
            &frame_phases,
            &[
                "beings.intents",
                "beings.kin",
                "beings.beliefs",
                "beings.decisions",
                "beings.reward",
            ],
        );
        phases.push(frame_phases);
        samples.push(FrameSample {
            full_sim_ms: wall_ms,
            beings_ms: f64::from(sim.beings.last_step_ms),
            fauna_ms: f64::from(sim.fauna.last_step_ms),
            active_think_ms: think_ms,
        });
        if let Some(ws) = working_set_mb() {
            peak_working_set_mb = Some(peak_working_set_mb.map_or(ws, |peak| peak.max(ws)));
        }
    }

    let active = sim.beings.active_len();
    let (neat, recurrent) = sim.beings.architecture_census();
    Perf10kRun {
        seed,
        start_total,
        total_citizens: sim.beings.len(),
        active_citizens: active,
        dormant_citizens: sim.beings.cohort_len(),
        neat,
        recurrent,
        fauna_active: sim.fauna.active_len(),
        fauna_dormant: sim.fauna.cohort_len(),
        births: sim.beings.total_births.saturating_sub(start_births),
        deaths: sim.beings.total_deaths.saturating_sub(start_deaths),
        cohort_births: sim.beings.cohort_births.saturating_sub(start_cohort_births),
        cohort_deaths: sim.beings.cohort_deaths.saturating_sub(start_cohort_deaths),
        courtship_pairs: sim.courtship.len(),
        total_courtships: sim
            .courtship
            .total_courtships
            .saturating_sub(start_courtships),
        total_birth_flashes: sim
            .courtship
            .total_birth_flashes
            .saturating_sub(start_flashes),
        pregnancies: sim.beings.pregnancies.len(),
        trace_rows: active_trace_rows(&sim),
        full_think: sim.beings.full_think_count,
        skipped_think: sim.beings.skipped_think_count,
        working_set_mb: peak_working_set_mb,
        cohorts_updated_regions: sim.cohorts.last_updated_regions,
        samples,
        phases,
    }
}

#[cfg(windows)]
fn working_set_mb() -> Option<f64> {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
        private_usage: usize,
    }
    #[link(name = "psapi")]
    extern "system" {
        fn GetProcessMemoryInfo(
            process: *mut std::os::raw::c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut std::os::raw::c_void;
    }
    let mut counters = ProcessMemoryCounters {
        cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
        private_usage: 0,
    };
    // SAFETY: the counter struct has the layout and size required by the API
    // and `GetCurrentProcess` returns a valid pseudo-handle.
    let ok = unsafe {
        GetProcessMemoryInfo(
            GetCurrentProcess(),
            &mut counters,
            std::mem::size_of::<ProcessMemoryCounters>() as u32,
        )
    };
    if ok == 0 {
        None
    } else {
        Some(counters.working_set_size as f64 / (1024.0 * 1024.0))
    }
}

#[cfg(not(windows))]
fn working_set_mb() -> Option<f64> {
    None
}

impl Perf10kRun {
    pub fn full_sim_times(&self) -> Vec<f64> {
        self.samples.iter().map(|s| s.full_sim_ms).collect()
    }

    pub fn beings_times(&self) -> Vec<f64> {
        self.samples.iter().map(|s| s.beings_ms).collect()
    }

    pub fn fauna_times(&self) -> Vec<f64> {
        self.samples.iter().map(|s| s.fauna_ms).collect()
    }

    pub fn think_times(&self) -> Vec<f64> {
        self.samples.iter().map(|s| s.active_think_ms).collect()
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
        let think = self.think_times();
        println!(
            "perf_10k: seed={} total={} (start={}) active={} dormant={} neat={} rnn={} memory_mb={}",
            self.seed,
            self.total_citizens,
            self.start_total,
            self.active_citizens,
            self.dormant_citizens,
            self.neat,
            self.recurrent,
            self.working_set_mb
                .map(|mb| format!("{mb:.1}"))
                .unwrap_or_else(|| "n/a".to_string())
        );
        println!(
            "perf_10k: seed={} fauna_active={} fauna_dormant={}",
            self.seed, self.fauna_active, self.fauna_dormant
        );
        println!(
            "perf_10k: seed={} births={} deaths={} cohort_births={} cohort_deaths={} pregnancies={} trace_rows={} full_think={} skipped_think={}",
            self.seed,
            self.births,
            self.deaths,
            self.cohort_births,
            self.cohort_deaths,
            self.pregnancies,
            self.trace_rows,
            self.full_think,
            self.skipped_think
        );
        println!(
            "perf_10k: seed={} courtship_pairs={} new_courtships={} new_flashes={} cohort_regions={}",
            self.seed,
            self.courtship_pairs,
            self.total_courtships,
            self.total_birth_flashes,
            self.cohorts_updated_regions
        );
        println!(
            "perf_10k: seed={} full_ms min={:.3} median={:.3} p95={:.3} max={:.3} | beings_ms median={:.3} | fauna_ms median={:.3} | active_think_ms median={:.3} | estimated_fps={:.1}",
            self.seed,
            percentile(&full, 0.0),
            median(&full),
            percentile(&full, 0.95),
            percentile(&full, 1.0),
            median(&beings),
            median(&fauna),
            median(&think),
            self.estimated_fps()
        );
        let mut by_phase: std::collections::HashMap<&'static str, Vec<f64>> =
            std::collections::HashMap::new();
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
                "perf_10k_phase: seed={} {name} median={mid:.3}ms p95={p95:.3}ms",
                self.seed
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn configure_capped_world(seed: u64, total: usize, cap: usize) -> Simulation {
        let mut sim = Simulation::new_fresh(seed);
        sim.max_beings = POPULATION_CEILING;
        sim.paused = false;
        sim.cpu_pressure = 0.0;
        sim.beings.cognition_focus = (GRID_W as f32 * 0.5, GRID_H as f32 * 0.5, FOCUS_RADIUS);
        sim.beings.max_active_cognition = cap;
        sim.fauna.max_active_cognition = FAUNA_CAP;
        sim.beings.cohort_transition_budget = 4_096;
        let missing = total.saturating_sub(sim.beings.len());
        sim.beings.spawn_proto_beings(&sim.planet, missing);
        sim.beings.ensure_lod_layout();
        sim
    }

    #[test]
    fn perf_10k_config_is_bounded() {
        assert_eq!(SEEDS.len(), 3);
        assert_eq!(BENCH_FRAMES, 300);
        assert_eq!(TARGET_TOTAL, 10_000);
        assert!(ACTIVE_CAP >= MIN_ACTIVE && ACTIVE_CAP <= MAX_ACTIVE);
        assert!(FAUNA_CAP > 0 && FAUNA_CAP < ACTIVE_CAP);
        assert!(FOCUS_RADIUS >= 100_000.0);
        assert!(POPULATION_CEILING > TARGET_TOTAL);
        assert!(DRAW_BUDGET_MS > 0.0 && DRAW_BUDGET_MS <= 8.0);
        let _: [u64; 3] = SEEDS;
    }

    #[test]
    fn perf_10k_active_budget_parks_surplus_without_panic() {
        let mut sim = configure_capped_world(7, TARGET_TOTAL, ACTIVE_CAP);
        assert!(sim.beings.len() >= TARGET_TOTAL);
        sim.advance(FRAME_DT);

        assert_eq!(sim.beings.active_len(), ACTIVE_CAP);
        assert_eq!(sim.beings.len(), sim.beings.active_len() + sim.beings.cohort_len());
        assert!(sim.beings.cohort_len() >= TARGET_TOTAL - ACTIVE_CAP);
        assert_eq!(
            sim.cohorts.being_population() as usize,
            sim.beings.cohort_len(),
            "every dormant row must have exactly one cohort target"
        );
        // Dormant rows must not think: the last step only reasoned over the
        // active prefix, and all active rows were due because of the wide focus.
        let reasoned = sim.beings.full_think_count + sim.beings.skipped_think_count;
        assert!(
            reasoned >= ACTIVE_CAP,
            "active rows did not run cognition (full={} skipped={})",
            sim.beings.full_think_count,
            sim.beings.skipped_think_count
        );
        assert!(
            reasoned <= ACTIVE_CAP + 64,
            "dormant rows were processed by cognition (reasoned={reasoned}, active={ACTIVE_CAP})"
        );
        assert!(sim.beings.last_step_ms.is_finite());
        assert!(sim.last_advance_ms.is_finite());
        assert!(sim.beings.len() > 0, "10k world went extinct");
    }

    #[test]
    fn perf_10k_active_cap_and_lod_are_deterministic() {
        let mut a = configure_capped_world(SEEDS[1], TARGET_TOTAL, 600);
        let mut b = configure_capped_world(SEEDS[1], TARGET_TOTAL, 600);
        for _ in 0..3 {
            a.advance(FRAME_DT);
            b.advance(FRAME_DT);
        }
        assert_eq!(a.beings.len(), b.beings.len());
        assert_eq!(a.beings.ids, b.beings.ids);
        assert_eq!(a.beings.active_len(), b.beings.active_len());
        assert_eq!(a.beings.active_len(), 600);
        assert_eq!(a.beings.cohort_region, b.beings.cohort_region);
        assert_eq!(a.cohorts.being_population(), b.cohorts.being_population());
        for i in 0..a.beings.len() {
            assert_eq!(a.beings.x[i].to_bits(), b.beings.x[i].to_bits());
            assert_eq!(a.beings.y[i].to_bits(), b.beings.y[i].to_bits());
            assert_eq!(a.beings.energy[i].to_bits(), b.beings.energy[i].to_bits());
        }
    }

    #[test]
    fn perf_10k_report_file_exists() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/PERF_10K.md");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("missing {}: {e}", path.display()));
        assert!(text.contains("10,000"), "report must name the population");
        assert!(text.contains("FPS"), "report must include FPS numbers");
        assert!(text.contains("16 ms") || text.contains("16.0 ms"));
    }

    #[test]
    #[ignore = "10,000-citizen frame benchmark; run via scripts/perf_10k.ps1 in release mode"]
    fn perf_10k_headless_benchmark() {
        println!(
            "perf_10k: seeds={:?} frames={} dt={}s time_scale=1.0 target={} active_cap={} draw_budget_ms={}",
            SEEDS, BENCH_FRAMES, FRAME_DT, TARGET_TOTAL, ACTIVE_CAP, DRAW_BUDGET_MS
        );
        let mut runs = Vec::new();
        for seed in SEEDS {
            let run = run_perf_10k_seed(seed);
            assert!(
                run.start_total >= TARGET_TOTAL,
                "seed {seed}: benchmark world started with only {} citizens",
                run.start_total
            );
            assert!(
                run.active_citizens >= MIN_ACTIVE && run.active_citizens <= MAX_ACTIVE,
                "seed {seed}: active={} outside the {MIN_ACTIVE}..={MAX_ACTIVE} budget",
                run.active_citizens
            );
            assert_eq!(
                run.active_citizens + run.dormant_citizens,
                run.total_citizens,
                "seed {seed}: active+dormant must equal the live population"
            );
            assert!(
                run.dormant_citizens > 0,
                "seed {seed}: no dormant citizens; the 10k world was not LOD parked"
            );
            assert!(
                run.neat > 0 && run.recurrent > 0,
                "seed {seed}: one brain architecture disappeared (neat={} rnn={})",
                run.neat,
                run.recurrent
            );
            assert!(
                run.total_citizens > 0,
                "seed {seed}: population went extinct during the measured frames"
            );
            assert!(
                run.full_think > 0,
                "seed {seed}: no citizen actually ran cognition"
            );
            assert_eq!(run.samples.len(), BENCH_FRAMES);
            assert!(run.samples.iter().all(|s| s.full_sim_ms.is_finite()));
            assert!(run.samples.iter().all(|s| s.active_think_ms.is_finite()));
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
            "perf_10k: across_seeds median_full_ms min={min:.3} median={mid:.3} max={max:.3} | estimated_fps_at_median={fps:.1} | target_16ms={}",
            if mid <= 16.0 { "MET" } else { "NOT MET" }
        );
    }
}
