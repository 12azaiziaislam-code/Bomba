//! Long-run balance harness.
//!
//! The rest of the test suite exercises individual subsystems over days or a
//! few years. This module drives the *whole* simulation through the same
//! high-speed, LOD-aware `Simulation::advance` path the player uses when fast
//! forwarding, and samples the civilizational curve across centuries:
//! founding -> agriculture -> industry -> space.
//!
//! Everything here is deterministic (fixed seeds, no persistence load, no GPU
//! or renderer) and headless. The one-year invariant check is part of the
//! normal test suite; the century-scale runs are `#[ignore]` because a
//! 300-year span costs several minutes even in release mode. Run them with:
//!
//! ```text
//! cargo test --release balance -- --ignored --nocapture
//! ```
//!
//! Century sweeps use the same camera-style citizen LOD and `max_beings`
//! performance budget the game exposes; a fully active 2200-agent world can
//! cost 1-2 s per simulated frame once laboratories and launch pads exist.
//!
//! The harness records, per checkpoint: era, population, tribes, stored food,
//! materials, mean education (the literacy input), completed technologies,
//! buildings, launches and extinction reboots. It asserts only invariants that
//! must hold in any balanced world:
//!
//! * no NaN / infinite economy or population values,
//! * population never exceeds its hard cap and never goes permanently extinct,
//! * no Aerospace era and no launch inside the first years of a fresh world,
//! * a world with a large, fed population is not stuck in the Stone Age
//!   forever,
//! * tribes, buildings and logs stay bounded (no unbounded memory growth),
//! * each run finishes inside its wall-clock budget.

use crate::sim::tech::{TechEra, TechId};
use crate::sim::Simulation;

/// One sampled point on the long-run curve.
#[derive(Clone, Debug)]
pub struct BalanceSample {
    pub year: f64,
    pub era: TechEra,
    pub population: usize,
    pub tribes: usize,
    pub food: f32,
    pub materials: f32,
    /// Mean citizen education in [0, 1]; this is the literacy input used for
    /// institutional technology.
    pub literacy: f32,
    /// Highest number of completed technologies in any single village.
    pub techs: usize,
    /// Completed + in-progress buildings across all villages.
    pub buildings: usize,
    pub completed_buildings: usize,
    pub launches: u64,
    pub extinctions: u64,
    /// Live telemetry ring length (must stay bounded).
    pub history_len: usize,
    /// True if any recorded value was non-finite (asserted false).
    pub non_finite: bool,
}

impl BalanceSample {
    pub fn row(&self) -> String {
        format!(
            "yr {:>6.1} | era {:<18} | pop {:>5} | tribes {:>2} | food {:>7.0} | mats {:>6.0} \
             | lit {:.2} | tech {:>2}/{:<2} | bld {:>4} ({:>4} done) | launches {:>3} | extinct {}",
            self.year,
            self.era.name(),
            self.population,
            self.tribes,
            self.food,
            self.materials,
            self.literacy,
            self.techs,
            TechId::COUNT,
            self.buildings,
            self.completed_buildings,
            self.launches,
            self.extinctions,
        )
    }
}

/// Result of one fixed-seed long run.
#[derive(Clone, Debug)]
pub struct BalanceReport {
    pub seed: u64,
    pub samples: Vec<BalanceSample>,
    pub elapsed_ms: f64,
    pub frames: u64,
}

impl BalanceReport {
    pub fn print(&self) {
        println!(
            "\n=== Long-run balance | seed {:#x} | {} frames | {:.0} ms ===",
            self.seed, self.frames, self.elapsed_ms
        );
        for s in &self.samples {
            println!("{}", s.row());
        }
    }

    pub fn sample_at(&self, years: f64) -> Option<&BalanceSample> {
        self.samples
            .iter()
            .find(|s| (s.year - years).abs() < 0.75)
    }
}

/// Simulated days per rendered frame used for fast-forward. 250 days/frame is
/// the same order the engine uses at its highest built-in speed (5000x), where
/// `advance` clamps the per-frame step into a bounded number of substeps.
pub const FAST_FORWARD_DAYS_PER_FRAME: f64 = 250.0;

fn snapshot(sim: &Simulation) -> BalanceSample {
    let mut food = 0.0_f32;
    let mut materials = 0.0_f32;
    let mut techs = 0usize;
    let mut buildings = 0usize;
    let mut completed_buildings = 0usize;
    for t in &sim.civ.tribes {
        food += t.food_stock;
        materials += t.materials;
        techs = techs.max(t.tech.completed_count());
        buildings += t.buildings.len();
        completed_buildings += t
            .buildings
            .iter()
            .filter(|b| b.construction_left <= 0.0)
            .count();
    }
    let n = sim.beings.len();
    // Report the best-educated village rather than a world average: with LOD
    // fast-forward most citizens are parked cohorts, and a village's
    // technology gates use its own members' mean education. The maximum is
    // therefore the meaningful "can any settlement progress?" figure.
    let mut literacy = 0.0_f32;
    for t in &sim.civ.tribes {
        let mut sum = 0.0_f32;
        let mut count = 0usize;
        for i in 0..n {
            if sim.beings.tribe_id[i] == Some(t.id) {
                sum += sim.beings.education_level[i];
                count += 1;
            }
        }
        if count > 0 {
            literacy = literacy.max(sum / count as f32);
        }
    }

    let mut non_finite = !food.is_finite()
        || !materials.is_finite()
        || !literacy.is_finite()
        || n == 0 && !food.is_finite();
    // `era` is a small enum so it cannot be NaN. Check waveform cache and the
    // clock too: they feed every subsystem.
    non_finite |= !sim.elapsed_days.is_finite();

    BalanceSample {
        year: sim.years(),
        era: sim.civ.highest_era,
        population: n,
        tribes: sim.civ.tribes.len(),
        food,
        materials,
        literacy,
        techs,
        buildings,
        completed_buildings,
        launches: sim.space.total_launches,
        extinctions: sim.beings.extinction_reboots,
        history_len: sim.history.len(),
        non_finite,
    }
}

/// Deterministic inputs for one long run.
#[derive(Clone, Debug)]
pub struct RunConfig {
    pub seed: u64,
    /// Years at which to sample, strictly ascending.
    pub checkpoints: Vec<f64>,
    /// Simulated days per rendered frame for the fine part of the run.
    pub frame_days: f64,
    /// Optional `(after_year, days_per_frame)` switch. Century-scale sweeps use
    /// a coarser tail so the whole test stays bounded; the fine part keeps the
    /// founding and first institutional years fully resolved.
    pub coarse_after: Option<(f64, f64)>,
    /// User-facing citizen budget (`Simulation::max_beings`). The default
    /// 2200-agent world is too slow for a 300-year sweep; 600 keeps enough
    /// people per village to satisfy the 20-24 population gates while running
    /// the institutional caches in a fraction of the time.
    pub max_beings: usize,
    /// Camera-style citizen LOD radius. `None` simulates every citizen.
    pub lod_focus_radius: Option<f32>,
}

impl RunConfig {
    pub fn new(seed: u64, checkpoints: impl Into<Vec<f64>>) -> Self {
        Self {
            seed,
            checkpoints: checkpoints.into(),
            frame_days: FAST_FORWARD_DAYS_PER_FRAME,
            coarse_after: None,
            max_beings: 600,
            lod_focus_radius: Some(180.0),
        }
    }

    pub fn fine(mut self) -> Self {
        self.lod_focus_radius = None;
        self
    }

    pub fn coarse_after(mut self, after_year: f64, days_per_frame: f64) -> Self {
        self.coarse_after = Some((after_year, days_per_frame));
        self
    }

    pub fn max_beings(mut self, max_beings: usize) -> Self {
        self.max_beings = max_beings;
        self
    }
}

/// Run one seed from a fresh Stone Age world to the largest requested
/// checkpoint, sampling at every checkpoint.
pub fn run(config: &RunConfig) -> BalanceReport {
    let RunConfig {
        seed,
        checkpoints,
        frame_days,
        coarse_after,
        max_beings,
        lod_focus_radius,
    } = config;
    let seed = *seed;
    let checkpoints: &[f64] = checkpoints;
    assert!(
        !checkpoints.is_empty(),
        "a balance run needs at least one checkpoint"
    );
    assert!(
        checkpoints.windows(2).all(|w| w[0] < w[1]),
        "checkpoints must be strictly ascending"
    );

    let mut sim = Simulation::new_fresh(seed);
    // Deterministic fast-forward: never let adaptive CPU pressure shorten the
    // requested span, and never inherit saved learning.
    sim.cpu_pressure = 0.0;
    sim.max_beings = (*max_beings).max(64);
    sim.time_scale = frame_days.max(0.05) / 0.05;

    let started = std::time::Instant::now();
    let mut frames = 0u64;
    let mut samples = Vec::with_capacity(checkpoints.len());

    for &target in checkpoints {
        // Coarse tail for century sweeps, fine steps for the early curve.
        let days = match coarse_after {
            Some((after, coarse_days)) if sim.years() >= *after - 1e-9 => *coarse_days,
            _ => *frame_days,
        };
        let guard = ((target * 365.25 / days).ceil() as u64 + 64).max(64);
        let mut local_frames = 0u64;
        while sim.years() < target - 1e-9 && local_frames < guard {
            // Land exactly on the checkpoint instead of overshooting by a
            // whole coarse frame.
            let remaining = ((target - sim.years()) * 365.25).max(0.05);
            let step = remaining.min(days);
            sim.time_scale = step / 0.05;
            sim.cpu_pressure = 0.0;
            sim.advance(0.05);
            frames += 1;
            local_frames += 1;
        }
        assert!(
            sim.years() >= target - 1e-6,
            "seed {seed:#x} stalled before year {target}: year {:.3} after {local_frames} frames",
            sim.years()
        );
        samples.push(snapshot(&sim));

        // Follow the largest settlement with the LOD focus so at least one
        // village keeps fully simulated scholars, builders and families while
        // the rest of the map runs as statistical cohorts.
        if let Some(radius) = lod_focus_radius {
            if let Some(t) = sim
                .civ
                .tribes
                .iter()
                .max_by_key(|t| (t.member_count, std::cmp::Reverse(t.id)))
            {
                sim.beings.cognition_focus = (t.center_x, t.center_y, radius.max(16.0));
            }
        }
    }

    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    BalanceReport {
        seed,
        samples,
        elapsed_ms,
        frames,
    }
}

/// Invariants every long run must satisfy. `years` is the intended final span;
/// `budget_ms` keeps the test bounded on slow machines.
fn assert_invariants(report: &BalanceReport, years: f64, budget_ms: f64) {
    assert!(
        report.elapsed_ms < budget_ms,
        "seed {:#x} took {:.0} ms for {years} years (budget {:.0} ms); lower the span or frame cost",
        report.seed,
        report.elapsed_ms,
        budget_ms
    );
    assert!(
        !report.samples.is_empty(),
        "seed {:#x} produced no samples",
        report.seed
    );

    for s in &report.samples {
        assert!(
            !s.non_finite,
            "seed {:#x} year {:.1}: non-finite economy/clock value",
            report.seed, s.year
        );
        assert!(
            s.population > 0,
            "seed {:#x} year {:.1}: population went permanently extinct",
            report.seed,
            s.year
        );
        assert!(
            s.population <= 10_000,
            "seed {:#x} year {:.1}: population {} exceeded the hard cap",
            report.seed,
            s.year,
            s.population
        );
        assert!(
            s.food >= 0.0 && s.materials >= 0.0,
            "seed {:#x} year {:.1}: negative stock (food {}, materials {})",
            report.seed,
            s.year,
            s.food,
            s.materials
        );
        assert!(
            s.tribes <= 22,
            "seed {:#x} year {:.1}: {} tribes exceeded the founding cap",
            report.seed,
            s.year,
            s.tribes
        );
        assert!(
            s.buildings <= 5_000,
            "seed {:#x} year {:.1}: {} buildings suggests unbounded growth",
            report.seed,
            s.year,
            s.buildings
        );
        assert!(
            s.history_len <= 200,
            "seed {:#x} year {:.1}: telemetry ring grew to {} samples",
            report.seed,
            s.year,
            s.history_len
        );
        // A fresh world cannot skip the institutional DAG: Rocketry alone costs
        // 480 research points plus thirteen prerequisites and an industrial
        // base, so an Aerospace-era village inside a decade would mean a gate
        // was bypassed.
        if s.year < 10.0 {
            assert!(
                s.era < TechEra::Aerospace,
                "seed {:#x} year {:.1}: instant Aerospace era",
                report.seed,
                s.year
            );
            assert_eq!(
                s.launches, 0,
                "seed {:#x} year {:.1}: a rocket launched before the tech chain",
                report.seed, s.year
            );
        }
    }

    // No instant spaceflight anywhere in a short run.
    if years < 10.0 {
        let last = report.samples.last().unwrap();
        assert_eq!(
            last.launches, 0,
            "seed {:#x}: launches inside {years} years",
            report.seed
        );
        assert!(
            last.era < TechEra::Aerospace,
            "seed {:#x}: Aerospace era inside {years} years",
            report.seed
        );
    }

    // A large, fed population must not remain in the Stone Age forever. The
    // threshold is deliberately conservative: only societies that have both
    // people and stored surplus are expected to progress at all.
    if years >= 100.0 {
        let last = report.samples.last().unwrap();
        if last.population >= 200 && last.food > 100.0 {
            assert!(
                last.era >= TechEra::Agriculture,
                "seed {:#x}: {} people with {:.0} food still stuck in {:?} after {:.0} years",
                report.seed,
                last.population,
                last.food,
                last.era,
                last.year
            );
        }
    }
}

/// Short deterministic smoke run: the first year must found at least one
/// village on a normal seed and must never invent spaceflight. Cheap enough to
/// run with the normal suite (a few frames per seed).
#[test]
fn balance_first_year_smoke() {
    for seed in [0xB41A_0001, 0xB41A_0002] {
        let report = run(&RunConfig::new(seed, vec![1.0]).fine().max_beings(2_200));
        report.print();
        assert_invariants(&report, 1.0, 10_000.0);
        let s = &report.samples[0];
        assert!(
            s.tribes >= 1,
            "seed {:#x}: no village was founded in the first year (pop {})",
            seed,
            s.population
        );
    }
}

/// Quarter-century curve. Ignored: even with LOD a village that has unlocked
/// advanced institutions costs 1-2 s per simulated frame in release, so this
/// sweep takes about two minutes. The normal suite keeps only the one-year
/// invariant check.
#[test]
#[ignore = "multi-minute balance sweep; run with --ignored --nocapture"]
fn balance_quarter_century_curve() {
    for seed in [0xB41A_0011, 0xB41A_0012] {
        let report = run(
            &RunConfig::new(seed, vec![1.0, 25.0])
                .fine()
                .max_beings(2_200),
        );
        report.print();
        assert_invariants(&report, 25.0, 120_000.0);
    }
}

/// Century curve: agriculture and the first institutions should appear, and
/// the deadlock that used to stop every village at seven technologies must be
/// gone. Heavy release sweep (~3-4 minutes), hence ignored.
#[test]
#[ignore = "long-run balance sweep; run with --ignored --nocapture"]
fn balance_century_curve() {
    let mut reports = Vec::new();
    for seed in [0xB41A_0021, 0xB41A_0022] {
        let report = run(&RunConfig::new(seed, vec![1.0, 25.0, 100.0]).max_beings(2_200));
        report.print();
        assert_invariants(&report, 100.0, 240_000.0);
        reports.push(report);
    }
    // At least one seed should have advanced past stone-and-fire by a century.
    assert!(
        reports
            .iter()
            .any(|r| r.samples.last().map(|s| s.era) >= Some(TechEra::Agriculture)),
        "no seed escaped the Stone Age in 100 years: {:?}",
        reports
            .iter()
            .map(|r| r.samples.last().map(|s| s.era))
            .collect::<Vec<_>>()
    );
}

/// Three-century curve: founding -> agriculture -> industry -> space. Heavy
/// release sweep (~5 minutes for one seed), hence ignored.
#[test]
#[ignore = "long-run balance sweep; run with --ignored --nocapture"]
fn balance_three_centuries() {
    let mut reports = Vec::new();
    for seed in [0xB41A_0031] {
        let report = run(
            &RunConfig::new(seed, vec![1.0, 25.0, 100.0, 300.0]).max_beings(2_200),
        );
        report.print();
        assert_invariants(&report, 300.0, 330_000.0);
        reports.push(report);
    }

    // Long-run arc: by three centuries a village with people and stored food
    // must have built real institutions, and the whole 22-node DAG must not
    // already be exhausted by the quarter-century mark.
    for r in &reports {
        let early = r.samples.iter().find(|s| (s.year - 25.0).abs() < 0.75);
        if let Some(s) = early {
            assert!(
                s.techs < TechId::COUNT,
                "seed {:#x}: completed all {} technologies within {:.0} years",
                r.seed,
                TechId::COUNT,
                s.year
            );
        }
    }
    assert!(
        reports
            .iter()
            .any(|r| r.samples.last().map(|s| s.era) >= Some(TechEra::WritingAndSchools)),
        "no seed reached an institutional era in 300 years: {:?}",
        reports
            .iter()
            .map(|r| r.samples.last().map(|s| (s.era, s.techs)))
            .collect::<Vec<_>>()
    );
}
