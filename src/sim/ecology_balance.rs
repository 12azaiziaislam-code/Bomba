//! Multi-seed long-run ecology harness.
//!
//! The existing [`balance_checks`](crate::sim::balance_checks) module follows
//! the civilizational curve but samples only total population and food. This
//! harness drives the same high-speed, LOD-aware `Simulation::advance` path and
//! records the living world: humans, livestock, farms, wild prey, predators,
//! species extinctions, deaths by cause and stored food.
//!
//! Long runs are deterministic (fixed seeds, fresh worlds, no persistence or
//! GPU), headless, and bounded by a frame guard. The century sweep is ignored
//! by default because it costs minutes; run it with:
//!
//! ```text
//! cargo test --release ecology -- --ignored --nocapture
//! ```
//!
//! The harness does not spawn animals or food to rescue a run. Founder rescue
//! can be enabled for comparison, but the default is off and any rescue is
//! reported as a failure so a green run proves the ecology held on its own.

use crate::sim::beings::DeathCounts;
use crate::sim::civilization::BuildingKind;
use crate::sim::economy::money_to_units;
use crate::sim::fauna::Species;
use crate::sim::Simulation;

/// Hard bounds for a harness run. These keep a test from accidentally asking
/// for a thousand-year sweep or a world larger than the shipped budget.
pub const MIN_YEARS: f64 = 1.0;
pub const MAX_YEARS: f64 = 200.0;
pub const MIN_MAX_BEINGS: usize = 64;
pub const MAX_MAX_BEINGS: usize = 2_200;
pub const MAX_FRAMES: u64 = 20_000;

/// One sampled point on the living-world curve.
#[derive(Clone, Debug)]
pub struct EcologySample {
    pub year: f64,
    pub humans: usize,
    pub active_humans: usize,
    pub tribes: usize,
    pub settlements: usize,
    pub food: f32,
    pub livestock_heads: u32,
    pub livestock_herds: usize,
    pub livestock_health: f32,
    pub livestock_hunger: f32,
    pub barn_grain: f32,
    pub barn_feed: f32,
    pub pasture_biomass: f32,
    pub farms: usize,
    pub wild_prey: usize,
    pub predators: usize,
    pub species: [u32; 14],
    pub human_births: u64,
    pub human_deaths: u64,
    pub fauna_births: u64,
    pub fauna_deaths: u64,
    pub predation_kills: u64,
    pub founder_rescues: u64,
    pub extinction_reboots: u64,
    pub deaths: DeathCounts,
    pub biomass: f32,
    /// Highest smoothed annual basket inflation in any settlement. The price
    /// book itself is bounded, so a runaway value means a genuine economy bug.
    pub inflation_max: f32,
    /// Mean annual basket inflation across settlements.
    pub inflation_mean: f32,
    /// Highest basket price index (1.0 = reference prices).
    pub cpi_max: f32,
    /// Coin in circulation across every ledger account, in wealth units.
    pub money_supply: f32,
    pub treasuries: f32,
    pub firms: usize,
    pub bankruptcies: u64,
    pub firm_defaults: u64,
    /// Live wars (not the cumulative declaration count).
    pub active_wars: usize,
    pub wars_declared: u64,
    pub peace_treaties: u64,
    pub combat_deaths: u64,
    /// Age of the oldest still-active war, in simulated years.
    pub longest_war_years: f64,
    pub faith_movements: usize,
    pub faith_festivals: u64,
    pub faith_adherents: usize,
    pub faith_identity_max: f32,
    /// Cumulative movements founded (0 means faith never emerged).
    pub faith_founded: u64,
    /// Completed schools, clinics, markets, barns, workshops and labs.
    pub institutional_buildings: usize,
    pub space_colonies: usize,
    pub launches: u64,
    pub non_finite: bool,
}

impl EcologySample {
    pub fn wild_total(&self) -> usize {
        self.wild_prey + self.predators
    }

    /// A wild species counts as present only when at least one individual is
    /// alive. `Deer` alone is enough for the acceptance gate.
    pub fn living_wild_species(&self) -> usize {
        self.species.iter().filter(|&&n| n > 0).count()
    }

    /// A stable institution is either a completed civic building or a living
    /// faith movement with real adherents. Both are funded, staffed world
    /// state; neither is granted by the harness.
    pub fn stable_institutions(&self) -> usize {
        self.institutional_buildings + self.faith_movements
    }

    pub fn row(&self) -> String {
        format!(
            "yr {:>5.1} | humans {:>4} ({:>3} active) | tribes {:>2} | food {:>6.0} \
             | stock {:>3} in {:>2} herds (h {:.2} hun {:.2}) | barn {:.0}g {:.0}f | pasture {:.2} \
             | farms {:>2} | prey {:>5} | pred {:>4} \
             | births {} / deaths {} | rescues {}",
            self.year,
            self.humans,
            self.active_humans,
            self.tribes,
            self.food,
            self.livestock_heads,
            self.livestock_herds,
            self.livestock_health,
            self.livestock_hunger,
            self.barn_grain,
            self.barn_feed,
            self.pasture_biomass,
            self.farms,
            self.wild_prey,
            self.predators,
            self.human_births,
            self.human_deaths,
            self.founder_rescues,
        )
    }

    pub fn detail_row(&self) -> String {
        format!(
            "        | economy: inflation max {:+.0}% mean {:+.0}% | cpi {:.2} | coin {:.0} \
             | treas {:.0} | firms {:>2} | bankrupt {} defaults {} | wars {} live / {} declared / {} peace \
             | oldest war {:.1}y | combat deaths {} | faith {} mov {} adh {} fest | identity {:.2} \
             | institutions {:>2} | space {} colonies / {} launches",
            self.inflation_max * 100.0,
            self.inflation_mean * 100.0,
            self.cpi_max,
            self.money_supply,
            self.treasuries,
            self.firms,
            self.bankruptcies,
            self.firm_defaults,
            self.active_wars,
            self.wars_declared,
            self.peace_treaties,
            self.longest_war_years,
            self.combat_deaths,
            self.faith_movements,
            self.faith_adherents,
            self.faith_festivals,
            self.faith_identity_max,
            self.institutional_buildings,
            self.space_colonies,
            self.launches,
        )
    }
}

/// Deterministic inputs for one harness run.
#[derive(Clone, Debug)]
pub struct EcologyConfig {
    pub seed: u64,
    pub years: f64,
    pub max_beings: usize,
    /// Sample cadence in simulated years. The final year is always sampled.
    pub sample_every_years: f64,
    /// Keep the last-resort wildlife founder spawn. Off for honest acceptance
    /// runs; on only to diagnose whether a rescue is masking a collapse.
    pub founder_rescue: bool,
}

impl EcologyConfig {
    pub fn new(seed: u64, years: f64) -> Self {
        Self {
            seed,
            years,
            max_beings: 260,
            sample_every_years: 5.0,
            founder_rescue: false,
        }
    }

    pub fn max_beings(mut self, max_beings: usize) -> Self {
        self.max_beings = max_beings;
        self
    }

    pub fn sample_every(mut self, years: f64) -> Self {
        self.sample_every_years = years;
        self
    }

    pub fn founder_rescue(mut self, enabled: bool) -> Self {
        self.founder_rescue = enabled;
        self
    }

    /// Err explains the first out-of-bounds field. Every long run goes through
    /// this so a typo cannot launch an unbounded sweep.
    pub fn validate(&self) -> Result<(), String> {
        if !self.years.is_finite() || !(MIN_YEARS..=MAX_YEARS).contains(&self.years) {
            return Err(format!(
                "years must be finite and in [{MIN_YEARS}, {MAX_YEARS}], got {}",
                self.years
            ));
        }
        if !(MIN_MAX_BEINGS..=MAX_MAX_BEINGS).contains(&self.max_beings) {
            return Err(format!(
                "max_beings must be in [{MIN_MAX_BEINGS}, {MAX_MAX_BEINGS}], got {}",
                self.max_beings
            ));
        }
        if !self.sample_every_years.is_finite() || self.sample_every_years <= 0.0 {
            return Err(format!(
                "sample cadence must be finite and positive, got {}",
                self.sample_every_years
            ));
        }
        if self.sample_every_years > self.years {
            return Err(format!(
                "sample cadence {} is longer than the {} year run",
                self.sample_every_years, self.years
            ));
        }
        Ok(())
    }
}

/// Whole-run result plus a human-readable verdict.
#[derive(Clone, Debug)]
pub struct EcologyReport {
    pub config: EcologyConfig,
    pub samples: Vec<EcologySample>,
    pub elapsed_ms: f64,
    pub frames: u64,
    /// Real reasons the run did not keep a living world; empty means pass.
    pub failures: Vec<String>,
    /// Observations that are useful but do not fail a run on their own.
    pub notes: Vec<String>,
}

impl EcologyReport {
    pub fn final_sample(&self) -> Option<&EcologySample> {
        self.samples.last()
    }

    pub fn passed(&self) -> bool {
        self.failures.is_empty() && !self.samples.is_empty()
    }

    pub fn print(&self) {
        println!(
            "\n=== Ecology balance | seed {:#x} | {:.0} years | {} frames | {:.0} ms | {} ===",
            self.config.seed,
            self.config.years,
            self.frames,
            self.elapsed_ms,
            if self.passed() { "PASS" } else { "FAIL" }
        );
        for s in &self.samples {
            println!("{}", s.row());
            println!("{}", s.detail_row());
        }
        if let Some(s) = self.final_sample() {
            let species: Vec<String> = Species::ALL
                .iter()
                .enumerate()
                .filter(|(_, sp)| s.species[sp.index()] > 0)
                .map(|(_, sp)| format!("{:?} {}", sp, s.species[sp.index()]))
                .collect();
            println!(
                "  wild species: {} | fauna births {} deaths {} predation {} | extinct {}",
                if species.is_empty() {
                    "none".to_string()
                } else {
                    species.join(", ")
                },
                s.fauna_births,
                s.fauna_deaths,
                s.predation_kills,
                s.extinction_reboots,
            );
            println!(
                "  human deaths: old {} starv {} pred {} dis {} wound {} bleed {} inf {} shock {} disaster {} combat {} unknown {}",
                s.deaths.old_age,
                s.deaths.starvation,
                s.deaths.predation,
                s.deaths.disease,
                s.deaths.wound,
                s.deaths.bleeding,
                s.deaths.infection,
                s.deaths.shock,
                s.deaths.disaster,
                s.deaths.combat,
                s.deaths.unknown,
            );
        }
        for n in &self.notes {
            println!("  note: {n}");
        }
        for f in &self.failures {
            println!("  FAIL: {f}");
        }
    }
}

fn count_species(sim: &Simulation) -> [u32; 14] {
    let mut counts = [0u32; 14];
    for &sp in &sim.fauna.species {
        counts[sp.index()] += 1;
    }
    counts
}

fn sample(sim: &Simulation) -> EcologySample {
    let mut food = 0.0_f32;
    let mut settlements = 0usize;
    let mut farms = 0usize;
    let mut institutional_buildings = 0usize;
    for t in &sim.civ.tribes {
        food += t.food_stock;
        if t.member_count >= 10 {
            settlements += 1;
        }
        farms += t.operational_buildings(BuildingKind::FarmPlot) as usize;
        institutional_buildings += t
            .buildings
            .iter()
            .filter(|b| {
                b.construction_left <= 0.0
                    && matches!(
                        b.kind,
                        BuildingKind::Barn
                            | BuildingKind::Clinic
                            | BuildingKind::Academy
                            | BuildingKind::Workshop
                            | BuildingKind::Lab
                            | BuildingKind::Market
                    )
            })
            .count();
    }
    let livestock_heads: u32 = sim.civ.agri.herds.iter().map(|h| h.head()).sum();
    let livestock_herds = sim.civ.agri.herds.len();
    let livestock_health = if livestock_herds > 0 {
        sim.civ.agri.herds.iter().map(|h| h.health).sum::<f32>() / livestock_herds as f32
    } else {
        0.0
    };
    let livestock_hunger = if livestock_herds > 0 {
        sim.civ.agri.herds.iter().map(|h| h.hunger).sum::<f32>() / livestock_herds as f32
    } else {
        0.0
    };
    let barn_grain: f32 = sim.civ.agri.barns.values().map(|b| b.grain).sum();
    let barn_feed: f32 = sim.civ.agri.barns.values().map(|b| b.feed).sum();
    let pasture_biomass = if livestock_herds > 0 {
        sim.civ
            .agri
            .herds
            .iter()
            .map(|h| sim.planet.biomass[sim.planet.idx_at(h.x, h.y)])
            .sum::<f32>()
            / livestock_herds as f32
    } else {
        0.0
    };
    let species = count_species(sim);
    let wild_prey = Species::ALL
        .iter()
        .filter(|sp| sp.is_herbivore_prey())
        .map(|sp| species[sp.index()] as usize)
        .sum();
    let predators = Species::ALL
        .iter()
        .filter(|sp| sp.is_predator())
        .map(|sp| species[sp.index()] as usize)
        .sum();

    let mut inflation_max = 0.0_f32;
    let mut inflation_sum = 0.0_f32;
    let mut cpi_max = 0.0_f32;
    let mut treasury_sum = 0.0_f32;
    let mut tracked_tribes = 0usize;
    for t in sim.civ.economy.tribes.values() {
        inflation_max = inflation_max.max(t.inflation);
        inflation_sum += t.inflation;
        cpi_max = cpi_max.max(t.cpi);
        treasury_sum += money_to_units(sim.civ.economy.ledger.balance(
            crate::sim::economy::AccountId::Treasury(t.tribe_id),
        ));
        tracked_tribes += 1;
    }
    let inflation_mean = if tracked_tribes > 0 {
        inflation_sum / tracked_tribes as f32
    } else {
        0.0
    };
    let money_supply = money_to_units(sim.civ.economy.ledger.total());
    let econ_stats = sim.civ.economy.stats;
    let active_wars = sim.conflict.wars.iter().filter(|w| w.active).count();
    let longest_war_years = sim
        .conflict
        .wars
        .iter()
        .filter(|w| w.active)
        .map(|w| (sim.years() - w.started_year).max(0.0))
        .fold(0.0_f64, f64::max);
    let faith_movements = sim.civ.faith.movements.len();
    let faith_adherents = sim
        .civ
        .faith
        .movements
        .iter()
        .map(|m| m.adherent_count())
        .sum();
    let faith_identity_max = sim
        .civ
        .faith
        .tribes
        .iter()
        .map(|t| t.identity)
        .fold(0.0_f32, f32::max);

    let mut non_finite = !food.is_finite()
        || !sim.elapsed_days.is_finite()
        || !sim.planet.total_biomass.is_finite()
        || !livestock_health.is_finite()
        || !inflation_max.is_finite()
        || !inflation_mean.is_finite()
        || !cpi_max.is_finite()
        || !money_supply.is_finite()
        || !longest_war_years.is_finite();
    non_finite |= sim.fauna.energy.iter().any(|v| !v.is_finite())
        || sim.fauna.health.iter().any(|v| !v.is_finite())
        || sim.fauna.x.iter().any(|v| !v.is_finite())
        || sim.fauna.y.iter().any(|v| !v.is_finite());
    non_finite |= sim
        .civ
        .agri
        .herds
        .iter()
        .any(|h| !h.health.is_finite() || !h.hunger.is_finite() || !h.disease.is_finite());
    non_finite |= sim
        .civ
        .agri
        .fields
        .iter()
        .any(|f| !f.health.is_finite() || !f.growth.is_finite());
    non_finite |= sim
        .beings
        .energy
        .iter()
        .any(|v| !v.is_finite())
        || sim.beings.x.iter().any(|v| !v.is_finite());

    EcologySample {
        year: sim.years(),
        humans: sim.beings.len(),
        active_humans: sim.beings.active_len(),
        tribes: sim.civ.tribes.len(),
        settlements,
        food,
        livestock_heads,
        livestock_herds,
        livestock_health,
        livestock_hunger,
        barn_grain,
        barn_feed,
        pasture_biomass,
        farms,
        wild_prey,
        predators,
        species,
        human_births: sim.beings.total_births,
        human_deaths: sim.beings.total_deaths,
        fauna_births: sim.fauna.total_births,
        fauna_deaths: sim.fauna.total_deaths,
        predation_kills: sim.fauna.total_predation_kills,
        founder_rescues: sim.fauna.founder_rescues,
        extinction_reboots: sim.beings.extinction_reboots,
        deaths: sim.beings.death_counts,
        biomass: sim.planet.total_biomass as f32,
        inflation_max,
        inflation_mean,
        cpi_max,
        money_supply,
        treasuries: treasury_sum,
        firms: sim.civ.economy.firms.len(),
        bankruptcies: econ_stats.bankruptcies,
        firm_defaults: econ_stats.loan_defaults,
        active_wars,
        wars_declared: sim.conflict.total_wars_declared,
        peace_treaties: sim.conflict.total_peace_treaties,
        combat_deaths: sim.conflict.total_combat_deaths,
        longest_war_years,
        faith_movements,
        faith_festivals: sim.civ.faith.total_festivals,
        faith_adherents,
        faith_identity_max,
        faith_founded: sim.civ.faith.total_movements,
        institutional_buildings,
        space_colonies: sim.space.colonies.len(),
        launches: sim.space.total_launches,
        non_finite,
    }
}

/// Per-sample invariants that must hold in any living world.
fn check_sample(s: &EcologySample, failures: &mut Vec<String>) {
    if s.non_finite {
        failures.push(format!("year {:.1}: non-finite world value", s.year));
    }
    if s.humans > 0 && s.active_humans == 0 {
        failures.push(format!(
            "year {:.1}: {} humans alive but the LOD active set is empty",
            s.year, s.humans
        ));
    }
    if s.food < 0.0 {
        failures.push(format!("year {:.1}: negative stored food {:.2}", s.year, s.food));
    }
    if s.money_supply < 0.0 {
        failures.push(format!(
            "year {:.1}: negative coin supply {:.2}",
            s.year, s.money_supply
        ));
    }
    if s.inflation_max > 4.0 {
        failures.push(format!(
            "year {:.1}: hyperinflation ({:.0}% annual, cpi {:.2})",
            s.year,
            s.inflation_max * 100.0,
            s.cpi_max
        ));
    }
    if s.longest_war_years > 5.0 {
        failures.push(format!(
            "year {:.1}: a war has been active for {:.1} years",
            s.year, s.longest_war_years
        ));
    }
    if s.livestock_heads > 0 && s.livestock_health < 0.0 {
        failures.push(format!(
            "year {:.1}: negative mean livestock health {:.2}",
            s.year, s.livestock_health
        ));
    }
    if s.humans > 10_000 {
        failures.push(format!(
            "year {:.1}: {} humans exceeded the hard cap",
            s.year, s.humans
        ));
    }
}

/// Run one fixed-seed world and sample its ecology.
pub fn run(config: &EcologyConfig) -> EcologyReport {
    if let Err(err) = config.validate() {
        panic!("invalid ecology config: {err}");
    }
    let mut sim = Simulation::new_fresh(config.seed);
    sim.cpu_pressure = 0.0;
    sim.max_beings = config.max_beings;
    sim.fauna.founder_rescue = config.founder_rescue;

    let started = std::time::Instant::now();
    let target_days = config.years * 365.25;
    let start = sim.elapsed_days;
    let mut frames = 0u64;
    let mut samples = Vec::new();
    let mut last_sampled_year = f64::NEG_INFINITY;
    let mut guard_tripped = false;

    while sim.elapsed_days - start < target_days - 1e-9 {
        let remaining = (target_days - (sim.elapsed_days - start)).max(0.05);
        // One simulated year per frame is the same fast-forward envelope the
        // 50-year scenario uses. The adaptive substep clamp still runs every
        // subsystem on one shared dt.
        let step_days = remaining.min(365.25);
        sim.time_scale = step_days / 0.05;
        sim.cpu_pressure = 0.0;
        if let Some(t) = sim
            .civ
            .tribes
            .iter()
            .max_by_key(|t| (t.member_count, std::cmp::Reverse(t.id)))
        {
            sim.beings.cognition_focus = (t.center_x, t.center_y, 140.0);
        }
        sim.advance(0.05);
        frames += 1;
        if frames > MAX_FRAMES {
            guard_tripped = true;
            break;
        }
        let year = sim.years();
        if year - last_sampled_year >= config.sample_every_years - 1e-9 {
            samples.push(sample(&sim));
            last_sampled_year = year;
        }
    }

    let final_year = sim.years();
    if last_sampled_year < final_year - 1e-9 {
        samples.push(sample(&sim));
    }

    let mut failures = Vec::new();
    let mut notes = Vec::new();
    if guard_tripped {
        failures.push(format!("run exceeded the {MAX_FRAMES} frame guard"));
    }
    if samples.is_empty() {
        failures.push("no sample was produced".to_string());
    }
    for s in &samples {
        check_sample(s, &mut failures);
    }
    if let Some(s) = samples.last() {
        if s.humans == 0 {
            failures.push(format!("humans went extinct by year {:.1}", s.year));
        }
        if s.tribes == 0 {
            failures.push(format!("no village survived to year {:.1}", s.year));
        }
        // Livestock and a standing settlement are only required once the run
        // is long enough for agriculture to be researched. A three-year smoke
        // run legitimately has neither yet.
        if config.years >= 25.0 {
            if s.livestock_heads == 0 {
                failures.push(format!("livestock went extinct by year {:.1}", s.year));
            }
            if s.settlements == 0 {
                failures.push(format!(
                    "no settlement with at least ten people remained in year {:.1}",
                    s.year
                ));
            }
        }
        if s.living_wild_species() == 0 {
            failures.push(format!("every wild species went extinct by year {:.1}", s.year));
        }
        if config.years >= 50.0 && s.stable_institutions() == 0 {
            failures.push(format!(
                "no stable institution (civic building or faith movement) survived to year {:.1}",
                s.year
            ));
        }
        if s.founder_rescues > 0 {
            failures.push(format!(
                "wildlife founder rescue spawned {} animals (free spawn)",
                s.founder_rescues
            ));
        }
        if s.extinction_reboots > 0 {
            failures.push(format!(
                "the human extinction nursery was used {} times",
                s.extinction_reboots
            ));
        }
        if s.predators == 0 {
            notes.push(format!("predators extinct by year {:.1}", s.year));
        }
        if s.livestock_heads == 0 {
            notes.push(format!("no livestock in year {:.1}", s.year));
        }
        if s.faith_movements == 0 && s.faith_founded > 0 {
            notes.push(format!(
                "every faith movement had ended by year {:.1} ({} were founded)",
                s.year, s.faith_founded
            ));
        }
        if s.deaths.unknown > 0 {
            notes.push(format!(
                "{} deaths with no physical cause by year {:.1}",
                s.deaths.unknown, s.year
            ));
        }
        if s.bankruptcies > 0 {
            notes.push(format!(
                "{} firm bankruptcies by year {:.1}",
                s.bankruptcies, s.year
            ));
        }
        if s.space_colonies > 0 {
            notes.push(format!(
                "{} space colonies and {} launches by year {:.1}",
                s.space_colonies, s.launches, s.year
            ));
        }
    }

    EcologyReport {
        config: config.clone(),
        samples,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        frames,
        failures,
        notes,
    }
}

/// Run several seeds and print every report. Returns `(report, passed)`.
pub fn run_seeds(config: &EcologyConfig, seeds: &[u64]) -> Vec<(EcologyReport, bool)> {
    seeds
        .iter()
        .map(|&seed| {
            let mut c = config.clone();
            c.seed = seed;
            let report = run(&c);
            report.print();
            let passed = report.passed();
            (report, passed)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ecology_config_is_bounded() {
        let sane = EcologyConfig::new(0xEC01, 100.0);
        assert!(sane.validate().is_ok());
        assert!(EcologyConfig::new(0xEC01, 0.0).validate().is_err());
        assert!(EcologyConfig::new(0xEC01, MAX_YEARS + 1.0).validate().is_err());
        assert!(EcologyConfig::new(0xEC01, f64::NAN).validate().is_err());
        assert!(EcologyConfig::new(0xEC01, 10.0)
            .max_beings(8)
            .validate()
            .is_err());
        assert!(EcologyConfig::new(0xEC01, 10.0)
            .max_beings(MAX_MAX_BEINGS + 1)
            .validate()
            .is_err());
        assert!(EcologyConfig::new(0xEC01, 10.0)
            .sample_every(0.0)
            .validate()
            .is_err());
        assert!(EcologyConfig::new(0xEC01, 10.0)
            .sample_every(11.0)
            .validate()
            .is_err());
    }

    #[test]
    fn ecology_report_exists_and_is_deterministic() {
        let config = EcologyConfig::new(0xEC02, 2.0)
            .max_beings(260)
            .sample_every(1.0);
        let a = run(&config);
        let b = run(&config);
        a.print();
        assert!(!a.samples.is_empty(), "a short run must produce a report");
        assert_eq!(a.samples.len(), b.samples.len(), "sample count diverged");
        assert_eq!(a.frames, b.frames, "frame count diverged");
        for (x, y) in a.samples.iter().zip(b.samples.iter()) {
            assert_eq!(x.humans, y.humans, "human population is not deterministic");
            assert_eq!(x.active_humans, y.active_humans, "active LOD set diverged");
            assert_eq!(x.livestock_heads, y.livestock_heads, "livestock diverged");
            assert_eq!(x.species, y.species, "wild species counts diverged");
            assert_eq!(x.human_births, y.human_births, "births diverged");
            assert_eq!(x.human_deaths, y.human_deaths, "deaths diverged");
            assert_eq!(x.institutional_buildings, y.institutional_buildings);
            assert_eq!(x.faith_movements, y.faith_movements);
            assert_eq!(x.faith_founded, y.faith_founded);
            assert_eq!(x.active_wars, y.active_wars);
            assert_eq!(x.wars_declared, y.wars_declared);
            assert_eq!(x.space_colonies, y.space_colonies);
            assert_eq!(x.bankruptcies, y.bankruptcies);
            assert!(!x.non_finite && !y.non_finite, "non-finite value in short run");
        }
        for s in &a.samples {
            assert!(s.food.is_finite());
            assert!(s.livestock_health.is_finite());
            assert!(s.biomass.is_finite());
            assert!(s.inflation_max.is_finite());
            assert!(s.inflation_mean.is_finite());
            assert!(s.cpi_max.is_finite());
            assert!(s.money_supply.is_finite());
            assert!(s.longest_war_years.is_finite());
            assert!(s.humans <= config.max_beings + sim_human_slack());
        }
    }

    fn sim_human_slack() -> usize {
        // Statistical cohorts can add rows between reconcile passes; the hard
        // cap is enforced by max_beings but a frame may briefly overshoot by
        // the transition budget. Keep this generous but bounded.
        512
    }

    #[test]
    fn ecology_three_years_keeps_a_living_world() {
        let report = run(
            &EcologyConfig::new(0xEC03, 3.0)
                .max_beings(260)
                .sample_every(1.0),
        );
        report.print();
        assert!(!report.samples.is_empty());
        let last = report.final_sample().unwrap();
        assert!(last.humans > 0, "humans must still be alive after 3 years");
        assert!(last.tribes > 0, "a village must exist after 3 years");
        assert!(
            report.failures.is_empty(),
            "short ecology run failed: {:?}",
            report.failures
        );
    }

    /// Targeted balance check: once agriculture and real farm land exist, the
    /// first livestock herd must not sicken or starve out.
    #[test]
    fn ecology_first_agriculture_keeps_livestock() {
        let report = run(
            &EcologyConfig::new(0x5CA7_1001, 50.0)
                .max_beings(260)
                .sample_every(10.0),
        );
        report.print();
        let last = report.final_sample().expect("50-year sample");
        assert!(
            last.livestock_heads > 0,
            "livestock starved or sickened out in the first agricultural generation"
        );
        assert!(
            last.livestock_health > 0.4,
            "livestock condition collapsed to {:.2}",
            last.livestock_health
        );
    }

    /// The acceptance sweep: three fixed seeds, 200 years each, with humans,
    /// livestock, wildlife and at least one stable institution alive at the
    /// end. Founder rescue and the extinction nursery stay off, so any rescue
    /// is reported as a failure. Ignored by default because it is a
    /// multi-minute release test.
    #[test]
    #[ignore = "200-year ecology sweep; run with --ignored --nocapture"]
    fn ecology_two_hundred_year_three_seeds() {
        let seeds = [0x5CA7_1001, 0x5CA7_1002, 0x5CA7_1003];
        let results = run_seeds(
            &EcologyConfig::new(0, 200.0)
                .max_beings(260)
                .sample_every(10.0),
            &seeds,
        );
        let failures: Vec<String> = results
            .iter()
            .filter(|(_, passed)| !passed)
            .map(|(r, _)| format!("{:#x}: {:?}", r.config.seed, r.failures))
            .collect();
        assert!(
            results.iter().filter(|(_, passed)| *passed).count() >= 3,
            "fewer than three seeds kept humans, livestock, wildlife and an institution for 200 years"
        );
        assert!(failures.is_empty(), "failing ecology seeds: {failures:?}");
    }
}
