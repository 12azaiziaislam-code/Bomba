//! Regional statistical cohorts for off-camera life.
//!
//! The world is split into a fixed grid of coarse regions (80x80 tiles by
//! default).  Entities that leave the camera focus are *parked* in a regional
//! cohort and are no longer processed by the per-agent neural simulation.
//! Their aggregate births, deaths, migration, energy and production continue
//! to be simulated at a much lower frequency.
//!
//! The cohort is deliberately deterministic: all rates are closed-form,
//! accumulators are per region, and the order in which regions are updated is
//! a stable round-robin with a dirty-region priority queue.  Only a bounded
//! number of regions is processed per tick, so one frame can never spend an
//! unbounded amount of time catching up the whole map.
//!
//! The [`BeingsWorld`](crate::sim::beings::BeingsWorld) and
//! [`FaunaWorld`](crate::sim::fauna::FaunaWorld) keep their normal arrays and
//! partition them into an active prefix and a dormant suffix.  A dormant
//! record is still counted by `len()` (so `active + dormant` is conserved),
//! but only the cohort simulation touches its statistics.  When it enters the
//! focus again it is hydrated from the cohort aggregate, so the same being is
//! never counted twice.

use crate::sim::planet::{Planet, GRID_H, GRID_W};
use std::collections::VecDeque;
use std::time::Instant;

/// Horizontal number of coarse cohort regions.
pub const COHORT_COLS: usize = 16;
/// Vertical number of coarse cohort regions.
pub const COHORT_ROWS: usize = 8;
/// Total coarse regions on the surface map.
pub const COHORT_REGIONS: usize = COHORT_COLS * COHORT_ROWS;
/// Width of a cohort region in tiles.
pub const REGION_TILE_W: usize = GRID_W / COHORT_COLS;
/// Height of a cohort region in tiles.
pub const REGION_TILE_H: usize = GRID_H / COHORT_ROWS;
/// Cap on migration events buffered between world drains.
pub const MAX_PENDING_MIGRATIONS: usize = 64;
/// Sentienie value stored in a being/fauna LOD map for fully simulated agents.
pub const ACTIVE_REGION: u16 = u16::MAX;

/// Which population a cohort layer represents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CohortKind {
    Beings,
    FaunaHerbivore,
    FaunaPredator,
    FaunaOther,
    Buildings,
}

impl CohortKind {
    /// Base per-capita rates per simulated day: (births, deaths).
    pub fn rates(self) -> (f32, f32) {
        match self {
            CohortKind::Beings => (0.0040, 0.0006),
            CohortKind::FaunaHerbivore => (0.0180, 0.0110),
            CohortKind::FaunaPredator => (0.0060, 0.0070),
            CohortKind::FaunaOther => (0.0040, 0.0030),
            CohortKind::Buildings => (0.0, 0.0),
        }
    }

    /// Coarse resource production per capita per day.  This is aggregate
    /// "off-camera work" (gathering, grazing, manufacturing) rather than a
    /// transaction against any particular tile.
    pub fn production_rate(self) -> f32 {
        match self {
            CohortKind::Beings => 0.050,
            CohortKind::FaunaHerbivore => 0.030,
            CohortKind::FaunaPredator => 0.010,
            CohortKind::FaunaOther => 0.008,
            CohortKind::Buildings => 0.020,
        }
    }

    /// How often this layer is refreshed.  Beings refresh more often than
    /// wildlife because their economy is queried by civilization telemetry.
    pub fn default_interval_days(self) -> f64 {
        match self {
            CohortKind::Beings => 3.0,
            CohortKind::FaunaHerbivore => 2.0,
            CohortKind::FaunaPredator => 3.0,
            CohortKind::FaunaOther => 4.0,
            CohortKind::Buildings => 6.0,
        }
    }
}

/// A single regional cohort cell.
///
/// `population` is authoritative for the number of parked entities in that
/// region.  Totals are cumulative over the lifetime of the layer.
#[derive(Clone, Debug, Default)]
pub struct CohortCell {
    pub population: u32,
    /// Cumulative live births aggregated in this region.
    pub births: u64,
    /// Cumulative deaths aggregated in this region.
    pub deaths: u64,
    pub migration_in: u64,
    pub migration_out: u64,
    /// Aggregate harvest/production since the layer was created.
    pub production: f64,
    /// Mean normalised energy in [0, 1].
    pub energy: f32,
    /// Mean age in simulated days.
    pub age: f32,
    /// Estimated population capacity of this region (cohort individuals).
    pub capacity: f32,
    /// Fraction of the region that is dry land.
    pub land_fraction: f32,
    /// Completed structures (only used by the buildings layer).
    pub structures: u32,
    /// Residents living in those structures.
    pub residents: u32,
    /// Total simulated days elapsed for this cell.
    pub simulated_days: f64,
    pub last_update_day: f64,
    /// Fractional birth/death accumulators keep integer counts deterministic.
    pub birth_accumulator: f32,
    pub death_accumulator: f32,
    /// The most recent update produced a population change.
    pub changed: bool,
}

impl CohortCell {
    #[inline]
    pub fn density(&self) -> f32 {
        if self.capacity <= 0.0 {
            0.0
        } else {
            (self.population as f32 / self.capacity).clamp(0.0, 1.0)
        }
    }
}

/// Summary of one multi-layer cohort update.
#[derive(Clone, Copy, Debug, Default)]
pub struct CohortStepReport {
    pub updated_regions: usize,
    pub being_births: u64,
    pub being_deaths: u64,
    pub fauna_births: u64,
    pub fauna_deaths: u64,
    pub elapsed_ms: f32,
}

/// One layer of regional cohorts.  Beings, each fauna tier and buildings get
/// their own layer so their very different rates never contaminate one
/// another.
pub struct CohortLayer {
    pub kind: CohortKind,
    pub cells: Vec<CohortCell>,
    pub update_interval_days: f64,
    pub accumulator_days: f64,
    /// Hard per-update work bound.  Large maps process a slice of regions and
    /// use `last_update_day` to integrate the full elapsed time next time.
    pub max_regions_per_update: usize,
    pub cursor: usize,
    pub dirty: VecDeque<usize>,
    pub dirty_flags: Vec<bool>,
    /// Incremented only when demography/migration changes a target
    /// population.  Worlds use this to avoid rescanning every frame.
    pub demography_revision: u64,
    pub total_births: u64,
    pub total_deaths: u64,
    pub total_migration_in: u64,
    pub total_migration_out: u64,
    pub last_updated_regions: usize,
    /// Migration routes observed since the last world drain. Only the beings
    /// layer records these; other layers leave it empty.
    pub pending_migrations: Vec<((f32, f32), (f32, f32), u32, f64)>,
}

impl CohortLayer {
    pub fn new(kind: CohortKind) -> Self {
        let mut cells = Vec::with_capacity(COHORT_REGIONS);
        for r in 0..COHORT_REGIONS {
            let mut c = CohortCell::default();
            c.last_update_day = 0.0;
            c.capacity = estimated_region_capacity(r);
            cells.push(c);
        }
        Self {
            kind,
            cells,
            update_interval_days: kind.default_interval_days(),
            accumulator_days: 0.0,
            max_regions_per_update: 12,
            cursor: 0,
            dirty: VecDeque::new(),
            dirty_flags: vec![false; COHORT_REGIONS],
            demography_revision: 0,
            total_births: 0,
            total_deaths: 0,
            total_migration_in: 0,
            total_migration_out: 0,
            last_updated_regions: 0,
            pending_migrations: Vec::new(),
        }
    }

    pub fn mark_dirty(&mut self, region: usize) {
        if region < COHORT_REGIONS && !self.dirty_flags[region] {
            self.dirty_flags[region] = true;
            self.dirty.push_back(region);
        }
    }

    pub fn total_population(&self) -> u32 {
        self.cells.iter().map(|c| c.population).sum()
    }

    pub fn clear(&mut self) {
        for c in &mut self.cells {
            *c = CohortCell::default();
            c.capacity = 1.0;
        }
        self.accumulator_days = 0.0;
        self.dirty.clear();
        self.dirty_flags.fill(false);
        self.cursor = 0;
        self.total_births = 0;
        self.total_deaths = 0;
        self.total_migration_in = 0;
        self.total_migration_out = 0;
        self.last_updated_regions = 0;
        self.pending_migrations.clear();
        self.demography_revision = self.demography_revision.wrapping_add(1);
    }

    /// Admit one parked individual.  Used when a fully simulated agent leaves
    /// the camera focus.  It is *not* a birth; totals do not change.
    pub fn admit(&mut self, region: usize, energy_fraction: f32, age_days: f32) {
        if region >= COHORT_REGIONS {
            return;
        }
        let c = &mut self.cells[region];
        let n = c.population as f32;
        c.energy = ((c.energy * n + energy_fraction.clamp(0.0, 1.0)) / (n + 1.0)).clamp(0.0, 1.0);
        c.age = ((c.age * n + age_days.max(0.0)) / (n + 1.0)).clamp(0.0, 10_000.0);
        c.population = c.population.saturating_add(1);
        self.mark_dirty(region);
    }

    /// Remove one parked individual when it becomes fully simulated again.
    /// This is not a death; totals do not change.
    pub fn release(&mut self, region: usize) {
        if region >= COHORT_REGIONS {
            return;
        }
        let c = &mut self.cells[region];
        c.population = c.population.saturating_sub(1);
        self.mark_dirty(region);
    }

    /// Force a region target to a value (used when a global population cap
    /// prevents a statistical birth/immigration).
    pub fn align_population(&mut self, region: usize, population: u32) {
        if region >= COHORT_REGIONS {
            return;
        }
        let c = &mut self.cells[region];
        if c.population > population {
            c.migration_out = c
                .migration_out
                .saturating_add((c.population - population) as u64);
        } else if c.population < population {
            c.migration_in = c
                .migration_in
                .saturating_add((population - c.population) as u64);
        }
        c.population = population;
        self.demography_revision = self.demography_revision.wrapping_add(1);
    }

    /// Advance this layer.  Only a bounded number of regions is touched.
    /// Every touched region integrates the full `day - last_update_day`
    /// interval, so a region that waits several frames still advances at the
    /// correct long-run rate.
    pub fn advance(&mut self, planet: &Planet, day: f64, dt_days: f64, global_cap: u32) -> usize {
        if self.kind == CohortKind::Buildings || dt_days <= 0.0 {
            self.last_updated_regions = 0;
            return 0;
        }
        self.accumulator_days += dt_days.max(0.0);
        if self.accumulator_days + 1e-9 < self.update_interval_days {
            self.last_updated_regions = 0;
            return 0;
        }
        self.accumulator_days = 0.0;

        let budget = self.max_regions_per_update.clamp(1, COHORT_REGIONS).max(1);
        let mut processed = Vec::with_capacity(budget);
        let mut guard = 0usize;

        while processed.len() < budget && guard < COHORT_REGIONS * 2 {
            guard += 1;
            let region = if let Some(r) = self.dirty.pop_front() {
                self.dirty_flags[r] = false;
                r
            } else {
                let r = self.cursor % COHORT_REGIONS;
                self.cursor = (self.cursor + 1) % COHORT_REGIONS;
                r
            };
            if processed.contains(&region) {
                continue;
            }
            processed.push(region);

            let (land_fraction, mean_capacity, _mean_biomass) = planet.cohort_region_sample(region);
            let cell_dt = (day - self.cells[region].last_update_day).clamp(0.0, 64.0);
            if cell_dt <= 0.0 {
                self.cells[region].last_update_day = day;
                continue;
            }
            self.cells[region].land_fraction = land_fraction;
            self.cells[region].capacity = ((estimated_region_capacity(region)
                * (0.20 + 0.80 * land_fraction)
                * (0.30 + 0.70 * mean_capacity))
                .max(4.0))
            .min(20_000.0);

            let current_total = self.total_population();
            let room = global_cap.saturating_sub(current_total);
            let _ = self.advance_region_demography(region, cell_dt as f32, room);
            self.cells[region].last_update_day = day;
        }

        // Bounded migration pass over exactly the regions we touched.
        for &region in &processed {
            self.migrate_once(region, day);
        }

        self.last_updated_regions = processed.len();
        processed.len()
    }

    /// Advance a single region's demographics.  `room` is the number of new
    /// individuals the layer may add without exceeding its global cap.
    /// Returns `(births, deaths)` actually applied.
    pub fn advance_region_demography(
        &mut self,
        region: usize,
        dt_days: f32,
        room: u32,
    ) -> (u32, u32) {
        if region >= COHORT_REGIONS || dt_days <= 0.0 {
            return (0, 0);
        }
        let kind = self.kind;
        let (birth_rate, death_rate) = kind.rates();
        let c = &mut self.cells[region];
        let pop = c.population;
        if pop == 0 {
            c.energy = (c.energy + 0.02 * dt_days).min(1.0);
            c.age += dt_days;
            c.simulated_days += dt_days as f64;
            return (0, 0);
        }

        let capacity = c.capacity.max(1.0);
        let density = (pop as f32 / capacity).clamp(0.0, 1.0);
        let food = c.energy.clamp(0.0, 1.0);
        let births_f = pop as f32
            * birth_rate
            * dt_days
            * (0.45 + 0.55 * (1.0 - density))
            * (0.35 + 0.65 * food);
        let deaths_f =
            pop as f32 * death_rate * dt_days * (0.45 + 0.90 * density + (1.0 - food) * 0.25);

        c.birth_accumulator += births_f.max(0.0);
        c.death_accumulator += deaths_f.max(0.0);

        let mut births = c.birth_accumulator.floor() as u32;
        c.birth_accumulator -= births as f32;
        if births > room {
            births = room;
            // Do not let a capped region accumulate an unbounded birth debt.
            c.birth_accumulator = c.birth_accumulator.min(0.999);
        }
        let mut deaths = c.death_accumulator.floor() as u32;
        c.death_accumulator -= deaths as f32;
        deaths = deaths.min(pop.saturating_add(births));

        c.population = pop.saturating_add(births).saturating_sub(deaths);
        c.births = c.births.saturating_add(births as u64);
        c.deaths = c.deaths.saturating_add(deaths as u64);
        self.total_births = self.total_births.saturating_add(births as u64);
        self.total_deaths = self.total_deaths.saturating_add(deaths as u64);
        c.simulated_days += dt_days as f64;
        c.age += dt_days;
        // Relax energy towards a density-dependent equilibrium.  Overcrowded
        // regions are hungrier; abundant regions recover.
        let target_energy = (0.86 - 0.52 * density).clamp(0.10, 0.90);
        let relax = (0.18 * dt_days).clamp(0.0, 1.0);
        c.energy = (c.energy + (target_energy - c.energy) * relax).clamp(0.02, 1.0);
        c.production += c.population as f64 * kind.production_rate() as f64 * dt_days as f64;
        c.changed = births != 0 || deaths != 0;

        if births != 0 || deaths != 0 {
            self.demography_revision = self.demography_revision.wrapping_add(1);
        }
        (births, deaths)
    }

    fn migrate_once(&mut self, region: usize, _day: f64) {
        if self.kind == CohortKind::Buildings {
            return;
        }
        let pop = self.cells[region].population;
        let density = self.cells[region].density();
        if pop < 8 || density < 0.82 {
            return;
        }
        let dt_factor = self.cells[region].capacity.max(1.0);
        let movers = ((pop as f32 * 0.006 * dt_factor / 100.0).floor() as u32).max(1);
        let movers = movers.min(pop / 4).min(32);
        if movers == 0 {
            return;
        }

        let target = best_migration_target(&self.cells, region);
        let Some(target) = target else {
            return;
        };
        let target_pop = self.cells[target].population;
        let target_cap = self.cells[target].capacity.max(1.0);
        let target_room = ((target_cap - target_pop as f32).max(0.0) as u32).min(movers);
        if target_room == 0 {
            return;
        }
        self.cells[region].population = self.cells[region].population.saturating_sub(target_room);
        self.cells[region].migration_out = self.cells[region]
            .migration_out
            .saturating_add(target_room as u64);
        self.cells[target].population = self.cells[target].population.saturating_add(target_room);
        self.cells[target].migration_in = self.cells[target]
            .migration_in
            .saturating_add(target_room as u64);
        self.total_migration_out = self.total_migration_out.saturating_add(target_room as u64);
        self.total_migration_in = self.total_migration_in.saturating_add(target_room as u64);
        // Preserve the observable trace of this movement. Regions are coarse,
        // so a route is enough to draw a travelling cohort.
        if self.kind == CohortKind::Beings {
            if self.pending_migrations.len() >= MAX_PENDING_MIGRATIONS {
                self.pending_migrations.remove(0);
            }
            self.pending_migrations.push((
                cohort_region_center(region),
                cohort_region_center(target),
                target_room,
                _day / 365.25,
            ));
        }
        self.mark_dirty(target);
        self.demography_revision = self.demography_revision.wrapping_add(1);
    }
}

fn estimated_region_capacity(region: usize) -> f32 {
    // Default baseline before a Planet is sampled.  A region is 6400 tiles;
    // 0.075 individuals/tile is a deliberately small statistical density.
    let _ = region;
    (REGION_TILE_W * REGION_TILE_H) as f32 * 0.075
}

fn best_migration_target(cells: &[CohortCell], region: usize) -> Option<usize> {
    let col = region % COHORT_COLS;
    let row = region / COHORT_COLS;
    let mut candidates = [usize::MAX; 4];
    let mut n = 0usize;
    if col + 1 < COHORT_COLS {
        candidates[n] = region + 1;
        n += 1;
    }
    if col > 0 {
        candidates[n] = region - 1;
        n += 1;
    }
    if row + 1 < COHORT_ROWS {
        candidates[n] = region + COHORT_COLS;
        n += 1;
    }
    if row > 0 {
        candidates[n] = region - COHORT_COLS;
        n += 1;
    }
    let mut best = None;
    let mut best_room = 0.0_f32;
    for &cand in &candidates[..n] {
        let room = cells[cand].capacity.max(1.0) - cells[cand].population as f32;
        if room > best_room {
            best_room = room;
            best = Some(cand);
        }
    }
    best
}

/// Fauna tiers used by the shared cohort system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaunaTier {
    Herbivore,
    Predator,
    Other,
}

/// All regional cohort layers owned by the simulation.
pub struct CohortSystem {
    pub beings: CohortLayer,
    pub fauna_herbivores: CohortLayer,
    pub fauna_predators: CohortLayer,
    pub fauna_other: CohortLayer,
    pub buildings: CohortLayer,
    pub last_step_ms: f32,
    pub last_updated_regions: usize,
    pub region_budget: usize,
    buildings_last_day: f64,
}

impl Default for CohortSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl CohortSystem {
    pub fn new() -> Self {
        let mut buildings = CohortLayer::new(CohortKind::Buildings);
        buildings.max_regions_per_update = 0;
        Self {
            beings: CohortLayer::new(CohortKind::Beings),
            fauna_herbivores: CohortLayer::new(CohortKind::FaunaHerbivore),
            fauna_predators: CohortLayer::new(CohortKind::FaunaPredator),
            fauna_other: CohortLayer::new(CohortKind::FaunaOther),
            buildings,
            last_step_ms: 0.0,
            last_updated_regions: 0,
            region_budget: 12,
            buildings_last_day: -1e9,
        }
    }

    /// Take the migrations accumulated since the last call.
    pub fn drain_migrations(&mut self) -> Vec<((f32, f32), (f32, f32), u32, f64)> {
        std::mem::take(&mut self.beings.pending_migrations)
    }

    /// Set the per-layer region budget used by the next update.  Simulation
    /// lowers this when CPU pressure rises and raises it when there is room.
    pub fn set_region_budget(&mut self, budget: usize) {
        self.region_budget = budget.clamp(1, COHORT_REGIONS);
        self.beings.max_regions_per_update = self.region_budget;
        self.fauna_herbivores.max_regions_per_update = self.region_budget;
        self.fauna_predators.max_regions_per_update = self.region_budget;
        self.fauna_other.max_regions_per_update = self.region_budget;
    }

    pub fn being_population(&self) -> u32 {
        self.beings.total_population()
    }

    pub fn fauna_population(&self, tier: FaunaTier) -> u32 {
        self.fauna_layer(tier).total_population()
    }

    pub fn fauna_layer(&self, tier: FaunaTier) -> &CohortLayer {
        match tier {
            FaunaTier::Herbivore => &self.fauna_herbivores,
            FaunaTier::Predator => &self.fauna_predators,
            FaunaTier::Other => &self.fauna_other,
        }
    }

    pub fn fauna_layer_mut(&mut self, tier: FaunaTier) -> &mut CohortLayer {
        match tier {
            FaunaTier::Herbivore => &mut self.fauna_herbivores,
            FaunaTier::Predator => &mut self.fauna_predators,
            FaunaTier::Other => &mut self.fauna_other,
        }
    }

    pub fn admit_being(&mut self, region: usize, energy_fraction: f32, age_days: f32) {
        self.beings.admit(region, energy_fraction, age_days);
    }

    pub fn release_being(&mut self, region: usize) {
        self.beings.release(region);
    }

    pub fn admit_fauna(
        &mut self,
        tier: FaunaTier,
        region: usize,
        energy_fraction: f32,
        age_days: f32,
    ) {
        self.fauna_layer_mut(tier)
            .admit(region, energy_fraction, age_days);
    }

    pub fn release_fauna(&mut self, tier: FaunaTier, region: usize) {
        self.fauna_layer_mut(tier).release(region);
    }

    /// Reset all being cohort targets.  Used when a saved world is loaded
    /// without LOD metadata and every being becomes active again.
    pub fn reset_beings(&mut self) {
        self.beings.clear();
    }

    /// Advance the low-frequency layers.  Worlds reconcile their dormant
    /// records against these target populations after this call.
    pub fn step(
        &mut self,
        planet: &Planet,
        day: f64,
        dt_days: f64,
        max_beings: usize,
        max_fauna: usize,
    ) -> CohortStepReport {
        let t0 = Instant::now();
        let beings_births_before = self.beings.total_births;
        let beings_deaths_before = self.beings.total_deaths;
        let fauna_births_before = self.fauna_herbivores.total_births
            + self.fauna_predators.total_births
            + self.fauna_other.total_births;
        let fauna_deaths_before = self.fauna_herbivores.total_deaths
            + self.fauna_predators.total_deaths
            + self.fauna_other.total_deaths;

        let mut updated = self.beings.advance(
            planet,
            day,
            dt_days,
            max_beings.min(u32::MAX as usize) as u32,
        );
        updated +=
            self.fauna_herbivores
                .advance(planet, day, dt_days, ((max_fauna as f32) * 0.68) as u32);
        updated +=
            self.fauna_predators
                .advance(planet, day, dt_days, ((max_fauna as f32) * 0.20) as u32);
        updated +=
            self.fauna_other
                .advance(planet, day, dt_days, ((max_fauna as f32) * 0.14) as u32);

        let beings_after = self.beings.total_population() as u64;
        let fauna_after = self.fauna_total_population() as u64;
        let _ = (beings_after, fauna_after);
        let fauna_births_after = self.fauna_herbivores.total_births
            + self.fauna_predators.total_births
            + self.fauna_other.total_births;
        let fauna_deaths_after = self.fauna_herbivores.total_deaths
            + self.fauna_predators.total_deaths
            + self.fauna_other.total_deaths;
        let report = CohortStepReport {
            updated_regions: updated,
            being_births: self
                .beings
                .total_births
                .saturating_sub(beings_births_before),
            being_deaths: self
                .beings
                .total_deaths
                .saturating_sub(beings_deaths_before),
            fauna_births: fauna_births_after.saturating_sub(fauna_births_before),
            fauna_deaths: fauna_deaths_after.saturating_sub(fauna_deaths_before),
            elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
        };
        self.last_step_ms = report.elapsed_ms;
        self.last_updated_regions = updated;
        report
    }

    pub fn fauna_total_population(&self) -> u32 {
        self.fauna_herbivores
            .total_population()
            .saturating_add(self.fauna_predators.total_population())
            .saturating_add(self.fauna_other.total_population())
    }

    /// Refresh the buildings layer from the civilization's completed
    /// structures.  This is a read-only observation from the simulation's
    /// point of view; no economy or UI state is mutated.
    pub fn sync_buildings<'a, I>(&mut self, day: f64, buildings: I)
    where
        I: IntoIterator<Item = (f32, f32, usize, bool)>,
    {
        let interval = self.buildings.update_interval_days;
        if day - self.buildings_last_day < interval {
            return;
        }
        let dt = (day - self.buildings_last_day).clamp(0.0, 64.0) as f32;
        self.buildings_last_day = day;
        for cell in &mut self.buildings.cells {
            cell.structures = 0;
            cell.residents = 0;
        }
        for (x, y, residents, complete) in buildings {
            if !complete {
                continue;
            }
            let region = cohort_region_at(x, y);
            let cell = &mut self.buildings.cells[region];
            cell.structures = cell.structures.saturating_add(1);
            cell.residents = cell
                .residents
                .saturating_add(residents.min(u32::MAX as usize) as u32);
            cell.production += residents as f64 * 0.02 * dt as f64;
            cell.population = cell.residents;
        }
        for cell in &mut self.buildings.cells {
            cell.last_update_day = day;
        }
    }

    pub fn total_births(&self) -> u64 {
        self.beings.total_births
            + self.fauna_herbivores.total_births
            + self.fauna_predators.total_births
            + self.fauna_other.total_births
    }

    pub fn total_deaths(&self) -> u64 {
        self.beings.total_deaths
            + self.fauna_herbivores.total_deaths
            + self.fauna_predators.total_deaths
            + self.fauna_other.total_deaths
    }
}

/// Map a world position to a coarse region index.  X wraps around the planet;
/// Y is clamped at the poles.
#[inline]
pub fn cohort_region_at(x: f32, y: f32) -> usize {
    let cx = ((x / REGION_TILE_W as f32).floor() as i32).rem_euclid(COHORT_COLS as i32) as usize;
    let cy =
        ((y / REGION_TILE_H as f32).floor() as i32).clamp(0, (COHORT_ROWS - 1) as i32) as usize;
    cy * COHORT_COLS + cx
}

/// Centre of a coarse region.  Used to decide whether a parked agent is close
/// enough to the camera to wake up.
#[inline]
pub fn cohort_region_center(region: usize) -> (f32, f32) {
    let cx = region % COHORT_COLS;
    let cy = (region / COHORT_COLS).min(COHORT_ROWS - 1);
    (
        (cx as f32 + 0.5) * REGION_TILE_W as f32,
        (cy as f32 + 0.5) * REGION_TILE_H as f32,
    )
}

/// Nice human-readable name for telemetry.
pub fn cohort_kind_name(kind: CohortKind) -> &'static str {
    match kind {
        CohortKind::Beings => "beings",
        CohortKind::FaunaHerbivore => "herbivores",
        CohortKind::FaunaPredator => "predators",
        CohortKind::FaunaOther => "other fauna",
        CohortKind::Buildings => "buildings",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::beings::BeingsWorld;
    use crate::sim::planet::Planet;
    use crate::sim::Simulation;

    // The cohort tests include heavy benchmarks.  Serialize them so the
    // default parallel test harness does not starve the existing timing
    // tests (weather/fauna) running in other threads.
    static COHORT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn test_guard() -> std::sync::MutexGuard<'static, ()> {
        COHORT_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[test]
    fn cohort_demography_conserves_population() {
        let _guard = test_guard();
        let mut layer = CohortLayer::new(CohortKind::Beings);
        layer.cells[0].population = 1_000;
        layer.cells[0].energy = 0.65;
        layer.cells[0].capacity = 1_200.0;
        layer.cells[0].last_update_day = 0.0;
        let initial = layer.total_population();

        for _step in 0..600 {
            layer.cells[0].capacity = 1_200.0;
            let _ = layer.advance_region_demography(0, 1.0, 10_000);
            if _step % 50 == 0 {
                layer.cells[0].energy = (layer.cells[0].energy + 0.1).min(1.0);
            }
        }

        let final_pop = layer.total_population();
        assert_eq!(
            final_pop,
            initial + layer.cells[0].births as u32 - layer.cells[0].deaths as u32
        );
        assert_eq!(layer.total_births, layer.cells[0].births);
        assert_eq!(layer.total_deaths, layer.cells[0].deaths);
        assert!(final_pop > 0);
    }

    #[test]
    fn predator_cohort_does_not_collapse_without_a_founder_rescue() {
        let _guard = test_guard();
        let mut layer = CohortLayer::new(CohortKind::FaunaPredator);
        layer.cells[0].population = 50;
        layer.cells[0].energy = 0.85;
        layer.cells[0].capacity = 1_000.0;
        layer.cells[0].last_update_day = 0.0;
        // Fifty years of low-density predator demography. There is no rescue
        // spawn here: the rate itself must not guarantee extinction.
        for _ in 0..(50 * 365) {
            layer.cells[0].capacity = 1_000.0;
            let _ = layer.advance_region_demography(0, 1.0, 10_000);
            if layer.total_population() == 0 {
                break;
            }
        }
        assert!(
            layer.total_population() > 0,
            "predator cohorts went extinct in 50 years without a rescue spawn"
        );
        assert!(
            layer.total_births > 0,
            "predator cohorts produced no births in 50 years"
        );
    }

    #[test]
    fn cohort_migration_only_moves_population() {
        let _guard = test_guard();
        let mut layer = CohortLayer::new(CohortKind::FaunaHerbivore);
        for c in &mut layer.cells {
            c.capacity = 20.0;
            c.population = 0;
            c.last_update_day = 0.0;
        }
        layer.cells[0].population = 40;
        layer.cells[0].capacity = 40.0;
        layer.cells[1].capacity = 100.0;
        let before = layer.total_population();
        for _ in 0..10 {
            layer.migrate_once(0, 1.0);
        }
        assert_eq!(layer.total_population(), before);
        assert_eq!(layer.total_migration_in, layer.total_migration_out);
    }

    #[test]
    fn planet_dirty_chunks_mark_affected_regions() {
        let _guard = test_guard();
        let mut planet = Planet::generate(42);
        planet.clear_dirty_chunks();
        assert_eq!(planet.dirty_chunk_count, 0);

        let mut land = None;
        'search: for y in (12..crate::sim::planet::GRID_H - 12).step_by(7) {
            for x in (0..crate::sim::planet::GRID_W).step_by(7) {
                if !planet.is_water_at(x as f32, y as f32)
                    && planet.biomass[y * crate::sim::planet::GRID_W + x] > 0.10
                {
                    land = Some((x as f32 + 0.5, y as f32 + 0.5));
                    break 'search;
                }
            }
        }
        let (x, y) = land.expect("planet should have grazeable land");
        let chunk = planet.chunk_index_at(x, y);
        planet.graze_at(x, y, 0.01);
        assert!(planet.is_chunk_dirty(chunk));
        assert!(planet.dirty_chunk_indices().contains(&chunk));

        planet.clear_dirty_chunks();
        assert_eq!(planet.dirty_chunk_count, 0);
        let eaten = planet.graze_region(chunk, 0.25);
        assert!(eaten > 0.0);
        assert!(planet.is_chunk_dirty(chunk));
    }

    #[test]
    fn cohort_lod_is_deterministic_for_the_same_seed() {
        let _guard = test_guard();
        let mut a = Simulation::new_fresh(123);
        let mut b = Simulation::new_fresh(123);
        let focus = (640.0, 320.0, 110.0);
        a.beings.cognition_focus = focus;
        b.beings.cognition_focus = focus;
        a.beings.cohort_transition_budget = 512;
        b.beings.cohort_transition_budget = 512;
        a.cohorts.beings.max_regions_per_update = 8;
        b.cohorts.beings.max_regions_per_update = 8;

        for step in 0..12 {
            let day = step as f64 * 0.5;
            a.cohorts.step(&a.planet, day, 0.5, a.max_beings, 10_000);
            b.cohorts.step(&b.planet, day, 0.5, b.max_beings, 10_000);
            a.beings.step(
                &mut a.planet,
                &mut a.fauna,
                &mut a.hazards,
                0.5,
                day / 365.25,
                0.5,
                a.max_beings,
                &mut a.cohorts,
                &mut a.courtship,
            );
            b.beings.step(
                &mut b.planet,
                &mut b.fauna,
                &mut b.hazards,
                0.5,
                day / 365.25,
                0.5,
                b.max_beings,
                &mut b.cohorts,
                &mut b.courtship,
            );
        }

        assert_eq!(a.beings.ids, b.beings.ids);
        assert_eq!(a.beings.active_len(), b.beings.active_len());
        assert_eq!(a.beings.cohort_region, b.beings.cohort_region);
        assert_eq!(a.cohorts.being_population(), b.cohorts.being_population());
        for i in 0..a.beings.len() {
            assert_eq!(a.beings.x[i].to_bits(), b.beings.x[i].to_bits());
            assert_eq!(a.beings.y[i].to_bits(), b.beings.y[i].to_bits());
            assert_eq!(a.beings.energy[i].to_bits(), b.beings.energy[i].to_bits());
        }
        for region in 0..COHORT_REGIONS {
            assert_eq!(
                a.cohorts.beings.cells[region].population,
                b.cohorts.beings.cells[region].population
            );
            assert_eq!(
                a.cohorts.beings.cells[region].births,
                b.cohorts.beings.cells[region].births
            );
            assert_eq!(
                a.cohorts.beings.cells[region].deaths,
                b.cohorts.beings.cells[region].deaths
            );
        }
    }

    #[test]
    fn focus_transition_preserves_total_and_identity() {
        let _guard = test_guard();
        let planet = Planet::generate(42);
        let mut beings = BeingsWorld::new(42, &planet, 380);
        let mut cohorts = CohortSystem::new();
        let original_ids: Vec<u64> = beings.ids.clone();
        let original_len = beings.len();
        let focus_near = (640.0, 320.0, 140.0);

        let moved = beings.sync_cohort_lod(&planet, &mut cohorts, focus_near, 10_000);
        assert!(moved > 0, "expected some agents to be parked in cohorts");
        assert_eq!(beings.len(), original_len);
        assert_eq!(
            beings.active_len() + beings.cohort_len(),
            original_len,
            "active+dormant must equal len"
        );
        assert_eq!(
            cohorts.being_population() as usize,
            beings.cohort_len(),
            "cohort target population must match dormant records"
        );

        let active_ids: Vec<u64> = beings.ids[..beings.active_len()].to_vec();
        let dormant_ids: Vec<u64> = beings.ids[beings.active_len()..].to_vec();
        let mut all = active_ids;
        all.extend(dormant_ids);
        all.sort_unstable();
        let mut expected = original_ids.clone();
        expected.sort_unstable();
        assert_eq!(all, expected, "parking must not duplicate or lose IDs");

        // Move the focus far away: parked agents should wake up again.
        beings.sync_cohort_lod(&planet, &mut cohorts, (0.0, 0.0, 1_000_000.0), 10_000);
        assert_eq!(beings.active_len(), original_len);
        assert_eq!(beings.cohort_len(), 0);
        assert_eq!(cohorts.being_population(), 0);
        let mut restored = beings.ids.clone();
        restored.sort_unstable();
        assert_eq!(restored, expected);
        // Hydrated agents must be on dry land.
        for i in 0..beings.len() {
            assert!(
                !planet.is_water_at(beings.x[i], beings.y[i]),
                "hydrated being {} is on water",
                i
            );
        }
    }

    #[test]
    fn cohort_reconciliation_keeps_beings_total() {
        let _guard = test_guard();
        let planet = Planet::generate(42);
        let mut beings = BeingsWorld::new(42, &planet, 380);
        let mut cohorts = CohortSystem::new();
        beings.sync_cohort_lod(&planet, &mut cohorts, (640.0, 320.0, 140.0), 10_000);
        let before = beings.len();
        let initial_dormant = beings.cohort_len();
        assert!(initial_dormant > 0);

        // Force demography on the dormant population for several weeks.
        let mut day = 0.0;
        for _ in 0..8 {
            day += 4.0;
            cohorts.beings.max_regions_per_update = COHORT_REGIONS;
            cohorts.step(&planet, day, 4.0, 2_000, 10_000);
            let report = beings.reconcile_cohorts(&planet, &mut cohorts, 2_000);
            let mut region_counts = [0u32; COHORT_REGIONS];
            for i in beings.active_len()..beings.len() {
                let region = beings.cohort_region[i] as usize;
                if region < COHORT_REGIONS {
                    region_counts[region] += 1;
                }
            }
            for region in 0..COHORT_REGIONS {
                assert_eq!(
                    region_counts[region], cohorts.beings.cells[region].population,
                    "region {} target/dormant mismatch",
                    region
                );
            }
            assert_eq!(
                cohorts.being_population() as usize,
                beings.cohort_len(),
                "cohort targets must always match dormant records"
            );
            assert_eq!(beings.len(), beings.active_len() + beings.cohort_len());
            let _ = report;
        }
        let after = beings.len();
        assert!(
            after >= before,
            "shorter window should not crash conservation: before={} after={}",
            before,
            after
        );
        assert!(beings.active_len() + beings.cohort_len() == after);

        // Wake everyone and ensure the total remains the same.
        let expected = after;
        beings.sync_cohort_lod(&planet, &mut cohorts, (0.0, 0.0, 1_000_000.0), 10_000);
        assert_eq!(beings.len(), expected);
        assert_eq!(beings.cohort_len(), 0);
    }

    #[test]
    fn ten_thousand_agents_headless_uses_cohorts() {
        let _guard = test_guard();
        let mut sim = Simulation::new_fresh(7);
        sim.max_beings = 20_000;
        sim.beings.spawn_proto_beings(&sim.planet, 10_000);
        assert!(sim.beings.len() >= 10_000);

        // Baseline: all agents fully simulated (focus disabled).  Two ticks
        // are enough to show the per-tick cost without making the test slow.
        sim.beings.cognition_focus = (640.0, 320.0, 1_000_000.0);
        let mut day = 0.0;
        let mut full_ms = Vec::new();
        for _ in 0..2 {
            day += 0.5;
            let t = Instant::now();
            sim.beings.step(
                &mut sim.planet,
                &mut sim.fauna,
                &mut sim.hazards,
                0.5,
                day / 365.25,
                0.5,
                20_000,
                &mut sim.cohorts,
                &mut sim.courtship,
            );
            full_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let full_avg = full_ms.iter().sum::<f64>() / full_ms.len() as f64;

        // LOD: only a small focus area remains fully simulated; the rest is
        // parked in regional cohorts.
        sim.beings.cognition_focus = (640.0, 320.0, 70.0);
        sim.beings.cohort_transition_budget = 2_048;
        let mut step_ms = Vec::new();
        for _ in 0..16 {
            day += 0.5;
            sim.cohorts.beings.max_regions_per_update = 8;
            sim.cohorts.step(&sim.planet, day, 0.5, 20_000, 10_000);
            let t = Instant::now();
            sim.beings.step(
                &mut sim.planet,
                &mut sim.fauna,
                &mut sim.hazards,
                0.5,
                day / 365.25,
                0.5,
                20_000,
                &mut sim.cohorts,
                &mut sim.courtship,
            );
            step_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let avg = step_ms.iter().sum::<f64>() / step_ms.len() as f64;
        let max = step_ms.iter().cloned().fold(0.0_f64, f64::max);
        println!(
            "10k beings: full_avg={:.2}ms LOD_avg={:.2}ms max={:.2}ms (x{:.1}) len={} active={} dormant={} cohort_target={}",
            full_avg,
            avg,
            max,
            full_avg / avg.max(0.001),
            sim.beings.len(),
            sim.beings.active_len(),
            sim.beings.cohort_len(),
            sim.cohorts.being_population(),
        );
        assert!(
            sim.beings.cohort_len() > 5_000,
            "LOD did not park enough agents"
        );
        assert_eq!(
            sim.cohorts.being_population() as usize,
            sim.beings.cohort_len()
        );
        // This is a behavioural test, not the release budget: the full suite
        // runs many tests in parallel and the wall-clock of one step moves by
        // 4-5x with machine load. Assert that cohorts are meaningfully cheaper
        // than the full 10k step, with a generous absolute ceiling to catch a
        // real pathological regression. The tight 33 ms budget lives in
        // `sim::perf_gate` (ignored by default, run by scripts/perf_gate.ps1).
        assert!(
            avg < full_avg * 0.80,
            "cohort LOD is not cheaper than the full step: LOD {:.2} ms vs full {:.2} ms",
            avg,
            full_avg
        );
        assert!(
            avg < 400.0,
            "10k-agent LOD step is pathologically slow: {:.2} ms",
            avg
        );
    }

    #[test]
    fn high_speed_frames_stay_bounded_with_cohorts() {
        let _guard = test_guard();
        let mut sim = Simulation::new_fresh(42);
        sim.time_scale = 5_000.0;
        sim.beings.cognition_focus = (640.0, 320.0, 70.0);
        sim.beings.cohort_transition_budget = 2_048;
        let started = Instant::now();
        let mut frame_ms = Vec::new();
        for _ in 0..8 {
            let t = Instant::now();
            sim.advance(0.05);
            frame_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let elapsed = started.elapsed().as_millis();
        let avg = frame_ms.iter().sum::<f64>() / frame_ms.len() as f64;
        let max = frame_ms.iter().cloned().fold(0.0_f64, f64::max);
        println!(
            "High-speed LOD frames: total={}ms avg={:.2}ms max={:.2}ms pop={} active={} dormant={}",
            elapsed,
            avg,
            max,
            sim.beings.len(),
            sim.beings.active_len(),
            sim.beings.cohort_len()
        );
        assert!(
            elapsed < 20_000,
            "high-speed LOD frames too slow: {} ms",
            elapsed
        );
        assert!(sim.beings.len() > 0);
        assert_eq!(
            sim.cohorts.being_population() as usize,
            sim.beings.cohort_len()
        );
    }
}
