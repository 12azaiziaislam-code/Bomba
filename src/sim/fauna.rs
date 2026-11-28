use crate::sim::cohorts::{
    cohort_region_at, cohort_region_center, CohortSystem, FaunaTier, ACTIVE_REGION, COHORT_REGIONS,
};
use crate::sim::courtship::CourtshipSystem;
use crate::sim::planet::{Biome, Planet, GRID_H, GRID_W};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Species {
    Deer,
    Bison,
    Boar,
    Wolf,
    Bear,
    Eagle,
    Fish,
}

impl Species {
    pub fn name(self) -> &'static str {
        match self {
            Species::Deer => "Forest Deer (Herbivore)",
            Species::Bison => "Plains Bison (Herbivore)",
            Species::Boar => "Wild Boar (Omnivore)",
            Species::Wolf => "Timber Wolf (Pack Predator)",
            Species::Bear => "Grizzly Bear (Apex Predator)",
            Species::Eagle => "Sky Eagle (Aerial Fauna)",
            Species::Fish => "Ocean Fish (Marine Fauna)",
        }
    }

    pub fn is_herbivore_prey(self) -> bool {
        matches!(self, Species::Deer | Species::Bison | Species::Boar)
    }

    pub fn is_predator(self) -> bool {
        matches!(self, Species::Wolf | Species::Bear)
    }

    pub fn is_aquatic(self) -> bool {
        matches!(self, Species::Fish)
    }

    pub fn is_aerial(self) -> bool {
        matches!(self, Species::Eagle)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaunaState {
    Wandering,
    Foraging,
    Hunting,
    Fleeing,
    Soaring,
    Swimming,
}

impl FaunaState {
    pub fn name(self) -> &'static str {
        match self {
            FaunaState::Wandering => "Wandering",
            FaunaState::Foraging => "Foraging",
            FaunaState::Hunting => "Hunting",
            FaunaState::Fleeing => "Fleeing",
            FaunaState::Soaring => "Soaring",
            FaunaState::Swimming => "Swimming",
        }
    }
}

/// Zero-allocation Spatial Hash Grid for O(1) neighbor queries across thousands of agents.
pub struct SpatialGrid {
    pub cell_size: f32,
    pub cols: usize,
    pub rows: usize,
    pub heads: Vec<i32>,
    pub next: Vec<i32>,
}

impl SpatialGrid {
    pub fn new(world_w: usize, world_h: usize, cell_size: f32) -> Self {
        let cols = ((world_w as f32) / cell_size).ceil() as usize;
        let rows = ((world_h as f32) / cell_size).ceil() as usize;
        Self {
            cell_size,
            cols,
            rows,
            heads: vec![-1; cols * rows],
            next: Vec::new(),
        }
    }

    pub fn rebuild(&mut self, xs: &[f32], ys: &[f32]) {
        self.heads.fill(-1);
        self.next.resize(xs.len(), -1);
        self.next.fill(-1);

        for i in 0..xs.len() {
            let cx =
                ((xs[i] / self.cell_size).floor() as i32).rem_euclid(self.cols as i32) as usize;
            let cy =
                ((ys[i] / self.cell_size).floor() as i32).clamp(0, (self.rows - 1) as i32) as usize;
            let cell = cy * self.cols + cx;
            self.next[i] = self.heads[cell];
            self.heads[cell] = i as i32;
        }
    }

    #[inline]
    pub fn wrapped_dx(x1: f32, x2: f32) -> f32 {
        let mut dx = x2 - x1;
        let half = GRID_W as f32 * 0.5;
        if dx > half {
            dx -= GRID_W as f32;
        } else if dx < -half {
            dx += GRID_W as f32;
        }
        dx
    }

    pub fn query_nearest_prey(
        &self,
        self_idx: usize,
        qx: f32,
        qy: f32,
        radius: f32,
        xs: &[f32],
        ys: &[f32],
        species: &[Species],
        want_predator: bool,
    ) -> Option<(usize, f32, f32, f32)> {
        let cell_r = (radius / self.cell_size).ceil() as i32;
        let cx0 = (qx / self.cell_size).floor() as i32;
        let cy0 = (qy / self.cell_size).floor() as i32;
        let r2 = radius * radius;

        let mut best: Option<(usize, f32, f32, f32)> = None;
        let mut best_d2 = r2;

        for dy in -cell_r..=cell_r {
            let cy = cy0 + dy;
            if cy < 0 || cy >= self.rows as i32 {
                continue;
            }
            for dx in -cell_r..=cell_r {
                let cx = (cx0 + dx).rem_euclid(self.cols as i32) as usize;
                let mut cur = self.heads[(cy as usize) * self.cols + cx];
                while cur >= 0 {
                    let idx = cur as usize;
                    cur = self.next[idx];
                    if idx == self_idx {
                        continue;
                    }
                    let matches = if want_predator {
                        species[idx].is_predator()
                    } else {
                        species[idx].is_herbivore_prey()
                    };
                    if !matches {
                        continue;
                    }
                    let ddx = Self::wrapped_dx(qx, xs[idx]);
                    let ddy = ys[idx] - qy;
                    let d2 = ddx * ddx + ddy * ddy;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best = Some((idx, ddx, ddy, d2));
                    }
                }
            }
        }
        best
    }
}

#[derive(Clone, Debug)]
pub struct FaunaSnapshot {
    pub id: u64,
    pub species: Species,
    pub x: f32,
    pub y: f32,
    pub energy: f32,
    pub max_energy: f32,
    pub age_days: f32,
    pub generation: u32,
    pub state: FaunaState,
}

struct AgentDecision {
    vx: f32,
    vy: f32,
    state: FaunaState,
    prey_target: Option<usize>,
}

macro_rules! fauna_rows_swap {
    ($s:expr, $a:expr, $b:expr) => {{
        $s.ids.swap($a, $b);
        $s.species.swap($a, $b);
        $s.x.swap($a, $b);
        $s.y.swap($a, $b);
        $s.vx.swap($a, $b);
        $s.vy.swap($a, $b);
        $s.energy.swap($a, $b);
        $s.max_energy.swap($a, $b);
        $s.age_days.swap($a, $b);
        $s.generation.swap($a, $b);
        $s.state.swap($a, $b);
        $s.cohort_region.swap($a, $b);
    }};
}

macro_rules! fauna_rows_pop {
    ($s:expr) => {{
        let _ = $s.ids.pop();
        let _ = $s.species.pop();
        let _ = $s.x.pop();
        let _ = $s.y.pop();
        let _ = $s.vx.pop();
        let _ = $s.vy.pop();
        let _ = $s.energy.pop();
        let _ = $s.max_energy.pop();
        let _ = $s.age_days.pop();
        let _ = $s.generation.pop();
        let _ = $s.state.pop();
        let _ = $s.cohort_region.pop();
    }};
}

pub struct FaunaWorld {
    pub ids: Vec<u64>,
    pub species: Vec<Species>,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub vx: Vec<f32>,
    pub vy: Vec<f32>,
    pub energy: Vec<f32>,
    pub max_energy: Vec<f32>,
    pub age_days: Vec<f32>,
    pub generation: Vec<u32>,
    pub state: Vec<FaunaState>,

    pub spatial: SpatialGrid,
    decisions: Vec<AgentDecision>,

    next_id: u64,
    rng: StdRng,

    pub herbivore_count: usize,
    pub predator_count: usize,
    pub aquatic_aerial_count: usize,
    pub total_births: u64,
    pub total_deaths: u64,
    pub last_step_ms: f32,

    /// LOD state per agent: `ACTIVE_REGION` for a fully simulated row,
    /// otherwise the coarse region it is parked in.
    pub cohort_region: Vec<u16>,
    pub active_count: usize,
    pub cohort_transition_budget: usize,
    pub cohort_reconcile_budget: usize,
    pub cohort_revision_seen: u64,
    pub cohort_births: u64,
    pub cohort_deaths: u64,
    pub cohort_lod_enabled: bool,
}

impl FaunaWorld {
    pub fn new(
        seed: u64,
        planet: &Planet,
        initial_herbivores: usize,
        initial_predators: usize,
    ) -> Self {
        let mut world = Self {
            ids: Vec::with_capacity(12000),
            species: Vec::with_capacity(12000),
            x: Vec::with_capacity(12000),
            y: Vec::with_capacity(12000),
            vx: Vec::with_capacity(12000),
            vy: Vec::with_capacity(12000),
            energy: Vec::with_capacity(12000),
            max_energy: Vec::with_capacity(12000),
            age_days: Vec::with_capacity(12000),
            generation: Vec::with_capacity(12000),
            state: Vec::with_capacity(12000),
            spatial: SpatialGrid::new(GRID_W, GRID_H, 16.0),
            decisions: Vec::with_capacity(12000),
            next_id: 1,
            rng: StdRng::seed_from_u64(seed ^ 0xF00D_CAFE),
            herbivore_count: 0,
            predator_count: 0,
            aquatic_aerial_count: 0,
            total_births: 0,
            total_deaths: 0,
            last_step_ms: 0.0,
            cohort_region: Vec::with_capacity(12000),
            active_count: 0,
            cohort_transition_budget: 256,
            cohort_reconcile_budget: 1_024,
            cohort_revision_seen: 0,
            cohort_births: 0,
            cohort_deaths: 0,
            cohort_lod_enabled: true,
        };

        world.spawn_batch(planet, Species::Deer, initial_herbivores / 2);
        world.spawn_batch(planet, Species::Bison, initial_herbivores / 4);
        world.spawn_batch(planet, Species::Boar, initial_herbivores / 4);
        world.spawn_batch(planet, Species::Wolf, (initial_predators * 3) / 4);
        world.spawn_batch(planet, Species::Bear, initial_predators / 4);
        world.spawn_batch(planet, Species::Eagle, 140);
        world.spawn_batch(planet, Species::Fish, 320);
        world.recount();
        world
    }

    pub fn spawn_batch(&mut self, planet: &Planet, sp: Species, count: usize) {
        let mut spawned = 0;
        let mut attempts = 0;
        let max_attempts = count * 40 + 600;
        while spawned < count && attempts < max_attempts {
            attempts += 1;
            let px = self.rng.gen_range(0.0..GRID_W as f32);
            let py = self.rng.gen_range(16.0..(GRID_H as f32 - 16.0));
            let b = planet.biome[planet.idx_at(px, py)];

            let ok = if sp.is_aquatic() {
                b == Biome::ShallowWater || (b == Biome::DeepOcean && self.rng.gen_bool(0.35))
            } else if sp.is_aerial() {
                true
            } else {
                !b.is_water()
                    && match sp {
                        Species::Deer => {
                            matches!(b, Biome::Forest | Biome::Grassland | Biome::Taiga)
                        }
                        Species::Bison => {
                            matches!(b, Biome::Grassland | Biome::Savanna | Biome::Beach)
                        }
                        Species::Bear => matches!(
                            b,
                            Biome::Taiga | Biome::Forest | Biome::Mountain | Biome::Tundra
                        ),
                        _ => true,
                    }
            };
            let ok = ok || (!b.is_water() && !sp.is_aquatic() && attempts > count * 15);

            if ok {
                let angle = self.rng.gen_range(0.0..std::f32::consts::TAU);
                let max_e = match sp {
                    Species::Bison | Species::Bear => 170.0,
                    Species::Wolf => 140.0,
                    Species::Fish | Species::Eagle => 110.0,
                    _ => 105.0,
                };
                let e = self.rng.gen_range(max_e * 0.5..max_e * 0.85);
                self.push_agent(sp, px, py, angle.cos(), angle.sin(), e, max_e, 1);
                spawned += 1;
            }
        }
        self.recount();
    }

    fn push_agent(
        &mut self,
        sp: Species,
        px: f32,
        py: f32,
        vx: f32,
        vy: f32,
        energy: f32,
        max_energy: f32,
        generation: u32,
    ) {
        let id = self.next_id;
        self.next_id += 1;
        self.ids.push(id);
        self.species.push(sp);
        self.x.push(px);
        self.y.push(py);
        self.vx.push(vx);
        self.vy.push(vy);
        self.energy.push(energy);
        self.max_energy.push(max_energy);
        self.age_days.push(0.0);
        self.generation.push(generation);
        let init_state = if sp.is_aerial() {
            FaunaState::Soaring
        } else if sp.is_aquatic() {
            FaunaState::Swimming
        } else {
            FaunaState::Wandering
        };
        self.state.push(init_state);
        self.cohort_region.push(ACTIVE_REGION);
        let new_idx = self.ids.len() - 1;
        let active = self.active_count.min(new_idx);
        if new_idx != active {
            fauna_rows_swap!(self, new_idx, active);
        }
        self.active_count = active + 1;
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn active_len(&self) -> usize {
        self.active_count.min(self.ids.len())
    }

    #[inline]
    pub fn cohort_len(&self) -> usize {
        self.ids.len().saturating_sub(self.active_len())
    }

    /// Repartition rows so every fully simulated agent precedes every parked
    /// agent. Returns `true` when LOD metadata had to be rebuilt (a loaded
    /// save has no cohort metadata, so every animal simply becomes active).
    pub fn ensure_lod_layout(&mut self) -> bool {
        let n = self.ids.len();
        if n == 0 {
            self.cohort_region.clear();
            self.active_count = 0;
            return false;
        }
        let rebuilt = self.cohort_region.len() != n;
        if rebuilt {
            self.cohort_region = vec![ACTIVE_REGION; n];
        }
        let mut a = 0usize;
        let mut b = n;
        while a < b {
            if self.cohort_region[a] == ACTIVE_REGION {
                a += 1;
            } else if self.cohort_region[b - 1] != ACTIVE_REGION {
                b -= 1;
            } else {
                fauna_rows_swap!(self, a, b - 1);
                a += 1;
                b -= 1;
            }
        }
        self.active_count = a;
        rebuilt
    }

    #[inline]
    fn swap_rows(&mut self, a: usize, b: usize) {
        if a != b {
            fauna_rows_swap!(self, a, b);
        }
    }

    fn tier_of(&self, i: usize) -> FaunaTier {
        let sp = self.species[i];
        if sp.is_herbivore_prey() {
            FaunaTier::Herbivore
        } else if sp.is_predator() {
            FaunaTier::Predator
        } else {
            FaunaTier::Other
        }
    }

    fn retire_agent(&mut self, i: usize, cohorts: &mut CohortSystem) {
        let region = cohort_region_at(self.x[i], self.y[i]);
        let tier = self.tier_of(i);
        let energy = (self.energy[i] / self.max_energy[i].max(0.001)).clamp(0.0, 1.0);
        let age = self.age_days[i];
        let active = self.active_len();
        let target = active - 1;
        self.swap_rows(i, target);
        self.cohort_region[target] = region as u16;
        self.active_count = active - 1;
        cohorts.admit_fauna(tier, region, energy, age);
    }

    fn activate_agent(&mut self, i: usize, planet: &Planet, cohorts: &mut CohortSystem) {
        let region = self.cohort_region[i] as usize;
        if region >= COHORT_REGIONS {
            return;
        }
        let tier = self.tier_of(i);
        let cell = cohorts.fauna_layer(tier).cells[region].clone();
        cohorts.release_fauna(tier, region);
        let active = self.active_len();
        if i != active {
            self.swap_rows(i, active);
        }
        self.cohort_region[active] = ACTIVE_REGION;
        self.active_count = active + 1;

        let sp = self.species[active];
        if let Some((sx, sy)) = fauna_spawn_position(planet, region, sp, &mut self.rng) {
            self.x[active] = sx;
            self.y[active] = sy;
        }
        let frac = (0.30 + 0.55 * cell.energy).clamp(0.30, 0.90);
        self.energy[active] =
            (self.max_energy[active] * frac).max(self.energy[active].min(self.max_energy[active]));
        self.age_days[active] = self.age_days[active].max(cell.age).min(500.0);
    }

    /// Switch agents between the full spatial simulation and regional
    /// statistical cohorts.  Bounded by `budget` transitions per call.
    pub fn sync_cohort_lod(
        &mut self,
        planet: &Planet,
        cohorts: &mut CohortSystem,
        focus: (f32, f32, f32),
        budget: usize,
    ) -> usize {
        let rebuilt = self.ensure_lod_layout();
        if rebuilt {
            cohorts.fauna_herbivores.clear();
            cohorts.fauna_predators.clear();
            cohorts.fauna_other.clear();
            self.cohort_revision_seen = cohorts
                .fauna_herbivores
                .demography_revision
                .wrapping_add(cohorts.fauna_predators.demography_revision)
                .wrapping_add(cohorts.fauna_other.demography_revision);
        }
        if !self.cohort_lod_enabled || !focus.0.is_finite() || !focus.1.is_finite() {
            return 0;
        }
        let (fx, fy, radius) = focus;
        let budget = budget.max(1);
        let mut converted = 0usize;

        let far_radius = (radius.max(0.0) + 160.0).max(48.0);
        let far_r2 = far_radius * far_radius;
        if radius < 100_000.0 {
            let mut i = 0usize;
            while i < self.active_len() && converted < budget {
                let dx = SpatialGrid::wrapped_dx(self.x[i], fx);
                let dy = self.y[i] - fy;
                if dx * dx + dy * dy > far_r2 {
                    self.retire_agent(i, cohorts);
                    converted += 1;
                } else {
                    i += 1;
                }
            }
        }

        let near_radius = if radius <= 0.0 {
            0.0
        } else {
            (radius + 32.0).max(24.0)
        };
        let near_r2 = near_radius * near_radius;
        let wake_all = radius >= 100_000.0;
        let mut i = self.active_len();
        while i < self.ids.len() && converted < budget {
            let region = self.cohort_region[i] as usize;
            if region >= COHORT_REGIONS {
                self.activate_agent(i, planet, cohorts);
                converted += 1;
                i = i.max(self.active_len());
                continue;
            }
            let (rx, ry) = cohort_region_center(region);
            let dx = SpatialGrid::wrapped_dx(rx, fx);
            let dy = ry - fy;
            if wake_all || dx * dx + dy * dy <= near_r2 {
                self.activate_agent(i, planet, cohorts);
                converted += 1;
                i = i.max(self.active_len());
            } else {
                i += 1;
            }
        }
        converted
    }

    /// Reconcile dormant fauna rows with the authoritative cohort targets.
    pub fn reconcile_cohorts(
        &mut self,
        planet: &Planet,
        cohorts: &mut CohortSystem,
        max_population: usize,
    ) -> (usize, usize) {
        self.ensure_lod_layout();
        let revision = cohorts
            .fauna_herbivores
            .demography_revision
            .wrapping_add(cohorts.fauna_predators.demography_revision)
            .wrapping_add(cohorts.fauna_other.demography_revision);
        if revision == self.cohort_revision_seen {
            return (0, 0);
        }

        let mut actual = [[0u32; COHORT_REGIONS]; 3];
        for i in self.active_len()..self.ids.len() {
            let region = self.cohort_region[i] as usize;
            if region < COHORT_REGIONS {
                actual[tier_index(self.tier_of(i))][region] += 1;
            }
        }

        let mut removed = 0usize;
        let budget = self.cohort_reconcile_budget.max(1);
        let mut ops = 0usize;
        let mut complete = true;
        let mut i = self.active_len();
        while i < self.ids.len() {
            if ops >= budget {
                complete = false;
                break;
            }
            let region = self.cohort_region[i] as usize;
            let tier = self.tier_of(i);
            let ti = tier_index(tier);
            let target = cohorts
                .fauna_layer(tier)
                .cells
                .get(region)
                .map(|c| c.population)
                .unwrap_or(0);
            if region < COHORT_REGIONS && actual[ti][region] > target {
                actual[ti][region] -= 1;
                self.remove_at(i);
                removed += 1;
                ops += 1;
            } else {
                i += 1;
            }
        }

        let mut spawned = 0usize;
        if complete {
            'tiers: for tier in [FaunaTier::Herbivore, FaunaTier::Predator, FaunaTier::Other] {
                let ti = tier_index(tier);
                for region in 0..COHORT_REGIONS {
                    let target = cohorts.fauna_layer(tier).cells[region].population;
                    while actual[ti][region] < target {
                        if ops >= budget {
                            complete = false;
                            break 'tiers;
                        }
                        if self.ids.len() >= max_population {
                            cohorts
                                .fauna_layer_mut(tier)
                                .align_population(region, actual[ti][region]);
                            break;
                        }
                        if self.spawn_cohort_newborn(planet, tier, region, cohorts) {
                            actual[ti][region] += 1;
                            spawned += 1;
                            ops += 1;
                        } else {
                            cohorts
                                .fauna_layer_mut(tier)
                                .align_population(region, actual[ti][region]);
                            break;
                        }
                    }
                }
            }
        }

        self.cohort_births = self.cohort_births.saturating_add(spawned as u64);
        self.cohort_deaths = self.cohort_deaths.saturating_add(removed as u64);
        self.total_births = self.total_births.saturating_add(spawned as u64);
        self.total_deaths = self.total_deaths.saturating_add(removed as u64);
        if complete {
            self.cohort_revision_seen = revision;
        }
        (spawned, removed)
    }

    fn spawn_cohort_newborn(
        &mut self,
        planet: &Planet,
        tier: FaunaTier,
        region: usize,
        cohorts: &CohortSystem,
    ) -> bool {
        let (cx, cy) = cohort_region_center(region);
        let water = planet.is_water_at(cx, cy);
        let sp = match tier {
            FaunaTier::Herbivore => match self.next_id % 3 {
                0 => Species::Deer,
                1 => Species::Bison,
                _ => Species::Boar,
            },
            FaunaTier::Predator => {
                if self.next_id % 4 == 0 {
                    Species::Bear
                } else {
                    Species::Wolf
                }
            }
            FaunaTier::Other => {
                if water {
                    Species::Fish
                } else {
                    Species::Eagle
                }
            }
        };
        let Some((px, py)) = fauna_spawn_position(planet, region, sp, &mut self.rng) else {
            return false;
        };
        let max_e = match sp {
            Species::Bison | Species::Bear => 170.0,
            Species::Wolf => 140.0,
            Species::Fish | Species::Eagle => 110.0,
            _ => 105.0,
        };
        let energy = max_e * 0.55;
        let gen = 1;
        self.push_agent(sp, px, py, -1.0, 0.0, energy, max_e, gen);
        let idx = self.active_len() - 1;
        self.cohort_region[idx] = region as u16;
        self.active_count = idx;
        let cell = &cohorts.fauna_layer(tier).cells[region];
        self.age_days[idx] = cell.age.max(0.0);
        true
    }

    pub fn step(
        &mut self,
        planet: &mut Planet,
        dt_days: f32,
        max_population: usize,
        courtship: &mut CourtshipSystem,
    ) {
        self.step_internal(planet, dt_days, max_population, courtship);
    }

    /// Cohort-aware fauna tick used by `Simulation::advance`.
    pub fn step_lod(
        &mut self,
        planet: &mut Planet,
        dt_days: f32,
        max_population: usize,
        cohorts: &mut CohortSystem,
        focus: (f32, f32, f32),
        transition_budget: usize,
        courtship: &mut CourtshipSystem,
    ) {
        self.sync_cohort_lod(planet, cohorts, focus, transition_budget);
        self.reconcile_cohorts(planet, cohorts, max_population);
        self.step_internal(planet, dt_days, max_population, courtship);
    }

    fn step_internal(
        &mut self,
        planet: &mut Planet,
        dt_days: f32,
        max_population: usize,
        courtship: &mut CourtshipSystem,
    ) {
        self.ensure_lod_layout();
        let t0 = Instant::now();
        let n = self.active_len();
        if n == 0 || dt_days <= 0.0 {
            self.last_step_ms = 0.0;
            return;
        }

        let sim_dt = dt_days.min(0.6);
        self.spatial.rebuild(&self.x[..n], &self.y[..n]);

        let spatial = &self.spatial;
        let xs = &self.x;
        let ys = &self.y;
        let vxs = &self.vx;
        let vys = &self.vy;
        let sps = &self.species;
        let energies = &self.energy;
        let max_energies = &self.max_energy;
        let ids = &self.ids;
        let planet_ref: &Planet = planet;

        self.decisions.clear();
        (0..n)
            .into_par_iter()
            .map(|i| {
                let sp = sps[i];
                let qx = xs[i];
                let qy = ys[i];
                let mut dvx = vxs[i];
                let mut dvy = vys[i];
                let mut state = if sp.is_aerial() {
                    FaunaState::Soaring
                } else if sp.is_aquatic() {
                    FaunaState::Swimming
                } else {
                    FaunaState::Wandering
                };
                let mut prey_target = None;

                if sp.is_herbivore_prey() {
                    if let Some((_, pdx, pdy, _)) =
                        spatial.query_nearest_prey(i, qx, qy, 24.0, xs, ys, sps, true)
                    {
                        let len = (pdx * pdx + pdy * pdy).sqrt().max(0.001);
                        dvx = -pdx / len;
                        dvy = -pdy / len;
                        state = FaunaState::Fleeing;
                    } else if energies[i] < max_energies[i] * 0.78 {
                        let mut best_bio = planet_ref.biomass[planet_ref.idx_at(qx, qy)];
                        let mut best_dir = (dvx, dvy);
                        for &(ox, oy) in &[
                            (2.8, 0.0),
                            (-2.8, 0.0),
                            (0.0, 2.8),
                            (0.0, -2.8),
                            (2.0, 2.0),
                            (-2.0, 2.0),
                            (2.0, -2.0),
                            (-2.0, -2.0),
                        ] {
                            let tx = (qx + ox).rem_euclid(GRID_W as f32);
                            let ty = (qy + oy).clamp(4.0, (GRID_H - 5) as f32);
                            if !planet_ref.is_water_at(tx, ty) {
                                let b = planet_ref.biomass[planet_ref.idx_at(tx, ty)];
                                if b > best_bio + 0.02 {
                                    best_bio = b;
                                    let len = (ox * ox + oy * oy).sqrt();
                                    best_dir = (ox / len, oy / len);
                                }
                            }
                        }
                        dvx = best_dir.0;
                        dvy = best_dir.1;
                        state = FaunaState::Foraging;
                    }
                } else if sp.is_predator() {
                    let hunt_r = if sp == Species::Wolf { 38.0 } else { 28.0 };
                    if let Some((h_idx, hdx, hdy, d2)) =
                        spatial.query_nearest_prey(i, qx, qy, hunt_r, xs, ys, sps, false)
                    {
                        let len = d2.sqrt().max(0.001);
                        dvx = hdx / len;
                        dvy = hdy / len;
                        state = FaunaState::Hunting;
                        if d2 < 6.0 {
                            prey_target = Some(h_idx);
                        }
                    }
                }

                let jitter_hash =
                    (ids[i].wrapping_mul(2654435761) ^ (energies[i].to_bits() as u64)) & 1023;
                let j_angle = ((jitter_hash as f32 / 1024.0) - 0.5)
                    * if sp.is_aerial() { 0.35 } else { 0.50 };
                let (sin_a, cos_a) = j_angle.sin_cos();
                let mut rx = dvx * cos_a - dvy * sin_a;
                let mut ry = dvx * sin_a + dvy * cos_a;

                if qy < 10.0 {
                    ry = ry.abs() + 0.45;
                } else if qy > (GRID_H as f32 - 11.0) {
                    ry = -ry.abs() - 0.45;
                }

                if !sp.is_aerial() {
                    let probe_x = (qx + rx * 2.2).rem_euclid(GRID_W as f32);
                    let probe_y = (qy + ry * 2.2).clamp(4.0, (GRID_H - 5) as f32);
                    let bad_tile = if sp.is_aquatic() {
                        !planet_ref.is_water_at(probe_x, probe_y)
                    } else {
                        planet_ref.is_water_at(probe_x, probe_y)
                    };
                    if bad_tile {
                        for &rot in &[0.8_f32, -0.8, 1.6, -1.6, 2.4, -2.4, std::f32::consts::PI] {
                            let (s, c) = rot.sin_cos();
                            let tx_dir = rx * c - ry * s;
                            let ty_dir = rx * s + ry * c;
                            let px = (qx + tx_dir * 2.2).rem_euclid(GRID_W as f32);
                            let py = (qy + ty_dir * 2.2).clamp(4.0, (GRID_H - 5) as f32);
                            let ok = if sp.is_aquatic() {
                                planet_ref.is_water_at(px, py)
                            } else {
                                !planet_ref.is_water_at(px, py)
                            };
                            if ok {
                                rx = tx_dir;
                                ry = ty_dir;
                                break;
                            }
                        }
                    }
                }

                let rlen = (rx * rx + ry * ry).sqrt().max(0.001);
                AgentDecision {
                    vx: rx / rlen,
                    vy: ry / rlen,
                    state,
                    prey_target,
                }
            })
            .collect_into_vec(&mut self.decisions);

        let mut killed = vec![false; n];
        let mut newborns: Vec<(Species, f32, f32, f32, f32, f32, f32, u32)> = Vec::new();
        let herbivore_cap = (max_population as f32 * 0.68) as usize;
        let predator_cap = (max_population as f32 * 0.20) as usize;
        let other_cap = (max_population as f32 * 0.14) as usize;
        let mut cur_herb = self.herbivore_count;
        let mut cur_pred = self.predator_count;
        let mut cur_other = self.aquatic_aerial_count;

        for i in 0..n {
            if killed[i] {
                continue;
            }
            let dec = &self.decisions[i];
            self.vx[i] = dec.vx;
            self.vy[i] = dec.vy;
            self.state[i] = dec.state;

            let sp = self.species[i];
            let speed = match (sp, dec.state) {
                (Species::Eagle, _) => 16.0,
                (Species::Fish, _) => 7.0,
                (Species::Deer, FaunaState::Fleeing) => 14.0,
                (Species::Deer, _) => 8.0,
                (Species::Bison, FaunaState::Fleeing) => 11.0,
                (Species::Bison, _) => 6.0,
                (Species::Boar, FaunaState::Fleeing) => 11.5,
                (Species::Boar, _) => 7.0,
                (Species::Wolf, FaunaState::Hunting) => 15.0,
                (Species::Wolf, _) => 9.0,
                (Species::Bear, FaunaState::Hunting) => 12.5,
                (Species::Bear, _) => 7.0,
            };

            let nx = (self.x[i] + self.vx[i] * speed * sim_dt).rem_euclid(GRID_W as f32);
            let ny = (self.y[i] + self.vy[i] * speed * sim_dt).clamp(6.0, (GRID_H - 7) as f32);

            let valid_pos = if sp.is_aerial() {
                true
            } else if sp.is_aquatic() {
                planet.is_water_at(nx, ny)
            } else {
                !planet.is_water_at(nx, ny)
            };

            if valid_pos {
                self.x[i] = nx;
                self.y[i] = ny;
            } else {
                self.vx[i] = -self.vx[i];
                self.vy[i] = -self.vy[i];
            }

            self.age_days[i] += sim_dt;
            let meta_cost = if sp.is_predator() {
                3.4 * sim_dt
            } else if sp.is_aerial() || sp.is_aquatic() {
                1.6 * sim_dt
            } else {
                3.1 * sim_dt
            };
            self.energy[i] -= meta_cost;

            if sp.is_herbivore_prey() {
                if self.energy[i] < self.max_energy[i] * 0.92 {
                    let eaten = planet.graze_at(self.x[i], self.y[i], 0.16 * sim_dt);
                    self.energy[i] = (self.energy[i] + eaten * 98.0).min(self.max_energy[i]);
                }
                if self.energy[i] > self.max_energy[i] * 0.84
                    && cur_herb < herbivore_cap
                    && self.ids.len() + newborns.len() < max_population
                    && self.age_days[i] > 6.0
                {
                    self.energy[i] *= 0.52;
                    let ox = (self.x[i] + self.rng.gen_range(-1.2..1.2)).rem_euclid(GRID_W as f32);
                    let oy =
                        (self.y[i] + self.rng.gen_range(-1.2..1.2)).clamp(6.0, (GRID_H - 7) as f32);
                    let (bx, by) = if !planet.is_water_at(ox, oy) {
                        (ox, oy)
                    } else {
                        (self.x[i], self.y[i])
                    };
                    cur_herb += 1;
                    self.record_birth_courtship(courtship, i, bx, by);
                    newborns.push((
                        sp,
                        bx,
                        by,
                        -self.vx[i],
                        -self.vy[i],
                        self.max_energy[i] * 0.45,
                        self.max_energy[i],
                        self.generation[i] + 1,
                    ));
                }
            } else if sp.is_predator() {
                if let Some(target_idx) = dec.prey_target {
                    if target_idx < n
                        && !killed[target_idx]
                        && self.species[target_idx].is_herbivore_prey()
                    {
                        killed[target_idx] = true;
                        self.energy[i] = (self.energy[i] + 68.0).min(self.max_energy[i]);
                    }
                }
                if self.energy[i] > self.max_energy[i] * 0.82
                    && cur_pred < predator_cap
                    && self.ids.len() + newborns.len() < max_population
                    && self.age_days[i] > 9.0
                {
                    self.energy[i] *= 0.50;
                    let ox = (self.x[i] + self.rng.gen_range(-1.2..1.2)).rem_euclid(GRID_W as f32);
                    let oy =
                        (self.y[i] + self.rng.gen_range(-1.2..1.2)).clamp(6.0, (GRID_H - 7) as f32);
                    let (bx, by) = if !planet.is_water_at(ox, oy) {
                        (ox, oy)
                    } else {
                        (self.x[i], self.y[i])
                    };
                    cur_pred += 1;
                    self.record_birth_courtship(courtship, i, bx, by);
                    newborns.push((
                        sp,
                        bx,
                        by,
                        -self.vx[i],
                        -self.vy[i],
                        self.max_energy[i] * 0.45,
                        self.max_energy[i],
                        self.generation[i] + 1,
                    ));
                }
            } else {
                // Fish & Eagles regenerate energy naturally in their domains
                self.energy[i] = (self.energy[i] + 2.2 * sim_dt).min(self.max_energy[i]);
                if self.energy[i] > self.max_energy[i] * 0.90
                    && cur_other < other_cap
                    && self.ids.len() + newborns.len() < max_population
                    && self.age_days[i] > 20.0
                    && self.rng.gen_bool(0.08)
                {
                    self.energy[i] *= 0.55;
                    cur_other += 1;
                    self.record_birth_courtship(courtship, i, self.x[i], self.y[i]);
                    newborns.push((
                        sp,
                        self.x[i],
                        self.y[i],
                        -self.vx[i],
                        -self.vy[i],
                        self.max_energy[i] * 0.5,
                        self.max_energy[i],
                        self.generation[i] + 1,
                    ));
                }
            }

            let max_age = if sp.is_predator() { 220.0 } else { 190.0 };
            if self.energy[i] <= 0.0 || self.age_days[i] > max_age {
                killed[i] = true;
            }
        }

        for i in (0..n).rev() {
            if killed[i] && i < self.active_len() {
                self.remove_at(i);
                self.total_deaths += 1;
            }
        }

        for (sp, px, py, vx, vy, e, max_e, gen) in newborns {
            self.push_agent(sp, px, py, vx, vy, e, max_e, gen);
            self.total_births += 1;
        }

        self.recount();
        if self.herbivore_count < 160 && self.len() + 120 < max_population {
            self.spawn_batch(planet, Species::Deer, 60);
            self.spawn_batch(planet, Species::Bison, 30);
            self.spawn_batch(planet, Species::Boar, 30);
        }
        // No artificial predator pipeline. Only a last-resort founder pair
        // prevents total extinction before human hunting can shape the niche.
        if self.predator_count < 6 && self.len() + 3 < max_population {
            self.spawn_batch(planet, Species::Wolf, 2);
        }

        self.last_step_ms = t0.elapsed().as_secs_f32() * 1000.0;
    }

    /// Record the courtship that leads to a juvenile at a real breeding event.
    /// Partner is the nearest same-species adult; a lone parent pairs with
    /// itself so the animation still reads as family life.
    fn record_birth_courtship(
        &self,
        courtship: &mut CourtshipSystem,
        i: usize,
        bx: f32,
        by: f32,
    ) {
        if i >= self.ids.len() {
            return;
        }
        let partner = self.nearest_same_species_adult(i, 12.0);
        courtship.record_animal(self.ids[i], partner, self.species[i], bx, by);
    }

    fn nearest_same_species_adult(&self, i: usize, radius: f32) -> u64 {
        let sp = self.species[i];
        let mut best = self.ids[i];
        let mut best_d2 = radius * radius;
        let x = self.x[i];
        let y = self.y[i];
        let half_w = GRID_W as f32 * 0.5;
        for j in 0..self.active_len() {
            if j == i || self.species[j] != sp || self.age_days[j] < 6.0 {
                continue;
            }
            let mut dx = (self.x[j] - x).abs();
            if dx > half_w {
                dx = GRID_W as f32 - dx;
            }
            let dy = self.y[j] - y;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best = self.ids[j];
            }
        }
        best
    }

    pub fn remove_at(&mut self, i: usize) {
        if i >= self.ids.len() {
            return;
        }
        let active = self.active_len();
        if i < active {
            let last = self.ids.len() - 1;
            self.swap_rows(i, active - 1);
            if active - 1 != last {
                self.swap_rows(active - 1, last);
            }
            fauna_rows_pop!(self);
            self.active_count = active - 1;
        } else {
            let last = self.ids.len() - 1;
            if i != last {
                self.swap_rows(i, last);
            }
            fauna_rows_pop!(self);
        }
    }

    pub fn recount(&mut self) {
        let mut h = 0;
        let mut p = 0;
        let mut o = 0;
        for &sp in &self.species {
            if sp.is_herbivore_prey() {
                h += 1;
            } else if sp.is_predator() {
                p += 1;
            } else {
                o += 1;
            }
        }
        self.herbivore_count = h;
        self.predator_count = p;
        self.aquatic_aerial_count = o;
    }

    pub fn find_closest_at(&self, px: f32, py: f32, max_dist: f32) -> Option<usize> {
        let mut best = None;
        let mut best_d2 = max_dist * max_dist;
        for i in 0..self.ids.len() {
            let dx = SpatialGrid::wrapped_dx(px, self.x[i]);
            let dy = self.y[i] - py;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best = Some(i);
            }
        }
        best
    }

    pub fn snapshot_by_id(&self, id: u64) -> Option<FaunaSnapshot> {
        let idx = self.ids.iter().position(|&x| x == id)?;
        Some(FaunaSnapshot {
            id: self.ids[idx],
            species: self.species[idx],
            x: self.x[idx],
            y: self.y[idx],
            energy: self.energy[idx],
            max_energy: self.max_energy[idx],
            age_days: self.age_days[idx],
            generation: self.generation[idx],
            state: self.state[idx],
        })
    }
}

fn tier_index(tier: FaunaTier) -> usize {
    match tier {
        FaunaTier::Herbivore => 0,
        FaunaTier::Predator => 1,
        FaunaTier::Other => 2,
    }
}

fn fauna_spawn_position(
    planet: &Planet,
    region: usize,
    species: Species,
    rng: &mut StdRng,
) -> Option<(f32, f32)> {
    let cx = region % crate::sim::cohorts::COHORT_COLS;
    let cy = (region / crate::sim::cohorts::COHORT_COLS).min(crate::sim::cohorts::COHORT_ROWS - 1);
    let x0 = (cx * crate::sim::cohorts::REGION_TILE_W) as f32;
    let y0 = (cy * crate::sim::cohorts::REGION_TILE_H) as f32;
    let w = crate::sim::cohorts::REGION_TILE_W as f32;
    let h = crate::sim::cohorts::REGION_TILE_H as f32;
    let valid = |px: f32, py: f32| -> bool {
        let water = planet.is_water_at(px, py);
        if species.is_aquatic() {
            water
        } else if species.is_aerial() {
            true
        } else {
            !water
        }
    };
    for _ in 0..32 {
        let px = rng.gen_range(x0..(x0 + w)).rem_euclid(GRID_W as f32);
        let py = rng.gen_range(y0..(y0 + h)).clamp(6.0, (GRID_H - 7) as f32);
        if valid(px, py) {
            return Some((px, py));
        }
    }
    let mut y = y0 as usize;
    while y < (y0 as usize + crate::sim::cohorts::REGION_TILE_H).min(GRID_H) {
        let mut x = x0 as usize;
        while x < (x0 as usize + crate::sim::cohorts::REGION_TILE_W).min(GRID_W) {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            if valid(px, py) {
                return Some((px, py));
            }
            x += 4;
        }
        y += 4;
    }
    None
}
