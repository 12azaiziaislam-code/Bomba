use crate::sim::cohorts::{
    cohort_region_at, cohort_region_center, CohortSystem, FaunaTier, ACTIVE_REGION, COHORT_REGIONS,
};
use crate::sim::planet::{Biome, Planet, GRID_H, GRID_W};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};
use std::time::Instant;

/// Maximum smoothed steering turn, in radians per simulated day.  At the
/// fastest sub-step (0.45 days) this still caps a single tick at ~1.1 rad, so
/// an animal arcs into a new direction instead of snapping to it.
pub const MAX_TURN_RATE: f32 = 2.4;

/// `cos(heading)` must clear this deadband before the sprite mirror flips.
/// Heading jitter near straight up/down therefore cannot flip the sprite every
/// frame.
const FACING_DEADBAND: f32 = 0.20;

/// Distance (tiles) at which same-species herbivores feel herd cohesion.
const HERD_RADIUS: f32 = 12.0;
/// Weights that blend neighbour separation / cohesion into the desired walk
/// direction. Separation dominates so a herd never collapses into a stack.
const SEPARATION_WEIGHT: f32 = 1.7;
const COHESION_WEIGHT: f32 = 0.42;

/// Herbivores alternate between roaming and short grazing/resting windows.
/// The window is a pure function of age, so it is deterministic and survives
/// saves without extra state.
const REST_PERIOD_DAYS: f32 = 14.0;
const REST_WINDOW_DAYS: f32 = 3.0;

/// Hard overlap resolution: minimum centre distance as a fraction of the
/// species' personal-space radius, and the maximum correction per tick.
const HARD_SEPARATION_FRACTION: f32 = 0.7;
const PUSH_QUERY_RADIUS: f32 = 4.0;
const MAX_PUSH_PER_TICK: f32 = 1.6;

/// Difference between two headings, wrapped into `[-PI, PI]`.
#[inline]
pub fn wrap_angle(a: f32) -> f32 {
    (a + PI).rem_euclid(TAU) - PI
}

#[inline]
fn ground_living(sp: Species) -> bool {
    !sp.is_aerial() && !sp.is_aquatic()
}

#[inline]
fn share_domain(a: Species, b: Species) -> bool {
    (ground_living(a) && ground_living(b))
        || (a.is_aquatic() && b.is_aquatic())
        || (a.is_aerial() && b.is_aerial())
}

#[inline]
fn position_valid(planet: &Planet, sp: Species, x: f32, y: f32) -> bool {
    if sp.is_aerial() {
        true
    } else if sp.is_aquatic() {
        planet.is_water_at(x, y)
    } else {
        !planet.is_water_at(x, y)
    }
}

/// Deterministic rest phase derived from id, so herd members do not all stop
/// at the same instant.
#[inline]
fn resting_phase(age_days: f32, id: u64) -> bool {
    let offset = ((id.wrapping_mul(0x9E37_79B1) >> 8) & 0xFFFF) as f32 / 65_536.0
        * REST_PERIOD_DAYS;
    (age_days + offset).rem_euclid(REST_PERIOD_DAYS) < REST_WINDOW_DAYS
}

/// Stable direction used when two animals occupy the exact same point.
#[inline]
fn pair_angle(a: u64, b: u64) -> f32 {
    let h = a
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(17)
        ^ b.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    ((h >> 11) & 0xFFFF) as f32 / 65_536.0 * TAU
}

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

    /// Personal-space radius in tiles. Used both for soft separation steering
    /// and, scaled down, for hard overlap resolution.
    pub fn personal_space(self) -> f32 {
        match self {
            Species::Bison | Species::Bear => 3.2,
            Species::Wolf => 2.4,
            Species::Eagle => 2.0,
            Species::Fish => 1.6,
            _ => 2.2,
        }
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

    /// Visit every cached neighbour within `radius` of `(qx, qy)`.
    ///
    /// The callback receives `(index, dx, dy, d2)` with world-wrapped `dx`.
    /// Iteration order is the deterministic grid/cell/chain order used by
    /// `rebuild`, so steering sums are reproducible frame to frame.
    pub fn for_each_neighbor<F>(
        &self,
        self_idx: usize,
        qx: f32,
        qy: f32,
        radius: f32,
        xs: &[f32],
        ys: &[f32],
        mut visit: F,
    ) where
        F: FnMut(usize, f32, f32, f32),
    {
        let cell_r = (radius / self.cell_size).ceil() as i32;
        let cx0 = (qx / self.cell_size).floor() as i32;
        let cy0 = (qy / self.cell_size).floor() as i32;
        let r2 = radius * radius;
        let cols = self.cols as i32;
        for dy in -cell_r..=cell_r {
            let cy = cy0 + dy;
            if cy < 0 || cy >= self.rows as i32 {
                continue;
            }
            for dx in -cell_r..=cell_r {
                let cx = (cx0 + dx).rem_euclid(cols) as usize;
                let mut cur = self.heads[(cy as usize) * self.cols + cx];
                while cur >= 0 {
                    let idx = cur as usize;
                    cur = self.next[idx];
                    if idx == self_idx {
                        continue;
                    }
                    let ddx = Self::wrapped_dx(qx, xs[idx]);
                    let ddy = ys[idx] - qy;
                    let d2 = ddx * ddx + ddy * ddy;
                    if d2 <= r2 {
                        visit(idx, ddx, ddy, d2);
                    }
                }
            }
        }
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
    /// Desired unit direction after terrain avoidance, before smoothing.
    dir_x: f32,
    dir_y: f32,
    state: FaunaState,
    prey_target: Option<usize>,
    /// Grazing/resting: hold heading and speed, do not advance the gait.
    idle: bool,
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
        $s.heading.swap($a, $b);
        $s.facing.swap($a, $b);
        $s.walk_phase.swap($a, $b);
        $s.moving.swap($a, $b);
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
        let _ = $s.heading.pop();
        let _ = $s.facing.pop();
        let _ = $s.walk_phase.pop();
        let _ = $s.moving.pop();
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

    /// Smoothed heading (radians). Only updated while the animal is actually
    /// steering; idle animals keep the last heading instead of jittering.
    pub heading: Vec<f32>,
    /// Sprite mirror with hysteresis: `-1` faces left, `+1` faces right.
    pub facing: Vec<i8>,
    /// Gait phase; advances only with real displacement.
    pub walk_phase: Vec<f32>,
    /// True when the animal displaced this tick (drives the gait / bob).
    pub moving: Vec<bool>,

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
            heading: Vec::with_capacity(12000),
            facing: Vec::with_capacity(12000),
            walk_phase: Vec::with_capacity(12000),
            moving: Vec::with_capacity(12000),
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
        self.heading.push(vy.atan2(vx));
        self.facing.push(if vx < 0.0 { -1 } else { 1 });
        self.walk_phase.push(0.0);
        self.moving.push(false);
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

    pub fn step(&mut self, planet: &mut Planet, dt_days: f32, max_population: usize) {
        self.step_internal(planet, dt_days, max_population);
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
    ) {
        self.sync_cohort_lod(planet, cohorts, focus, transition_budget);
        self.reconcile_cohorts(planet, cohorts, max_population);
        self.step_internal(planet, dt_days, max_population);
    }

    fn step_internal(&mut self, planet: &mut Planet, dt_days: f32, max_population: usize) {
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
        let ages = &self.age_days;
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

                // Slowly varying wander noise.  It depends on age (a smooth
                // clock) rather than on energy bits, so the desired direction
                // never changes discontinuously tick to tick.
                let phase = ((ids[i].wrapping_mul(2_654_435_761) >> 8) & 1023) as f32
                    / 1024.0
                    * TAU;
                let j_angle = (ages[i] * 0.9 + phase).sin()
                    * if sp.is_aerial() { 0.30 } else { 0.42 };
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

                // Personal space / herd steering from the spatial grid.  The
                // sums are normalised so cost and influence stay bounded even
                // inside a dense herd.
                let mut sep_x = 0.0f32;
                let mut sep_y = 0.0f32;
                let mut coh_x = 0.0f32;
                let mut coh_y = 0.0f32;
                let mut crowding = false;
                if ground_living(sp) {
                    let personal = sp.personal_space();
                    let personal2 = personal * personal;
                    spatial.for_each_neighbor(
                        i,
                        qx,
                        qy,
                        HERD_RADIUS,
                        xs,
                        ys,
                        |j, ndx, ndy, nd2| {
                            if !ground_living(sps[j]) {
                                return;
                            }
                            let d = nd2.sqrt().max(1e-3);
                            let ux = ndx / d;
                            let uy = ndy / d;
                            if nd2 < personal2 {
                                let w = 1.0 - d / personal;
                                sep_x -= ux * w;
                                sep_y -= uy * w;
                                crowding = true;
                            }
                            if sps[j] == sp && !sp.is_predator() {
                                // Pull toward same-species herd mates, with
                                // distance weighting so close animals are held
                                // apart by separation instead of stacking.
                                let w = (d / HERD_RADIUS).clamp(0.0, 1.0);
                                coh_x += ux * w;
                                coh_y += uy * w;
                            }
                        },
                    );
                    let sl = (sep_x * sep_x + sep_y * sep_y).sqrt();
                    if sl > 1e-3 {
                        sep_x /= sl;
                        sep_y /= sl;
                    }
                    let cl = (coh_x * coh_x + coh_y * coh_y).sqrt();
                    if cl > 1e-3 {
                        coh_x /= cl;
                        coh_y /= cl;
                    }
                }

                let jlen = (rx * rx + ry * ry).sqrt().max(0.001);
                let mut steer_x = rx / jlen + sep_x * SEPARATION_WEIGHT + coh_x * COHESION_WEIGHT;
                let mut steer_y = ry / jlen + sep_y * SEPARATION_WEIGHT + coh_y * COHESION_WEIGHT;
                if qy < 10.0 {
                    steer_y = steer_y.abs() + 0.45;
                } else if qy > (GRID_H as f32 - 11.0) {
                    steer_y = -steer_y.abs() - 0.45;
                }
                let slen = (steer_x * steer_x + steer_y * steer_y).sqrt().max(0.001);
                steer_x /= slen;
                steer_y /= slen;

                // Grazing / resting herbivores hold their heading and gait.
                // Crowding wakes them so personal space is still enforced.
                let idle = sp.is_herbivore_prey()
                    && state == FaunaState::Wandering
                    && !crowding
                    && resting_phase(ages[i], ids[i]);

                AgentDecision {
                    dir_x: steer_x,
                    dir_y: steer_y,
                    state,
                    prey_target,
                    idle,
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

            // Turn the stored heading toward the desired direction at a
            // bounded rate.  The old code derived velocity straight from the
            // (jittering) target and could flip 180 degrees in one tick.
            let mut moved = 0.0f32;
            if !dec.idle {
                let desired = dec.dir_y.atan2(dec.dir_x);
                let max_turn = MAX_TURN_RATE * sim_dt;
                let turn = wrap_angle(desired - self.heading[i]).clamp(-max_turn, max_turn);
                self.heading[i] = wrap_angle(self.heading[i] + turn);
                let hx = self.heading[i].cos();
                let hy = self.heading[i].sin();
                self.vx[i] = hx;
                self.vy[i] = hy;

                let step = speed * sim_dt;
                let nx = (self.x[i] + hx * step).rem_euclid(GRID_W as f32);
                let ny = (self.y[i] + hy * step).clamp(6.0, (GRID_H - 7) as f32);
                if position_valid(planet, sp, nx, ny) {
                    self.x[i] = nx;
                    self.y[i] = ny;
                    moved = step;
                } else {
                    // Slide along whichever axis keeps the animal on legal
                    // ground.  Never reflect the heading; the steering probe
                    // will turn it away over the next few ticks instead.
                    let sx = (self.x[i] + hx * step).rem_euclid(GRID_W as f32);
                    if position_valid(planet, sp, sx, self.y[i]) {
                        self.x[i] = sx;
                        moved = (hx * step).abs();
                    }
                    let sy = (self.y[i] + hy * step).clamp(6.0, (GRID_H - 7) as f32);
                    if position_valid(planet, sp, self.x[i], sy) {
                        self.y[i] = sy;
                        moved = moved.max((hy * step).abs());
                    }
                }
            }

            if moved > 1e-4 {
                self.walk_phase[i] = (self.walk_phase[i] + moved * 1.1).rem_euclid(TAU);
                self.moving[i] = true;
            } else {
                self.moving[i] = false;
            }

            // Sprite mirror hysteresis: only flip once the smoothed heading
            // clearly points the other way.
            let hx = self.heading[i].cos();
            if hx > FACING_DEADBAND {
                self.facing[i] = 1;
            } else if hx < -FACING_DEADBAND {
                self.facing[i] = -1;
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

        // Deterministic one-pass overlap resolution over the existing grid:
        // two animals may never occupy the same point.
        let active_now = self.active_len();
        self.resolve_overlaps(active_now, planet);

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

    /// One deterministic push-apart pass for exact overlaps.
    ///
    /// Neighbour pairs are found through the (rebuilt) spatial grid, so the
    /// cost stays O(n) in the number of active agents.  Corrections are
    /// symmetric, capped per tick, and terrain-checked: an animal is never
    /// pushed into water it cannot inhabit.
    fn resolve_overlaps(&mut self, n: usize, planet: &Planet) {
        if n < 2 {
            return;
        }
        self.spatial.rebuild(&self.x[..n], &self.y[..n]);
        let mut push_x = vec![0.0f32; n];
        let mut push_y = vec![0.0f32; n];
        {
            let spatial = &self.spatial;
            let xs = &self.x;
            let ys = &self.y;
            let ids = &self.ids;
            let sps = &self.species;
            for i in 0..n {
                let min_i = sps[i].personal_space() * HARD_SEPARATION_FRACTION;
                spatial.for_each_neighbor(
                    i,
                    xs[i],
                    ys[i],
                    PUSH_QUERY_RADIUS,
                    xs,
                    ys,
                    |j, dx, dy, d2| {
                        if j <= i || !share_domain(sps[i], sps[j]) {
                            return;
                        }
                        let min_sep =
                            (min_i + sps[j].personal_space() * HARD_SEPARATION_FRACTION) * 0.5;
                        if d2 >= min_sep * min_sep {
                            return;
                        }
                        let d = d2.sqrt();
                        let (ux, uy) = if d > 1e-3 {
                            (dx / d, dy / d)
                        } else {
                            // Identical points: deterministic pair direction.
                            let a = pair_angle(ids[i], ids[j]);
                            (a.cos(), a.sin())
                        };
                        let half = (min_sep - d).max(0.0) * 0.5;
                        push_x[i] -= ux * half;
                        push_y[i] -= uy * half;
                        push_x[j] += ux * half;
                        push_y[j] += uy * half;
                    },
                );
            }
        }
        for i in 0..n {
            let px = push_x[i];
            let py = push_y[i];
            if px.abs() < 1e-5 && py.abs() < 1e-5 {
                continue;
            }
            let len = (px * px + py * py).sqrt();
            let scale = if len > MAX_PUSH_PER_TICK {
                MAX_PUSH_PER_TICK / len
            } else {
                1.0
            };
            let nx = (self.x[i] + px * scale).rem_euclid(GRID_W as f32);
            let ny = (self.y[i] + py * scale).clamp(6.0, (GRID_H - 7) as f32);
            if position_valid(planet, self.species[i], nx, ny) {
                self.x[i] = nx;
                self.y[i] = ny;
                self.walk_phase[i] =
                    (self.walk_phase[i] + len * scale * 1.1).rem_euclid(TAU);
                self.moving[i] = true;
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_world(seed: u64) -> (Planet, FaunaWorld) {
        let planet = Planet::generate(seed);
        let mut fauna = FaunaWorld::new(seed, &planet, 0, 0);
        fauna.ids.clear();
        fauna.species.clear();
        fauna.x.clear();
        fauna.y.clear();
        fauna.vx.clear();
        fauna.vy.clear();
        fauna.energy.clear();
        fauna.max_energy.clear();
        fauna.age_days.clear();
        fauna.generation.clear();
        fauna.state.clear();
        fauna.heading.clear();
        fauna.facing.clear();
        fauna.walk_phase.clear();
        fauna.moving.clear();
        fauna.cohort_region.clear();
        fauna.active_count = 0;
        fauna.recount();
        (planet, fauna)
    }

    /// An interior land tile with an open ring around it, so push-apart and
    /// steering never hit water in the test.
    fn open_land(planet: &Planet) -> (f32, f32) {
        for y in (24..GRID_H - 24).step_by(9) {
            for x in (24..GRID_W - 24).step_by(9) {
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;
                let clear = (0..8).all(|k| {
                    let a = k as f32 / 8.0 * TAU;
                    !planet.is_water_at(px + a.cos() * 8.0, py + a.sin() * 8.0)
                });
                if clear && !planet.is_water_at(px, py) {
                    return (px, py);
                }
            }
        }
        panic!("no open land tile in generated planet");
    }

    fn rest_offset(id: u64) -> f32 {
        ((id.wrapping_mul(0x9E37_79B1) >> 8) & 0xFFFF) as f32 / 65_536.0 * REST_PERIOD_DAYS
    }

    fn force_rest(f: &mut FaunaWorld, i: usize) {
        f.age_days[i] = (0.01 - rest_offset(f.ids[i])).rem_euclid(REST_PERIOD_DAYS);
    }

    fn force_roam(f: &mut FaunaWorld, i: usize) {
        f.age_days[i] = (REST_WINDOW_DAYS + 1.0 - rest_offset(f.ids[i]))
            .rem_euclid(REST_PERIOD_DAYS);
    }

    fn dist(f: &FaunaWorld, a: usize, b: usize) -> f32 {
        let dx = SpatialGrid::wrapped_dx(f.x[a], f.x[b]);
        let dy = f.y[b] - f.y[a];
        (dx * dx + dy * dy).sqrt()
    }

    #[test]
    fn fauna_idle_heading_is_stable_and_gait_freezes() {
        let (mut planet, mut fauna) = empty_world(7);
        let (x, y) = open_land(&planet);
        fauna.push_agent(Species::Deer, x, y, 1.0, 0.0, 100.0, 105.0, 1);
        force_rest(&mut fauna, 0);
        let heading = fauna.heading[0];
        let facing = fauna.facing[0];
        let phase = fauna.walk_phase[0];
        let px = fauna.x[0];
        let py = fauna.y[0];

        for _ in 0..60 {
            fauna.step(&mut planet, 0.03, 1);
            assert_eq!(fauna.heading[0].to_bits(), heading.to_bits());
            assert_eq!(fauna.facing[0], facing);
            assert_eq!(fauna.walk_phase[0].to_bits(), phase.to_bits());
            assert!(!fauna.moving[0], "idle animal must not walk");
            assert_eq!(fauna.x[0].to_bits(), px.to_bits());
            assert_eq!(fauna.y[0].to_bits(), py.to_bits());
        }
    }

    #[test]
    fn fauna_walk_phase_freezes_and_resumes_with_movement() {
        let (mut planet, mut fauna) = empty_world(13);
        let (x, y) = open_land(&planet);
        fauna.push_agent(Species::Deer, x, y, 1.0, 0.0, 100.0, 105.0, 1);

        force_rest(&mut fauna, 0);
        let frozen = fauna.walk_phase[0];
        for _ in 0..25 {
            fauna.step(&mut planet, 0.03, 1);
        }
        assert!(
            (fauna.walk_phase[0] - frozen).abs() < 1e-6,
            "gait phase must not advance while idle"
        );

        force_roam(&mut fauna, 0);
        let start = fauna.walk_phase[0];
        for _ in 0..20 {
            fauna.step(&mut planet, 0.03, 1);
        }
        assert!(
            (fauna.walk_phase[0] - start).abs() > 1e-3 || fauna.moving[0],
            "gait must advance once the animal moves"
        );
    }

    #[test]
    fn fauna_identical_positions_push_apart_deterministically() {
        let (mut planet, mut fauna) = empty_world(21);
        let (x, y) = open_land(&planet);
        fauna.push_agent(Species::Deer, x, y, 1.0, 0.0, 100.0, 105.0, 1);
        fauna.push_agent(Species::Deer, x, y, 1.0, 0.0, 100.0, 105.0, 1);
        force_rest(&mut fauna, 0);
        force_rest(&mut fauna, 1);

        assert!(dist(&fauna, 0, 1) < 1e-4);
        for _ in 0..6 {
            fauna.step(&mut planet, 0.05, 1);
        }
        assert!(
            dist(&fauna, 0, 1) > 1.0,
            "overlapping animals must be separated, got {}",
            dist(&fauna, 0, 1)
        );
        assert!(fauna.x.iter().all(|v| v.is_finite()));
        assert!(fauna.y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn fauna_turn_rate_is_bounded_every_tick() {
        let (mut planet, mut fauna) = empty_world(29);
        let (x, y) = open_land(&planet);
        // Heading starts opposite to the desired walk direction, forcing the
        // maximum turn for several ticks.
        fauna.push_agent(Species::Deer, x, y, -1.0, 0.0, 100.0, 105.0, 1);
        force_roam(&mut fauna, 0);

        let dt = 0.05f32;
        let bound = MAX_TURN_RATE * dt + 1e-4;
        let mut previous = fauna.heading[0];
        let mut turned = 0.0f32;
        for _ in 0..80 {
            fauna.step(&mut planet, dt, 1);
            let delta = wrap_angle(fauna.heading[0] - previous).abs();
            assert!(
                delta <= bound,
                "heading turned {delta} rad in one tick (bound {bound})"
            );
            turned += delta;
            previous = fauna.heading[0];
        }
        assert!(turned > 0.2, "the animal should actually steer");
    }
}
