//! Data-driven weather / climate layer.
//!
//! What is simulated:
//! - A seasonal rainfall field over the existing 1280x640 grid, driven by
//!   latitude bands, the solar season factor, baseline terrain moisture and a
//!   cheap moving storm-wave pattern.
//! - A one-day water balance per land tile: rainfall input, evapotranspiration,
//!   infiltration, runoff and standing water. Flooding is the runoff/soil
//!   excess above local capacity, not a decorative effect.
//! - Soil moisture and slow soil fertility. Drought dries soil and kills
//!   biomass; floods damage biomass and wash out fertility; fire consumes fuel
//!   and fertility; heavy grazing on dry land and road/settlement pressure
//!   create a slow desertification feedback.
//! - A bounded cellular wildfire front that spreads downwind with fuel and
//!   dryness, plus seeded natural ignitions (lightning during storms or heat).
//!
//! What is approximate:
//! - No atmospheric circulation solver. Wind is a smooth seasonal vector and
//!   orographic lift is a local elevation-gradient proxy.
//! - Each weather update is exactly one simulated day. `Simulation::advance`
//!   caps updates per call, so extreme time scales advance climate more slowly
//!   than wall-clock elapsed days.
//! - Fire spread is stochastic and capped per update; it is a plausible front,
//!   not a physical combustion model.
//! - Region habitability is a sampled index for migration decisions, not a
//!   population/consumption model. Civilization and beings can read it but are
//!   intentionally not rewritten here.

use crate::sim::planet::{soil_capacity, Planet, GRID_H, GRID_W};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::time::Instant;

/// Migration/readability regions are 40x40 tiles on the 1280x640 world grid.
pub const REGION_W: usize = 32;
pub const REGION_H: usize = 16;
pub const REGIONS: usize = REGION_W * REGION_H;
const REGION_TILE_W: usize = GRID_W / REGION_W;
const REGION_TILE_H: usize = GRID_H / REGION_H;

/// The climate is integrated in one-day chunks. Bounded work per advance.
pub const WEATHER_STEP_DAYS: f32 = 1.0;
pub const MAX_WEATHER_STEPS_PER_ADVANCE: usize = 1;

/// Hard cap on simultaneously tracked burning tiles (memory + work bound).
const MAX_BURNING_CELLS: usize = 12_000;
/// Bounded fire-front work per weather update.
const FIRE_CELLS_PER_UPDATE: usize = 2_048;
/// Active fronts older/extra are dropped so rendering and anomaly work stay
/// bounded even if a legacy save carries a long episode list.
pub const MAX_ACTIVE_EPISODES: usize = 24;

#[derive(Clone, Debug)]
pub struct WeatherEvent {
    pub year: f64,
    pub message: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpisodeKind {
    Drought,
    Storm,
}

impl EpisodeKind {
    pub fn name(self) -> &'static str {
        match self {
            EpisodeKind::Drought => "drought",
            EpisodeKind::Storm => "storm system",
        }
    }

    /// Short English label for the compact weather card.
    pub fn front_name(self) -> &'static str {
        match self {
            EpisodeKind::Drought => "Drought front",
            EpisodeKind::Storm => "Storm front",
        }
    }
}

#[derive(Clone, Debug)]
pub struct WeatherEpisode {
    pub kind: EpisodeKind,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub intensity: f32,
    pub remaining_days: f32,
}

/// Derived, read-only snapshot of the strongest active front. This is computed
/// on demand from [`WeatherSystem::episodes`]; it is never serialized, so saves
/// keep their existing layout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeatherFront {
    pub kind: EpisodeKind,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    /// Bounded 0..1.
    pub intensity: f32,
    /// Remaining simulated days, at least 0.
    pub remaining_days: f32,
    /// Number of 40x40-tile regions whose centre lies inside the front.
    pub affected_regions: usize,
}

#[inline]
fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        fallback
    }
}

#[inline]
fn bounded(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    finite_or(value, fallback).clamp(min, max)
}

#[inline]
fn wrap_world_x(x: f32) -> f32 {
    finite_or(x, 0.0).rem_euclid(GRID_W as f32)
}

#[inline]
fn clamp_world_y(y: f32) -> f32 {
    finite_or(y, 0.0).clamp(0.0, (GRID_H - 1) as f32)
}

/// Read-only habitability/migration view for one 40x40-tile region.
/// Civilization/beings code may use these values to move agents; this module
/// does not move them itself.
#[derive(Clone, Copy, Debug)]
pub struct RegionPressure {
    /// 0..1: food, water, fertility and temperature comfort, reduced by hazards.
    pub habitability: f32,
    /// 0..1: local food scarcity (high = people should leave).
    pub food_pressure: f32,
    /// 0..1: soil-moisture deficit.
    pub drought: f32,
    /// 0..1: standing-water / runoff pressure.
    pub flood: f32,
    /// 0..1: active fire pressure.
    pub fire: f32,
    /// Mean fraction of soil capacity (0..1).
    pub soil_moisture: f32,
    /// Mean soil fertility (0..1).
    pub soil_fertility: f32,
    /// Mean biomass / carrying capacity (0..1).
    pub biomass_fraction: f32,
    /// Composite push factor for migration (high = leave).
    pub migration_pressure: f32,
}

impl Default for RegionPressure {
    fn default() -> Self {
        Self {
            habitability: 0.0,
            food_pressure: 0.0,
            drought: 0.0,
            flood: 0.0,
            fire: 0.0,
            soil_moisture: 0.0,
            soil_fertility: 0.0,
            biomass_fraction: 0.0,
            migration_pressure: 0.0,
        }
    }
}

pub struct WeatherSystem {
    rng: StdRng,
    seed: u64,
    pub(crate) phase: f32,
    /// Prevailing wind components (normalized-ish), used by fire spread.
    pub wind_x: f32,
    pub wind_y: f32,

    pub episodes: Vec<WeatherEpisode>,
    pub event_log: VecDeque<WeatherEvent>,
    pub pressures: Vec<RegionPressure>,
    pub burning: VecDeque<u32>,

    pub mean_rainfall: f32,
    pub mean_soil_moisture: f32,
    pub global_food_pressure: f32,

    pub total_fires: u64,
    pub total_flood_days: f32,
    pub total_drought_days: f32,
    pub last_step_ms: f32,
    /// Number of one-day climate updates actually executed last step.
    pub last_steps: usize,
    /// Fractional days not yet integrated (bounded, so it cannot grow forever).
    pub pending_days: f32,

    pub(crate) ignition_cooldown_days: f32,
    pub(crate) drought_cooldown_days: f32,
    pub(crate) storm_cooldown_days: f32,
    pub(crate) drought_log_cooldown_days: f32,
    pub(crate) flood_log_cooldown_days: f32,
}

impl WeatherSystem {
    pub fn new(seed: u64, planet: &Planet) -> Self {
        let pressures = compute_pressures(planet);
        let mut mean_rain = 0.0_f64;
        let mut mean_soil = 0.0_f64;
        let mut land = 0_u32;
        for i in 0..planet.biome.len() {
            mean_rain += planet.rainfall[i] as f64;
            if !planet.biome[i].is_water() {
                land += 1;
                mean_soil += planet.soil_moisture[i] as f64;
            }
        }
        let n = planet.biome.len().max(1) as f64;
        Self {
            rng: StdRng::seed_from_u64(seed ^ 0xC11A_7E5D),
            seed,
            phase: (seed & 0xFFFF) as f32 * 0.001,
            wind_x: 1.0,
            wind_y: 0.0,
            episodes: Vec::new(),
            event_log: VecDeque::with_capacity(48),
            pressures,
            burning: VecDeque::new(),
            mean_rainfall: (mean_rain / n) as f32,
            mean_soil_moisture: (mean_soil / land.max(1) as f64) as f32,
            global_food_pressure: 0.0,
            total_fires: 0,
            total_flood_days: 0.0,
            total_drought_days: 0.0,
            last_step_ms: 0.0,
            last_steps: 0,
            pending_days: 0.0,
            ignition_cooldown_days: 55.0,
            drought_cooldown_days: 260.0,
            storm_cooldown_days: 190.0,
            drought_log_cooldown_days: 90.0,
            flood_log_cooldown_days: 60.0,
        }
    }

    /// Advances climate by `dt_days`. At most `MAX_WEATHER_STEPS_PER_ADVANCE`
    /// one-day updates run; at extreme time scales climate intentionally lags
    /// wall-clock elapsed days to keep frame cost bounded.
    pub fn step(
        &mut self,
        planet: &mut Planet,
        dt_days: f32,
        year: f64,
        season_factor: f32,
    ) -> usize {
        let t0 = Instant::now();
        if dt_days <= 0.0 {
            self.last_steps = 0;
            self.last_step_ms = 0.0;
            return 0;
        }
        // Bound the backlog as well as the work per call.
        self.pending_days = (self.pending_days + dt_days)
            .min(WEATHER_STEP_DAYS * (MAX_WEATHER_STEPS_PER_ADVANCE as f32 + 2.0));

        let mut steps = 0;
        while self.pending_days >= WEATHER_STEP_DAYS && steps < MAX_WEATHER_STEPS_PER_ADVANCE {
            self.update_day(planet, year, season_factor);
            self.pending_days -= WEATHER_STEP_DAYS;
            steps += 1;
        }
        self.last_steps = steps;
        self.last_step_ms = t0.elapsed().as_secs_f32() * 1000.0;
        steps
    }

    fn update_day(&mut self, planet: &mut Planet, year: f64, season_factor: f32) {
        self.phase += 0.011;
        self.ignition_cooldown_days -= 1.0;
        self.drought_cooldown_days -= 1.0;
        self.storm_cooldown_days -= 1.0;
        self.drought_log_cooldown_days -= 1.0;
        self.flood_log_cooldown_days -= 1.0;

        // Expire finished episodes before applying the remaining ones.
        self.episodes.retain_mut(|e| {
            e.remaining_days -= 1.0;
            e.remaining_days > 0.0
        });
        if self.episodes.len() > MAX_ACTIVE_EPISODES {
            let drop = self.episodes.len() - MAX_ACTIVE_EPISODES;
            self.episodes.drain(0..drop);
        }

        self.update_rainfall(planet, year, season_factor);
        self.apply_episode_anomalies(planet);
        self.update_soil(planet);
        self.update_fires(planet, year);
        self.try_natural_ignition(planet, year);
        self.pressures = compute_pressures(planet);
        self.update_pressure_summary();
        self.log_climate_events(year);
        self.maybe_spawn_natural_episodes(planet, year);
    }

    fn push_log(&mut self, year: f64, message: String) {
        if self.event_log.len() >= 40 {
            self.event_log.pop_front();
        }
        self.event_log.push_back(WeatherEvent { year, message });
    }

    pub fn recent_events(&self, n: usize) -> impl Iterator<Item = &WeatherEvent> {
        let skip = self.event_log.len().saturating_sub(n);
        self.event_log.iter().skip(skip)
    }

    fn update_rainfall(&mut self, planet: &mut Planet, year: f64, season_factor: f32) {
        // Smooth seasonal wind. Not a circulation model: a global vector is
        // enough for fire spread and orographic rainfall direction.
        let wind_angle = (year * 0.19).sin() as f32 * 0.70 + 0.35;
        self.wind_x = wind_angle.cos();
        self.wind_y = wind_angle.sin() * 0.50;

        let phase = self.phase + year as f32 * 4.0;
        let wind_x = self.wind_x;
        let moisture = &planet.moisture;
        let elevation = &planet.elevation;
        let rainfall = &mut planet.rainfall;

        rainfall
            .par_chunks_mut(GRID_W)
            .enumerate()
            .for_each(|(y, row)| {
                let lat = (y as f32 / (GRID_H - 1) as f32) * 2.0 - 1.0;
                let abs_lat = lat.abs();
                let itcz_center = (season_factor * 0.24).clamp(-0.45, 0.45);
                let itcz = (-((lat - itcz_center) * 3.1).powi(2)).exp();
                let mid_lat = (-((abs_lat - 0.62) * 3.8).powi(2)).exp() * 0.65;
                let dry_belt = (-((abs_lat - 0.30) * 5.0).powi(2)).exp() * 0.55;
                let band = (0.18 + 0.85 * itcz + 0.55 * mid_lat - 0.38 * dry_belt - 0.22 * abs_lat)
                    .clamp(0.03, 1.20);

                let row_off = y * GRID_W;
                for x in 0..GRID_W {
                    let idx = row_off + x;
                    // Moving storm waves: cheap analytic pattern, so the field
                    // changes seasonally without a per-cell noise solver.
                    let wave = ((x as f32 * 0.0115 + y as f32 * 0.0067 - phase * 3.1).sin() * 0.6
                        + (x as f32 * 0.0041 - y as f32 * 0.0123 + phase * 1.7).cos() * 0.4)
                        * 0.5
                        + 0.5;
                    let climo = moisture[idx].clamp(0.0, 1.0);

                    let xw = (x as i32 - 1).rem_euclid(GRID_W as i32) as usize;
                    let xe = (x as i32 + 1).rem_euclid(GRID_W as i32) as usize;
                    let slope = (elevation[row_off + xe] - elevation[row_off + xw]) * 0.5;
                    let upslope = (slope * wind_x).max(0.0);
                    let rain_shadow = (-slope * wind_x).max(0.0);
                    let orographic = upslope * 1.8 - rain_shadow * 0.7;

                    let rain = (band * (0.28 + 0.50 * climo) * (0.55 + 0.55 * wave) * 0.40
                        + orographic * (0.5 + 0.5 * climo))
                        .clamp(0.0, 1.30);
                    row[x] = rain;
                }
            });
    }

    fn apply_episode_anomalies(&mut self, planet: &mut Planet) {
        for ep in &self.episodes {
            let sign = match ep.kind {
                EpisodeKind::Storm => 1.0,
                EpisodeKind::Drought => -1.0,
            };
            let r = bounded(ep.radius, 1.0, 220.0, 80.0);
            let intensity = bounded(ep.intensity, 0.0, 1.0, 0.0);
            if intensity <= 0.0 {
                continue;
            }
            let r_i = r.ceil() as i32;
            let cx = wrap_world_x(ep.x) as i32;
            let cy = clamp_world_y(ep.y) as i32;
            for oy in -r_i..=r_i {
                let ty = cy + oy;
                if ty < 0 || ty >= GRID_H as i32 {
                    continue;
                }
                for ox in -r_i..=r_i {
                    let d2 = (ox * ox + oy * oy) as f32;
                    if d2 > r * r {
                        continue;
                    }
                    let falloff = 1.0 - (d2.sqrt() / r);
                    let tx = (cx + ox).rem_euclid(GRID_W as i32) as usize;
                    let idx = ty as usize * GRID_W + tx;
                    let delta = sign * intensity * falloff * 0.85;
                    planet.rainfall[idx] = (planet.rainfall[idx] + delta).clamp(0.0, 1.40);
                }
            }
        }
    }

    fn update_soil(&mut self, planet: &mut Planet) {
        let rainfall = &planet.rainfall;
        let biome = &planet.biome;
        let river = &planet.river;
        let temp = &planet.temp;
        let road = &planet.road;
        let soil = &mut planet.soil_moisture;
        let fertility = &mut planet.soil_fertility;
        let water = &mut planet.standing_water;
        let biomass = &mut planet.biomass;

        // (rain sum, land soil sum, land count, drought cells, flood cells)
        let stats: (f64, f64, u32, u32, u32) = soil
            .par_chunks_mut(GRID_W)
            .zip(water.par_chunks_mut(GRID_W))
            .zip(fertility.par_chunks_mut(GRID_W))
            .zip(biomass.par_chunks_mut(GRID_W))
            .enumerate()
            .map(|(y, (((soil_row, water_row), fert_row), bio_row))| {
                let row = y * GRID_W;
                let mut rain_sum = 0.0_f64;
                let mut soil_sum = 0.0_f64;
                let mut land = 0_u32;
                let mut drought_cells = 0_u32;
                let mut flood_cells = 0_u32;

                for x in 0..GRID_W {
                    let idx = row + x;
                    rain_sum += rainfall[idx] as f64;

                    let b = biome[idx];
                    if b.is_water() {
                        continue;
                    }
                    land += 1;
                    let cap = soil_capacity(b, river[idx]).max(0.05);
                    let soil_old = soil_row[x].clamp(0.0, cap);

                    let evap_coeff = 0.018 + 0.10 * (temp[idx].max(0.0) / 30.0).clamp(0.0, 1.6);
                    let evap = (evap_coeff * soil_old).min(0.25);
                    let inflow = rainfall[idx] * 0.35;
                    let new_soil = (soil_old + inflow - evap).clamp(0.0, cap);

                    // Excess rainfall that cannot infiltrate becomes runoff.
                    let infiltration = 0.10 + 0.30 * (1.0 - soil_old / cap);
                    let runoff = (rainfall[idx] - infiltration).max(0.0) * 0.55;
                    let new_water = (water_row[x] + runoff - water_row[x] * 0.18).clamp(0.0, 1.0);

                    if new_water > 0.22 {
                        let excess = new_water - 0.22;
                        bio_row[x] = (bio_row[x] - excess * 0.055).max(0.0);
                        fert_row[x] = (fert_row[x] - excess * 0.0012).max(0.02);
                        flood_cells += 1;
                    }

                    // Soil-moisture deficit kills vegetation and, slowly,
                    // strips fertility. This is the drought -> desertification
                    // link; biome labels are intentionally not rewritten.
                    let drought = ((cap * 0.26 - new_soil) / (cap * 0.26)).clamp(0.0, 1.0);
                    if drought > 0.0 {
                        let heat = (temp[idx].max(0.0) / 25.0).clamp(0.2, 1.5);
                        bio_row[x] = (bio_row[x] - drought * 0.009 * heat).max(0.0);
                        fert_row[x] = (fert_row[x] - drought * 0.00030).max(0.02);
                        drought_cells += 1;
                    }

                    // Deforestation/settlement proxy: established roads
                    // compact soil and suppress regrowth. There is no per-tile
                    // wood-extraction field, so this is a coarse proxy.
                    if road[idx] >= 28 {
                        fert_row[x] = (fert_row[x] - 0.000012).max(0.02);
                    }
                    // Bare, dry ground loses fertility to erosion.
                    let cap_natural = b.carrying_capacity().max(0.01);
                    if bio_row[x] / cap_natural < 0.10 && new_soil < cap * 0.45 {
                        fert_row[x] = (fert_row[x] - 0.00018).max(0.02);
                    }
                    // Very slow recovery on sheltered, wet, vegetated land.
                    if new_soil > cap * 0.40 && bio_row[x] > 0.05 {
                        fert_row[x] += 0.000025 * (1.0 - fert_row[x]);
                    }
                    fert_row[x] = fert_row[x].clamp(0.02, 0.98);
                    soil_row[x] = new_soil;
                    water_row[x] = new_water;
                    soil_sum += new_soil as f64;
                }
                (rain_sum, soil_sum, land, drought_cells, flood_cells)
            })
            .reduce(
                || (0.0, 0.0, 0, 0, 0),
                |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3, a.4 + b.4),
            );

        let n = (GRID_W * GRID_H).max(1) as f64;
        self.mean_rainfall = (stats.0 / n) as f32;
        self.mean_soil_moisture = (stats.1 / stats.2.max(1) as f64) as f32;
        if stats.3 > 0 {
            self.total_drought_days += 1.0;
        }
        if stats.4 > 0 {
            self.total_flood_days += 1.0;
        }
    }

    fn update_fires(&mut self, planet: &mut Planet, _year: f64) {
        let budget = FIRE_CELLS_PER_UPDATE.min(self.burning.len());
        let wind_x = self.wind_x;
        let wind_y = self.wind_y;
        let wind_strength = (wind_x * wind_x + wind_y * wind_y).sqrt().max(0.01);

        for _ in 0..budget {
            let idx = match self.burning.pop_front() {
                Some(v) => v as usize,
                None => break,
            };
            let intensity = planet.fire[idx];
            if intensity <= 0.02 {
                planet.fire[idx] = 0.0;
                continue;
            }
            let b = planet.biome[idx];
            if b.is_water() || planet.biomass[idx] <= 0.03 {
                planet.fire[idx] = 0.0;
                continue;
            }

            planet.fire[idx] = (intensity - 0.20).max(0.0);
            planet.biomass[idx] = (planet.biomass[idx] - 0.05).max(0.0);
            planet.soil_fertility[idx] = (planet.soil_fertility[idx] - 0.0008).max(0.02);

            let x = idx % GRID_W;
            let y = idx / GRID_W;
            let cap = soil_capacity(b, planet.river[idx]).max(0.05);
            let dryness = (1.0 - planet.soil_moisture[idx] / cap).clamp(0.0, 1.0);
            let fuel = planet.biomass[idx].clamp(0.0, 1.0);
            let base_spread = 0.02 + 0.20 * fuel * dryness;

            for (ox, oy) in [
                (-1, 0),
                (1, 0),
                (0, -1),
                (0, 1),
                (-1, -1),
                (1, 1),
                (-1, 1),
                (1, -1),
            ] {
                let ty = y as i32 + oy;
                if ty < 0 || ty >= GRID_H as i32 {
                    continue;
                }
                let tx = (x as i32 + ox).rem_euclid(GRID_W as i32) as usize;
                let nidx = ty as usize * GRID_W + tx;
                if planet.fire[nidx] > 0.0 {
                    continue;
                }
                let nb = planet.biome[nidx];
                if nb.is_water() || planet.biomass[nidx] < 0.10 {
                    continue;
                }
                let len = ((ox * ox + oy * oy) as f32).sqrt();
                let align = (ox as f32 / len) * wind_x + (oy as f32 / len) * wind_y;
                let wind_bonus = align.max(0.0) * 0.25 * wind_strength;
                let p = (base_spread + wind_bonus).clamp(0.0, 0.65);
                if self.rng.gen_bool(p as f64) && self.burning.len() < MAX_BURNING_CELLS {
                    planet.fire[nidx] = 0.80;
                    self.burning.push_back(nidx as u32);
                }
            }

            if planet.fire[idx] > 0.02 {
                self.burning.push_back(idx as u32);
            }
        }
    }

    fn try_natural_ignition(&mut self, planet: &mut Planet, year: f64) {
        if self.ignition_cooldown_days > 0.0 || self.burning.len() > MAX_BURNING_CELLS / 2 {
            return;
        }
        self.ignition_cooldown_days = self.rng.gen_range(30.0..95.0);
        let storm_nearby = self
            .episodes
            .iter()
            .any(|e| e.kind == EpisodeKind::Storm && e.remaining_days > 0.0);
        for _ in 0..16 {
            let x = self.rng.gen_range(6.0..(GRID_W - 6) as f32);
            let y = self.rng.gen_range(8.0..(GRID_H - 8) as f32);
            let idx = planet.idx_at(x, y);
            if planet.biome[idx].is_water() || planet.biomass[idx] < 0.18 {
                continue;
            }
            let cap = soil_capacity(planet.biome[idx], planet.river[idx]).max(0.05);
            let dryness = (1.0 - planet.soil_moisture[idx] / cap).clamp(0.0, 1.0);
            let heat = ((planet.temp[idx] - 18.0) / 20.0).clamp(0.0, 1.2);
            let fuel = planet.biomass[idx].clamp(0.0, 1.0);
            let lightning_bonus = if storm_nearby { 0.05 } else { 0.0 };
            let chance = (0.16 * fuel * dryness * heat + lightning_bonus) as f64;
            if self.rng.gen_bool(chance.clamp(0.0, 0.65)) {
                let cause = if storm_nearby { "Lightning" } else { "Heat" };
                if self.ignite_cell(planet, idx) {
                    self.total_fires += 1;
                    self.push_log(
                        year,
                        format!("{} ignited a wildfire near ({:.0}, {:.0})", cause, x, y),
                    );
                }
                return;
            }
        }
    }

    fn ignite_cell(&mut self, planet: &mut Planet, idx: usize) -> bool {
        if planet.biome[idx].is_water()
            || planet.biomass[idx] < 0.05
            || planet.fire[idx] > 0.0
            || self.burning.len() >= MAX_BURNING_CELLS
        {
            return false;
        }
        planet.fire[idx] = 1.0;
        self.burning.push_back(idx as u32);
        true
    }

    /// Public ignition hook for tests or future scripted events.
    pub fn ignite_at(&mut self, planet: &mut Planet, x: f32, y: f32, year: f64) -> bool {
        let idx = planet.idx_at(x, y);
        if self.ignite_cell(planet, idx) {
            self.total_fires += 1;
            self.push_log(
                year,
                format!("A fire was ignited near ({:.0}, {:.0})", x, y),
            );
            true
        } else {
            false
        }
    }

    pub fn spawn_drought(
        &mut self,
        x: f32,
        y: f32,
        radius: f32,
        intensity: f32,
        days: f32,
        year: f64,
    ) {
        let wx = wrap_world_x(x);
        let wy = clamp_world_y(y);
        self.episodes.push(WeatherEpisode {
            kind: EpisodeKind::Drought,
            x: wx,
            y: wy,
            radius: bounded(radius, 20.0, 220.0, 90.0),
            intensity: bounded(intensity, 0.1, 1.0, 0.5),
            remaining_days: bounded(days, 1.0, 10_000.0, 30.0),
        });
        self.push_log(
            year,
            format!("A regional drought began near ({:.0}, {:.0})", wx, wy),
        );
    }

    pub fn spawn_storm(
        &mut self,
        x: f32,
        y: f32,
        radius: f32,
        intensity: f32,
        days: f32,
        year: f64,
    ) {
        let wx = wrap_world_x(x);
        let wy = clamp_world_y(y);
        self.episodes.push(WeatherEpisode {
            kind: EpisodeKind::Storm,
            x: wx,
            y: wy,
            radius: bounded(radius, 20.0, 220.0, 80.0),
            intensity: bounded(intensity, 0.1, 1.0, 0.5),
            remaining_days: bounded(days, 1.0, 10_000.0, 20.0),
        });
        self.push_log(
            year,
            format!("A storm system gathered near ({:.0}, {:.0})", wx, wy),
        );
    }

    /// Strongest active front, used by the renderer and the compact UI card.
    /// Derived on demand; never stored, so the save format is unchanged.
    pub fn dominant_front(&self) -> Option<WeatherFront> {
        let mut best: Option<(f32, WeatherFront)> = None;
        for ep in &self.episodes {
            let front = front_snapshot(ep);
            if front.intensity <= 0.0 || front.remaining_days <= 0.0 {
                continue;
            }
            // Prefer strong, long-lived, large fronts. The bonus terms are
            // deliberately small so intensity remains the primary signal.
            let score = front.intensity
                * (1.0 + 0.12 * (front.remaining_days / 240.0).min(1.0))
                * (0.85 + 0.15 * (front.radius / 220.0).clamp(0.0, 1.0));
            if best.map_or(true, |(s, _)| score > s) {
                best = Some((score, front));
            }
        }
        best.map(|(_, front)| front)
    }

    /// Number of migration regions whose centre is covered by a front.
    pub fn affected_regions(&self, x: f32, y: f32, radius: f32) -> usize {
        affected_region_count(x, y, radius)
    }

    /// Local 0..1 storm and drought strength at a world tile. Used for fog,
    /// haze and other derived visuals; it reads only existing episode state.
    pub fn front_strength_at(&self, x: f32, y: f32) -> (f32, f32) {
        let cx = wrap_world_x(x);
        let cy = clamp_world_y(y);
        let mut storm = 0.0_f32;
        let mut drought = 0.0_f32;
        // Rendering calls this per sample cell. Newer episodes are the ones
        // `update_day` keeps, and the take() bounds a paused legacy save that
        // still carries a long list.
        for ep in self
            .episodes
            .iter()
            .rev()
            .take(MAX_ACTIVE_EPISODES)
        {
            let r = bounded(ep.radius, 1.0, 400.0, 1.0);
            let ex = wrap_world_x(ep.x);
            let ey = clamp_world_y(ep.y);
            let mut dx = (ex - cx).abs();
            dx = dx.min(GRID_W as f32 - dx);
            let dy = ey - cy;
            let d2 = dx * dx + dy * dy;
            if d2 >= r * r {
                continue;
            }
            let strength =
                bounded(ep.intensity, 0.0, 1.0, 0.0) * (1.0 - d2.sqrt() / r).clamp(0.0, 1.0);
            match ep.kind {
                EpisodeKind::Storm => storm = storm.max(strength),
                EpisodeKind::Drought => drought = drought.max(strength),
            }
        }
        (storm.clamp(0.0, 1.0), drought.clamp(0.0, 1.0))
    }

    fn maybe_spawn_natural_episodes(&mut self, planet: &Planet, year: f64) {
        if self.drought_cooldown_days <= 0.0 {
            self.drought_cooldown_days = self.rng.gen_range(320.0..720.0);
            if let Some((idx, p)) = self
                .pressures
                .iter()
                .enumerate()
                .filter(|(_, p)| p.habitability > 0.03)
                .max_by(|a, b| a.1.drought.total_cmp(&b.1.drought))
            {
                if p.drought > 0.35 {
                    let (cx, cy) = region_center(idx);
                    let radius = self.rng.gen_range(60.0..150.0);
                    let intensity = self.rng.gen_range(0.45..0.90);
                    let days = self.rng.gen_range(35.0..90.0);
                    self.spawn_drought(cx, cy, radius, intensity, days, year);
                }
            }
        }
        if self.storm_cooldown_days <= 0.0 {
            self.storm_cooldown_days = self.rng.gen_range(170.0..430.0);
            let idx = self.rng.gen_range(0..REGIONS);
            let (cx, cy) = region_center(idx);
            let pidx = planet.idx_at(cx, cy);
            if !planet.biome[pidx].is_water() {
                let radius = self.rng.gen_range(55.0..135.0);
                let intensity = self.rng.gen_range(0.50..1.0);
                let days = self.rng.gen_range(12.0..30.0);
                self.spawn_storm(cx, cy, radius, intensity, days, year);
            }
        }
    }

    fn update_pressure_summary(&mut self) {
        let mut sum = 0.0_f32;
        let mut n = 0_u32;
        for p in &self.pressures {
            if p.habitability > 0.0 || p.food_pressure > 0.0 {
                sum += p.food_pressure;
                n += 1;
            }
        }
        self.global_food_pressure = sum / n.max(1) as f32;
    }

    fn log_climate_events(&mut self, year: f64) {
        if self.drought_log_cooldown_days <= 0.0 {
            let dry = self.pressures.iter().filter(|p| p.drought > 0.55).count();
            if dry > 0 {
                self.drought_log_cooldown_days = self.rng.gen_range(80.0..180.0);
                self.push_log(
                    year,
                    format!(
                        "Drought conditions spread across {} region{}",
                        dry,
                        if dry == 1 { "" } else { "s" }
                    ),
                );
            }
        }
        if self.flood_log_cooldown_days <= 0.0 {
            let flooded = self.pressures.iter().filter(|p| p.flood > 0.12).count();
            if flooded > 0 {
                self.flood_log_cooldown_days = self.rng.gen_range(45.0..120.0);
                self.push_log(
                    year,
                    format!(
                        "Flood water inundated {} region{}",
                        flooded,
                        if flooded == 1 { "" } else { "s" }
                    ),
                );
            }
        }
    }

    pub fn region_at(&self, x: f32, y: f32) -> usize {
        region_index(x, y)
    }

    pub fn pressure_at(&self, x: f32, y: f32) -> RegionPressure {
        self.pressures[region_index(x, y)]
    }

    pub fn habitability_at(&self, x: f32, y: f32) -> f32 {
        self.pressures[region_index(x, y)].habitability
    }

    pub fn migration_pressure_at(&self, x: f32, y: f32) -> f32 {
        self.pressures[region_index(x, y)].migration_pressure
    }

    /// Best nearby region for migration, scored by habitability minus distance.
    /// Returns the region center in world tiles. Civilization/being code can
    /// call this without depending on weather internals.
    pub fn best_migration_target(&self, x: f32, y: f32) -> Option<(f32, f32)> {
        let src = region_index(x, y);
        let src_h = self.pressures[src].habitability;
        let mut best_score = src_h + 0.03;
        let mut best = None;
        for idx in 0..REGIONS {
            let p = self.pressures[idx];
            if idx == src || p.habitability <= best_score {
                continue;
            }
            let (cx, cy) = region_center(idx);
            let (sx, sy) = region_center(src);
            let mut dx = (cx - sx).abs();
            if dx > GRID_W as f32 * 0.5 {
                dx = GRID_W as f32 - dx;
            }
            let dy = cy - sy;
            let dist = (dx * dx + dy * dy).sqrt();
            let score = p.habitability - dist * 0.0008 - p.migration_pressure * 0.20;
            if score > best_score {
                best_score = score;
                best = Some((cx, cy));
            }
        }
        best
    }
}

#[inline]
pub fn region_index(x: f32, y: f32) -> usize {
    let rx = ((x.max(0.0) as usize) / REGION_TILE_W).min(REGION_W - 1);
    let ry = ((y.max(0.0) as usize) / REGION_TILE_H).min(REGION_H - 1);
    ry * REGION_W + rx
}

fn front_snapshot(ep: &WeatherEpisode) -> WeatherFront {
    let radius = bounded(ep.radius, 20.0, 220.0, 80.0);
    let x = wrap_world_x(ep.x);
    let y = clamp_world_y(ep.y);
    WeatherFront {
        kind: ep.kind,
        x,
        y,
        radius,
        intensity: bounded(ep.intensity, 0.0, 1.0, 0.0),
        remaining_days: finite_or(ep.remaining_days, 0.0).max(0.0),
        affected_regions: affected_region_count(x, y, radius),
    }
}

fn affected_region_count(x: f32, y: f32, radius: f32) -> usize {
    let r = bounded(radius, 0.0, GRID_W as f32, 0.0);
    if r <= 0.0 {
        return 0;
    }
    let cx = wrap_world_x(x);
    let cy = clamp_world_y(y);
    let r2 = r * r;
    let mut count = 0usize;
    for idx in 0..REGIONS {
        let (rx, ry) = region_center(idx);
        let mut dx = (rx - cx).abs();
        dx = dx.min(GRID_W as f32 - dx);
        let dy = ry - cy;
        if dx * dx + dy * dy <= r2 {
            count += 1;
        }
    }
    count
}

pub fn region_center(idx: usize) -> (f32, f32) {
    let rx = idx % REGION_W;
    let ry = idx / REGION_W;
    (
        (rx * REGION_TILE_W) as f32 + REGION_TILE_W as f32 * 0.5,
        (ry * REGION_TILE_H) as f32 + REGION_TILE_H as f32 * 0.5,
    )
}

/// Sampled regional aggregate (every second tile) so this stays cheap.
fn compute_pressures(planet: &Planet) -> Vec<RegionPressure> {
    (0..REGIONS)
        .into_par_iter()
        .map(|r| {
            let rx = r % REGION_W;
            let ry = r / REGION_W;
            let x0 = rx * REGION_TILE_W;
            let y0 = ry * REGION_TILE_H;

            let mut land = 0_u32;
            let mut food = 0.0_f32;
            let mut soil_ratio = 0.0_f32;
            let mut fert = 0.0_f32;
            let mut water = 0.0_f32;
            let mut fire_fraction = 0.0_f32;
            let mut temp = 0.0_f32;

            for y in (y0..(y0 + REGION_TILE_H)).step_by(2) {
                for x in (x0..(x0 + REGION_TILE_W)).step_by(2) {
                    let idx = y * GRID_W + x;
                    let b = planet.biome[idx];
                    if b.is_water() {
                        continue;
                    }
                    land += 1;
                    let cap = b.carrying_capacity().max(0.01);
                    food += (planet.biomass[idx] / cap).clamp(0.0, 1.0);
                    let soil_cap = soil_capacity(b, planet.river[idx]).max(0.05);
                    soil_ratio += (planet.soil_moisture[idx] / soil_cap).clamp(0.0, 1.0);
                    fert += planet.soil_fertility[idx].clamp(0.0, 1.0);
                    water += planet.standing_water[idx];
                    if planet.fire[idx] > 0.02 {
                        fire_fraction += 1.0;
                    }
                    temp += planet.temp[idx];
                }
            }
            if land == 0 {
                return RegionPressure::default();
            }
            let inv = 1.0 / land as f32;
            let food = (food * inv).clamp(0.0, 1.0);
            let soil = (soil_ratio * inv).clamp(0.0, 1.0);
            let fertility = (fert * inv).clamp(0.0, 1.0);
            let flood = (water * inv * 2.5).clamp(0.0, 1.0);
            let fire = (fire_fraction * inv * 8.0).clamp(0.0, 1.0);
            let drought = ((0.38 - soil) / 0.38).clamp(0.0, 1.0);
            let mean_temp = temp * inv;
            let comfort = (1.0 - ((mean_temp - 16.0).abs() / 34.0)).clamp(0.0, 1.0);
            let base =
                (0.42 * food + 0.24 * soil + 0.19 * fertility + 0.15 * comfort).clamp(0.0, 1.0);
            let hazard = (0.45 * drought + 0.35 * flood + 0.55 * fire).clamp(0.0, 0.90);
            let habitability = base * (1.0 - hazard);
            let food_pressure = ((1.0 - food) * (0.70 + 0.30 * drought)).clamp(0.0, 1.0);
            let migration_pressure = ((1.0 - habitability) * 0.55
                + food_pressure * 0.35
                + drought * 0.15
                + flood * 0.10
                + fire * 0.25)
                .clamp(0.0, 1.0);
            RegionPressure {
                habitability,
                food_pressure,
                drought,
                flood,
                fire,
                soil_moisture: soil,
                soil_fertility: fertility,
                biomass_fraction: food,
                migration_pressure,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn land_tile_with_biomass(planet: &Planet, min_bio: f32) -> (f32, f32, usize) {
        for y in 20..GRID_H - 20 {
            for x in 20..GRID_W - 20 {
                let idx = y * GRID_W + x;
                if !planet.biome[idx].is_water() && planet.biomass[idx] >= min_bio {
                    return (x as f32, y as f32, idx);
                }
            }
        }
        panic!("no suitable land tile");
    }

    #[test]
    fn drought_dries_soil_and_reduces_biomass() {
        let mut planet = Planet::generate(7);
        let (x, y, idx) = land_tile_with_biomass(&planet, 0.45);
        let mut weather = WeatherSystem::new(7, &planet);
        weather.spawn_drought(x, y, 120.0, 1.0, 70.0, 0.0);

        let soil_before = planet.soil_moisture[idx];
        let bio_before = planet.biomass[idx];
        for _ in 0..70 {
            weather.step(&mut planet, 1.0, 1.0, 0.0);
        }

        assert!(
            planet.soil_moisture[idx] < soil_before * 0.85,
            "soil should dry: {} -> {}",
            soil_before,
            planet.soil_moisture[idx]
        );
        assert!(
            planet.biomass[idx] < bio_before,
            "biomass should fall: {} -> {}",
            bio_before,
            planet.biomass[idx]
        );
        assert!(weather.total_drought_days > 0.0);
        assert!(
            weather
                .event_log
                .iter()
                .any(|e| e.message.contains("drought")),
            "drought should be logged"
        );
    }

    #[test]
    fn storm_flood_and_fire_damage_land() {
        let mut planet = Planet::generate(11);
        let (x, y, idx) = land_tile_with_biomass(&planet, 0.50);
        let mut weather = WeatherSystem::new(11, &planet);

        weather.spawn_storm(x, y, 100.0, 1.0, 20.0, 0.0);
        for _ in 0..20 {
            weather.step(&mut planet, 1.0, 1.0, 0.0);
        }
        assert!(
            planet.standing_water[idx] > 0.05
                || weather.pressures[weather.region_at(x, y)].flood > 0.02,
            "storm should create standing water"
        );
        assert!(
            weather.total_flood_days > 0.0,
            "flood effects should be recorded"
        );

        // Ignite a dry, fuel-rich tile and verify real consumption + spread.
        planet.soil_moisture[idx] = 0.03;
        planet.biomass[idx] = 0.90;
        planet.soil_fertility[idx] = 0.80;
        let fert_before = planet.soil_fertility[idx];
        let bio_before = planet.biomass[idx];
        assert!(weather.ignite_at(&mut planet, x, y, 0.0));
        for _ in 0..8 {
            weather.step(&mut planet, 1.0, 1.0, 0.0);
        }
        assert!(planet.biomass[idx] < bio_before, "fire should consume fuel");
        assert!(
            planet.soil_fertility[idx] < fert_before,
            "fire should reduce fertility"
        );
        assert!(weather.total_fires >= 1);
        assert!(
            weather
                .event_log
                .iter()
                .any(|e| e.message.to_lowercase().contains("fire")),
            "fire should be logged"
        );
    }

    #[test]
    fn weather_active_fronts_stay_capped() {
        let mut planet = Planet::generate(31);
        let mut weather = WeatherSystem::new(31, &planet);
        for i in 0..(MAX_ACTIVE_EPISODES * 3) {
            weather.spawn_storm(
                (i as f32 * 17.0) % GRID_W as f32,
                (i as f32 * 11.0) % GRID_H as f32,
                30.0,
                0.5,
                4_000.0,
                0.0,
            );
        }
        assert!(weather.episodes.len() > MAX_ACTIVE_EPISODES);
        weather.step(&mut planet, 1.0, 0.0, 0.0);
        assert!(weather.episodes.len() <= MAX_ACTIVE_EPISODES);
        assert!(weather.dominant_front().is_some());
        assert!(weather
            .episodes
            .iter()
            .all(|e| e.intensity >= 0.1 && e.intensity <= 1.0));
    }

    #[test]
    fn weather_fronts_are_bounded_and_report_regions() {
        let planet = Planet::generate(19);
        let mut weather = WeatherSystem::new(19, &planet);
        // Deliberately hostile inputs: NaN, infinity and out-of-range values.
        weather.spawn_storm(f32::NAN, f32::INFINITY, f32::NAN, 7.0, f32::NAN, 0.0);
        weather.spawn_drought(5_000.0, -50.0, 9_999.0, -3.0, -10.0, 0.0);

        for ep in &weather.episodes {
            assert!(ep.x.is_finite() && ep.x >= 0.0 && ep.x < GRID_W as f32);
            assert!(ep.y.is_finite() && ep.y >= 0.0);
            assert!(ep.radius >= 20.0 && ep.radius <= 220.0);
            assert!(ep.intensity >= 0.1 && ep.intensity <= 1.0);
            assert!(ep.remaining_days.is_finite() && ep.remaining_days >= 1.0);
        }

        let front = weather.dominant_front().expect("front");
        assert!(front.intensity <= 1.0);
        assert!(front.radius <= 220.0);
        assert!(front.remaining_days > 0.0);
        assert!(front.affected_regions > 0 && front.affected_regions <= REGIONS);
        assert_eq!(
            front.affected_regions,
            weather.affected_regions(front.x, front.y, front.radius)
        );

        let (storm, drought) = weather.front_strength_at(front.x, front.y);
        assert!(storm.is_finite() && (0.0..=1.0).contains(&storm));
        assert!(drought.is_finite() && (0.0..=1.0).contains(&drought));
        let (nan_storm, nan_drought) = weather.front_strength_at(f32::NAN, f32::INFINITY);
        assert!(nan_storm.is_finite() && (0.0..=1.0).contains(&nan_storm));
        assert!(nan_drought.is_finite() && (0.0..=1.0).contains(&nan_drought));
    }

    #[test]
    fn weather_front_selection_is_deterministic() {
        let planet = Planet::generate(23);
        let mut a = WeatherSystem::new(23, &planet);
        let mut b = WeatherSystem::new(23, &planet);
        for weather in [&mut a, &mut b] {
            weather.spawn_storm(300.0, 200.0, 90.0, 0.7, 30.0, 0.0);
            weather.spawn_drought(800.0, 400.0, 150.0, 0.9, 60.0, 0.0);
        }
        let fa = a.dominant_front().expect("a front");
        let fb = b.dominant_front().expect("b front");
        assert_eq!(fa, fb);
        assert_eq!(fa.kind, EpisodeKind::Drought);
        assert!(fa.intensity > 0.8);
    }

    #[test]
    fn weather_flood_recedes_without_rain() {
        let mut planet = Planet::generate(29);
        let mut weather = WeatherSystem::new(29, &planet);
        planet.rainfall.fill(0.0);
        planet.standing_water.fill(0.0);
        let (_x, _y, idx) = land_tile_with_biomass(&planet, 0.0);
        planet.standing_water[idx] = 0.9;
        let total_before: f64 = planet.standing_water.iter().map(|&v| v as f64).sum();

        let mut prev = 0.9_f32;
        for _ in 0..40 {
            weather.update_soil(&mut planet);
            let w = planet.standing_water[idx];
            assert!(w.is_finite() && (0.0..=1.0).contains(&w));
            assert!(w <= prev + 1e-6, "flood water rose without rain");
            if w > 0.0 {
                assert!(w < prev, "flood must recede monotonically");
            }
            prev = w;
        }
        let total_after: f64 = planet.standing_water.iter().map(|&v| v as f64).sum();
        assert!(prev < 0.001);
        assert!(total_after < total_before);
        assert!(total_after >= 0.0);
    }

    #[test]
    fn weather_work_is_bounded_and_fields_stay_finite() {
        let mut planet = Planet::generate(13);
        let (x, y, _) = land_tile_with_biomass(&planet, 0.40);
        let mut weather = WeatherSystem::new(13, &planet);
        weather.spawn_storm(x, y, 120.0, 0.9, 40.0, 0.0);
        let _ = weather.ignite_at(&mut planet, x, y, 0.0);

        let started = Instant::now();
        for _ in 0..30 {
            let steps = weather.step(&mut planet, 8.0, 1.0, 0.2);
            assert!(steps <= MAX_WEATHER_STEPS_PER_ADVANCE);
            // Generous because cargo runs this alongside the full simulation
            // tests; the hard bound that matters is the capped work per call.
            assert!(weather.last_step_ms < 2_000.0, "weather step too slow");
        }
        let elapsed = started.elapsed().as_millis();
        assert!(elapsed < 20_000, "bounded weather loop took {} ms", elapsed);
        assert!(weather.pending_days <= 6.0);
        assert!(weather.burning.len() <= MAX_BURNING_CELLS);
        for i in (0..planet.biome.len()).step_by(997) {
            assert!(planet.rainfall[i].is_finite());
            assert!(planet.soil_moisture[i].is_finite());
            assert!(planet.soil_fertility[i].is_finite());
            assert!(planet.standing_water[i].is_finite());
            assert!(planet.fire[i].is_finite());
        }
        assert!(weather.mean_soil_moisture.is_finite());
        assert!(weather.pressures.iter().all(|p| p.habitability.is_finite()));
    }
}
