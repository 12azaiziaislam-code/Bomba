use crate::sim::planet::{Planet, GRID_H, GRID_W};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisasterKind {
    Volcano,
    Drought,
    Blizzard,
    Meteor,
}

impl DisasterKind {
    pub fn name(self) -> &'static str {
        match self {
            DisasterKind::Volcano => "Volcanic Eruption",
            DisasterKind::Drought => "Severe Drought",
            DisasterKind::Blizzard => "Polar Blizzard",
            DisasterKind::Meteor => "Meteor Strike",
        }
    }

    pub fn color(self) -> [u8; 3] {
        match self {
            DisasterKind::Volcano => [255, 110, 35],
            DisasterKind::Drought => [235, 195, 65],
            DisasterKind::Blizzard => [145, 220, 255],
            DisasterKind::Meteor => [255, 60, 120],
        }
    }
}

#[derive(Clone, Debug)]
pub struct ActiveDisaster {
    pub kind: DisasterKind,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub radius: f32,
    pub remaining_days: f32,
    pub total_days: f32,
    pub intensity: f32,
}

#[derive(Clone, Debug)]
pub struct PathogenStrain {
    pub id: u32,
    pub name: String,
    /// Antigen target in 0.0..1.0; beings whose immunity_gene matches closely resist better
    pub antigen: f32,
    pub infectivity: f32,
    pub virulence: f32,
    pub duration_days: f32,
    pub active_cases: usize,
    pub total_cases: u64,
}

#[derive(Clone, Debug)]
pub struct WorldEventLog {
    pub year: f64,
    pub message: String,
}

pub struct HazardsSystem {
    pub disasters: Vec<ActiveDisaster>,
    pub strains: Vec<PathogenStrain>,
    pub event_log: VecDeque<WorldEventLog>,
    next_strain_id: u32,
    disaster_cooldown_days: f32,
    outbreak_cooldown_days: f32,
    rng: StdRng,
    pub total_disasters_occurred: u64,
    pub total_infections: u64,
}

impl HazardsSystem {
    pub fn new(seed: u64) -> Self {
        Self {
            disasters: Vec::new(),
            strains: Vec::new(),
            event_log: VecDeque::with_capacity(40),
            next_strain_id: 1,
            disaster_cooldown_days: 150.0,
            outbreak_cooldown_days: 380.0,
            rng: StdRng::seed_from_u64(seed ^ 0xD15A_57E2),
            total_disasters_occurred: 0,
            total_infections: 0,
        }
    }

    pub fn push_log(&mut self, year: f64, msg: String) {
        if self.event_log.len() >= 32 {
            self.event_log.pop_front();
        }
        self.event_log
            .push_back(WorldEventLog { year, message: msg });
    }

    pub fn spawn_disaster(&mut self, planet: &Planet, kind: DisasterKind, year: f64) {
        // Pick a land tile if possible for Volcano/Drought, anywhere for Blizzard/Meteor
        let mut px = self.rng.gen_range(8.0..(GRID_W - 8) as f32);
        let mut py = self.rng.gen_range(10.0..(GRID_H - 10) as f32);
        for _ in 0..40 {
            let tx = self.rng.gen_range(8.0..(GRID_W - 8) as f32);
            let ty = self.rng.gen_range(12.0..(GRID_H - 12) as f32);
            if !planet.is_water_at(tx, ty) {
                px = tx;
                py = ty;
                break;
            }
        }

        let (radius, duration, intensity, vx, vy) = match kind {
            DisasterKind::Volcano => (42.0, 45.0, 0.95, 0.0, 0.0),
            DisasterKind::Drought => (84.0, 75.0, 0.70, 0.18, 0.0),
            DisasterKind::Blizzard => (
                74.0,
                50.0,
                0.80,
                self.rng.gen_range(-1.1..1.1),
                self.rng.gen_range(-0.5..0.5),
            ),
            DisasterKind::Meteor => (58.0, 22.0, 1.00, 0.0, 0.0),
        };

        self.total_disasters_occurred += 1;
        self.disasters.push(ActiveDisaster {
            kind,
            x: px,
            y: py,
            vx,
            vy,
            radius,
            remaining_days: duration,
            total_days: duration,
            intensity,
        });
        self.push_log(
            year,
            format!("{} struck near ({:.0}, {:.0})", kind.name(), px, py),
        );
    }

    pub fn spawn_pathogen(&mut self, year: f64) -> u32 {
        let id = self.next_strain_id;
        self.next_strain_id += 1;
        let prefixes = ["Blight", "Fever", "Pox", "Spore", "Plague", "Flu"];
        let name = format!("{}-{}", prefixes[(id as usize) % prefixes.len()], id);
        let strain = PathogenStrain {
            id,
            name: name.clone(),
            antigen: self.rng.gen_range(0.05..0.95),
            infectivity: self.rng.gen_range(0.16..0.32),
            virulence: self.rng.gen_range(0.28..0.62),
            duration_days: self.rng.gen_range(16.0..30.0),
            active_cases: 0,
            total_cases: 0,
        };
        if self.strains.len() >= 8 {
            // Retire oldest inactive strain if any
            if let Some(pos) = self.strains.iter().position(|s| s.active_cases == 0) {
                self.strains.remove(pos);
            }
        }
        self.strains.push(strain);
        self.push_log(year, format!("Pathogen '{}' emerged!", name));
        id
    }

    /// Steps active disasters, applies localized environmental impact on Planet, and triggers natural cycles.
    pub fn step(&mut self, planet: &mut Planet, dt_days: f32, year: f64, population: usize) {
        if dt_days <= 0.0 {
            return;
        }

        // Natural random disasters (~every 220-400 days)
        self.disaster_cooldown_days -= dt_days;
        if self.disaster_cooldown_days <= 0.0 {
            self.disaster_cooldown_days = self.rng.gen_range(220.0..420.0);
            let roll = self.rng.gen_range(0..100);
            let kind = if roll < 32 {
                DisasterKind::Drought
            } else if roll < 64 {
                DisasterKind::Blizzard
            } else if roll < 90 {
                DisasterKind::Volcano
            } else {
                DisasterKind::Meteor
            };
            self.spawn_disaster(planet, kind, year);
        }

        // Natural pathogen emergence spaced out so epidemic waves rise and subside cleanly
        self.outbreak_cooldown_days -= dt_days;
        if self.outbreak_cooldown_days <= 0.0 && population > 160 {
            self.outbreak_cooldown_days = self.rng.gen_range(520.0..920.0);
            self.spawn_pathogen(year);
        }

        // Apply environmental effects of disasters to Planet tiles
        for d in &mut self.disasters {
            d.x = (d.x + d.vx * dt_days).rem_euclid(GRID_W as f32);
            d.y = (d.y + d.vy * dt_days).clamp(4.0, (GRID_H - 5) as f32);
            d.remaining_days -= dt_days;

            let r_i = d.radius.ceil() as i32;
            let cx = d.x as i32;
            let cy = d.y as i32;
            let r2 = d.radius * d.radius;

            for oy in -r_i..=r_i {
                let ty = cy + oy;
                if ty < 0 || ty >= GRID_H as i32 {
                    continue;
                }
                for ox in -r_i..=r_i {
                    let dist2 = (ox * ox + oy * oy) as f32;
                    if dist2 > r2 {
                        continue;
                    }
                    let falloff = 1.0 - (dist2 / r2).sqrt();
                    let tx = (cx + ox).rem_euclid(GRID_W as i32) as usize;
                    let idx = (ty as usize) * GRID_W + tx;

                    match d.kind {
                        DisasterKind::Volcano | DisasterKind::Meteor => {
                            planet.temp[idx] += 36.0 * falloff * d.intensity;
                            planet.biomass[idx] =
                                (planet.biomass[idx] - 0.30 * falloff * dt_days).max(0.0);
                            // Scorched ground loses soil fertility as well.
                            planet.soil_fertility[idx] =
                                (planet.soil_fertility[idx] - 0.0015 * falloff * dt_days).max(0.02);
                        }
                        DisasterKind::Drought => {
                            planet.temp[idx] += 14.0 * falloff * d.intensity;
                            planet.biomass[idx] =
                                (planet.biomass[idx] - 0.07 * falloff * dt_days).max(0.0);
                            // Keep the disaster system consistent with the
                            // climate layer: drought removes soil water.
                            planet.soil_moisture[idx] = (planet.soil_moisture[idx]
                                - 0.020 * falloff * d.intensity * dt_days)
                                .max(0.0);
                            planet.soil_fertility[idx] =
                                (planet.soil_fertility[idx] - 0.0004 * falloff * dt_days).max(0.02);
                        }
                        DisasterKind::Blizzard => {
                            planet.temp[idx] -= 26.0 * falloff * d.intensity;
                            planet.biomass[idx] =
                                (planet.biomass[idx] - 0.03 * falloff * dt_days).max(0.0);
                            // Snowmelt/saturation is represented by a small
                            // moisture gain, not a separate snow model.
                            planet.soil_moisture[idx] =
                                (planet.soil_moisture[idx] + 0.004 * falloff * dt_days).min(1.0);
                        }
                    }
                }
            }
        }

        self.disasters.retain(|d| d.remaining_days > 0.0);
    }

    /// Computes total hazard intensity at a world coordinate (0.0..1.0).
    pub fn hazard_at(&self, px: f32, py: f32) -> f32 {
        let mut max_h = 0.0_f32;
        for d in &self.disasters {
            let mut dx = (d.x - px).abs();
            if dx > GRID_W as f32 * 0.5 {
                dx = GRID_W as f32 - dx;
            }
            let dy = d.y - py;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist < d.radius {
                let h = (1.0 - dist / d.radius) * d.intensity;
                if h > max_h {
                    max_h = h;
                }
            }
        }
        max_h
    }
}
