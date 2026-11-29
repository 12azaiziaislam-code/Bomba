use crate::sim::planet::{Planet, GRID_H, GRID_W};
use crate::sim::weather::{region_center, EpisodeKind, WeatherSystem};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::VecDeque;

/// Burn scar is one bounded byte per tile.
pub const CHAR_MAX: u8 = 255;
/// Scar gained per simulated day while a tile burns at full intensity.
pub const CHAR_GAIN_PER_DAY: f32 = 96.0;
/// Per-day weathering floor; rain and wet soil accelerate it.
pub const CHAR_DECAY_PER_DAY: f32 = 0.30;

/// Turn the continuous fire field into a bounded burn scar, then weather old
/// scars away.
///
/// `Planet::fire` is already the authoritative 0..1 intensity per tile: the
/// weather system spreads it with the wind and consumes `Planet::biomass` as
/// fuel. This layer only records the consequence so burnt ground stays
/// readable after the flames are gone. It is deterministic, single-pass and
/// strictly bounded: one `u8` per tile, saturating at [`CHAR_MAX`] and floored
/// at zero. No RNG, no allocation, no `WORLD_VERSION` change.
pub fn step_char_layer(planet: &mut Planet, dt_days: f32) {
    if dt_days <= 0.0 || planet.char.len() != planet.fire.len() {
        return;
    }
    // A single tick can advance many days when the clock is accelerated; cap
    // the per-call step so a huge seek cannot flash-burn or flash-clean the
    // whole map in one frame. Repeated calls converge normally.
    let dt = dt_days.min(8.0);
    for idx in 0..planet.char.len() {
        let scar = planet.char[idx];
        let fire = planet.fire[idx];
        if fire > 0.02 {
            let gain = (fire.clamp(0.0, 1.0) * CHAR_GAIN_PER_DAY * dt).round() as u32;
            planet.char[idx] = (scar as u32 + gain).min(CHAR_MAX as u32) as u8;
        } else if scar > 0 {
            // Rain washes ash out; wet, vegetated soil regrows over the scar.
            let rain = planet.rainfall[idx].clamp(0.0, 1.0);
            let wet = (planet.soil_moisture[idx] / 0.6).clamp(0.0, 1.0);
            let decay = (CHAR_DECAY_PER_DAY + 4.0 * rain + 0.60 * wet) * dt;
            let next = (scar as f32 - decay).floor().max(0.0) as u8;
            planet.char[idx] = next;
        }
    }
}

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

/// Localized incidents. Unlike `DisasterKind` (the four serialized natural
/// disasters), these include industrial and deliberate events plus weather-
/// coupled hazards. They are integrated by `ConflictSystem`, which applies
/// casualties, refugees, and economic damage to the simulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IncidentKind {
    IndustrialAccident,
    LabLeak,
    Sabotage,
    Pollution,
    Arson,
    Wildfire,
    Flood,
    Storm,
    NuclearFallout,
}

impl IncidentKind {
    pub const ALL: [IncidentKind; 9] = [
        IncidentKind::IndustrialAccident,
        IncidentKind::LabLeak,
        IncidentKind::Sabotage,
        IncidentKind::Pollution,
        IncidentKind::Arson,
        IncidentKind::Wildfire,
        IncidentKind::Flood,
        IncidentKind::Storm,
        IncidentKind::NuclearFallout,
    ];

    pub fn name(self) -> &'static str {
        match self {
            IncidentKind::IndustrialAccident => "Industrial Accident",
            IncidentKind::LabLeak => "Laboratory Leak",
            IncidentKind::Sabotage => "Sabotage",
            IncidentKind::Pollution => "Industrial Pollution",
            IncidentKind::Arson => "Deliberate Fire",
            IncidentKind::Wildfire => "Wildfire",
            IncidentKind::Flood => "Flood",
            IncidentKind::Storm => "Severe Storm",
            IncidentKind::NuclearFallout => "Nuclear Fallout",
        }
    }

    pub fn color(self) -> [u8; 3] {
        match self {
            IncidentKind::IndustrialAccident => [255, 145, 55],
            IncidentKind::LabLeak => [170, 255, 90],
            IncidentKind::Sabotage => [230, 70, 90],
            IncidentKind::Pollution => [150, 120, 80],
            IncidentKind::Arson => [255, 90, 40],
            IncidentKind::Wildfire => [255, 135, 45],
            IncidentKind::Flood => [70, 155, 235],
            IncidentKind::Storm => [135, 175, 225],
            IncidentKind::NuclearFallout => [190, 255, 120],
        }
    }

    pub fn is_man_made(self) -> bool {
        matches!(
            self,
            IncidentKind::IndustrialAccident
                | IncidentKind::LabLeak
                | IncidentKind::Sabotage
                | IncidentKind::Pollution
                | IncidentKind::Arson
        )
    }

    pub fn hazard_multiplier(self) -> f32 {
        match self {
            IncidentKind::LabLeak => 0.0,
            IncidentKind::Pollution => 0.30,
            IncidentKind::NuclearFallout => 1.0,
            IncidentKind::Wildfire | IncidentKind::Arson => 0.75,
            IncidentKind::IndustrialAccident | IncidentKind::Sabotage => 0.55,
            IncidentKind::Flood | IncidentKind::Storm => 0.40,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HazardIncident {
    pub id: u32,
    pub kind: IncidentKind,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub remaining_days: f32,
    pub total_days: f32,
    pub intensity: f32,
    pub source_tribe: Option<u32>,
    pub pathogen_id: Option<u32>,
    pub casualties: u64,
    pub displaced: u64,
    pub economic_damage: f32,
    /// Damage pulse cadence for the conflict layer.
    pub direct_damage: f32,
    pub damage_interval_days: f32,
    pub damage_cooldown_days: f32,
    pub reported: bool,
}

impl HazardIncident {
    pub fn is_active(&self) -> bool {
        self.remaining_days > 0.0
    }
}

pub struct HazardsSystem {
    pub disasters: Vec<ActiveDisaster>,
    pub incidents: Vec<HazardIncident>,
    pub strains: Vec<PathogenStrain>,
    pub event_log: VecDeque<WorldEventLog>,
    next_strain_id: u32,
    next_incident_id: u32,
    disaster_cooldown_days: f32,
    outbreak_cooldown_days: f32,
    climate_incident_cooldown_days: f32,
    rng: StdRng,
    pub total_disasters_occurred: u64,
    pub total_infections: u64,
    pub total_incidents: u64,
    pub total_incident_casualties: u64,
    pub total_refugees: u64,
    pub total_economic_damage: f64,
}

impl HazardsSystem {
    pub fn new(seed: u64) -> Self {
        Self {
            disasters: Vec::new(),
            incidents: Vec::new(),
            strains: Vec::new(),
            event_log: VecDeque::with_capacity(40),
            next_strain_id: 1,
            next_incident_id: 1,
            disaster_cooldown_days: 150.0,
            outbreak_cooldown_days: 380.0,
            climate_incident_cooldown_days: 170.0,
            rng: StdRng::seed_from_u64(seed ^ 0xD15A_57E2),
            total_disasters_occurred: 0,
            total_infections: 0,
            total_incidents: 0,
            total_incident_casualties: 0,
            total_refugees: 0,
            total_economic_damage: 0.0,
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
        self.spawn_disaster_at(planet, kind, px, py, year);
    }

    /// Spawns a natural disaster at a chosen location. Weather coupling uses
    /// this to place droughts over the driest region instead of uniformly at
    /// random.
    pub fn spawn_disaster_at(
        &mut self,
        planet: &Planet,
        kind: DisasterKind,
        px: f32,
        py: f32,
        year: f64,
    ) {
        let px = if planet.is_water_at(px, py) {
            px + self.rng.gen_range(-12.0..12.0)
        } else {
            px
        };
        let py = py.clamp(10.0, (GRID_H - 10) as f32);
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
            x: px.rem_euclid(GRID_W as f32),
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

    fn incident_profile(kind: IncidentKind) -> (f32, f32, f32) {
        // (direct damage per pulse, pulse interval in days, economic damage)
        match kind {
            IncidentKind::IndustrialAccident => (0.85, 2.0, 20.0),
            IncidentKind::LabLeak => (0.0, 9999.0, 12.0),
            IncidentKind::Sabotage => (0.42, 2.0, 24.0),
            IncidentKind::Pollution => (0.0, 9999.0, 8.0),
            IncidentKind::Arson => (0.50, 1.0, 16.0),
            IncidentKind::Wildfire => (0.55, 2.0, 18.0),
            IncidentKind::Flood => (0.42, 2.0, 22.0),
            IncidentKind::Storm => (0.32, 1.0, 14.0),
            IncidentKind::NuclearFallout => (0.55, 4.0, 60.0),
        }
    }

    /// Spawns a localized incident. Natural incidents are still driven by
    /// Planet/Weather state; man-made ones are requested by ConflictSystem.
    pub fn spawn_incident(
        &mut self,
        kind: IncidentKind,
        x: f32,
        y: f32,
        radius: f32,
        intensity: f32,
        days: f32,
        source_tribe: Option<u32>,
        year: f64,
    ) -> u32 {
        let id = self.next_incident_id;
        self.next_incident_id += 1;
        let (direct_damage, damage_interval_days, economic_damage) = Self::incident_profile(kind);
        if self.incidents.len() >= 64 {
            if let Some(pos) = self.incidents.iter().position(|i| i.remaining_days <= 0.0) {
                self.incidents.remove(pos);
            } else {
                self.incidents.remove(0);
            }
        }
        self.total_incidents += 1;
        self.incidents.push(HazardIncident {
            id,
            kind,
            x: x.rem_euclid(GRID_W as f32),
            y: y.clamp(0.0, (GRID_H - 1) as f32),
            radius: radius.clamp(2.0, 120.0),
            remaining_days: days.max(0.5),
            total_days: days.max(0.5),
            intensity: intensity.clamp(0.05, 1.0),
            source_tribe,
            pathogen_id: None,
            casualties: 0,
            displaced: 0,
            economic_damage,
            direct_damage,
            damage_interval_days,
            damage_cooldown_days: 0.0,
            reported: false,
        });
        self.push_log(
            year,
            format!(
                "{} reported near ({:.0}, {:.0})",
                kind.name(),
                x.rem_euclid(GRID_W as f32),
                y
            ),
        );
        id
    }

    pub fn spawn_industrial_accident(
        &mut self,
        x: f32,
        y: f32,
        source_tribe: u32,
        year: f64,
    ) -> u32 {
        self.spawn_incident(
            IncidentKind::IndustrialAccident,
            x,
            y,
            13.0,
            0.72,
            20.0,
            Some(source_tribe),
            year,
        )
    }

    /// Releases a pathogen from a research lab. Returns (incident, strain).
    /// This is the only man-made route to a new strain, so a leak is a real
    /// epidemiological event rather than a cosmetic label.
    pub fn spawn_lab_leak(&mut self, x: f32, y: f32, source_tribe: u32, year: f64) -> (u32, u32) {
        let incident_id = self.spawn_incident(
            IncidentKind::LabLeak,
            x,
            y,
            11.0,
            0.65,
            45.0,
            Some(source_tribe),
            year,
        );
        let strain_id = self.spawn_pathogen(year);
        if let Some(strain) = self.strains.iter_mut().find(|s| s.id == strain_id) {
            strain.name = format!("Lab-{}", strain.name);
            strain.virulence = (strain.virulence + 0.08).min(0.9);
        }
        if let Some(inc) = self.incidents.iter_mut().find(|i| i.id == incident_id) {
            inc.pathogen_id = Some(strain_id);
        }
        self.push_log(
            year,
            format!(
                "A laboratory leak near ({:.0}, {:.0}) released a pathogen!",
                x, y
            ),
        );
        (incident_id, strain_id)
    }

    pub fn spawn_sabotage(&mut self, x: f32, y: f32, source_tribe: Option<u32>, year: f64) -> u32 {
        self.spawn_incident(
            IncidentKind::Sabotage,
            x,
            y,
            10.0,
            0.68,
            8.0,
            source_tribe,
            year,
        )
    }

    pub fn spawn_pollution(&mut self, x: f32, y: f32, source_tribe: u32, year: f64) -> u32 {
        self.spawn_incident(
            IncidentKind::Pollution,
            x,
            y,
            26.0,
            0.55,
            140.0,
            Some(source_tribe),
            year,
        )
    }

    pub fn spawn_arson(&mut self, x: f32, y: f32, year: f64) -> u32 {
        self.spawn_incident(IncidentKind::Arson, x, y, 9.0, 0.80, 10.0, None, year)
    }

    pub fn spawn_nuclear_fallout(
        &mut self,
        x: f32,
        y: f32,
        source_tribe: Option<u32>,
        year: f64,
    ) -> u32 {
        self.spawn_incident(
            IncidentKind::NuclearFallout,
            x,
            y,
            58.0,
            0.95,
            520.0,
            source_tribe,
            year,
        )
    }

    /// Steps active disasters, applies localized environmental impact on Planet, and triggers natural cycles.
    pub fn step(&mut self, planet: &mut Planet, dt_days: f32, year: f64, population: usize) {
        self.step_with_weather(planet, None, dt_days, year, population);
    }

    /// Weather-aware step. When a WeatherSystem is supplied, droughts are
    /// placed over the driest region and high flood/drought pressure can
    /// trigger local Flood/Wildfire incidents.
    pub fn step_with_weather(
        &mut self,
        planet: &mut Planet,
        weather: Option<&WeatherSystem>,
        dt_days: f32,
        year: f64,
        population: usize,
    ) {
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
            let mut placed = false;
            if kind == DisasterKind::Drought {
                if let Some(w) = weather {
                    if let Some((idx, p)) = w
                        .pressures
                        .iter()
                        .enumerate()
                        .filter(|(_, p)| p.drought > 0.30)
                        .max_by(|a, b| a.1.drought.total_cmp(&b.1.drought))
                    {
                        let (cx, cy) = region_center(idx);
                        let bias = if p.habitability > 0.02 { 0.5 } else { 1.0 };
                        self.spawn_disaster_at(planet, kind, cx, cy, year);
                        if let Some(d) = self.disasters.last_mut() {
                            d.radius = (d.radius * bias).max(48.0);
                        }
                        placed = true;
                    }
                }
            }
            if !placed {
                self.spawn_disaster(planet, kind, year);
            }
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
                            let burn = (falloff * d.intensity * 24.0 * dt_days)
                                .round()
                                .clamp(0.0, CHAR_MAX as f32) as u8;
                            planet.add_char(idx, burn);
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
        self.step_incidents(planet, dt_days);
        // Fire damage becomes a slow, bounded burn scar on the same tick that
        // it lands, so the renderer never sees flames without burnt ground.
        step_char_layer(planet, dt_days);
        self.maybe_climate_incidents(planet, weather, dt_days, year);
    }

    fn step_incidents(&mut self, planet: &mut Planet, dt_days: f32) {
        for inc in &mut self.incidents {
            inc.remaining_days -= dt_days;
            inc.damage_cooldown_days = (inc.damage_cooldown_days - dt_days).max(0.0);
            let r_i = inc.radius.ceil() as i32;
            let cx = inc.x as i32;
            let cy = inc.y as i32;
            let r2 = inc.radius * inc.radius;
            let intensity = inc.intensity;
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
                    match inc.kind {
                        IncidentKind::IndustrialAccident => {
                            planet.temp[idx] += 18.0 * falloff * intensity;
                            planet.biomass[idx] =
                                (planet.biomass[idx] - 0.12 * falloff * dt_days).max(0.0);
                            planet.soil_fertility[idx] =
                                (planet.soil_fertility[idx] - 0.0012 * falloff * dt_days).max(0.02);
                        }
                        IncidentKind::LabLeak => {}
                        IncidentKind::Sabotage => {
                            planet.biomass[idx] =
                                (planet.biomass[idx] - 0.08 * falloff * dt_days).max(0.0);
                        }
                        IncidentKind::Pollution => {
                            planet.biomass[idx] =
                                (planet.biomass[idx] - 0.035 * falloff * dt_days).max(0.0);
                            planet.soil_fertility[idx] =
                                (planet.soil_fertility[idx] - 0.0008 * falloff * dt_days).max(0.02);
                            planet.soil_moisture[idx] =
                                (planet.soil_moisture[idx] - 0.003 * falloff * dt_days).max(0.0);
                            planet.temp[idx] += 5.0 * falloff * intensity;
                        }
                        IncidentKind::Arson | IncidentKind::Wildfire => {
                            planet.temp[idx] += 10.0 * falloff * intensity;
                            planet.biomass[idx] =
                                (planet.biomass[idx] - 0.22 * falloff * dt_days).max(0.0);
                            planet.soil_fertility[idx] =
                                (planet.soil_fertility[idx] - 0.0010 * falloff * dt_days).max(0.02);
                            // Incidents burn without a queued weather flame
                            // cell, so record their scar directly.
                            let burn = (falloff * intensity * 48.0 * dt_days)
                                .round()
                                .clamp(0.0, CHAR_MAX as f32) as u8;
                            planet.add_char(idx, burn);
                        }
                        IncidentKind::Flood => {
                            planet.soil_moisture[idx] =
                                (planet.soil_moisture[idx] + 0.010 * falloff * dt_days).min(1.0);
                            planet.standing_water[idx] =
                                (planet.standing_water[idx] + 0.004 * falloff * dt_days).min(1.0);
                            planet.biomass[idx] =
                                (planet.biomass[idx] - 0.045 * falloff * dt_days).max(0.0);
                        }
                        IncidentKind::Storm => {
                            planet.temp[idx] -= 8.0 * falloff * intensity;
                            planet.biomass[idx] =
                                (planet.biomass[idx] - 0.025 * falloff * dt_days).max(0.0);
                            planet.soil_moisture[idx] =
                                (planet.soil_moisture[idx] + 0.005 * falloff * dt_days).min(1.0);
                        }
                        IncidentKind::NuclearFallout => {
                            planet.temp[idx] -= 12.0 * falloff * intensity;
                            planet.biomass[idx] =
                                (planet.biomass[idx] - 0.18 * falloff * dt_days).max(0.0);
                            planet.soil_fertility[idx] =
                                (planet.soil_fertility[idx] - 0.0020 * falloff * dt_days).max(0.01);
                            planet.soil_moisture[idx] =
                                (planet.soil_moisture[idx] - 0.002 * falloff * dt_days).max(0.0);
                        }
                    }
                }
            }
        }
        self.incidents.retain(|i| i.remaining_days > 0.0);
    }

    fn maybe_climate_incidents(
        &mut self,
        planet: &Planet,
        weather: Option<&WeatherSystem>,
        dt_days: f32,
        year: f64,
    ) {
        let Some(w) = weather else { return };
        self.climate_incident_cooldown_days -= dt_days;
        if self.climate_incident_cooldown_days > 0.0 {
            return;
        }
        self.climate_incident_cooldown_days = self.rng.gen_range(140.0..280.0);

        // Prefer the most flooded region, then the driest region.
        let flood = w
            .pressures
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.flood.total_cmp(&b.1.flood));
        if let Some((idx, p)) = flood {
            if p.flood > 0.18 {
                let (cx, cy) = region_center(idx);
                self.spawn_incident(
                    IncidentKind::Flood,
                    cx,
                    cy,
                    30.0,
                    (0.4 + p.flood * 0.8).min(1.0),
                    22.0,
                    None,
                    year,
                );
                return;
            }
        }
        let dry = w
            .pressures
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.drought.total_cmp(&b.1.drought));
        if let Some((idx, p)) = dry {
            if p.drought > 0.55 {
                let (cx, cy) = region_center(idx);
                let pidx = planet.idx_at(cx, cy);
                if !planet.biome[pidx].is_water() {
                    self.spawn_incident(
                        IncidentKind::Wildfire,
                        cx,
                        cy,
                        22.0,
                        (p.drought * 0.9).min(1.0),
                        16.0,
                        None,
                        year,
                    );
                    return;
                }
            }
        }
        if let Some(ep) = w
            .episodes
            .iter()
            .filter(|e| e.kind == EpisodeKind::Storm)
            .max_by(|a, b| a.intensity.total_cmp(&b.intensity))
        {
            if ep.intensity > 0.55 {
                self.spawn_incident(
                    IncidentKind::Storm,
                    ep.x,
                    ep.y,
                    ep.radius.min(36.0),
                    ep.intensity,
                    10.0,
                    None,
                    year,
                );
            }
        }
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
        for inc in &self.incidents {
            let mult = inc.kind.hazard_multiplier();
            if mult <= 0.0 {
                continue;
            }
            let mut dx = (inc.x - px).abs();
            if dx > GRID_W as f32 * 0.5 {
                dx = GRID_W as f32 - dx;
            }
            let dy = inc.y - py;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist < inc.radius {
                let h = (1.0 - dist / inc.radius) * inc.intensity * mult;
                if h > max_h {
                    max_h = h;
                }
            }
        }
        max_h
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::planet::{Biome, Planet};
    use crate::sim::weather::WeatherSystem;

    #[test]
    fn lab_leak_creates_a_linked_pathogen_strain() {
        let mut hazards = HazardsSystem::new(11);
        let (incident_id, strain_id) = hazards.spawn_lab_leak(100.0, 120.0, 7, 3.5);
        let incident = hazards
            .incidents
            .iter()
            .find(|i| i.id == incident_id)
            .expect("lab leak incident");
        assert_eq!(incident.kind, IncidentKind::LabLeak);
        assert_eq!(incident.pathogen_id, Some(strain_id));
        assert_eq!(incident.source_tribe, Some(7));
        let strain = hazards
            .strains
            .iter()
            .find(|s| s.id == strain_id)
            .expect("released strain");
        assert!(strain.name.starts_with("Lab-"));
        assert!(hazards.total_incidents >= 1);
        assert!(hazards.total_infections == 0);
    }

    #[test]
    fn industrial_incident_damages_soil_and_expires() {
        let mut hazards = HazardsSystem::new(12);
        let mut planet = Planet::generate(12);
        let x = 200.0;
        let y = 220.0;
        let idx = planet.idx_at(x, y);
        let biomass_before = planet.biomass[idx];
        let incident_id = hazards.spawn_industrial_accident(x, y, 3, 2.0);
        assert!(hazards.hazard_at(x, y) > 0.0);
        hazards.step(&mut planet, 2.0, 2.0, 100);
        assert!(planet.biomass[idx] <= biomass_before);
        hazards.step(&mut planet, 40.0, 3.0, 100);
        assert!(!hazards.incidents.iter().any(|i| i.id == incident_id));
    }

    #[test]
    fn fire_leaves_bounded_char_that_weathers_away() {
        let mut planet = Planet::flat_test();
        let idx = planet.idx_at(320.0, 320.0);

        // Full-intensity flame for a day scars the tile.
        planet.fire[idx] = 1.0;
        step_char_layer(&mut planet, 1.0);
        let first = planet.char[idx];
        assert!(first >= 80, "fire barely scarred the tile ({first})");

        // Sustained burning saturates at 255 instead of wrapping.
        for _ in 0..8 {
            planet.fire[idx] = 1.0;
            step_char_layer(&mut planet, 2.0);
        }
        assert_eq!(planet.char[idx], CHAR_MAX);

        // Once the flame dies, rain and wet soil reclaim the scar, down to 0.
        planet.fire[idx] = 0.0;
        planet.rainfall[idx] = 1.0;
        planet.soil_moisture[idx] = 1.0;
        step_char_layer(&mut planet, 1.0);
        assert!(
            planet.char[idx] < CHAR_MAX,
            "weathered scar did not decay at all"
        );
        for _ in 0..400 {
            step_char_layer(&mut planet, 1.0);
        }
        assert_eq!(planet.char[idx], 0, "scar should weather back to bare ground");
        assert_eq!(planet.char_at(320.0, 320.0), 0);
    }

    #[test]
    fn arson_incident_scars_ground_without_flames() {
        let mut planet = Planet::flat_test();
        let mut hazards = HazardsSystem::new(41);
        let x = 400.0;
        let y = 400.0;
        let idx = planet.idx_at(x, y);
        assert_eq!(planet.fire[idx], 0.0);
        hazards.spawn_arson(x, y, 1.0);
        hazards.step(&mut planet, 1.0, 1.0, 100);
        // The incident paints char directly; no weather flame cell exists.
        assert_eq!(planet.fire[idx], 0.0);
        assert!(planet.char[idx] > 0, "arson left no burn scar");
        assert!(planet.char[idx] <= CHAR_MAX);
    }

    #[test]
    fn fire_spread_respects_wind_and_fuel() {
        // `update_rainfall` derives a steady, mostly eastward wind at year 0.
        // Starting from a dry, fuel-rich tile, the downwind (+x) neighbour must
        // ignite far more often than the upwind (-x) one.
        let (mut east, mut west) = (0u32, 0u32);
        let trials = 48u64;
        for seed in 0..trials {
            let mut planet = Planet::flat_test();
            planet.biome.fill(Biome::Grassland);
            planet.biomass.fill(0.9);
            planet.soil_fertility.fill(0.8);
            planet.soil_moisture.fill(0.0);
            planet.rainfall.fill(0.0);

            let mut weather = WeatherSystem::new(seed + 1, &planet);
            let (cx, cy) = (300usize, 300usize);
            let idx = cy * GRID_W + cx;
            assert!(weather.ignite_at(&mut planet, cx as f32, cy as f32, 0.0));

            // One call advances four internal day-steps: the centre burns down
            // and rolls spread onto its neighbours.
            weather.step(&mut planet, 1.0, 0.0, 0.0);

            if planet.fire[idx + 1] > 0.0 {
                east += 1;
            }
            if planet.fire[idx - 1] > 0.0 {
                west += 1;
            }
            assert!(planet.fire[idx].is_finite());
            assert!(weather.burning.len() < planet.fire.len());
            assert!(planet.fire[idx + 1].is_finite() && planet.fire[idx - 1].is_finite());
        }

        assert!(east >= 12, "downwind neighbour never ignited ({east})");
        assert!(
            east > west,
            "wind did not bias spread: east={east} west={west}"
        );
    }

    #[test]
    fn char_layer_stays_in_bounds_and_deterministic() {
        let mut a = Planet::flat_test();
        let mut b = Planet::flat_test();
        for i in (0..a.fire.len()).step_by(37) {
            a.fire[i] = 0.9;
            b.fire[i] = 0.9;
        }
        for _ in 0..10 {
            step_char_layer(&mut a, 1.5);
            step_char_layer(&mut b, 1.5);
        }
        assert_eq!(a.char, b.char, "char step must be deterministic");
        assert!(a.char.iter().all(|&c| c <= CHAR_MAX));
        assert!(a.char.iter().any(|&c| c > 0));
    }
}
