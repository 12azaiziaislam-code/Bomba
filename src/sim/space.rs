use crate::sim::civilization::{BuildingKind, CivilizationSystem, CultureStyle};
use crate::sim::conflict::ConflictSystem;
use crate::sim::planet::{OffworldKind, OffworldMap, OFFWORLD_H, OFFWORLD_W};
use crate::sim::solar_system::SolarSystem;
use glam::DVec2;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissionKind {
    MoonOutpost,
    MarsColony,
    AsteroidMine,
    GasGiantStation,
}

impl MissionKind {
    pub fn name(self) -> &'static str {
        match self {
            MissionKind::MoonOutpost => "Lunar Outpost",
            MissionKind::MarsColony => "Mars Colony",
            MissionKind::AsteroidMine => "Belt Mining Rig",
            MissionKind::GasGiantStation => "Orbital Habitat",
        }
    }

    pub fn target_body_index(self) -> usize {
        match self {
            MissionKind::MoonOutpost => 4,     // Moon
            MissionKind::MarsColony => 5,      // Mars
            MissionKind::AsteroidMine => 6,    // Jupiter
            MissionKind::GasGiantStation => 7, // Saturn
        }
    }
}

#[derive(Clone, Debug)]
pub struct EarthLiftoff {
    pub x: f32,
    pub y: f32,
    pub altitude: f32,
    pub target_name: &'static str,
    pub color: [u8; 3],
}

#[derive(Clone, Debug)]
pub struct SpaceShip {
    pub id: u64,
    pub name: String,
    pub origin_tribe: String,
    pub color: [u8; 3],
    pub kind: MissionKind,
    pub target_body_idx: usize,
    pub start_pos: DVec2,
    pub pos: DVec2,
    pub vel_dir: DVec2,
    pub progress: f64,
    pub duration_days: f64,
    pub colonists: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffworldBldKind {
    LandingPad,
    Biodome,
    TerraTower,
    ResearchLab,
}

#[derive(Clone, Debug)]
pub struct OffworldBuilding {
    pub kind: OffworldBldKind,
    pub x: f32,
    pub y: f32,
    pub color: [u8; 3],
}

#[derive(Clone, Debug)]
pub struct OffworldColonist {
    pub id: u64,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub home_x: f32,
    pub home_y: f32,
    pub walk_phase: f32,
    pub color: [u8; 3],
}

#[derive(Clone, Debug)]
pub struct SpaceColony {
    pub id: u32,
    pub name: String,
    pub founder_tribe: String,
    pub culture: CultureStyle,
    pub color: [u8; 3],
    pub body_idx: usize,
    pub founded_year: f64,
    pub surface_x: f32,
    pub surface_y: f32,
    pub population: f64,
    pub domes: u32,
    pub terraforming: f32,
    pub science_output: f32,
}

pub struct SpaceProgram {
    pub active_liftoffs: Vec<EarthLiftoff>,
    pub ships_in_transit: Vec<SpaceShip>,
    pub colonies: Vec<SpaceColony>,
    pub space_log: VecDeque<String>,
    pub moon_map: OffworldMap,
    pub mars_map: OffworldMap,
    pub moon_buildings: Vec<OffworldBuilding>,
    pub mars_buildings: Vec<OffworldBuilding>,
    pub moon_colonists: Vec<OffworldColonist>,
    pub mars_colonists: Vec<OffworldColonist>,
    pub total_launches: u64,
    next_ship_id: u64,
    next_colony_id: u32,
    next_colonist_id: u64,
    launch_cooldown_days: f32,
    rng: StdRng,
}

impl SpaceProgram {
    pub fn new(seed: u64) -> Self {
        Self {
            active_liftoffs: Vec::new(),
            ships_in_transit: Vec::new(),
            colonies: Vec::new(),
            space_log: VecDeque::with_capacity(28),
            moon_map: OffworldMap::generate(seed, OffworldKind::Moon),
            mars_map: OffworldMap::generate(seed, OffworldKind::Mars),
            moon_buildings: Vec::new(),
            mars_buildings: Vec::new(),
            moon_colonists: Vec::new(),
            mars_colonists: Vec::new(),
            total_launches: 0,
            next_ship_id: 1,
            next_colony_id: 1,
            next_colonist_id: 1,
            launch_cooldown_days: 15.0,
            rng: StdRng::seed_from_u64(seed ^ 0x59AC_E001),
        }
    }

    fn push_log(&mut self, year: f64, msg: String) {
        if self.space_log.len() >= 24 {
            self.space_log.pop_front();
        }
        self.space_log
            .push_back(format!("[Yr {:.1}] {}", year, msg));
    }

    pub fn moon_terraforming(&self) -> f32 {
        self.colonies
            .iter()
            .filter(|c| c.body_idx == 4)
            .map(|c| c.terraforming)
            .fold(0.0_f32, f32::max)
    }

    pub fn mars_terraforming(&self) -> f32 {
        self.colonies
            .iter()
            .filter(|c| c.body_idx == 5)
            .map(|c| c.terraforming)
            .fold(0.0_f32, f32::max)
    }

    pub fn step(
        &mut self,
        solar: &mut SolarSystem,
        civ: &mut CivilizationSystem,
        conflict: &ConflictSystem,
        dt_days: f32,
        year: f64,
    ) {
        if dt_days <= 0.0 {
            return;
        }

        for lo in &mut self.active_liftoffs {
            lo.altitude += dt_days * 12.0;
        }
        self.active_liftoffs.retain(|lo| lo.altitude < 90.0);

        self.launch_cooldown_days -= dt_days;
        if self.launch_cooldown_days <= 0.0 && self.ships_in_transit.len() < 8 {
            self.launch_cooldown_days = 65.0;
            for tribe in &mut civ.tribes {
                // No era label and no raw discovery bit can launch a rocket.
                // The complete institutional DAG, operational launch site and
                // industrial base are checked directly, and conflict/world
                // politics must also permit the launch.
                if tribe.launch_ready()
                    && conflict.space_launch_allowed(tribe.id)
                    && tribe.goods_stock >= 40.0
                    && tribe.materials >= 60.0
                    && tribe.member_count >= 14
                {
                    tribe.goods_stock -= 40.0;
                    tribe.materials -= 60.0;

                    let has_moon = self.colonies.iter().any(|c| c.body_idx == 4);
                    let has_mars = self.colonies.iter().any(|c| c.body_idx == 5);
                    let has_jup = self.colonies.iter().any(|c| c.body_idx == 6);
                    let has_sat = self.colonies.iter().any(|c| c.body_idx == 7);
                    let kind = if !has_moon {
                        MissionKind::MoonOutpost
                    } else if !has_mars {
                        MissionKind::MarsColony
                    } else if !has_jup {
                        MissionKind::AsteroidMine
                    } else if !has_sat {
                        MissionKind::GasGiantStation
                    } else {
                        match self.total_launches % 4 {
                            0 => MissionKind::MoonOutpost,
                            1 => MissionKind::MarsColony,
                            2 => MissionKind::AsteroidMine,
                            _ => MissionKind::GasGiantStation,
                        }
                    };

                    let target_idx = kind.target_body_index();
                    let target_name = solar.bodies[target_idx].name;
                    let start_pos = solar.earth_pos();
                    let sid = self.next_ship_id;
                    self.next_ship_id += 1;
                    self.total_launches += 1;

                    let duration_days = match kind {
                        MissionKind::MoonOutpost => 30.0,
                        MissionKind::MarsColony => 120.0,
                        MissionKind::AsteroidMine => 240.0,
                        MissionKind::GasGiantStation => 340.0,
                    };

                    let (lx, ly) = tribe
                        .buildings
                        .iter()
                        .find(|b| b.kind == BuildingKind::Launchpad && b.is_operational())
                        .map(|b| (b.x, b.y))
                        .unwrap_or((tribe.center_x, tribe.center_y));

                    self.active_liftoffs.push(EarthLiftoff {
                        x: lx,
                        y: ly,
                        altitude: 0.0,
                        target_name,
                        color: tribe.color,
                    });

                    self.ships_in_transit.push(SpaceShip {
                        id: sid,
                        name: format!("{}-{}", tribe.name, sid),
                        origin_tribe: tribe.name.clone(),
                        color: tribe.color,
                        kind,
                        target_body_idx: target_idx,
                        start_pos,
                        pos: start_pos,
                        vel_dir: DVec2::X,
                        progress: 0.0,
                        duration_days,
                        colonists: 14 + (tribe.member_count / 10).min(24),
                    });

                    self.push_log(
                        year,
                        format!(
                            "🚀 {} launched '{}' toward {}!",
                            tribe.name,
                            kind.name(),
                            target_name
                        ),
                    );
                    break;
                }
            }
        }

        let mut arrived = Vec::new();
        for (idx, ship) in self.ships_in_transit.iter_mut().enumerate() {
            ship.progress += (dt_days as f64) / ship.duration_days;
            let t = ship.progress.clamp(0.0, 1.0);
            let target_pos = solar.bodies[ship.target_body_idx].pos;
            let chord = target_pos - ship.start_pos;
            let perp = DVec2::new(-chord.y, chord.x) * 0.28;
            let curve_offset = perp * (std::f64::consts::PI * t).sin();
            let new_pos = ship.start_pos + chord * t + curve_offset;
            let delta = new_pos - ship.pos;
            if delta.length_squared() > 1e-10 {
                ship.vel_dir = delta.normalize();
            }
            ship.pos = new_pos;
            if ship.progress >= 1.0 {
                arrived.push(idx);
            }
        }

        for idx in arrived.into_iter().rev() {
            let ship = self.ships_in_transit.swap_remove(idx);
            let b_idx = ship.target_body_idx;
            let body_name = solar.bodies[b_idx].name;

            if let Some(col_idx) = self
                .colonies
                .iter()
                .position(|c| c.body_idx == b_idx && c.founder_tribe == ship.origin_tribe)
            {
                let (sx, sy, col_rgb, domes, cname) = {
                    let col = &mut self.colonies[col_idx];
                    col.population += ship.colonists as f64;
                    col.domes += 1;
                    (
                        col.surface_x,
                        col.surface_y,
                        col.color,
                        col.domes,
                        col.name.clone(),
                    )
                };
                let ang = self.rng.gen_range(0.0..std::f32::consts::TAU);
                let dist = self.rng.gen_range(8.0..26.0);
                let bx = (sx + ang.cos() * dist).rem_euclid(OFFWORLD_W as f32);
                let by = (sy + ang.sin() * dist).clamp(12.0, (OFFWORLD_H - 12) as f32);
                if b_idx == 4 {
                    let bkind = if domes % 3 == 0 {
                        OffworldBldKind::ResearchLab
                    } else {
                        OffworldBldKind::Biodome
                    };
                    self.moon_buildings.push(OffworldBuilding {
                        kind: bkind,
                        x: bx,
                        y: by,
                        color: col_rgb,
                    });
                    self.spawn_offworld_colonists(4, sx, sy, col_rgb, 6);
                } else if b_idx == 5 {
                    let bkind = if domes % 3 == 0 {
                        OffworldBldKind::ResearchLab
                    } else if domes % 2 == 0 {
                        OffworldBldKind::TerraTower
                    } else {
                        OffworldBldKind::Biodome
                    };
                    self.mars_buildings.push(OffworldBuilding {
                        kind: bkind,
                        x: bx,
                        y: by,
                        color: col_rgb,
                    });
                    self.spawn_offworld_colonists(5, sx, sy, col_rgb, 6);
                }
                let msg = format!(
                    "🛰 Supply ship '{}' expanded {} on {}",
                    ship.name, cname, body_name
                );
                self.push_log(year, msg);
            } else {
                let cid = self.next_colony_id;
                self.next_colony_id += 1;
                let cname = format!("New {} #{}", ship.origin_tribe, cid);
                let sx = self.rng.gen_range(50.0..(OFFWORLD_W - 50) as f32);
                let sy = self.rng.gen_range(35.0..(OFFWORLD_H - 35) as f32);

                if b_idx == 4 {
                    self.moon_buildings.push(OffworldBuilding {
                        kind: OffworldBldKind::LandingPad,
                        x: sx,
                        y: sy,
                        color: ship.color,
                    });
                    self.moon_buildings.push(OffworldBuilding {
                        kind: OffworldBldKind::Biodome,
                        x: sx + 8.0,
                        y: sy - 4.0,
                        color: ship.color,
                    });
                    self.spawn_offworld_colonists(4, sx, sy, ship.color, 14);
                } else if b_idx == 5 {
                    self.mars_buildings.push(OffworldBuilding {
                        kind: OffworldBldKind::LandingPad,
                        x: sx,
                        y: sy,
                        color: ship.color,
                    });
                    self.mars_buildings.push(OffworldBuilding {
                        kind: OffworldBldKind::Biodome,
                        x: sx + 8.0,
                        y: sy - 4.0,
                        color: ship.color,
                    });
                    self.mars_buildings.push(OffworldBuilding {
                        kind: OffworldBldKind::TerraTower,
                        x: sx - 8.0,
                        y: sy + 5.0,
                        color: ship.color,
                    });
                    self.spawn_offworld_colonists(5, sx, sy, ship.color, 14);
                }

                self.colonies.push(SpaceColony {
                    id: cid,
                    name: cname.clone(),
                    founder_tribe: ship.origin_tribe,
                    culture: CultureStyle::Highland,
                    color: ship.color,
                    body_idx: b_idx,
                    founded_year: year,
                    surface_x: sx,
                    surface_y: sy,
                    population: ship.colonists as f64,
                    domes: 1,
                    terraforming: 0.03,
                    science_output: 1.5,
                });
                self.push_log(
                    year,
                    format!("🪐 Colony '{}' established on {}!", cname, body_name),
                );
            }
        }

        // Grow colonies, expand biodomes & terraform Moon/Mars
        let dt_f = dt_days as f64;
        for col in &mut self.colonies {
            let cap = (col.domes as f64) * 65.0 + 40.0;
            if col.population < cap {
                col.population = (col.population + col.population * 0.0025 * dt_f).min(cap);
            }
            if col.population > (col.domes as f64) * 45.0 && col.domes < 12 {
                col.domes += 1;
            }
            if matches!(col.body_idx, 4 | 5) && col.terraforming < 1.0 {
                col.terraforming =
                    (col.terraforming + 0.00011 * dt_days * (col.domes as f32)).min(1.0);
                let body = &mut solar.bodies[col.body_idx];
                body.habitability = (body.habitability + 0.00008 * dt_days).min(0.95);
                if col.body_idx == 5 && body.mean_temp_c < 14.0 {
                    body.mean_temp_c = (body.mean_temp_c + 0.004 * dt_days).min(14.0);
                }
            }
            col.science_output = (col.population as f32) * 0.12 + (col.domes as f32) * 1.2;
        }

        // Animate off-world astronauts walking on Moon & Mars surfaces!
        let step_dt = dt_days.min(0.5);
        for c in self
            .moon_colonists
            .iter_mut()
            .chain(self.mars_colonists.iter_mut())
        {
            let dx = c.home_x - c.x;
            let dy = c.home_y - c.y;
            if dx * dx + dy * dy > 32.0 * 32.0 {
                let len = (dx * dx + dy * dy).sqrt().max(0.001);
                c.vx = dx / len;
                c.vy = dy / len;
            } else {
                let h = ((c.id.wrapping_mul(2654435761) ^ (c.walk_phase.to_bits() as u64)) & 1023)
                    as f32
                    / 1024.0;
                let rot = (h - 0.5) * 0.35;
                let (s, cs) = rot.sin_cos();
                let nvx = c.vx * cs - c.vy * s;
                let nvy = c.vx * s + c.vy * cs;
                c.vx = nvx;
                c.vy = nvy;
            }
            c.x = (c.x + c.vx * 3.8 * step_dt).rem_euclid(OFFWORLD_W as f32);
            c.y = (c.y + c.vy * 3.8 * step_dt).clamp(8.0, (OFFWORLD_H - 9) as f32);
            c.walk_phase = (c.walk_phase + 5.0 * step_dt).rem_euclid(std::f32::consts::TAU);
        }
    }

    fn spawn_offworld_colonists(
        &mut self,
        body_idx: usize,
        sx: f32,
        sy: f32,
        color: [u8; 3],
        count: usize,
    ) {
        let target = if body_idx == 4 {
            &mut self.moon_colonists
        } else {
            &mut self.mars_colonists
        };
        if target.len() >= 180 {
            return;
        }
        for _ in 0..count {
            let cid = self.next_colonist_id;
            self.next_colonist_id += 1;
            let ang = self.rng.gen_range(0.0..std::f32::consts::TAU);
            let px = (sx + self.rng.gen_range(-6.0..6.0)).rem_euclid(OFFWORLD_W as f32);
            let py = (sy + self.rng.gen_range(-6.0..6.0)).clamp(10.0, (OFFWORLD_H - 10) as f32);
            target.push(OffworldColonist {
                id: cid,
                x: px,
                y: py,
                vx: ang.cos(),
                vy: ang.sin(),
                home_x: sx,
                home_y: sy,
                walk_phase: 0.0,
                color,
            });
        }
    }

    /// A nuclear strike on a tribe severs its launch pipeline. Ships already in
    /// transit are lost and any launchpad-related ambition is set back.
    pub fn on_nuclear_catastrophe(&mut self, tribe_name: &str, year: f64) -> usize {
        let before = self.ships_in_transit.len();
        self.ships_in_transit
            .retain(|s| s.origin_tribe != tribe_name);
        let lost = before - self.ships_in_transit.len();
        if lost > 0 {
            self.push_log(
                year,
                format!("☢ {} supply ships lost in the nuclear catastrophe", lost),
            );
        } else {
            self.push_log(
                year,
                format!("☢ {} space program thrown into crisis", tribe_name),
            );
        }
        lost
    }

    pub fn total_space_population(&self) -> usize {
        self.colonies
            .iter()
            .map(|c| c.population.round() as usize)
            .sum()
    }
}
