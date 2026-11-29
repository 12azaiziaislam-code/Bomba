use crate::sim::brain::Discovery;
use crate::sim::civilization::{BuildingKind, CivilizationSystem, CultureStyle, TechEra, Tribe};
use crate::sim::conflict::ConflictSystem;
use crate::sim::planet::{OffworldKind, OffworldMap, OFFWORLD_H, OFFWORLD_W};
use crate::sim::planetary_map::{
    HazardSummary, LandingSite, PlanetaryMap, ResourceDepositSummary, SurfaceClass, SurfaceTileInfo,
    PLANETARY_H, PLANETARY_W,
};
use crate::sim::solar_system::{BodyKind, CelestialBody, SolarSystem};
use glam::DVec2;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::cell::OnceCell;
use std::collections::VecDeque;
use std::f64::consts::{PI, TAU};
use std::fmt;

/// Minimum consumables a lander must deliver before a colony can be founded.
pub const MIN_COLONY_SUPPLIES: f32 = 30.0;
/// Minimum industrial equipment a lander must deliver before a colony can grow.
pub const MIN_COLONY_EQUIPMENT: f32 = 25.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissionKind {
    MoonOutpost,
    MarsColony,
    AsteroidMine,
    GasGiantStation,
    BodyOutpost,
    SupplyRun,
}

impl MissionKind {
    pub fn name(self) -> &'static str {
        match self {
            MissionKind::MoonOutpost => "Lunar Outpost",
            MissionKind::MarsColony => "Mars Colony",
            MissionKind::AsteroidMine => "Belt Mining Rig",
            MissionKind::GasGiantStation => "Orbital Habitat",
            MissionKind::BodyOutpost => "Surface Expedition",
            MissionKind::SupplyRun => "Supply Run",
        }
    }

    /// Legacy fixed target used by the old automatic program.
    pub fn target_body_index(self) -> usize {
        match self {
            MissionKind::MoonOutpost => 4,
            MissionKind::MarsColony => 5,
            MissionKind::AsteroidMine => 6,
            MissionKind::GasGiantStation => 7,
            MissionKind::BodyOutpost | MissionKind::SupplyRun => 0,
        }
    }

    pub fn is_supply_run(self) -> bool {
        self == MissionKind::SupplyRun
    }

    pub fn for_body(body: &CelestialBody) -> Self {
        match body.name {
            "Moon" => MissionKind::MoonOutpost,
            "Mars" => MissionKind::MarsColony,
            _ if body.kind == BodyKind::AsteroidBelt => MissionKind::AsteroidMine,
            _ if body.kind == BodyKind::GasGiant => MissionKind::GasGiantStation,
            _ => MissionKind::BodyOutpost,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColonyStatus {
    Outpost,
    Growing,
    Stable,
    Starving,
    Abandoned,
}

impl ColonyStatus {
    pub fn name(self) -> &'static str {
        match self {
            ColonyStatus::Outpost => "Outpost",
            ColonyStatus::Growing => "Growing",
            ColonyStatus::Stable => "Stable",
            ColonyStatus::Starving => "Starving",
            ColonyStatus::Abandoned => "Abandoned",
        }
    }

    pub fn is_active(self) -> bool {
        !matches!(self, ColonyStatus::Abandoned)
    }
}

/// How a settlement is physically anchored to its destination. Solid worlds
/// use surface domes, gas giants float aerostat cloud cities, and the belt uses
/// small anchored mining rigs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColonyKind {
    Surface,
    Aerostat,
    MiningOutpost,
}

impl ColonyKind {
    pub fn name(self) -> &'static str {
        match self {
            ColonyKind::Surface => "Surface Colony",
            ColonyKind::Aerostat => "Aerostat Cloud City",
            ColonyKind::MiningOutpost => "Belt Mining Outpost",
        }
    }

    pub fn for_body(body: &CelestialBody) -> Self {
        if body.supports_aerostat() {
            ColonyKind::Aerostat
        } else if body.supports_mining_outpost() {
            ColonyKind::MiningOutpost
        } else {
            ColonyKind::Surface
        }
    }

    pub fn is_mining(self) -> bool {
        matches!(self, ColonyKind::MiningOutpost)
    }

    pub fn is_floating(self) -> bool {
        matches!(self, ColonyKind::Aerostat)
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
    /// Consumables carried for the voyage and for the first colony supply window.
    pub cargo_supplies: f32,
    /// Industrial equipment / habitat machinery.
    pub cargo_equipment: f32,
    /// Knowledge mask copied from the launching tribe.
    pub knowledge: u16,
    /// 0..1 chance of a rough landing that damages cargo.
    pub risk: f32,
    /// Index into the target body's surveyed landing sites.
    pub landing_site: usize,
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
    pub body_idx: usize,
    pub kind: OffworldBldKind,
    pub x: f32,
    pub y: f32,
    pub color: [u8; 3],
}

#[derive(Clone, Debug)]
pub struct OffworldColonist {
    pub body_idx: usize,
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
    /// Food, water, oxygen and other consumables on site.
    pub supplies: f32,
    /// Machinery, pressure domes and spare parts.
    pub equipment: f32,
    /// 0..1 local industrial capability derived from equipment and population.
    pub industry: f32,
    /// 0..1 retained scientific/technical knowledge.
    pub knowledge: f32,
    pub status: ColonyStatus,
    pub last_resupply_year: f64,
    pub resource_access: f32,
    pub hazard_risk: f32,
    /// Surface, floating aerostat, or belt mining outpost.
    pub kind: ColonyKind,
    /// Ore units per day exported by a mining outpost (0 for other kinds).
    pub mining_yield: f32,
    /// Lifetime ore extracted, for reporting and tests.
    pub mined_units: f64,
}

impl SpaceColony {
    pub fn consumption_per_day(&self) -> f32 {
        (self.population.max(0.0) as f32 * 0.030 + 0.15).max(0.0)
    }

    pub fn supply_days_left(&self) -> f32 {
        let consumption = self.consumption_per_day();
        if consumption <= 0.0 {
            0.0
        } else {
            self.supplies / consumption
        }
    }

    pub fn population_cap(&self) -> f64 {
        self.domes as f64 * 65.0 + 40.0
    }
}

#[derive(Clone, Debug)]
pub struct TravelPlan {
    pub origin_body: usize,
    pub target_body: usize,
    pub target_name: &'static str,
    pub target_class: SurfaceClass,
    pub distance_au: f64,
    pub delta_v_kms: f32,
    pub duration_days: f64,
    pub launch_mass_tons: f32,
    pub fuel_units: f32,
    pub supply_units: f32,
    pub equipment_units: f32,
    pub crew: usize,
    pub risk: f32,
    pub tech_mask: u16,
    pub landing_site: usize,
    /// Current Earth-target phase angle in degrees.
    pub phase_angle_deg: f32,
    /// Phase angle that would give an optimal Hohmann departure, in degrees.
    pub required_phase_deg: f32,
    /// Whether the departure window is currently open.
    pub window_open: bool,
    /// Days until the next departure window (0 when open).
    pub wait_days: f64,
    /// Fractional flight-time penalty from departing out of phase.
    pub phase_penalty: f32,
}

impl TravelPlan {
    /// Wait plus transit: the real time from decision to arrival.
    pub fn total_days(&self) -> f64 {
        self.wait_days + self.duration_days
    }
}

#[derive(Clone, Debug)]
pub struct LaunchAssessment {
    pub plan: Option<TravelPlan>,
    pub can_launch: bool,
    pub blockers: Vec<String>,
    pub missing_tech: Vec<&'static str>,
    pub fuel_available: f32,
    pub supplies_available: f32,
    pub equipment_available: f32,
}

#[derive(Clone, Debug)]
pub struct LaunchError {
    pub message: String,
}

impl fmt::Display for LaunchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for LaunchError {}

pub struct SpaceProgram {
    pub active_liftoffs: Vec<EarthLiftoff>,
    pub ships_in_transit: Vec<SpaceShip>,
    pub colonies: Vec<SpaceColony>,
    pub space_log: VecDeque<String>,
    /// Body specs kept for lazy deterministic surface generation.
    body_templates: Vec<CelestialBody>,
    /// Indexed by solar-system body index. Generated on first access; the Sun
    /// has no map. This keeps non-space simulations from paying for every map.
    surface_maps: Vec<OnceCell<PlanetaryMap>>,
    pub active_surface_body: usize,
    pub surface_buildings: Vec<OffworldBuilding>,
    pub surface_colonists: Vec<OffworldColonist>,
    pub total_launches: u64,
    /// World seed used to lazily regenerate deterministic surface maps.
    seed: u64,
    /// Most recent simulated year, used for readable launch logs.
    pub current_year: f64,
    /// Sandbox/performance switch. Tests and scripted scenarios turn this off.
    pub automated_launches: bool,
    next_ship_id: u64,
    next_colony_id: u32,
    next_colonist_id: u64,
    launch_cooldown_days: f32,
    rng: StdRng,
}

impl SpaceProgram {
    pub fn new(seed: u64, solar: &SolarSystem) -> Self {
        let surface_maps = (0..solar.bodies.len())
            .map(|_| OnceCell::new())
            .collect();

        Self {
            active_liftoffs: Vec::new(),
            ships_in_transit: Vec::new(),
            colonies: Vec::new(),
            space_log: VecDeque::with_capacity(28),
            body_templates: solar.bodies.clone(),
            surface_maps,
            active_surface_body: solar.earth_index,
            surface_buildings: Vec::new(),
            surface_colonists: Vec::new(),
            total_launches: 0,
            seed,
            current_year: 0.0,
            automated_launches: true,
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

    // ---------------------------------------------------------------------
    // Surface / UI API
    // ---------------------------------------------------------------------

    pub fn surface_map(&self, body_idx: usize) -> Option<&PlanetaryMap> {
        let body = self.body_templates.get(body_idx)?;
        if body.kind == BodyKind::Star || body.kind == BodyKind::AsteroidBelt {
            return None;
        }
        Some(
            self.surface_maps
                .get(body_idx)?
                .get_or_init(|| PlanetaryMap::generate(self.seed, body_idx, body)),
        )
    }

    /// Whether a body can have a surveyed surface, without generating it yet.
    pub fn body_has_surface(&self, body_idx: usize) -> bool {
        self.body_templates
            .get(body_idx)
            .map(|b| b.is_landable() || b.supports_aerostat())
            .unwrap_or(false)
    }

    pub fn surface_map_mut(&mut self, body_idx: usize) -> Option<&mut PlanetaryMap> {
        let body = self.body_templates.get(body_idx)?.clone();
        if body.kind == BodyKind::Star || body.kind == BodyKind::AsteroidBelt {
            return None;
        }
        let seed = self.seed;
        let cell = self.surface_maps.get_mut(body_idx)?;
        if cell.get().is_none() {
            let _ = cell.set(PlanetaryMap::generate(seed, body_idx, &body));
        }
        cell.get_mut()
    }

    pub fn active_surface_map(&self) -> Option<&PlanetaryMap> {
        self.surface_map(self.active_surface_body)
    }

    /// UI entry point: switch the inspected/rendered body if it has a map.
    pub fn set_active_surface(&mut self, body_idx: usize) -> bool {
        if self.body_has_surface(body_idx) {
            self.active_surface_body = body_idx;
            true
        } else {
            false
        }
    }

    pub fn body_surface_summary(
        &self,
        body_idx: usize,
    ) -> Option<&crate::sim::planetary_map::SurfaceSummary> {
        self.surface_map(body_idx).map(|m| &m.summary)
    }

    pub fn inspect_surface_tile(
        &self,
        body_idx: usize,
        x: usize,
        y: usize,
    ) -> Option<SurfaceTileInfo> {
        self.surface_map(body_idx)?.tile_info(x, y)
    }

    pub fn landing_sites(&self, body_idx: usize) -> &[LandingSite] {
        self.surface_map(body_idx)
            .map(|m| m.landing_sites.as_slice())
            .unwrap_or(&[])
    }

    pub fn resource_deposits(&self, body_idx: usize) -> &[ResourceDepositSummary] {
        self.surface_map(body_idx)
            .map(|m| m.resources())
            .unwrap_or(&[])
    }

    pub fn hazard_zones(&self, body_idx: usize) -> &[HazardSummary] {
        self.surface_map(body_idx)
            .map(|m| m.hazards())
            .unwrap_or(&[])
    }

    pub fn buildings_on_body(
        &self,
        body_idx: usize,
    ) -> impl Iterator<Item = &OffworldBuilding> + '_ {
        self.surface_buildings
            .iter()
            .filter(move |b| b.body_idx == body_idx)
    }

    pub fn colonists_on_body(
        &self,
        body_idx: usize,
    ) -> impl Iterator<Item = &OffworldColonist> + '_ {
        self.surface_colonists
            .iter()
            .filter(move |c| c.body_idx == body_idx)
    }

    pub fn body_terraforming(&self, body_idx: usize) -> f32 {
        self.colonies
            .iter()
            .filter(|c| c.body_idx == body_idx)
            .map(|c| c.terraforming)
            .fold(0.0_f32, f32::max)
    }

    pub fn moon_terraforming(&self) -> f32 {
        self.body_terraforming(4)
    }

    pub fn mars_terraforming(&self) -> f32 {
        self.body_terraforming(5)
    }

    // ---------------------------------------------------------------------
    // Travel planning
    // ---------------------------------------------------------------------

    pub fn travel_plan(
        &self,
        solar: &SolarSystem,
        target_idx: usize,
        crew: usize,
    ) -> Option<TravelPlan> {
        let earth_idx = solar.earth_index;
        if target_idx == earth_idx {
            return None;
        }
        let body = solar.bodies.get(target_idx)?;
        if body.kind == BodyKind::Star || !body.can_host_colony() {
            return None;
        }
        let asteroid = body.kind == BodyKind::AsteroidBelt;
        let map = if asteroid {
            None
        } else {
            Some(self.surface_map(target_idx)?)
        };
        let site_idx = match &map {
            Some(m) => m.best_landing_site_index()?,
            None => 0,
        };
        let mean_hazard = map.as_ref().map(|m| m.summary.mean_hazard).unwrap_or(0.32);
        let target_class = map
            .as_ref()
            .map(|m| m.class)
            .unwrap_or(SurfaceClass::Rocky);
        let crew = crew.max(1);

        let local_moon = body.parent_id == Some(earth_idx);
        let mut local_leg_days = 0.0_f64;
        let (distance_au, transfer_days, transfer_dv) = if local_moon {
            (body.semi_major_au, 4.0, 3.2_f32)
        } else {
            let r1 = 1.0_f64;
            // Moons are reached through their parent planet first, then a
            // short local transfer inside the giant's system.
            let parent = body
                .parent_id
                .and_then(|pid| solar.bodies.get(pid))
                .filter(|p| p.parent_id == Some(0) && p.semi_major_au > 0.0);
            let r2 = parent.map(|p| p.semi_major_au).unwrap_or_else(|| {
                body.semi_major_au.max(0.05)
            });
            if let Some(p) = parent {
                if p.kind == BodyKind::GasGiant {
                    local_leg_days = (body.orbital_period_days * 0.22).clamp(1.0, 12.0);
                }
            }
            let distance = if parent.is_some() {
                PI * (r1 + r2) * 0.5 + body.semi_major_au
            } else {
                PI * (r1 + r2) * 0.5
            };
            (
                distance,
                hohmann_days(r1, r2),
                hohmann_delta_v(r1, r2),
            )
        };
        let phase_idx = body
            .parent_id
            .filter(|pid| *pid != 0 && *pid != earth_idx)
            .unwrap_or(target_idx);
        let phase = if local_moon {
            PhaseWindow::open()
        } else {
            phase_window(solar, phase_idx).unwrap_or_else(PhaseWindow::open)
        };
        let capture_dv = body.escape_velocity_kms() * 0.22;
        let local_dv = if local_leg_days > 0.0 {
            (body.escape_velocity_kms() * 0.35).clamp(0.4, 4.5)
        } else {
            0.0
        };
        let delta_v = (9.4 + transfer_dv + capture_dv + local_dv).clamp(10.0, 75.0);
        let duration_days = (transfer_days * (1.0 + phase.penalty as f64) * 1.08
            + 2.0
            + local_leg_days)
            .clamp(2.0, 9_000.0);

        let supply_units = (24.0
            + crew as f64 * 1.6
            + duration_days.sqrt() * (crew as f64).sqrt() * 1.9)
            .round() as f32;
        let equipment_units = (20.0 + body.gravity_g * 10.0 + mean_hazard * 40.0)
            .round()
            .max(24.0);
        let launch_mass_tons =
            7.0 + crew as f32 * 0.14 + supply_units / 35.0 + equipment_units / 30.0;
        let fuel_units = (launch_mass_tons * delta_v * 0.15).max(12.0).round();
        let risk = (0.02
            + (1.0 - body.habitability).clamp(0.0, 1.0) * 0.16
            + mean_hazard * 0.22
            + (duration_days as f32 / 2_500.0) * 0.05
            + (delta_v / 60.0) * 0.08)
            .clamp(0.02, 0.62);

        let mut tech_mask = Discovery::Rocketry as u16;
        let gas_giant_system = body.kind == BodyKind::GasGiant
            || body
                .parent_id
                .and_then(|pid| solar.bodies.get(pid))
                .map(|p| p.kind == BodyKind::GasGiant)
                .unwrap_or(false);
        if body.kind == BodyKind::AsteroidBelt {
            tech_mask |= (Discovery::Chemistry as u16) | (Discovery::Computing as u16);
        } else if gas_giant_system {
            tech_mask |= (Discovery::Chemistry as u16)
                | (Discovery::Computing as u16)
                | (Discovery::Electricity as u16);
        } else {
            match body.name {
                "Moon" => {}
                "Mercury" | "Mars" => tech_mask |= Discovery::Chemistry as u16,
                "Venus" => {
                    tech_mask |= (Discovery::Chemistry as u16) | (Discovery::Computing as u16)
                }
                _ => tech_mask |= Discovery::Chemistry as u16,
            }
        }

        Some(TravelPlan {
            origin_body: earth_idx,
            target_body: target_idx,
            target_name: body.name,
            target_class,
            distance_au,
            delta_v_kms: delta_v,
            duration_days,
            launch_mass_tons,
            fuel_units,
            supply_units,
            equipment_units,
            crew,
            risk,
            tech_mask,
            landing_site: site_idx,
            phase_angle_deg: phase.current_deg,
            required_phase_deg: phase.required_deg,
            window_open: phase.open,
            wait_days: if local_moon { 0.0 } else { phase.wait_days },
            phase_penalty: phase.penalty,
        })
    }

    pub fn assess_launch(
        &self,
        solar: &SolarSystem,
        tribe: &Tribe,
        target_idx: usize,
        crew: usize,
    ) -> LaunchAssessment {
        let plan = self.travel_plan(solar, target_idx, crew);
        let mut blockers = Vec::new();
        let mut missing_tech = Vec::new();

        if plan.is_none() {
            if target_idx == solar.earth_index {
                blockers.push("Earth is the origin, not a destination".to_string());
            } else if solar
                .bodies
                .get(target_idx)
                .map(|b| b.kind == BodyKind::Star)
                .unwrap_or(true)
            {
                blockers.push("the Sun has no landable surface".to_string());
            } else {
                blockers.push("no surveyed surface for this body".to_string());
            }
        }

        if !tribe.launch_ready() {
            let ctx = tribe.tech_context(1.0);
            if !tribe.tech.permits_launch(&ctx) {
                blockers.push(
                    "complete Rocketry, Aerospace and Launch Infrastructure research with a university and industry is required"
                        .to_string(),
                );
                missing_tech.push("Rocketry, Aerospace and Launch Infrastructure");
            }
            if tribe.operational_buildings(BuildingKind::Launchpad) == 0 {
                blockers.push("no operational launchpad (build one first)".to_string());
            }
        }

        let known = tribe.known_discoveries | tribe.archived_discoveries;
        if let Some(p) = &plan {
            for d in Discovery::ALL {
                let bit = d as u16;
                if p.tech_mask & bit == 0 {
                    continue;
                }
                // The institutional DAG is authoritative. A legacy discovery
                // bit can still act as a fallback for nodes without a TechId.
                let dag_ok = crate::sim::tech::TechId::from_legacy_bit(bit)
                    .map(|id| tribe.tech.is_complete(id))
                    .unwrap_or(false);
                if !dag_ok && known & bit == 0 {
                    missing_tech.push(d.name());
                }
            }
            if !missing_tech.is_empty() {
                blockers.push(format!(
                    "missing technology: {}",
                    missing_tech.join(", ")
                ));
            }
            if p.crew > tribe.member_count {
                blockers.push(format!(
                    "needs {} crew, tribe has {}",
                    p.crew, tribe.member_count
                ));
            }
            if tribe.goods_stock + 1e-3 < p.fuel_units {
                blockers.push(format!(
                    "needs {:.0} fuel/goods, only {:.0} available",
                    p.fuel_units, tribe.goods_stock
                ));
            }
            if tribe.food_stock + 1e-3 < p.supply_units {
                blockers.push(format!(
                    "needs {:.0} life-support supplies, only {:.0} available",
                    p.supply_units, tribe.food_stock
                ));
            }
            if tribe.materials_available() + 1e-3 < p.equipment_units {
                blockers.push(format!(
                    "needs {:.0} equipment/materials, only {:.0} available",
                    p.equipment_units,
                    tribe.materials_available()
                ));
            }
        }

        LaunchAssessment {
            can_launch: blockers.is_empty(),
            blockers,
            missing_tech,
            fuel_available: tribe.goods_stock,
            supplies_available: tribe.food_stock,
            equipment_available: tribe.materials_available(),
            plan,
        }
    }

    pub fn can_launch_to(
        &self,
        solar: &SolarSystem,
        tribe: &Tribe,
        target_idx: usize,
        crew: usize,
    ) -> bool {
        self.assess_launch(solar, tribe, target_idx, crew)
            .can_launch
    }

    /// Launch a real expedition. Consumes fuel (goods), life support (food) and
    /// equipment (materials) before the ship leaves Earth.
    pub fn launch_to(
        &mut self,
        solar: &SolarSystem,
        tribe: &mut Tribe,
        target_idx: usize,
        crew: usize,
        kind: MissionKind,
    ) -> Result<u64, LaunchError> {
        let assessment = self.assess_launch(solar, tribe, target_idx, crew);
        let plan = match assessment.plan {
            Some(p) => p,
            None => {
                return Err(LaunchError {
                    message: assessment.blockers.join("; "),
                })
            }
        };
        if !assessment.can_launch {
            return Err(LaunchError {
                message: assessment.blockers.join("; "),
            });
        }
        let body = match solar.bodies.get(target_idx) {
            Some(b) => b,
            None => {
                return Err(LaunchError {
                    message: "invalid target body".to_string(),
                })
            }
        };

        tribe.goods_stock = (tribe.goods_stock - plan.fuel_units).max(0.0);
        tribe.food_stock = (tribe.food_stock - plan.supply_units).max(0.0);
        tribe.materials = (tribe.materials - plan.equipment_units).max(0.0);

        let sid = self.next_ship_id;
        self.next_ship_id += 1;
        self.total_launches += 1;

        let (lx, ly) = tribe
            .buildings
            .iter()
            .find(|b| b.kind == BuildingKind::Launchpad)
            .map(|b| (b.x, b.y))
            .unwrap_or((tribe.center_x, tribe.center_y));

        self.active_liftoffs.push(EarthLiftoff {
            x: lx,
            y: ly,
            altitude: 0.0,
            target_name: body.name,
            color: tribe.color,
        });
        self.ships_in_transit.push(SpaceShip {
            id: sid,
            name: format!("{}-{}", tribe.name, sid),
            origin_tribe: tribe.name.clone(),
            color: tribe.color,
            kind,
            target_body_idx: target_idx,
            start_pos: solar.earth_pos(),
            pos: solar.earth_pos(),
            vel_dir: DVec2::X,
            progress: 0.0,
            duration_days: plan.duration_days,
            colonists: plan.crew,
            cargo_supplies: plan.supply_units,
            cargo_equipment: plan.equipment_units,
            knowledge: tribe.known_discoveries,
            risk: plan.risk,
            landing_site: plan.landing_site,
        });

        let year = self.current_year;
        self.push_log(
            year,
            format!(
                "ðŸš€ {} launched '{}' toward {} ({:.0} d, {:.0} t, risk {:.0}%)",
                tribe.name,
                kind.name(),
                body.name,
                plan.duration_days,
                plan.launch_mass_tons,
                plan.risk * 100.0
            ),
        );
        Ok(sid)
    }

    pub fn launch_supply_run(
        &mut self,
        solar: &SolarSystem,
        tribe: &mut Tribe,
        colony_id: u32,
        crew: usize,
    ) -> Result<u64, LaunchError> {
        let target = self
            .colonies
            .iter()
            .find(|c| c.id == colony_id && c.founder_tribe == tribe.name)
            .map(|c| c.body_idx)
            .ok_or_else(|| LaunchError {
                message: "no matching colony to resupply".to_string(),
            })?;
        self.launch_to(
            solar,
            tribe,
            target,
            crew.max(2),
            MissionKind::SupplyRun,
        )
    }

    pub fn colony_supply_days(&self, colony_id: u32) -> Option<f32> {
        self.colonies
            .iter()
            .find(|c| c.id == colony_id)
            .map(|c| c.supply_days_left())
    }

    /// Player order: close an active colony and leave the site abandoned.
    /// The remaining stock stays on site, so a later supply run can reopen it
    /// under the same rules as a colony lost to supply failure.
    pub fn abandon_colony(&mut self, colony_id: u32, year: f64) -> bool {
        let (name, body_name) = {
            let Some(colony) = self.colonies.iter_mut().find(|c| c.id == colony_id) else {
                return false;
            };
            if !colony.status.is_active() {
                return false;
            }
            let name = colony.name.clone();
            let body_name = self
                .body_templates
                .get(colony.body_idx)
                .map(|b| b.name)
                .unwrap_or("Unknown");
            colony.status = ColonyStatus::Abandoned;
            colony.population = 0.0;
            colony.industry = 0.0;
            (name, body_name)
        };
        self.push_log(
            year,
            format!(
                "Colony '{}' on {} was abandoned by order",
                name, body_name
            ),
        );
        true
    }

    // ---------------------------------------------------------------------
    // Simulation
    // ---------------------------------------------------------------------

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
        self.current_year = year;

        for lo in &mut self.active_liftoffs {
            lo.altitude += dt_days * 12.0;
        }
        self.active_liftoffs.retain(|lo| lo.altitude < 90.0);

        if self.automated_launches {
            self.launch_cooldown_days -= dt_days;
            if self.launch_cooldown_days <= 0.0 {
                self.try_auto_launch(solar, civ, conflict, year);
            }
        }

        self.advance_transit(solar, dt_days, year);
        self.update_colonies(solar, dt_days, year);
        self.export_mining_output(civ, dt_days);
        self.animate_surface_colonists(dt_days);
    }

    fn try_auto_launch(
        &mut self,
        solar: &SolarSystem,
        civ: &mut CivilizationSystem,
        conflict: &ConflictSystem,
        year: f64,
    ) {
        if self.ships_in_transit.len() >= 12 {
            self.launch_cooldown_days = 15.0;
            return;
        }

        // 1. Keep existing colonies alive before founding new ones.
        let mut resupply: Option<(usize, u32)> = None;
        for c in &self.colonies {
            if c.supplies > MIN_COLONY_SUPPLIES * 1.5 {
                continue;
            }
            if self.ships_in_transit.iter().any(|s| {
                s.target_body_idx == c.body_idx
                    && s.origin_tribe == c.founder_tribe
                    && s.kind.is_supply_run()
            }) {
                continue;
            }
            let Some(ti) = civ.tribes.iter().position(|t| t.name == c.founder_tribe) else {
                continue;
            };
            let assessment = self.assess_launch(solar, &civ.tribes[ti], c.body_idx, 2);
            if assessment.can_launch {
                resupply = Some((ti, c.id));
                break;
            }
        }
        if let Some((ti, colony_id)) = resupply {
            if self
                .launch_supply_run(solar, &mut civ.tribes[ti], colony_id, 2)
                .is_ok()
            {
                self.launch_cooldown_days = 55.0;
                return;
            }
        }

        // 2. Survey and settle new bodies, closest/most accessible first.
        let mut order: Vec<usize> = (0..solar.bodies.len())
            .filter(|&i| {
                i != solar.earth_index
                    && self.body_has_surface(i)
                    && !self.colonies.iter().any(|c| c.body_idx == i)
            })
            .collect();
        order.sort_by(|&a, &b| {
            let ha = solar.bodies[a].semi_major_au;
            let hb = solar.bodies[b].semi_major_au;
            ha.partial_cmp(&hb).unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut candidate: Option<(usize, usize, usize)> = None;
        'bodies: for target in order {
            for ti in 0..civ.tribes.len() {
                let tribe = &civ.tribes[ti];
                // Rockets need the full technology DAG, operational launch
                // infrastructure, civilization prerequisites and a world
                // politics clearance. No era label or discovery bit suffices.
                if !tribe.launch_ready() || !conflict.space_launch_allowed(tribe.id) {
                    continue;
                }
                let crew = (tribe.member_count / 5).clamp(6, 24).min(tribe.member_count);
                if crew < 4 {
                    continue;
                }
                let assessment = self.assess_launch(solar, tribe, target, crew);
                if assessment.can_launch {
                    candidate = Some((ti, target, crew));
                    break 'bodies;
                }
            }
        }
        let Some((ti, target, crew)) = candidate else {
            self.launch_cooldown_days = 18.0;
            return;
        };
        let kind = MissionKind::for_body(&solar.bodies[target]);
        if self
            .launch_to(solar, &mut civ.tribes[ti], target, crew, kind)
            .is_ok()
        {
            self.launch_cooldown_days = 65.0;
            self.push_log(
                year,
                format!(
                    "ðŸ“¡ {} selected {} for the next expedition",
                    civ.tribes[ti].name, solar.bodies[target].name
                ),
            );
        } else {
            self.launch_cooldown_days = 20.0;
        }
    }

    fn advance_transit(&mut self, solar: &mut SolarSystem, dt_days: f32, year: f64) {
        let mut arrived = Vec::new();
        for (idx, ship) in self.ships_in_transit.iter_mut().enumerate() {
            ship.progress += (dt_days as f64) / ship.duration_days.max(0.1);
            let t = ship.progress.clamp(0.0, 1.0);
            let target_pos = solar
                .bodies
                .get(ship.target_body_idx)
                .map(|b| b.pos)
                .unwrap_or(ship.start_pos);
            let chord = target_pos - ship.start_pos;
            let perp = DVec2::new(-chord.y, chord.x) * 0.28;
            let curve_offset = perp * (PI * t).sin();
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
            self.resolve_arrival(solar, ship, year);
        }
    }

    fn resolve_arrival(&mut self, solar: &mut SolarSystem, ship: SpaceShip, year: f64) {
        let b_idx = ship.target_body_idx;
        let body_name = solar
            .bodies
            .get(b_idx)
            .map(|b| b.name)
            .unwrap_or("Unknown");
        let body = solar.bodies.get(b_idx);
        let colony_kind = body.map(ColonyKind::for_body).unwrap_or(ColonyKind::Surface);
        let body_habit = body.map(|b| b.habitability).unwrap_or(0.0);

        let (site_x, site_y, site_name, site_type_name, resource_access, site_hazard) =
            if colony_kind == ColonyKind::MiningOutpost {
                // The belt has no single surface map; anchor the outpost to a
                // representative large body and use its true ore richness.
                (
                    PLANETARY_W as f32 * 0.5,
                    PLANETARY_H as f32 * 0.5,
                    "Belt Anchorage".to_string(),
                    "Mining Rig",
                    0.88_f32,
                    0.35_f32,
                )
            } else {
                let Some(map) = self.surface_map(b_idx) else {
                    self.push_log(
                        year,
                        format!("{} has no landable surface; ship lost", body_name),
                    );
                    return;
                };
                let site_idx = ship.landing_site.min(map.landing_sites.len().saturating_sub(1));
                let Some(site) = map.landing_sites.get(site_idx).cloned() else {
                    self.push_log(
                        year,
                        format!("no surveyed landing site on {}; ship lost", body_name),
                    );
                    return;
                };
                let richness = map
                    .resource_richness
                    .get(site.y * PLANETARY_W + site.x)
                    .copied()
                    .unwrap_or(0.25);
                (
                    site.x as f32,
                    site.y as f32,
                    site.name,
                    site.site_type.name(),
                    richness,
                    site.hazard,
                )
            };

        let rough = self.rng.gen::<f32>() < ship.risk;
        let supply_factor = if rough {
            0.78 + self.rng.gen::<f32>() * 0.12
        } else {
            1.0
        };
        let equipment_factor = if rough { 0.85 } else { 1.0 };
        let delivered_supplies = ship.cargo_supplies * supply_factor;
        let delivered_equipment = ship.cargo_equipment * equipment_factor;

        if ship.kind.is_supply_run() {
            let message = if let Some(col) = self
                .colonies
                .iter_mut()
                .find(|c| c.body_idx == b_idx && c.founder_tribe == ship.origin_tribe)
            {
                col.supplies = (col.supplies + delivered_supplies).min(4_000.0);
                col.equipment = (col.equipment + delivered_equipment * 0.5).min(2_000.0);
                col.last_resupply_year = year;
                if col.status == ColonyStatus::Starving {
                    col.status = ColonyStatus::Outpost;
                }
                if col.status == ColonyStatus::Abandoned && col.population < 0.5 {
                    // An abandoned site can be reopened if a supply run arrives
                    // with a small caretaker crew and equipment.
                    col.population = ship.colonists.max(2) as f64;
                    col.status = ColonyStatus::Outpost;
                }
                format!(
                    "Supply run '{}' delivered {:.0} supplies to {} on {}",
                    ship.name, delivered_supplies, col.name, body_name
                )
            } else {
                format!(
                    "Supply run '{}' found no colony on {}",
                    ship.name, body_name
                )
            };
            self.push_log(year, message);
            return;
        }

        let mut expanded: Option<(String, f32, f32)> = None;
        if let Some(col) = self
            .colonies
            .iter_mut()
            .find(|c| c.body_idx == b_idx && c.founder_tribe == ship.origin_tribe)
        {
            col.population += ship.colonists as f64;
            col.domes += 1;
            col.supplies = (col.supplies + delivered_supplies).min(4_000.0);
            col.equipment = (col.equipment + delivered_equipment).min(2_000.0);
            col.last_resupply_year = year;
            if col.status == ColonyStatus::Starving {
                col.status = ColonyStatus::Outpost;
            }
            expanded = Some((col.name.clone(), col.surface_x, col.surface_y));
        }
        if let Some((col_name, sx, sy)) = expanded {
            if self.surface_buildings.len() < 1_200 {
                let ang = self.rng.gen_range(0.0..std::f32::consts::TAU);
                let dist = self.rng.gen_range(8.0..26.0);
                let bx = (sx + ang.cos() * dist).rem_euclid(PLANETARY_W as f32);
                let by = (sy + ang.sin() * dist).clamp(12.0, (PLANETARY_H - 12) as f32);
                self.surface_buildings.push(OffworldBuilding {
                    body_idx: b_idx,
                    kind: if self.rng.gen_bool(0.25) {
                        OffworldBldKind::ResearchLab
                    } else {
                        OffworldBldKind::Biodome
                    },
                    x: bx,
                    y: by,
                    color: ship.color,
                });
            }
            self.spawn_surface_colonists(b_idx, sx, sy, ship.color, 6);
            self.push_log(
                year,
                format!(
                    "'{}' expanded {} on {} (+{:.0} supplies)",
                    ship.name, col_name, body_name, delivered_supplies
                ),
            );
            return;
        }

        if delivered_supplies < MIN_COLONY_SUPPLIES || delivered_equipment < MIN_COLONY_EQUIPMENT {
            self.push_log(
                year,
                format!(
                    "Expedition '{}' reached {} but could not found a colony: {:.0}/{:.0} supplies, {:.0}/{:.0} equipment",
                    ship.name,
                    body_name,
                    delivered_supplies,
                    MIN_COLONY_SUPPLIES,
                    delivered_equipment,
                    MIN_COLONY_EQUIPMENT
                ),
            );
            return;
        }

        let cid = self.next_colony_id;
        self.next_colony_id += 1;
        let cname = format!("New {} #{}", ship.origin_tribe, cid);
        let knowledge = (ship.knowledge.count_ones() as f32
            / Discovery::ALL.len() as f32)
            .clamp(0.0, 1.0);
        let industry = (delivered_equipment / 120.0).clamp(0.05, 0.80);
        let mining_yield = if colony_kind.is_mining() {
            0.55 + resource_access * 1.15
        } else {
            0.0
        };
        let mut colony = SpaceColony {
            id: cid,
            name: cname.clone(),
            founder_tribe: ship.origin_tribe.clone(),
            culture: CultureStyle::Highland,
            color: ship.color,
            body_idx: b_idx,
            founded_year: year,
            surface_x: site_x,
            surface_y: site_y,
            population: ship.colonists as f64,
            domes: 1,
            terraforming: 0.0,
            science_output: ship.colonists as f32 * 0.12 + 1.2,
            supplies: delivered_supplies,
            equipment: delivered_equipment,
            industry,
            knowledge,
            status: ColonyStatus::Outpost,
            last_resupply_year: year,
            resource_access,
            hazard_risk: site_hazard,
            kind: colony_kind,
            mining_yield,
            mined_units: 0.0,
        };
        colony.industry = (colony.equipment / 100.0).clamp(0.05, 1.0);

        self.surface_buildings.push(OffworldBuilding {
            body_idx: b_idx,
            kind: OffworldBldKind::LandingPad,
            x: site_x,
            y: site_y,
            color: ship.color,
        });
        self.surface_buildings.push(OffworldBuilding {
            body_idx: b_idx,
            kind: OffworldBldKind::Biodome,
            x: site_x + 8.0,
            y: site_y - 4.0,
            color: ship.color,
        });
        if body_habit < 0.25 && colony_kind == ColonyKind::Surface {
            self.surface_buildings.push(OffworldBuilding {
                body_idx: b_idx,
                kind: OffworldBldKind::TerraTower,
                x: site_x - 8.0,
                y: site_y + 5.0,
                color: ship.color,
            });
        }
        self.spawn_surface_colonists(
            b_idx,
            site_x,
            site_y,
            ship.color,
            ship.colonists.min(14),
        );

        self.colonies.push(colony);
        self.active_surface_body = if colony_kind == ColonyKind::MiningOutpost {
            self.active_surface_body
        } else {
            b_idx
        };
        self.push_log(
            year,
            format!(
                "{} '{}' established on {} at {} ({}) with {:.0} supplies, risk {:.0}%",
                colony_kind.name(),
                cname,
                body_name,
                site_name,
                site_type_name,
                delivered_supplies,
                ship.risk * 100.0
            ),
        );
    }
    fn update_colonies(&mut self, solar: &mut SolarSystem, dt_days: f32, year: f64) {
        let mut logs = Vec::new();
        let dt = dt_days as f64;
        for col in &mut self.colonies {
            if col.status == ColonyStatus::Abandoned || col.population <= 0.0 {
                col.population = 0.0;
                col.status = ColonyStatus::Abandoned;
                col.industry = 0.0;
                col.science_output = 0.0;
                continue;
            }

            if col.kind.is_mining() && col.supplies > 0.0 {
                let rate = col.mining_yield as f64
                    * (0.45 + col.industry as f64 * 0.75)
                    * (0.35 + col.knowledge as f64 * 0.65);
                col.mined_units += (rate * dt).max(0.0);
            }

            let consumption = col.consumption_per_day() as f64;
            let local_production = if col.supplies > 0.0 {
                (col.industry as f64
                    * (0.30 + col.resource_access as f64 * 0.70)
                    * (0.35 + col.knowledge as f64 * 0.65)
                    * 1.8)
                    .max(0.0)
            } else {
                0.0
            };
            let net = local_production - consumption;
            col.supplies = ((col.supplies as f64 + net * dt).max(0.0)) as f32;

            let was_starving = col.status == ColonyStatus::Starving;
            if col.supplies <= 0.0 {
                col.supplies = 0.0;
                col.status = ColonyStatus::Starving;
                let decline =
                    col.population * 0.006 * (1.1 + col.hazard_risk as f64 * 0.5);
                col.population = (col.population - decline * dt).max(0.0);
                if !was_starving {
                    logs.push(format!(
                        "âš  {} on {} is out of supplies and losing population",
                        col.name,
                        solar
                            .bodies
                            .get(col.body_idx)
                            .map(|b| b.name)
                            .unwrap_or("Unknown")
                    ));
                }
                if col.population < 0.5 {
                    col.population = 0.0;
                    col.status = ColonyStatus::Abandoned;
                    col.industry = 0.0;
                    logs.push(format!(
                        "ðŸ’€ Colony '{}' on {} was abandoned after supply failure",
                        col.name,
                        solar
                            .bodies
                            .get(col.body_idx)
                            .map(|b| b.name)
                            .unwrap_or("Unknown")
                    ));
                }
            } else {
                let cap = col.population_cap().max(1.0);
                if col.population < cap {
                    let growth = col.population
                        * 0.0016
                        * (0.40 + col.knowledge as f64 * 0.60)
                        * (1.0 - col.population / cap).max(0.0);
                    col.population = (col.population + growth * dt).min(cap);
                }
                if col.status == ColonyStatus::Starving {
                    col.status = ColonyStatus::Outpost;
                    logs.push(format!(
                        "âœ… {} on {} has recovered supplies",
                        col.name,
                        solar
                            .bodies
                            .get(col.body_idx)
                            .map(|b| b.name)
                            .unwrap_or("Unknown")
                    ));
                } else if col.population >= cap * 0.92 {
                    col.status = ColonyStatus::Stable;
                } else if col.domes > 1 {
                    col.status = ColonyStatus::Growing;
                } else {
                    col.status = ColonyStatus::Outpost;
                }

                if col.population > col.domes as f64 * 45.0
                    && col.domes < 12
                    && col.supplies > MIN_COLONY_SUPPLIES
                    && col.equipment > 20.0
                {
                    col.domes += 1;
                    col.supplies = (col.supplies - 6.0).max(0.0);
                    col.equipment -= 8.0;
                    logs.push(format!(
                        "ðŸ— {} on {} expanded to {} biodomes",
                        col.name,
                        solar
                            .bodies
                            .get(col.body_idx)
                            .map(|b| b.name)
                            .unwrap_or("Unknown"),
                        col.domes
                    ));
                }
            }

            col.equipment = (col.equipment - 0.0015 * col.hazard_risk * dt_days).max(0.0);
            col.industry = (col.equipment / 100.0).clamp(0.02, 1.0);
            if col.population <= 0.0 {
                col.industry = 0.0;
            }
            col.science_output = (col.population as f32) * 0.12 + (col.domes as f32) * 1.2;
            col.knowledge =
                (col.knowledge + col.science_output * 0.00001 * dt_days).clamp(0.0, 1.0);

            if let Some(body) = solar.bodies.get_mut(col.body_idx) {
                if body.kind != BodyKind::GasGiant
                    && col.knowledge > 0.35
                    && col.industry > 0.20
                    && col.supplies > MIN_COLONY_SUPPLIES
                    && col.terraforming < 1.0
                {
                    col.terraforming = (col.terraforming
                        + 0.00002 * dt_days * col.domes as f32 * col.industry)
                        .min(1.0);
                    body.habitability = (body.habitability + 0.00002 * dt_days * col.industry)
                        .min(0.95);
                    if body.name == "Mars" && body.mean_temp_c < 14.0 {
                        body.mean_temp_c =
                            (body.mean_temp_c + 0.0005 * dt_days * col.industry).min(14.0);
                    }
                }
            }
        }
        for msg in logs {
            self.push_log(year, msg);
        }
    }

    /// Belt mining outposts ship ore home. The owner tribe receives it as
    /// industrial materials and fuel/goods, which keeps the outpost tied into
    /// the real economy instead of producing abstract points.
    fn export_mining_output(&mut self, civ: &mut CivilizationSystem, dt_days: f32) {
        if dt_days <= 0.0 {
            return;
        }
        let mut payouts: Vec<(String, f32)> = Vec::new();
        for col in &self.colonies {
            if !col.kind.is_mining() || !col.status.is_active() || col.population <= 0.0 {
                continue;
            }
            if col.supplies <= 0.0 {
                continue;
            }
            let rate = col.mining_yield
                * (0.45 + col.industry * 0.75)
                * (0.35 + col.knowledge * 0.65);
            if rate > 0.0 {
                payouts.push((col.founder_tribe.clone(), rate * dt_days));
            }
        }
        for (tribe_name, units) in payouts {
            if let Some(tribe) = civ.tribes.iter_mut().find(|t| t.name == tribe_name) {
                tribe.materials = (tribe.materials + units * 0.6).min(1_000_000.0);
                tribe.goods_stock = (tribe.goods_stock + units * 0.4).min(1_000_000.0);
            }
        }
    }

    fn animate_surface_colonists(&mut self, dt_days: f32) {
        let step_dt = dt_days.min(0.5);
        for c in &mut self.surface_colonists {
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
            c.x = (c.x + c.vx * 3.8 * step_dt).rem_euclid(PLANETARY_W as f32);
            c.y = (c.y + c.vy * 3.8 * step_dt).clamp(8.0, (PLANETARY_H - 9) as f32);
            c.walk_phase = (c.walk_phase + 5.0 * step_dt).rem_euclid(std::f32::consts::TAU);
        }
    }

    fn spawn_surface_colonists(
        &mut self,
        body_idx: usize,
        sx: f32,
        sy: f32,
        color: [u8; 3],
        count: usize,
    ) {
        if self.surface_colonists.len() >= 600 {
            return;
        }
        for _ in 0..count {
            let cid = self.next_colonist_id;
            self.next_colonist_id += 1;
            let ang = self.rng.gen_range(0.0..std::f32::consts::TAU);
            let px = (sx + self.rng.gen_range(-6.0..6.0)).rem_euclid(PLANETARY_W as f32);
            let py = (sy + self.rng.gen_range(-6.0..6.0))
                .clamp(10.0, (PLANETARY_H - 10) as f32);
            self.surface_colonists.push(OffworldColonist {
                body_idx,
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
                format!("â˜¢ {} supply ships lost in the nuclear catastrophe", lost),
            );
        } else {
            self.push_log(
                year,
                format!("â˜¢ {} space program thrown into crisis", tribe_name),
            );
        }
        lost
    }

    pub fn total_space_population(&self) -> usize {
        self.colonies
            .iter()
            .filter(|c| c.status.is_active())
            .map(|c| c.population.round() as usize)
            .sum()
    }
}

#[derive(Clone, Copy, Debug)]
struct PhaseWindow {
    current_deg: f32,
    required_deg: f32,
    open: bool,
    wait_days: f64,
    penalty: f32,
}

impl PhaseWindow {
    fn open() -> Self {
        Self {
            current_deg: 0.0,
            required_deg: 0.0,
            open: true,
            wait_days: 0.0,
            penalty: 0.0,
        }
    }
}

const WINDOW_TOLERANCE_RAD: f64 = 0.35;

fn wrap_signed(angle: f64) -> f64 {
    let mut a = angle.rem_euclid(TAU);
    if a > PI {
        a -= TAU;
    }
    a
}

/// Compare the current Earth-target geometry with the phase angle a Hohmann
/// departure needs. The target moves `n2 * t_transfer` during the transfer, so
/// a good window occurs when the target leads/lags by `PI - n2 * t`.
fn phase_window(solar: &SolarSystem, target_idx: usize) -> Option<PhaseWindow> {
    let earth = solar.bodies.get(solar.earth_index)?;
    let target = solar.bodies.get(target_idx)?;
    if earth.orbital_period_days <= 0.0 || target.orbital_period_days <= 0.0 {
        return None;
    }
    let earth_lon = earth.pos.y.atan2(earth.pos.x);
    let target_lon = target.pos.y.atan2(target.pos.x);
    let current = (target_lon - earth_lon).rem_euclid(TAU);

    let r2 = target.semi_major_au.max(0.05);
    let transfer = hohmann_days(1.0, r2);
    let n2 = TAU / target.orbital_period_days;
    let required = (PI - n2 * transfer).rem_euclid(TAU);
    let error = wrap_signed(current - required);
    let open = error.abs() <= WINDOW_TOLERANCE_RAD;

    let n1 = TAU / earth.orbital_period_days;
    let relative = (n2 - n1).abs();
    let synodic = if relative > 1e-12 {
        TAU / relative
    } else {
        0.0
    };
    let wait_days = if open || relative <= 1e-12 {
        0.0
    } else {
        let forward = (required - current).rem_euclid(TAU);
        let forward = if forward < 1e-9 { synodic } else { forward };
        (forward / relative).clamp(0.0, synodic.max(1.0))
    };

    Some(PhaseWindow {
        current_deg: current.to_degrees() as f32,
        required_deg: required.to_degrees() as f32,
        open,
        wait_days,
        penalty: (0.045 * (1.0 - error.cos())) as f32,
    })
}

fn hohmann_days(r1: f64, r2: f64) -> f64 {
    let mu = 4.0 * PI * PI; // AU^3 / year^2 for the Sun
    let a = (r1 + r2) * 0.5;
    let years = PI * (a.powi(3) / mu).sqrt();
    (years * 365.25).clamp(1.0, 9_000.0)
}

fn hohmann_delta_v(r1: f64, r2: f64) -> f32 {
    let mu = 4.0 * PI * PI;
    let v1 = (mu / r1).sqrt();
    let v2 = (mu / r2).sqrt();
    let vt1 = v1 * (2.0 * r2 / (r1 + r2)).sqrt();
    let vt2 = v2 * (2.0 * r1 / (r1 + r2)).sqrt();
    let dv_au_year = (vt1 - v1).abs() + (vt2 - v2).abs();
    (dv_au_year * 4.740_47) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::civilization::{
        Building, GovType, Orientation, TechEra, TileRect, TribePolicy,
    };
    use crate::sim::conflict::ConflictSystem;
    use crate::sim::social::TribeLanguage;
    use crate::sim::tech::TechState;
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use std::time::{Duration, Instant};

    fn test_tribe() -> Tribe {
        let mut rng = StdRng::seed_from_u64(0x7E57);
        Tribe {
            id: 7,
            name: "Auria".to_string(),
            culture: CultureStyle::Timberland,
            color: [80, 160, 240],
            center_x: 640.0,
            center_y: 320.0,
            territory_radius: 40.0,
            founded_year: 0.0,
            member_count: 40,
            gov_type: GovType::TribalCouncil,
            policy: TribePolicy::FocusIndustryAndSpace,
            leader_id: Some(1),
            approval: 0.8,
            tax_rate: 0.5,
            election_timer_days: 60.0,
            last_election: None,
            food_stock: 5_000.0,
            wood_stock: 200.0,
            ore_stock: 500.0,
            goods_stock: 5_000.0,
            materials: 5_000.0,
            known_discoveries: (1_u16 << 14) - 1,
            archived_discoveries: 0,
            tech: {
                let mut tech = TechState::new();
                tech.complete_all_for_scripted_scenario();
                tech
            },
            era: TechEra::Aerospace,
            tools_crafted: 0,
            buildings: vec![
                Building::completed(
                    9001,
                    BuildingKind::Launchpad,
                    TileRect::new(650, 310, 3, 3),
                    Orientation::South,
                ),
                Building::completed(
                    9002,
                    BuildingKind::Lab,
                    TileRect::new(620, 310, 2, 2),
                    Orientation::South,
                ),
                Building::completed(
                    9003,
                    BuildingKind::Workshop,
                    TileRect::new(630, 310, 2, 2),
                    Orientation::South,
                ),
                Building::completed(
                    9004,
                    BuildingKind::Workshop,
                    TileRect::new(640, 310, 2, 2),
                    Orientation::South,
                ),
            ],
            farms: 2,
            clinics: 1,
            schools: 2,
            workshops: 2,
            labs: 2,
            markets: 1,
            has_launchpad: true,
            language: TribeLanguage::new(&mut rng),
        }
    }

    fn setup() -> (SolarSystem, SpaceProgram) {
        let solar = SolarSystem::new(0x51A7_2026);
        let mut space = SpaceProgram::new(0x51A7_2026, &solar);
        space.automated_launches = false;
        (solar, space)
    }

    #[test]
    fn surface_api_switches_bodies_and_exposes_resource_tiles() {
        let (_solar, mut space) = setup();
        assert!(space.set_active_surface(5));
        assert_eq!(space.active_surface_body, 5);
        let info = space
            .inspect_surface_tile(5, 10, 10)
            .expect("Mars tile info");
        assert_eq!(info.body_idx, 5);
        assert!(!space.resource_deposits(5).is_empty());
        assert!(!space.landing_sites(5).is_empty());
        assert!(space.body_surface_summary(5).is_some());
        assert!(!space.set_active_surface(0), "Sun has no surface map");
    }

    #[test]
    fn launch_prerequisites_cover_tech_pad_fuel_supplies_and_equipment() {
        let (solar, space) = setup();
        let mut tribe = test_tribe();
        let target = 4; // Moon

        let ok = space.assess_launch(&solar, &tribe, target, 12);
        assert!(ok.can_launch, "blockers: {:?}", ok.blockers);
        let plan = ok.plan.expect("plan");
        assert!(plan.fuel_units > 0.0);
        assert!(plan.supply_units > 0.0);
        assert!(plan.equipment_units > 0.0);
        assert!(plan.duration_days > 0.0);

        let saved_buildings = tribe.buildings.clone();
        tribe.has_launchpad = false;
        tribe
            .buildings
            .retain(|b| b.kind != BuildingKind::Launchpad);
        let no_pad = space.assess_launch(&solar, &tribe, target, 12);
        assert!(!no_pad.can_launch);
        assert!(no_pad.blockers.iter().any(|b| b.contains("launchpad")));
        tribe.has_launchpad = true;
        tribe.buildings = saved_buildings;

        let full_tech = tribe.tech.clone();
        tribe.tech = TechState::new();
        tribe.era = TechEra::Computing;
        tribe.known_discoveries = (1_u16 << 13) - 1;
        let no_tech = space.assess_launch(&solar, &tribe, target, 12);
        assert!(!no_tech.can_launch);
        assert!(!no_tech.missing_tech.is_empty());

        tribe.tech = full_tech;
        tribe.era = TechEra::Aerospace;
        tribe.known_discoveries = (1_u16 << 14) - 1;
        tribe.goods_stock = 0.0;
        let no_fuel = space.assess_launch(&solar, &tribe, target, 12);
        assert!(!no_fuel.can_launch);
        assert!(no_fuel.blockers.iter().any(|b| b.contains("fuel")));

        tribe.goods_stock = 5_000.0;
        tribe.food_stock = 0.0;
        let no_supplies = space.assess_launch(&solar, &tribe, target, 12);
        assert!(!no_supplies.can_launch);
        assert!(no_supplies.blockers.iter().any(|b| b.contains("supplies")));

        tribe.food_stock = 5_000.0;
        tribe.materials = 0.0;
        let no_equipment = space.assess_launch(&solar, &tribe, target, 12);
        assert!(!no_equipment.can_launch);
        assert!(no_equipment.blockers.iter().any(|b| b.contains("equipment")));
    }

    #[test]
    fn travel_times_and_costs_are_body_specific() {
        let (solar, space) = setup();
        let moon = space.travel_plan(&solar, 4, 12).expect("moon plan");
        let mars = space.travel_plan(&solar, 5, 12).expect("mars plan");
        let jupiter = space.travel_plan(&solar, 6, 12).expect("jupiter plan");
        let saturn = space.travel_plan(&solar, 7, 12).expect("saturn plan");

        assert!(moon.duration_days < 15.0);
        assert!(mars.duration_days > 200.0 && mars.duration_days < 350.0);
        assert!(jupiter.duration_days > 850.0 && jupiter.duration_days < 1_200.0);
        assert!(saturn.duration_days > 1_900.0 && saturn.duration_days < 2_500.0);
        assert!(moon.fuel_units < mars.fuel_units);
        assert!(mars.supply_units < jupiter.supply_units);
        assert!(moon.risk > 0.0 && moon.risk < 1.0);
        assert!(space.travel_plan(&solar, 0, 12).is_none());
        assert!(space.travel_plan(&solar, solar.earth_index, 12).is_none());
    }

    #[test]
    fn launch_consumes_resources_and_arrival_founds_a_real_colony() {
        let (mut solar, mut space) = setup();
        let mut tribe = test_tribe();
        let before_fuel = tribe.goods_stock;
        let before_food = tribe.food_stock;
        let before_materials = tribe.materials;

        let ship_id = space
            .launch_to(&solar, &mut tribe, 4, 12, MissionKind::MoonOutpost)
            .expect("launch");
        assert!(tribe.goods_stock < before_fuel);
        assert!(tribe.food_stock < before_food);
        assert!(tribe.materials < before_materials);
        assert!(space.ships_in_transit.iter().any(|s| s.id == ship_id));

        // Make the test independent of the rough-landing roll while still
        // exercising the real arrival path.
        for s in &mut space.ships_in_transit {
            s.cargo_supplies = 180.0;
            s.cargo_equipment = 90.0;
        }
        space.step(&mut solar, &mut civ_with(&tribe), &ConflictSystem::new(1), 20.0, 0.05);
        assert_eq!(space.colonies.len(), 1);
        let colony = &space.colonies[0];
        assert_eq!(colony.body_idx, 4);
        assert!(colony.supplies >= MIN_COLONY_SUPPLIES);
        assert!(colony.equipment >= MIN_COLONY_EQUIPMENT);
        assert!(
            colony.terraforming < 0.01,
            "a new colony must not receive instant terraforming"
        );
        assert!(colony.status != ColonyStatus::Abandoned);
        assert!(space.buildings_on_body(4).next().is_some());
        assert!(space.colonists_on_body(4).next().is_some());
        assert!(space.surface_map(4).is_some());
    }

    #[test]
    fn player_can_abandon_a_colony_and_the_site_keeps_its_stock() {
        let (mut solar, mut space) = setup();
        let mut tribe = test_tribe();
        space
            .launch_to(&solar, &mut tribe, 4, 12, MissionKind::MoonOutpost)
            .expect("launch");
        for s in &mut space.ships_in_transit {
            s.cargo_supplies = 180.0;
            s.cargo_equipment = 90.0;
            s.risk = 0.0;
        }
        space.step(&mut solar, &mut civ_with(&tribe), &ConflictSystem::new(1), 20.0, 0.05);
        assert_eq!(space.colonies.len(), 1);
        let id = space.colonies[0].id;
        let stock_before = space.colonies[0].supplies;
        assert!(space.abandon_colony(id, 12.5));
        let colony = &space.colonies[0];
        assert_eq!(colony.status, ColonyStatus::Abandoned);
        assert_eq!(colony.population, 0.0);
        assert_eq!(colony.supplies, stock_before);
        assert!(space
            .space_log
            .iter()
            .any(|line| line.contains("abandoned by order")));
        assert!(!space.abandon_colony(id, 13.0));
    }

    #[test]
    fn arrival_without_enough_supplies_does_not_create_a_magic_colony() {
        let (mut solar, mut space) = setup();
        let mut tribe = test_tribe();
        space
            .launch_to(&solar, &mut tribe, 4, 12, MissionKind::MoonOutpost)
            .expect("launch");
        for s in &mut space.ships_in_transit {
            s.cargo_supplies = 3.0;
            s.cargo_equipment = 2.0;
            s.risk = 0.0;
        }
        space.step(&mut solar, &mut civ_with(&tribe), &ConflictSystem::new(1), 20.0, 0.05);
        assert!(space.colonies.is_empty());
        assert!(space
            .space_log
            .iter()
            .any(|l| l.contains("could not found a colony")));
    }

    #[test]
    fn colony_supply_failure_reduces_population_and_abandons_outpost() {
        let (mut solar, mut space) = setup();
        let mut tribe = test_tribe();
        let mut civ = civ_with(&tribe);
        space
            .launch_to(&solar, &mut tribe, 4, 12, MissionKind::MoonOutpost)
            .expect("launch");
        for s in &mut space.ships_in_transit {
            s.cargo_supplies = 180.0;
            s.cargo_equipment = 90.0;
        }
        space.step(&mut solar, &mut civ, &ConflictSystem::new(1), 20.0, 0.05);
        assert_eq!(space.colonies.len(), 1);
        let initial_pop = space.colonies[0].population;
        assert!(initial_pop > 0.0);

        space.colonies[0].supplies = 0.0;
        space.colonies[0].status = ColonyStatus::Outpost;
        space.step(&mut solar, &mut civ, &ConflictSystem::new(1), 300.0, 0.9);
        let after = &space.colonies[0];
        assert!(after.population < initial_pop, "population should fall");
        assert!(matches!(
            after.status,
            ColonyStatus::Starving | ColonyStatus::Abandoned
        ));
        assert_eq!(after.supplies, 0.0);
        assert_eq!(after.supply_days_left(), 0.0);

        space.step(&mut solar, &mut civ, &ConflictSystem::new(1), 1_200.0, 4.2);
        assert_eq!(space.colonies[0].status, ColonyStatus::Abandoned);
        assert_eq!(space.colonies[0].population, 0.0);
    }

    #[test]
    fn map_generation_and_idle_ticks_are_bounded() {
        let start = Instant::now();
        let solar = SolarSystem::new(99);
        let mut space = SpaceProgram::new(99, &solar);
        space.automated_launches = false;
        for idx in 0..solar.bodies.len() {
            // Generate one body at a time so the test checks every map without
            // holding all large surfaces resident simultaneously.
            let space = SpaceProgram::new(99, &solar);
            if let Some(map) = space.surface_map(idx) {
                let rgba = map.render_rgba(0.0);
                assert_eq!(
                    rgba.len(),
                    crate::sim::planetary_map::PLANETARY_TEX_W
                        * crate::sim::planetary_map::PLANETARY_TEX_H
                        * 4
                );
            }
        }
        let generated = start.elapsed();
        println!(
            "lazy surface maps + first render: {:?} for {} bodies",
            generated,
            solar.bodies.len()
        );
        assert!(
            generated < Duration::from_secs(15),
            "map generation took {:?}",
            generated
        );
        let mut tick_solar = SolarSystem::new(99);
        let mut civ = CivilizationSystem::new(99);
        let conflict = ConflictSystem::new(99);
        let start = Instant::now();
        for i in 0..200 {
            space.step(&mut tick_solar, &mut civ, &conflict, 10.0, i as f64);
        }
        let idle = start.elapsed();
        println!("idle 200 x 10-day steps: {:?}", idle);
        assert!(idle < Duration::from_secs(15), "idle ticks took {:?}", idle);
    }

    #[test]
    fn moon_and_gas_giant_destinations_get_real_plans_and_anchors() {
        let (mut solar, mut space) = setup();
        let mut tribe = test_tribe();
        let mut civ = civ_with(&tribe);
        let europa = solar.body_index("Europa").expect("Europa");
        let titan = solar.body_index("Titan").expect("Titan");
        let jupiter = solar.body_index("Jupiter").expect("Jupiter");

        let europa_plan = space.travel_plan(&solar, europa, 10).expect("Europa plan");
        assert!(europa_plan.duration_days > 500.0);
        assert!(europa_plan.landing_site < space.landing_sites(europa).len());
        let titan_plan = space.travel_plan(&solar, titan, 10).expect("Titan plan");
        assert!(titan_plan.duration_days > 1_500.0);

        let jupiter_plan = space
            .travel_plan(&solar, jupiter, 10)
            .expect("Jupiter aerostat plan");
        assert_eq!(
            jupiter_plan.target_class,
            crate::sim::planetary_map::SurfaceClass::GasGiant
        );
        assert!(!solar.bodies[jupiter].is_landable());
        assert!(solar.bodies[jupiter].can_host_colony());

        // Fly the Europa mission; it must found a surface colony, not an
        // aerostat, and the gas giant must found the opposite.
        space
            .launch_to(&solar, &mut tribe, europa, 10, MissionKind::BodyOutpost)
            .expect("Europa launch");
        for s in &mut space.ships_in_transit {
            s.duration_days = 1.0;
            s.cargo_supplies = 240.0;
            s.cargo_equipment = 140.0;
            s.risk = 0.0;
        }
        space.step(&mut solar, &mut civ, &ConflictSystem::new(1), 3.0, 0.1);
        assert_eq!(space.colonies.len(), 1);
        assert_eq!(space.colonies[0].kind, ColonyKind::Surface);
        assert_eq!(space.colonies[0].body_idx, europa);

        space
            .launch_to(
                &solar,
                &mut tribe,
                jupiter,
                10,
                MissionKind::GasGiantStation,
            )
            .expect("Jupiter launch");
        for s in &mut space.ships_in_transit {
            s.duration_days = 1.0;
            s.cargo_supplies = 240.0;
            s.cargo_equipment = 140.0;
            s.risk = 0.0;
        }
        space.step(&mut solar, &mut civ, &ConflictSystem::new(1), 3.0, 0.2);
        let cloud = space
            .colonies
            .iter()
            .find(|c| c.body_idx == jupiter)
            .expect("cloud city");
        assert_eq!(cloud.kind, ColonyKind::Aerostat);
        assert!(cloud.kind.is_floating());
    }

    #[test]
    fn asteroid_mining_outpost_exports_ore_to_its_tribe() {
        let (mut solar, mut space) = setup();
        let mut tribe = test_tribe();
        let mut civ = civ_with(&tribe);
        let belt = solar.body_index("Asteroid Belt").expect("belt");
        let plan = space.travel_plan(&solar, belt, 10).expect("belt plan");
        assert!(plan.distance_au > 2.0);
        assert!(!solar.bodies[belt].is_landable());
        assert!(solar.bodies[belt].supports_mining_outpost());

        space
            .launch_to(&solar, &mut tribe, belt, 10, MissionKind::AsteroidMine)
            .expect("belt launch");
        for s in &mut space.ships_in_transit {
            s.duration_days = 1.0;
            s.cargo_supplies = 500.0;
            s.cargo_equipment = 300.0;
            s.risk = 0.0;
        }
        space.step(&mut solar, &mut civ, &ConflictSystem::new(1), 3.0, 0.1);
        let colony = space
            .colonies
            .iter()
            .find(|c| c.body_idx == belt)
            .expect("mining outpost");
        assert_eq!(colony.kind, ColonyKind::MiningOutpost);
        assert!(colony.mining_yield > 0.5);

        let before_materials = civ.tribes[0].materials;
        let before_goods = civ.tribes[0].goods_stock;
        space.step(&mut solar, &mut civ, &ConflictSystem::new(1), 30.0, 0.2);
        let colony = space
            .colonies
            .iter()
            .find(|c| c.body_idx == belt)
            .expect("mining outpost");
        assert!(colony.mined_units > 1.0, "yield {:?}", colony.mined_units);
        assert!(
            civ.tribes[0].materials > before_materials,
            "materials {} -> {}",
            before_materials,
            civ.tribes[0].materials
        );
        assert!(civ.tribes[0].goods_stock > before_goods);
    }

    #[test]
    fn travel_windows_track_earth_target_phase() {
        let (mut solar, space) = setup();
        let mars = solar.body_index("Mars").expect("Mars");
        let earth = solar.earth_index;
        let base = space.travel_plan(&solar, mars, 12).expect("Mars plan");

        // Put the planets at the ideal Hohmann geometry.
        let earth_nu = 0.4;
        solar.set_true_anomaly(earth, earth_nu);
        let required = (base.required_phase_deg as f64).to_radians();
        solar.set_true_anomaly(mars, earth_nu + required);
        let open = space.travel_plan(&solar, mars, 12).expect("open plan");
        assert!(open.window_open, "phase {} vs {}", open.phase_angle_deg, open.required_phase_deg);
        assert!(open.wait_days < 1.0);
        assert!(open.phase_penalty < 0.005);

        // Opposite phase: the window is shut, the wait is long and the transit
        // itself carries an out-of-phase penalty.
        solar.set_true_anomaly(mars, earth_nu + required + PI);
        let closed = space.travel_plan(&solar, mars, 12).expect("closed plan");
        assert!(!closed.window_open);
        assert!(closed.wait_days > 0.0);
        assert!(closed.duration_days > open.duration_days * 1.05);
        assert!(closed.total_days() > open.total_days());
    }

    #[test]
    fn no_launch_to_new_destinations_before_rocketry() {
        let (solar, mut space) = setup();
        let mut tribe = test_tribe();
        tribe.tech = TechState::new();
        tribe.known_discoveries = 0;
        tribe.archived_discoveries = 0;
        tribe.era = TechEra::StoneAndFire;
        assert!(!tribe.launch_ready());

        for name in ["Europa", "Titan", "Jupiter", "Asteroid Belt"] {
            let target = solar.body_index(name).expect(name);
            let assessment = space.assess_launch(&solar, &tribe, target, 12);
            assert!(!assessment.can_launch, "{name} launched too early");
            assert!(
                !assessment.missing_tech.is_empty()
                    || assessment
                        .blockers
                        .iter()
                        .any(|b| b.contains("Rocketry") || b.contains("launchpad")),
                "{name} blockers: {:?}",
                assessment.blockers
            );
            assert!(space
                .launch_to(&solar, &mut tribe, target, 12, MissionKind::BodyOutpost)
                .is_err());
        }
        assert!(space.ships_in_transit.is_empty());
        assert!(space.colonies.is_empty());
    }

    fn civ_with(tribe: &Tribe) -> CivilizationSystem {
        let mut civ = CivilizationSystem::new(1);
        civ.tribes.push(tribe.clone());
        civ
    }
}

