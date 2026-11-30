use crate::sim::brain::Discovery;
use crate::sim::civilization::{BuildingKind, CivilizationSystem, CultureStyle, TechEra, Tribe};
use crate::sim::conflict::ConflictSystem;
use crate::sim::planet::{OffworldKind, OffworldMap, OFFWORLD_H, OFFWORLD_W};
use crate::sim::planetary_map::{
    HazardKind, HazardSummary, LandingSite, PlanetaryMap, ResourceDepositSummary, ResourceKind,
    SurfaceClass, SurfaceTileInfo, PLANETARY_H, PLANETARY_W,
};
use crate::sim::solar_system::{BodyKind, CelestialBody, SolarSystem};
use crate::sim::ships::{
    BuildOrder, MissionRequirements, ModuleKind, ShipClass, ShipDesign, ShipHull, ShipStats,
    ShipYard,
};
use crate::sim::space_events::{AlertLevel, SpaceAlert, SpaceEventLog};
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
/// Per-colonist daily life-support draw. Oxygen, water and food are tracked as
/// separate stocks so a colony can run out of one before the others.
pub const COLONY_OXYGEN_PER_POP: f32 = 0.012;
pub const COLONY_WATER_PER_POP: f32 = 0.018;
pub const COLONY_FOOD_PER_POP: f32 = 0.016;
/// Domes and shared habitat systems draw a small baseline even at low population.
pub const COLONY_OXYGEN_PER_DOME: f32 = 0.004;
pub const COLONY_WATER_PER_DOME: f32 = 0.006;
pub const COLONY_FOOD_PER_DOME: f32 = 0.004;
/// Stock at or below this is treated as a shortage by the UI and simulation.
pub const COLONY_STOCK_EPSILON: f32 = 0.05;

/// Minimum delivered supplies/equipment for each mission profile. A mining rig
/// or aerostat is a much heavier industrial package than a surface outpost.
pub fn mission_minimums(kind: MissionKind) -> (f32, f32) {
    match kind {
        MissionKind::MoonOutpost | MissionKind::MarsColony | MissionKind::BodyOutpost => {
            (MIN_COLONY_SUPPLIES, MIN_COLONY_EQUIPMENT)
        }
        MissionKind::AsteroidMine => (MIN_COLONY_SUPPLIES + 10.0, MIN_COLONY_EQUIPMENT + 20.0),
        MissionKind::GasGiantStation => (MIN_COLONY_SUPPLIES + 20.0, MIN_COLONY_EQUIPMENT + 25.0),
        MissionKind::SupplyRun => (MIN_COLONY_SUPPLIES, MIN_COLONY_EQUIPMENT),
    }
}

/// Landing quality changes both risk and the yield a site can support. These
/// helpers are shared by travel planning, arrival resolution and tests.
pub fn landing_risk_for_site(base_risk: f32, site_quality: f32) -> f32 {
    (base_risk * (1.05 - site_quality.clamp(0.0, 1.0) * 0.35)).clamp(0.0, 0.90)
}

pub fn landing_yield_multiplier(site_quality: f32) -> f32 {
    (0.65 + site_quality.clamp(0.0, 1.0) * 0.70).clamp(0.65, 1.35)
}

/// Deterministic physical/economic envelope of one body. It is derived from
/// the existing planetary map (terrain, ice, resources, hazards) and the real
/// orbital/surface data, so it never needs its own save state.
#[derive(Clone, Debug)]
pub struct BodyEnvironment {
    pub body_idx: usize,
    pub body_name: &'static str,
    pub hazard_risk: f32,
    pub dominant_hazards: Vec<HazardKind>,
    pub landing_site_count: usize,
    pub best_site_quality: f32,
    /// 0..1 local availability of each colony input.
    pub oxygen_access: f32,
    pub water_access: f32,
    pub food_access: f32,
    pub fuel_access: f32,
    pub parts_access: f32,
    /// Solar power factor used for reporting (1.0 at Earth's orbit).
    pub solar_factor: f32,
}

// ---------------------------------------------------------------------------
// Terraforming
// ---------------------------------------------------------------------------

/// Daily progress per unit of working industrial capacity for each stage.
/// A single well-funded outpost therefore needs centuries, not a single tick.
pub const TERRAFORM_ATMOSPHERE_RATE: f32 = 0.0026;
pub const TERRAFORM_WARMING_RATE: f32 = 0.0032;
pub const TERRAFORM_WATER_RATE: f32 = 0.0022;
pub const TERRAFORM_BIOMASS_RATE: f32 = 0.0009;
/// Power (fuel units) drawn per day by one unit of terraforming capacity.
pub const TERRAFORM_POWER_PER_OPS_DAY: f32 = 0.02;
/// Volatile units consumed per unit of stage progress.
pub const TERRAFORM_ATMOSPHERE_VOLATILES: f32 = 1.6;
pub const TERRAFORM_WARMING_VOLATILES: f32 = 0.9;
pub const TERRAFORM_WATER_VOLATILES: f32 = 2.5;
pub const TERRAFORM_BIOMASS_VOLATILES: f32 = 0.35;
/// Ice mining converts colony water into volatile gas. These are deliberately
/// small so terraforming is a long-term drain, not a life-support threat.
pub const TERRAFORM_VOLATILE_BASE: f32 = 0.010;
pub const TERRAFORM_VOLATILE_PER_WATER: f32 = 0.080;
pub const TERRAFORM_WATER_PER_VOLATILE: f32 = 0.25;
pub const TERRAFORM_VOLATILE_CAP: f32 = 400.0;

/// Stage label derived from measured planetary values, never from a counter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerraformStage {
    Barren,
    Atmosphere,
    Warming,
    Hydrosphere,
    Biosphere,
    Habitable,
}

impl TerraformStage {
    pub fn name(self) -> &'static str {
        match self {
            TerraformStage::Barren => "Barren",
            TerraformStage::Atmosphere => "Atmosphere",
            TerraformStage::Warming => "Warming",
            TerraformStage::Hydrosphere => "Hydrosphere",
            TerraformStage::Biosphere => "Biosphere",
            TerraformStage::Habitable => "Habitable",
        }
    }
}

/// Persistent terraforming state for one body. All progress values are 0..1
/// measured quantities; the stage label is derived from them.
#[derive(Clone, Debug)]
pub struct BodyTerraform {
    pub body_idx: usize,
    pub can_terraform: bool,
    /// Habitability and temperature the body had before any terraforming.
    pub base_habitability: f32,
    pub base_mean_temp_c: f32,
    pub target_mean_temp_c: f32,
    /// 0..1 progress of each physical stage.
    pub atmosphere: f32,
    pub temperature: f32,
    pub water: f32,
    pub biomass: f32,
    /// Stock of volatile gas/ice feedstock available for the stages.
    pub volatiles: f32,
    /// Derived side effects of the current atmosphere.
    pub dust: f32,
    pub radiation: f32,
    /// Per-year change of each value, for the UI trend line.
    pub trend_atmosphere: f32,
    pub trend_temperature: f32,
    pub trend_water: f32,
    pub trend_biomass: f32,
    pub trend_volatiles: f32,
}

impl BodyTerraform {
    pub fn new(body_idx: usize, body: &CelestialBody) -> Self {
        let mut state = Self {
            body_idx,
            can_terraform: body_can_terraform(body),
            base_habitability: body.habitability.clamp(0.0, 1.0),
            base_mean_temp_c: body.mean_temp_c,
            target_mean_temp_c: 15.0,
            atmosphere: 0.0,
            temperature: 0.0,
            water: 0.0,
            biomass: 0.0,
            volatiles: 0.0,
            dust: 0.0,
            radiation: 1.0,
            trend_atmosphere: 0.0,
            trend_temperature: 0.0,
            trend_water: 0.0,
            trend_biomass: 0.0,
            trend_volatiles: 0.0,
        };
        state.recompute_side_effects();
        state
    }

    /// Weighted physical completion of all four stages.
    pub fn progress(&self) -> f32 {
        (self.atmosphere * 0.30
            + self.temperature * 0.15
            + self.water * 0.30
            + self.biomass * 0.25)
            .clamp(0.0, 1.0)
    }

    pub fn stage(&self) -> TerraformStage {
        if self.biomass >= 0.85
            && self.water >= 0.80
            && self.temperature >= 0.80
            && self.atmosphere >= 0.80
        {
            TerraformStage::Habitable
        } else if self.biomass > 0.001 {
            TerraformStage::Biosphere
        } else if self.water > 0.001 {
            TerraformStage::Hydrosphere
        } else if self.temperature > 0.001 {
            TerraformStage::Warming
        } else if self.atmosphere > 0.001 {
            TerraformStage::Atmosphere
        } else {
            TerraformStage::Barren
        }
    }

    /// First physical threshold that still blocks the next stage.
    pub fn next_threshold(&self) -> &'static str {
        if !self.can_terraform {
            return "Body cannot be terraformed";
        }
        if self.atmosphere < 0.15 {
            return "Atmosphere 15% to retain heat";
        }
        if self.temperature < 0.20 {
            return "Warming 20% for surface water";
        }
        if self.atmosphere < 0.20 {
            return "Atmosphere 20% for surface water";
        }
        if self.water < 0.30 {
            return "Surface water 30% for biosphere";
        }
        if self.biomass < 0.85 {
            return "Biomass 85% for full habitability";
        }
        if self.atmosphere < 1.0
            || self.temperature < 1.0
            || self.water < 1.0
            || self.biomass < 1.0
        {
            return "Finish all stages to 100%";
        }
        "Fully habitable"
    }

    pub fn recompute_side_effects(&mut self) {
        let dust = (self.atmosphere * 0.55 + self.temperature * 0.30)
            * (1.0 - self.biomass * 0.85);
        self.dust = dust.clamp(0.0, 1.0);
        self.radiation = (1.0 - self.atmosphere * 0.90).clamp(0.02, 1.0);
    }

    pub fn sanitize(&mut self) {
        self.atmosphere = self.atmosphere.clamp(0.0, 1.0);
        self.temperature = self.temperature.clamp(0.0, 1.0);
        self.water = self.water.clamp(0.0, 1.0);
        self.biomass = self.biomass.clamp(0.0, 1.0);
        self.volatiles = self.volatiles.clamp(0.0, TERRAFORM_VOLATILE_CAP);
        self.dust = self.dust.clamp(0.0, 1.0);
        self.radiation = self.radiation.clamp(0.0, 1.0);
        self.base_habitability = self.base_habitability.clamp(0.0, 1.0);
        self.trend_atmosphere = self.trend_atmosphere.clamp(-1.0, 1.0);
        self.trend_temperature = self.trend_temperature.clamp(-1.0, 1.0);
        self.trend_water = self.trend_water.clamp(-1.0, 1.0);
        self.trend_biomass = self.trend_biomass.clamp(-1.0, 1.0);
        self.trend_volatiles = self.trend_volatiles.clamp(-100.0, 100.0);
    }

    /// Habitability the body should have at its current physical progress.
    pub fn habitability_target(&self) -> f32 {
        let completion = self.progress();
        (self.base_habitability + (1.0 - self.base_habitability) * completion * 0.90)
            .clamp(0.0, 0.98)
    }

    /// Multiplier applied to the body's measured surface hazard. It is exactly
    /// 1.0 before terraforming starts, so untouched worlds are unaffected.
    pub fn hazard_factor(&self) -> f32 {
        let activity = self.progress().clamp(0.0, 1.0);
        (1.0 + (self.dust * 0.25 + self.radiation * 0.18 - self.biomass * 0.20) * activity)
            .clamp(0.25, 1.5)
    }

    /// Extra landing risk in the same 0..1 units as `TravelPlan::risk`.
    pub fn landing_risk_delta(&self) -> f32 {
        let activity = self.progress().clamp(0.0, 1.0);
        (self.dust * 0.10 + self.radiation * 0.08) * activity
    }

    /// Temperature the body should have at the current warming progress.
    pub fn temperature_target_c(&self) -> f32 {
        self.base_mean_temp_c
            + (self.target_mean_temp_c - self.base_mean_temp_c) * self.temperature
    }
}

/// Only solid worlds already reachable by a surface colony can be terraformed.
pub fn body_can_terraform(body: &CelestialBody) -> bool {
    !matches!(
        body.kind,
        BodyKind::Star | BodyKind::GasGiant | BodyKind::AsteroidBelt
    ) && body.name != "Earth"
}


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
    /// Blueprint the hull was built from (0 for ships saved before designs).
    pub design_id: u64,
    /// Physical hull in the shipyard (0 for legacy saves).
    pub hull_id: u64,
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
    /// Food, water, oxygen and other consumables on site. Kept as the
    /// aggregate of the three life-support stocks below for save compatibility.
    pub supplies: f32,
    /// Life-support stockpiles. `supplies` is always the sum of these three.
    pub oxygen: f32,
    pub water: f32,
    pub food: f32,
    /// Lander propellant / power fuel.
    pub fuel: f32,
    /// Spare parts and maintenance stock.
    pub parts: f32,
    /// Machinery, pressure domes and industrial plant.
    pub equipment: f32,
    /// 0..1 local industrial capability derived from equipment and population.
    pub industry: f32,
    /// 0..1 retained scientific/technical knowledge.
    pub knowledge: f32,
    pub status: ColonyStatus,
    pub last_resupply_year: f64,
    pub resource_access: f32,
    pub hazard_risk: f32,
    /// Survey quality (0..1) of the landing site the colony was founded on.
    /// Low-quality sites carry more hazard wear and less local yield.
    pub landing_quality: f32,
    /// Surface, floating aerostat, or belt mining outpost.
    pub kind: ColonyKind,
    /// Ore units per day exported by a mining outpost (0 for other kinds).
    pub mining_yield: f32,
    /// Lifetime ore extracted, for reporting and tests.
    pub mined_units: f64,
}

impl SpaceColony {
    pub fn oxygen_consumption_per_day(&self) -> f32 {
        (self.population.max(0.0) as f32 * COLONY_OXYGEN_PER_POP
            + self.domes as f32 * COLONY_OXYGEN_PER_DOME
            + 0.02)
            .max(0.0)
    }

    pub fn water_consumption_per_day(&self) -> f32 {
        (self.population.max(0.0) as f32 * COLONY_WATER_PER_POP
            + self.domes as f32 * COLONY_WATER_PER_DOME
            + 0.03)
            .max(0.0)
    }

    pub fn food_consumption_per_day(&self) -> f32 {
        (self.population.max(0.0) as f32 * COLONY_FOOD_PER_POP
            + self.domes as f32 * COLONY_FOOD_PER_DOME
            + 0.02)
            .max(0.0)
    }

    pub fn fuel_consumption_per_day(&self) -> f32 {
        let float_extra = if self.kind.is_floating() { 0.05 } else { 0.0 };
        (0.02
            + self.population.max(0.0) as f32 * 0.004
            + self.hazard_risk * 0.03
            + float_extra)
            .max(0.0)
    }

    pub fn parts_consumption_per_day(&self) -> f32 {
        (0.002
            + self.hazard_risk * 0.008
            + self.domes as f32 * 0.0015
            + if self.kind.is_floating() { 0.006 } else { 0.0 })
            .max(0.0)
    }

    /// Total life-support draw in supplies units per day.
    pub fn consumption_per_day(&self) -> f32 {
        (self.oxygen_consumption_per_day()
            + self.water_consumption_per_day()
            + self.food_consumption_per_day())
        .max(0.0)
    }

    pub fn supply_days_left(&self) -> f32 {
        let mut days = f32::INFINITY;
        for (stock, rate) in [
            (self.oxygen, self.oxygen_consumption_per_day()),
            (self.water, self.water_consumption_per_day()),
            (self.food, self.food_consumption_per_day()),
        ] {
            if rate > 0.0 {
                days = days.min((stock / rate).max(0.0));
            }
        }
        if days.is_finite() {
            days
        } else {
            0.0
        }
    }

    pub fn fuel_days_left(&self) -> f32 {
        let rate = self.fuel_consumption_per_day();
        if rate > 0.0 {
            (self.fuel / rate).max(0.0)
        } else {
            0.0
        }
    }

    pub fn parts_days_left(&self) -> f32 {
        let rate = self.parts_consumption_per_day();
        if rate > 0.0 {
            (self.parts / rate).max(0.0)
        } else {
            0.0
        }
    }

    /// Stock components at or below the shortage epsilon. Order is stable for
    /// logs and tests: oxygen, water, food, fuel, parts.
    pub fn shortages(&self) -> Vec<&'static str> {
        let mut out = Vec::with_capacity(5);
        if self.oxygen <= COLONY_STOCK_EPSILON {
            out.push("oxygen");
        }
        if self.water <= COLONY_STOCK_EPSILON {
            out.push("water");
        }
        if self.food <= COLONY_STOCK_EPSILON {
            out.push("food");
        }
        if self.fuel <= COLONY_STOCK_EPSILON {
            out.push("fuel");
        }
        if self.parts <= COLONY_STOCK_EPSILON {
            out.push("parts");
        }
        out
    }

    pub fn sync_supplies(&mut self) {
        self.supplies = (self.oxygen + self.water + self.food).max(0.0);
    }

    /// Split a delivered life-support package across the three real stocks.
    /// Carried water is slightly heavier because it is also electrolysis feed.
    pub fn add_life_support(&mut self, units: f32) {
        let units = units.max(0.0);
        self.oxygen = (self.oxygen + units * 0.30).min(4_000.0);
        self.water = (self.water + units * 0.36).min(4_000.0);
        self.food = (self.food + units * 0.34).min(4_000.0);
        self.sync_supplies();
    }

    pub fn set_life_support(&mut self, units: f32) {
        let units = units.max(0.0);
        self.oxygen = units * 0.30;
        self.water = units * 0.36;
        self.food = units * 0.34;
        self.sync_supplies();
    }

    /// Equipment cargo contains machinery, spare parts and fuel-cell stock.
    pub fn add_equipment(&mut self, units: f32) {
        let units = units.max(0.0);
        self.equipment = (self.equipment + units * 0.60).min(2_000.0);
        self.parts = (self.parts + units * 0.25).min(1_000.0);
        self.fuel = (self.fuel + units * 0.15).min(1_000.0);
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
    /// Survey quality of the chosen landing site (0..1).
    pub site_quality: f32,
    /// Local hazard at the chosen site (0..1).
    pub site_hazard: f32,
    /// Local resource richness at the chosen site (0..1).
    pub site_richness: f32,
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
    /// Deep-space hazards, distress calls and rescue missions. The log is
    /// derived session state and is rebuilt from ship/colony conditions after
    /// loading a save.
    pub events: SpaceEventLog,
    /// Blueprints, construction orders and physical hulls. Ships are built
    /// from real modules; missions launch a specific hull.
    pub yard: ShipYard,
    /// Body specs kept for lazy deterministic surface generation.
    body_templates: Vec<CelestialBody>,
    /// Indexed by solar-system body index. Generated on first access; the Sun
    /// has no map. This keeps non-space simulations from paying for every map.
    surface_maps: Vec<OnceCell<PlanetaryMap>>,
    pub active_surface_body: usize,
    pub surface_buildings: Vec<OffworldBuilding>,
    pub surface_colonists: Vec<OffworldColonist>,
    pub total_launches: u64,
    /// Per-body terraforming state. Indexed by solar-system body index.
    pub terraform: Vec<BodyTerraform>,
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
        let terraform = solar
            .bodies
            .iter()
            .enumerate()
            .map(|(idx, body)| BodyTerraform::new(idx, body))
            .collect();

        Self {
            active_liftoffs: Vec::new(),
            ships_in_transit: Vec::new(),
            colonies: Vec::new(),
            space_log: VecDeque::with_capacity(28),
            events: SpaceEventLog::new(seed),
            yard: ShipYard::new(),
            body_templates: solar.bodies.clone(),
            surface_maps,
            active_surface_body: solar.earth_index,
            surface_buildings: Vec::new(),
            surface_colonists: Vec::new(),
            total_launches: 0,
            terraform,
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
        if body.kind == BodyKind::Star {
            return None;
        }
        Some(
            self.surface_maps
                .get(body_idx)?
                .get_or_init(|| PlanetaryMap::generate(self.seed, body_idx, body)),
        )
    }

    /// Whether a body can have a surveyed surface, without generating it yet.
    /// Every destination (terrestrial world, moon, gas-giant deck or belt
    /// anchorage) has a deterministic map; only the Sun does not.
    pub fn body_has_surface(&self, body_idx: usize) -> bool {
        self.body_templates
            .get(body_idx)
            .map(|b| b.kind != BodyKind::Star)
            .unwrap_or(false)
    }

    pub fn surface_map_mut(&mut self, body_idx: usize) -> Option<&mut PlanetaryMap> {
        let body = self.body_templates.get(body_idx)?.clone();
        if body.kind == BodyKind::Star {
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

    /// Deterministic environment envelope for a body. This is derived state,
    /// not persisted: the same seed and body always yield the same accesses.
    pub fn body_environment(&self, body_idx: usize) -> Option<BodyEnvironment> {
        let body = self.body_templates.get(body_idx)?;
        if body.kind == BodyKind::Star {
            return None;
        }
        let orbit_au = body
            .parent_id
            .and_then(|pid| self.body_templates.get(pid))
            .filter(|p| p.kind != BodyKind::Star)
            .map(|p| p.semi_major_au)
            .unwrap_or(body.semi_major_au)
            .max(0.05);
        let solar_factor = (1.0 / orbit_au.powf(0.9)).clamp(0.03, 1.0) as f32;

        let map = self.surface_map(body_idx)?;
        let summary = &map.summary;
        let total = summary.total_resource_units.max(1.0);
        let share = |kind: ResourceKind| -> f32 {
            summary
                .resources
                .iter()
                .find(|r| r.kind == kind)
                .map(|r| (r.total_units / total) as f32)
                .unwrap_or(0.0)
        };
        let ice = share(ResourceKind::WaterIce);
        let volatiles = (ice * 2.0
            + share(ResourceKind::Hydrogen) * 1.5
            + share(ResourceKind::Helium3) * 1.5)
            .clamp(0.0, 1.0);
        let water_access =
            (summary.water_coverage * 2.2 + ice * 1.8 + 0.03).clamp(0.03, 1.0);
        let oxygen_access = if body.name == "Earth" {
            1.0
        } else {
            (volatiles * 0.72
                + if body.surface_pressure_bar > 0.5 {
                    0.22
                } else {
                    0.0
                }
                + 0.02)
                .clamp(0.02, 1.0)
        };
        let food_access =
            (body.habitability * 0.90 + share(ResourceKind::Organics) * 1.5
                + summary.water_coverage * 0.25)
                .clamp(0.01, 1.0);
        let fuel_access = if body.kind == BodyKind::GasGiant {
            0.95
        } else {
            (volatiles * 0.95 + share(ResourceKind::Uranium) * 0.55 + 0.02).clamp(0.02, 1.0)
        };
        let parts_access = (share(ResourceKind::Iron) * 1.4
            + share(ResourceKind::Silicates) * 1.0
            + share(ResourceKind::RareMetals) * 1.7
            + 0.04)
            .clamp(0.02, 1.0);
        let dominant_hazards = summary
            .hazards
            .iter()
            .take(3)
            .map(|h| h.kind)
            .collect::<Vec<_>>();
        let best_site_quality = map.best_landing_site().map(|s| s.quality).unwrap_or(0.5);
        let mut hazard_risk = summary.mean_hazard.clamp(0.0, 1.0);
        if let Some(tf) = self.terraform.get(body_idx).filter(|t| t.can_terraform) {
            // Dust storms raise surface risk; thickening air shields the ground
            // from radiation, and mature biomass stabilises the soil.
            hazard_risk = (hazard_risk * tf.hazard_factor()).clamp(0.0, 1.0);
        }

        Some(BodyEnvironment {
            body_idx,
            body_name: body.name,
            hazard_risk: hazard_risk.clamp(0.0, 1.0),
            dominant_hazards,
            landing_site_count: map.landing_sites.len(),
            best_site_quality,
            oxygen_access,
            water_access,
            food_access,
            fuel_access,
            parts_access,
            solar_factor,
        })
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
        if let Some(tf) = self.terraform.get(body_idx) {
            if tf.can_terraform {
                return tf.progress();
            }
        }
        self.colonies
            .iter()
            .filter(|c| c.body_idx == body_idx)
            .map(|c| c.terraforming)
            .fold(0.0_f32, f32::max)
    }

    /// Persistent multi-stage terraforming state for a body, if it can be
    /// terraformed at all.
    pub fn terraform_state(&self, body_idx: usize) -> Option<&BodyTerraform> {
        self.terraform.get(body_idx).filter(|t| t.can_terraform)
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
        let kind = solar
            .bodies
            .get(target_idx)
            .map(MissionKind::for_body)
            .unwrap_or(MissionKind::BodyOutpost);
        self.travel_plan_for(solar, target_idx, crew, kind)
    }

    /// Plan a specific mission profile. Dedicated supply runs trade equipment
    /// for tankage; mining rigs and aerostats carry heavier industrial cargo.
    pub fn travel_plan_for(
        &self,
        solar: &SolarSystem,
        target_idx: usize,
        crew: usize,
        kind: MissionKind,
    ) -> Option<TravelPlan> {
        let earth_idx = solar.earth_index;
        if target_idx == earth_idx {
            return None;
        }
        let body = solar.bodies.get(target_idx)?;
        if body.kind == BodyKind::Star || !body.can_host_colony() {
            return None;
        }
        let map = self.surface_map(target_idx)?;
        let site = map.best_landing_site()?;
        let (site_idx, site_quality, site_hazard, site_richness) =
            (site.id, site.quality, site.hazard, site.resource_richness);
        let mean_hazard = map.summary.mean_hazard;
        let target_class = map.class;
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

        let supply_mult = match kind {
            MissionKind::SupplyRun => 1.8,
            MissionKind::MarsColony | MissionKind::GasGiantStation => 1.1,
            _ => 1.0,
        };
        let equipment_mult = match kind {
            MissionKind::AsteroidMine => 1.25,
            MissionKind::GasGiantStation => 1.30,
            MissionKind::MarsColony => 1.10,
            MissionKind::SupplyRun => 0.65,
            _ => 1.0,
        };
        let supply_units = ((24.0
            + crew as f64 * 1.6
            + duration_days.sqrt() * (crew as f64).sqrt() * 1.9)
            * supply_mult as f64)
            .round() as f32;
        let equipment_units = ((20.0 + body.gravity_g * 10.0 + mean_hazard * 40.0)
            * equipment_mult)
            .round()
            .max(24.0);
        let launch_mass_tons =
            7.0 + crew as f32 * 0.14 + supply_units / 35.0 + equipment_units / 30.0;
        let fuel_units = (launch_mass_tons * delta_v * 0.15).max(12.0).round();
        let kind_risk = match kind {
            MissionKind::AsteroidMine => 0.018,
            MissionKind::GasGiantStation => 0.025,
            MissionKind::SupplyRun => -0.006,
            _ => 0.0,
        };
        let terraform_risk = self
            .terraform
            .get(target_idx)
            .map(|t| t.landing_risk_delta())
            .unwrap_or(0.0);
        let risk = (0.02
            + (1.0 - body.habitability).clamp(0.0, 1.0) * 0.16
            + site_hazard * 0.22
            - site_quality * 0.07
            + (duration_days as f32 / 2_500.0) * 0.05
            + (delta_v / 60.0) * 0.08
            + kind_risk
            + terraform_risk)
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
            site_quality,
            site_hazard,
            site_richness,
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
        let kind = solar
            .bodies
            .get(target_idx)
            .map(MissionKind::for_body)
            .unwrap_or(MissionKind::BodyOutpost);
        self.assess_launch_for(solar, tribe, target_idx, crew, kind)
    }

    pub fn assess_launch_for(
        &self,
        solar: &SolarSystem,
        tribe: &Tribe,
        target_idx: usize,
        crew: usize,
        kind: MissionKind,
    ) -> LaunchAssessment {
        let plan = self.travel_plan_for(solar, target_idx, crew, kind);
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

    /// Register a player-authored blueprint. Invalid module lists are rejected
    /// with the physical reason; identical designs reuse the same id.
    pub fn design_ship(
        &mut self,
        tribe: &Tribe,
        name: impl Into<String>,
        class: ShipClass,
        modules: Vec<ModuleKind>,
    ) -> Result<u64, String> {
        let design = ShipDesign::new(
            0,
            name,
            class,
            modules,
            tribe.name.clone(),
            self.current_year,
        );
        self.yard
            .add_design(design)
            .map_err(|e| e.to_string())
    }

    /// Blueprint best suited to a mission, created on demand. It is a real
    /// design with real module masses, not a placeholder.
    pub fn standard_design_for(
        &mut self,
        tribe: &Tribe,
        kind: MissionKind,
    ) -> Result<u64, String> {
        let class = ShipClass::for_mission(kind);
        self.yard
            .ensure_standard_design(class, &tribe.name, self.current_year)
            .map_err(|e| e.to_string())
    }

    pub fn design_stats(&self, design_id: u64) -> Option<ShipStats> {
        self.yard.design(design_id).map(|d| d.stats())
    }

    pub fn design_name(&self, design_id: u64) -> Option<&str> {
        self.yard.design(design_id).map(|d| d.name.as_str())
    }

    pub fn build_orders<'a>(
        &'a self,
        tribe: &'a str,
    ) -> impl Iterator<Item = &'a BuildOrder> + 'a {
        self.yard.orders.iter().filter(move |o| o.tribe == tribe)
    }

    pub fn hulls_for<'a>(&'a self, tribe: &'a str) -> impl Iterator<Item = &'a ShipHull> + 'a {
        self.yard.hulls.iter().filter(move |h| h.tribe == tribe)
    }

    pub fn ready_hull_count(&self, tribe: &str) -> usize {
        self.yard.ready_count(tribe)
    }

    /// Queue construction of a real hull. The yard pays the full module cost
    /// up front; the hull only becomes launchable when its build time elapses.
    pub fn queue_ship(&mut self, tribe: &mut Tribe, design_id: u64) -> Result<u64, String> {
        self.yard
            .queue_build(tribe, design_id, self.current_year)
            .map_err(|e| e.to_string())
    }

    /// Repair a hull grounded for unpaid upkeep.
    pub fn repair_grounded_hull(&mut self, tribe: &mut Tribe, hull_id: u64) -> bool {
        self.yard.reground_hull(tribe, hull_id)
    }

    /// Real requirements of a mission profile against a target body: the
    /// planner's delta-v plus landing reserve, crew, cargo tonnes, atmosphere
    /// and gravity.
    pub fn mission_requirements_for(
        &self,
        solar: &SolarSystem,
        target_idx: usize,
        crew: usize,
        kind: MissionKind,
    ) -> Option<MissionRequirements> {
        let plan = self.travel_plan_for(solar, target_idx, crew, kind)?;
        let body = solar.bodies.get(target_idx)?;
        Some(MissionRequirements::new(
            kind,
            body.name,
            plan.delta_v_kms,
            plan.crew,
            MissionRequirements::cargo_tons_for(plan.supply_units, plan.equipment_units),
            body.surface_pressure_bar > 0.05,
            body.gravity_g,
        ))
    }

    /// Check one blueprint against one target. `None` means there is no travel
    /// plan at all (wrong body/no surface).
    pub fn design_fit_for(
        &self,
        solar: &SolarSystem,
        target_idx: usize,
        crew: usize,
        kind: MissionKind,
        design_id: u64,
    ) -> Option<crate::sim::ships::MissionFit> {
        let design = self.yard.design(design_id)?;
        let req = self.mission_requirements_for(solar, target_idx, crew, kind)?;
        Some(design.mission_fit(&req))
    }

    /// Launch a specific, already-built hull. This is the real gameplay path:
    /// the design must fit the mission and the yard must have a Ready hull.
    pub fn launch_with_design(
        &mut self,
        solar: &SolarSystem,
        tribe: &mut Tribe,
        target_idx: usize,
        crew: usize,
        kind: MissionKind,
        design_id: u64,
    ) -> Result<u64, LaunchError> {
        let assessment = self.assess_launch_for(solar, tribe, target_idx, crew, kind);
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
        let design = self
            .yard
            .design(design_id)
            .cloned()
            .ok_or_else(|| LaunchError {
                message: format!("unknown ship design {design_id}"),
            })?;
        let req = self
            .mission_requirements_for(solar, target_idx, crew, kind)
            .ok_or_else(|| LaunchError {
                message: "no travel plan for this target".to_string(),
            })?;
        let fit = design.mission_fit(&req);
        if !fit.ready {
            return Err(LaunchError {
                message: format!(
                    "{} cannot fly this mission: {}",
                    design.name,
                    fit.blockers.join("; ")
                ),
            });
        }
        // Physical margins feed the real landing risk: a thin delta-v reserve
        // or a single engine is a genuine failure mode, not a label.
        let mut ship_risk = plan.risk;
        if fit.delta_v_margin < fit.required_delta_v_kms * 0.10 {
            ship_risk += 0.02;
        }
        if design.stats().engine_count == 1 {
            ship_risk += 0.01;
        }
        let ship_risk = ship_risk.clamp(0.01, 0.85);
        let hull = self
            .yard
            .ready_hulls_for(&tribe.name, design_id)
            .next()
            .map(|h| (h.id, h.name.clone()))
            .ok_or_else(|| LaunchError {
                message: format!(
                    "no ready {} hull; build one in the shipyard first",
                    design.class.name()
                ),
            })?;
        let body = solar.bodies.get(target_idx).ok_or_else(|| LaunchError {
            message: "invalid target body".to_string(),
        })?;

        tribe.goods_stock = (tribe.goods_stock - plan.fuel_units).max(0.0);
        tribe.food_stock = (tribe.food_stock - plan.supply_units).max(0.0);
        tribe.materials = (tribe.materials - plan.equipment_units).max(0.0);
        self.yard
            .deploy_hull(hull.0)
            .map_err(|e| LaunchError {
                message: e.to_string(),
            })?;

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
            name: hull.1.clone(),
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
            risk: ship_risk,
            landing_site: plan.landing_site,
            design_id,
            hull_id: hull.0,
        });

        let year = self.current_year;
        self.push_log(
            year,
            format!(
                "{} {} '{}' launched toward {} ({:.0} d, {:.0} km/s, {:.1} t)",
                design.class.name(),
                design.name,
                hull.1,
                body.name,
                plan.duration_days,
                fit.available_delta_v_kms,
                design.stats().wet_mass_t
            ),
        );
        Ok(sid)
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
        // Check the mission before touching the yard: a blocked launch must not
        // consume materials by building a hull that never flies.
        let precheck = self.assess_launch_for(solar, tribe, target_idx, crew, kind);
        if !precheck.can_launch {
            return Err(LaunchError {
                message: precheck.blockers.join("; "),
            });
        }
        let class = ShipClass::for_mission(kind);
        let design_id = self
            .yard
            .ensure_standard_design(class, &tribe.name, self.current_year)
            .map_err(|e| LaunchError {
                message: e.to_string(),
            })?;
        // Refuse an impossible mission before spending any materials on a
        // standard hull that could not fly it.
        if let Some(fit) = self.design_fit_for(solar, target_idx, crew, kind, design_id) {
            if !fit.ready {
                return Err(LaunchError {
                    message: format!(
                        "{} cannot fly this mission: {}",
                        self.yard
                            .design(design_id)
                            .map(|d| d.name.as_str())
                            .unwrap_or("ship"),
                        fit.blockers.join("; ")
                    ),
                });
            }
        }
        // Legacy/automatic path: a hull is still paid for. If the yard has no
        // ready hull, this mobilizes the standard design at full material cost
        // instead of conjuring a free rocket.
        if self.yard.any_ready_hull(&tribe.name, design_id).is_none() {
            self.yard
                .mobilize(tribe, design_id, self.current_year)
                .map_err(|e| LaunchError {
                    message: e.to_string(),
                })?;
        }
        self.launch_with_design(solar, tribe, target_idx, crew, kind, design_id)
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

    /// Days until the next dedicated supply ship reaches this colony. When no
    /// ship is inbound the player must launch one: there is no abstract trickle.
    pub fn inbound_resupply_days(&self, colony_id: u32) -> Option<f64> {
        let colony = self.colonies.iter().find(|c| c.id == colony_id)?;
        self.ships_in_transit
            .iter()
            .filter(|s| {
                s.kind.is_supply_run()
                    && s.target_body_idx == colony.body_idx
                    && s.origin_tribe == colony.founder_tribe
            })
            .map(|s| (1.0 - s.progress).max(0.0) * s.duration_days)
            .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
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

        for line in self.yard.step(dt_days, year) {
            self.push_log(year, line);
        }
        self.yard.charge_maintenance(civ, dt_days);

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
        self.step_space_events(solar, civ, dt_days, year);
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

        // 1. Keep existing colonies alive before founding new ones. Long
        // transit lines need a much earlier order: a Mars tanker cannot be
        // dispatched when the pantry is already empty.
        let mut resupply: Option<(usize, u32)> = None;
        for c in &self.colonies {
            if c.status == ColonyStatus::Abandoned {
                continue;
            }
            let transit_days = self
                .travel_plan_for(solar, c.body_idx, 2, MissionKind::SupplyRun)
                .map(|p| p.total_days() as f32)
                .unwrap_or(90.0);
            let supply_trigger = 45.0 + transit_days * 0.90;
            if c.supply_days_left() > supply_trigger && c.parts_days_left() > 30.0 {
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
            let assessment = self.assess_launch_for(
                solar,
                &civ.tribes[ti],
                c.body_idx,
                2,
                MissionKind::SupplyRun,
            );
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
            let success = self.resolve_arrival(solar, &ship, year);
            if ship.hull_id != 0 {
                self.yard.settle_hull(ship.hull_id, success);
            }
        }
    }

    fn resolve_arrival(&mut self, solar: &mut SolarSystem, ship: &SpaceShip, year: f64) -> bool {
        let b_idx = ship.target_body_idx;
        let body_name = solar
            .bodies
            .get(b_idx)
            .map(|b| b.name)
            .unwrap_or("Unknown");
        let body = solar.bodies.get(b_idx);
        let colony_kind = body.map(ColonyKind::for_body).unwrap_or(ColonyKind::Surface);
        let body_habit = body.map(|b| b.habitability).unwrap_or(0.0);

        let (site_x, site_y, site_name, site_type_name, resource_access, site_hazard, site_quality) = {
            let Some(map) = self.surface_map(b_idx) else {
                self.push_log(
                    year,
                    format!("{} has no landable surface; ship lost", body_name),
                );
                return false;
            };
            let site_idx = ship.landing_site.min(map.landing_sites.len().saturating_sub(1));
            let Some(site) = map.landing_sites.get(site_idx).cloned() else {
                self.push_log(
                    year,
                    format!("no surveyed landing site on {}; ship lost", body_name),
                );
                return false;
            };
            let richness = map
                .resource_richness
                .get(site.y * PLANETARY_W + site.x)
                .copied()
                .unwrap_or(0.25);
            let blended_access =
                (richness * 0.65 + site.resource_richness * 0.35).clamp(0.02, 1.0);
            (
                site.x as f32,
                site.y as f32,
                site.name,
                site.site_type.name(),
                blended_access,
                site.hazard,
                site.quality,
            )
        };

        let rough_chance = landing_risk_for_site(ship.risk, site_quality);
        let rough = self.rng.gen::<f32>() < rough_chance;
        let supply_factor = if rough {
            0.78 + self.rng.gen::<f32>() * 0.12
        } else {
            1.0
        };
        let equipment_factor = if rough { 0.85 } else { 1.0 };
        let quality_factor = 0.80 + site_quality.clamp(0.0, 1.0) * 0.20;
        let delivered_supplies = ship.cargo_supplies * supply_factor * quality_factor;
        let delivered_equipment = ship.cargo_equipment * equipment_factor * quality_factor;
        let crew_loss = if rough {
            ((ship.colonists as f32) * (0.06 + self.rng.gen::<f32>() * 0.14)).round() as usize
        } else {
            0
        };
        let survivors = ship.colonists.saturating_sub(crew_loss).max(1);

        if ship.kind.is_supply_run() {
            let message = if let Some(col) = self
                .colonies
                .iter_mut()
                .find(|c| c.body_idx == b_idx && c.founder_tribe == ship.origin_tribe)
            {
                col.add_life_support(delivered_supplies);
                col.add_equipment(delivered_equipment * 0.5);
                col.last_resupply_year = year;
                if col.status == ColonyStatus::Starving {
                    col.status = ColonyStatus::Outpost;
                }
                if col.status == ColonyStatus::Abandoned && col.population < 0.5 {
                    // An abandoned site can be reopened if a supply run arrives
                    // with a small caretaker crew and equipment.
                    col.population = survivors.max(2) as f64;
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
            return true;
        }

        let mut expanded: Option<(String, f32, f32)> = None;
        if let Some(col) = self
            .colonies
            .iter_mut()
            .find(|c| c.body_idx == b_idx && c.founder_tribe == ship.origin_tribe)
        {
            col.population += survivors as f64;
            col.domes += 1;
            col.add_life_support(delivered_supplies);
            col.add_equipment(delivered_equipment);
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
            return true;
        }

        let (min_supplies, min_equipment) = mission_minimums(ship.kind);
        if delivered_supplies < min_supplies || delivered_equipment < min_equipment {
            self.push_log(
                year,
                format!(
                    "Expedition '{}' reached {} but could not found a colony: {:.0}/{:.0} supplies, {:.0}/{:.0} equipment",
                    ship.name,
                    body_name,
                    delivered_supplies,
                    min_supplies,
                    delivered_equipment,
                    min_equipment
                ),
            );
            return false;
        }

        let cid = self.next_colony_id;
        self.next_colony_id += 1;
        let cname = format!("New {} #{}", ship.origin_tribe, cid);
        let knowledge = (ship.knowledge.count_ones() as f32
            / Discovery::ALL.len() as f32)
            .clamp(0.0, 1.0);
        let site_yield = landing_yield_multiplier(site_quality);
        let mining_yield = if colony_kind.is_mining() {
            (0.45 + resource_access * 1.15) * site_yield
        } else {
            0.0
        };
        // Mission profile changes how the equipment cargo is packed: rigs
        // bring spare parts, aerostats bring extra fuel-cell stock.
        let (fuel_share, parts_share) = match ship.kind {
            MissionKind::AsteroidMine => (0.12, 0.30),
            MissionKind::GasGiantStation => (0.22, 0.20),
            MissionKind::MarsColony => (0.16, 0.26),
            _ => (0.15, 0.25),
        };
        let machinery = delivered_equipment * (1.0 - fuel_share - parts_share);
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
            population: survivors as f64,
            domes: 1,
            terraforming: 0.0,
            science_output: survivors as f32 * 0.12 + 1.2,
            supplies: 0.0,
            oxygen: 0.0,
            water: 0.0,
            food: 0.0,
            fuel: delivered_equipment * fuel_share,
            parts: delivered_equipment * parts_share,
            equipment: machinery,
            industry: (machinery / 100.0).clamp(0.05, 0.80),
            knowledge,
            status: ColonyStatus::Outpost,
            last_resupply_year: year,
            resource_access,
            hazard_risk: site_hazard,
            landing_quality: site_quality,
            kind: colony_kind,
            mining_yield,
            mined_units: 0.0,
        };
        colony.set_life_support(delivered_supplies);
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
            survivors.min(14),
        );

        self.colonies.push(colony);
        self.active_surface_body = b_idx;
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
        true
    }

    /// Advance deterministic hazards, distress calls and rescue missions. Body
    /// environments are resolved once per tick from the same surveyed maps the
    /// colony economy uses, so probabilities cannot drift from the world state.
    fn step_space_events(
        &mut self,
        _solar: &SolarSystem,
        civ: &mut CivilizationSystem,
        dt_days: f32,
        year: f64,
    ) {
        let mut envs: Vec<Option<BodyEnvironment>> = vec![None; self.body_templates.len()];
        for ship in &self.ships_in_transit {
            if let Some(slot) = envs.get_mut(ship.target_body_idx) {
                if slot.is_none() {
                    *slot = self.body_environment(ship.target_body_idx);
                }
            }
        }
        for colony in &self.colonies {
            if let Some(slot) = envs.get_mut(colony.body_idx) {
                if slot.is_none() {
                    *slot = self.body_environment(colony.body_idx);
                }
            }
        }
        self.events.step(
            &mut self.ships_in_transit,
            &mut self.colonies,
            &envs,
            civ,
            dt_days,
            year,
        );
        for msg in self.events.drain_logs() {
            self.push_log(year, msg);
        }
    }

    /// Active operational alerts derived from real ship and colony condition.
    /// The UI calls this every frame; it never stores invented warnings.
    pub fn active_alerts(&self) -> Vec<SpaceAlert> {
        let mut out = Vec::new();
        for rescue in &self.events.rescues {
            out.push(SpaceAlert {
                level: AlertLevel::Warning,
                message: format!(
                    "Rescue tug for {} arrives in {:.0} days (success {:.0}%)",
                    rescue.ship_name,
                    rescue.days_remaining.max(0.0),
                    rescue.success_chance * 100.0
                ),
            });
        }
        for ship in &self.ships_in_transit {
            let condition = self.events.condition(ship.id);
            if condition < 0.55 {
                out.push(SpaceAlert {
                    level: if condition < 0.30 {
                        AlertLevel::Critical
                    } else {
                        AlertLevel::Warning
                    },
                    message: format!(
                        "{} is at {:.0}% condition on the {} route",
                        ship.name,
                        condition * 100.0,
                        self.body_templates
                            .get(ship.target_body_idx)
                            .map(|b| b.name)
                            .unwrap_or("unknown")
                    ),
                });
            }
        }
        for colony in &self.colonies {
            if colony.status == ColonyStatus::Starving {
                out.push(SpaceAlert {
                    level: AlertLevel::Critical,
                    message: format!(
                        "{} is starving: short of {}",
                        colony.name,
                        colony.shortages().join(", ")
                    ),
                });
            } else if colony.hazard_risk > 0.65 {
                out.push(SpaceAlert {
                    level: AlertLevel::Warning,
                    message: format!(
                        "{} sits on a high-hazard site ({:.0}%)",
                        colony.name,
                        colony.hazard_risk * 100.0
                    ),
                });
            }
        }
        for event in self.events.events.iter().rev().take(6) {
            if event.kind.is_danger() && event.severity >= 0.65 {
                out.push(SpaceAlert {
                    level: AlertLevel::Warning,
                    message: format!("{}: {}", event.kind.name(), event.message),
                });
            }
        }
        out.truncate(8);
        out
    }

    fn update_colonies(&mut self, solar: &mut SolarSystem, dt_days: f32, year: f64) {
        let mut logs = Vec::new();
        let dt = dt_days as f64;
        // Resolve each colony body's environment once per tick. This is the
        // same deterministic surface data the UI inspects, so production and
        // hazards cannot drift from the surveyed map.
        let mut envs: Vec<Option<BodyEnvironment>> = vec![None; self.body_templates.len()];
        for col in &self.colonies {
            if let Some(slot) = envs.get_mut(col.body_idx) {
                if slot.is_none() {
                    *slot = self.body_environment(col.body_idx);
                }
            }
        }
        let terra_progress: Vec<f32> = self
            .terraform
            .iter()
            .map(|t| if t.can_terraform { t.progress() } else { 0.0 })
            .collect();

        for col in &mut self.colonies {
            if col.status == ColonyStatus::Abandoned || col.population <= 0.0 {
                col.population = 0.0;
                col.status = ColonyStatus::Abandoned;
                col.industry = 0.0;
                col.science_output = 0.0;
                continue;
            }

            // Legacy aggregate edits (older saves, scripted tests, debug UI)
            // are projected back onto the three real stocks.
            let life_total = col.oxygen + col.water + col.food;
            if (life_total - col.supplies).abs() > 0.5 {
                if life_total > 1e-3 {
                    let scale = (col.supplies / life_total).clamp(0.0, 4.0);
                    col.oxygen *= scale;
                    col.water *= scale;
                    col.food *= scale;
                } else if col.supplies > 0.0 {
                    col.set_life_support(col.supplies);
                } else {
                    col.oxygen = 0.0;
                    col.water = 0.0;
                    col.food = 0.0;
                }
            }
            if col.landing_quality <= 0.0 {
                col.landing_quality = (0.30 + col.resource_access * 0.45).clamp(0.2, 0.9);
            }

            let Some(env) = envs.get(col.body_idx).and_then(|e| e.clone()) else {
                continue;
            };
            // Hazard is a live planetary value: dust, radiation and biomass
            // from terraforming feed back into colony consumption and wear.
            col.hazard_risk = env.hazard_risk.clamp(0.0, 1.0);
            let terra = terra_progress
                .get(col.body_idx)
                .copied()
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            let site_factor = (0.70 + col.landing_quality * 0.55).clamp(0.65, 1.25);
            let access_factor = (0.55 + col.resource_access * 0.55).clamp(0.55, 1.0);
            let access = |value: f32| (value * access_factor * site_factor).clamp(0.0, 1.0);
            let oxygen_access = access(env.oxygen_access);
            let water_access = access(env.water_access);
            let food_access = access(env.food_access);
            let fuel_access = access(env.fuel_access);
            let parts_access = access(env.parts_access);

            let life_seed = col.oxygen + col.water + col.food > COLONY_STOCK_EPSILON;
            let powered = if col.fuel > COLONY_STOCK_EPSILON && life_seed {
                1.0
            } else {
                0.0
            };
            let maintained = if col.parts > COLONY_STOCK_EPSILON && life_seed {
                1.0
            } else {
                0.0
            };
            let output = (col.industry
                * (0.35 + col.knowledge * 0.65)
                * site_factor
                * powered
                * maintained)
                .clamp(0.0, 2.0)
                * (1.0 + terra * 0.30);

            // Local production is real: it needs local ice/atmosphere/metals,
            // working parts and (for most processes) fuel. Cold, dry or
            // metal-poor bodies cannot bootstrap themselves.
            let water_prod = 0.85 * output * (0.10 + water_access * 0.90);
            let oxygen_prod = if col.water > COLONY_STOCK_EPSILON || oxygen_access > 0.70 {
                0.95 * output * (0.10 + oxygen_access * 0.90)
            } else {
                0.0
            };
            let food_prod = if col.water > COLONY_STOCK_EPSILON {
                0.60 * output * (0.10 + food_access * 0.90)
            } else {
                0.0
            };
            let fuel_prod = if col.parts > COLONY_STOCK_EPSILON {
                0.45 * output * (0.10 + fuel_access * 0.90)
            } else {
                0.0
            };
            let parts_prod = if col.fuel > COLONY_STOCK_EPSILON {
                0.35 * output * (0.10 + parts_access * 0.90)
            } else {
                0.0
            };

            let oxygen_use = col.oxygen_consumption_per_day() as f64;
            let water_use = col.water_consumption_per_day() as f64;
            let food_use = col.food_consumption_per_day() as f64;
            let fuel_use = col.fuel_consumption_per_day() as f64;
            let parts_use = col.parts_consumption_per_day() as f64;

            col.oxygen = ((col.oxygen as f64 + (oxygen_prod as f64 - oxygen_use) * dt).max(0.0))
                as f32;
            col.water = ((col.water as f64 + (water_prod as f64 - water_use) * dt).max(0.0)) as f32;
            col.food = ((col.food as f64 + (food_prod as f64 - food_use) * dt).max(0.0)) as f32;
            col.fuel = ((col.fuel as f64 + (fuel_prod as f64 - fuel_use) * dt).max(0.0)) as f32;
            col.parts = ((col.parts as f64 + (parts_prod as f64 - parts_use) * dt).max(0.0)) as f32;
            col.sync_supplies();

            let oxygen_short = col.oxygen <= COLONY_STOCK_EPSILON;
            let water_short = col.water <= COLONY_STOCK_EPSILON;
            let food_short = col.food <= COLONY_STOCK_EPSILON;
            let fuel_short = col.fuel <= COLONY_STOCK_EPSILON;
            let parts_short = col.parts <= COLONY_STOCK_EPSILON;
            let life_short = oxygen_short || water_short || food_short;

            if col.kind.is_mining()
                && !life_short
                && col.fuel > COLONY_STOCK_EPSILON
                && col.parts > COLONY_STOCK_EPSILON
            {
                let rate = col.mining_yield as f64
                    * (0.45 + col.industry as f64 * 0.75)
                    * (0.35 + col.knowledge as f64 * 0.65);
                col.mined_units += (rate * dt).max(0.0);
            }

            let was_starving = col.status == ColonyStatus::Starving;
            if life_short {
                col.status = ColonyStatus::Starving;
                let oxygen_drain = if oxygen_short { 0.0015 } else { 0.0 };
                let water_drain = if water_short { 0.0012 } else { 0.0 };
                let food_drain = if food_short { 0.0015 } else { 0.0 };
                let decline = col.population
                    * (oxygen_drain + water_drain + food_drain)
                    * (1.1 + col.hazard_risk as f64 * 0.6);
                col.population = (col.population - decline * dt).max(0.0);
                if !was_starving {
                    let shortages = col.shortages().join(", ");
                    logs.push(format!(
                        "⚠ {} on {} is short of {} and losing population",
                        col.name,
                        solar
                            .bodies
                            .get(col.body_idx)
                            .map(|b| b.name)
                            .unwrap_or("Unknown"),
                        shortages
                    ));
                }
            } else {
                if col.status == ColonyStatus::Starving {
                    col.status = ColonyStatus::Outpost;
                    logs.push(format!(
                        "✅ {} on {} has recovered life support",
                        col.name,
                        solar
                            .bodies
                            .get(col.body_idx)
                            .map(|b| b.name)
                            .unwrap_or("Unknown")
                    ));
                }
                let cap = (col.population_cap() * (1.0 + terra as f64 * 0.25)).max(1.0);
                if col.population < cap {
                    let growth = col.population
                        * 0.0016
                        * (0.40 + col.knowledge as f64 * 0.60)
                        * (1.0 - col.population / cap).max(0.0)
                        * if fuel_short { 0.55 } else { 1.0 };
                    col.population = (col.population + growth * dt).min(cap);
                }
                if col.population >= cap * 0.92 {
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
                    && col.parts > 1.0
                    && col.fuel > 0.5
                {
                    col.domes += 1;
                    col.food = (col.food - 4.0).max(0.0);
                    col.water = (col.water - 2.0).max(0.0);
                    col.parts = (col.parts - 2.0).max(0.0);
                    col.equipment = (col.equipment - 8.0).max(0.0);
                    col.sync_supplies();
                    logs.push(format!(
                        "🏗 {} on {} expanded to {} biodomes",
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

            if col.population < 0.5 {
                col.population = 0.0;
                col.status = ColonyStatus::Abandoned;
                col.industry = 0.0;
                logs.push(format!(
                    "💀 Colony '{}' on {} was abandoned after supply failure",
                    col.name,
                    solar
                        .bodies
                        .get(col.body_idx)
                        .map(|b| b.name)
                        .unwrap_or("Unknown")
                ));
            }

            let fuel_wear = if fuel_short { 0.0015 } else { 0.0 };
            let parts_wear = if parts_short { 0.0040 } else { 0.0 };
            col.equipment = (col.equipment
                - (0.0015 * col.hazard_risk * dt_days + fuel_wear * dt_days + parts_wear * dt_days))
                .max(0.0);
            let derate = (if fuel_short { 0.55 } else { 1.0 })
                * (if parts_short { 0.75 } else { 1.0 });
            col.industry = (col.equipment / 100.0).clamp(0.02, 1.0) * derate;
            if col.population <= 0.0 {
                col.industry = 0.0;
            }
            col.science_output = ((col.population as f32) * 0.12 + (col.domes as f32) * 1.2)
                * (if life_short { 0.55 } else { 1.0 });
            col.knowledge =
                (col.knowledge + col.science_output * 0.00001 * dt_days).clamp(0.0, 1.0);
        }
        self.update_terraform(solar, dt_days, year, &envs);
        for msg in logs {
            self.push_log(year, msg);
        }
    }

    /// Multi-stage terraforming engine. Progress is produced only by working
    /// colonies on the body, consumes real volatile stock and fuel power, and
    /// is gated by the previous physical stage.
    fn update_terraform(
        &mut self,
        solar: &mut SolarSystem,
        dt_days: f32,
        _year: f64,
        envs: &[Option<BodyEnvironment>],
    ) {
        if dt_days <= 0.0 {
            return;
        }
        let body_count = self.terraform.len().min(self.body_templates.len());
        for idx in 0..body_count {
            if !self.terraform[idx].can_terraform {
                continue;
            }

            // Working capacity comes from every active colony on the body.
            // Fuel and parts are required: no maintenance, no atmosphere.
            let mut ops = 0.0_f32;
            let mut fuel_pool = 0.0_f32;
            let mut water_pool = 0.0_f32;
            for col in &self.colonies {
                if col.body_idx != idx
                    || !col.status.is_active()
                    || col.population <= 0.0
                    || col.fuel <= COLONY_STOCK_EPSILON
                    || col.parts <= COLONY_STOCK_EPSILON
                {
                    continue;
                }
                ops += (col.industry
                    * (0.40 + col.knowledge * 0.60)
                    * (0.55 + col.domes as f32 * 0.10))
                    .max(0.0);
                fuel_pool += col.fuel.max(0.0);
                water_pool += col.water.max(0.0);
            }
            ops = ops.min(6.0);
            if ops <= 1e-6 {
                let state = &mut self.terraform[idx];
                state.trend_atmosphere = 0.0;
                state.trend_temperature = 0.0;
                state.trend_water = 0.0;
                state.trend_biomass = 0.0;
                state.trend_volatiles = 0.0;
                state.recompute_side_effects();
                continue;
            }

            let power_demand = ops * TERRAFORM_POWER_PER_OPS_DAY * dt_days;
            let power_used = power_demand.min(fuel_pool).max(0.0);
            let power_frac = if power_demand > 1e-6 {
                (power_used / power_demand).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if power_used > 0.0 && fuel_pool > 0.0 {
                for col in &mut self.colonies {
                    if col.body_idx == idx && col.fuel > 0.0 {
                        let share = col.fuel / fuel_pool;
                        col.fuel = (col.fuel - power_used * share).max(0.0);
                    }
                }
            }

            // Ice mining turns a little colony water into volatile feedstock.
            // With no water stock there is no new gas and stages eventually
            // stall, which is what makes the input test meaningful.
            let water_access = envs
                .get(idx)
                .and_then(|e| e.as_ref())
                .map(|e| e.water_access)
                .unwrap_or(0.0);
            let vol_prod = if water_pool > COLONY_STOCK_EPSILON && water_access > 0.01 {
                ops * (TERRAFORM_VOLATILE_BASE + water_access * TERRAFORM_VOLATILE_PER_WATER)
                    * dt_days
                    * power_frac
            } else {
                0.0
            };
            let water_cost = (vol_prod * TERRAFORM_WATER_PER_VOLATILE).min(water_pool);
            if water_cost > 0.0 && water_pool > 0.0 {
                for col in &mut self.colonies {
                    if col.body_idx == idx && col.water > 0.0 {
                        let share = col.water / water_pool;
                        col.water = (col.water - water_cost * share).max(0.0);
                    }
                }
            }

            let state = &mut self.terraform[idx];
            let vol_before = state.volatiles;
            state.volatiles = (state.volatiles + vol_prod).min(TERRAFORM_VOLATILE_CAP);

            let active = ops > 0.0 && power_frac > 0.0;
            let warm_gate = ((state.atmosphere - 0.15) / 0.25).clamp(0.0, 1.0);
            let water_gate = ((state.atmosphere - 0.20) / 0.30)
                .min((state.temperature - 0.20) / 0.30)
                .clamp(0.0, 1.0);
            let bio_gate = ((state.atmosphere - 0.45) / 0.25)
                .min((state.temperature - 0.35) / 0.25)
                .min((state.water - 0.30) / 0.25)
                .clamp(0.0, 1.0);

            let mut delta_atm = 0.0_f32;
            let mut delta_temp = 0.0_f32;
            let mut delta_water = 0.0_f32;
            let mut delta_bio = 0.0_f32;

            if active {
                // Stage 1: thicken the atmosphere from volatile stock.
                let desired = ops * TERRAFORM_ATMOSPHERE_RATE * dt_days * power_frac;
                let max_input = state.volatiles / TERRAFORM_ATMOSPHERE_VOLATILES;
                delta_atm = desired
                    .min(max_input)
                    .min(1.0 - state.atmosphere)
                    .max(0.0);
                state.atmosphere += delta_atm;
                state.volatiles -= delta_atm * TERRAFORM_ATMOSPHERE_VOLATILES;
            }
            if active && warm_gate > 0.0 {
                // Stage 2: greenhouse warming, still consuming volatiles.
                let desired =
                    ops * TERRAFORM_WARMING_RATE * dt_days * power_frac * warm_gate;
                let max_input = state.volatiles / TERRAFORM_WARMING_VOLATILES;
                delta_temp = desired
                    .min(max_input)
                    .min(1.0 - state.temperature)
                    .max(0.0);
                state.temperature += delta_temp;
                state.volatiles -= delta_temp * TERRAFORM_WARMING_VOLATILES;
            }
            if active && water_gate > 0.0 {
                // Stage 3: import/melt water once pressure and temperature hold.
                let desired = ops * TERRAFORM_WATER_RATE * dt_days * power_frac * water_gate;
                let max_input = state.volatiles / TERRAFORM_WATER_VOLATILES;
                delta_water = desired
                    .min(max_input)
                    .min(1.0 - state.water)
                    .max(0.0);
                state.water += delta_water;
                state.volatiles -= delta_water * TERRAFORM_WATER_VOLATILES;
            }
            if active && bio_gate > 0.0 {
                // Stage 4: biomass grows out of the new hydrosphere and needs
                // both nutrients (volatiles) and standing water.
                let desired = ops * TERRAFORM_BIOMASS_RATE * dt_days * power_frac * bio_gate;
                let max_vol = state.volatiles / TERRAFORM_BIOMASS_VOLATILES;
                let max_water = ((state.water - 0.30).max(0.0)) / 0.25;
                delta_bio = desired
                    .min(max_vol)
                    .min(max_water)
                    .min(1.0 - state.biomass)
                    .max(0.0);
                state.biomass += delta_bio;
                state.volatiles -= delta_bio * TERRAFORM_BIOMASS_VOLATILES;
                state.water = (state.water - delta_bio * 0.25).max(0.30);
            }

            let inv_year = 365.0 / dt_days;
            state.trend_atmosphere = delta_atm * inv_year;
            state.trend_temperature = delta_temp * inv_year;
            state.trend_water = delta_water * inv_year;
            state.trend_biomass = delta_bio * inv_year;
            state.trend_volatiles = (state.volatiles - vol_before) * inv_year;
            state.sanitize();
            state.recompute_side_effects();
        }

        // Publish the measured planetary state back onto the bodies and mirror
        // the body-wide progress onto each colony for the UI and old saves.
        for idx in 0..body_count {
            let Some(state) = self.terraform.get(idx) else {
                continue;
            };
            if !state.can_terraform {
                continue;
            }
            let habitability = state.habitability_target();
            let mean_temp_c = state.temperature_target_c();
            let progress = state.progress();
            if let Some(body) = solar.bodies.get_mut(idx) {
                body.habitability = habitability;
                body.mean_temp_c = mean_temp_c;
            }
            for col in self.colonies.iter_mut().filter(|c| c.body_idx == idx) {
                col.terraforming = progress;
            }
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
            if col.fuel <= COLONY_STOCK_EPSILON || col.parts <= COLONY_STOCK_EPSILON {
                continue;
            }
            if col.oxygen <= COLONY_STOCK_EPSILON || col.food <= COLONY_STOCK_EPSILON {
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

    /// Repair derived colony fields after loading a save. Older files have only
    /// the aggregate `supplies`/`equipment`, so their stocks are split here.
    pub fn normalize_colony_logistics(&mut self) {
        for col in &mut self.colonies {
            let life_total = col.oxygen + col.water + col.food;
            if life_total <= 0.001 && col.supplies > 0.001 {
                col.set_life_support(col.supplies);
            } else if (life_total - col.supplies).abs() > 1.0 {
                col.sync_supplies();
            }
            if col.landing_quality <= 0.0 {
                col.landing_quality = (0.30 + col.resource_access * 0.45).clamp(0.2, 0.9);
            }
        }
    }

    /// Ensure one terraforming record exists for every solar body, and repair
    /// invariants after a load or a seed change.
    pub fn normalize_terraform_states(&mut self) {
        let body_count = self.body_templates.len();
        if self.terraform.len() < body_count {
            for idx in self.terraform.len()..body_count {
                let body = self.body_templates[idx].clone();
                self.terraform.push(BodyTerraform::new(idx, &body));
            }
        }
        self.terraform.truncate(body_count);
        for (idx, state) in self.terraform.iter_mut().enumerate() {
            state.body_idx = idx;
            state.can_terraform = body_can_terraform(&self.body_templates[idx]);
            if state.target_mean_temp_c <= 0.0 {
                state.target_mean_temp_c = 15.0;
            }
            state.sanitize();
            state.recompute_side_effects();
        }
    }

    /// v16 and earlier stored a single `terraforming` fraction per colony.
    /// Convert the best per-body value into the four measured stage values so
    /// old worlds keep their progress instead of restarting from zero.
    pub fn migrate_legacy_terraforming(&mut self) {
        for idx in 0..self.terraform.len() {
            if !self.terraform[idx].can_terraform {
                continue;
            }
            let legacy = self
                .colonies
                .iter()
                .filter(|c| c.body_idx == idx)
                .map(|c| c.terraforming)
                .fold(0.0_f32, f32::max)
                .clamp(0.0, 1.0);
            if legacy <= 0.0 {
                continue;
            }
            let state = &mut self.terraform[idx];
            state.atmosphere = legacy;
            state.temperature = (legacy * 0.80).clamp(0.0, 1.0);
            state.water = (legacy * 0.60).clamp(0.0, 1.0);
            state.biomass = (legacy * 0.40).clamp(0.0, 1.0);
            state.volatiles = 0.0;
            state.sanitize();
            state.recompute_side_effects();
        }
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
    use crate::sim::ships::HullStatus;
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
    fn asteroid_belt_uses_a_generated_surface_not_a_fixed_anchor() {
        let (solar, space) = setup();
        let belt = solar.body_index("Asteroid Belt").expect("belt");
        assert!(space.body_has_surface(belt));
        let map = space.surface_map(belt).expect("belt surface");
        assert_eq!(map.body_name, "Asteroid Belt");
        assert!(!map.elevation.is_empty());
        assert!(!map.landing_sites.is_empty());
        assert!(!map.resources().is_empty());

        let plan = space.travel_plan(&solar, belt, 10).expect("belt plan");
        let best = map.best_landing_site().expect("best belt site");
        assert_eq!(plan.landing_site, best.id);
        assert!((plan.site_quality - best.quality).abs() < 1e-6);
        assert!((plan.site_hazard - best.hazard).abs() < 1e-6);

        // The fixed 0.5/0.5 "Belt Anchorage" point is gone: the snapshot of
        // surveyed pads is the only source of landing coordinates.
        assert!(map
            .landing_sites
            .iter()
            .any(|s| s.x != PLANETARY_W / 2 || s.y != PLANETARY_H / 2));
        let env = space.body_environment(belt).expect("belt environment");
        assert_eq!(env.landing_site_count, map.landing_sites.len());
        assert!((env.best_site_quality - best.quality).abs() < 1e-6);
    }

    #[test]
    fn surface_maps_are_generated_once_and_cached_per_body() {
        let solar = SolarSystem::new(0xCA5E_2026);
        let space = SpaceProgram::new(0xCA5E_2026, &solar);
        for idx in 0..solar.bodies.len() {
            if solar.bodies[idx].kind == BodyKind::Star {
                assert!(space.surface_map(idx).is_none());
                continue;
            }
            let first = space.surface_map(idx).expect("first map");
            let second = space.surface_map(idx).expect("second map");
            assert!(
                std::ptr::eq(first, second),
                "{} rebuilt its map instead of reusing the cached cell",
                solar.bodies[idx].name
            );
            assert_eq!(first.body_idx, idx);
        }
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
    fn designed_ship_must_be_built_and_fit_before_launch() {
        let (solar, mut space) = setup();
        let mut tribe = test_tribe();

        // A probe cannot carry a crewed expedition, whatever the mission count.
        let probe = space
            .design_ship(
                &tribe,
                "Probe Mk1",
                ShipClass::Probe,
                ShipClass::Probe.standard_modules(),
            )
            .expect("probe design");
        let err = space
            .launch_with_design(&solar, &mut tribe, 4, 12, MissionKind::MoonOutpost, probe)
            .unwrap_err();
        assert!(err.message.contains("cannot fly"), "{}", err.message);
        assert!(space.ships_in_transit.is_empty());
        assert!(space.yard.hull(1).is_none(), "failed fit built a hull");

        // A real crew hull has to be paid for, built, and only then launched.
        let crew = space
            .standard_design_for(&tribe, MissionKind::MoonOutpost)
            .expect("crew design");
        let hull_id = space.queue_ship(&mut tribe, crew).expect("queue hull");
        let err = space
            .launch_with_design(&solar, &mut tribe, 4, 12, MissionKind::MoonOutpost, crew)
            .unwrap_err();
        assert!(err.message.contains("no ready"), "{}", err.message);

        let days = space.design_stats(crew).unwrap().construction_days;
        let completed = space.yard.step(days, 0.0);
        assert_eq!(completed.len(), 1);
        let fit = space
            .design_fit_for(&solar, 4, 12, MissionKind::MoonOutpost, crew)
            .expect("fit");
        assert!(fit.ready, "blockers: {:?}", fit.blockers);

        let ship_id = space
            .launch_with_design(&solar, &mut tribe, 4, 12, MissionKind::MoonOutpost, crew)
            .expect("launch built hull");
        let ship = space
            .ships_in_transit
            .iter()
            .find(|s| s.id == ship_id)
            .expect("ship in transit");
        assert_eq!(ship.design_id, crew);
        assert_eq!(ship.hull_id, hull_id);
        assert_eq!(
            space.yard.hull(hull_id).unwrap().status,
            HullStatus::Deployed
        );
        // The hull came from the yard, so it is not free.
        assert!(tribe.materials < 5_000.0);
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

        for (target, body) in solar.bodies.iter().enumerate() {
            if target == solar.earth_index || !body.can_host_colony() {
                continue;
            }
            let name = body.name;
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

    #[test]
    fn body_environments_are_deterministic_bounded_and_body_specific() {
        let seed = 0xB0D1_2026;
        let solar = SolarSystem::new(seed);
        let a = SpaceProgram::new(seed, &solar);
        let b = SpaceProgram::new(seed, &solar);
        let mut signatures = Vec::new();

        for (idx, body) in solar.bodies.iter().enumerate() {
            if body.kind == BodyKind::Star {
                assert!(a.body_environment(idx).is_none());
                continue;
            }
            let ea = a.body_environment(idx).expect("environment");
            let eb = b.body_environment(idx).expect("environment");
            assert_eq!(ea.body_name, eb.body_name);
            for (x, y) in [
                (ea.hazard_risk, eb.hazard_risk),
                (ea.best_site_quality, eb.best_site_quality),
                (ea.oxygen_access, eb.oxygen_access),
                (ea.water_access, eb.water_access),
                (ea.food_access, eb.food_access),
                (ea.fuel_access, eb.fuel_access),
                (ea.parts_access, eb.parts_access),
            ] {
                assert!((x - y).abs() < 1e-6, "{} not deterministic", body.name);
            }
            for value in [
                ea.hazard_risk,
                ea.best_site_quality,
                ea.oxygen_access,
                ea.water_access,
                ea.food_access,
                ea.fuel_access,
                ea.parts_access,
                ea.solar_factor,
            ] {
                assert!(
                    (0.0..=1.0).contains(&value),
                    "{} access {value} out of bounds",
                    body.name
                );
            }
            assert!(ea.dominant_hazards.len() <= 3);
            for hazard in &ea.dominant_hazards {
                assert!(HazardKind::ALL.contains(hazard));
            }
            assert_eq!(ea.landing_site_count, a.landing_sites(idx).len());
            assert!(!a.landing_sites(idx).is_empty(), "{} has no sites", body.name);
            assert!(
                a.landing_sites(idx).len() <= crate::sim::planetary_map::MAX_LANDING_SITES,
                "{} site list is unbounded",
                body.name
            );
            for site in a.landing_sites(idx) {
                assert!(site.x < PLANETARY_W && site.y < PLANETARY_H);
                assert!((0.0..=1.0).contains(&site.quality));
                assert!((0.0..=1.0).contains(&site.hazard));
                assert!((0.0..=1.0).contains(&site.resource_richness));
            }
            signatures.push((ea.water_access, ea.fuel_access, ea.parts_access));
        }

        assert!(
            signatures.windows(2).any(|w| {
                (w[0].0 - w[1].0).abs() > 0.01
                    || (w[0].1 - w[1].1).abs() > 0.01
                    || (w[0].2 - w[1].2).abs() > 0.01
            }),
            "bodies must not share one generic environment"
        );
    }

    #[test]
    fn colony_logistics_track_separate_stocks_and_shortages() {
        let (mut solar, mut space) = setup();
        let mut tribe = test_tribe();
        let mut civ = civ_with(&tribe);
        space
            .launch_to(&solar, &mut tribe, 4, 12, MissionKind::MoonOutpost)
            .expect("launch");
        for s in &mut space.ships_in_transit {
            s.duration_days = 1.0;
            s.cargo_supplies = 240.0;
            s.cargo_equipment = 140.0;
            s.risk = 0.0;
        }
        space.step(&mut solar, &mut civ, &ConflictSystem::new(1), 3.0, 0.1);
        assert_eq!(space.colonies.len(), 1);
        let colony = &space.colonies[0];
        assert!(colony.oxygen > 0.0);
        assert!(colony.water > 0.0);
        assert!(colony.food > 0.0);
        assert!(colony.fuel > 0.0);
        assert!(colony.parts > 0.0);
        assert!(
            (colony.supplies - (colony.oxygen + colony.water + colony.food)).abs() < 0.05,
            "supplies must stay the sum of the three life-support stocks"
        );
        let before_water = colony.water;
        let before_food = colony.food;
        assert!(before_water > 0.0 && before_food > 0.0);
        let mut hazardous = colony.clone();
        hazardous.hazard_risk = 0.9;
        let mut mild = colony.clone();
        mild.hazard_risk = 0.1;
        assert!(
            hazardous.fuel_consumption_per_day() > mild.fuel_consumption_per_day(),
            "hazards must increase power/fuel demand"
        );
        assert!(
            hazardous.parts_consumption_per_day() > mild.parts_consumption_per_day(),
            "hazards must increase maintenance wear"
        );

        space.step(&mut solar, &mut civ, &ConflictSystem::new(1), 30.0, 0.2);
        let colony = &space.colonies[0];
        assert!(colony.consumption_per_day() > 0.0);
        assert!(colony.supply_days_left() > 0.0);
        assert!(colony.water >= 0.0 && colony.water <= 4_000.0);
        assert!(colony.food >= 0.0 && colony.food <= 4_000.0);
        assert!(colony.shortages().is_empty());
        assert!(colony.industry > 0.0);

        // Empty every stock. With no parts or fuel, local production cannot
        // restart itself: a real resupply is required.
        {
            let colony = &mut space.colonies[0];
            colony.oxygen = 0.0;
            colony.water = 0.0;
            colony.food = 0.0;
            colony.fuel = 0.0;
            colony.parts = 0.0;
            colony.supplies = 0.0;
        }
        let pop_before = space.colonies[0].population;
        space.step(&mut solar, &mut civ, &ConflictSystem::new(1), 40.0, 0.3);
        let colony = &space.colonies[0];
        assert_eq!(
            colony.shortages(),
            vec!["oxygen", "water", "food", "fuel", "parts"]
        );
        assert_eq!(colony.status, ColonyStatus::Starving);
        assert!(colony.population < pop_before, "shortages must cost lives");
        assert_eq!(colony.supplies, 0.0);
        assert!(colony.industry <= 0.75, "unpowered industry must derate");
    }

    #[test]
    fn landing_site_quality_drives_risk_and_yield() {
        let (solar, space) = setup();
        for target in [4_usize, 5_usize, 10_usize] {
            let plan = space
                .travel_plan(&solar, target, 12)
                .expect("travel plan for body");
            let sites = space.landing_sites(target);
            let best = sites
                .iter()
                .max_by(|a, b| a.quality.partial_cmp(&b.quality).unwrap())
                .expect("best site");
            let worst = sites
                .iter()
                .min_by(|a, b| a.quality.partial_cmp(&b.quality).unwrap())
                .expect("worst site");
            assert!((plan.site_quality - best.quality).abs() < 1e-6);
            assert!(
                landing_yield_multiplier(best.quality) >= landing_yield_multiplier(worst.quality)
            );
            assert!(
                landing_risk_for_site(plan.risk, best.quality)
                    <= landing_risk_for_site(plan.risk, worst.quality)
            );
        }
    }

    #[test]
    fn mission_profile_changes_cargo_cost_and_risk() {
        let (solar, space) = setup();
        let outpost = space
            .travel_plan_for(&solar, 4, 12, MissionKind::MoonOutpost)
            .expect("outpost plan");
        let supply = space
            .travel_plan_for(&solar, 4, 12, MissionKind::SupplyRun)
            .expect("supply plan");
        assert!(supply.supply_units > outpost.supply_units * 1.5);
        assert!(supply.equipment_units < outpost.equipment_units);

        let jupiter = solar.body_index("Jupiter").expect("Jupiter");
        let generic = space
            .travel_plan_for(&solar, jupiter, 10, MissionKind::BodyOutpost)
            .expect("generic plan");
        let station = space
            .travel_plan_for(&solar, jupiter, 10, MissionKind::GasGiantStation)
            .expect("station plan");
        assert!(station.equipment_units > generic.equipment_units);
        assert!(station.risk > generic.risk);
        assert!(
            mission_minimums(MissionKind::GasGiantStation).1
                > mission_minimums(MissionKind::BodyOutpost).1
        );

        let mars = 5;
        let small = space
            .travel_plan_for(&solar, mars, 6, MissionKind::MarsColony)
            .expect("small crew");
        let large = space
            .travel_plan_for(&solar, mars, 24, MissionKind::MarsColony)
            .expect("large crew");
        assert!(large.supply_units > small.supply_units);
        assert!(large.launch_mass_tons > small.launch_mass_tons);
        assert!(large.fuel_units >= small.fuel_units);
    }

    #[test]
    fn inbound_resupply_is_visible_and_counts_down() {
        let (mut solar, mut space) = setup();
        let mut tribe = test_tribe();
        let mut civ = civ_with(&tribe);
        space
            .launch_to(&solar, &mut tribe, 4, 12, MissionKind::MoonOutpost)
            .expect("launch");
        for s in &mut space.ships_in_transit {
            s.duration_days = 1.0;
            s.cargo_supplies = 240.0;
            s.cargo_equipment = 140.0;
            s.risk = 0.0;
        }
        space.step(&mut solar, &mut civ, &ConflictSystem::new(1), 3.0, 0.1);
        let id = space.colonies[0].id;
        assert!(space.inbound_resupply_days(id).is_none());
        space
            .launch_supply_run(&solar, &mut tribe, id, 2)
            .expect("supply run");
        let eta = space.inbound_resupply_days(id).expect("inbound supply");
        assert!(eta > 0.0);
        space.step(&mut solar, &mut civ, &ConflictSystem::new(1), 1.0, 0.2);
        let later = space.inbound_resupply_days(id).expect("still inbound");
        assert!(later < eta, "ETA must count down: {eta} -> {later}");
    }

    fn terraform_colony(body_idx: usize) -> SpaceColony {
        SpaceColony {
            id: 99,
            name: "Terraform Station".to_string(),
            founder_tribe: "Auria".to_string(),
            culture: CultureStyle::Timberland,
            color: [90, 140, 200],
            body_idx,
            founded_year: 0.0,
            surface_x: 0.5,
            surface_y: 0.5,
            population: 20.0,
            domes: 2,
            terraforming: 0.0,
            science_output: 0.0,
            supplies: 20_000.0,
            oxygen: 8_000.0,
            water: 20_000.0,
            food: 8_000.0,
            fuel: 5_000.0,
            parts: 500.0,
            equipment: 80.0,
            industry: 0.8,
            knowledge: 0.8,
            status: ColonyStatus::Stable,
            last_resupply_year: 0.0,
            resource_access: 0.7,
            hazard_risk: 0.2,
            landing_quality: 0.7,
            kind: ColonyKind::Surface,
            mining_yield: 0.0,
            mined_units: 0.0,
        }
    }

    #[test]
    fn terraforming_needs_facilities_and_never_progresses_for_free() {
        let (mut solar, mut space) = setup();
        let mut civ = civ_with(&test_tribe());
        let before = space.terraform[5].progress();
        for _ in 0..50 {
            space.step(&mut solar, &mut civ, &ConflictSystem::new(1), 10.0, 0.1);
        }
        let state = &space.terraform[5];
        assert_eq!(before, 0.0);
        assert_eq!(state.progress(), 0.0, "no colony means no terraforming");
        assert_eq!(state.stage(), TerraformStage::Barren);
        assert_eq!(space.body_terraforming(5), 0.0);
    }

    #[test]
    fn terraforming_stages_progress_in_order_from_real_facilities() {
        let (mut solar, mut space) = setup();
        let mut civ = civ_with(&test_tribe());
        space.colonies.push(terraform_colony(5));
        let base_temp = solar.bodies[5].mean_temp_c;
        let base_habit = solar.bodies[5].habitability;

        // Early ticks: atmosphere first, before warming/water/biomass.
        for _ in 0..8 {
            space.step(&mut solar, &mut civ, &ConflictSystem::new(1), 10.0, 0.2);
        }
        let early = space.terraform[5].clone();
        assert!(early.atmosphere > 0.0, "atmosphere must rise first");
        assert_eq!(early.temperature, 0.0, "warming is gated by atmosphere");
        assert_eq!(early.water, 0.0);
        assert_eq!(early.biomass, 0.0);
        assert_eq!(early.stage(), TerraformStage::Atmosphere);

        // Long run: later stages unlock and body values move with them.
        //
        // Drive the terraforming engine directly here. A four-decade run
        // through `step()` would also roll space hazards, and one unescorted
        // station cannot survive decades of percentage-based flare/impact
        // damage without resupply; that is a colony-logistics question, not a
        // stage-order question. `update_terraform` still reads the colony's
        // real fuel, parts, water, industry and the surveyed body environment.
        let mut envs: Vec<Option<BodyEnvironment>> = vec![None; space.body_templates.len()];
        envs[5] = space.body_environment(5);
        let mut last = early.clone();
        for i in 0..400 {
            space.update_terraform(&mut solar, 10.0, 1.0 + i as f64, &envs);
            let now = space.terraform[5].clone();
            assert!(
                now.progress() + 1e-5 >= last.progress(),
                "progress must not go backwards"
            );
            assert!(now.atmosphere + 1e-5 >= last.atmosphere);
            assert!(now.temperature + 1e-5 >= last.temperature);
            if now.biomass <= 0.0 {
                assert!(
                    now.water + 1e-5 >= last.water,
                    "water grows until the biosphere starts drawing it down"
                );
            }
            assert!(now.biomass + 1e-5 >= last.biomass);
            last = now;
        }
        let state = &space.terraform[5];
        assert!(
            state.atmosphere > 0.95,
            "atmosphere stalled at {:.3} (temp {:.3}, water {:.3}, biomass {:.3}, \
             volatiles {:.1}, stage {:?}, colony {:?} parts {:.1} fuel {:.1} industry {:.3} pop {:.1})",
            state.atmosphere,
            state.temperature,
            state.water,
            state.biomass,
            state.volatiles,
            state.stage(),
            space.colonies[0].status,
            space.colonies[0].parts,
            space.colonies[0].fuel,
            space.colonies[0].industry,
            space.colonies[0].population,
        );
        assert!(state.temperature > 0.95);
        assert!(state.water > 0.90);
        assert!(state.biomass > 0.85);
        assert_eq!(state.stage(), TerraformStage::Habitable);
        assert!(state.dust > 0.0 && state.radiation < 0.20);
        assert!(solar.bodies[5].mean_temp_c > base_temp);
        assert!(solar.bodies[5].habitability > base_habit);
        assert!((space.colonies[0].terraforming - state.progress()).abs() < 1e-6);
    }

    #[test]
    fn terraforming_stalls_when_volatile_inputs_are_depleted() {
        let (mut solar, mut space) = setup();
        space.colonies.push(terraform_colony(5));
        space.terraform[5].volatiles = 0.05;

        // A body with no local ice cannot replenish volatile feedstock.
        let mut envs = vec![None; space.body_templates.len()];
        envs[5] = Some(BodyEnvironment {
            body_idx: 5,
            body_name: "Mars",
            hazard_risk: 0.25,
            dominant_hazards: vec![HazardKind::DustStorms],
            landing_site_count: 4,
            best_site_quality: 0.6,
            oxygen_access: 0.4,
            water_access: 0.0,
            food_access: 0.1,
            fuel_access: 0.4,
            parts_access: 0.5,
            solar_factor: 0.5,
        });

        for _ in 0..50 {
            space.update_terraform(&mut solar, 2.0, 0.1, &envs);
        }
        let after = space.terraform[5].clone();
        assert!(after.atmosphere > 0.0);
        assert!(after.atmosphere <= 0.05 / TERRAFORM_ATMOSPHERE_VOLATILES + 1e-4);
        assert!(after.volatiles < 1e-4, "volatile stock must be spent");

        let frozen = after.atmosphere;
        for _ in 0..200 {
            space.update_terraform(&mut solar, 2.0, 0.5, &envs);
        }
        let later = &space.terraform[5];
        assert!(
            (later.atmosphere - frozen).abs() < 1e-6,
            "no volatiles means no free atmosphere progress"
        );
        assert_eq!(later.temperature, 0.0);
        assert_eq!(later.water, 0.0);
        assert_eq!(later.biomass, 0.0);
    }

    #[test]
    fn terraforming_raises_habitability_lowers_hazard_and_landing_risk() {
        let (mut solar, mut space) = setup();
        let tribe = test_tribe();
        let barren_env = space.body_environment(5).expect("mars env");
        let barren_risk = space.travel_plan(&solar, 5, 12).expect("mars plan").risk;
        let base_habit = solar.bodies[5].habitability;

        {
            let state = &mut space.terraform[5];
            state.atmosphere = 1.0;
            state.temperature = 1.0;
            state.water = 1.0;
            state.biomass = 1.0;
            state.recompute_side_effects();
        }
        // Apply measured state to the body through one short tick.
        let mut colony = terraform_colony(5);
        colony.water = 0.0;
        space.colonies.push(colony);
        space.step(
            &mut solar,
            &mut civ_with(&tribe),
            &ConflictSystem::new(1),
            1.0,
            0.1,
        );
        let green_env = space.body_environment(5).expect("mars env");
        let green_risk = space.travel_plan(&solar, 5, 12).expect("mars plan").risk;

        assert!(solar.bodies[5].habitability > base_habit);
        assert!(green_env.hazard_risk < barren_env.hazard_risk);
        assert!(green_risk < barren_risk, "habitability must reduce landing risk");
        assert!(space.terraform[5].dust < 0.2);
        assert!(space.terraform[5].radiation < 0.2);
    }

    #[test]
    fn terraforming_is_deterministic_for_the_same_seed_and_actions() {
        fn run() -> BodyTerraform {
            let (mut solar, mut space) = setup();
            let mut civ = civ_with(&test_tribe());
            space.colonies.push(terraform_colony(5));
            for i in 0..60 {
                space.step(
                    &mut solar,
                    &mut civ,
                    &ConflictSystem::new(1),
                    5.0,
                    i as f64 * 0.1,
                );
            }
            space.terraform[5].clone()
        }
        let a = run();
        let b = run();
        assert_eq!(a.atmosphere, b.atmosphere);
        assert_eq!(a.temperature, b.temperature);
        assert_eq!(a.water, b.water);
        assert_eq!(a.biomass, b.biomass);
        assert_eq!(a.volatiles, b.volatiles);
        assert_eq!(a.stage(), b.stage());
    }

    fn civ_with(tribe: &Tribe) -> CivilizationSystem {
        let mut civ = CivilizationSystem::new(1);
        civ.tribes.push(tribe.clone());
        civ
    }
}

