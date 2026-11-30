//! Ship classes, modules, construction and mission-fit rules.
//!
//! A ship is not a mission counter. Every hull is a concrete [`ShipDesign`]:
//! a class plus real modules. Mass, delta-v, crew berths, cargo, build cost,
//! build time and maintenance are all derived from those modules. Missions
//! are checked against the design before launch and fail for physical reasons
//! (not enough delta-v, no drill, no heat shield, too little life support).
//!
//! Construction is queued in the [`ShipYard`]. A hull exists as `Building`
//! until its order's remaining time reaches zero; only `Ready` hulls can be
//! launched. Expensive, reusable hulls are recovered after a successful
//! landing; expendable hulls are consumed.

use crate::sim::civilization::{CivilizationSystem, Tribe};
use crate::sim::space::MissionKind;

/// Fuel carried by one tankage module, in tonnes. The tank itself is part of
/// the module's dry mass; this is the propellant it holds when full.
pub const FUEL_PER_TANK_T: f32 = 9.0;
/// Exhaust velocity of one engine module, in km/s. Clustering engines adds
/// their exhaust velocities (a simple, deterministic stand-in for thrust).
pub const ENGINE_EXHAUST_KMS: f32 = 34.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ShipClass {
    Probe,
    Cargo,
    Crew,
    Miner,
    Tanker,
}

impl ShipClass {
    pub const ALL: [ShipClass; 5] = [
        ShipClass::Probe,
        ShipClass::Cargo,
        ShipClass::Crew,
        ShipClass::Miner,
        ShipClass::Tanker,
    ];

    pub fn name(self) -> &'static str {
        match self {
            ShipClass::Probe => "Probe",
            ShipClass::Cargo => "Cargo",
            ShipClass::Crew => "Crew",
            ShipClass::Miner => "Miner",
            ShipClass::Tanker => "Tanker",
        }
    }

    pub fn role(self) -> &'static str {
        match self {
            ShipClass::Probe => "Uncrewed survey and relay",
            ShipClass::Cargo => "Bulk freight and colony resupply",
            ShipClass::Crew => "Passenger and crew transfer",
            ShipClass::Miner => "Belt drilling and ore export",
            ShipClass::Tanker => "Long-range fuel and volatile hauling",
        }
    }

    /// Structural hull mass, before any modules.
    pub fn hull_mass_t(self) -> f32 {
        match self {
            ShipClass::Probe => 2.2,
            ShipClass::Cargo => 7.5,
            ShipClass::Crew => 9.0,
            ShipClass::Miner => 10.5,
            ShipClass::Tanker => 8.5,
        }
    }

    /// Crew the bare hull can carry without life-support modules.
    pub fn base_crew(self) -> usize {
        match self {
            ShipClass::Probe => 0,
            ShipClass::Cargo => 2,
            ShipClass::Crew => 12,
            ShipClass::Miner => 8,
            ShipClass::Tanker => 6,
        }
    }

    /// Cargo the bare hull can hold, in tonnes.
    pub fn base_cargo_t(self) -> f32 {
        match self {
            ShipClass::Probe => 0.5,
            ShipClass::Cargo => 12.0,
            ShipClass::Crew => 3.0,
            ShipClass::Miner => 10.0,
            ShipClass::Tanker => 8.0,
        }
    }

    /// Module slots. Engines, tanks and every other module share this budget.
    pub fn slots(self) -> usize {
        match self {
            ShipClass::Probe => 4,
            ShipClass::Cargo | ShipClass::Miner => 7,
            ShipClass::Crew => 9,
            ShipClass::Tanker => 10,
        }
    }

    /// Structural hull cost in materials, before modules.
    pub fn hull_cost(self) -> f32 {
        match self {
            ShipClass::Probe => 40.0,
            ShipClass::Cargo => 110.0,
            ShipClass::Crew => 140.0,
            ShipClass::Miner => 150.0,
            ShipClass::Tanker => 130.0,
        }
    }

    pub fn is_crewed(self) -> bool {
        self.base_crew() > 0
    }

    /// A sensible starting loadout that exactly fills the hull's slots.
    pub fn standard_modules(self) -> Vec<ModuleKind> {
        use ModuleKind::*;
        match self {
            ShipClass::Probe => vec![Engine, Fuel, Fuel, Lab],
            ShipClass::Cargo => vec![
                Engine,
                Engine,
                Fuel,
                Fuel,
                LifeSupport,
                Cargo,
                Cargo,
            ],
            ShipClass::Crew => vec![
                Engine,
                Engine,
                Fuel,
                Fuel,
                LifeSupport,
                LifeSupport,
                LifeSupport,
                HeatShield,
                Cargo,
            ],
            ShipClass::Miner => vec![Engine, Engine, Fuel, Fuel, LifeSupport, Drill, Cargo],
            ShipClass::Tanker => vec![
                Engine,
                Engine,
                Fuel,
                Fuel,
                Fuel,
                Fuel,
                LifeSupport,
                Lab,
                Cargo,
                HeatShield,
            ],
        }
    }

    /// Class best suited to a mission profile.
    pub fn for_mission(kind: MissionKind) -> Self {
        match kind {
            MissionKind::AsteroidMine => ShipClass::Miner,
            MissionKind::GasGiantStation => ShipClass::Tanker,
            MissionKind::SupplyRun => ShipClass::Cargo,
            MissionKind::MoonOutpost | MissionKind::MarsColony | MissionKind::BodyOutpost => {
                ShipClass::Crew
            }
        }
    }
}

impl Default for ShipClass {
    fn default() -> Self {
        ShipClass::Crew
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ModuleKind {
    Engine,
    Fuel,
    LifeSupport,
    Cargo,
    Drill,
    Lab,
    HeatShield,
}

impl ModuleKind {
    pub const ALL: [ModuleKind; 7] = [
        ModuleKind::Engine,
        ModuleKind::Fuel,
        ModuleKind::LifeSupport,
        ModuleKind::Cargo,
        ModuleKind::Drill,
        ModuleKind::Lab,
        ModuleKind::HeatShield,
    ];

    pub fn name(self) -> &'static str {
        match self {
            ModuleKind::Engine => "Engine",
            ModuleKind::Fuel => "Fuel tank",
            ModuleKind::LifeSupport => "Life support",
            ModuleKind::Cargo => "Cargo bay",
            ModuleKind::Drill => "Drill rig",
            ModuleKind::Lab => "Lab",
            ModuleKind::HeatShield => "Heat shield",
        }
    }

    pub fn short(self) -> &'static str {
        match self {
            ModuleKind::Engine => "ENG",
            ModuleKind::Fuel => "FUEL",
            ModuleKind::LifeSupport => "LIFE",
            ModuleKind::Cargo => "CARGO",
            ModuleKind::Drill => "DRILL",
            ModuleKind::Lab => "LAB",
            ModuleKind::HeatShield => "SHIELD",
        }
    }

    /// Dry mass of the module, including its empty tank/structure.
    pub fn mass_t(self) -> f32 {
        match self {
            ModuleKind::Engine => 2.5,
            ModuleKind::Fuel => 0.7,
            ModuleKind::LifeSupport => 1.4,
            ModuleKind::Cargo => 0.9,
            ModuleKind::Drill => 3.4,
            ModuleKind::Lab => 2.2,
            ModuleKind::HeatShield => 2.6,
        }
    }

    pub fn cost(self) -> f32 {
        match self {
            ModuleKind::Engine => 26.0,
            ModuleKind::Fuel => 14.0,
            ModuleKind::LifeSupport => 24.0,
            ModuleKind::Cargo => 12.0,
            ModuleKind::Drill => 38.0,
            ModuleKind::Lab => 42.0,
            ModuleKind::HeatShield => 30.0,
        }
    }

    /// Only one of these is meaningful per hull; extra copies are rejected.
    pub fn is_unique(self) -> bool {
        matches!(
            self,
            ModuleKind::Drill | ModuleKind::Lab | ModuleKind::HeatShield
        )
    }
}

impl Default for ModuleKind {
    fn default() -> Self {
        ModuleKind::Engine
    }
}

/// One concrete ship blueprint. `stats()` is always derived, never stored, so
/// a design can never report stale mass or delta-v after edits.
#[derive(Clone, Debug, PartialEq)]
pub struct ShipDesign {
    pub id: u64,
    pub name: String,
    pub class: ShipClass,
    pub modules: Vec<ModuleKind>,
    /// Village that owns the blueprint. Blueprints are local technology.
    pub tribe: String,
    pub created_year: f64,
}

impl ShipDesign {
    pub fn new(
        id: u64,
        name: impl Into<String>,
        class: ShipClass,
        modules: Vec<ModuleKind>,
        tribe: impl Into<String>,
        created_year: f64,
    ) -> Self {
        Self {
            id,
            name: name.into(),
            class,
            modules,
            tribe: tribe.into(),
            created_year,
        }
    }

    pub fn standard(class: ShipClass, tribe: impl Into<String>, year: f64) -> Self {
        Self::new(
            0,
            format!("{} Standard", class.name()),
            class,
            class.standard_modules(),
            tribe,
            year,
        )
    }

    pub fn module_count(&self, kind: ModuleKind) -> usize {
        self.modules.iter().filter(|m| **m == kind).count()
    }

    pub fn has(&self, kind: ModuleKind) -> bool {
        self.modules.contains(&kind)
    }

    /// Physical and economic envelope of this exact module list.
    pub fn stats(&self) -> ShipStats {
        let class = self.class;
        let mut dry = class.hull_mass_t();
        let mut module_cost = 0.0;
        let mut fuel_modules = 0usize;
        let mut engine_count = 0usize;
        let mut life_support = 0usize;
        let mut cargo_modules = 0usize;
        for m in &self.modules {
            dry += m.mass_t();
            module_cost += m.cost();
            match m {
                ModuleKind::Engine => engine_count += 1,
                ModuleKind::Fuel => fuel_modules += 1,
                ModuleKind::LifeSupport => life_support += 1,
                ModuleKind::Cargo => cargo_modules += 1,
                _ => {}
            }
        }
        dry = dry.max(0.1);
        let fuel_mass_t = fuel_modules as f32 * FUEL_PER_TANK_T;
        let wet_mass_t = dry + fuel_mass_t;
        let exhaust_kms = engine_count as f32 * ENGINE_EXHAUST_KMS;
        let delta_v_kms = if wet_mass_t > dry && exhaust_kms > 0.0 {
            exhaust_kms * (wet_mass_t / dry).ln()
        } else {
            0.0
        };
        let cargo_t = class.base_cargo_t() + cargo_modules as f32 * 6.0;
        let crew_capacity = class.base_crew() + life_support * 4;
        let life_support_units = life_support as f32 * 20.0 + crew_capacity as f32 * 1.5;
        let heat_shield = self.has(ModuleKind::HeatShield);
        let reusable = class != ShipClass::Probe && heat_shield && engine_count >= 2;
        let construction_materials = class.hull_cost() + module_cost + dry * 1.5;
        let construction_days = 5.0 + dry * 1.1 + self.modules.len() as f32 * 1.5;
        let maintenance_per_day =
            0.0004 + dry * 0.00011 + engine_count as f32 * 0.0002 + if reusable { 0.00008 } else { 0.0 };
        ShipStats {
            class,
            module_count: self.modules.len(),
            dry_mass_t: dry,
            fuel_mass_t,
            wet_mass_t,
            delta_v_kms,
            cargo_t,
            crew_capacity,
            life_support_units,
            science: self.module_count(ModuleKind::Lab) as f32 * 4.0,
            mining_units_per_day: self.module_count(ModuleKind::Drill) as f32 * 0.9,
            engine_count,
            fuel_modules,
            has_drill: self.has(ModuleKind::Drill),
            has_lab: self.has(ModuleKind::Lab),
            has_heat_shield: heat_shield,
            reusable,
            construction_materials,
            construction_days,
            maintenance_per_day,
        }
    }

    /// Delta-v with a cargo load added to the dry mass. This is the figure a
    /// mission must actually meet: cargo does not vanish in transit.
    pub fn delta_v_with_cargo(&self, cargo_t: f32) -> f32 {
        let stats = self.stats();
        let cargo = cargo_t.max(0.0);
        let empty = stats.dry_mass_t + cargo;
        let full = stats.wet_mass_t + cargo;
        if full > empty && stats.engine_count > 0 {
            stats.engine_count as f32 * ENGINE_EXHAUST_KMS * (full / empty).ln()
        } else {
            0.0
        }
    }

    /// Reject designs that could never fly. Returns the first concrete reason.
    pub fn validate(&self) -> Result<(), String> {
        if self.modules.len() > self.class.slots() {
            return Err(format!(
                "{} hull has {} slots but the design fits {} modules",
                self.class.name(),
                self.class.slots(),
                self.modules.len()
            ));
        }
        if !self.has(ModuleKind::Engine) {
            return Err("design has no engine".to_string());
        }
        if !self.has(ModuleKind::Fuel) {
            return Err("design has no fuel tank".to_string());
        }
        for kind in ModuleKind::ALL {
            if kind.is_unique() && self.module_count(kind) > 1 {
                return Err(format!("only one {} module is allowed", kind.name()));
            }
        }
        if self.class.is_crewed() && !self.has(ModuleKind::LifeSupport) {
            return Err(format!(
                "{} hull carries crew but has no life-support module",
                self.class.name()
            ));
        }
        Ok(())
    }

    /// Check this exact hull against a mission's physical requirements.
    pub fn mission_fit(&self, req: &MissionRequirements) -> MissionFit {
        let stats = self.stats();
        let available = self.delta_v_with_cargo(req.cargo_tons);
        let reserve = surface_reserve(req.gravity_g, req.atmosphere);
        let required = req.delta_v_kms.max(0.0) + reserve;
        let mut blockers: Vec<String> = Vec::new();
        let mut warnings: Vec<String> = Vec::new();
        let mut failure: Option<FailureMode> = None;

        let mut fail = |mode: FailureMode, text: String| {
            if failure.is_none() {
                failure = Some(mode);
            }
            blockers.push(text);
        };

        if stats.engine_count == 0 {
            fail(
                FailureMode::NoEngine,
                "design has no engine, so it cannot leave Earth".to_string(),
            );
        } else if available + 1e-3 < required {
            fail(
                FailureMode::InsufficientDeltaV,
                format!(
                    "needs {:.1} km/s (incl. {:.1} reserve), design delivers {:.1}",
                    required, reserve, available
                ),
            );
        }
        if req.crew > stats.crew_capacity {
            fail(
                FailureMode::LifeSupport,
                format!(
                    "needs {} crew, design berths {}",
                    req.crew, stats.crew_capacity
                ),
            );
        }
        if req.cargo_tons > stats.cargo_t + 1e-3 {
            fail(
                FailureMode::CargoOverload,
                format!(
                    "needs {:.1} t cargo, design holds {:.1} t",
                    req.cargo_tons, stats.cargo_t
                ),
            );
        }
        if req.kind == MissionKind::AsteroidMine && !stats.has_drill {
            fail(
                FailureMode::MissingDrill,
                "belt mining requires a drill rig module".to_string(),
            );
        }
        if req.kind == MissionKind::GasGiantStation && !stats.has_lab {
            fail(
                FailureMode::MissingLab,
                "orbital habitat work requires a lab module".to_string(),
            );
        }
        if req.atmosphere && !stats.has_heat_shield {
            fail(
                FailureMode::HeatShield,
                "atmospheric landing requires a heat shield".to_string(),
            );
        }

        if required > 0.0 && available < required * 1.10 && available >= required {
            warnings.push("delta-v margin below 10%".to_string());
        }
        if !stats.reusable {
            warnings.push("expendable hull: lost after the mission".to_string());
        }
        if stats.engine_count == 1 {
            warnings.push("single engine: no engine-out redundancy".to_string());
        }
        if req.crew > 0 && !self.has(ModuleKind::LifeSupport) {
            warnings.push("no life-support module: short missions only".to_string());
        }
        if req.gravity_g > 1.2 && stats.engine_count < 2 {
            warnings.push("low thrust for a high-gravity landing".to_string());
        }

        MissionFit {
            ready: blockers.is_empty(),
            failure,
            blockers,
            warnings,
            required_delta_v_kms: required,
            available_delta_v_kms: available,
            delta_v_margin: available - required,
            cargo_used_t: req.cargo_tons,
            cargo_capacity_t: stats.cargo_t,
            crew: req.crew,
            crew_capacity: stats.crew_capacity,
            reusable: stats.reusable,
            recovery: if stats.reusable {
                Recovery::Reusable
            } else {
                Recovery::Expendable
            },
        }
    }
}

/// Derived physical envelope. Never persisted; recomputed from modules.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShipStats {
    pub class: ShipClass,
    pub module_count: usize,
    pub dry_mass_t: f32,
    pub fuel_mass_t: f32,
    pub wet_mass_t: f32,
    pub delta_v_kms: f32,
    pub cargo_t: f32,
    pub crew_capacity: usize,
    pub life_support_units: f32,
    pub science: f32,
    pub mining_units_per_day: f32,
    pub engine_count: usize,
    pub fuel_modules: usize,
    pub has_drill: bool,
    pub has_lab: bool,
    pub has_heat_shield: bool,
    pub reusable: bool,
    pub construction_materials: f32,
    pub construction_days: f32,
    pub maintenance_per_day: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MissionRequirements {
    pub kind: MissionKind,
    pub target_name: String,
    pub delta_v_kms: f32,
    pub crew: usize,
    pub cargo_tons: f32,
    pub atmosphere: bool,
    pub gravity_g: f32,
}

impl MissionRequirements {
    pub fn new(
        kind: MissionKind,
        target_name: impl Into<String>,
        delta_v_kms: f32,
        crew: usize,
        cargo_tons: f32,
        atmosphere: bool,
        gravity_g: f32,
    ) -> Self {
        Self {
            kind,
            target_name: target_name.into(),
            delta_v_kms: delta_v_kms.max(0.0),
            crew,
            cargo_tons: cargo_tons.max(0.0),
            atmosphere,
            gravity_g: gravity_g.max(0.0),
        }
    }

    /// Convert the mission's supply/equipment units to real tonnes using the
    /// same 35/30 units-per-tonne scale as the travel planner.
    pub fn cargo_tons_for(supplies: f32, equipment: f32) -> f32 {
        (supplies / 35.0 + equipment / 30.0).max(0.0)
    }

    pub fn reserve_delta_v(&self) -> f32 {
        surface_reserve(self.gravity_g, self.atmosphere)
    }
}

/// Powered descent and ascent budget for a body. Vacuum airless worlds are
/// cheap; thick atmospheres and high gravity demand a heat shield and more
/// delta-v.
pub fn surface_reserve(gravity_g: f32, atmosphere: bool) -> f32 {
    let g = gravity_g.max(0.0);
    1.5 + g * 1.2 + if atmosphere { 1.2 } else { 0.3 }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureMode {
    NoEngine,
    InsufficientDeltaV,
    LifeSupport,
    CargoOverload,
    MissingDrill,
    MissingLab,
    HeatShield,
}

impl FailureMode {
    pub fn name(self) -> &'static str {
        match self {
            FailureMode::NoEngine => "No engine",
            FailureMode::InsufficientDeltaV => "Insufficient delta-v",
            FailureMode::LifeSupport => "Life-support shortfall",
            FailureMode::CargoOverload => "Cargo overload",
            FailureMode::MissingDrill => "Missing drill",
            FailureMode::MissingLab => "Missing lab",
            FailureMode::HeatShield => "Missing heat shield",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recovery {
    Reusable,
    Expendable,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MissionFit {
    pub ready: bool,
    pub failure: Option<FailureMode>,
    pub blockers: Vec<String>,
    pub warnings: Vec<String>,
    pub required_delta_v_kms: f32,
    pub available_delta_v_kms: f32,
    pub delta_v_margin: f32,
    pub cargo_used_t: f32,
    pub cargo_capacity_t: f32,
    pub crew: usize,
    pub crew_capacity: usize,
    pub reusable: bool,
    pub recovery: Recovery,
}

impl MissionFit {
    /// First physical reason the mission cannot fly, in player-facing form.
    pub fn primary_blocker(&self) -> Option<&str> {
        self.blockers.first().map(|s| s.as_str())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HullStatus {
    Building,
    Ready,
    Deployed,
    Grounded,
    Lost,
    Retired,
}

impl HullStatus {
    pub fn name(self) -> &'static str {
        match self {
            HullStatus::Building => "Building",
            HullStatus::Ready => "Ready",
            HullStatus::Deployed => "Deployed",
            HullStatus::Grounded => "Grounded",
            HullStatus::Lost => "Lost",
            HullStatus::Retired => "Retired",
        }
    }

    pub fn is_available(self) -> bool {
        self == HullStatus::Ready
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ShipHull {
    pub id: u64,
    pub design_id: u64,
    pub name: String,
    pub tribe: String,
    pub status: HullStatus,
    pub built_year: f64,
    pub missions: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BuildOrder {
    pub id: u64,
    pub hull_id: u64,
    pub design_id: u64,
    pub tribe: String,
    pub remaining_days: f32,
    pub total_days: f32,
    pub materials_paid: f32,
    pub started_year: f64,
}

impl BuildOrder {
    pub fn progress(&self) -> f32 {
        if self.total_days <= 0.0 {
            1.0
        } else {
            (1.0 - self.remaining_days / self.total_days).clamp(0.0, 1.0)
        }
    }
}

#[derive(Debug, PartialEq)]
pub enum YardError {
    UnknownDesign(u64),
    InvalidDesign(String),
    NoMaterials { needed: f32, available: f32 },
    NoHull(u64),
}

impl std::fmt::Display for YardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            YardError::UnknownDesign(id) => write!(f, "unknown ship design {id}"),
            YardError::InvalidDesign(reason) => f.write_str(reason),
            YardError::NoMaterials { needed, available } => write!(
                f,
                "ship construction needs {:.0} materials, only {:.0} available",
                needed, available
            ),
            YardError::NoHull(id) => write!(f, "no ready hull {id}"),
        }
    }
}

impl std::error::Error for YardError {}

/// All ship blueprints, hulls and construction orders for a world. This is
/// plain data: the owner (`SpaceProgram`) advances it in `step`.
#[derive(Clone, Debug, Default)]
pub struct ShipYard {
    pub designs: Vec<ShipDesign>,
    pub orders: Vec<BuildOrder>,
    pub hulls: Vec<ShipHull>,
    pub next_design_id: u64,
    pub next_hull_id: u64,
    pub next_order_id: u64,
}

impl ShipYard {
    pub fn new() -> Self {
        Self {
            designs: Vec::new(),
            orders: Vec::new(),
            hulls: Vec::new(),
            next_design_id: 1,
            next_hull_id: 1,
            next_order_id: 1,
        }
    }

    /// Add a validated blueprint. Identical blueprints owned by the same tribe
    /// are reused so UI button mashing does not create duplicates.
    pub fn add_design(&mut self, design: ShipDesign) -> Result<u64, YardError> {
        design
            .validate()
            .map_err(YardError::InvalidDesign)?;
        if let Some(existing) = self.designs.iter().find(|d| {
            d.tribe == design.tribe && d.class == design.class && d.modules == design.modules
        }) {
            return Ok(existing.id);
        }
        let id = self.next_design_id.max(1);
        self.next_design_id = id + 1;
        let mut stored = design;
        stored.id = id;
        self.designs.push(stored);
        Ok(id)
    }

    pub fn ensure_standard_design(
        &mut self,
        class: ShipClass,
        tribe: &str,
        year: f64,
    ) -> Result<u64, YardError> {
        if let Some(existing) = self
            .designs
            .iter()
            .find(|d| d.tribe == tribe && d.class == class && d.modules == class.standard_modules())
        {
            return Ok(existing.id);
        }
        self.add_design(ShipDesign::standard(class, tribe, year))
    }

    pub fn design(&self, id: u64) -> Option<&ShipDesign> {
        self.designs.iter().find(|d| d.id == id)
    }

    pub fn design_mut(&mut self, id: u64) -> Option<&mut ShipDesign> {
        self.designs.iter_mut().find(|d| d.id == id)
    }

    /// Queue one hull. The full material cost is paid up front, so a queued
    /// ship can never be finished for free if the treasury is raided later.
    pub fn queue_build(
        &mut self,
        tribe: &mut Tribe,
        design_id: u64,
        year: f64,
    ) -> Result<u64, YardError> {
        let design = self
            .design(design_id)
            .ok_or(YardError::UnknownDesign(design_id))?
            .clone();
        design
            .validate()
            .map_err(YardError::InvalidDesign)?;
        let stats = design.stats();
        let available = tribe.materials_available();
        if available + 1e-3 < stats.construction_materials {
            return Err(YardError::NoMaterials {
                needed: stats.construction_materials,
                available,
            });
        }
        tribe.materials = (tribe.materials - stats.construction_materials).max(0.0);

        let hull_id = self.next_hull_id.max(1);
        self.next_hull_id = hull_id + 1;
        let order_id = self.next_order_id.max(1);
        self.next_order_id = order_id + 1;
        let hull = ShipHull {
            id: hull_id,
            design_id,
            name: format!("{}-{:02}", design.name, hull_id),
            tribe: tribe.name.clone(),
            status: HullStatus::Building,
            built_year: year,
            missions: 0,
        };
        self.hulls.push(hull);
        self.orders.push(BuildOrder {
            id: order_id,
            hull_id,
            design_id,
            tribe: tribe.name.clone(),
            remaining_days: stats.construction_days,
            total_days: stats.construction_days,
            materials_paid: stats.construction_materials,
            started_year: year,
        });
        Ok(hull_id)
    }

    /// Immediate mobilization used by the legacy automatic program: the same
    /// real hull and the same real material cost, delivered without waiting in
    /// the queue. It is never free, and it still needs a rounding yard check.
    pub fn mobilize(
        &mut self,
        tribe: &mut Tribe,
        design_id: u64,
        year: f64,
    ) -> Result<u64, YardError> {
        let design = self
            .design(design_id)
            .ok_or(YardError::UnknownDesign(design_id))?
            .clone();
        design
            .validate()
            .map_err(YardError::InvalidDesign)?;
        let stats = design.stats();
        let available = tribe.materials_available();
        if available + 1e-3 < stats.construction_materials {
            return Err(YardError::NoMaterials {
                needed: stats.construction_materials,
                available,
            });
        }
        tribe.materials = (tribe.materials - stats.construction_materials).max(0.0);
        let hull_id = self.next_hull_id.max(1);
        self.next_hull_id = hull_id + 1;
        self.hulls.push(ShipHull {
            id: hull_id,
            design_id,
            name: format!("{}-{:02}", design.name, hull_id),
            tribe: tribe.name.clone(),
            status: HullStatus::Ready,
            built_year: year,
            missions: 0,
        });
        Ok(hull_id)
    }

    /// Advance construction. Completions are returned as player-facing lines
    /// in order id order, so the same inputs always produce the same output.
    pub fn step(&mut self, dt_days: f32, year: f64) -> Vec<String> {
        let mut completed: Vec<u64> = Vec::new();
        let dt = dt_days.max(0.0);
        for order in &mut self.orders {
            if order.remaining_days > 0.0 {
                order.remaining_days = (order.remaining_days - dt).max(0.0);
                if order.remaining_days <= 0.0 {
                    completed.push(order.hull_id);
                }
            }
        }
        completed.sort_unstable();
        let mut lines = Vec::new();
        for hull_id in completed {
            if let Some(hull) = self.hulls.iter_mut().find(|h| h.id == hull_id) {
                hull.status = HullStatus::Ready;
                hull.built_year = year;
                lines.push(format!("Hull '{}' completed", hull.name));
            }
        }
        self.orders.retain(|o| o.remaining_days > 0.0);
        lines
    }

    pub fn ready_hulls_for<'a>(
        &'a self,
        tribe: &'a str,
        design_id: u64,
    ) -> impl Iterator<Item = &'a ShipHull> + 'a {
        self.hulls.iter().filter(move |h| {
            h.tribe == tribe && h.design_id == design_id && h.status.is_available()
        })
    }

    pub fn any_ready_hull(&self, tribe: &str, design_id: u64) -> Option<&ShipHull> {
        self.hulls.iter().find(|h| {
            h.tribe == tribe && h.design_id == design_id && h.status.is_available()
        })
    }

    pub fn ready_count(&self, tribe: &str) -> usize {
        self.hulls
            .iter()
            .filter(|h| h.tribe == tribe && h.status.is_available())
            .count()
    }

    pub fn hull(&self, id: u64) -> Option<&ShipHull> {
        self.hulls.iter().find(|h| h.id == id)
    }

    /// Mark a hull as launched. Returns its design id.
    pub fn deploy_hull(&mut self, hull_id: u64) -> Result<u64, YardError> {
        let hull = self
            .hulls
            .iter_mut()
            .find(|h| h.id == hull_id)
            .ok_or(YardError::NoHull(hull_id))?;
        if !hull.status.is_available() {
            return Err(YardError::NoHull(hull_id));
        }
        hull.status = HullStatus::Deployed;
        hull.missions += 1;
        Ok(hull.design_id)
    }

    /// Resolve a deployed hull after arrival. Reusable hulls return to the
    /// pool; expendable hulls are lost. A failed mission always loses the hull.
    pub fn settle_hull(&mut self, hull_id: u64, mission_succeeded: bool) {
        let design_id = self.hulls.iter().find(|h| h.id == hull_id).map(|h| h.design_id);
        let reusable = design_id
            .and_then(|id| self.design(id))
            .map(|d| d.stats().reusable)
            .unwrap_or(false);
        let Some(hull) = self.hulls.iter_mut().find(|h| h.id == hull_id) else {
            return;
        };
        if !mission_succeeded {
            hull.status = HullStatus::Lost;
            return;
        }
        hull.status = if reusable {
            HullStatus::Ready
        } else {
            HullStatus::Lost
        };
    }

    /// Daily upkeep on every ready or deployed hull. A village that cannot pay
    /// grounds its ships instead of flying them for free.
    pub fn charge_maintenance(&mut self, civ: &mut CivilizationSystem, dt_days: f32) -> usize {
        let dt = dt_days.max(0.0);
        if dt <= 0.0 {
            return 0;
        }
        let mut charges: Vec<(u64, String, f32)> = Vec::new();
        for hull in &self.hulls {
            if !matches!(hull.status, HullStatus::Ready | HullStatus::Deployed) {
                continue;
            }
            let Some(design) = self.design(hull.design_id) else {
                continue;
            };
            charges.push((
                hull.id,
                hull.tribe.clone(),
                design.stats().maintenance_per_day * dt,
            ));
        }
        let mut grounded = 0;
        for (hull_id, tribe_name, cost) in charges {
            let Some(tribe) = civ.tribes.iter_mut().find(|t| t.name == tribe_name) else {
                continue;
            };
            if tribe.materials + 1e-4 >= cost {
                tribe.materials = (tribe.materials - cost).max(0.0);
            } else {
                if let Some(hull) = self.hulls.iter_mut().find(|h| h.id == hull_id) {
                    if hull.status == HullStatus::Ready {
                        hull.status = HullStatus::Grounded;
                        grounded += 1;
                    }
                }
            }
        }
        grounded
    }

    /// Repair a grounded hull by paying one day of upkeep worth of materials.
    pub fn reground_hull(&mut self, tribe: &mut Tribe, hull_id: u64) -> bool {
        let Some(design_id) = self.hull(hull_id).map(|h| h.design_id) else {
            return false;
        };
        let Some(design) = self.design(design_id) else {
            return false;
        };
        let cost = design.stats().maintenance_per_day * 30.0;
        if tribe.materials + 1e-4 < cost {
            return false;
        }
        let Some(hull) = self.hulls.iter_mut().find(|h| h.id == hull_id) else {
            return false;
        };
        if hull.status != HullStatus::Grounded {
            return false;
        }
        tribe.materials = (tribe.materials - cost).max(0.0);
        hull.status = HullStatus::Ready;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::civilization::{
        Building, CultureStyle, GovType, Orientation, TechEra, TileRect, TribePolicy,
    };
    use crate::sim::social::TribeLanguage;
    use crate::sim::tech::TechState;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn test_tribe() -> Tribe {
        let mut rng = StdRng::seed_from_u64(0x5A1);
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
            tech: TechState::new(),
            era: TechEra::Aerospace,
            tools_crafted: 0,
            buildings: vec![Building::completed(
                9001,
                crate::sim::civilization::BuildingKind::Launchpad,
                TileRect::new(650, 310, 3, 3),
                Orientation::South,
            )],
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

    fn design(class: ShipClass, modules: Vec<ModuleKind>) -> ShipDesign {
        ShipDesign::new(1, "Test", class, modules, "Auria", 10.0)
    }

    #[test]
    fn mass_and_delta_v_follow_the_rocket_equation() {
        let d = design(
            ShipClass::Cargo,
            vec![
                ModuleKind::Engine,
                ModuleKind::Engine,
                ModuleKind::Fuel,
                ModuleKind::Fuel,
                ModuleKind::Cargo,
            ],
        );
        let s = d.stats();
        let expected_dry =
            ShipClass::Cargo.hull_mass_t() + 2.5 + 2.5 + 0.7 + 0.7 + 0.9;
        assert!((s.dry_mass_t - expected_dry).abs() < 1e-4);
        assert!((s.fuel_mass_t - FUEL_PER_TANK_T * 2.0).abs() < 1e-4);
        assert!((s.wet_mass_t - (expected_dry + FUEL_PER_TANK_T * 2.0)).abs() < 1e-4);
        let expected_dv = 2.0 * ENGINE_EXHAUST_KMS * (s.wet_mass_t / s.dry_mass_t).ln();
        assert!((s.delta_v_kms - expected_dv).abs() < 1e-3);
        assert!(s.delta_v_kms > 0.0);
    }

    #[test]
    fn cargo_load_reduces_available_delta_v() {
        let d = ShipDesign::standard(ShipClass::Cargo, "Auria", 0.0);
        let empty = d.delta_v_with_cargo(0.0);
        let loaded = d.delta_v_with_cargo(20.0);
        assert!(loaded < empty);
        assert!((empty - d.stats().delta_v_kms).abs() < 1e-3);
    }

    #[test]
    fn each_module_changes_the_real_stat_it_claims() {
        let base = design(
            ShipClass::Crew,
            vec![ModuleKind::Engine, ModuleKind::Fuel, ModuleKind::LifeSupport],
        );
        let base_stats = base.stats();

        let mut more_cargo = base.clone();
        more_cargo.modules.push(ModuleKind::Cargo);
        assert!(more_cargo.stats().cargo_t > base_stats.cargo_t);

        let mut more_crew = base.clone();
        more_crew.modules.push(ModuleKind::LifeSupport);
        assert_eq!(
            more_crew.stats().crew_capacity,
            base_stats.crew_capacity + 4
        );

        let mut drill = base.clone();
        drill.modules.push(ModuleKind::Drill);
        assert!(drill.stats().has_drill);
        assert!(drill.stats().mining_units_per_day > 0.0);

        let mut lab = base.clone();
        lab.modules.push(ModuleKind::Lab);
        assert!(lab.stats().has_lab);
        assert!(lab.stats().science > 0.0);

        let mut shield = base.clone();
        shield.modules.push(ModuleKind::HeatShield);
        assert!(shield.stats().has_heat_shield);
        let mut shielded_long = shield.clone();
        shielded_long.modules.push(ModuleKind::Engine);
        assert!(shielded_long.stats().reusable);

        let mut more_fuel = base.clone();
        more_fuel.modules.push(ModuleKind::Fuel);
        assert!(more_fuel.stats().delta_v_kms > base_stats.delta_v_kms);
    }

    #[test]
    fn design_validation_rejects_unflyable_hulls() {
        let no_engine = design(ShipClass::Cargo, vec![ModuleKind::Fuel]);
        assert!(no_engine.validate().is_err());
        let no_tank = design(ShipClass::Cargo, vec![ModuleKind::Engine]);
        assert!(no_tank.validate().is_err());
        let too_many = design(
            ShipClass::Probe,
            vec![
                ModuleKind::Engine,
                ModuleKind::Fuel,
                ModuleKind::Lab,
                ModuleKind::Lab,
                ModuleKind::Fuel,
            ],
        );
        assert!(too_many.validate().is_err());
        let duplicate_drill = design(
            ShipClass::Miner,
            vec![
                ModuleKind::Engine,
                ModuleKind::Fuel,
                ModuleKind::Drill,
                ModuleKind::Drill,
            ],
        );
        assert!(duplicate_drill.validate().is_err());
        assert!(ShipDesign::standard(ShipClass::Cargo, "Auria", 0.0)
            .validate()
            .is_ok());
    }

    #[test]
    fn mission_fit_checks_crew_cargo_and_special_modules() {
        let crew = ShipDesign::standard(ShipClass::Crew, "Auria", 0.0);
        let good = MissionRequirements::new(
            MissionKind::MarsColony,
            "Mars",
            18.0,
            10,
            8.0,
            true,
            0.38,
        );
        let fit = crew.mission_fit(&good);
        assert!(fit.ready, "blockers: {:?}", fit.blockers);
        assert_eq!(fit.recovery, Recovery::Reusable);

        let too_many_crew = MissionRequirements::new(
            MissionKind::MarsColony,
            "Mars",
            18.0,
            30,
            8.0,
            true,
            0.38,
        );
        let fit = crew.mission_fit(&too_many_crew);
        assert!(!fit.ready);
        assert_eq!(fit.failure, Some(FailureMode::LifeSupport));

        let too_much_cargo = MissionRequirements::new(
            MissionKind::SupplyRun,
            "Mars",
            18.0,
            4,
            25.5,
            true,
            0.38,
        );
        let cargo = ShipDesign::standard(ShipClass::Cargo, "Auria", 0.0);
        assert_eq!(
            cargo.mission_fit(&too_much_cargo).failure,
            Some(FailureMode::CargoOverload)
        );

        let miner = ShipDesign::standard(ShipClass::Miner, "Auria", 0.0);
        let mut mining = MissionRequirements::new(
            MissionKind::AsteroidMine,
            "Belt",
            22.0,
            4,
            6.0,
            false,
            0.05,
        );
        assert!(miner.mission_fit(&mining).ready);
        mining.kind = MissionKind::AsteroidMine;
        let no_drill = ShipDesign::standard(ShipClass::Cargo, "Auria", 0.0);
        assert_eq!(
            no_drill.mission_fit(&mining).failure,
            Some(FailureMode::MissingDrill)
        );

        let habitat = MissionRequirements::new(
            MissionKind::GasGiantStation,
            "Jupiter",
            20.0,
            4,
            6.0,
            true,
            2.5,
        );
        assert_eq!(
            ShipDesign::standard(ShipClass::Cargo, "Auria", 0.0)
                .mission_fit(&habitat)
                .failure,
            Some(FailureMode::MissingLab)
        );

        let atmo = MissionRequirements::new(
            MissionKind::BodyOutpost,
            "Venus",
            16.0,
            4,
            2.0,
            true,
            0.9,
        );
        let no_shield = design(
            ShipClass::Crew,
            vec![
                ModuleKind::Engine,
                ModuleKind::Engine,
                ModuleKind::Fuel,
                ModuleKind::Fuel,
                ModuleKind::LifeSupport,
            ],
        );
        assert_eq!(
            no_shield.mission_fit(&atmo).failure,
            Some(FailureMode::HeatShield)
        );
        let shielded = ShipDesign::standard(ShipClass::Crew, "Auria", 0.0);
        assert!(shielded.mission_fit(&atmo).ready);
    }

    #[test]
    fn insufficient_delta_v_is_the_first_failure() {
        let short = design(
            ShipClass::Crew,
            vec![
                ModuleKind::Engine,
                ModuleKind::Fuel,
                ModuleKind::LifeSupport,
                ModuleKind::HeatShield,
            ],
        );
        let outer = MissionRequirements::new(
            MissionKind::GasGiantStation,
            "Neptune",
            90.0,
            4,
            2.0,
            false,
            1.1,
        );
        let fit = short.mission_fit(&outer);
        assert!(!fit.ready);
        assert_eq!(fit.failure, Some(FailureMode::InsufficientDeltaV));
        assert!(fit.delta_v_margin < 0.0);
    }

    #[test]
    fn construction_cost_and_time_scale_with_real_mass() {
        let small = ShipDesign::standard(ShipClass::Probe, "Auria", 0.0);
        let large = ShipDesign::standard(ShipClass::Tanker, "Auria", 0.0);
        let small_stats = small.stats();
        let large_stats = large.stats();
        assert!(large_stats.construction_materials > small_stats.construction_materials);
        assert!(large_stats.construction_days > small_stats.construction_days);
        let expected_days =
            5.0 + small_stats.dry_mass_t * 1.1 + small.modules.len() as f32 * 1.5;
        assert!((small_stats.construction_days - expected_days).abs() < 1e-4);
        assert!(large_stats.maintenance_per_day > 0.0);
    }

    #[test]
    fn build_queue_charges_materials_and_completes_deterministically() {
        let mut tribe = test_tribe();
        let mut yard = ShipYard::new();
        let id = yard
            .ensure_standard_design(ShipClass::Cargo, &tribe.name.clone(), 5.0)
            .expect("design");
        let stats = yard.design(id).unwrap().stats();
        let before = tribe.materials;
        let hull_id = yard.queue_build(&mut tribe, id, 5.0).expect("queue");
        assert!((before - tribe.materials - stats.construction_materials).abs() < 1e-3);
        assert_eq!(yard.hull(hull_id).unwrap().status, HullStatus::Building);
        assert!(yard.any_ready_hull(&tribe.name, id).is_none());

        let lines = yard.step(stats.construction_days * 0.5, 6.0);
        assert!(lines.is_empty());
        assert_eq!(yard.hull(hull_id).unwrap().status, HullStatus::Building);
        let lines = yard.step(stats.construction_days, 7.0);
        assert_eq!(lines.len(), 1);
        assert_eq!(yard.hull(hull_id).unwrap().status, HullStatus::Ready);
        assert!(yard.any_ready_hull(&tribe.name, id).is_some());
        assert!(yard.orders.is_empty());
    }

    #[test]
    fn queue_rejects_when_the_treasury_cannot_pay() {
        let mut tribe = test_tribe();
        tribe.materials = 3.0;
        let mut yard = ShipYard::new();
        let id = yard
            .ensure_standard_design(ShipClass::Tanker, &tribe.name.clone(), 0.0)
            .unwrap();
        let err = yard.queue_build(&mut tribe, id, 0.0).unwrap_err();
        assert!(matches!(err, YardError::NoMaterials { .. }));
        assert!(yard.hulls.is_empty(), "failed queue must not create a hull");
    }

    #[test]
    fn reusable_hulls_return_and_expendable_hulls_are_lost() {
        let mut yard = ShipYard::new();
        let reusable = yard
            .ensure_standard_design(ShipClass::Crew, "Auria", 0.0)
            .unwrap();
        let expendable = yard
            .ensure_standard_design(ShipClass::Cargo, "Auria", 0.0)
            .unwrap();
        assert!(yard.design(reusable).unwrap().stats().reusable);
        assert!(!yard.design(expendable).unwrap().stats().reusable);

        let mut tribe = test_tribe();
        let h1 = yard.queue_build(&mut tribe, reusable, 0.0).unwrap();
        let h2 = yard.queue_build(&mut tribe, expendable, 0.0).unwrap();
        yard.step(10_000.0, 100.0);
        yard.deploy_hull(h1).unwrap();
        yard.deploy_hull(h2).unwrap();
        yard.settle_hull(h1, true);
        yard.settle_hull(h2, true);
        assert_eq!(yard.hull(h1).unwrap().status, HullStatus::Ready);
        assert_eq!(yard.hull(h2).unwrap().status, HullStatus::Lost);
        assert_eq!(yard.hull(h1).unwrap().missions, 1);
    }

    #[test]
    fn same_design_always_yields_the_same_stats() {
        let a = ShipDesign::standard(ShipClass::Miner, "Auria", 3.0);
        let b = ShipDesign::standard(ShipClass::Miner, "Auria", 3.0);
        let sa = a.stats();
        let sb = b.stats();
        assert_eq!(sa.dry_mass_t.to_bits(), sb.dry_mass_t.to_bits());
        assert_eq!(sa.delta_v_kms.to_bits(), sb.delta_v_kms.to_bits());
        assert_eq!(
            sa.construction_materials.to_bits(),
            sb.construction_materials.to_bits()
        );
        assert_eq!(
            sa.construction_days.to_bits(),
            sb.construction_days.to_bits()
        );
        assert_eq!(a.mission_fit(&MissionRequirements::new(
            MissionKind::AsteroidMine, "Belt", 20.0, 4, 5.0, false, 0.05
        )).blockers,
        b.mission_fit(&MissionRequirements::new(
            MissionKind::AsteroidMine, "Belt", 20.0, 4, 5.0, false, 0.05
        )).blockers);
    }

    #[test]
    fn standard_classes_have_their_documented_roles() {
        assert_eq!(ShipClass::for_mission(MissionKind::AsteroidMine), ShipClass::Miner);
        assert_eq!(
            ShipClass::for_mission(MissionKind::GasGiantStation),
            ShipClass::Tanker
        );
        assert_eq!(
            ShipClass::for_mission(MissionKind::SupplyRun),
            ShipClass::Cargo
        );
        assert_eq!(
            ShipClass::for_mission(MissionKind::MoonOutpost),
            ShipClass::Crew
        );
        for class in ShipClass::ALL {
            let d = ShipDesign::standard(class, "Auria", 0.0);
            assert!(d.validate().is_ok(), "{} standard invalid: {:?}", class.name(), d.validate());
            assert!(d.stats().delta_v_kms > 0.0, "{} has no delta-v", class.name());
        }
    }
}
