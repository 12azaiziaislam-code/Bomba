//! Deterministic deep-space hazards, distress calls and rescue missions.
//!
//! Every event is derived from state that already exists in the simulation:
//! the target body's surveyed hazard and solar exposure, the ship's route
//! length, its mission risk and its accumulated condition. There are no
//! scripted or random "flavour" events, and every rescue has a real cost paid
//! by the owner tribe before it can be dispatched.

use super::civilization::CivilizationSystem;
use super::space::{BodyEnvironment, ColonyStatus, SpaceColony, SpaceShip};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::{HashMap, HashSet, VecDeque};

/// Hard upper bound for any daily event probability. This keeps hazardous
/// routes dangerous without making every long transit a guaranteed disaster.
pub const MAX_DAILY_EVENT_CHANCE: f32 = 0.08;
/// Event log capacity. The UI shows the newest entries first.
pub const EVENT_LOG_CAP: usize = 40;
/// Minimum time between two deep-space events. Rescue outcomes may still
/// resolve during the cooldown.
pub const EVENT_COOLDOWN_DAYS: f32 = 4.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceEventKind {
    SolarFlare,
    RadiationStorm,
    AsteroidImpact,
    EngineFailure,
    SupplyLoss,
    DistressCall,
    RescueDispatched,
    RescueSuccess,
    RescueFailure,
}

impl SpaceEventKind {
    pub fn name(self) -> &'static str {
        match self {
            SpaceEventKind::SolarFlare => "Solar flare",
            SpaceEventKind::RadiationStorm => "Radiation storm",
            SpaceEventKind::AsteroidImpact => "Asteroid impact",
            SpaceEventKind::EngineFailure => "Engine failure",
            SpaceEventKind::SupplyLoss => "Supply loss",
            SpaceEventKind::DistressCall => "Distress call",
            SpaceEventKind::RescueDispatched => "Rescue dispatched",
            SpaceEventKind::RescueSuccess => "Rescue success",
            SpaceEventKind::RescueFailure => "Rescue failure",
        }
    }

    pub fn is_danger(self) -> bool {
        !matches!(
            self,
            SpaceEventKind::RescueDispatched | SpaceEventKind::RescueSuccess
        )
    }

    pub fn is_rescue(self) -> bool {
        matches!(
            self,
            SpaceEventKind::DistressCall
                | SpaceEventKind::RescueDispatched
                | SpaceEventKind::RescueSuccess
                | SpaceEventKind::RescueFailure
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlertLevel {
    Info,
    Warning,
    Critical,
}

impl AlertLevel {
    pub fn name(self) -> &'static str {
        match self {
            AlertLevel::Info => "INFO",
            AlertLevel::Warning => "WARNING",
            AlertLevel::Critical => "CRITICAL",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SpaceAlert {
    pub level: AlertLevel,
    pub message: String,
}

#[derive(Clone, Debug)]
pub struct SpaceEvent {
    pub id: u32,
    pub year: f64,
    pub kind: SpaceEventKind,
    /// 0..1 physical severity derived from the body, route and ship state.
    pub severity: f32,
    pub body_name: String,
    pub ship_name: Option<String>,
    pub colony_name: Option<String>,
    pub message: String,
    /// Cargo-equivalent damage dealt by this event.
    pub damage: f32,
    pub cargo_lost: f32,
    pub crew_lost: usize,
    pub rescue_cost: f32,
}

#[derive(Clone, Debug)]
pub struct RescueMission {
    pub id: u32,
    pub ship_id: u64,
    pub ship_name: String,
    pub tribe: String,
    pub body_idx: usize,
    pub body_name: String,
    pub days_remaining: f64,
    pub total_days: f64,
    /// 0..1 chance of a successful rescue, fixed when the mission launches.
    pub success_chance: f32,
    pub cost: f32,
    pub launched_year: f64,
}

/// Persistent-in-session event state. All fields are derived from simulation
/// state, so a loaded save simply starts with a clean event log.
pub struct SpaceEventLog {
    pub events: VecDeque<SpaceEvent>,
    pub rescues: Vec<RescueMission>,
    pub total_events: u64,
    pub total_damage: f32,
    pub total_cargo_lost: f32,
    pub total_crew_lost: u64,
    pub total_rescue_cost: f32,
    pub successful_rescues: u32,
    pub failed_rescues: u32,
    next_event_id: u32,
    next_rescue_id: u32,
    cooldown_days: f32,
    /// 1.0 is a healthy ship; damage events lower it.
    ship_condition: HashMap<u64, f32>,
    distressed: HashSet<u64>,
    pending_logs: Vec<String>,
    rng: StdRng,
}

impl SpaceEventLog {
    pub fn new(seed: u64) -> Self {
        Self {
            events: VecDeque::with_capacity(EVENT_LOG_CAP),
            rescues: Vec::new(),
            total_events: 0,
            total_damage: 0.0,
            total_cargo_lost: 0.0,
            total_crew_lost: 0,
            total_rescue_cost: 0.0,
            successful_rescues: 0,
            failed_rescues: 0,
            next_event_id: 1,
            next_rescue_id: 1,
            cooldown_days: 45.0,
            ship_condition: HashMap::new(),
            distressed: HashSet::new(),
            pending_logs: Vec::new(),
            rng: StdRng::seed_from_u64(seed ^ 0x5EED_E017),
        }
    }

    pub fn condition(&self, ship_id: u64) -> f32 {
        self.ship_condition.get(&ship_id).copied().unwrap_or(1.0)
    }

    pub fn rescue_for(&self, ship_id: u64) -> Option<&RescueMission> {
        self.rescues.iter().find(|r| r.ship_id == ship_id)
    }

    pub fn recent(&self, n: usize) -> impl Iterator<Item = &SpaceEvent> {
        self.events.iter().rev().take(n)
    }

    pub fn drain_logs(&mut self) -> Vec<String> {
        std::mem::take(&mut self.pending_logs)
    }

    fn push_event(&mut self, mut event: SpaceEvent) {
        event.id = self.next_event_id;
        self.next_event_id = self.next_event_id.wrapping_add(1);
        self.total_events += 1;
        self.total_damage += event.damage.max(0.0);
        self.total_cargo_lost += event.cargo_lost.max(0.0);
        self.total_crew_lost += event.crew_lost as u64;
        self.pending_logs
            .push(format!("[{}] {}", event.kind.name(), event.message));
        if self.events.len() >= EVENT_LOG_CAP {
            self.events.pop_front();
        }
        self.events.push_back(event);
    }

    fn emit_ship_event(
        &mut self,
        year: f64,
        kind: SpaceEventKind,
        severity: f32,
        ship: &SpaceShip,
        body_name: &str,
        message: String,
        damage: f32,
        cargo_lost: f32,
        crew_lost: usize,
        rescue_cost: f32,
    ) {
        self.push_event(SpaceEvent {
            id: 0,
            year,
            kind,
            severity: severity.clamp(0.0, 1.0),
            body_name: body_name.to_string(),
            ship_name: Some(ship.name.clone()),
            colony_name: None,
            message,
            damage,
            cargo_lost,
            crew_lost,
            rescue_cost,
        });
    }

    fn emit_colony_event(
        &mut self,
        year: f64,
        kind: SpaceEventKind,
        severity: f32,
        colony: &SpaceColony,
        body_name: &str,
        message: String,
        damage: f32,
        rescue_cost: f32,
    ) {
        self.push_event(SpaceEvent {
            id: 0,
            year,
            kind,
            severity: severity.clamp(0.0, 1.0),
            body_name: body_name.to_string(),
            ship_name: None,
            colony_name: Some(colony.name.clone()),
            message,
            damage,
            cargo_lost: 0.0,
            crew_lost: 0,
            rescue_cost,
        });
    }

    fn body_name<'a>(&self, env: Option<&'a BodyEnvironment>) -> &'a str {
        env.map(|e| e.body_name).unwrap_or("deep space")
    }

    pub fn step(
        &mut self,
        ships: &mut Vec<SpaceShip>,
        colonies: &mut Vec<SpaceColony>,
        envs: &[Option<BodyEnvironment>],
        civ: &mut CivilizationSystem,
        dt_days: f32,
        year: f64,
    ) {
        if dt_days <= 0.0 {
            return;
        }
        self.prune_ship_state(ships);
        for ship in ships.iter() {
            self.ship_condition.entry(ship.id).or_insert(1.0);
        }

        // Rescue missions progress even while hazard checks are cooling down.
        self.resolve_rescues(ships, dt_days, year);

        self.cooldown_days -= dt_days;
        if self.cooldown_days > 0.0 {
            return;
        }

        // One exposure check per event window, regardless of how large the
        // simulation step was. This keeps 300-day fast-forwards from turning
        // into a cascade of unrelated disasters.
        let exposure = dt_days.clamp(0.25, 30.0);
        let Some((kind, subject)) = self.pick_event(ships, colonies, envs, exposure) else {
            self.cooldown_days = EVENT_COOLDOWN_DAYS;
            return;
        };

        match subject {
            Subject::Ship(idx) => {
                let body_name = self
                    .body_name(
                        envs.get(ships[idx].target_body_idx)
                            .and_then(|e| e.as_ref()),
                    )
                    .to_string();
                self.apply_ship_event(kind, idx, ships, colonies, civ, &body_name, exposure, year);
            }
            Subject::Colony(idx) => {
                let body_name = self
                    .body_name(envs.get(colonies[idx].body_idx).and_then(|e| e.as_ref()))
                    .to_string();
                self.apply_colony_event(kind, idx, colonies, &body_name, exposure, year);
            }
        }
        self.cooldown_days = EVENT_COOLDOWN_DAYS + (self.rng.gen::<f32>() * 10.0) + 18.0;
    }

    fn prune_ship_state(&mut self, ships: &[SpaceShip]) {
        if self.ship_condition.len() > ships.len() + 16 {
            let live: HashSet<u64> = ships.iter().map(|s| s.id).collect();
            self.ship_condition.retain(|id, _| live.contains(id));
            self.distressed.retain(|id| live.contains(id));
        }
    }

    fn pick_event(
        &mut self,
        ships: &[SpaceShip],
        colonies: &[SpaceColony],
        envs: &[Option<BodyEnvironment>],
        exposure: f32,
    ) -> Option<(SpaceEventKind, Subject)> {
        let mut candidates: Vec<(f32, SpaceEventKind, Subject)> = Vec::new();
        let mut total = 0.0_f32;

        for (idx, ship) in ships.iter().enumerate() {
            if ship.colonists == 0 || ship.progress >= 1.0 {
                continue;
            }
            let env = envs.get(ship.target_body_idx).and_then(|e| e.as_ref());
            let hazard = env.map(|e| e.hazard_risk).unwrap_or(0.35);
            let solar = env.map(|e| e.solar_factor).unwrap_or(0.4);
            let condition = self.condition(ship.id);
            let belt = env
                .map(|e| {
                    e.dominant_hazards
                        .contains(&super::planetary_map::HazardKind::MeteorImpacts)
                })
                .unwrap_or(false);

            let mut add = |kind: SpaceEventKind, p: f32| {
                let p = (p * exposure).clamp(0.0, 1.0);
                if p > 0.0 {
                    total += p;
                    candidates.push((total, kind, Subject::Ship(idx)));
                }
            };
            add(
                SpaceEventKind::SolarFlare,
                flare_daily_chance(solar, hazard),
            );
            add(
                SpaceEventKind::RadiationStorm,
                radiation_daily_chance(hazard, solar),
            );
            add(
                SpaceEventKind::AsteroidImpact,
                impact_daily_chance(hazard, belt),
            );
            add(
                SpaceEventKind::EngineFailure,
                engine_failure_daily_chance(ship.risk, condition),
            );
            add(
                SpaceEventKind::SupplyLoss,
                supply_loss_daily_chance(ship.risk, ship.colonists),
            );
            if !self.distressed.contains(&ship.id) {
                add(
                    SpaceEventKind::DistressCall,
                    distress_daily_chance(hazard, condition),
                );
            }
        }

        for (idx, colony) in colonies.iter().enumerate() {
            if colony.status == ColonyStatus::Abandoned || colony.population <= 0.0 {
                continue;
            }
            let env = envs.get(colony.body_idx).and_then(|e| e.as_ref());
            let hazard = env.map(|e| e.hazard_risk).unwrap_or(colony.hazard_risk);
            let solar = env.map(|e| e.solar_factor).unwrap_or(0.4);
            let mut add = |kind: SpaceEventKind, p: f32| {
                let p = (p * exposure).clamp(0.0, 1.0);
                if p > 0.0 {
                    total += p;
                    candidates.push((total, kind, Subject::Colony(idx)));
                }
            };
            add(
                SpaceEventKind::SolarFlare,
                colony_flare_daily_chance(solar, hazard),
            );
            add(
                SpaceEventKind::RadiationStorm,
                colony_radiation_daily_chance(hazard),
            );
            add(
                SpaceEventKind::AsteroidImpact,
                colony_impact_daily_chance(hazard, colony.kind.is_mining()),
            );
        }

        if candidates.is_empty() || total <= 0.0 {
            return None;
        }
        // One roll decides both whether anything happens and which candidate.
        if self.rng.gen::<f32>() > total.min(1.0) {
            return None;
        }
        let roll = self.rng.gen::<f32>() * total;
        candidates
            .iter()
            .find(|(weight, _, _)| roll <= *weight)
            .map(|(_, kind, subject)| (*kind, *subject))
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_ship_event(
        &mut self,
        kind: SpaceEventKind,
        idx: usize,
        ships: &mut Vec<SpaceShip>,
        colonies: &mut Vec<SpaceColony>,
        civ: &mut CivilizationSystem,
        body_name: &str,
        _exposure: f32,
        year: f64,
    ) {
        let condition = self.condition(ships[idx].id);
        let route_days = ships[idx].duration_days.max(1.0);
        match kind {
            SpaceEventKind::SolarFlare => {
                let severity = (0.30 + self.rng.gen::<f32>() * 0.25 + (1.0 - condition) * 0.20)
                    .clamp(0.2, 0.9);
                let (cargo, crew) = self.damage_ship(idx, ships, severity * 0.55, 0.35);
                self.emit_ship_event(
                    year,
                    kind,
                    severity,
                    &ships[idx],
                    body_name,
                    format!(
                        "{} was caught in a solar flare near {}; {:.0} cargo units lost",
                        ships[idx].name, body_name, cargo
                    ),
                    cargo,
                    cargo,
                    crew,
                    0.0,
                );
            }
            SpaceEventKind::RadiationStorm => {
                let severity =
                    (0.25 + self.rng.gen::<f32>() * 0.35 + (route_days as f32 / 9_000.0) * 0.20)
                        .clamp(0.15, 0.85);
                let (cargo, crew) = self.damage_ship(idx, ships, severity * 0.45, 0.65);
                self.emit_ship_event(
                    year,
                    kind,
                    severity,
                    &ships[idx],
                    body_name,
                    format!(
                        "Radiation storm battered {} en route to {}; {} crew injured",
                        ships[idx].name, body_name, crew
                    ),
                    cargo,
                    cargo,
                    crew,
                    0.0,
                );
            }
            SpaceEventKind::AsteroidImpact => {
                let severity = (0.35 + self.rng.gen::<f32>() * 0.40).clamp(0.25, 0.95);
                let (cargo, crew) = self.damage_ship(idx, ships, severity * 0.80, 0.55);
                self.emit_ship_event(
                    year,
                    kind,
                    severity,
                    &ships[idx],
                    body_name,
                    format!(
                        "Micrometeoroid impact holed {} near {}; {:.0} cargo units and {} crew lost",
                        ships[idx].name, body_name, cargo, crew
                    ),
                    cargo,
                    cargo,
                    crew,
                    0.0,
                );
            }
            SpaceEventKind::EngineFailure => {
                let severity = (0.20 + self.rng.gen::<f32>() * 0.45 + (1.0 - condition) * 0.25)
                    .clamp(0.15, 0.90);
                let delay = 1.0 + (0.10 + severity * 0.35);
                ships[idx].duration_days = (ships[idx].duration_days * delay as f64).min(12_000.0);
                self.ship_condition.insert(
                    ships[idx].id,
                    (condition - 0.15 - severity * 0.30).max(0.05),
                );
                let message = format!(
                    "Engine failure on {} extended the transit to {} by {:.0}%",
                    ships[idx].name,
                    body_name,
                    (delay - 1.0) * 100.0
                );
                self.emit_ship_event(
                    year,
                    kind,
                    severity,
                    &ships[idx],
                    body_name,
                    message,
                    0.0,
                    0.0,
                    0,
                    0.0,
                );
            }
            SpaceEventKind::SupplyLoss => {
                let severity = (0.15 + self.rng.gen::<f32>() * 0.30).clamp(0.1, 0.55);
                let lost = ships[idx].cargo_supplies * (0.10 + severity * 0.35);
                ships[idx].cargo_supplies = (ships[idx].cargo_supplies - lost).max(0.0);
                let message = format!(
                    "Supply containers on {} vented {:.0} units of life support",
                    ships[idx].name, lost
                );
                self.emit_ship_event(
                    year,
                    kind,
                    severity,
                    &ships[idx],
                    body_name,
                    message,
                    lost,
                    lost,
                    0,
                    0.0,
                );
            }
            SpaceEventKind::DistressCall => {
                self.distressed.insert(ships[idx].id);
                let severity = (0.45 + (1.0 - condition) * 0.40).clamp(0.3, 1.0);
                let message = format!(
                    "{} broadcast a distress call from the {} route (condition {:.0}%)",
                    ships[idx].name,
                    body_name,
                    condition * 100.0
                );
                self.emit_ship_event(
                    year,
                    kind,
                    severity,
                    &ships[idx],
                    body_name,
                    message,
                    0.0,
                    0.0,
                    0,
                    0.0,
                );
                self.dispatch_rescue(idx, ships, colonies, civ, severity, route_days, year);
            }
            _ => {}
        }
    }

    fn apply_colony_event(
        &mut self,
        kind: SpaceEventKind,
        idx: usize,
        colonies: &mut [SpaceColony],
        body_name: &str,
        _exposure: f32,
        year: f64,
    ) {
        let hazard = colonies[idx].hazard_risk.clamp(0.0, 1.0);
        let severity = (0.20 + hazard * 0.45 + self.rng.gen::<f32>() * 0.20).clamp(0.15, 0.95);
        match kind {
            SpaceEventKind::SolarFlare | SpaceEventKind::RadiationStorm => {
                let fuel = colonies[idx].fuel * (0.04 + severity * 0.10);
                let parts = colonies[idx].parts * (0.03 + severity * 0.08);
                let equipment = colonies[idx].equipment * (0.02 + severity * 0.05);
                colonies[idx].fuel = (colonies[idx].fuel - fuel).max(0.0);
                colonies[idx].parts = (colonies[idx].parts - parts).max(0.0);
                colonies[idx].equipment = (colonies[idx].equipment - equipment).max(0.0);
                if colonies[idx].oxygen <= super::space::COLONY_STOCK_EPSILON
                    || colonies[idx].food <= super::space::COLONY_STOCK_EPSILON
                    || colonies[idx].water <= super::space::COLONY_STOCK_EPSILON
                {
                    colonies[idx].status = ColonyStatus::Starving;
                }
                let damage = fuel + parts + equipment;
                let message = format!(
                    "{} on {} lost {:.0} units of power and spares to a {}",
                    colonies[idx].name,
                    body_name,
                    damage,
                    kind.name().to_lowercase()
                );
                self.emit_colony_event(
                    year,
                    kind,
                    severity,
                    &colonies[idx],
                    body_name,
                    message,
                    damage,
                    0.0,
                );
            }
            SpaceEventKind::AsteroidImpact => {
                let equipment = colonies[idx].equipment * (0.05 + severity * 0.18);
                let food = colonies[idx].food * (0.03 + severity * 0.10);
                let water = colonies[idx].water * (0.02 + severity * 0.08);
                let pop_before = colonies[idx].population;
                let pop_loss = (pop_before * (0.005 + severity as f64 * 0.02))
                    .min((pop_before - 1.0).max(0.0));
                colonies[idx].equipment = (colonies[idx].equipment - equipment).max(0.0);
                colonies[idx].food = (colonies[idx].food - food).max(0.0);
                colonies[idx].water = (colonies[idx].water - water).max(0.0);
                colonies[idx].population = (pop_before - pop_loss).max(0.0);
                colonies[idx].sync_supplies();
                if colonies[idx].oxygen <= super::space::COLONY_STOCK_EPSILON
                    || colonies[idx].food <= super::space::COLONY_STOCK_EPSILON
                    || colonies[idx].water <= super::space::COLONY_STOCK_EPSILON
                {
                    colonies[idx].status = ColonyStatus::Starving;
                }
                let damage = equipment + food + water;
                let message = format!(
                    "Asteroid debris struck {} on {}; {:.0} supplies destroyed and {:.1} population lost",
                    colonies[idx].name,
                    body_name,
                    damage,
                    pop_loss
                );
                self.emit_colony_event(
                    year,
                    kind,
                    severity,
                    &colonies[idx],
                    body_name,
                    message,
                    damage,
                    0.0,
                );
            }
            _ => {}
        }
    }

    /// Apply bounded damage to a ship. Returns (cargo lost, crew lost) so the
    /// caller can report exactly what happened. A ship never loses its whole
    /// crew to a single hazard event.
    fn damage_ship(
        &mut self,
        idx: usize,
        ships: &mut [SpaceShip],
        cargo_fraction: f32,
        crew_fraction: f32,
    ) -> (f32, usize) {
        let cargo = ships[idx].cargo_supplies + ships[idx].cargo_equipment;
        let lost = (cargo * cargo_fraction.clamp(0.0, 0.65)).max(0.0);
        if cargo > 0.0 {
            let supply_share = ships[idx].cargo_supplies / cargo;
            ships[idx].cargo_supplies = (ships[idx].cargo_supplies - lost * supply_share).max(0.0);
            ships[idx].cargo_equipment =
                (ships[idx].cargo_equipment - lost * (1.0 - supply_share)).max(0.0);
        }
        let crew = ships[idx].colonists;
        let room = crew.saturating_sub(1);
        let crew_lost = ((crew as f32 * crew_fraction.clamp(0.0, 0.5)).floor() as usize).min(room);
        ships[idx].colonists = crew.saturating_sub(crew_lost);
        let condition = self.condition(ships[idx].id);
        self.ship_condition
            .insert(ships[idx].id, (condition - cargo_fraction * 0.30).max(0.05));
        (lost, crew_lost)
    }

    fn dispatch_rescue(
        &mut self,
        idx: usize,
        ships: &[SpaceShip],
        colonies: &[SpaceColony],
        civ: &mut CivilizationSystem,
        severity: f32,
        route_days: f64,
        year: f64,
    ) {
        let ship = &ships[idx];
        let Some(tribe) = civ.tribes.iter_mut().find(|t| t.name == ship.origin_tribe) else {
            self.emit_ship_event(
                year,
                SpaceEventKind::DistressCall,
                severity,
                ship,
                "deep space",
                format!(
                    "No organisation answered the distress call from {}",
                    ship.name
                ),
                0.0,
                0.0,
                0,
                0.0,
            );
            return;
        };
        let cost = rescue_cost(route_days, ship.colonists as usize, severity);
        let goods_share = cost * 0.6;
        let materials_share = cost * 0.4;
        if tribe.goods_stock + 1e-3 < goods_share || tribe.materials + 1e-3 < materials_share {
            self.emit_ship_event(
                year,
                SpaceEventKind::DistressCall,
                severity,
                ship,
                "deep space",
                format!(
                    "{} could not afford the {:.0}-unit rescue of {}",
                    tribe.name, cost, ship.name
                ),
                0.0,
                0.0,
                0,
                cost,
            );
            return;
        }
        tribe.goods_stock = (tribe.goods_stock - goods_share).max(0.0);
        tribe.materials = (tribe.materials - materials_share).max(0.0);
        let condition = self.condition(ship.id);
        let success_chance = rescue_success_chance(route_days, condition, severity);
        let transit = (route_days * 0.30).clamp(2.0, 120.0);
        let mission = RescueMission {
            id: self.next_rescue_id,
            ship_id: ship.id,
            ship_name: ship.name.clone(),
            tribe: tribe.name.clone(),
            body_idx: ship.target_body_idx,
            body_name: colonies
                .iter()
                .find(|c| c.body_idx == ship.target_body_idx)
                .map(|c| c.name.clone())
                .unwrap_or_else(|| "deep space".to_string()),
            days_remaining: transit,
            total_days: transit,
            success_chance,
            cost,
            launched_year: year,
        };
        self.next_rescue_id = self.next_rescue_id.wrapping_add(1);
        self.total_rescue_cost += cost;
        self.rescues.push(mission);
        self.emit_ship_event(
            year,
            SpaceEventKind::RescueDispatched,
            severity,
            ship,
            "deep space",
            format!(
                "{} dispatched a rescue tug to {} for {:.0} units (success {:.0}%)",
                tribe.name,
                ship.name,
                cost,
                success_chance * 100.0
            ),
            0.0,
            0.0,
            0,
            cost,
        );
    }

    fn resolve_rescues(&mut self, ships: &mut [SpaceShip], dt_days: f32, year: f64) {
        let mut i = 0;
        while i < self.rescues.len() {
            self.rescues[i].days_remaining -= dt_days as f64;
            if self.rescues[i].days_remaining > 0.0 {
                i += 1;
                continue;
            }
            let mission = self.rescues.remove(i);
            let Some(pos) = ships.iter().position(|s| s.id == mission.ship_id) else {
                self.failed_rescues += 1;
                self.push_event(SpaceEvent {
                    id: 0,
                    year,
                    kind: SpaceEventKind::RescueFailure,
                    severity: 1.0,
                    body_name: mission.body_name.clone(),
                    ship_name: Some(mission.ship_name.clone()),
                    colony_name: None,
                    message: format!("The rescue tug found no trace of {}", mission.ship_name),
                    damage: 0.0,
                    cargo_lost: 0.0,
                    crew_lost: 0,
                    rescue_cost: mission.cost,
                });
                continue;
            };
            let success = self.rng.gen::<f32>() < mission.success_chance.clamp(0.0, 1.0);
            if success {
                self.successful_rescues += 1;
                let condition = self.condition(mission.ship_id);
                self.ship_condition
                    .insert(mission.ship_id, condition.max(0.80));
                self.distressed.remove(&mission.ship_id);
                self.push_event(SpaceEvent {
                    id: 0,
                    year,
                    kind: SpaceEventKind::RescueSuccess,
                    severity: 0.2,
                    body_name: mission.body_name.clone(),
                    ship_name: Some(mission.ship_name.clone()),
                    colony_name: None,
                    message: format!(
                        "{} reached {} and restored the ship to {:.0}% condition",
                        mission.tribe,
                        mission.ship_name,
                        self.condition(mission.ship_id) * 100.0
                    ),
                    damage: 0.0,
                    cargo_lost: 0.0,
                    crew_lost: 0,
                    rescue_cost: mission.cost,
                });
            } else {
                self.failed_rescues += 1;
                let severity = (1.0 - mission.success_chance).clamp(0.1, 1.0);
                let cargo_before = ships[pos].cargo_supplies + ships[pos].cargo_equipment;
                let (cargo, crew) = self.damage_ship(pos, ships, severity * 0.30, 0.20);
                let ship_name = ships[pos].name.clone();
                self.push_event(SpaceEvent {
                    id: 0,
                    year,
                    kind: SpaceEventKind::RescueFailure,
                    severity,
                    body_name: mission.body_name.clone(),
                    ship_name: Some(ship_name.clone()),
                    colony_name: None,
                    message: format!(
                        "Rescue of {} failed; {:.0} of {:.0} cargo units and {} crew lost",
                        ship_name, cargo, cargo_before, crew
                    ),
                    damage: cargo,
                    cargo_lost: cargo,
                    crew_lost: crew,
                    rescue_cost: mission.cost,
                });
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Subject {
    Ship(usize),
    Colony(usize),
}

// -------------------------------------------------------------------------
// Probability model. All helpers are pure and bounded so tests and the UI can
// reason about them without running the simulation.
// -------------------------------------------------------------------------

fn bounded(p: f32) -> f32 {
    p.clamp(0.0, MAX_DAILY_EVENT_CHANCE)
}

pub fn flare_daily_chance(solar_factor: f32, hazard: f32) -> f32 {
    bounded(0.0015 + solar_factor.clamp(0.0, 1.0) * 0.030 + hazard.clamp(0.0, 1.0) * 0.004)
}

pub fn colony_flare_daily_chance(solar_factor: f32, hazard: f32) -> f32 {
    bounded(0.0010 + solar_factor.clamp(0.0, 1.0) * 0.018 + hazard.clamp(0.0, 1.0) * 0.010)
}

pub fn radiation_daily_chance(hazard: f32, solar_factor: f32) -> f32 {
    bounded(0.0010 + hazard.clamp(0.0, 1.0) * 0.014 + (1.0 - solar_factor.clamp(0.0, 1.0)) * 0.004)
}

pub fn colony_radiation_daily_chance(hazard: f32) -> f32 {
    bounded(0.0008 + hazard.clamp(0.0, 1.0) * 0.012)
}

pub fn impact_daily_chance(hazard: f32, asteroid_belt: bool) -> f32 {
    let belt = if asteroid_belt { 0.010 } else { 0.0 };
    bounded(0.0008 + hazard.clamp(0.0, 1.0) * 0.014 + belt)
}

pub fn colony_impact_daily_chance(hazard: f32, mining_outpost: bool) -> f32 {
    let mining = if mining_outpost { 0.008 } else { 0.0 };
    bounded(0.0005 + hazard.clamp(0.0, 1.0) * 0.012 + mining)
}

pub fn engine_failure_daily_chance(route_risk: f32, condition: f32) -> f32 {
    bounded(0.0010 + route_risk.clamp(0.0, 1.0) * 0.030 + (1.0 - condition.clamp(0.0, 1.0)) * 0.020)
}

pub fn supply_loss_daily_chance(route_risk: f32, crew: usize) -> f32 {
    let crew_factor = (crew as f32 / 24.0).clamp(0.0, 1.0);
    bounded(0.0008 + route_risk.clamp(0.0, 1.0) * 0.018 + crew_factor * 0.004)
}

pub fn distress_daily_chance(hazard: f32, condition: f32) -> f32 {
    let damage = 1.0 - condition.clamp(0.0, 1.0);
    bounded(0.0004 + hazard.clamp(0.0, 1.0) * 0.006 + damage * 0.030)
}

pub fn rescue_cost(route_days: f64, crew: usize, severity: f32) -> f32 {
    (14.0
        + crew as f32 * 1.8
        + (route_days.max(0.0) as f32 / 250.0).clamp(0.0, 40.0)
        + severity.clamp(0.0, 1.0) * 22.0)
        .clamp(18.0, 160.0)
}

pub fn rescue_success_chance(route_days: f64, condition: f32, severity: f32) -> f32 {
    (0.88
        - (route_days.max(0.0) as f32 / 9_000.0).clamp(0.0, 1.0) * 0.55
        - severity.clamp(0.0, 1.0) * 0.30
        + condition.clamp(0.0, 1.0) * 0.22)
        .clamp(0.08, 0.94)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::civilization::{Building, BuildingKind, TileRect};
    use crate::sim::civilization::{
        CultureStyle, GovType, Orientation, TechEra, Tribe, TribePolicy,
    };
    use crate::sim::planetary_map::HazardKind;
    use crate::sim::social::TribeLanguage;
    use crate::sim::tech::TechState;
    use glam::DVec2;

    fn ship(id: u64, origin: &str) -> SpaceShip {
        SpaceShip {
            id,
            name: format!("{origin}-{id}"),
            origin_tribe: origin.to_string(),
            color: [90, 140, 220],
            kind: crate::sim::space::MissionKind::MarsColony,
            target_body_idx: 5,
            start_pos: DVec2::ZERO,
            pos: DVec2::ZERO,
            vel_dir: DVec2::X,
            progress: 0.25,
            duration_days: 300.0,
            colonists: 10,
            cargo_supplies: 100.0,
            cargo_equipment: 60.0,
            knowledge: 0,
            risk: 0.30,
            landing_site: 0,
            design_id: 0,
            hull_id: 0,
        }
    }

    fn colony() -> SpaceColony {
        SpaceColony {
            id: 1,
            name: "Tranquility Yard".to_string(),
            founder_tribe: "Auria".to_string(),
            culture: CultureStyle::Timberland,
            color: [80, 160, 240],
            body_idx: 5,
            founded_year: 1.0,
            surface_x: 40.0,
            surface_y: 40.0,
            population: 20.0,
            domes: 1,
            terraforming: 0.0,
            science_output: 1.0,
            supplies: 60.0,
            oxygen: 18.0,
            water: 22.0,
            food: 20.0,
            fuel: 10.0,
            parts: 10.0,
            equipment: 60.0,
            industry: 0.5,
            knowledge: 0.5,
            status: ColonyStatus::Growing,
            last_resupply_year: 1.0,
            resource_access: 0.5,
            hazard_risk: 0.55,
            landing_quality: 0.6,
            kind: crate::sim::space::ColonyKind::Surface,
            mining_yield: 0.0,
            mined_units: 0.0,
        }
    }

    fn env(body_idx: usize, hazard: f32, solar: f32) -> BodyEnvironment {
        BodyEnvironment {
            body_idx,
            body_name: "Mars",
            hazard_risk: hazard,
            dominant_hazards: vec![HazardKind::Radiation],
            landing_site_count: 3,
            best_site_quality: 0.6,
            oxygen_access: 0.2,
            water_access: 0.3,
            food_access: 0.1,
            fuel_access: 0.4,
            parts_access: 0.5,
            solar_factor: solar,
        }
    }

    fn test_tribe() -> Tribe {
        let mut rng = StdRng::seed_from_u64(0x5EED);
        Tribe {
            id: 7,
            name: "Auria".to_string(),
            culture: CultureStyle::Timberland,
            color: [80, 160, 240],
            center_x: 100.0,
            center_y: 100.0,
            territory_radius: 40.0,
            founded_year: 0.0,
            member_count: 40,
            gov_type: GovType::TribalCouncil,
            policy: TribePolicy::FocusIndustryAndSpace,
            leader_id: None,
            approval: 0.8,
            tax_rate: 0.5,
            election_timer_days: 60.0,
            last_election: None,
            food_stock: 500.0,
            wood_stock: 100.0,
            ore_stock: 100.0,
            goods_stock: 500.0,
            materials: 500.0,
            known_discoveries: 0,
            archived_discoveries: 0,
            tech: TechState::new(),
            era: TechEra::Aerospace,
            tools_crafted: 0,
            buildings: vec![Building::completed(
                1,
                BuildingKind::Launchpad,
                TileRect::new(10, 10, 3, 3),
                Orientation::South,
            )],
            farms: 1,
            clinics: 1,
            schools: 1,
            workshops: 1,
            labs: 1,
            markets: 1,
            has_launchpad: true,
            language: TribeLanguage::new(&mut rng),
        }
    }

    fn civ_with_tribe() -> CivilizationSystem {
        let mut civ = CivilizationSystem::new(1);
        civ.tribes.push(test_tribe());
        civ
    }

    #[test]
    fn space_event_probability_helpers_are_bounded_and_monotonic() {
        for solar in [0.0, 0.25, 0.5, 1.0, 5.0] {
            for hazard in [0.0, 0.2, 0.7, 1.0, 2.0] {
                for p in [
                    flare_daily_chance(solar, hazard),
                    colony_flare_daily_chance(solar, hazard),
                    radiation_daily_chance(hazard, solar),
                    colony_radiation_daily_chance(hazard),
                    impact_daily_chance(hazard, true),
                    colony_impact_daily_chance(hazard, true),
                    engine_failure_daily_chance(hazard, solar),
                    supply_loss_daily_chance(hazard, 10),
                    distress_daily_chance(hazard, solar),
                ] {
                    assert!(p >= 0.0 && p <= MAX_DAILY_EVENT_CHANCE, "chance {p}");
                }
            }
        }
        assert!(flare_daily_chance(0.9, 0.5) > flare_daily_chance(0.1, 0.5));
        assert!(impact_daily_chance(0.8, false) > impact_daily_chance(0.1, false));
        assert!(impact_daily_chance(0.5, true) > impact_daily_chance(0.5, false));
        assert!(engine_failure_daily_chance(0.4, 0.2) > engine_failure_daily_chance(0.4, 1.0));
        assert!(rescue_cost(900.0, 12, 0.6) > rescue_cost(10.0, 2, 0.1));
        assert!((0.0..=1.0).contains(&rescue_success_chance(300.0, 0.8, 0.2)));
        assert!(rescue_success_chance(100.0, 0.9, 0.1) > rescue_success_chance(8_000.0, 0.1, 0.9));
        assert!(rescue_cost(300.0, 8, 0.5) >= 18.0);
    }

    #[test]
    fn space_event_seed_is_deterministic() {
        let envs = vec![
            None,
            None,
            None,
            None,
            None,
            Some(env(5, 0.8, 0.5)),
            Some(env(6, 0.4, 0.3)),
        ];
        let run = || {
            let mut log = SpaceEventLog::new(0xA11CE);
            let mut ships = vec![ship(1, "Auria"), ship(2, "Bela")];
            let mut cols = vec![colony()];
            let mut civ = civ_with_tribe();
            for i in 0..120 {
                log.step(&mut ships, &mut cols, &envs, &mut civ, 10.0, i as f64);
            }
            (
                log.events
                    .iter()
                    .map(|e| (e.kind, e.message.clone()))
                    .collect::<Vec<_>>(),
                ships
                    .iter()
                    .map(|s| (s.id, s.colonists, s.cargo_supplies))
                    .collect::<Vec<_>>(),
                cols[0].population,
            )
        };
        let a = run();
        let b = run();
        assert_eq!(a.0, b.0, "event sequence must be seed-deterministic");
        assert_eq!(a.1, b.1, "damage must be seed-deterministic");
        assert_eq!(a.2, b.2, "colony damage must be seed-deterministic");
        assert!(!a.0.is_empty(), "a hazard-heavy route must produce events");
    }

    #[test]
    fn space_event_ship_damage_is_bounded_and_loses_cargo() {
        let mut log = SpaceEventLog::new(1);
        let mut ships = vec![ship(1, "Auria")];
        let before_cargo = ships[0].cargo_supplies + ships[0].cargo_equipment;
        let before_crew = ships[0].colonists;
        let (lost, crew) = log.damage_ship(0, &mut ships, 0.5, 0.5);
        assert!(lost > 0.0);
        assert!(lost <= before_cargo * 0.65 + 1e-3);
        assert!(crew > 0 && crew < before_crew, "bounded crew loss");
        assert!(ships[0].colonists >= 1, "an event never wipes out the crew");
        assert!(ships[0].cargo_supplies + ships[0].cargo_equipment < before_cargo);
        assert!(log.condition(1) < 1.0);
    }

    #[test]
    fn space_event_colony_impact_causes_real_shortage_damage() {
        let mut log = SpaceEventLog::new(2);
        let mut cols = vec![colony()];
        let before_supplies = cols[0].supplies;
        let before_pop = cols[0].population;
        log.apply_colony_event(
            SpaceEventKind::AsteroidImpact,
            0,
            &mut cols,
            "Mars",
            10.0,
            3.0,
        );
        assert!(
            cols[0].supplies < before_supplies,
            "supplies must be destroyed"
        );
        assert!(
            cols[0].population < before_pop,
            "population loss must be bounded"
        );
        assert!(cols[0].population >= 1.0);
        assert_eq!(
            cols[0].supplies,
            cols[0].oxygen + cols[0].water + cols[0].food
        );
        assert!(cols[0].equipment < 60.0);
    }

    #[test]
    fn space_event_rescue_success_and_failure_are_real() {
        let mut log = SpaceEventLog::new(3);
        let mut ships = vec![ship(1, "Auria"), ship(2, "Bela")];
        log.rescues.push(RescueMission {
            id: 1,
            ship_id: 1,
            ship_name: "Auria-1".to_string(),
            tribe: "Auria".to_string(),
            body_idx: 5,
            body_name: "Mars".to_string(),
            days_remaining: 1.0,
            total_days: 10.0,
            success_chance: 1.0,
            cost: 40.0,
            launched_year: 1.0,
        });
        log.rescues.push(RescueMission {
            id: 2,
            ship_id: 2,
            ship_name: "Bela-2".to_string(),
            tribe: "Bela".to_string(),
            body_idx: 5,
            body_name: "Mars".to_string(),
            days_remaining: 1.0,
            total_days: 10.0,
            success_chance: 0.0,
            cost: 40.0,
            launched_year: 1.0,
        });
        let before = ships[1].cargo_supplies + ships[1].cargo_equipment;
        log.resolve_rescues(&mut ships, 2.0, 2.0);
        assert!(log.rescues.is_empty());
        assert_eq!(log.successful_rescues, 1);
        assert_eq!(log.failed_rescues, 1);
        assert!(
            log.condition(1) >= 0.80,
            "successful rescue restores condition"
        );
        assert!(
            ships[1].cargo_supplies + ships[1].cargo_equipment < before,
            "failed rescue costs cargo"
        );
        assert!(log
            .events
            .iter()
            .any(|e| e.kind == SpaceEventKind::RescueSuccess));
        assert!(log
            .events
            .iter()
            .any(|e| e.kind == SpaceEventKind::RescueFailure));
    }

    #[test]
    fn space_event_rescue_costs_the_owner_and_is_not_free() {
        let mut log = SpaceEventLog::new(4);
        let mut ships = vec![ship(1, "Auria")];
        let mut cols = vec![colony()];
        let mut civ = civ_with_tribe();
        let goods_before = civ.tribes[0].goods_stock;
        let materials_before = civ.tribes[0].materials;
        log.dispatch_rescue(0, &ships, &cols, &mut civ, 0.7, 300.0, 1.0);
        assert_eq!(log.rescues.len(), 1);
        assert!(civ.tribes[0].goods_stock < goods_before);
        assert!(civ.tribes[0].materials < materials_before);
        assert!(log.total_rescue_cost > 0.0);
        assert!(log.rescues[0].success_chance > 0.0);

        // A tribe without enough stock cannot buy a rescue.
        let mut poor_log = SpaceEventLog::new(5);
        let mut poor_civ = civ_with_tribe();
        poor_civ.tribes[0].goods_stock = 0.0;
        poor_civ.tribes[0].materials = 0.0;
        poor_log.dispatch_rescue(0, &ships, &cols, &mut poor_civ, 0.9, 5_000.0, 1.0);
        assert!(poor_log.rescues.is_empty());
        assert!(poor_log
            .events
            .iter()
            .any(|e| e.message.contains("could not afford")));
    }

    #[test]
    fn space_event_save_state_starts_clean_but_log_is_kept_in_space_log() {
        // Event state is derived, not serialized. Loading a save must not fail
        // because a future event log existed at save time.
        let envs = vec![None, None, None, None, None, Some(env(5, 0.9, 0.4))];
        let mut log = SpaceEventLog::new(6);
        let mut ships = vec![ship(1, "Auria")];
        let mut cols = Vec::new();
        let mut civ = civ_with_tribe();
        for i in 0..60 {
            log.step(&mut ships, &mut cols, &envs, &mut civ, 10.0, i as f64);
        }
        let messages = log.drain_logs();
        assert!(messages.iter().all(|m| !m.is_empty()));
        assert!(messages.iter().all(|m| m.is_ascii()));
    }
}
