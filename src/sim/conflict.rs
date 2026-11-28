//! Conflict, war economy, diplomacy, and catastrophic weapons.
//!
//! Wars are not scripted. Every declaration is derived from a `WarPressure`
//! score built from real resource scarcity, hazard fear, political conditions,
//! relative power, trust, treaties, and deterrence. Nuclear weapons are a late
//! technology gated by Chemistry + Rocketry + Computing + labs + a real arms
//! industry; their use is catastrophic and leaves persistent fallout.

use crate::sim::beings::{BeingsWorld, DeathCause};
use crate::sim::brain::Discovery;
use crate::sim::civilization::{CivilizationSystem, GovType, TechEra, Tribe, TribePolicy};
use crate::sim::fauna::SpatialGrid;
use crate::sim::hazards::{HazardsSystem, IncidentKind};
use crate::sim::injury::{MassacreKind, MassacreRecord};
use crate::sim::planet::{Planet, GRID_H, GRID_W};
use crate::sim::space::SpaceProgram;
use crate::sim::weather::WeatherSystem;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::VecDeque;

const WAR_THRESHOLD: f32 = 0.30;
const DECISION_INTERVAL_DAYS: f32 = 6.0;
const TREATY_INTERVAL_DAYS: f32 = 24.0;
const RAID_INTERVAL_DAYS: f32 = 22.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CasusBelli {
    ResourceScarcity,
    Fear,
    PoliticalAmbition,
    Retaliation,
    AllianceObligation,
    Unknown,
}

impl CasusBelli {
    pub fn name(self) -> &'static str {
        match self {
            CasusBelli::ResourceScarcity => "resource scarcity",
            CasusBelli::Fear => "fear and insecurity",
            CasusBelli::PoliticalAmbition => "political ambition",
            CasusBelli::Retaliation => "retaliation",
            CasusBelli::AllianceObligation => "alliance obligation",
            CasusBelli::Unknown => "unclear causes",
        }
    }
}

impl Default for CasusBelli {
    fn default() -> Self {
        CasusBelli::Unknown
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreatyKind {
    Ceasefire,
    NonAggression,
    Alliance,
}

impl TreatyKind {
    pub fn name(self) -> &'static str {
        match self {
            TreatyKind::Ceasefire => "ceasefire",
            TreatyKind::NonAggression => "non-aggression pact",
            TreatyKind::Alliance => "alliance",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Treaty {
    pub id: u32,
    pub a: u32,
    pub b: u32,
    pub kind: TreatyKind,
    pub signed_year: f64,
    pub expires_year: f64,
    pub active: bool,
}

impl Treaty {
    pub fn involves(&self, tribe_id: u32) -> bool {
        self.a == tribe_id || self.b == tribe_id
    }

    pub fn other(&self, tribe_id: u32) -> Option<u32> {
        if self.a == tribe_id {
            Some(self.b)
        } else if self.b == tribe_id {
            Some(self.a)
        } else {
            None
        }
    }
}

#[derive(Clone, Debug)]
pub struct War {
    pub id: u64,
    pub attacker: u32,
    pub defender: u32,
    pub cause: CasusBelli,
    pub started_year: f64,
    pub ended_year: Option<f64>,
    pub active: bool,
    pub battles: u32,
    pub deaths_attacker: u64,
    pub deaths_defender: u64,
    pub last_battle_day: f64,
}

impl War {
    pub fn involves(&self, tribe_id: u32) -> bool {
        self.attacker == tribe_id || self.defender == tribe_id
    }

    pub fn opponent(&self, tribe_id: u32) -> Option<u32> {
        if self.attacker == tribe_id {
            Some(self.defender)
        } else if self.defender == tribe_id {
            Some(self.attacker)
        } else {
            None
        }
    }
}

/// Per-tribe war economy. `military_industry` is a 0..100 capacity built from
/// workshops, labs, era, policy, and resource inputs. `army` is in soldier-
/// equivalents and is capped by real population.
#[derive(Clone, Debug)]
pub struct TribeWarState {
    pub tribe_id: u32,
    pub military_industry: f32,
    pub arsenal: f32,
    pub army: f32,
    pub war_exhaustion: f32,
    pub morale: f32,
    pub nuclear_program_days: f32,
    pub warheads: u32,
    pub nuclear_ready: bool,
    pub deterrence: f32,
    pub at_war: bool,
    pub incident_cooldown_days: f32,
    pub pollution_cooldown_days: f32,
    pub last_war_year: f64,
    pub battles: u64,
}

impl TribeWarState {
    pub fn new(tribe_id: u32, rng: &mut StdRng) -> Self {
        Self {
            tribe_id,
            military_industry: 0.0,
            arsenal: 0.0,
            army: 0.0,
            war_exhaustion: 0.0,
            morale: 0.5,
            nuclear_program_days: 0.0,
            warheads: 0,
            nuclear_ready: false,
            deterrence: 0.0,
            at_war: false,
            incident_cooldown_days: rng.gen_range(90.0..220.0),
            pollution_cooldown_days: rng.gen_range(80.0..180.0),
            last_war_year: -999.0,
            battles: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NuclearReadiness {
    pub era_ok: bool,
    pub chemistry: bool,
    pub rocketry: bool,
    pub has_lab: bool,
    pub has_industry: bool,
    pub industry_capacity: f32,
    pub ready: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WarPressure {
    pub resource: f32,
    pub fear: f32,
    pub politics: f32,
    pub opportunity: f32,
    pub trust: f32,
    pub deterrence: f32,
    pub treaty_penalty: f32,
    pub total: f32,
    pub cause: CasusBelli,
}

pub struct ConflictSystem {
    pub states: Vec<TribeWarState>,
    pub wars: Vec<War>,
    pub treaties: Vec<Treaty>,
    pub event_log: VecDeque<String>,
    pub total_wars_declared: u64,
    pub total_peace_treaties: u64,
    pub total_battles: u64,
    pub total_combat_deaths: u64,
    pub total_nuclear_strikes: u64,
    pub total_nuclear_deaths: u64,
    pub total_incidents: u64,
    pub total_incident_casualties: u64,
    pub total_refugees: u64,
    pub total_economic_damage: f64,
    pub nuclear_winter: f32,
    pub global_fallout: f32,
    pub last_war_pressure: f32,
    pub(crate) next_war_id: u64,
    pub(crate) next_treaty_id: u32,
    pub(crate) decision_cooldown_days: f32,
    pub(crate) treaty_cooldown_days: f32,
    pub(crate) last_nuclear_year: f64,
    rng: StdRng,
}

impl ConflictSystem {
    pub fn new(seed: u64) -> Self {
        Self {
            states: Vec::new(),
            wars: Vec::new(),
            treaties: Vec::new(),
            event_log: VecDeque::with_capacity(48),
            total_wars_declared: 0,
            total_peace_treaties: 0,
            total_battles: 0,
            total_combat_deaths: 0,
            total_nuclear_strikes: 0,
            total_nuclear_deaths: 0,
            total_incidents: 0,
            total_incident_casualties: 0,
            total_refugees: 0,
            total_economic_damage: 0.0,
            nuclear_winter: 0.0,
            global_fallout: 0.0,
            last_war_pressure: 0.0,
            next_war_id: 1,
            next_treaty_id: 1,
            decision_cooldown_days: 4.0,
            treaty_cooldown_days: 8.0,
            last_nuclear_year: -999.0,
            rng: StdRng::seed_from_u64(seed ^ 0xC0F1_1C7A),
        }
    }

    fn push_log(&mut self, year: f64, message: String) {
        if self.event_log.len() >= 48 {
            self.event_log.pop_front();
        }
        self.event_log
            .push_back(format!("[Yr {:.1}] {}", year, message));
    }

    pub fn state(&self, tribe_id: u32) -> Option<&TribeWarState> {
        self.states.iter().find(|s| s.tribe_id == tribe_id)
    }

    /// Returns (and creates if needed) a tribe's war-economy state. Exposed so
    /// tests and sandbox tooling can arm a nuclear program without replaying a
    /// full industrial history.
    pub fn state_mut(&mut self, tribe_id: u32) -> &mut TribeWarState {
        if let Some(pos) = self.states.iter().position(|s| s.tribe_id == tribe_id) {
            return &mut self.states[pos];
        }
        let state = TribeWarState::new(tribe_id, &mut self.rng);
        self.states.push(state);
        let pos = self.states.len() - 1;
        &mut self.states[pos]
    }

    pub fn ensure_tribe_state(&mut self, tribe_id: u32) {
        self.state_mut(tribe_id);
    }

    pub fn set_warheads(&mut self, tribe_id: u32, warheads: u32) {
        let state = self.state_mut(tribe_id);
        state.warheads = warheads;
        state.nuclear_ready = warheads > 0;
    }

    pub fn is_tribe_at_war(&self, tribe_id: u32) -> bool {
        self.wars.iter().any(|w| w.active && w.involves(tribe_id))
    }

    pub fn active_wars(&self) -> impl Iterator<Item = &War> {
        self.wars.iter().filter(|w| w.active)
    }

    /// Nuclear winter closes launch windows but conventional war alone does not.
    pub fn space_launch_allowed(&self, _tribe_id: u32) -> bool {
        self.nuclear_winter < 0.35
    }

    pub fn industry_capacity(tribe: &Tribe) -> f32 {
        let era = tribe.era as usize as f32;
        let policy = match tribe.policy {
            TribePolicy::FocusIndustryAndSpace => 5.0,
            TribePolicy::FocusDefenseAndMedicine => 4.0,
            _ => 0.0,
        };
        (tribe.workshops as f32 * 2.4 + tribe.labs as f32 * 0.8 + era * 1.3 + policy)
            .clamp(0.0, 100.0)
    }

    fn readiness_for_tribe(tribe: &Tribe, industry: f32) -> NuclearReadiness {
        let d = tribe.known_discoveries;
        let chemistry = (d & (Discovery::Chemistry as u16)) != 0;
        let rocketry = (d & (Discovery::Rocketry as u16)) != 0;
        let era_ok = tribe.era >= TechEra::Computing;
        let has_lab = tribe.labs > 0;
        let has_industry = industry >= 12.0;
        NuclearReadiness {
            era_ok,
            chemistry,
            rocketry,
            has_lab,
            has_industry,
            industry_capacity: industry,
            ready: era_ok && chemistry && rocketry && has_lab && has_industry,
        }
    }

    /// A nuclear program requires a genuine late-era industrial base, not just
    /// a discovery bit: Computing era, Chemistry, Rocketry, at least one lab,
    /// and 12+ points of military industry.
    pub fn nuclear_readiness(&self, civ: &CivilizationSystem, tribe_id: u32) -> NuclearReadiness {
        let Some(tribe) = civ.tribes.iter().find(|t| t.id == tribe_id) else {
            return NuclearReadiness::default();
        };
        let industry = self
            .state(tribe_id)
            .map(|s| s.military_industry)
            .unwrap_or_else(|| Self::industry_capacity(tribe));
        Self::readiness_for_tribe(tribe, industry)
    }

    pub fn deterrence_of(&self, tribe_id: u32) -> f32 {
        self.state(tribe_id).map(|s| s.deterrence).unwrap_or(0.0)
    }

    pub fn active_treaty(&self, a: u32, b: u32, kind: TreatyKind, year: f64) -> bool {
        self.treaties.iter().any(|t| {
            t.active
                && t.kind == kind
                && ((t.a == a && t.b == b) || (t.a == b && t.b == a))
                && year <= t.expires_year
        })
    }

    pub fn treaty_between(&self, a: u32, b: u32, year: f64) -> Option<TreatyKind> {
        self.treaties
            .iter()
            .rev()
            .find(|t| {
                t.active
                    && ((t.a == a && t.b == b) || (t.a == b && t.b == a))
                    && year <= t.expires_year
            })
            .map(|t| t.kind)
    }

    pub fn allies_of(&self, tribe_id: u32, year: f64) -> Vec<u32> {
        let mut allies = Vec::new();
        for t in &self.treaties {
            if t.active
                && t.kind == TreatyKind::Alliance
                && year <= t.expires_year
                && t.involves(tribe_id)
            {
                if let Some(other) = t.other(tribe_id) {
                    if !allies.contains(&other) {
                        allies.push(other);
                    }
                }
            }
        }
        allies
    }

    pub fn are_allies(&self, a: u32, b: u32, year: f64) -> bool {
        self.allies_of(a, year).contains(&b)
    }

    fn sync_states(&mut self, civ: &CivilizationSystem) {
        self.states
            .retain(|s| civ.tribes.iter().any(|t| t.id == s.tribe_id));
        for tribe in &civ.tribes {
            if !self.states.iter().any(|s| s.tribe_id == tribe.id) {
                let mut state = TribeWarState::new(tribe.id, &mut self.rng);
                state.military_industry = Self::industry_capacity(tribe);
                state.morale = tribe.approval;
                self.states.push(state);
            }
        }
    }

    fn decay_treaties(&mut self, civ: &mut CivilizationSystem, dt_days: f32) {
        for rel in &mut civ.relations {
            rel.truce_days = (rel.truce_days - dt_days).max(0.0);
        }
        for treaty in &mut self.treaties {
            if treaty.active && treaty.expires_year <= 0.0 {
                treaty.active = false;
            }
        }
    }

    fn expire_treaties(&mut self, year: f64) {
        for treaty in &mut self.treaties {
            if treaty.active && year > treaty.expires_year {
                treaty.active = false;
            }
        }
    }

    fn snapshot_at_war(&self, civ: &CivilizationSystem, tribe_id: u32) -> bool {
        civ.relations
            .iter()
            .any(|r| r.at_war && (r.a == tribe_id || r.b == tribe_id))
    }

    fn run_economy(
        &mut self,
        civ: &mut CivilizationSystem,
        dt_days: f32,
        year: f64,
        hazards: &HazardsSystem,
    ) {
        let mut logs: Vec<String> = Vec::new();
        let war_pairs: Vec<(u32, u32)> = civ
            .relations
            .iter()
            .filter(|r| r.at_war)
            .map(|r| (r.a, r.b))
            .collect();
        for si in 0..self.states.len() {
            let tid = self.states[si].tribe_id;
            let Some(ti) = civ.tribes.iter().position(|t| t.id == tid) else {
                continue;
            };
            let at_war = war_pairs.iter().any(|&(a, b)| a == tid || b == tid);
            {
                let tribe = &mut civ.tribes[ti];
                let state = &mut self.states[si];
                state.at_war = at_war;
                let pop = tribe.member_count.max(1) as f32;
                let era = tribe.era as usize as f32;
                let policy_bonus = match tribe.policy {
                    TribePolicy::FocusIndustryAndSpace => 5.0,
                    TribePolicy::FocusDefenseAndMedicine => 4.0,
                    _ => 0.0,
                };
                let target = (tribe.workshops as f32 * 2.4
                    + tribe.labs as f32 * 0.8
                    + era * 1.3
                    + policy_bonus
                    + if at_war { 7.0 } else { 0.0 })
                .clamp(0.0, 110.0);
                let growth = (target - state.military_industry) * dt_days.min(1.0) * 0.035;
                state.military_industry = (state.military_industry + growth).clamp(0.0, 110.0);

                if state.military_industry > 1.0 {
                    let need = state.military_industry * 0.010 * dt_days;
                    let ore_use = tribe.ore_stock.min(need * 0.60);
                    let mat_use = tribe.materials.min(need * 0.45);
                    tribe.ore_stock -= ore_use;
                    tribe.materials -= mat_use;
                    let input = ore_use + mat_use;
                    if input < need * 0.55 {
                        state.military_industry =
                            (state.military_industry - 0.15 * dt_days).max(0.0);
                        state.morale = (state.morale - 0.002 * dt_days).max(0.0);
                    }
                    state.arsenal =
                        (state.arsenal + input * 0.35 + state.military_industry * 0.0015 * dt_days)
                            .min(350.0);
                }

                let threat = at_war
                    || hazards
                        .incidents
                        .iter()
                        .any(|i| i.kind.is_man_made() && i.source_tribe == Some(tid));
                let desired_army = if at_war {
                    pop * 0.16
                } else if threat {
                    pop * 0.06
                } else {
                    pop * 0.015
                };
                let recruit = ((desired_army - state.army) * 0.06 * dt_days.min(1.0)).max(0.0);
                if recruit > 0.001 && tribe.food_stock > 2.0 && tribe.goods_stock > 0.4 {
                    let food = (recruit * 1.4).min(tribe.food_stock);
                    let goods = (recruit * 0.35).min(tribe.goods_stock);
                    tribe.food_stock -= food;
                    tribe.goods_stock -= goods;
                    state.army += recruit;
                } else if !at_war {
                    state.army = (state.army - pop * 0.0015 * dt_days).max(0.0);
                }
                state.army = state.army.min(pop * 0.25);

                if at_war {
                    state.war_exhaustion = (state.war_exhaustion
                        + dt_days
                            * (0.0008
                                + (1.0 - tribe.approval).max(0.0) * 0.0012
                                + state.battles as f32 * 0.00002))
                        .min(1.0);
                    state.last_war_year = year;
                } else {
                    state.war_exhaustion = (state.war_exhaustion - 0.010 * dt_days).max(0.0);
                }
                let food_ratio = (tribe.food_stock / (pop * 2.5 + 4.0)).clamp(0.0, 1.0);
                state.morale = (tribe.approval * 0.55 + food_ratio * 0.35
                    - state.war_exhaustion * 0.45)
                    .clamp(0.0, 1.0);

                let readiness = Self::readiness_for_tribe(tribe, state.military_industry);
                if readiness.ready {
                    state.nuclear_program_days += dt_days
                        * (0.0015 + tribe.labs as f32 * 0.0012 + state.military_industry * 0.00002);
                    if state.nuclear_program_days >= 1.0 {
                        state.nuclear_program_days -= 1.0;
                        if state.warheads < 3 {
                            state.warheads += 1;
                            state.nuclear_ready = true;
                            logs.push(format!(
                                "☢ {} assembled a nuclear weapon ({})",
                                tribe.name,
                                if at_war {
                                    "wartime program"
                                } else {
                                    "strategic program"
                                }
                            ));
                        }
                    }
                } else {
                    state.nuclear_program_days =
                        (state.nuclear_program_days - 0.002 * dt_days).max(0.0);
                }
            }
        }
        for message in logs {
            self.push_log(year, message);
        }
    }

    /// Pressure for A to attack B. The components are exposed so a future UI or
    /// test can explain why a war happened instead of showing an opaque roll.
    pub fn war_pressure(
        &self,
        civ: &CivilizationSystem,
        hazards: &HazardsSystem,
        a: u32,
        b: u32,
        year: f64,
    ) -> WarPressure {
        let (Some(ta), Some(tb)) = (
            civ.tribes.iter().find(|t| t.id == a),
            civ.tribes.iter().find(|t| t.id == b),
        ) else {
            return WarPressure {
                cause: CasusBelli::Unknown,
                ..Default::default()
            };
        };
        let pop_a = ta.member_count.max(1) as f32;
        let pop_b = tb.member_count.max(1) as f32;
        let food_need_a = pop_a * 2.5 + 6.0;
        let ore_need_a = pop_a * 1.4 + 4.0;
        let food_scarcity = (1.0 - ta.food_stock / food_need_a).clamp(0.0, 1.0);
        let ore_scarcity = (1.0 - ta.ore_stock / ore_need_a).clamp(0.0, 1.0);
        let target_surplus = ((tb.food_stock + tb.ore_stock * 1.8 + tb.goods_stock * 1.6)
            / (pop_b * 5.0 + 12.0))
            .clamp(0.0, 1.0);
        let resource = ((food_scarcity * 0.60 + ore_scarcity * 0.40) * 0.68
            + target_surplus * 0.32)
            .clamp(0.0, 1.0);

        let fear_here = hazards.hazard_at(ta.center_x, ta.center_y);
        let recently_hit = hazards
            .incidents
            .iter()
            .filter(|i| {
                let dx = SpatialGrid::wrapped_dx(i.x, ta.center_x);
                let dy = i.y - ta.center_y;
                dx * dx + dy * dy < (ta.territory_radius * 2.0).powi(2)
            })
            .count() as f32;
        let fear = (fear_here * 0.75 + (recently_hit * 0.10).min(0.45)).clamp(0.0, 1.0);

        let gov = match ta.gov_type {
            GovType::EmergencyRule => 0.22,
            GovType::Empire => 0.20,
            GovType::Kingdom => 0.15,
            GovType::Chiefdom => 0.12,
            GovType::TribalCouncil => 0.10,
            GovType::Republic => 0.05,
            GovType::Technocracy => 0.04,
            GovType::Chiefdom => 0.12,
            GovType::Kingdom => 0.15,
            GovType::Empire => 0.19,
        };
        let policy = match ta.policy {
            TribePolicy::FocusDefenseAndMedicine => 0.14,
            TribePolicy::FocusIndustryAndSpace => 0.06,
            _ => 0.0,
        };
        let politics = (gov + policy + (1.0 - ta.approval).clamp(0.0, 1.0) * 0.18).clamp(0.0, 1.0);

        let power = |t: &Tribe| {
            let state = self.state(t.id);
            let industry = state
                .map(|s| s.military_industry)
                .unwrap_or_else(|| Self::industry_capacity(t));
            let arsenal = state.map(|s| s.arsenal).unwrap_or(0.0);
            let army = state.map(|s| s.army).unwrap_or(0.0);
            industry * 0.22
                + arsenal * 0.12
                + army
                + t.member_count as f32 * 0.05
                + t.era as usize as f32 * 1.5
        };
        let pa = power(ta);
        let pb = power(tb);
        let ratio = (pa / (pb + 1.0)).clamp(0.0, 3.0);
        let opportunity = ((ratio - 1.0) * 0.35).clamp(0.0, 0.55);

        let rel = civ.get_relation(a, b);
        let own_deterrence = self.deterrence_of(b);
        let allied_deterrence: f32 = self
            .allies_of(b, year)
            .iter()
            .map(|id| self.deterrence_of(*id) * 0.30)
            .sum();
        let defender_nukes = self.state(b).map(|s| s.warheads > 0).unwrap_or(false);
        let attacker_nukes = self.state(a).map(|s| s.warheads > 0).unwrap_or(false);
        let deterrence =
            (own_deterrence + allied_deterrence + if defender_nukes { 0.35 } else { 0.0 })
                .clamp(0.0, 1.0);

        let treaty_penalty = if self.active_treaty(a, b, TreatyKind::Alliance, year) {
            0.85
        } else if self.active_treaty(a, b, TreatyKind::NonAggression, year) {
            0.50
        } else if rel.truce_days > 0.0 {
            0.70
        } else {
            0.0
        };

        let mut total = 0.38 * resource + 0.24 * fear + 0.20 * politics + 0.18 * opportunity
            - 0.30 * rel.trust
            - 0.42 * deterrence
            - treaty_penalty;
        // A nuclear defender is a hard deterrent for a non-nuclear attacker.
        if defender_nukes && !attacker_nukes {
            total *= 0.12;
        }
        let total = total.clamp(0.0, 1.0);
        let cause = if rel.wars > 0 && rel.trust < 0.20 {
            CasusBelli::Retaliation
        } else if resource >= fear && resource >= politics {
            CasusBelli::ResourceScarcity
        } else if fear >= politics {
            CasusBelli::Fear
        } else {
            CasusBelli::PoliticalAmbition
        };
        WarPressure {
            resource,
            fear,
            politics,
            opportunity,
            trust: rel.trust,
            deterrence,
            treaty_penalty,
            total,
            cause,
        }
    }

    fn evaluate_wars(&mut self, civ: &mut CivilizationSystem, hazards: &HazardsSystem, year: f64) {
        let ids: Vec<u32> = civ.tribes.iter().map(|t| t.id).collect();
        let mut best: Option<(f32, u32, u32, CasusBelli)> = None;
        for i in 0..ids.len() {
            for j in (i + 1)..ids.len() {
                let a = ids[i];
                let b = ids[j];
                if civ.get_relation(a, b).at_war {
                    continue;
                }
                let ab = self.war_pressure(civ, hazards, a, b, year);
                let ba = self.war_pressure(civ, hazards, b, a, year);
                let (from, to, pressure) = if ab.total >= ba.total {
                    (a, b, ab)
                } else {
                    (b, a, ba)
                };
                if pressure.total >= WAR_THRESHOLD
                    && best.map(|(p, _, _, _)| pressure.total > p).unwrap_or(true)
                {
                    best = Some((pressure.total, from, to, pressure.cause));
                }
            }
        }
        if let Some((pressure, from, to, cause)) = best {
            self.last_war_pressure = pressure;
            self.declare_war(civ, from, to, cause, year);
        }
    }

    fn war_already_recorded(&self, a: u32, b: u32) -> bool {
        self.wars.iter().any(|w| {
            w.active
                && ((w.attacker == a && w.defender == b) || (w.attacker == b && w.defender == a))
        })
    }

    /// Declares war. Returns false when blocked by a truce, treaty, missing
    /// tribe, or nuclear deterrence. This is the same path used by structural
    /// pressure, social AI declarations, and tests.
    pub fn declare_war(
        &mut self,
        civ: &mut CivilizationSystem,
        attacker: u32,
        defender: u32,
        cause: CasusBelli,
        year: f64,
    ) -> bool {
        if !self.declare_war_raw(civ, attacker, defender, cause, year) {
            return false;
        }
        // Defensive alliances are real obligations, not labels.
        let allies = self.allies_of(defender, year);
        for ally in allies {
            if ally != attacker {
                self.declare_war_raw(civ, ally, attacker, CasusBelli::AllianceObligation, year);
            }
        }
        true
    }

    fn declare_war_raw(
        &mut self,
        civ: &mut CivilizationSystem,
        attacker: u32,
        defender: u32,
        cause: CasusBelli,
        year: f64,
    ) -> bool {
        if attacker == defender
            || !civ.tribes.iter().any(|t| t.id == attacker)
            || !civ.tribes.iter().any(|t| t.id == defender)
        {
            return false;
        }
        let rel = civ.get_relation(attacker, defender);
        if rel.at_war || rel.truce_days > 0.0 {
            return false;
        }
        if cause != CasusBelli::AllianceObligation {
            if self.active_treaty(attacker, defender, TreatyKind::NonAggression, year)
                || self.active_treaty(attacker, defender, TreatyKind::Alliance, year)
            {
                return false;
            }
            let defender_nukes = self
                .state(defender)
                .map(|s| s.warheads > 0)
                .unwrap_or(false);
            let attacker_nukes = self
                .state(attacker)
                .map(|s| s.warheads > 0)
                .unwrap_or(false);
            if defender_nukes && !attacker_nukes {
                return false;
            }
        }
        if self.war_already_recorded(attacker, defender) {
            return false;
        }
        {
            let rel = civ.relation_mut(attacker, defender);
            rel.at_war = true;
            rel.wars += 1;
            rel.trust = (rel.trust - 0.42).max(0.0);
            rel.truce_days = 0.0;
        }
        let id = self.next_war_id;
        self.next_war_id += 1;
        self.wars.push(War {
            id,
            attacker,
            defender,
            cause,
            started_year: year,
            ended_year: None,
            active: true,
            battles: 0,
            deaths_attacker: 0,
            deaths_defender: 0,
            last_battle_day: -999.0,
        });
        self.total_wars_declared += 1;
        let an = civ
            .tribes
            .iter()
            .find(|t| t.id == attacker)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| format!("#{}", attacker));
        let dn = civ
            .tribes
            .iter()
            .find(|t| t.id == defender)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| format!("#{}", defender));
        self.push_log(
            year,
            format!("⚔ {} declared war on {} ({})", an, dn, cause.name()),
        );
        true
    }

    /// Ends an active war with a ceasefire, closes the war record, and starts a
    /// truce. Also used by the structural peace process and by tests.
    pub fn make_peace(&mut self, civ: &mut CivilizationSystem, a: u32, b: u32, year: f64) -> bool {
        let rel = civ.get_relation(a, b);
        if !rel.at_war {
            return false;
        }
        {
            let rel = civ.relation_mut(a, b);
            rel.at_war = false;
            rel.truce_days = 220.0;
            rel.trust = (rel.trust + 0.15).min(1.0);
        }
        for war in &mut self.wars {
            if war.active
                && ((war.attacker == a && war.defender == b)
                    || (war.attacker == b && war.defender == a))
            {
                war.active = false;
                war.ended_year = Some(year);
            }
        }
        self.add_treaty(a, b, TreatyKind::Ceasefire, year, 220.0);
        self.total_peace_treaties += 1;
        let an = civ
            .tribes
            .iter()
            .find(|t| t.id == a)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| format!("#{}", a));
        let bn = civ
            .tribes
            .iter()
            .find(|t| t.id == b)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| format!("#{}", b));
        self.push_log(year, format!("🕊 {} and {} signed a ceasefire", an, bn));
        true
    }

    fn add_treaty(&mut self, a: u32, b: u32, kind: TreatyKind, year: f64, duration: f64) {
        if let Some(existing) = self.treaties.iter_mut().find(|t| {
            t.active && t.kind == kind && ((t.a == a && t.b == b) || (t.a == b && t.b == a))
        }) {
            existing.expires_year = existing.expires_year.max(year + duration);
            return;
        }
        let id = self.next_treaty_id;
        self.next_treaty_id += 1;
        self.treaties.push(Treaty {
            id,
            a,
            b,
            kind,
            signed_year: year,
            expires_year: year + duration,
            active: true,
        });
    }

    /// Signs a treaty. Ceasefires require an active war; pacts require trust.
    pub fn sign_treaty(
        &mut self,
        civ: &mut CivilizationSystem,
        a: u32,
        b: u32,
        kind: TreatyKind,
        year: f64,
    ) -> bool {
        if a == b || !civ.tribes.iter().any(|t| t.id == a) || !civ.tribes.iter().any(|t| t.id == b)
        {
            return false;
        }
        if kind == TreatyKind::Ceasefire {
            return self.make_peace(civ, a, b, year);
        }
        let rel = civ.get_relation(a, b);
        if rel.at_war {
            return false;
        }
        let min_trust = if kind == TreatyKind::Alliance {
            0.60
        } else {
            0.30
        };
        if rel.trust < min_trust {
            return false;
        }
        self.add_treaty(
            a,
            b,
            kind,
            year,
            if kind == TreatyKind::Alliance {
                650.0
            } else {
                520.0
            },
        );
        let an = civ
            .tribes
            .iter()
            .find(|t| t.id == a)
            .map(|t| t.name.clone())
            .unwrap_or_default();
        let bn = civ
            .tribes
            .iter()
            .find(|t| t.id == b)
            .map(|t| t.name.clone())
            .unwrap_or_default();
        self.push_log(
            year,
            format!("📜 {} and {} signed a {}", an, bn, kind.name()),
        );
        true
    }

    fn manage_treaties(&mut self, civ: &mut CivilizationSystem, year: f64) {
        // Peace emerges from exhaustion, casualties, or simple inability to
        // continue, not from a timer alone.
        let mut peace_pairs: Vec<(u32, u32)> = Vec::new();
        for war in &self.wars {
            if !war.active {
                continue;
            }
            let sa = self.state(war.attacker);
            let sb = self.state(war.defender);
            let exhausted = sa.map(|s| s.war_exhaustion).unwrap_or(0.0)
                + sb.map(|s| s.war_exhaustion).unwrap_or(0.0);
            let duration = year - war.started_year;
            let deaths = war.deaths_attacker + war.deaths_defender;
            if exhausted > 1.10 || duration > 1.6 || deaths > 12 {
                peace_pairs.push((war.attacker, war.defender));
            }
        }
        for (a, b) in peace_pairs {
            self.make_peace(civ, a, b, year);
        }

        let ids: Vec<u32> = civ.tribes.iter().map(|t| t.id).collect();
        for i in 0..ids.len() {
            for j in (i + 1)..ids.len() {
                let a = ids[i];
                let b = ids[j];
                let rel = civ.get_relation(a, b);
                if rel.at_war || rel.truce_days > 0.0 || rel.trust < 0.62 {
                    continue;
                }
                if self.active_treaty(a, b, TreatyKind::NonAggression, year)
                    || self.active_treaty(a, b, TreatyKind::Alliance, year)
                {
                    continue;
                }
                if self.rng.gen_bool(0.16) {
                    self.sign_treaty(civ, a, b, TreatyKind::NonAggression, year);
                } else if rel.trust > 0.76 && self.rng.gen_bool(0.06) {
                    self.sign_treaty(civ, a, b, TreatyKind::Alliance, year);
                }
            }
        }
        self.expire_treaties(year);
    }

    fn sync_war_records(&mut self, civ: &CivilizationSystem, year: f64) {
        for rel in &civ.relations {
            if rel.at_war && !self.war_already_recorded(rel.a, rel.b) {
                let id = self.next_war_id;
                self.next_war_id += 1;
                self.wars.push(War {
                    id,
                    attacker: rel.a,
                    defender: rel.b,
                    cause: CasusBelli::Unknown,
                    started_year: year,
                    ended_year: None,
                    active: true,
                    battles: 0,
                    deaths_attacker: 0,
                    deaths_defender: 0,
                    last_battle_day: -999.0,
                });
                self.total_wars_declared += 1;
            } else if !rel.at_war {
                for war in &mut self.wars {
                    if war.active
                        && ((war.attacker == rel.a && war.defender == rel.b)
                            || (war.attacker == rel.b && war.defender == rel.a))
                    {
                        war.active = false;
                        war.ended_year = Some(year);
                    }
                }
            }
        }
    }

    fn battle_power(&self, civ: &CivilizationSystem, tribe_id: u32) -> f32 {
        let Some(t) = civ.tribes.iter().find(|t| t.id == tribe_id) else {
            return 0.0;
        };
        let state = self.state(tribe_id);
        let industry = state
            .map(|s| s.military_industry)
            .unwrap_or_else(|| Self::industry_capacity(t));
        let arsenal = state.map(|s| s.arsenal).unwrap_or(0.0);
        let army = state.map(|s| s.army).unwrap_or(0.0);
        let morale = state.map(|s| s.morale).unwrap_or(0.5);
        (army + arsenal * 0.16 + industry * 0.10 + t.member_count as f32 * 0.05)
            * (0.55 + morale * 0.65)
            + t.era as usize as f32 * 1.2
    }

    fn run_battles(
        &mut self,
        planet: &mut Planet,
        civ: &mut CivilizationSystem,
        beings: &mut BeingsWorld,
        hazards: &mut HazardsSystem,
        weather: &mut WeatherSystem,
        dt_days: f32,
        year: f64,
    ) {
        let wars: Vec<(u64, u32, u32)> = self
            .wars
            .iter()
            .filter(|w| w.active)
            .map(|w| (w.id, w.attacker, w.defender))
            .collect();
        let now_day = year * 365.25;
        let mut logs: Vec<String> = Vec::new();
        for (wid, a, b) in wars {
            let Some(wi) = self.wars.iter().position(|w| w.id == wid && w.active) else {
                continue;
            };
            if now_day - self.wars[wi].last_battle_day < RAID_INTERVAL_DAYS as f64 {
                continue;
            }
            self.wars[wi].last_battle_day = now_day;
            self.wars[wi].battles += 1;
            let pa = self.battle_power(civ, a);
            let pb = self.battle_power(civ, b);
            let (winner, loser) = if pa >= pb { (a, b) } else { (b, a) };
            let imbalance = (pa - pb).abs() / (pa + pb + 1.0);
            let severity = (0.10 + imbalance * 0.32).clamp(0.08, 0.42);

            let (lx, ly, lname) = civ
                .tribes
                .iter()
                .find(|t| t.id == loser)
                .map(|t| (t.center_x, t.center_y, t.name.clone()))
                .unwrap_or((
                    GRID_W as f32 * 0.5,
                    GRID_H as f32 * 0.5,
                    format!("#{}", loser),
                ));
            let report = beings.apply_area_damage(lx, ly, 15.0, severity, DeathCause::Combat);
            let killed = report.killed as u64;
            self.total_combat_deaths += killed;

            // Massacres are remembered as bounded history and leave a lasting
            // relationship/memory scar rather than only a one-line event log.
            if report.killed >= crate::sim::injury::MASSACRE_THRESHOLD {
                if beings.record_massacre(MassacreRecord::new(
                    year,
                    lx,
                    ly,
                    Some(winner),
                    Some(loser),
                    report.killed,
                    report.injured,
                    MassacreKind::Battle,
                )) {
                    let rel = civ.relation_mut(winner, loser);
                    rel.trust = (rel.trust - 0.18).max(0.0);
                    if let Some(t) = civ.tribes.iter_mut().find(|t| t.id == loser) {
                        t.approval = (t.approval - 0.05).max(0.02);
                    }
                    if let Some(t) = civ.tribes.iter_mut().find(|t| t.id == winner) {
                        t.approval = (t.approval - 0.02).max(0.02);
                    }
                    self.push_log(
                        year,
                        format!(
                            "Massacre near {}: {} killed and {} injured",
                            lname, report.killed, report.injured
                        ),
                    );
                }
            }
            if loser == self.wars[wi].attacker {
                self.wars[wi].deaths_attacker += killed;
            } else {
                self.wars[wi].deaths_defender += killed;
            }

            // Armies, stockpiles, and infrastructure are consumed by the front.
            for (id, is_winner) in [(winner, true), (loser, false)] {
                if let Some(state) = self.states.iter_mut().find(|s| s.tribe_id == id) {
                    state.battles += 1;
                    state.arsenal = (state.arsenal - if is_winner { 1.2 } else { 2.4 }).max(0.0);
                    state.army = (state.army * if is_winner { 0.94 } else { 0.86 }).max(0.0);
                    state.war_exhaustion =
                        (state.war_exhaustion + if is_winner { 0.010 } else { 0.022 }).min(1.0);
                }
            }
            let mut loot = (0.0, 0.0, 0.0);
            if let Some(lt) = civ.tribes.iter_mut().find(|t| t.id == loser) {
                let food = lt.food_stock.min(4.0);
                let goods = lt.goods_stock.min(2.5);
                let mats = lt.materials.min(4.0);
                lt.food_stock -= food;
                lt.goods_stock -= goods;
                lt.materials -= mats;
                lt.approval = (lt.approval - 0.018).max(0.05);
                loot = (food, goods, mats);
                if !lt.buildings.is_empty() {
                    let idx = self.rng.gen_range(0..lt.buildings.len());
                    let b = &mut lt.buildings[idx];
                    if b.construction_left <= 0.0 {
                        b.construction_left = b.construction_total.max(0.5) * 0.5;
                        if b.kind == crate::sim::civilization::BuildingKind::Launchpad {
                            lt.has_launchpad = false;
                        }
                    }
                }
            }
            if let Some(wt) = civ.tribes.iter_mut().find(|t| t.id == winner) {
                wt.food_stock = (wt.food_stock + loot.0 * 0.65).min(4000.0);
                wt.goods_stock = (wt.goods_stock + loot.1 * 0.65).min(4000.0);
                wt.materials = (wt.materials + loot.2 * 0.65).min(4000.0);
                wt.approval = (wt.approval + 0.008).min(0.99);
            }

            self.total_battles += 1;
            if killed > 0 {
                logs.push(format!(
                    "⚔ {} clashed with {} near {} ({} killed)",
                    civ.tribes
                        .iter()
                        .find(|t| t.id == winner)
                        .map(|t| t.name.as_str())
                        .unwrap_or("the front"),
                    civ.tribes
                        .iter()
                        .find(|t| t.id == loser)
                        .map(|t| t.name.as_str())
                        .unwrap_or("the enemy"),
                    lname,
                    killed
                ));
            }

            // Deliberate fires and sabotage are part of war, not separate
            // random scripts. Weather's own fire model ignites the target.
            if self.rng.gen_bool(0.20) {
                let ix = (lx + self.rng.gen_range(-14.0..14.0)).rem_euclid(GRID_W as f32);
                let iy = (ly + self.rng.gen_range(-10.0..10.0)).clamp(8.0, (GRID_H - 9) as f32);
                hazards.spawn_sabotage(ix, iy, Some(loser), year);
                self.push_log(year, format!("Saboteurs struck {}'s workshops", lname));
            }
            if self.rng.gen_bool(0.14) {
                let ix = (lx + self.rng.gen_range(-18.0..18.0)).rem_euclid(GRID_W as f32);
                let iy = (ly + self.rng.gen_range(-12.0..12.0)).clamp(8.0, (GRID_H - 9) as f32);
                if weather.ignite_at(planet, ix, iy, year) {
                    hazards.spawn_arson(ix, iy, year);
                }
            }
        }
        for message in logs {
            self.push_log(year, message);
        }
        let _ = dt_days;
    }

    fn maybe_man_made_incidents(
        &mut self,
        planet: &mut Planet,
        civ: &CivilizationSystem,
        hazards: &mut HazardsSystem,
        weather: &mut WeatherSystem,
        dt_days: f32,
        year: f64,
    ) {
        let mut requests: Vec<(IncidentKind, u32, f32, f32)> = Vec::new();
        for si in 0..self.states.len() {
            let tid = self.states[si].tribe_id;
            let Some(tribe) = civ.tribes.iter().find(|t| t.id == tid) else {
                continue;
            };
            let state = &mut self.states[si];
            state.incident_cooldown_days -= dt_days;
            state.pollution_cooldown_days -= dt_days;
            if state.incident_cooldown_days > 0.0 {
                continue;
            }
            state.incident_cooldown_days = self.rng.gen_range(160.0..320.0);
            let chemistry = (tribe.known_discoveries & (Discovery::Chemistry as u16)) != 0;
            let has_industry = tribe.workshops > 0 || tribe.labs > 0;
            if !has_industry || tribe.era < TechEra::Metallurgy {
                continue;
            }
            let angle = self.rng.gen_range(0.0..std::f32::consts::TAU);
            let dist = self
                .rng
                .gen_range(4.0..(tribe.territory_radius * 0.7).max(8.0));
            let x = (tribe.center_x + angle.cos() * dist).rem_euclid(GRID_W as f32);
            let y = (tribe.center_y + angle.sin() * dist).clamp(10.0, (GRID_H - 11) as f32);
            if planet.is_water_at(x, y) {
                continue;
            }
            if tribe.labs > 0 && chemistry && self.rng.gen_bool(0.22) {
                requests.push((IncidentKind::LabLeak, tid, x, y));
            } else if self.rng.gen_bool(0.05) {
                requests.push((IncidentKind::Arson, tid, x, y));
            } else if state.military_industry > 30.0 && self.rng.gen_bool(0.30) {
                requests.push((IncidentKind::Pollution, tid, x, y));
            } else if self.rng.gen_bool(0.38) {
                requests.push((IncidentKind::IndustrialAccident, tid, x, y));
            }
        }
        for (kind, tid, x, y) in requests {
            let name = civ
                .tribes
                .iter()
                .find(|t| t.id == tid)
                .map(|t| t.name.clone())
                .unwrap_or_default();
            match kind {
                IncidentKind::LabLeak => {
                    let (_, sid) = hazards.spawn_lab_leak(x, y, tid, year);
                    self.push_log(
                        year,
                        format!("☣ {} lab leak released pathogen strain {}", name, sid),
                    );
                }
                IncidentKind::Pollution => {
                    hazards.spawn_pollution(x, y, tid, year);
                    self.push_log(year, format!("{} industry polluted its surroundings", name));
                }
                IncidentKind::IndustrialAccident => {
                    hazards.spawn_industrial_accident(x, y, tid, year);
                    self.push_log(year, format!("An industrial accident hit {}", name));
                }
                IncidentKind::Arson => {
                    hazards.spawn_arson(x, y, year);
                    if weather.ignite_at(planet, x, y, year) {
                        self.push_log(year, format!("Arson spread fire near {}", name));
                    }
                }
                _ => {}
            }
        }
    }

    fn incident_death_cause(kind: IncidentKind) -> DeathCause {
        match kind {
            IncidentKind::LabLeak => DeathCause::Disease,
            IncidentKind::NuclearFallout => DeathCause::Nuclear,
            _ => DeathCause::Disaster,
        }
    }

    fn apply_incident_casualties(
        &mut self,
        civ: &mut CivilizationSystem,
        beings: &mut BeingsWorld,
        hazards: &mut HazardsSystem,
        dt_days: f32,
        year: f64,
    ) {
        let mut killed_total = 0u64;
        let mut displaced_total = 0u64;
        let mut damage_total = 0.0f64;
        let mut lab_infections_total = 0u64;
        let mut logs: Vec<String> = Vec::new();
        for incident in &mut hazards.incidents {
            if incident.kind == IncidentKind::LabLeak && !incident.reported {
                if let Some(strain_id) = incident.pathogen_id {
                    let duration = hazards
                        .strains
                        .iter()
                        .find(|s| s.id == strain_id)
                        .map(|s| s.duration_days)
                        .unwrap_or(24.0);
                    let infected = beings.infect_near(
                        incident.x,
                        incident.y,
                        incident.radius * 2.2,
                        strain_id,
                        duration,
                        12,
                    );
                    incident.reported = true;
                    lab_infections_total += infected as u64;
                    if infected > 0 {
                        logs.push(format!(
                            "Lab leak infected {} nearby beings (strain {})",
                            infected, strain_id
                        ));
                    }
                }
            }
            if incident.direct_damage <= 0.0 || incident.damage_cooldown_days > 0.0 {
                continue;
            }
            let cause = Self::incident_death_cause(incident.kind);
            let report = beings.apply_area_damage(
                incident.x,
                incident.y,
                incident.radius,
                incident.direct_damage * incident.intensity,
                cause,
            );
            incident.damage_cooldown_days = incident.damage_interval_days.max(0.5);
            incident.casualties += report.killed as u64;
            incident.displaced += report.displaced as u64;
            killed_total += report.killed as u64;
            displaced_total += report.displaced as u64;
            let victim = civ
                .find_tribe_at(incident.x, incident.y)
                .or(incident.source_tribe);
            if let Some(vtid) = victim {
                if let Some(t) = civ.tribes.iter_mut().find(|t| t.id == vtid) {
                    let mats = t.materials.min(incident.economic_damage * 0.12);
                    let food = t.food_stock.min(incident.economic_damage * 0.05);
                    let goods = t.goods_stock.min(incident.economic_damage * 0.05);
                    t.materials -= mats;
                    t.food_stock -= food;
                    t.goods_stock -= goods;
                    let loss = (mats + food + goods) as f64;
                    damage_total += loss;
                    incident.economic_damage += loss as f32 * 0.25;
                    t.approval = (t.approval - 0.006).max(0.05);
                }
            }
            if report.killed >= crate::sim::injury::MASSACRE_THRESHOLD {
                beings.record_massacre(MassacreRecord::new(
                    year,
                    incident.x,
                    incident.y,
                    incident.source_tribe,
                    victim,
                    report.killed,
                    report.injured,
                    MassacreKind::Disaster,
                ));
            }
            if !incident.reported && report.exposed > 0 {
                incident.reported = true;
                logs.push(format!(
                    "{} at ({:.0}, {:.0}): {} exposed, {} killed, {} displaced",
                    incident.kind.name(),
                    incident.x,
                    incident.y,
                    report.exposed,
                    report.killed,
                    report.displaced
                ));
            }
        }
        self.total_incident_casualties += killed_total;
        self.total_refugees += displaced_total;
        self.total_economic_damage += damage_total;
        hazards.total_incident_casualties += killed_total;
        hazards.total_refugees += displaced_total;
        hazards.total_economic_damage += damage_total;
        hazards.total_infections += lab_infections_total;
        let _ = dt_days;
        for message in logs {
            self.push_log(year, message);
        }
    }

    fn update_deterrence(&mut self, civ: &CivilizationSystem) {
        for si in 0..self.states.len() {
            let tid = self.states[si].tribe_id;
            let Some(t) = civ.tribes.iter().find(|t| t.id == tid) else {
                continue;
            };
            let pop = t.member_count.max(1) as f32;
            let state = &mut self.states[si];
            state.deterrence = (state.warheads as f32 * 0.28
                + state.arsenal * 0.003
                + state.army / pop * 0.25
                + if state.nuclear_ready { 0.10 } else { 0.0 })
            .clamp(0.0, 1.0);
        }
    }

    fn consider_nuclear_war(
        &mut self,
        planet: &mut Planet,
        civ: &mut CivilizationSystem,
        beings: &mut BeingsWorld,
        hazards: &mut HazardsSystem,
        space: &mut SpaceProgram,
        year: f64,
    ) {
        if year - self.last_nuclear_year < 0.5 {
            return;
        }
        let wars: Vec<(u32, u32, u64, u64)> = self
            .wars
            .iter()
            .filter(|w| w.active)
            .map(|w| (w.attacker, w.defender, w.deaths_attacker, w.deaths_defender))
            .collect();
        for (a, b, da, db) in wars {
            let sa = self.state(a);
            let sb = self.state(b);
            let a_ready = sa
                .map(|s| s.warheads > 0 && s.war_exhaustion > 0.68)
                .unwrap_or(false);
            let b_ready = sb
                .map(|s| s.warheads > 0 && s.war_exhaustion > 0.68)
                .unwrap_or(false);
            let a_desperate = da > db * 3 / 2 + 2;
            let b_desperate = db > da * 3 / 2 + 2;
            let (attacker, defender) = if a_ready && (a_desperate || !b_ready) {
                (a, b)
            } else if b_ready && (b_desperate || !a_ready) {
                (b, a)
            } else {
                continue;
            };
            if self.launch_nuclear_strike(
                planet, civ, beings, hazards, space, attacker, defender, year,
            ) {
                break;
            }
        }
    }

    /// Fires one warhead at the defender's settlement. This is intentionally
    /// catastrophic: deaths, severe injuries, refugees, destroyed buildings,
    /// persistent fallout, and a global nuclear-winter signal.
    pub fn launch_nuclear_strike(
        &mut self,
        planet: &mut Planet,
        civ: &mut CivilizationSystem,
        beings: &mut BeingsWorld,
        hazards: &mut HazardsSystem,
        space: &mut SpaceProgram,
        attacker: u32,
        defender: u32,
        year: f64,
    ) -> bool {
        let Some(attacker_state) = self.states.iter_mut().find(|s| s.tribe_id == attacker) else {
            return false;
        };
        if attacker_state.warheads == 0 {
            return false;
        }
        attacker_state.warheads -= 1;
        attacker_state.nuclear_ready = attacker_state.warheads > 0;
        attacker_state.war_exhaustion = (attacker_state.war_exhaustion + 0.25).min(1.0);
        let Some(defender_tribe) = civ.tribes.iter().find(|t| t.id == defender) else {
            return false;
        };
        let cx = defender_tribe.center_x;
        let cy = defender_tribe.center_y;
        let defender_name = defender_tribe.name.clone();

        let report = beings.apply_area_damage(cx, cy, 42.0, 2.8, DeathCause::Nuclear);
        if report.killed >= crate::sim::injury::MASSACRE_THRESHOLD {
            if beings.record_massacre(MassacreRecord::new(
                year,
                cx,
                cy,
                Some(attacker),
                Some(defender),
                report.killed,
                report.injured,
                MassacreKind::Nuclear,
            )) {
                let rel = civ.relation_mut(attacker, defender);
                rel.trust = (rel.trust - 0.55).max(0.0);
            }
        }
        let mut buildings_destroyed = 0usize;
        if let Some(t) = civ.tribes.iter_mut().find(|t| t.id == defender) {
            let before = t.buildings.len();
            t.buildings.retain(|b| {
                let dx = SpatialGrid::wrapped_dx(b.x, cx);
                let dy = b.y - cy;
                if dx * dx + dy * dy < 20.0 * 20.0 {
                    buildings_destroyed += 1;
                    false
                } else {
                    true
                }
            });
            t.has_launchpad = t
                .buildings
                .iter()
                .any(|b| b.kind == crate::sim::civilization::BuildingKind::Launchpad);
            t.food_stock *= 0.25;
            t.goods_stock *= 0.2;
            t.materials *= 0.3;
            t.approval = (t.approval - 0.25).max(0.02);
            let _ = before;
        }
        hazards.spawn_nuclear_fallout(cx, cy, Some(attacker), year);
        space.on_nuclear_catastrophe(&defender_name, year);
        self.total_nuclear_strikes += 1;
        self.total_nuclear_deaths += report.killed as u64;
        self.nuclear_winter = (self.nuclear_winter + 0.24).min(1.5);
        self.global_fallout = (self.global_fallout + 0.18).min(1.0);
        self.last_nuclear_year = year;
        if let Some(s) = self.states.iter_mut().find(|s| s.tribe_id == defender) {
            s.war_exhaustion = 1.0;
            s.morale = 0.0;
        }
        // Local thermal and fallout damage is also written into Planet through
        // the incident; the global winter signal is exposed for consequences.
        for _ in 0..3 {
            let ox = self.rng.gen_range(-20.0..20.0);
            let oy = self.rng.gen_range(-14.0..14.0);
            let idx = planet.idx_at(
                (cx + ox).rem_euclid(GRID_W as f32),
                (cy + oy).clamp(0.0, (GRID_H - 1) as f32),
            );
            planet.biomass[idx] *= 0.05;
            planet.soil_fertility[idx] = (planet.soil_fertility[idx] - 0.15).max(0.01);
        }
        self.push_log(
            year,
            format!(
                "☢ NUCLEAR STRIKE on {}: {} killed, {} injured, {} displaced, {} buildings destroyed",
                defender_name,
                report.killed,
                report.injured,
                report.displaced,
                buildings_destroyed
            ),
        );
        true
    }

    pub fn step(
        &mut self,
        planet: &mut Planet,
        civ: &mut CivilizationSystem,
        beings: &mut BeingsWorld,
        hazards: &mut HazardsSystem,
        weather: &mut WeatherSystem,
        space: &mut SpaceProgram,
        dt_days: f32,
        year: f64,
    ) {
        if dt_days <= 0.0 {
            return;
        }
        self.sync_states(civ);
        self.decay_treaties(civ, dt_days);
        self.run_economy(civ, dt_days, year, hazards);
        self.apply_incident_casualties(civ, beings, hazards, dt_days, year);
        self.maybe_man_made_incidents(planet, civ, hazards, weather, dt_days, year);
        self.sync_war_records(civ, year);
        self.update_deterrence(civ);

        self.decision_cooldown_days -= dt_days;
        if self.decision_cooldown_days <= 0.0 {
            self.decision_cooldown_days = DECISION_INTERVAL_DAYS;
            self.evaluate_wars(civ, hazards, year);
        }
        self.treaty_cooldown_days -= dt_days;
        if self.treaty_cooldown_days <= 0.0 {
            self.treaty_cooldown_days = TREATY_INTERVAL_DAYS;
            self.manage_treaties(civ, year);
        }
        self.run_battles(planet, civ, beings, hazards, weather, dt_days, year);
        self.consider_nuclear_war(planet, civ, beings, hazards, space, year);
        self.update_deterrence(civ);

        self.nuclear_winter = (self.nuclear_winter - 0.00015 * dt_days).max(0.0);
        self.global_fallout = (self.global_fallout - 0.00005 * dt_days).max(0.0);
        self.expire_treaties(year);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::beings::BeingsWorld;
    use crate::sim::civilization::{Building, BuildingKind, Orientation, TileRect, Tribe};
    use crate::sim::hazards::HazardsSystem;
    use crate::sim::planet::Planet;
    use crate::sim::social::{TribeLanguage, NUM_TERMS};
    use crate::sim::solar_system::SolarSystem;
    use crate::sim::tech::TechState;
    use crate::sim::space::SpaceProgram;
    use crate::sim::weather::WeatherSystem;

    fn test_tribe(id: u32, x: f32, y: f32, era: TechEra, discoveries: u16) -> Tribe {
        let mut rng = StdRng::seed_from_u64(id as u64 * 17 + 3);
        Tribe {
            id,
            name: format!("Test{}", id),
            culture: crate::sim::civilization::CultureStyle::Verdant,
            color: [100, 120, 140],
            center_x: x,
            center_y: y,
            territory_radius: 40.0,
            founded_year: 0.0,
            member_count: 30,
            gov_type: GovType::TribalCouncil,
            policy: TribePolicy::FocusIndustryAndSpace,
            leader_id: Some(id as u64),
            approval: 0.7,
            tax_rate: 0.5,
            election_timer_days: 100.0,
            last_election: None,
            food_stock: 10.0,
            wood_stock: 20.0,
            ore_stock: 15.0,
            goods_stock: 8.0,
            materials: 50.0,
            known_discoveries: discoveries,
            archived_discoveries: discoveries,
            tech: TechState::new(),
            era,
            tools_crafted: 0,
            buildings: vec![Building::completed(
                1000 + id,
                BuildingKind::Workshop,
                TileRect::new(x as i32, y as i32, 2, 2),
                Orientation::South,
            )],
            farms: 1,
            clinics: 0,
            schools: 0,
            workshops: 2,
            labs: 1,
            markets: 0,
            has_launchpad: false,
            language: TribeLanguage {
                words: [1; NUM_TERMS],
                changes: 0,
                speakers: 0,
                understood: 0,
            },
        }
    }

    fn two_tribe_setup(era: TechEra, discoveries: u16) -> (CivilizationSystem, ConflictSystem) {
        let mut civ = CivilizationSystem::new(7);
        civ.tribes
            .push(test_tribe(1, 200.0, 200.0, era, discoveries));
        civ.tribes
            .push(test_tribe(2, 400.0, 300.0, era, discoveries));
        (civ, ConflictSystem::new(7))
    }

    #[test]
    fn war_pressure_comes_from_scarcity_and_fear() {
        let mut civ = CivilizationSystem::new(3);
        let mut hungry = test_tribe(1, 200.0, 200.0, TechEra::Metallurgy, 0);
        hungry.food_stock = 0.0;
        hungry.ore_stock = 0.0;
        let mut rich = test_tribe(2, 220.0, 200.0, TechEra::Metallurgy, 0);
        rich.food_stock = 300.0;
        rich.ore_stock = 300.0;
        civ.tribes.push(hungry);
        civ.tribes.push(rich);
        let mut hazards = HazardsSystem::new(3);
        let conflict = ConflictSystem::new(3);
        let calm = conflict.war_pressure(&civ, &hazards, 1, 2, 1.0);
        let mut planet = Planet::generate(3);
        hazards.spawn_disaster_at(
            &planet,
            crate::sim::hazards::DisasterKind::Volcano,
            200.0,
            200.0,
            1.0,
        );
        let afraid = conflict.war_pressure(&civ, &hazards, 1, 2, 1.0);
        assert!(afraid.resource > 0.5);
        assert!(afraid.fear > calm.fear);
        assert!(afraid.total > calm.total);
        assert!(afraid.total > WAR_THRESHOLD);
        assert!(matches!(
            afraid.cause,
            CasusBelli::ResourceScarcity | CasusBelli::Fear
        ));
        let _ = planet.temp.len();
    }

    #[test]
    fn alliances_drag_members_in_and_nuclear_deterrence_blocks_war() {
        let (mut civ, mut conflict) = two_tribe_setup(TechEra::WritingAndSchools, 0);
        civ.tribes
            .push(test_tribe(3, 700.0, 400.0, TechEra::Metallurgy, 0));
        civ.relation_mut(1, 2).trust = 0.9;
        assert!(conflict.sign_treaty(&mut civ, 1, 2, TreatyKind::Alliance, 5.0));
        assert!(conflict.declare_war(&mut civ, 3, 2, CasusBelli::ResourceScarcity, 6.0));
        assert!(
            civ.get_relation(1, 3).at_war,
            "ally must honor the alliance"
        );

        let (mut civ2, mut conflict2) = two_tribe_setup(TechEra::Metallurgy, 0);
        conflict2.set_warheads(2, 1);
        assert!(!conflict2.declare_war(&mut civ2, 1, 2, CasusBelli::PoliticalAmbition, 7.0));
        assert!(!civ2.get_relation(1, 2).at_war);
    }

    #[test]
    fn war_emerges_from_structural_pressure_without_a_script() {
        let (mut civ, mut conflict) = two_tribe_setup(TechEra::Metallurgy, 0);
        civ.tribes[0].food_stock = 0.0;
        civ.tribes[0].ore_stock = 0.0;
        civ.tribes[1].food_stock = 320.0;
        civ.tribes[1].ore_stock = 300.0;
        let mut planet = Planet::generate(7);
        let mut hazards = HazardsSystem::new(7);
        hazards.spawn_disaster_at(
            &planet,
            crate::sim::hazards::DisasterKind::Volcano,
            200.0,
            200.0,
            5.0,
        );
        conflict.evaluate_wars(&mut civ, &hazards, 5.0);
        assert!(
            conflict.active_wars().count() > 0,
            "scarcity + fear should produce a real war declaration"
        );
        assert!(conflict.total_wars_declared > 0);
        let _ = planet.temp.len();
    }

    #[test]
    fn war_declaration_and_ceasefire_treaty() {
        let (mut civ, mut conflict) = two_tribe_setup(TechEra::Metallurgy, 0);
        assert!(conflict.declare_war(&mut civ, 1, 2, CasusBelli::ResourceScarcity, 10.0));
        assert!(civ.get_relation(1, 2).at_war);
        assert_eq!(conflict.active_wars().count(), 1);
        assert_eq!(conflict.total_wars_declared, 1);

        assert!(conflict.sign_treaty(&mut civ, 2, 1, TreatyKind::Ceasefire, 11.0));
        assert!(!civ.get_relation(1, 2).at_war);
        assert!(civ.get_relation(1, 2).truce_days > 0.0);
        assert!(conflict.active_treaty(1, 2, TreatyKind::Ceasefire, 11.0));
        assert_eq!(conflict.active_wars().count(), 0);
        assert_eq!(conflict.total_peace_treaties, 1);
    }

    #[test]
    fn non_aggression_and_alliance_treaties() {
        let (mut civ, mut conflict) = two_tribe_setup(TechEra::WritingAndSchools, 0);
        civ.relation_mut(1, 2).trust = 0.9;
        assert!(conflict.sign_treaty(&mut civ, 1, 2, TreatyKind::NonAggression, 20.0));
        assert!(conflict.active_treaty(1, 2, TreatyKind::NonAggression, 20.0));
        assert!(conflict.sign_treaty(&mut civ, 1, 2, TreatyKind::Alliance, 21.0));
        assert!(conflict.are_allies(1, 2, 21.0));
        assert!(!conflict.declare_war(&mut civ, 1, 2, CasusBelli::PoliticalAmbition, 22.0));
    }

    #[test]
    fn nuclear_weapons_require_late_industry_and_tech() {
        let low = test_tribe(1, 100.0, 100.0, TechEra::Metallurgy, 0);
        let high_discoveries = (Discovery::Computing as u16)
            | (Discovery::Chemistry as u16)
            | (Discovery::Rocketry as u16);
        let high = test_tribe(2, 300.0, 300.0, TechEra::Aerospace, high_discoveries);
        let mut civ = CivilizationSystem::new(1);
        civ.tribes.push(low);
        civ.tribes.push(high);
        let conflict = ConflictSystem::new(1);
        let low_ready = conflict.nuclear_readiness(&civ, 1);
        let high_ready = conflict.nuclear_readiness(&civ, 2);
        assert!(!low_ready.ready);
        assert!(!low_ready.chemistry || !low_ready.era_ok);
        assert!(
            high_ready.ready,
            "high tech tribe should pass prerequisites"
        );
        assert!(high_ready.era_ok && high_ready.chemistry && high_ready.rocketry);
        assert!(high_ready.has_lab && high_ready.has_industry);
    }

    #[test]
    fn lab_leak_infects_a_local_cluster() {
        let mut civ = CivilizationSystem::new(13);
        civ.tribes.push(test_tribe(
            1,
            300.0,
            300.0,
            TechEra::Computing,
            Discovery::Chemistry as u16,
        ));
        let planet = Planet::generate(13);
        let mut hazards = HazardsSystem::new(13);
        let mut beings = BeingsWorld::new(13, &planet, 80);
        for i in 0..beings.len() {
            beings.x[i] = 300.0;
            beings.y[i] = 300.0;
        }
        let (_, strain_id) = hazards.spawn_lab_leak(300.0, 300.0, 1, 9.0);
        let mut conflict = ConflictSystem::new(13);
        conflict.apply_incident_casualties(&mut civ, &mut beings, &mut hazards, 1.0, 9.0);
        let infected = beings
            .infection_strain
            .iter()
            .filter(|s| **s == Some(strain_id))
            .count();
        assert!(infected > 0, "lab leak should seed local infections");
        assert!(infected <= 12);
        assert!(hazards.total_infections >= infected as u64);
    }

    #[test]
    fn industrial_incident_causes_casualties_and_economic_damage() {
        let mut civ = CivilizationSystem::new(9);
        civ.tribes
            .push(test_tribe(1, 200.0, 200.0, TechEra::Metallurgy, 0));
        let mut planet = Planet::generate(9);
        let mut hazards = HazardsSystem::new(9);
        let mut beings = BeingsWorld::new(9, &planet, 90);
        for i in 0..beings.len() {
            beings.x[i] = 200.0;
            beings.y[i] = 200.0;
            beings.health[i] = 0.10;
            beings.energy[i] = 30.0;
        }
        let materials_before = civ.tribes[0].materials;
        hazards.spawn_industrial_accident(200.0, 200.0, 1, 4.0);
        let mut conflict = ConflictSystem::new(9);
        conflict.apply_incident_casualties(&mut civ, &mut beings, &mut hazards, 1.0, 4.0);
        assert!(conflict.total_incident_casualties > 0);
        assert!(conflict.total_economic_damage > 0.0);
        assert!(civ.tribes[0].materials < materials_before);
        let incident = hazards.incidents.first().unwrap();
        assert!(incident.casualties > 0);
        let _ = planet.temp.len();
    }

    #[test]
    fn nuclear_strike_is_catastrophic_and_leaves_fallout() {
        let mut civ = CivilizationSystem::new(5);
        civ.tribes
            .push(test_tribe(1, 200.0, 200.0, TechEra::Aerospace, 0));
        civ.tribes
            .push(test_tribe(2, 215.0, 200.0, TechEra::Metallurgy, 0));
        let mut conflict = ConflictSystem::new(5);
        conflict.set_warheads(1, 1);
        conflict.declare_war(&mut civ, 1, 2, CasusBelli::ResourceScarcity, 30.0);

        let mut planet = Planet::generate(5);
        let mut weather = WeatherSystem::new(5, &planet);
        let mut hazards = HazardsSystem::new(5);
        let mut space = SpaceProgram::new(5, &SolarSystem::new(5));
        let mut beings = BeingsWorld::new(5, &planet, 120);
        for i in 0..beings.len() {
            beings.x[i] = 215.0;
            beings.y[i] = 200.0;
            beings.health[i] = 0.35;
            beings.energy[i] = 20.0;
        }
        let before = beings.len();
        assert!(conflict.launch_nuclear_strike(
            &mut planet,
            &mut civ,
            &mut beings,
            &mut hazards,
            &mut space,
            1,
            2,
            31.0
        ));
        assert_eq!(conflict.total_nuclear_strikes, 1);
        assert!(conflict.nuclear_winter > 0.0);
        assert!(hazards
            .incidents
            .iter()
            .any(|i| i.kind == IncidentKind::NuclearFallout));
        assert!(
            conflict.total_nuclear_deaths > 0
                || beings
                    .death_cause
                    .iter()
                    .any(|c| *c == Some(DeathCause::Nuclear)),
            "expected nuclear casualties or pending nuclear deaths"
        );
        assert!(beings.len() <= before);
        assert_eq!(
            conflict.state(1).map(|s| s.warheads),
            Some(0),
            "warhead must be consumed"
        );
        assert!(
            beings.injury.total_massacres > 0,
            "nuclear strike should be remembered as a massacre"
        );
        assert_eq!(
            beings.injury.last_massacre().map(|m| m.kind),
            Some(MassacreKind::Nuclear)
        );
        assert!(
            civ.get_relation(1, 2).trust < 0.2,
            "massacre must scar the relationship"
        );
        let _ = weather.step(&mut planet, 1.0, 31.0, 0.0);
    }
}
