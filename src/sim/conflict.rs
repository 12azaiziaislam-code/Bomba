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
use crate::sim::combat_vfx::{
    BattleVfxEvent, CombatVfxWorld, NuclearVfxEvent,
};
use crate::sim::fauna::SpatialGrid;
use crate::sim::hazards::{HazardsSystem, IncidentKind};
use crate::sim::injury::{MassacreKind, MassacreRecord};
use crate::sim::institutions::ConflictStress;
use crate::sim::law::{CrimeKind, CrimeReport};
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
/// Target paper strength of one company. Companies are administrative
/// slices of `TribeWarState::army`, never a second free army pool.
pub const ARMY_COMPANY_SIZE: f32 = 40.0;
pub const MAX_COMPANIES_PER_TRIBE: usize = 4;
/// A company can only be raised when this many soldiers already exist in the
/// recruited pool, and the settlement can pay the equipment/supply cost.
const ARMY_MIN_COMPANY_STRENGTH: f32 = 12.0;
const SIEGE_DAILY_PROGRESS: f32 = 0.010;
const SIEGE_RELIEF_PROGRESS: f32 = -0.020;
pub const MAX_BATTLE_LOG: usize = 96;
const MAX_ARMY_DEATHS_PER_BATTLE: u32 = 400;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CasusBelli {
    ResourceScarcity,
    Fear,
    PoliticalAmbition,
    Retaliation,
    AllianceObligation,
    TradeDispute,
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
            CasusBelli::TradeDispute => "trade dispute",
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
    TradePact,
    Alliance,
}

impl TreatyKind {
    pub fn name(self) -> &'static str {
        match self {
            TreatyKind::Ceasefire => "ceasefire",
            TreatyKind::NonAggression => "non-aggression pact",
            TreatyKind::TradePact => "trade pact",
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArmyStance {
    Reserve,
    Front,
    Siege,
}

impl ArmyStance {
    pub fn name(self) -> &'static str {
        match self {
            ArmyStance::Reserve => "reserve",
            ArmyStance::Front => "front",
            ArmyStance::Siege => "besieging",
        }
    }
}

/// A real field formation. Its strength is a slice of the tribe's already
/// recruited `army` pool, so raising or reinforcing a company never creates
/// soldiers for free. Supply and equipment are drawn from the settlement each
/// step; unsupplied companies lose morale and desert.
#[derive(Clone, Debug)]
pub struct Army {
    pub id: u32,
    pub tribe_id: u32,
    pub name: String,
    pub strength: f32,
    pub supply: f32,
    pub morale: f32,
    pub equipment: f32,
    pub experience: f32,
    pub x: f32,
    pub y: f32,
    pub front_id: Option<u32>,
    pub stance: ArmyStance,
    pub active: bool,
    pub battles: u32,
    pub casualties: u64,
}

impl Army {
    pub fn new(id: u32, tribe_id: u32, name: String, x: f32, y: f32) -> Self {
        Self {
            id,
            tribe_id,
            name,
            strength: 0.0,
            supply: 0.55,
            morale: 0.55,
            equipment: 0.35,
            experience: 0.0,
            x,
            y,
            front_id: None,
            stance: ArmyStance::Reserve,
            active: true,
            battles: 0,
            casualties: 0,
        }
    }

    /// Deterministic battlefield power. Terrain is the defender's advantage
    /// multiplier; attackers pass 1.0.
    pub fn effective_power(&self, terrain: f32, leadership: f32) -> f32 {
        self.strength.max(0.0)
            * (0.35 + 0.65 * self.morale.clamp(0.0, 1.0))
            * (0.45 + 0.55 * self.equipment.clamp(0.0, 1.0))
            * (0.35 + 0.65 * self.supply.clamp(0.0, 1.0))
            * (0.75 + 0.25 * leadership.clamp(0.0, 1.0))
            * terrain.clamp(0.60, 1.60)
    }

    pub fn summary(&self) -> String {
        format!(
            "{} — {:.0} troops, supply {:.0}%, morale {:.0}%, equipment {:.0}% ({})",
            self.name,
            self.strength,
            self.supply * 100.0,
            self.morale * 100.0,
            self.equipment * 100.0,
            self.stance.name()
        )
    }
}

/// Inputs to a conventional battle. Every term is observable: committed
/// strength, supply state, morale, equipment, leadership and terrain. There is
/// no random damage roll; the outcome is a pure function of these values.
#[derive(Clone, Copy, Debug)]
pub struct BattleSetup {
    pub attacker_strength: f32,
    pub defender_strength: f32,
    pub attacker_supply: f32,
    pub defender_supply: f32,
    pub attacker_morale: f32,
    pub defender_morale: f32,
    pub attacker_equipment: f32,
    pub defender_equipment: f32,
    pub attacker_leadership: f32,
    pub defender_leadership: f32,
    /// >1 favors the defender (high ground, fortified settlement).
    pub terrain: f32,
}

impl Default for BattleSetup {
    fn default() -> Self {
        Self {
            attacker_strength: 1.0,
            defender_strength: 1.0,
            attacker_supply: 0.7,
            defender_supply: 0.7,
            attacker_morale: 0.6,
            defender_morale: 0.6,
            attacker_equipment: 0.5,
            defender_equipment: 0.5,
            attacker_leadership: 0.5,
            defender_leadership: 0.5,
            terrain: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BattleOutcomeKind {
    AttackerVictory,
    DefenderVictory,
    Stalemate,
}

impl BattleOutcomeKind {
    pub fn name(self) -> &'static str {
        match self {
            BattleOutcomeKind::AttackerVictory => "attacker victory",
            BattleOutcomeKind::DefenderVictory => "defender victory",
            BattleOutcomeKind::Stalemate => "indecisive",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BattleOutcome {
    pub attacker_power: f32,
    pub defender_power: f32,
    /// Attacker share of total effective power, 0..1.
    pub odds: f32,
    pub kind: BattleOutcomeKind,
    pub attacker_won: bool,
    pub attacker_loss_fraction: f32,
    pub defender_loss_fraction: f32,
    pub attacker_casualties: u32,
    pub defender_casualties: u32,
}

/// Resolve a battle deterministically from real strength, supply, morale,
/// equipment, leadership and terrain. The only stochastic choices in the war
/// layer are diplomatic rolls and which asset a raid targets; winners are
/// never scripted or rolled.
pub fn resolve_battle(setup: BattleSetup) -> BattleOutcome {
    let a_morale = setup.attacker_morale.clamp(0.0, 1.0);
    let d_morale = setup.defender_morale.clamp(0.0, 1.0);
    let a_supply = setup.attacker_supply.clamp(0.0, 1.0);
    let d_supply = setup.defender_supply.clamp(0.0, 1.0);
    let a_equip = setup.attacker_equipment.clamp(0.0, 1.0);
    let d_equip = setup.defender_equipment.clamp(0.0, 1.0);
    let a_lead = setup.attacker_leadership.clamp(0.0, 1.0);
    let d_lead = setup.defender_leadership.clamp(0.0, 1.0);
    let attacker_power = setup.attacker_strength.max(0.0)
        * (0.35 + 0.65 * a_morale)
        * (0.45 + 0.55 * a_equip)
        * (0.35 + 0.65 * a_supply)
        * (0.75 + 0.25 * a_lead);
    let defender_power = setup.defender_strength.max(0.0)
        * (0.35 + 0.65 * d_morale)
        * (0.45 + 0.55 * d_equip)
        * (0.35 + 0.65 * d_supply)
        * (0.75 + 0.25 * d_lead)
        * setup.terrain.clamp(0.60, 1.60);
    let total = attacker_power + defender_power;
    let odds = if total > 0.0 {
        (attacker_power / total).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let margin = (odds - 0.5).abs();
    let kind = if margin < 0.035 {
        BattleOutcomeKind::Stalemate
    } else if odds >= 0.5 {
        BattleOutcomeKind::AttackerVictory
    } else {
        BattleOutcomeKind::DefenderVictory
    };
    let attacker_won = odds >= 0.5;
    let base = 0.045 + margin * 0.34;
    let mut attacker_loss = base + (1.0 - odds) * 0.07 + (1.0 - a_supply) * 0.055;
    let mut defender_loss = base + odds * 0.07 + (1.0 - d_supply) * 0.055;
    if attacker_won {
        attacker_loss *= 0.82;
        defender_loss *= 1.18;
    } else {
        attacker_loss *= 1.18;
        defender_loss *= 0.82;
    }
    let attacker_loss_fraction = attacker_loss.clamp(0.015, 0.55);
    let defender_loss_fraction = defender_loss.clamp(0.015, 0.55);
    let attacker_casualties =
        (setup.attacker_strength.max(0.0) * attacker_loss_fraction).round() as u32;
    let defender_casualties =
        (setup.defender_strength.max(0.0) * defender_loss_fraction).round() as u32;
    BattleOutcome {
        attacker_power,
        defender_power,
        odds,
        kind,
        attacker_won,
        attacker_loss_fraction,
        defender_loss_fraction,
        attacker_casualties: attacker_casualties.min(MAX_ARMY_DEATHS_PER_BATTLE),
        defender_casualties: defender_casualties.min(MAX_ARMY_DEATHS_PER_BATTLE),
    }
}

/// The geographic frontier between two warring tribes. `control_a` is the
/// share of the front held by side A; it moves with real battle outcomes and
/// decides when an army can push into a siege.
#[derive(Clone, Debug)]
pub struct WarFront {
    pub id: u32,
    pub war_id: u64,
    pub a: u32,
    pub b: u32,
    pub x: f32,
    pub y: f32,
    pub control_a: f32,
    pub days: f32,
    pub battles: u32,
    pub active: bool,
}

impl WarFront {
    pub fn control_for(&self, tribe_id: u32) -> f32 {
        if tribe_id == self.a {
            self.control_a
        } else if tribe_id == self.b {
            1.0 - self.control_a
        } else {
            0.5
        }
    }

    pub fn summary(&self) -> String {
        format!(
            "front {:.0},{} — {} holds {:.0}%, {} battles, {:.0} days",
            self.x,
            self.y,
            self.a,
            self.control_a * 100.0,
            self.battles,
            self.days
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerritoryChangeKind {
    SiteCaptured,
    SettlementBesieged,
    SettlementCaptured,
    PeaceAnnexation,
}

impl TerritoryChangeKind {
    pub fn name(self) -> &'static str {
        match self {
            TerritoryChangeKind::SiteCaptured => "site captured",
            TerritoryChangeKind::SettlementBesieged => "settlement besieged",
            TerritoryChangeKind::SettlementCaptured => "settlement captured",
            TerritoryChangeKind::PeaceAnnexation => "annexed at peace",
        }
    }
}

#[derive(Clone, Debug)]
pub struct TerritoryChange {
    pub year: f64,
    pub war_id: u64,
    pub winner: u32,
    pub loser: u32,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub kind: TerritoryChangeKind,
    pub sites: u32,
}

/// A real siege of a settlement. Progress grows from the besieger's effective
/// power against the garrison and fortifications; the defender's food is
/// consumed, civilians starve, and capture transfers the settlement's sites to
/// the occupier. A siege also closes the defender's space launch clearance.
#[derive(Clone, Debug)]
pub struct Siege {
    pub id: u32,
    pub war_id: u64,
    pub attacker: u32,
    pub defender: u32,
    pub x: f32,
    pub y: f32,
    pub progress: f32,
    pub days: f32,
    pub supply_cut: bool,
    pub active: bool,
    pub captured: bool,
    pub started_year: f64,
    pub resolved_year: Option<f64>,
    pub attacker_army: Option<u32>,
    pub defender_garrison: f32,
}

impl Siege {
    pub fn summary(&self) -> String {
        format!(
            "siege of {:.0},{} — {:.0}% invested, {:.0} days, supply {}",
            self.x,
            self.y,
            self.progress * 100.0,
            self.days,
            if self.supply_cut { "cut" } else { "open" }
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeaceTermKind {
    WhitePeace,
    Tribute,
    Territory,
    Disarmament,
}

impl PeaceTermKind {
    pub fn name(self) -> &'static str {
        match self {
            PeaceTermKind::WhitePeace => "white peace",
            PeaceTermKind::Tribute => "tribute",
            PeaceTermKind::Territory => "territory",
            PeaceTermKind::Disarmament => "disarmament",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PeaceTerms {
    pub kind: PeaceTermKind,
    /// Share of the losing side's stocks paid as reparations.
    pub reparations_share: f32,
    pub annex_sites: bool,
    pub disarmament: bool,
    pub truce_days: f32,
    /// True when the proposer is the side conceding material terms.
    pub proposer_concedes: bool,
}

impl Default for PeaceTerms {
    fn default() -> Self {
        Self {
            kind: PeaceTermKind::WhitePeace,
            reparations_share: 0.0,
            annex_sites: false,
            disarmament: false,
            truce_days: 220.0,
            proposer_concedes: false,
        }
    }
}

impl PeaceTerms {
    pub fn describe(&self, proposer: &str, enemy: &str) -> String {
        let payer = if self.proposer_concedes {
            proposer
        } else {
            enemy
        };
        match self.kind {
            PeaceTermKind::WhitePeace => "white peace: no reparations, no territory".to_string(),
            PeaceTermKind::Tribute => format!(
                "{} pays {:.0}% of its stocks to {}",
                payer,
                self.reparations_share * 100.0,
                if self.proposer_concedes { enemy } else { proposer }
            ),
            PeaceTermKind::Territory => format!(
                "{} pays {:.0}% tribute and cedes occupied sites to {}",
                payer,
                self.reparations_share * 100.0,
                if self.proposer_concedes { enemy } else { proposer }
            ),
            PeaceTermKind::Disarmament => format!(
                "{} pays {:.0}% tribute and demobilizes part of its army",
                payer,
                self.reparations_share * 100.0
            ),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PeaceOffer {
    pub id: u32,
    pub war_id: u64,
    pub from: u32,
    pub to: u32,
    pub terms: PeaceTerms,
    pub chance: f32,
    pub created_year: f64,
    pub expires_year: f64,
    pub accepted: bool,
    pub resolved: bool,
}

#[derive(Clone, Debug)]
pub struct BattleLogEntry {
    pub id: u32,
    pub war_id: u64,
    pub year: f64,
    pub attacker: u32,
    pub defender: u32,
    pub x: f32,
    pub y: f32,
    pub attacker_strength: f32,
    pub defender_strength: f32,
    pub attacker_casualties: u32,
    pub defender_casualties: u32,
    pub killed: u32,
    pub odds: f32,
    pub terrain: f32,
    pub attacker_supply: f32,
    pub defender_supply: f32,
    pub attacker_morale: f32,
    pub defender_morale: f32,
    pub attacker_leadership: f32,
    pub defender_leadership: f32,
    pub winner: u32,
    pub kind: BattleOutcomeKind,
}

impl BattleLogEntry {
    pub fn summary(&self, attacker: &str, defender: &str) -> String {
        format!(
            "{} vs {} — {} ({:.0}% odds), {:.0}/{:.0} troops, {} army losses, {} dead",
            attacker,
            defender,
            self.kind.name(),
            self.odds * 100.0,
            self.attacker_strength,
            self.defender_strength,
            self.attacker_casualties + self.defender_casualties,
            self.killed
        )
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
    /// Market-price stress (food/ore/goods above long-run base prices).
    pub price: f32,
    /// Prize value of enemy mines, fields, ports and trade routes.
    pub strategic: f32,
    pub fear: f32,
    pub politics: f32,
    pub opportunity: f32,
    pub trust: f32,
    pub deterrence: f32,
    pub treaty_penalty: f32,
    pub total: f32,
    pub cause: CasusBelli,
}

/// A physical asset that makes a place worth fighting over. Sites are derived
/// from real buildings (workshops -> mines, farm plots -> fields, markets ->
/// ports) and can also be created explicitly by sandbox tooling/tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SiteKind {
    Mine,
    Field,
    Port,
}

impl SiteKind {
    pub fn name(self) -> &'static str {
        match self {
            SiteKind::Mine => "mine",
            SiteKind::Field => "field",
            SiteKind::Port => "port",
        }
    }
}

#[derive(Clone, Debug)]
pub struct StrategicSite {
    pub id: u32,
    pub kind: SiteKind,
    pub name: String,
    pub x: f32,
    pub y: f32,
    pub owner: u32,
    /// A foreign power physically holding the site. While set, all output
    /// flows to the occupier, not the legal owner.
    pub occupier: Option<u32>,
    /// 0..1 structural integrity. At zero the site produces nothing and has
    /// already generated refugees.
    pub integrity: f32,
    /// True once razed; prevents duplicate refugee/event records.
    pub destroyed: bool,
    /// Base output per day at full integrity.
    pub output_per_day: f32,
    /// Building this site was synthesized from, if any.
    pub source_building: Option<u32>,
}

impl StrategicSite {
    pub fn operational(&self) -> bool {
        self.integrity > 0.05
    }

    pub fn effective_owner(&self) -> u32 {
        self.occupier.unwrap_or(self.owner)
    }

    pub fn output(&self) -> f32 {
        if self.operational() {
            self.output_per_day * self.integrity
        } else {
            0.0
        }
    }

    pub fn value(&self) -> f32 {
        self.output() * 12.0 + self.integrity * 2.0
    }
}

/// Record of a foreign army holding a settlement or asset. Tribute is real:
/// the occupier skims a fraction of the victim's stock each step.
#[derive(Clone, Debug)]
pub struct Occupation {
    pub id: u32,
    pub victim: u32,
    pub occupier: u32,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub since_year: f64,
    pub active: bool,
}

#[derive(Clone, Debug)]
pub struct Reparation {
    pub war_id: u64,
    pub payer: u32,
    pub receiver: u32,
    pub food: f32,
    pub ore: f32,
    pub goods: f32,
    pub materials: f32,
    pub year: f64,
}

#[derive(Clone, Debug)]
pub struct Betrayal {
    pub ally: u32,
    pub betrayed: u32,
    pub aggressor: u32,
    pub year: f64,
    pub reason: &'static str,
}

/// A diplomatic mission. Envoys are resolved when they arrive, but every
/// mission is recorded so the UI/save can show who talked to whom and whether
/// the offer was accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvoyPurpose {
    ProposeTradePact,
    ProposeAlliance,
    SueForPeace,
}

impl EnvoyPurpose {
    pub fn name(self) -> &'static str {
        match self {
            EnvoyPurpose::ProposeTradePact => "trade pact",
            EnvoyPurpose::ProposeAlliance => "alliance",
            EnvoyPurpose::SueForPeace => "peace",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Envoy {
    pub id: u32,
    pub from: u32,
    pub to: u32,
    pub purpose: EnvoyPurpose,
    pub sent_year: f64,
    pub success: bool,
    pub resolved: bool,
}

/// Numbers-only diplomacy snapshot for UI and telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DiplomacyReadout {
    pub envoys_sent: u64,
    pub envoys_succeeded: u64,
    pub active_treaties: u32,
    pub alliances: u32,
    pub trade_pacts: u32,
    pub non_aggression: u32,
    pub active_wars: u32,
    pub wars_declared: u64,
    pub betrayals: u64,
    pub last_war_pressure: f32,
}

pub struct ConflictSystem {
    pub states: Vec<TribeWarState>,
    pub wars: Vec<War>,
    pub treaties: Vec<Treaty>,
    /// Strategic mines, fields, ports and the buildings they represent.
    pub sites: Vec<StrategicSite>,
    pub occupations: Vec<Occupation>,
    pub reparations: Vec<Reparation>,
    pub betrayals: Vec<Betrayal>,
    pub envoys: Vec<Envoy>,
    /// Field companies, fronts, sieges and negotiated peace offers.
    pub armies: Vec<Army>,
    pub fronts: Vec<WarFront>,
    pub sieges: Vec<Siege>,
    pub peace_offers: Vec<PeaceOffer>,
    pub battle_log: VecDeque<BattleLogEntry>,
    pub territory_changes: Vec<TerritoryChange>,
    pub event_log: VecDeque<String>,
    /// Presentation-only battle effects and recent-hit feed. Never serialized.
    pub vfx: CombatVfxWorld,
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
    pub total_famine_deaths: u64,
    pub total_occupied_sites: u64,
    pub total_sites_destroyed: u64,
    pub total_reparations: u64,
    pub total_betrayals: u64,
    pub total_trade_pacts: u64,
    pub total_envoys: u64,
    pub total_envoys_succeeded: u64,
    pub total_alliances: u64,
    pub total_mobilizations: u64,
    pub total_army_deaths: u64,
    pub total_sieges: u64,
    pub total_settlements_captured: u64,
    pub total_peace_offers: u64,
    pub total_battles_resolved: u64,
    pub last_famine_pressure: f32,
    pub nuclear_winter: f32,
    pub global_fallout: f32,
    pub last_war_pressure: f32,
    pub(crate) next_war_id: u64,
    pub(crate) next_treaty_id: u32,
    pub(crate) next_site_id: u32,
    pub(crate) next_occupation_id: u32,
    pub(crate) next_envoy_id: u32,
    pub(crate) next_army_id: u32,
    pub(crate) next_front_id: u32,
    pub(crate) next_siege_id: u32,
    pub(crate) next_peace_id: u32,
    pub(crate) next_battle_id: u32,
    pub(crate) decision_cooldown_days: f32,
    pub(crate) treaty_cooldown_days: f32,
    pub(crate) envoy_cooldown_days: f32,
    pub(crate) famine_cooldown_days: f32,
    pub(crate) last_nuclear_year: f64,
    rng: StdRng,
}

impl ConflictSystem {
    pub fn new(seed: u64) -> Self {
        Self {
            states: Vec::new(),
            wars: Vec::new(),
            treaties: Vec::new(),
            sites: Vec::new(),
            occupations: Vec::new(),
            reparations: Vec::new(),
            betrayals: Vec::new(),
            envoys: Vec::new(),
            armies: Vec::new(),
            fronts: Vec::new(),
            sieges: Vec::new(),
            peace_offers: Vec::new(),
            battle_log: VecDeque::with_capacity(MAX_BATTLE_LOG),
            territory_changes: Vec::new(),
            event_log: VecDeque::with_capacity(48),
            vfx: CombatVfxWorld::new(),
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
            total_famine_deaths: 0,
            total_occupied_sites: 0,
            total_sites_destroyed: 0,
            total_reparations: 0,
            total_betrayals: 0,
            total_trade_pacts: 0,
            total_envoys: 0,
            total_envoys_succeeded: 0,
            total_alliances: 0,
            total_mobilizations: 0,
            total_army_deaths: 0,
            total_sieges: 0,
            total_settlements_captured: 0,
            total_peace_offers: 0,
            total_battles_resolved: 0,
            last_famine_pressure: 0.0,
            nuclear_winter: 0.0,
            global_fallout: 0.0,
            last_war_pressure: 0.0,
            next_war_id: 1,
            next_treaty_id: 1,
            next_site_id: 1,
            next_occupation_id: 1,
            next_envoy_id: 1,
            next_army_id: 1,
            next_front_id: 1,
            next_siege_id: 1,
            next_peace_id: 1,
            next_battle_id: 1,
            decision_cooldown_days: 4.0,
            treaty_cooldown_days: 8.0,
            envoy_cooldown_days: 10.0,
            famine_cooldown_days: 2.0,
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

    /// Nuclear winter, a siege of the home settlement, or total war
    /// exhaustion closes the launch window. A distant war on its own does not:
    /// the launchpad must still be physically held and staffed.
    pub fn space_launch_allowed(&self, tribe_id: u32) -> bool {
        if self.nuclear_winter >= 0.35 {
            return false;
        }
        if self
            .sieges
            .iter()
            .any(|s| s.active && s.defender == tribe_id)
        {
            return false;
        }
        if self
            .state(tribe_id)
            .map(|s| s.war_exhaustion >= 0.95)
            .unwrap_or(false)
        {
            return false;
        }
        true
    }

    pub fn armies_of(&self, tribe_id: u32) -> impl Iterator<Item = &Army> {
        self.armies
            .iter()
            .filter(move |a| a.active && a.tribe_id == tribe_id && a.strength > 0.5)
    }

    pub fn army_strength_of(&self, tribe_id: u32) -> f32 {
        self.armies_of(tribe_id).map(|a| a.strength).sum()
    }

    pub fn fronts_of(&self, tribe_id: u32) -> impl Iterator<Item = &WarFront> {
        self.fronts
            .iter()
            .filter(move |f| f.active && (f.a == tribe_id || f.b == tribe_id))
    }

    pub fn sieges_of(&self, tribe_id: u32) -> impl Iterator<Item = &Siege> {
        self.sieges.iter().filter(move |s| {
            s.active && (s.attacker == tribe_id || s.defender == tribe_id)
        })
    }

    pub fn front_for_war(&self, war_id: u64) -> Option<&WarFront> {
        self.fronts.iter().find(|f| f.active && f.war_id == war_id)
    }

    pub fn front_control_for(&self, war_id: u64, tribe_id: u32) -> f32 {
        self.front_for_war(war_id)
            .map(|f| f.control_for(tribe_id))
            .unwrap_or(0.5)
    }

    pub fn leadership_of(civ: &CivilizationSystem, tribe_id: u32) -> f32 {
        let Some(t) = civ.tribes.iter().find(|t| t.id == tribe_id) else {
            return 0.4;
        };
        let (legitimacy, ambition) = civ
            .institutions
            .polity(tribe_id)
            .map(|p| (p.legitimacy, p.leader_ambition))
            .unwrap_or((0.55, 0.4));
        (0.20 + t.approval * 0.35 + legitimacy * 0.30 + ambition * 0.15).clamp(0.0, 1.0)
    }

    /// Terrain multiplier for the defender. Hills and rough ground help a
    /// garrison; a river/lake tile is a poor place to make a last stand.
    pub fn terrain_defender_advantage(planet: &Planet, x: f32, y: f32) -> f32 {
        let idx = planet.idx_at(x, y);
        if planet.biome[idx].is_water() {
            return 0.85;
        }
        let elev = planet.elevation[idx].clamp(0.0, 1.0);
        let rough = ((elev - 0.42) * 1.6).clamp(-0.10, 0.42);
        (1.0 + rough).clamp(0.85, 1.40)
    }

    fn food_ratio(civ: &CivilizationSystem, tribe_id: u32) -> f32 {
        civ.tribes
            .iter()
            .find(|t| t.id == tribe_id)
            .map(|t| {
                let pop = t.member_count.max(1) as f32;
                (t.food_stock / (pop * 2.5 + 6.0)).clamp(0.0, 1.0)
            })
            .unwrap_or(0.0)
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

    pub fn has_trade_pact(&self, a: u32, b: u32, year: f64) -> bool {
        self.active_treaty(a, b, TreatyKind::TradePact, year)
    }

    /// Real trade pacts lower transaction costs in the economy.
    pub fn trade_pact_multiplier(&self, a: u32, b: u32, year: f64) -> f32 {
        if self.has_trade_pact(a, b, year) {
            1.06
        } else {
            1.0
        }
    }

    pub fn diplomacy_readout(&self, year: f64) -> DiplomacyReadout {
        let active = self
            .treaties
            .iter()
            .filter(|t| t.active && year <= t.expires_year);
        let mut readout = DiplomacyReadout {
            envoys_sent: self.total_envoys,
            envoys_succeeded: self.total_envoys_succeeded,
            active_wars: self.wars.iter().filter(|w| w.active).count() as u32,
            wars_declared: self.total_wars_declared,
            betrayals: self.total_betrayals,
            last_war_pressure: self.last_war_pressure,
            ..Default::default()
        };
        for treaty in active {
            readout.active_treaties += 1;
            match treaty.kind {
                TreatyKind::Alliance => readout.alliances += 1,
                TreatyKind::TradePact => readout.trade_pacts += 1,
                TreatyKind::NonAggression => readout.non_aggression += 1,
                TreatyKind::Ceasefire => {}
            }
        }
        readout
    }

    // -- strategic sites ----------------------------------------------------

    /// Create an explicit strategic asset. Tests and sandbox tooling use this;
    /// the normal simulation synthesizes sites from buildings in `sync_sites`.
    pub fn add_site(
        &mut self,
        kind: SiteKind,
        x: f32,
        y: f32,
        owner: u32,
        output_per_day: f32,
    ) -> u32 {
        let id = self.next_site_id;
        self.next_site_id += 1;
        self.sites.push(StrategicSite {
            id,
            kind,
            name: format!("{} #{}", kind.name(), id),
            x,
            y,
            owner,
            occupier: None,
            integrity: 1.0,
            destroyed: false,
            output_per_day: output_per_day.max(0.0),
            source_building: None,
        });
        id
    }

    pub fn site(&self, id: u32) -> Option<&StrategicSite> {
        self.sites.iter().find(|s| s.id == id)
    }

    pub fn site_mut(&mut self, id: u32) -> Option<&mut StrategicSite> {
        self.sites.iter_mut().find(|s| s.id == id)
    }

    pub fn sites_of(&self, tribe_id: u32) -> impl Iterator<Item = &StrategicSite> {
        self.sites
            .iter()
            .filter(move |s| s.owner == tribe_id || s.occupier == Some(tribe_id))
    }

    /// Total output value a tribe draws from its mines/fields/ports, including
    /// sites it currently occupies. This is the strategic prize of attacking
    /// that tribe.
    pub fn strategic_value(&self, tribe_id: u32) -> f32 {
        self.sites
            .iter()
            .filter(|s| s.effective_owner() == tribe_id)
            .map(|s| s.value())
            .sum()
    }

    /// Rebuild strategic sites from real operational buildings. Existing
    /// occupation and damage are preserved; only ownership/location follows the
    /// underlying structure. Workshop -> mine (ore), farm -> field (food),
    /// market -> port (goods).
    pub fn sync_sites(&mut self, civ: &CivilizationSystem) {
        for tribe in &civ.tribes {
            for b in &tribe.buildings {
                if b.construction_left > 0.0 {
                    continue;
                }
                let (kind, output) = match b.kind {
                    crate::sim::civilization::BuildingKind::Workshop => (SiteKind::Mine, 0.65),
                    crate::sim::civilization::BuildingKind::FarmPlot => (SiteKind::Field, 1.15),
                    crate::sim::civilization::BuildingKind::Market => (SiteKind::Port, 0.42),
                    _ => continue,
                };
                if let Some(site) = self
                    .sites
                    .iter_mut()
                    .find(|s| s.source_building == Some(b.id))
                {
                    site.owner = tribe.id;
                    site.x = b.x;
                    site.y = b.y;
                    site.output_per_day = output;
                } else {
                    let id = self.next_site_id;
                    self.next_site_id += 1;
                    self.sites.push(StrategicSite {
                        id,
                        kind,
                        name: format!("{} {}", tribe.name, kind.name()),
                        x: b.x,
                        y: b.y,
                        owner: tribe.id,
                        occupier: None,
                        integrity: 1.0,
                        destroyed: false,
                        output_per_day: output,
                        source_building: Some(b.id),
                    });
                }
            }
        }
        // Drop sites whose source building vanished (peaceful demolition or a
        // previous war razing it physically).
        let live_buildings: Vec<u32> = civ
            .tribes
            .iter()
            .flat_map(|t| t.buildings.iter().map(|b| b.id))
            .collect();
        self.sites.retain(|s| {
            s.source_building
                .map(|bid| live_buildings.contains(&bid))
                .unwrap_or(true)
        });
    }

    /// Transfer effective control of a site. Returns false for a missing or
    /// razed site, or when the occupier is already the legal owner.
    pub fn occupy_site(&mut self, site_id: u32, occupier: u32, year: f64) -> bool {
        let (x, y, owner) = match self.site(site_id) {
            Some(s) if s.operational() => (s.x, s.y, s.owner),
            _ => return false,
        };
        if owner == occupier {
            return false;
        }
        if let Some(site) = self.site_mut(site_id) {
            site.occupier = Some(occupier);
        }
        let id = self.next_occupation_id;
        self.next_occupation_id += 1;
        self.occupations.push(Occupation {
            id,
            victim: owner,
            occupier,
            x,
            y,
            radius: 24.0,
            since_year: year,
            active: true,
        });
        self.total_occupied_sites += 1;
        true
    }

    /// Occupy a whole settlement area. All of the victim's sites inside the
    /// territory become occupied, and a standing garrison extracts a small
    /// tribute each step until the occupation ends.
    pub fn occupy_territory(
        &mut self,
        civ: &CivilizationSystem,
        victim: u32,
        occupier: u32,
        year: f64,
    ) -> u32 {
        let Some(t) = civ.tribes.iter().find(|t| t.id == victim) else {
            return 0;
        };
        let (x, y, radius) = (t.center_x, t.center_y, t.territory_radius);
        let sites: Vec<u32> = self
            .sites
            .iter()
            .filter(|s| {
                let dx = SpatialGrid::wrapped_dx(s.x, x);
                let dy = s.y - y;
                s.owner == victim && dx * dx + dy * dy <= radius * radius && s.operational()
            })
            .map(|s| s.id)
            .collect();
        let mut taken = 0;
        for id in sites {
            if self.occupy_site(id, occupier, year) {
                taken += 1;
            }
        }
        let id = self.next_occupation_id;
        self.next_occupation_id += 1;
        self.occupations.push(Occupation {
            id,
            victim,
            occupier,
            x,
            y,
            radius,
            since_year: year,
            active: true,
        });
        taken
    }

    /// Transfer a small share of an occupied settlement's stocks to its
    /// garrison. Peace deactivates the occupation, so this is temporary.
    fn collect_occupation_tribute(&mut self, civ: &mut CivilizationSystem, dt_days: f32) {
        let active: Vec<(u32, u32)> = self
            .occupations
            .iter()
            .filter(|o| o.active)
            .map(|o| (o.victim, o.occupier))
            .collect();
        for (victim, occupier) in active {
            let mut food = 0.0;
            let mut ore = 0.0;
            let mut goods = 0.0;
            if let Some(v) = civ.tribes.iter_mut().find(|t| t.id == victim) {
                let rate = (0.004 * dt_days).clamp(0.0, 0.05);
                food = v.food_stock * rate;
                ore = v.ore_stock * rate;
                goods = v.goods_stock * rate;
                v.food_stock -= food;
                v.ore_stock -= ore;
                v.goods_stock -= goods;
            }
            if let Some(o) = civ.tribes.iter_mut().find(|t| t.id == occupier) {
                o.food_stock = (o.food_stock + food).min(4000.0);
                o.ore_stock = (o.ore_stock + ore).min(4000.0);
                o.goods_stock = (o.goods_stock + goods).min(4000.0);
            }
        }
    }

    /// Damage an asset without necessarily razing it. Output scales with the
    /// remaining integrity, so even a partial strike has economic consequences.
    pub fn damage_site(&mut self, site_id: u32, amount: f32) -> f32 {
        let Some(site) = self.site_mut(site_id) else {
            return 0.0;
        };
        let before = site.integrity;
        site.integrity = (site.integrity - amount.max(0.0)).clamp(0.0, 1.0);
        before - site.integrity
    }

    /// Raze a site. Destruction is physical: it stops output immediately,
    /// displaces nearby people, and (for fields) makes famine more likely.
    pub fn destroy_site(
        &mut self,
        site_id: u32,
        civ: &CivilizationSystem,
        beings: &mut BeingsWorld,
        year: f64,
    ) -> bool {
        let Some(site) = self.site(site_id) else {
            return false;
        };
        if site.destroyed {
            return false;
        }
        let (x, y, owner, kind, name) =
            (site.x, site.y, site.owner, site.kind, site.name.clone());
        if let Some(site) = self.site_mut(site_id) {
            site.integrity = 0.0;
            site.occupier = None;
            site.destroyed = true;
        }
        self.total_sites_destroyed += 1;
        let report = beings.apply_area_damage(x, y, 20.0, 0.55, DeathCause::Disaster);
        self.total_refugees += report.displaced as u64;
        if let Some(t) = civ.tribes.iter().find(|t| t.id == owner) {
            if t.member_count > 0 {
                self.last_famine_pressure = self.last_famine_pressure.max(0.15);
            }
        }
        self.push_log(
            year,
            format!(
                "💥 {} {} destroyed: {} displaced",
                name,
                kind.name(),
                report.displaced
            ),
        );
        true
    }

    /// Move daily production from sites to whoever controls them. Occupied
    /// sites pay the occupier, not the legal owner.
    pub fn distribute_site_output(
        &mut self,
        civ: &mut CivilizationSystem,
        dt_days: f32,
    ) -> Vec<String> {
        let mut logs = Vec::new();
        if dt_days <= 0.0 {
            return logs;
        }
        for site in &self.sites {
            let output = site.output() * dt_days;
            if output <= 0.0 {
                continue;
            }
            let recipient = site.effective_owner();
            let Some(t) = civ.tribes.iter_mut().find(|t| t.id == recipient) else {
                continue;
            };
            match site.kind {
                SiteKind::Mine => t.ore_stock = (t.ore_stock + output).min(4000.0),
                SiteKind::Field => t.food_stock = (t.food_stock + output).min(4000.0),
                SiteKind::Port => t.goods_stock = (t.goods_stock + output).min(4000.0),
            }
            if let Some(occ) = site.occupier {
                if occ != site.owner && self.rng.gen_bool(0.01) {
                    logs.push(format!(
                        "{}'s {} is occupied; output now feeds {}",
                        site.owner, site.name, occ
                    ));
                }
            }
        }
        for message in &logs {
            self.push_log(0.0, message.clone());
        }
        logs
    }

    /// Pure alliance-honoring probability. A trusted ally is never betrayed;
    /// otherwise fear of the aggressor, relative power, and the ally's own war
    /// exhaustion raise the chance, capped at 60% so betrayal can never be a
    /// certainty.
    pub fn betrayal_chance(
        &self,
        civ: &CivilizationSystem,
        ally: u32,
        defender: u32,
        aggressor: u32,
        year: f64,
    ) -> f32 {
        if !self.are_allies(ally, defender, year) {
            return 0.0;
        }
        let trust = civ.get_relation(ally, defender).trust;
        if trust >= 0.78 {
            return 0.0;
        }
        let ally_power = self.battle_power(civ, ally).max(1.0);
        let aggressor_power = self.battle_power(civ, aggressor).max(0.0);
        let power_ratio = (aggressor_power / ally_power).clamp(0.0, 2.0) * 0.5;
        let exhaustion = self.state(ally).map(|s| s.war_exhaustion).unwrap_or(0.0);
        let deterrence = self.deterrence_of(aggressor);
        let base = (1.0 - trust) * 0.40
            + power_ratio * 0.20
            + exhaustion * 0.20
            + deterrence * 0.20;
        (base - 0.10).clamp(0.0, 0.60)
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

    fn expire_treaties(&mut self, civ: &mut CivilizationSystem, year: f64) {
        for treaty in &mut self.treaties {
            if treaty.active && year > treaty.expires_year {
                treaty.active = false;
            }
        }
        for rel in &mut civ.relations {
            rel.trade_pact = self.treaties.iter().any(|t| {
                t.active
                    && t.kind == TreatyKind::TradePact
                    && t.involves(rel.a)
                    && t.involves(rel.b)
                    && year <= t.expires_year
            });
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
            let politics = civ
                .institutions
                .policy_effects(tid, civ.tribes[ti].policy);
            let war_support = civ.media.war_support(tid);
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
                    + if at_war { 7.0 * politics.war } else { 0.0 })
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
                    pop * 0.16 * politics.war
                } else if threat {
                    pop * 0.06 * politics.war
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
                // Media war support is a real input: a settlement that has
                // been rallied by its press and by verified intel keeps its
                // army in the field longer than one whose stories undercut
                // the war.
                state.morale = (tribe.approval * 0.50
                    + food_ratio * 0.32
                    + (war_support - 0.50) * 0.24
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
        // Market prices are a second, independent scarcity signal: even a
        // tribe with a little stock in the granary feels pressure when food or
        // ore prices have doubled. Blockaded routes and lost sites show up in
        // these prices because the economy cannot resupply normally.
        let price = civ.economy.strategic_scarcity(a);
        let own_sites = self.sites.iter().filter(|s| s.owner == a).count() as f32;
        let lost_sites = self
            .sites
            .iter()
            .filter(|s| s.owner == a && !s.operational())
            .count() as f32;
        let disruption = (lost_sites / (own_sites + 1.0)).clamp(0.0, 1.0);
        let target_surplus = ((tb.food_stock + tb.ore_stock * 1.8 + tb.goods_stock * 1.6)
            / (pop_b * 5.0 + 12.0))
            .clamp(0.0, 1.0);
        let resource = (((food_scarcity * 0.60 + ore_scarcity * 0.40) * 0.55
            + price * 0.27
            + disruption * 0.18)
            * 0.68
            + target_surplus * 0.32)
            .clamp(0.0, 1.0);
        let target_sites = self.strategic_value(b);
        let strategic = (target_sites / (target_sites + 18.0)).clamp(0.0, 1.0);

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
        let (legitimacy, repression, ambition) = civ
            .institutions
            .polity(a)
            .map(|p| (p.legitimacy, p.repression, p.leader_ambition))
            .unwrap_or((0.62, 0.10, 0.30));
        let politics = (gov
            + policy
            + (1.0 - ta.approval).clamp(0.0, 1.0) * 0.18
            + (1.0 - legitimacy).clamp(0.0, 1.0) * 0.14
            + repression * 0.06
            + ambition * 0.04)
            .clamp(0.0, 1.0);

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
        let route_prize = (civ.economy.route_value(b) / 40.0).clamp(0.0, 1.0);
        let opportunity = (((ratio - 1.0) * 0.35) + strategic * 0.20 + route_prize * 0.07)
            .clamp(0.0, 0.72);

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
        } else if self.active_treaty(a, b, TreatyKind::TradePact, year) {
            0.22
        } else {
            0.0
        };

        let mut total = 0.38 * resource + 0.24 * fear + 0.20 * politics + 0.18 * opportunity
            - 0.30 * rel.trust
            - 0.42 * deterrence
            - treaty_penalty;
        if defender_nukes && !attacker_nukes {
            total *= 0.12;
        }
        let total = total.clamp(0.0, 1.0);
        let cause = if rel.wars > 0 && rel.trust < 0.20 {
            CasusBelli::Retaliation
        } else if price >= 0.62 && price >= resource && price >= politics {
            CasusBelli::TradeDispute
        } else if resource >= fear && resource >= politics {
            CasusBelli::ResourceScarcity
        } else if fear >= politics {
            CasusBelli::Fear
        } else {
            CasusBelli::PoliticalAmbition
        };
        WarPressure {
            resource,
            price,
            strategic,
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

    /// A declaration needs a real grievance, not just a label. Low trust, a
    /// prior war, direct scarcity, or an alliance obligation all qualify.
    /// Rich neighbours at high trust cannot be attacked "because war".
    pub fn war_has_cause(
        &self,
        civ: &CivilizationSystem,
        attacker: u32,
        defender: u32,
        cause: CasusBelli,
    ) -> bool {
        if cause == CasusBelli::Unknown {
            return false;
        }
        if cause == CasusBelli::AllianceObligation {
            return true;
        }
        let rel = civ.get_relation(attacker, defender);
        if rel.wars > 0 || rel.trust < 0.45 {
            return true;
        }
        let Some(ta) = civ.tribes.iter().find(|t| t.id == attacker) else {
            return false;
        };
        let pop = ta.member_count.max(1) as f32;
        let food_scarcity = (1.0 - ta.food_stock / (pop * 2.5 + 6.0)).clamp(0.0, 1.0);
        let ore_scarcity = (1.0 - ta.ore_stock / (pop * 1.4 + 4.0)).clamp(0.0, 1.0);
        let scarcity = food_scarcity.max(ore_scarcity * 0.8);
        match cause {
            CasusBelli::ResourceScarcity | CasusBelli::TradeDispute => scarcity > 0.25,
            CasusBelli::Fear | CasusBelli::PoliticalAmbition => {
                scarcity > 0.25 || ta.approval < 0.45
            }
            CasusBelli::Retaliation => rel.wars > 0,
            CasusBelli::AllianceObligation => true,
            CasusBelli::Unknown => false,
        }
    }

    /// Maintain real field companies as administrative slices of the already
    /// recruited army pool. New companies cost food, goods and arsenal
    /// equipment; no company is ever created from an empty pool.
    fn sync_armies(&mut self, civ: &mut CivilizationSystem, _year: f64) {
        self.armies.retain(|a| {
            a.active
                && a.strength > 0.5
                && civ.tribes.iter().any(|t| t.id == a.tribe_id)
        });
        let ids: Vec<u32> = civ.tribes.iter().map(|t| t.id).collect();
        for tid in ids {
            let state_army = self.state(tid).map(|s| s.army).unwrap_or(0.0);
            let total = self.army_strength_of(tid);
            if total > state_army + 0.01 {
                let scale = if total > 0.0 {
                    (state_army / total).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                for army in self
                    .armies
                    .iter_mut()
                    .filter(|a| a.active && a.tribe_id == tid)
                {
                    army.strength *= scale;
                    if army.strength <= 0.5 {
                        army.active = false;
                    }
                }
                continue;
            }
            if !self.is_tribe_at_war(tid) {
                continue;
            }
            let count = self
                .armies
                .iter()
                .filter(|a| a.active && a.tribe_id == tid)
                .count();
            let surplus = state_army - self.army_strength_of(tid);
            if count < MAX_COMPANIES_PER_TRIBE
                && surplus >= ARMY_MIN_COMPANY_STRENGTH
                && self.state(tid).map(|s| s.arsenal >= 0.5).unwrap_or(false)
            {
                let can_raise = if let Some(t) = civ.tribes.iter_mut().find(|t| t.id == tid) {
                    if t.member_count >= 16 && t.food_stock >= 4.0 && t.goods_stock >= 0.8 {
                        t.food_stock -= 4.0;
                        t.goods_stock -= 0.8;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if can_raise {
                    if let Some(state) = self.states.iter_mut().find(|s| s.tribe_id == tid) {
                        state.arsenal = (state.arsenal - 0.5).max(0.0);
                    }
                    let (x, y, name) = civ
                        .tribes
                        .iter()
                        .find(|t| t.id == tid)
                        .map(|t| {
                            (
                                t.center_x,
                                t.center_y,
                                format!("{} Company {}", t.name, count + 1),
                            )
                        })
                        .unwrap_or((0.0, 0.0, format!("#{} Company", tid)));
                    let id = self.next_army_id;
                    self.next_army_id += 1;
                    let mut army = Army::new(id, tid, name, x, y);
                    army.strength = surplus.min(ARMY_COMPANY_SIZE);
                    self.armies.push(army);
                    self.total_mobilizations += 1;
                }
            }
            // Reinforce from the same pool. These soldiers were already paid
            // for by `run_economy`; this only organizes them into a company.
            let mut remaining =
                self.state(tid).map(|s| s.army).unwrap_or(0.0) - self.army_strength_of(tid);
            if remaining <= 0.5 {
                continue;
            }
            for army in self
                .armies
                .iter_mut()
                .filter(|a| a.active && a.tribe_id == tid)
            {
                if remaining <= 0.5 {
                    break;
                }
                let room = (ARMY_COMPANY_SIZE - army.strength).max(0.0);
                let add = room.min(remaining);
                army.strength += add;
                remaining -= add;
            }
        }
    }

    /// Supply, pay and replace the field companies from real settlement
    /// stocks. Unsupplied troops lose morale and desert; equipment comes from
    /// the arsenal.
    fn supply_armies(&mut self, civ: &mut CivilizationSystem, dt_days: f32) {
        if dt_days <= 0.0 {
            return;
        }
        let mut attrition: Vec<(u32, f32)> = Vec::new();
        for i in 0..self.armies.len() {
            if !self.armies[i].active {
                continue;
            }
            let tid = self.armies[i].tribe_id;
            let strength = self.armies[i].strength.max(0.0);
            if strength <= 0.5 {
                self.armies[i].active = false;
                continue;
            }
            let need_food = (strength * 0.020 * dt_days).max(0.001);
            let need_goods = (strength * 0.006 * dt_days).max(0.001);
            let need_equipment = (strength * 0.002 * dt_days).max(0.001);
            let (got_food, got_goods, approval, exhaustion) =
                if let Some(t) = civ.tribes.iter_mut().find(|t| t.id == tid) {
                    let food = t.food_stock.min(need_food);
                    let goods = t.goods_stock.min(need_goods);
                    t.food_stock -= food;
                    t.goods_stock -= goods;
                    (food, goods, t.approval, 0.0)
                } else {
                    continue;
                };
            let exhaustion = self
                .state(tid)
                .map(|s| s.war_exhaustion)
                .unwrap_or(exhaustion);
            let supplied = (got_food / need_food)
                .min(got_goods / need_goods)
                .clamp(0.0, 1.0);
            let got_equipment = if let Some(s) = self.states.iter_mut().find(|s| s.tribe_id == tid)
            {
                let take = s.arsenal.min(need_equipment);
                s.arsenal -= take;
                take
            } else {
                0.0
            };
            let army = &mut self.armies[i];
            army.supply = (army.supply * 0.90 + supplied * 0.10).clamp(0.0, 1.0);
            army.equipment = if got_equipment > 0.0 {
                (army.equipment + (got_equipment / need_equipment) * 0.035 * dt_days)
                    .clamp(0.0, 1.0)
            } else {
                (army.equipment - 0.0015 * dt_days).clamp(0.0, 1.0)
            };
            let target_morale =
                (approval * 0.50 + army.supply * 0.35 + 0.10 - exhaustion * 0.30)
                    .clamp(0.0, 1.0);
            if army.supply < 0.22 {
                army.morale = (army.morale - 0.010 * dt_days).clamp(0.0, 1.0);
                let deserters = (strength * 0.0012 * dt_days).min(strength * 0.02);
                army.strength = (army.strength - deserters).max(0.0);
                attrition.push((tid, deserters));
            } else {
                let drift = (target_morale - army.morale) * 0.04 * dt_days;
                army.morale = (army.morale + drift).clamp(0.0, 1.0);
            }
            if army.strength <= 0.5 {
                army.active = false;
            }
        }
        for (tid, losses) in attrition {
            if losses <= 0.0 {
                continue;
            }
            if let Some(s) = self.states.iter_mut().find(|s| s.tribe_id == tid) {
                s.army = (s.army - losses).max(0.0);
            }
            self.total_army_deaths += losses.round() as u64;
        }
    }

    /// Create and maintain the geographic fronts of every active war. Front
    /// position follows the two capitals and the current control share; armies
    /// are stationed on their own front.
    fn sync_fronts(&mut self, civ: &CivilizationSystem, dt_days: f32) {
        let active_war_ids: Vec<u64> = self
            .wars
            .iter()
            .filter(|w| w.active)
            .map(|w| w.id)
            .collect();
        for front in &mut self.fronts {
            if !front.active {
                continue;
            }
            if !active_war_ids.contains(&front.war_id)
                || !civ.tribes.iter().any(|t| t.id == front.a)
                || !civ.tribes.iter().any(|t| t.id == front.b)
            {
                front.active = false;
            } else {
                front.days += dt_days;
            }
        }
        let wars: Vec<(u64, u32, u32)> = self
            .wars
            .iter()
            .filter(|w| w.active)
            .map(|w| (w.id, w.attacker, w.defender))
            .collect();
        for (wid, a, b) in wars {
            if self.fronts.iter().any(|f| f.active && f.war_id == wid) {
                continue;
            }
            let Some(ta) = civ.tribes.iter().find(|t| t.id == a) else {
                continue;
            };
            let Some(tb) = civ.tribes.iter().find(|t| t.id == b) else {
                continue;
            };
            let dx = SpatialGrid::wrapped_dx(ta.center_x, tb.center_x);
            let id = self.next_front_id;
            self.next_front_id += 1;
            self.fronts.push(WarFront {
                id,
                war_id: wid,
                a,
                b,
                x: (ta.center_x + dx * 0.5).rem_euclid(GRID_W as f32),
                y: (ta.center_y + (tb.center_y - ta.center_y) * 0.5)
                    .clamp(3.0, (GRID_H - 4) as f32),
                control_a: 0.5,
                days: 0.0,
                battles: 0,
                active: true,
            });
        }
        // Re-anchor each front and station armies on it.
        for front in &mut self.fronts {
            if !front.active {
                continue;
            }
            let Some(ta) = civ.tribes.iter().find(|t| t.id == front.a) else {
                continue;
            };
            let Some(tb) = civ.tribes.iter().find(|t| t.id == front.b) else {
                continue;
            };
            let dx = SpatialGrid::wrapped_dx(ta.center_x, tb.center_x);
            let dy = tb.center_y - ta.center_y;
            let bias = (front.control_a - 0.5).clamp(-0.45, 0.45);
            front.x = (ta.center_x + dx * (0.5 - bias * 0.22)).rem_euclid(GRID_W as f32);
            front.y = (ta.center_y + dy * (0.5 - bias * 0.22))
                .clamp(3.0, (GRID_H - 4) as f32);
        }
        let front_info: Vec<(u32, u64, f32, f32)> = self
            .fronts
            .iter()
            .filter(|f| f.active)
            .map(|f| (f.id, f.war_id, f.x, f.y))
            .collect();
        let war_sides: Vec<(u64, u32, u32)> = self
            .wars
            .iter()
            .filter(|w| w.active)
            .map(|w| (w.id, w.attacker, w.defender))
            .collect();
        let besieging: Vec<u32> = self
            .sieges
            .iter()
            .filter(|s| s.active)
            .map(|s| s.attacker)
            .collect();
        for army in &mut self.armies {
            if !army.active {
                continue;
            }
            let Some(&(fid, _wid, fx, fy)) = front_info.iter().find(|(_, wid, _, _)| {
                war_sides.iter().any(|(w, a, b)| {
                    w == wid && (*a == army.tribe_id || *b == army.tribe_id)
                })
            }) else {
                army.front_id = None;
                army.stance = ArmyStance::Reserve;
                continue;
            };
            army.front_id = Some(fid);
            army.x = fx;
            army.y = fy;
            army.stance = if besieging.contains(&army.tribe_id) {
                ArmyStance::Siege
            } else {
                ArmyStance::Front
            };
        }
    }

    fn battle_force(
        &self,
        civ: &CivilizationSystem,
        tribe_id: u32,
    ) -> (f32, f32, f32, f32, Option<u32>) {
        let companies: Vec<&Army> = self.armies_of(tribe_id).collect();
        if !companies.is_empty() {
            let total: f32 = companies.iter().map(|a| a.strength).sum::<f32>().max(0.1);
            let supply = companies
                .iter()
                .map(|a| a.supply * a.strength)
                .sum::<f32>()
                / total;
            let morale = companies
                .iter()
                .map(|a| a.morale * a.strength)
                .sum::<f32>()
                / total;
            let equipment = companies
                .iter()
                .map(|a| a.equipment * a.strength)
                .sum::<f32>()
                / total;
            let first = companies.iter().max_by(|a, b| {
                a.strength
                    .partial_cmp(&b.strength)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            // Any soldiers still in the pool are the regimental reserve. They
            // are already recruited and paid for; include them so four
            // companies do not truncate a large army's real strength.
            let pool = self.state(tribe_id).map(|s| s.army).unwrap_or(total);
            let strength = total.max(pool.min(total + 240.0));
            return (
                strength,
                supply,
                morale,
                equipment,
                first.map(|a| a.id),
            );
        }
        let state = self.state(tribe_id);
        let pop = civ
            .tribes
            .iter()
            .find(|t| t.id == tribe_id)
            .map(|t| t.member_count.max(1) as f32)
            .unwrap_or(1.0);
        let strength = state.map(|s| s.army).unwrap_or(0.0).max(pop * 0.02);
        let morale = state.map(|s| s.morale).unwrap_or(0.5);
        let supply = Self::food_ratio(civ, tribe_id).max(0.15);
        let equipment = state
            .map(|s| (s.arsenal / 30.0).clamp(0.10, 1.0))
            .unwrap_or(0.15);
        (strength, supply, morale, equipment, None)
    }

    fn apply_army_losses(&mut self, tribe_id: u32, losses: f32) {
        if losses <= 0.0 {
            return;
        }
        let total: f32 = self.army_strength_of(tribe_id);
        if total > 0.1 {
            let mut remaining = losses.min(total);
            for army in self
                .armies
                .iter_mut()
                .filter(|a| a.active && a.tribe_id == tribe_id)
            {
                if remaining <= 0.0 {
                    break;
                }
                let share = (losses.min(total) * army.strength / total).min(remaining);
                army.strength = (army.strength - share).max(0.0);
                army.casualties += share.round() as u64;
                remaining -= share;
                if army.strength <= 0.5 {
                    army.active = false;
                }
            }
        }
        if let Some(state) = self.states.iter_mut().find(|s| s.tribe_id == tribe_id) {
            state.army = (state.army - losses).max(0.0);
            state.morale = (state.morale - losses * 0.0015).clamp(0.0, 1.0);
            state.war_exhaustion =
                (state.war_exhaustion + losses * 0.0008).min(1.0);
        }
        self.total_army_deaths += losses.round() as u64;
    }

    fn apply_front_result(&mut self, war_id: u64, winner: u32, loser: u32, margin: f32) {
        let Some(front) = self.fronts.iter_mut().find(|f| f.active && f.war_id == war_id) else {
            return;
        };
        let shift = (0.035 + margin * 0.16).clamp(0.02, 0.20);
        if winner == front.a {
            front.control_a = (front.control_a + shift).clamp(0.03, 0.97);
        } else if winner == front.b {
            front.control_a = (front.control_a - shift).clamp(0.03, 0.97);
        }
        front.battles += 1;
        let _ = loser;
    }

    /// Begin a siege of `defender`'s settlement. Requires an active war and a
    /// real field force; one siege per attacker/defender pair.
    pub fn start_siege(
        &mut self,
        civ: &CivilizationSystem,
        war_id: u64,
        attacker: u32,
        defender: u32,
        year: f64,
    ) -> Option<u32> {
        let war = self
            .wars
            .iter()
            .find(|w| w.id == war_id && w.active && w.involves(attacker) && w.involves(defender))?;
        let _ = war;
        if self.sieges.iter().any(|s| {
            s.active && s.attacker == attacker && s.defender == defender
        }) {
            return None;
        }
        if self.occupations.iter().any(|o| {
            o.active && o.victim == defender && o.occupier == attacker
        }) {
            return None;
        }
        let t = civ.tribes.iter().find(|t| t.id == defender)?;
        let field = self.army_strength_of(attacker);
        let pool = self.state(attacker).map(|s| s.army).unwrap_or(0.0);
        if field.max(pool) < 5.0 {
            return None;
        }
        let garrison = self.state(defender).map(|s| s.army).unwrap_or(0.0)
            + t.member_count as f32 * 0.03
            + 2.0;
        let attacker_name = civ
            .tribes
            .iter()
            .find(|t| t.id == attacker)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| format!("#{}", attacker));
        let defender_name = t.name.clone();
        let id = self.next_siege_id;
        self.next_siege_id += 1;
        self.sieges.push(Siege {
            id,
            war_id,
            attacker,
            defender,
            x: t.center_x,
            y: t.center_y,
            progress: 0.0,
            days: 0.0,
            supply_cut: true,
            active: true,
            captured: false,
            started_year: year,
            resolved_year: None,
            attacker_army: self
                .armies_of(attacker)
                .max_by(|a, b| {
                    a.strength
                        .partial_cmp(&b.strength)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|a| a.id),
            defender_garrison: garrison,
        });
        self.total_sieges += 1;
        self.territory_changes.push(TerritoryChange {
            year,
            war_id,
            winner: attacker,
            loser: defender,
            x: t.center_x,
            y: t.center_y,
            radius: t.territory_radius,
            kind: TerritoryChangeKind::SettlementBesieged,
            sites: 0,
        });
        self.push_log(
            year,
            format!("🏰 {} laid siege to {}", attacker_name, defender_name),
        );
        Some(id)
    }

    /// Advance every active siege. The defender eats through its stocks; if
    /// the besieger's field power collapses the siege is lifted, otherwise a
    /// fully invested settlement is captured and occupied.
    fn step_sieges(
        &mut self,
        civ: &mut CivilizationSystem,
        beings: &mut BeingsWorld,
        dt_days: f32,
        year: f64,
    ) {
        if dt_days <= 0.0 {
            return;
        }
        for i in 0..self.sieges.len() {
            if !self.sieges[i].active {
                continue;
            }
            let (wid, attacker, defender, old_days) = {
                let s = &self.sieges[i];
                (s.war_id, s.attacker, s.defender, s.days)
            };
            let war_ok = self
                .wars
                .iter()
                .any(|w| w.id == wid && w.active && w.involves(attacker) && w.involves(defender));
            if !war_ok {
                self.sieges[i].active = false;
                self.sieges[i].resolved_year = Some(year);
                continue;
            }
            let Some(td) = civ.tribes.iter().find(|t| t.id == defender) else {
                self.sieges[i].active = false;
                continue;
            };
            let (td_x, td_y, td_radius, td_name, td_pop, td_workshops) = (
                td.center_x,
                td.center_y,
                td.territory_radius,
                td.name.clone(),
                td.member_count as f32,
                td.workshops as f32,
            );
            let Some(ta) = civ.tribes.iter().find(|t| t.id == attacker) else {
                self.sieges[i].active = false;
                continue;
            };
            let ta_workshops = ta.workshops as f32;
            let field = self.army_strength_of(attacker);
            let pool = self.state(attacker).map(|s| s.army).unwrap_or(0.0);
            let attacker_supply = self
                .armies_of(attacker)
                .map(|a| a.supply)
                .fold(0.0_f32, f32::max)
                .max(0.25);
            let attacker_morale = self.state(attacker).map(|s| s.morale).unwrap_or(0.5);
            let attacker_power = field.max(pool)
                * (0.45 + 0.55 * attacker_supply)
                * (0.55 + 0.45 * attacker_morale);
            let fort = ta_workshops * 0.10
                + self
                    .sites
                    .iter()
                    .filter(|s| s.owner == defender && s.operational())
                    .count() as f32
                    * 0.35;
            let defender_power = self.state(defender).map(|s| s.army).unwrap_or(0.0) * 0.65
                + td_pop * 0.025
                + fort
                + 2.0;
            let ratio = attacker_power / (defender_power + 1.0);
            let days = old_days + dt_days;
            let progress = if ratio < 0.45 {
                (self.sieges[i].progress + SIEGE_RELIEF_PROGRESS * dt_days).clamp(-0.3, 1.0)
            } else {
                (self.sieges[i].progress
                    + (SIEGE_DAILY_PROGRESS + ratio * 0.008).clamp(0.004, 0.030) * dt_days)
                    .clamp(0.0, 1.0)
            };
            self.sieges[i].days = days;
            self.sieges[i].progress = progress;
            self.sieges[i].supply_cut = true;
            if progress < -0.25 {
                self.sieges[i].active = false;
                self.sieges[i].resolved_year = Some(year);
                self.push_log(
                    year,
                    format!("🏳 The siege of {} was lifted", td_name),
                );
                continue;
            }
            // The garrison and civilians eat the stored food. A long siege
            // kills through the same population model as famine.
            if let Some(t) = civ.tribes.iter_mut().find(|t| t.id == defender) {
                let drain = (0.0045 * dt_days).clamp(0.0, 0.08);
                t.food_stock *= 1.0 - drain;
                t.approval = (t.approval - 0.0015 * dt_days).max(0.03);
            }
            let starvation_tick = (days / 18.0).floor() > (old_days / 18.0).floor();
            if starvation_tick {
                let report = beings.apply_area_damage(
                    self.sieges[i].x,
                    self.sieges[i].y,
                    (td_radius * 0.8).clamp(10.0, 34.0),
                    0.10,
                    DeathCause::Starvation,
                );
                self.total_refugees += report.displaced as u64;
                if report.killed > 0 {
                    self.push_log(
                        year,
                        format!(
                            "🍞 Siege starvation in {}: {} died, {} fled",
                            td_name, report.killed, report.displaced
                        ),
                    );
                }
            }
            if progress < 1.0 {
                continue;
            }
            // Capture: transfer every operational site in the settlement's
            // territory to the occupier and record the territorial change.
            let (x, y, radius, defender_name) = (td_x, td_y, td_radius, td_name);
            let sites = self.occupy_territory(civ, defender, attacker, year);
            self.territory_changes.push(TerritoryChange {
                year,
                war_id: wid,
                winner: attacker,
                loser: defender,
                x,
                y,
                radius,
                kind: TerritoryChangeKind::SettlementCaptured,
                sites,
            });
            self.total_settlements_captured += 1;
            if let Some(t) = civ.tribes.iter_mut().find(|t| t.id == defender) {
                t.approval = (t.approval - 0.12).max(0.02);
                t.food_stock *= 0.70;
            }
            if let Some(s) = self.states.iter_mut().find(|s| s.tribe_id == defender) {
                s.war_exhaustion = 1.0;
                s.morale = 0.0;
            }
            if let Some(s) = self.states.iter_mut().find(|s| s.tribe_id == attacker) {
                s.war_exhaustion = (s.war_exhaustion + 0.10).min(1.0);
            }
            self.sieges[i].active = false;
            self.sieges[i].captured = true;
            self.sieges[i].resolved_year = Some(year);
            self.push_log(
                year,
                format!(
                    "🚩 {} captured the settlement of {} ({} sites)",
                    attacker, defender_name, sites
                ),
            );
        }
    }

    /// Terms the proposer would demand or concede, derived from front control
    /// and war exhaustion. The UI and `offer_peace_with_roll` share this.
    pub fn peace_terms_for(
        &self,
        war_id: u64,
        proposer: u32,
        year: f64,
    ) -> Option<PeaceTerms> {
        let war = self
            .wars
            .iter()
            .find(|w| w.id == war_id && w.active && w.involves(proposer))?;
        let enemy = war.opponent(proposer)?;
        let control = self.front_control_for(war_id, proposer);
        let own_exh = self.state(proposer).map(|s| s.war_exhaustion).unwrap_or(0.0);
        let enemy_exh = self.state(enemy).map(|s| s.war_exhaustion).unwrap_or(0.0);
        let winning = control > 0.58 && (enemy_exh > 0.35 || year - war.started_year > 0.8);
        let losing = control < 0.42 || (control < 0.5 && own_exh > enemy_exh + 0.25);
        if winning {
            let kind = if control > 0.72 {
                PeaceTermKind::Territory
            } else if control > 0.64 && enemy_exh > 0.7 {
                PeaceTermKind::Disarmament
            } else {
                PeaceTermKind::Tribute
            };
            Some(PeaceTerms {
                kind,
                reparations_share: (0.06 + control * 0.14).clamp(0.06, 0.22),
                annex_sites: control > 0.68,
                disarmament: control > 0.84,
                truce_days: 260.0,
                proposer_concedes: false,
            })
        } else if losing {
            Some(PeaceTerms {
                kind: if control > 0.30 {
                    PeaceTermKind::WhitePeace
                } else {
                    PeaceTermKind::Tribute
                },
                reparations_share: ((0.5 - control) * 0.18).clamp(0.02, 0.14),
                annex_sites: false,
                disarmament: false,
                truce_days: 220.0,
                proposer_concedes: true,
            })
        } else {
            Some(PeaceTerms::default())
        }
    }

    pub fn peace_offer_chance(&self, war_id: u64, from: u32, year: f64) -> f32 {
        let Some(war) = self
            .wars
            .iter()
            .find(|w| w.id == war_id && w.active && w.involves(from))
        else {
            return 0.0;
        };
        let Some(enemy) = war.opponent(from) else {
            return 0.0;
        };
        let own = self.state(from).map(|s| s.war_exhaustion).unwrap_or(0.0);
        let other = self.state(enemy).map(|s| s.war_exhaustion).unwrap_or(0.0);
        let control = self.front_control_for(war_id, from);
        let duration = (year - war.started_year).max(0.0);
        let base = 0.05 + (own + other) * 0.32 + duration as f32 * 0.06;
        let adjustment = if control < 0.42 {
            0.18
        } else if control > 0.68 && other < 0.40 {
            -0.08
        } else {
            0.0
        };
        (base + adjustment).clamp(0.02, 0.95)
    }

    pub fn offer_peace(
        &mut self,
        civ: &mut CivilizationSystem,
        war_id: u64,
        from: u32,
        year: f64,
    ) -> bool {
        let roll = self.rng.gen_range(0.0..1.0_f32);
        self.offer_peace_with_roll(civ, war_id, from, year, roll)
    }

    /// Offer peace with an explicit roll so tests and scripted UI previews are
    /// deterministic. Acceptance is still governed by exhaustion, front
    /// control and the duration of the war.
    pub fn offer_peace_with_roll(
        &mut self,
        civ: &mut CivilizationSystem,
        war_id: u64,
        from: u32,
        year: f64,
        roll: f32,
    ) -> bool {
        let Some(war) = self
            .wars
            .iter()
            .find(|w| w.id == war_id && w.active && w.involves(from))
        else {
            return false;
        };
        let Some(to) = war.opponent(from) else {
            return false;
        };
        let Some(terms) = self.peace_terms_for(war_id, from, year) else {
            return false;
        };
        let chance = self.offer_peace_offer_chance_for_war(war_id, from, year);
        let accepted = roll.clamp(0.0, 1.0) < chance;
        let id = self.next_peace_id;
        self.next_peace_id += 1;
        self.peace_offers.push(PeaceOffer {
            id,
            war_id,
            from,
            to,
            terms,
            chance,
            created_year: year,
            expires_year: year + 0.5,
            accepted,
            resolved: true,
        });
        self.total_peace_offers += 1;
        if accepted {
            self.make_peace(civ, from, to, year);
        }
        let an = civ
            .tribes
            .iter()
            .find(|t| t.id == from)
            .map(|t| t.name.as_str())
            .unwrap_or("the proposer");
        let bn = civ
            .tribes
            .iter()
            .find(|t| t.id == to)
            .map(|t| t.name.as_str())
            .unwrap_or("the enemy");
        self.push_log(
            year,
            format!(
                "📜 {} offered {} to {} — {} ({:.0}% chance)",
                an,
                terms.describe(an, bn),
                bn,
                if accepted { "accepted" } else { "refused" },
                chance * 100.0
            ),
        );
        accepted
    }

    fn offer_peace_offer_chance_for_war(&self, war_id: u64, from: u32, year: f64) -> f32 {
        self.peace_offer_chance(war_id, from, year)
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
        // Defensive alliances are real obligations, not labels. An ally can
        // still defect when it is exhausted, distrustful, or afraid of the
        // aggressor; `betrayal_chance` is bounded so this never becomes a
        // certainty or a scripted event.
        let allies = self.allies_of(defender, year);
        for ally in allies {
            if ally == attacker {
                continue;
            }
            let chance = self.betrayal_chance(civ, ally, defender, attacker, year);
            if chance > 0.0 && self.rng.gen_bool(chance as f64) {
                let reason = if self.deterrence_of(attacker) > 0.35 {
                    "fear of the aggressor"
                } else if civ.get_relation(ally, defender).trust < 0.4 {
                    "distrust of its ally"
                } else {
                    "war exhaustion"
                };
                for t in &mut self.treaties {
                    if t.active
                        && t.kind == TreatyKind::Alliance
                        && t.involves(ally)
                        && t.involves(defender)
                    {
                        t.active = false;
                    }
                }
                {
                    let rel = civ.relation_mut(ally, defender);
                    rel.trust = (rel.trust - 0.25).max(0.0);
                    rel.truce_days = 0.0;
                }
                self.betrayals.push(Betrayal {
                    ally,
                    betrayed: defender,
                    aggressor: attacker,
                    year,
                    reason,
                });
                self.total_betrayals += 1;
                let an = civ
                    .tribes
                    .iter()
                    .find(|t| t.id == ally)
                    .map(|t| t.name.clone())
                    .unwrap_or_else(|| format!("#{}", ally));
                let dn = civ
                    .tribes
                    .iter()
                    .find(|t| t.id == defender)
                    .map(|t| t.name.clone())
                    .unwrap_or_else(|| format!("#{}", defender));
                self.push_log(
                    year,
                    format!("🗡 {} abandoned its alliance with {} ({})", an, dn, reason),
                );
                // The defection is politically useful to domestic rivals: the
                // ally's own leadership faces a treason accusation in its own
                // court, judged on evidence and the court's bias.
                if let Some(leader) = civ
                    .tribes
                    .iter()
                    .find(|t| t.id == ally)
                    .and_then(|t| t.leader_id)
                {
                    let evidence = 0.30 + self.rng.gen_range(0.0..0.20);
                    civ.institutions.report_crime(CrimeReport {
                        tribe_id: ally,
                        kind: CrimeKind::Treason,
                        accused: Some(leader),
                        victim: None,
                        evidence,
                        damage: 1.5,
                        accused_status: 0.95,
                        year,
                    });
                }
                continue;
            }
            self.declare_war_raw(civ, ally, attacker, CasusBelli::AllianceObligation, year);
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
        if !self.war_has_cause(civ, attacker, defender, cause) {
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
        for id in [a, b] {
            if let Some(state) = self.states.iter_mut().find(|s| s.tribe_id == id) {
                state.war_exhaustion *= 0.65;
            }
        }
        // The side with fewer battlefield deaths is treated as the victor;
        // exact parity falls back to relative power. The victor annexes any
        // sites it physically holds and extracts a bounded indemnity.
        let war_snapshot = self
            .wars
            .iter()
            .find(|w| {
                w.active
                    && ((w.attacker == a && w.defender == b)
                        || (w.attacker == b && w.defender == a))
            })
            .cloned();
        if let Some(war) = war_snapshot {
            let winner = if war.deaths_attacker < war.deaths_defender {
                war.attacker
            } else if war.deaths_defender < war.deaths_attacker {
                war.defender
            } else if self.battle_power(civ, war.attacker) >= self.battle_power(civ, war.defender) {
                war.attacker
            } else {
                war.defender
            };
            let loser = if winner == war.attacker {
                war.defender
            } else {
                war.attacker
            };
            self.settle_war(civ, war.id, winner, loser, year);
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
        for siege in &mut self.sieges {
            if siege.active
                && ((siege.attacker == a && siege.defender == b)
                    || (siege.attacker == b && siege.defender == a))
            {
                siege.active = false;
                siege.resolved_year = Some(year);
            }
        }
        for front in &mut self.fronts {
            if front.active
                && ((front.a == a && front.b == b) || (front.a == b && front.b == a))
            {
                front.active = false;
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

    /// Settle the material terms of a peace: occupied sites held by the victor
    /// become its territory, and the loser pays a bounded share of its stocks
    /// as reparations.
    fn settle_war(
        &mut self,
        civ: &mut CivilizationSystem,
        war_id: u64,
        winner: u32,
        loser: u32,
        year: f64,
    ) {
        let mut annexed = 0u32;
        for site in &mut self.sites {
            if site.owner == loser && site.occupier == Some(winner) {
                site.owner = winner;
                site.occupier = None;
                annexed += 1;
            } else if site.owner == winner && site.occupier == Some(loser) {
                site.occupier = None;
            }
        }
        for occ in &mut self.occupations {
            if occ.victim == loser && occ.occupier == winner {
                occ.active = false;
            }
        }
        if annexed > 0 {
            if let Some(l) = civ.tribes.iter().find(|t| t.id == loser) {
                self.territory_changes.push(TerritoryChange {
                    year,
                    war_id,
                    winner,
                    loser,
                    x: l.center_x,
                    y: l.center_y,
                    radius: l.territory_radius,
                    kind: TerritoryChangeKind::PeaceAnnexation,
                    sites: annexed,
                });
            }
        }
        let (food, ore, goods, materials) = if let Some(l) =
            civ.tribes.iter_mut().find(|t| t.id == loser)
        {
            let food = l.food_stock * 0.12;
            let ore = l.ore_stock * 0.16;
            let goods = l.goods_stock * 0.12;
            let materials = l.materials * 0.10;
            l.food_stock -= food;
            l.ore_stock -= ore;
            l.goods_stock -= goods;
            l.materials -= materials;
            l.approval = (l.approval - 0.03).max(0.05);
            (food, ore, goods, materials)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };
        if let Some(w) = civ.tribes.iter_mut().find(|t| t.id == winner) {
            w.food_stock = (w.food_stock + food).min(4000.0);
            w.ore_stock = (w.ore_stock + ore).min(4000.0);
            w.goods_stock = (w.goods_stock + goods).min(4000.0);
            w.materials = (w.materials + materials).min(4000.0);
            w.approval = (w.approval + 0.04).min(0.99);
        }
        let paid = food + ore + goods + materials;
        // A defeated leadership is politically exposed at home. The loser's
        // court may convict or acquit its own leader for the war.
        if let Some(leader) = civ
            .tribes
            .iter()
            .find(|t| t.id == loser)
            .and_then(|t| t.leader_id)
        {
            let evidence = (0.30 + annexed as f32 * 0.03).clamp(0.30, 0.65);
            civ.institutions.report_crime(CrimeReport {
                tribe_id: loser,
                kind: CrimeKind::Treason,
                accused: Some(leader),
                victim: None,
                evidence,
                damage: 3.0,
                accused_status: 0.92,
                year,
            });
        }
        if paid > 0.01 || annexed > 0 {
            self.reparations.push(Reparation {
                war_id,
                payer: loser,
                receiver: winner,
                food,
                ore,
                goods,
                materials,
                year,
            });
            self.total_reparations += 1;
            self.total_economic_damage += paid as f64;
            let wn = civ
                .tribes
                .iter()
                .find(|t| t.id == winner)
                .map(|t| t.name.clone())
                .unwrap_or_else(|| format!("#{}", winner));
            let ln = civ
                .tribes
                .iter()
                .find(|t| t.id == loser)
                .map(|t| t.name.clone())
                .unwrap_or_else(|| format!("#{}", loser));
            self.push_log(
                year,
                format!(
                    "📜 {} imposes reparations on {} ({:.0} goods, {} sites annexed)",
                    wn, ln, paid, annexed
                ),
            );
        }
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
        } else if kind == TreatyKind::TradePact {
            0.42
        } else {
            0.30
        };
        if rel.trust < min_trust {
            return false;
        }
        let already = self.active_treaty(a, b, kind, year);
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
        if !already {
            match kind {
                TreatyKind::TradePact => {
                    civ.relation_mut(a, b).trade_pact = true;
                    self.total_trade_pacts += 1;
                }
                TreatyKind::Alliance => self.total_alliances += 1,
                _ => {}
            }
        }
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

    /// Chance that a diplomatic offer is accepted. Envoys are resolved on
    /// arrival; the roll is exposed so tests can be deterministic.
    pub fn envoy_acceptance_chance(
        &self,
        civ: &CivilizationSystem,
        from: u32,
        to: u32,
        purpose: EnvoyPurpose,
        year: f64,
    ) -> f32 {
        if from == to
            || !civ.tribes.iter().any(|t| t.id == from)
            || !civ.tribes.iter().any(|t| t.id == to)
        {
            return 0.0;
        }
        let rel = civ.get_relation(from, to);
        match purpose {
            EnvoyPurpose::ProposeTradePact => {
                if rel.at_war || self.has_trade_pact(from, to, year) || rel.trust < 0.42 {
                    0.0
                } else {
                    (0.25 + (rel.trust - 0.42) * 0.9).clamp(0.0, 0.95)
                }
            }
            EnvoyPurpose::ProposeAlliance => {
                if rel.at_war || self.are_allies(from, to, year) || rel.trust < 0.60 {
                    0.0
                } else {
                    (0.10 + (rel.trust - 0.60) * 1.5).clamp(0.0, 0.9)
                }
            }
            EnvoyPurpose::SueForPeace => {
                if !rel.at_war {
                    0.0
                } else {
                    let exhaustion = self
                        .state(from)
                        .map(|s| s.war_exhaustion)
                        .unwrap_or(0.0)
                        + self
                            .state(to)
                            .map(|s| s.war_exhaustion)
                            .unwrap_or(0.0);
                    (0.18 + exhaustion * 0.35).clamp(0.05, 0.95)
                }
            }
        }
    }

    /// Dispatch an envoy and resolve the offer immediately. The same path is
    /// used by the AI and by tests; seeded randomness only decides acceptance.
    pub fn dispatch_envoy(
        &mut self,
        civ: &mut CivilizationSystem,
        from: u32,
        to: u32,
        purpose: EnvoyPurpose,
        year: f64,
    ) -> bool {
        let roll = self.rng.gen_range(0.0..1.0_f32);
        self.dispatch_envoy_with_roll(civ, from, to, purpose, year, roll)
    }

    pub fn dispatch_envoy_with_roll(
        &mut self,
        civ: &mut CivilizationSystem,
        from: u32,
        to: u32,
        purpose: EnvoyPurpose,
        year: f64,
        roll: f32,
    ) -> bool {
        let chance = self.envoy_acceptance_chance(civ, from, to, purpose, year);
        if chance <= 0.0 {
            return false;
        }
        let accepted = roll.clamp(0.0, 1.0) < chance;
        let id = self.next_envoy_id;
        self.next_envoy_id = self.next_envoy_id.saturating_add(1);
        self.total_envoys += 1;
        let applied = if accepted {
            match purpose {
                EnvoyPurpose::ProposeTradePact => {
                    self.sign_treaty(civ, from, to, TreatyKind::TradePact, year)
                }
                EnvoyPurpose::ProposeAlliance => {
                    self.sign_treaty(civ, from, to, TreatyKind::Alliance, year)
                }
                EnvoyPurpose::SueForPeace => self.make_peace(civ, from, to, year),
            }
        } else {
            false
        };
        if applied {
            self.total_envoys_succeeded += 1;
        }
        self.envoys.push(Envoy {
            id,
            from,
            to,
            purpose,
            sent_year: year,
            success: applied,
            resolved: true,
        });
        let an = civ
            .tribes
            .iter()
            .find(|t| t.id == from)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| format!("#{}", from));
        let bn = civ
            .tribes
            .iter()
            .find(|t| t.id == to)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| format!("#{}", to));
        self.push_log(
            year,
            format!(
                "🕊 {}'s envoy to {} {} a {}",
                an,
                bn,
                if applied { "secured" } else { "failed to secure" },
                purpose.name()
            ),
        );
        applied
    }

    fn manage_envoy_diplomacy(&mut self, civ: &mut CivilizationSystem, year: f64) {
        let ids: Vec<u32> = civ.tribes.iter().map(|t| t.id).collect();
        for i in 0..ids.len() {
            for j in (i + 1)..ids.len() {
                let a = ids[i];
                let b = ids[j];
                let rel = civ.get_relation(a, b);
                if rel.at_war || rel.truce_days > 0.0 {
                    continue;
                }
                if rel.trust >= 0.50
                    && !self.has_trade_pact(a, b, year)
                    && self.rng.gen_bool(0.35)
                {
                    let _ = self.dispatch_envoy(civ, a, b, EnvoyPurpose::ProposeTradePact, year);
                } else if rel.trust >= 0.72
                    && !self.are_allies(a, b, year)
                    && self.rng.gen_bool(0.15)
                {
                    let _ = self.dispatch_envoy(civ, a, b, EnvoyPurpose::ProposeAlliance, year);
                }
            }
        }
    }

    /// Trade pacts improve consent and trust every season. The material gain
    /// is handled by the economy through `trade_pact_multiplier`, so this never
    /// creates goods from nothing.
    fn apply_trade_pacts(&mut self, civ: &mut CivilizationSystem, dt_days: f32, year: f64) {
        if dt_days <= 0.0 {
            return;
        }
        let pairs: Vec<(u32, u32)> = self
            .treaties
            .iter()
            .filter(|t| t.active && t.kind == TreatyKind::TradePact && year <= t.expires_year)
            .map(|t| (t.a, t.b))
            .collect();
        for (a, b) in pairs {
            for id in [a, b] {
                if let Some(t) = civ.tribes.iter_mut().find(|t| t.id == id) {
                    t.approval = (t.approval + 0.0005 * dt_days).min(0.99);
                }
            }
            let trust = (civ.get_relation(a, b).trust + 0.0008 * dt_days).min(1.0);
            civ.relation_mut(a, b).trust = trust;
        }
    }

    fn manage_treaties(&mut self, civ: &mut CivilizationSystem, year: f64) {        // Peace emerges from exhaustion, casualties, or simple inability to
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
            let a_broken = self.army_strength_of(war.attacker) < 1.0
                && sa.map(|s| s.army < 1.0).unwrap_or(true);
            let b_broken = self.army_strength_of(war.defender) < 1.0
                && sb.map(|s| s.army < 1.0).unwrap_or(true);
            // Peace is forced by exhaustion, casualties, collapse of the
            // field armies, or a hard diplomatic horizon. No war runs forever.
            if exhausted > 1.10
                || duration > 1.6
                || deaths > 12
                || (a_broken && b_broken)
            {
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
        self.expire_treaties(civ, year);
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
            let (bx, by) = civ
                .tribes
                .iter()
                .find(|t| t.id == b)
                .map(|t| (t.center_x, t.center_y))
                .unwrap_or((GRID_W as f32 * 0.5, GRID_H as f32 * 0.5));
            let terrain = Self::terrain_defender_advantage(planet, bx, by);
            let leadership_a = Self::leadership_of(civ, a);
            let leadership_b = Self::leadership_of(civ, b);
            let (a_strength, a_supply, a_morale, a_equip, _army_a) =
                self.battle_force(civ, a);
            let (b_strength, b_supply, b_morale, b_equip, _army_b) =
                self.battle_force(civ, b);
            let outcome = resolve_battle(BattleSetup {
                attacker_strength: a_strength,
                defender_strength: b_strength,
                attacker_supply: a_supply,
                defender_supply: b_supply,
                attacker_morale: a_morale,
                defender_morale: b_morale,
                attacker_equipment: a_equip,
                defender_equipment: b_equip,
                attacker_leadership: leadership_a,
                defender_leadership: leadership_b,
                terrain,
            });
            let winner = if outcome.attacker_won { a } else { b };
            let loser = if outcome.attacker_won { b } else { a };
            let margin = (outcome.odds - 0.5).abs();
            let severity = (0.06
                + margin * 0.30
                + (outcome.attacker_loss_fraction + outcome.defender_loss_fraction) * 0.25)
                .clamp(0.06, 0.48);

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

            // Presentation-only VFX/feed, driven by the same damage report.
            // A rejected declaration or an empty clash never reaches this
            // path, so no fake hit markers are created.
            let (wx, wy, ranged) = civ
                .tribes
                .iter()
                .find(|t| t.id == winner)
                .map(|t| {
                    (
                        t.center_x,
                        t.center_y,
                        t.era >= TechEra::Agriculture,
                    )
                })
                .unwrap_or((lx, ly, false));
            let dx = SpatialGrid::wrapped_dx(wx, lx);
            let dy = ly - wy;
            let angle = if dx.abs() + dy.abs() > 1e-4 {
                dy.atan2(dx)
            } else {
                0.0
            };
            let attacker_name = civ
                .tribes
                .iter()
                .find(|t| t.id == a)
                .map(|t| t.name.as_str())
                .unwrap_or("attacker");
            let defender_name = civ
                .tribes
                .iter()
                .find(|t| t.id == b)
                .map(|t| t.name.as_str())
                .unwrap_or("defender");
            self.vfx.record_battle(BattleVfxEvent {
                year,
                attacker: a,
                attacker_name,
                defender: b,
                defender_name,
                winner,
                x: lx,
                y: ly,
                angle,
                killed: report.killed,
                injured: report.injured,
                exposed: report.exposed,
                displaced: report.displaced,
                severity,
                ranged,
            });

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

            self.apply_army_losses(a, outcome.attacker_casualties as f32);
            self.apply_army_losses(b, outcome.defender_casualties as f32);
            self.apply_front_result(wid, winner, loser, margin);
            let log_id = self.next_battle_id;
            self.next_battle_id += 1;
            if self.battle_log.len() >= MAX_BATTLE_LOG {
                self.battle_log.pop_front();
            }
            let battle_record = BattleLogEntry {
                id: log_id,
                war_id: wid,
                year,
                attacker: a,
                defender: b,
                x: lx,
                y: ly,
                attacker_strength: a_strength,
                defender_strength: b_strength,
                attacker_casualties: outcome.attacker_casualties,
                defender_casualties: outcome.defender_casualties,
                killed: report.killed,
                odds: outcome.odds,
                terrain,
                attacker_supply: a_supply,
                defender_supply: b_supply,
                attacker_morale: a_morale,
                defender_morale: b_morale,
                attacker_leadership: leadership_a,
                defender_leadership: leadership_b,
                winner,
                kind: outcome.kind,
            };
            self.battle_log.push_back(battle_record);
            self.total_battles_resolved += 1;

            // A decisive front victory can invest the loser's settlement.
            let control = self.front_control_for(wid, winner);
            if margin > 0.12 && control > 0.56 {
                self.start_siege(civ, wid, winner, loser, year);
            }

            // Armies, stockpiles, and infrastructure are consumed by the front.
            for (id, is_winner) in [(winner, true), (loser, false)] {
                if let Some(state) = self.states.iter_mut().find(|s| s.tribe_id == id) {
                    state.battles += 1;
                    state.arsenal = (state.arsenal - if is_winner { 1.2 } else { 2.4 }).max(0.0);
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
            if let Some(message) = self.raid_strategic_target(civ, beings, winner, loser, year) {
                logs.push(message);
            }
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
                // The losing settlement blames one of its own people. This is
                // a real trial in the loser's court, not a scripted verdict.
                let members: Vec<usize> = (0..beings.len())
                    .filter(|&i| beings.tribe_id[i] == Some(loser))
                    .collect();
                if !members.is_empty() {
                    let pick = members[self.rng.gen_range(0..members.len())];
                    let richest = members
                        .iter()
                        .map(|&i| beings.wealth[i].max(0.0))
                        .fold(0.0_f32, f32::max);
                    let status = if richest > 0.0 {
                        (beings.wealth[pick].max(0.0) / richest).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let evidence = self.rng.gen_range(0.45..0.85);
                    civ.institutions.report_crime(CrimeReport {
                        tribe_id: loser,
                        kind: CrimeKind::Sabotage,
                        accused: Some(beings.ids[pick]),
                        victim: None,
                        evidence,
                        damage: 2.5,
                        accused_status: status,
                        year,
                    });
                }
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
        let attacker_name = civ
            .tribes
            .iter()
            .find(|t| t.id == attacker)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| format!("#{}", attacker));
        let war_id = self
            .wars
            .iter()
            .rev()
            .find(|w| w.active && w.involves(attacker) && w.involves(defender))
            .map(|w| w.id)
            .unwrap_or(0);
        self.vfx.record_nuclear_strike(NuclearVfxEvent {
            year,
            attacker,
            attacker_name: &attacker_name,
            defender,
            defender_name: &defender_name,
            x: cx,
            y: cy,
            killed: report.killed,
            injured: report.injured,
            displaced: report.displaced,
        });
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

    /// Pick a real enemy asset and resolve what the battle does to it:
    /// occupy it (transfer output) or damage/raze it (destroy output and
    /// displace people). Returns a log line for important outcomes.
    fn raid_strategic_target(
        &mut self,
        civ: &mut CivilizationSystem,
        beings: &mut BeingsWorld,
        winner: u32,
        loser: u32,
        year: f64,
    ) -> Option<String> {
        let candidates: Vec<(u32, f32)> = self
            .sites
            .iter()
            .filter(|s| s.owner == loser && s.operational())
            .map(|s| (s.id, s.value()))
            .collect();
        if candidates.is_empty() {
            return None;
        }
        let total: f32 = candidates.iter().map(|(_, v)| *v).sum();
        let mut roll = self.rng.gen_range(0.0..total.max(0.001));
        let mut chosen = candidates[0].0;
        for (id, value) in &candidates {
            if roll <= *value {
                chosen = *id;
                break;
            }
            roll -= *value;
        }
        let site = self.site(chosen)?;
        let (kind, name, integrity) = (site.kind, site.name.clone(), site.integrity);
        let capture = self.rng.gen_bool(0.55);
        if capture {
            if self.occupy_site(chosen, winner, year) {
                return Some(format!(
                    "🚩 {} captured {}'s {} ({})",
                    civ.tribes
                        .iter()
                        .find(|t| t.id == winner)
                        .map(|t| t.name.as_str())
                        .unwrap_or("the victor"),
                    civ.tribes
                        .iter()
                        .find(|t| t.id == loser)
                        .map(|t| t.name.as_str())
                        .unwrap_or("the enemy"),
                    name,
                    kind.name()
                ));
            }
        }
        let damage = 0.20 + self.rng.gen_range(0.0..0.35);
        self.damage_site(chosen, damage);
        let new_integrity = self.site(chosen).map(|s| s.integrity).unwrap_or(0.0);
        if integrity > 0.05 && new_integrity <= 0.05 {
            self.destroy_site(chosen, civ, beings, year);
            return Some(format!("💥 {} destroyed {}", name, kind.name()));
        }
        Some(format!(
            "{} damaged ({} integrity {:.0}%)",
            name,
            kind.name(),
            new_integrity * 100.0
        ))
    }

    /// War cuts trade. Enemy routes are raided: the cargo is lost, the route is
    /// removed, and merchants cannot re-plan it while the blockade is active.
    fn raid_trade_routes(&mut self, civ: &mut CivilizationSystem, year: f64) {
        let pairs: Vec<(u32, u32)> = self
            .wars
            .iter()
            .filter(|w| w.active)
            .map(|w| (w.attacker, w.defender))
            .collect();
        if pairs.is_empty() {
            return;
        }
        let mut lost_value = 0.0f32;
        let mut raided = 0usize;
        let mut log: Option<String> = None;
        civ.economy.routes.retain(|route| {
            let enemy_pair = pairs
                .iter()
                .any(|&(a, b)| {
                    route.from_tribe == a
                        || route.to_tribe == a
                        || route.from_tribe == b
                        || route.to_tribe == b
                });
            if !enemy_pair || !route.active {
                return true;
            }
            if self.rng.gen_bool(0.08) {
                lost_value += route.quantity * route.unit_price;
                raided += 1;
                log = Some(format!(
                    "🏴 Raiders cut a {} route between {} and {}",
                    route.item.0, route.from_tribe, route.to_tribe
                ));
                false
            } else {
                true
            }
        });
        if raided > 0 {
            self.total_economic_damage += lost_value as f64;
            if let Some(message) = log {
                self.push_log(year, message);
            }
        }
    }

    /// Famine is endogenous: low food per capita, compounded by destroyed
    /// fields, displaces and kills real beings. It is not a timer or a script.
    pub fn apply_famine(
        &mut self,
        civ: &CivilizationSystem,
        beings: &mut BeingsWorld,
        dt_days: f32,
        year: f64,
    ) -> u64 {
        let mut deaths = 0u64;
        let mut displaced = 0u64;
        let mut max_pressure = 0.0f32;
        let mut log: Option<String> = None;
        for t in &civ.tribes {
            let pop = t.member_count.max(1) as f32;
            let need = pop * 2.5 + 6.0;
            let food_ratio = (t.food_stock / need).clamp(0.0, 1.0);
            let lost_fields = self
                .sites
                .iter()
                .filter(|s| s.owner == t.id && s.kind == SiteKind::Field && !s.operational())
                .count() as f32;
            let destroyed_any = self
                .sites
                .iter()
                .any(|s| s.owner == t.id && !s.operational());
            let pressure =
                ((1.0 - food_ratio) * (0.55 + lost_fields * 0.13)).clamp(0.0, 1.0);
            if pressure > max_pressure {
                max_pressure = pressure;
            }
            // An empty treasury alone is normal for early foragers. Famine
            // only becomes lethal when war or destroyed infrastructure cuts
            // the food supply, so the mechanism cannot erase pre-agricultural
            // bands.
            let at_war = self.is_tribe_at_war(t.id);
            if pressure > 0.36 && t.member_count > 0 && (at_war || destroyed_any) {
                let severity = ((pressure - 0.30) * 0.75 * dt_days.max(0.4)).clamp(0.04, 0.85);
                let report = beings.apply_area_damage(
                    t.center_x,
                    t.center_y,
                    t.territory_radius,
                    severity,
                    DeathCause::Starvation,
                );
                deaths += report.killed as u64;
                displaced += report.displaced as u64;
                if report.killed > 0 {
                    log = Some(format!(
                        "🍞 Famine in {}: {} died, {} fled",
                        t.name, report.killed, report.displaced
                    ));
                }
            }
        }
        self.last_famine_pressure = max_pressure;
        self.total_famine_deaths += deaths;
        self.total_refugees += displaced;
        if let Some(message) = log {
            self.push_log(year, message);
        }
        deaths
    }

    fn apply_institutional_stress(&mut self, civ: &mut CivilizationSystem, dt_days: f32) {
        let ids: Vec<u32> = civ.tribes.iter().map(|t| t.id).collect();
        for id in ids {
            let at_war = self.is_tribe_at_war(id);
            let Some(tribe) = civ.tribes.iter().find(|t| t.id == id) else {
                continue;
            };
            let pop = tribe.member_count.max(1) as f32;
            let food_ratio = (tribe.food_stock / (pop * 2.5 + 6.0)).clamp(0.0, 1.0);
            let destroyed = self
                .sites
                .iter()
                .filter(|s| s.owner == id && !s.operational())
                .count() as f32;
            let occupied = self
                .sites
                .iter()
                .filter(|s| s.owner == id && s.occupier.is_some())
                .count() as f32;
            let stress = ConflictStress {
                war_pressure: if at_war {
                    self.last_war_pressure.max(0.30)
                } else {
                    0.0
                },
                resource_scarcity: (1.0 - food_ratio).max(civ.economy.strategic_scarcity(id)),
                refugee_ratio: (destroyed + occupied) / (self.sites.len().max(1) as f32),
                battle_deaths: self.total_combat_deaths as f32,
            };
            civ.institutions
                .apply_conflict_stress(id, stress, dt_days);
        }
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
        self.vfx.begin_step();
        self.sync_states(civ);
        self.decay_treaties(civ, dt_days);
        self.sync_sites(civ);
        self.apply_trade_pacts(civ, dt_days, year);
        let _ = self.distribute_site_output(civ, dt_days);
        self.collect_occupation_tribute(civ, dt_days);
        let war_pairs: Vec<(u32, u32)> = self
            .wars
            .iter()
            .filter(|w| w.active)
            .map(|w| (w.attacker, w.defender))
            .collect();
        civ.economy.set_blockades(war_pairs);
        self.raid_trade_routes(civ, year);
        self.run_economy(civ, dt_days, year, hazards);
        self.sync_armies(civ, year);
        self.supply_armies(civ, dt_days);
        self.apply_incident_casualties(civ, beings, hazards, dt_days, year);
        self.maybe_man_made_incidents(planet, civ, hazards, weather, dt_days, year);
        self.sync_war_records(civ, year);
        self.sync_fronts(civ, dt_days);
        self.update_deterrence(civ);
        self.apply_institutional_stress(civ, dt_days);
        self.famine_cooldown_days -= dt_days;
        if self.famine_cooldown_days <= 0.0 {
            self.famine_cooldown_days = 4.0;
            self.apply_famine(civ, beings, 4.0, year);
        }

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
        self.envoy_cooldown_days -= dt_days;
        if self.envoy_cooldown_days <= 0.0 {
            self.envoy_cooldown_days = 18.0;
            self.manage_envoy_diplomacy(civ, year);
        }
        self.run_battles(planet, civ, beings, hazards, weather, dt_days, year);
        self.step_sieges(civ, beings, dt_days, year);
        self.consider_nuclear_war(planet, civ, beings, hazards, space, year);
        self.update_deterrence(civ);

        self.nuclear_winter = (self.nuclear_winter - 0.00015 * dt_days).max(0.0);
        self.global_fallout = (self.global_fallout - 0.00005 * dt_days).max(0.0);
        self.expire_treaties(civ, year);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::beings::BeingsWorld;
    use crate::sim::civilization::{Building, BuildingKind, Orientation, TileRect, Tribe};
    use crate::sim::economy::{ITEM_FOOD, ITEM_ORE};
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
    fn envoy_can_negotiate_a_trade_pact() {
        let (mut civ, mut conflict) = two_tribe_setup(TechEra::WritingAndSchools, 0);
        civ.relation_mut(1, 2).trust = 0.7;
        let chance =
            conflict.envoy_acceptance_chance(&civ, 1, 2, EnvoyPurpose::ProposeTradePact, 10.0);
        assert!(chance > 0.0);
        assert!(conflict.dispatch_envoy_with_roll(
            &mut civ,
            1,
            2,
            EnvoyPurpose::ProposeTradePact,
            10.0,
            0.0
        ));
        assert!(conflict.has_trade_pact(1, 2, 10.0));
        assert!(civ
            .relations
            .iter()
            .find(|r| (r.a == 1 && r.b == 2) || (r.a == 2 && r.b == 1))
            .unwrap()
            .trade_pact);
        assert_eq!(conflict.total_trade_pacts, 1);
        assert_eq!(conflict.envoys.len(), 1);
        assert!(conflict.trade_pact_multiplier(1, 2, 10.0) > 1.0);
        assert!(conflict.active_treaty(1, 2, TreatyKind::TradePact, 10.0));
    }

    #[test]
    fn envoy_rejection_is_recorded_and_changes_nothing() {
        let (mut civ, mut conflict) = two_tribe_setup(TechEra::WritingAndSchools, 0);
        civ.relation_mut(1, 2).trust = 0.7;
        assert!(!conflict.dispatch_envoy_with_roll(
            &mut civ,
            1,
            2,
            EnvoyPurpose::ProposeAlliance,
            10.0,
            0.99
        ));
        assert!(!conflict.are_allies(1, 2, 10.0));
        assert_eq!(conflict.envoys.len(), 1);
        assert!(!conflict.envoys[0].success);
        assert_eq!(conflict.total_envoys_succeeded, 0);
    }

    #[test]
    fn peace_envoy_ends_an_active_war() {
        let (mut civ, mut conflict) = two_tribe_setup(TechEra::WritingAndSchools, 0);
        assert!(conflict.declare_war(&mut civ, 1, 2, CasusBelli::ResourceScarcity, 5.0));
        assert!(civ.get_relation(1, 2).at_war);
        let chance = conflict.envoy_acceptance_chance(&civ, 1, 2, EnvoyPurpose::SueForPeace, 6.0);
        assert!(chance > 0.0);
        assert!(conflict.dispatch_envoy_with_roll(
            &mut civ,
            1,
            2,
            EnvoyPurpose::SueForPeace,
            6.0,
            0.0
        ));
        assert!(!civ.get_relation(1, 2).at_war);
        assert!(conflict.active_treaty(1, 2, TreatyKind::Ceasefire, 6.0));
    }

    #[test]
    fn war_declaration_records_its_casus_belli() {
        let (mut civ, mut conflict) = two_tribe_setup(TechEra::WritingAndSchools, 0);
        assert!(conflict.declare_war(&mut civ, 1, 2, CasusBelli::TradeDispute, 5.0));
        let war = conflict.wars.last().expect("war record");
        assert_eq!(war.cause, CasusBelli::TradeDispute);
        assert!(war.active);
        assert!(conflict.diplomacy_readout(5.0).active_wars >= 1);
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
        assert_eq!(
            conflict.vfx.last_feed().map(|e| e.outcome),
            Some(crate::sim::combat_vfx::CombatOutcome::NuclearStrike),
            "a successful strike must appear in the combat feed"
        );
        assert!(
            conflict.vfx.effects_len() > 0,
            "a successful strike must spawn bounded effects"
        );
        let _ = weather.step(&mut planet, 1.0, 31.0, 0.0);
    }

    #[test]
    fn market_prices_feed_war_pressure() {
        let (mut civ, conflict) = two_tribe_setup(TechEra::Metallurgy, 0);
        civ.tribes[0].food_stock = 60.0;
        civ.tribes[0].ore_stock = 60.0;
        civ.tribes[1].food_stock = 60.0;
        civ.tribes[1].ore_stock = 60.0;
        let hazards = HazardsSystem::new(7);
        let calm = conflict.war_pressure(&civ, &hazards, 1, 2, 1.0);

        {
            let market = &mut civ.economy.ensure_tribe(1, 0.0).market;
            market.book_mut(ITEM_FOOD).unwrap().price = 3.2;
            market.book_mut(ITEM_ORE).unwrap().price = 4.0;
        }
        let stressed = conflict.war_pressure(&civ, &hazards, 1, 2, 1.0);
        assert!(stressed.price > calm.price);
        assert!(stressed.resource > calm.resource);
        assert!(stressed.total > calm.total);
        assert!(stressed.price <= 1.0);
    }

    #[test]
    fn occupying_a_mine_transfers_its_output() {
        let (mut civ, mut conflict) = two_tribe_setup(TechEra::Metallurgy, 0);
        let site = conflict.add_site(SiteKind::Mine, 200.0, 200.0, 1, 4.0);
        conflict.declare_war(&mut civ, 2, 1, CasusBelli::ResourceScarcity, 2.0);
        let owner_before = civ.tribes[0].ore_stock;
        let occupier_before = civ.tribes[1].ore_stock;
        assert!(conflict.occupy_site(site, 2, 2.5));
        assert_eq!(conflict.site(site).unwrap().occupier, Some(2));
        conflict.distribute_site_output(&mut civ, 5.0);
        assert!(
            civ.tribes[1].ore_stock > occupier_before + 15.0,
            "occupier must receive the mine's output"
        );
        assert!(
            (civ.tribes[0].ore_stock - owner_before).abs() < 0.01,
            "legal owner must not receive output while occupied"
        );
        assert_eq!(conflict.total_occupied_sites, 1);
    }

    #[test]
    fn destroyed_infrastructure_causes_refugees_and_famine() {
        let (mut civ, mut conflict) = two_tribe_setup(TechEra::Metallurgy, 0);
        civ.tribes[0].food_stock = 0.0;
        civ.tribes[0].member_count = 40;
        let planet = Planet::generate(11);
        let mut beings = BeingsWorld::new(11, &planet, 120);
        for i in 0..beings.len() {
            beings.x[i] = 200.0;
            beings.y[i] = 200.0;
            beings.health[i] = 0.85;
            beings.energy[i] = 60.0;
            beings.inside_home[i] = false;
            beings.death_cause[i] = None;
        }
        let site = conflict.add_site(SiteKind::Field, 200.0, 200.0, 1, 3.0);
        assert!(conflict.destroy_site(site, &civ, &mut beings, 3.0));
        assert!(!conflict.site(site).unwrap().operational());
        assert!(conflict.total_refugees > 0, "destruction must displace people");
        assert_eq!(conflict.total_sites_destroyed, 1);

        for i in 0..beings.len() {
            beings.health[i] = 0.03;
            beings.energy[i] = 2.0;
        }
        let deaths = conflict.apply_famine(&civ, &mut beings, 4.0, 3.5);
        assert!(conflict.last_famine_pressure > 0.5);
        assert!(
            deaths > 0 || conflict.total_famine_deaths > 0,
            "destroyed fields plus empty granaries must cause famine deaths"
        );
    }

    #[test]
    fn combat_vfx_follow_real_battles_and_reject_refused_actions() {
        let (mut civ, mut conflict) = two_tribe_setup(TechEra::Metallurgy, 0);

        // Rejected declaration (nuclear deterrence) must not create any VFX.
        conflict.set_warheads(2, 1);
        assert!(!conflict.declare_war(&mut civ, 1, 2, CasusBelli::PoliticalAmbition, 2.0));
        assert_eq!(conflict.vfx.feed_len(), 0);
        assert_eq!(conflict.vfx.effects_len(), 0);

        // A real declared war and one real battle step.
        assert!(conflict.declare_war(&mut civ, 2, 1, CasusBelli::ResourceScarcity, 3.0));
        let mut planet = Planet::generate(9);
        let mut hazards = HazardsSystem::new(9);
        let mut weather = WeatherSystem::new(9, &planet);
        let mut space = SpaceProgram::new(9, &SolarSystem::new(9));
        let mut beings = BeingsWorld::new(9, &planet, 120);
        for i in 0..beings.len() {
            // Cover both settlement centres so the test does not depend on
            // which side wins the power comparison.
            if i % 2 == 0 {
                beings.x[i] = 200.0;
                beings.y[i] = 200.0;
            } else {
                beings.x[i] = 400.0;
                beings.y[i] = 300.0;
            }
            beings.health[i] = 0.9;
            beings.energy[i] = 60.0;
            beings.inside_home[i] = false;
        }
        conflict.step(
            &mut planet,
            &mut civ,
            &mut beings,
            &mut hazards,
            &mut weather,
            &mut space,
            0.5,
            3.0,
        );
        assert!(
            conflict.vfx.feed_len() >= 1,
            "a resolved battle must record a hit"
        );
        assert!(
            conflict.vfx.effects_len() >= 4,
            "a resolved battle must spawn bounded effects"
        );
        let entry = conflict.vfx.last_feed().expect("battle feed entry");
        assert_eq!(entry.attacker, 2);
        assert_eq!(entry.defender, 1);
        assert!(
            entry.killed + entry.injured > 0,
            "the hit must be real: killed={} injured={} at ({:.0},{:.0}) beings={}",
            entry.killed,
            entry.injured,
            entry.x,
            entry.y,
            beings.len()
        );
        let kinds: Vec<_> = conflict.vfx.effects().iter().map(|e| e.kind).collect();
        assert!(kinds.contains(&crate::sim::combat_vfx::CombatEffectKind::DustPuff));
        assert!(kinds.contains(&crate::sim::combat_vfx::CombatEffectKind::ImpactRing));

        // A rejected nuclear launch (no warhead) must not add effects/feed.
        let effects_before = conflict.vfx.effects_len();
        let feed_before = conflict.vfx.feed_len();
        assert!(!conflict.launch_nuclear_strike(
            &mut planet,
            &mut civ,
            &mut beings,
            &mut hazards,
            &mut space,
            1,
            2,
            3.5
        ));
        assert_eq!(conflict.vfx.effects_len(), effects_before);
        assert_eq!(conflict.vfx.feed_len(), feed_before);
    }

    #[test]
    fn treaty_ends_war_and_imposes_bounded_reparations() {
        let (mut civ, mut conflict) = two_tribe_setup(TechEra::Metallurgy, 0);
        civ.tribes[0].food_stock = 120.0;
        civ.tribes[0].ore_stock = 120.0;
        civ.tribes[1].food_stock = 120.0;
        civ.tribes[1].ore_stock = 120.0;
        assert!(conflict.declare_war(&mut civ, 1, 2, CasusBelli::ResourceScarcity, 5.0));
        conflict.state_mut(1).arsenal = 90.0;
        conflict.state_mut(1).army = 60.0;
        assert!(conflict.make_peace(&mut civ, 1, 2, 6.0));
        assert!(!civ.get_relation(1, 2).at_war);
        assert!(conflict.active_treaty(1, 2, TreatyKind::Ceasefire, 6.0));
        assert_eq!(conflict.total_peace_treaties, 1);
        assert_eq!(conflict.total_reparations, 1);
        let reparation = conflict.reparations.last().unwrap();
        assert_eq!(reparation.receiver, 1);
        let paid = reparation.food + reparation.ore + reparation.goods + reparation.materials;
        assert!(paid > 0.0 && paid < 120.0, "indemnity must be bounded");
        assert!(civ.tribes[1].ore_stock < 120.0);
    }

    #[test]
    fn battle_odds_are_deterministic_and_stat_driven() {
        let base = BattleSetup::default();
        let a = resolve_battle(base);
        let b = resolve_battle(base);
        assert_eq!(a.odds.to_bits(), b.odds.to_bits());
        assert_eq!(a.attacker_casualties, b.attacker_casualties);
        assert_eq!(a.defender_casualties, b.defender_casualties);

        let strong = BattleSetup {
            attacker_supply: 1.0,
            attacker_morale: 1.0,
            attacker_equipment: 1.0,
            attacker_leadership: 1.0,
            ..base
        };
        let strong_out = resolve_battle(strong);
        assert!(
            strong_out.odds > a.odds,
            "supply, morale, equipment and leadership must raise the odds"
        );

        let fortified = BattleSetup {
            terrain: 1.4,
            ..base
        };
        assert!(
            resolve_battle(fortified).odds < a.odds,
            "defender terrain must lower attacker odds"
        );

        let overwhelming = BattleSetup {
            attacker_strength: 500.0,
            defender_strength: 100.0,
            ..base
        };
        let out = resolve_battle(overwhelming);
        assert!(out.attacker_won);
        assert!(out.odds > 0.8);
        assert!(out.defender_casualties > 0);
    }

    #[test]
    fn supply_and_morale_decide_battle_losses() {
        let good = BattleSetup {
            attacker_strength: 100.0,
            defender_strength: 100.0,
            attacker_supply: 0.95,
            attacker_morale: 0.9,
            defender_supply: 0.95,
            defender_morale: 0.9,
            ..Default::default()
        };
        let bad = BattleSetup {
            attacker_supply: 0.10,
            attacker_morale: 0.15,
            ..good
        };
        let good_out = resolve_battle(good);
        let bad_out = resolve_battle(bad);
        assert!(bad_out.odds < good_out.odds);
        assert!(
            bad_out.attacker_loss_fraction > good_out.attacker_loss_fraction,
            "an unsupplied attacker must lose a larger share"
        );
        assert!(good_out.attacker_casualties + good_out.defender_casualties > 0);
    }

    #[test]
    fn armies_are_paid_for_and_never_free() {
        let (mut civ, mut conflict) = two_tribe_setup(TechEra::Metallurgy, 0);
        assert!(conflict.declare_war(&mut civ, 1, 2, CasusBelli::ResourceScarcity, 5.0));
        conflict.state_mut(1).army = 0.0;
        conflict.sync_armies(&mut civ, 5.0);
        assert!(conflict.armies_of(1).count() == 0, "empty pool cannot field a company");

        conflict.state_mut(1).army = 40.0;
        conflict.state_mut(1).arsenal = 2.0;
        civ.tribes[0].food_stock = 0.0;
        civ.tribes[0].goods_stock = 0.0;
        conflict.sync_armies(&mut civ, 5.0);
        assert!(
            conflict.armies_of(1).count() == 0,
            "a company needs food and equipment, not a free army"
        );

        civ.tribes[0].food_stock = 20.0;
        civ.tribes[0].goods_stock = 5.0;
        conflict.sync_armies(&mut civ, 5.0);
        let companies: Vec<_> = conflict.armies_of(1).collect();
        assert_eq!(companies.len(), 1);
        assert!(companies[0].strength <= 40.0);
        assert!(civ.tribes[0].food_stock < 20.0, "raising a company consumes food");
        assert!(conflict.state(1).unwrap().arsenal < 2.0);
        assert_eq!(conflict.total_mobilizations, 1);
    }

    #[test]
    fn siege_captures_a_settlement_and_blocks_launch_clearance() {
        let (mut civ, mut conflict) = two_tribe_setup(TechEra::Metallurgy, 0);
        let site = conflict.add_site(SiteKind::Mine, 400.0, 300.0, 2, 4.0);
        assert!(conflict.declare_war(&mut civ, 1, 2, CasusBelli::ResourceScarcity, 1.0));
        conflict.state_mut(1).army = 80.0;
        conflict.state_mut(1).arsenal = 10.0;
        let war_id = conflict.wars.last().unwrap().id;
        let siege_id = conflict
            .start_siege(&civ, war_id, 1, 2, 1.5)
            .expect("real force can invest a settlement");
        assert_eq!(conflict.total_sieges, 1);
        assert!(
            !conflict.space_launch_allowed(2),
            "a besieged home settlement cannot clear a launch"
        );
        assert!(conflict.space_launch_allowed(1));

        let planet = Planet::generate(7);
        let mut beings = BeingsWorld::new(7, &planet, 80);
        for i in 0..beings.len() {
            beings.x[i] = 400.0;
            beings.y[i] = 300.0;
            beings.health[i] = 0.8;
            beings.energy[i] = 40.0;
        }
        conflict.step_sieges(&mut civ, &mut beings, 60.0, 2.0);
        let siege = conflict.sieges.iter().find(|s| s.id == siege_id).unwrap();
        assert!(siege.captured);
        assert!(siege.progress >= 1.0);
        assert_eq!(conflict.total_settlements_captured, 1);
        assert_eq!(conflict.site(site).unwrap().occupier, Some(1));
        assert!(conflict
            .territory_changes
            .iter()
            .any(|c| c.kind == TerritoryChangeKind::SettlementCaptured));

        assert!(conflict.make_peace(&mut civ, 1, 2, 2.5));
        assert!(
            conflict.space_launch_allowed(2),
            "peace must restore the launch window"
        );
    }

    #[test]
    fn peace_offer_uses_terms_and_ends_the_war() {
        let (mut civ, mut conflict) = two_tribe_setup(TechEra::Metallurgy, 0);
        assert!(conflict.declare_war(&mut civ, 1, 2, CasusBelli::ResourceScarcity, 1.0));
        conflict.state_mut(1).war_exhaustion = 0.85;
        conflict.state_mut(2).war_exhaustion = 0.85;
        let war_id = conflict.wars.last().unwrap().id;
        let terms = conflict.peace_terms_for(war_id, 1, 2.0).unwrap();
        assert!(terms.reparations_share >= 0.0);
        let chance = conflict.peace_offer_chance(war_id, 1, 2.0);
        assert!(chance > 0.5, "exhausted enemies should accept peace");
        assert!(conflict.offer_peace_with_roll(&mut civ, war_id, 1, 2.0, 0.0));
        assert!(!civ.get_relation(1, 2).at_war);
        assert_eq!(conflict.peace_offers.len(), 1);
        assert!(conflict.peace_offers[0].accepted);
        assert_eq!(conflict.total_peace_offers, 1);
        assert_eq!(conflict.active_wars().count(), 0);
    }

    #[test]
    fn no_war_without_cause_and_no_endless_war() {
        let (mut civ, mut conflict) = two_tribe_setup(TechEra::Metallurgy, 0);
        civ.relation_mut(1, 2).trust = 0.95;
        civ.tribes[0].food_stock = 240.0;
        civ.tribes[0].ore_stock = 240.0;
        civ.tribes[1].food_stock = 240.0;
        civ.tribes[1].ore_stock = 240.0;
        assert!(
            !conflict.war_has_cause(&civ, 1, 2, CasusBelli::PoliticalAmbition),
            "rich, trusting neighbours have no casus belli"
        );
        assert!(!conflict.declare_war(&mut civ, 1, 2, CasusBelli::PoliticalAmbition, 5.0));
        let hazards = HazardsSystem::new(7);
        conflict.evaluate_wars(&mut civ, &hazards, 5.0);
        assert_eq!(conflict.active_wars().count(), 0);

        civ.relation_mut(1, 2).trust = 0.2;
        assert!(conflict.declare_war(&mut civ, 1, 2, CasusBelli::PoliticalAmbition, 6.0));
        conflict.manage_treaties(&mut civ, 8.0);
        assert_eq!(
            conflict.active_wars().count(),
            0,
            "a war older than the diplomatic horizon must not run forever"
        );
    }

    #[test]
    fn alliance_betrayal_is_bounded_and_trusted_allies_hold() {
        let (mut civ, mut conflict) = two_tribe_setup(TechEra::WritingAndSchools, 0);
        civ.tribes
            .push(test_tribe(3, 700.0, 400.0, TechEra::Metallurgy, 0));
        civ.relation_mut(1, 2).trust = 0.9;
        assert!(conflict.sign_treaty(&mut civ, 1, 2, TreatyKind::Alliance, 5.0));
        assert_eq!(
            conflict.betrayal_chance(&civ, 1, 2, 3, 6.0),
            0.0,
            "a trusted alliance must be honored"
        );
        civ.relation_mut(1, 2).trust = 0.2;
        conflict.state_mut(3).arsenal = 220.0;
        let chance = conflict.betrayal_chance(&civ, 1, 2, 3, 6.0);
        assert!(chance > 0.0, "distrust and a strong aggressor create defection risk");
        assert!(chance <= 0.60, "betrayal probability must stay bounded");
    }
}
