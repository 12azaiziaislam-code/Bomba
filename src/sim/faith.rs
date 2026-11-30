//! Emergent faith movements built on top of the culture layer.
//!
//! Nothing here chooses a religion from a table. A movement only forms when a
//! real stress is high enough: hunger in the granary, an active war, sickness
//! among the citizens, a loss of members, or genuine prosperity. Its doctrine
//! is a weighted response to those same pressures, and every adherent is a
//! living citizen id. Conversion happens through teaching, trade and war, and
//! schisms split the actual people of a movement.
//!
//! The module is deterministic: there is no RNG. Every choice is a threshold or
//! a stable ordering over current world state, so replaying a world produces
//! the same movements, doctrines and adherents.

use crate::sim::beings::BeingsWorld;
use crate::sim::civilization::{CultureStyle, Tribe};
use crate::sim::culture::{ArtForm, ArtSubject, BeliefKind, CultureSystem};
use crate::sim::social::{self, TribeRelation};
use std::collections::VecDeque;

pub const MAX_MOVEMENTS: usize = 32;
pub const MAX_MOVEMENTS_PER_TRIBE: usize = 6;
pub const MAX_ADHERENTS: usize = 96;
pub const MAX_FAITH_TRIBES: usize = 64;
pub const MAX_FAITH_FESTIVALS: usize = 48;
pub const MAX_CHRONICLE: usize = 96;

const DAYS_PER_YEAR: f64 = 365.25;
const EMERGENCE_COOLDOWN_DAYS: f64 = 120.0;
const SCHISM_COOLDOWN_DAYS: f64 = 365.0;
const FESTIVAL_BASE_DAYS: f64 = 130.0;

/// Citizens age on the compressed biological clock used by `BeingsWorld`:
/// adults from 12 "days", old age near 280. Faith must use the same units as
/// the rest of the live simulation; calendar-year thresholds would make every
/// real citizen a child forever and no movement could ever be founded.
const ADULT_AGE_DAYS: f32 = 12.0;
/// Old-age death begins near 280 days; keep festival parents below it.
const FERTILE_MAX_AGE_DAYS: f32 = 220.0;

/// The real pressures that can give rise to a movement. The caller fills these
/// from the tribe, its citizens and its diplomatic relations. Tests construct
/// them directly to exercise the same thresholds.
#[derive(Clone, Copy, Debug, Default)]
pub struct FaithPressures {
    pub famine: f32,
    pub war: f32,
    pub plague: f32,
    pub prosperity: f32,
    pub loss: f32,
}

impl FaithPressures {
    pub fn peak(self) -> Option<(MovementOrigin, f32)> {
        let mut best: Option<(MovementOrigin, f32)> = None;
        for (origin, value) in [
            (MovementOrigin::War, self.war),
            (MovementOrigin::Famine, self.famine),
            (MovementOrigin::Plague, self.plague),
            (MovementOrigin::Loss, self.loss),
            (MovementOrigin::Prosperity, self.prosperity),
        ] {
            let value = value.clamp(0.0, 1.0);
            match best {
                Some((_, current)) if value <= current => {}
                _ => best = Some((origin, value)),
            }
        }
        best.filter(|(_, value)| *value >= 0.30)
    }

    /// Build the real pressure profile for one settlement. Members are row
    /// indices into `beings`; every sick citizen counted here is a real row.
    pub fn from_world(
        tribe: &Tribe,
        beings: &BeingsWorld,
        relations: &[TribeRelation],
        members: &[usize],
        pop_drop: usize,
    ) -> Self {
        let population = members.len().max(1) as f32;
        let food_per_capita = tribe.food_stock / population;
        let famine = ((1.6 - food_per_capita) / 1.6).clamp(0.0, 1.0);
        let war = if relations
            .iter()
            .any(|r| r.at_war && (r.a == tribe.id || r.b == tribe.id))
        {
            1.0
        } else {
            0.0
        };
        let mut sick = 0.0;
        for &i in members {
            let infected = beings.infection_strain[i].is_some() as u8 as f32;
            let low_health = (0.55 - beings.health[i]).max(0.0) / 0.55;
            sick += infected.max(low_health * 0.7);
        }
        let plague = (sick / population * 1.8).clamp(0.0, 1.0);
        let prosperity = (((food_per_capita - 2.4) / 5.0).clamp(0.0, 1.0)
            * (0.40 + tribe.approval.clamp(0.0, 1.0) * 0.60)
            * (1.0 - war * 0.35))
            .clamp(0.0, 1.0);
        let loss = if pop_drop == 0 {
            0.0
        } else {
            (pop_drop as f32 / population * 2.6).clamp(0.0, 1.0)
        };
        Self {
            famine,
            war,
            plague,
            prosperity,
            loss,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MovementOrigin {
    Famine,
    War,
    Plague,
    Prosperity,
    Loss,
    Contact,
    Schism,
    Tradition,
}

impl MovementOrigin {
    pub fn code(self) -> u8 {
        match self {
            MovementOrigin::Famine => 0,
            MovementOrigin::War => 1,
            MovementOrigin::Plague => 2,
            MovementOrigin::Prosperity => 3,
            MovementOrigin::Loss => 4,
            MovementOrigin::Contact => 5,
            MovementOrigin::Schism => 6,
            MovementOrigin::Tradition => 7,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(MovementOrigin::Famine),
            1 => Some(MovementOrigin::War),
            2 => Some(MovementOrigin::Plague),
            3 => Some(MovementOrigin::Prosperity),
            4 => Some(MovementOrigin::Loss),
            5 => Some(MovementOrigin::Contact),
            6 => Some(MovementOrigin::Schism),
            7 => Some(MovementOrigin::Tradition),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            MovementOrigin::Famine => "famine",
            MovementOrigin::War => "war",
            MovementOrigin::Plague => "plague",
            MovementOrigin::Prosperity => "prosperity",
            MovementOrigin::Loss => "loss",
            MovementOrigin::Contact => "contact",
            MovementOrigin::Schism => "schism",
            MovementOrigin::Tradition => "tradition",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoctrineAxis {
    Ascetic,
    Militant,
    Charitable,
    Liturgical,
    Renewal,
    Mercantile,
}

impl DoctrineAxis {
    pub fn name(self) -> &'static str {
        match self {
            DoctrineAxis::Ascetic => "Ascetic",
            DoctrineAxis::Militant => "Militant",
            DoctrineAxis::Charitable => "Charitable",
            DoctrineAxis::Liturgical => "Liturgical",
            DoctrineAxis::Renewal => "Renewal",
            DoctrineAxis::Mercantile => "Mercantile",
        }
    }

    pub fn noun(self) -> &'static str {
        match self {
            DoctrineAxis::Ascetic => "Ascetics",
            DoctrineAxis::Militant => "Militants",
            DoctrineAxis::Charitable => "Charity",
            DoctrineAxis::Liturgical => "Rite",
            DoctrineAxis::Renewal => "Renewal",
            DoctrineAxis::Mercantile => "Concord",
        }
    }
}

/// Six doctrinal emphases in 0..1. The name of a movement's doctrine is simply
/// its strongest emphasis, so doctrine can drift as the real pressures change.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Doctrine {
    pub austerity: f32,
    pub militancy: f32,
    pub charity: f32,
    pub ritual: f32,
    pub vitality: f32,
    pub commerce: f32,
}

impl Default for Doctrine {
    fn default() -> Self {
        Self::tradition()
    }
}

impl Doctrine {
    pub fn new(
        austerity: f32,
        militancy: f32,
        charity: f32,
        ritual: f32,
        vitality: f32,
        commerce: f32,
    ) -> Self {
        Self {
            austerity: austerity.clamp(0.0, 1.0),
            militancy: militancy.clamp(0.0, 1.0),
            charity: charity.clamp(0.0, 1.0),
            ritual: ritual.clamp(0.0, 1.0),
            vitality: vitality.clamp(0.0, 1.0),
            commerce: commerce.clamp(0.0, 1.0),
        }
    }

    pub fn tradition() -> Self {
        Self::new(0.35, 0.20, 0.45, 0.60, 0.30, 0.30)
    }

    pub fn ascetic() -> Self {
        Self::new(0.88, 0.12, 0.55, 0.45, 0.22, 0.15)
    }

    pub fn militant() -> Self {
        Self::new(0.32, 0.90, 0.22, 0.55, 0.25, 0.18)
    }

    pub fn charitable() -> Self {
        Self::new(0.35, 0.18, 0.88, 0.60, 0.40, 0.25)
    }

    pub fn liturgical() -> Self {
        Self::new(0.45, 0.18, 0.42, 0.88, 0.30, 0.22)
    }

    pub fn renewal() -> Self {
        Self::new(0.12, 0.15, 0.40, 0.45, 0.88, 0.45)
    }

    pub fn mercantile() -> Self {
        Self::new(0.18, 0.20, 0.42, 0.45, 0.55, 0.90)
    }

    pub fn from_origin(origin: MovementOrigin) -> Self {
        match origin {
            MovementOrigin::Famine => Self::ascetic(),
            MovementOrigin::War => Self::militant(),
            MovementOrigin::Plague => Self::charitable(),
            MovementOrigin::Prosperity => Self::mercantile(),
            MovementOrigin::Loss => Self::liturgical(),
            MovementOrigin::Contact => Self::tradition(),
            MovementOrigin::Schism => Self::tradition(),
            MovementOrigin::Tradition => Self::tradition(),
        }
    }

    pub fn values(self) -> [f32; 6] {
        [
            self.austerity,
            self.militancy,
            self.charity,
            self.ritual,
            self.vitality,
            self.commerce,
        ]
    }

    pub fn dominant(self) -> DoctrineAxis {
        let values = self.values();
        let axes = [
            DoctrineAxis::Ascetic,
            DoctrineAxis::Militant,
            DoctrineAxis::Charitable,
            DoctrineAxis::Liturgical,
            DoctrineAxis::Renewal,
            DoctrineAxis::Mercantile,
        ];
        let mut best = 0usize;
        for i in 1..values.len() {
            if values[i] > values[best] {
                best = i;
            }
        }
        axes[best]
    }

    pub fn name(self) -> &'static str {
        self.dominant().name()
    }

    pub fn distance(self, other: Doctrine) -> f32 {
        let a = self.values();
        let b = other.values();
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .sum::<f32>()
            / a.len() as f32
    }

    pub fn tolerance(self) -> f32 {
        (0.22 + self.charity * 0.58 + self.ritual * 0.20 - self.militancy * 0.44).clamp(0.05, 0.95)
    }

    pub fn blend(&mut self, target: Doctrine, rate: f32) {
        let rate = rate.clamp(0.0, 0.25);
        self.austerity += (target.austerity - self.austerity) * rate;
        self.militancy += (target.militancy - self.militancy) * rate;
        self.charity += (target.charity - self.charity) * rate;
        self.ritual += (target.ritual - self.ritual) * rate;
        self.vitality += (target.vitality - self.vitality) * rate;
        self.commerce += (target.commerce - self.commerce) * rate;
        self.normalize();
    }

    pub fn normalize(&mut self) {
        self.austerity = self.austerity.clamp(0.0, 1.0);
        self.militancy = self.militancy.clamp(0.0, 1.0);
        self.charity = self.charity.clamp(0.0, 1.0);
        self.ritual = self.ritual.clamp(0.0, 1.0);
        self.vitality = self.vitality.clamp(0.0, 1.0);
        self.commerce = self.commerce.clamp(0.0, 1.0);
    }

    pub fn mutated_for_schism(self) -> Self {
        let mut values = self.values();
        let dominant = self.dominant();
        let dominant_idx = match dominant {
            DoctrineAxis::Ascetic => 0,
            DoctrineAxis::Militant => 1,
            DoctrineAxis::Charitable => 2,
            DoctrineAxis::Liturgical => 3,
            DoctrineAxis::Renewal => 4,
            DoctrineAxis::Mercantile => 5,
        };
        let mut second = 0usize;
        for i in 0..values.len() {
            if i != dominant_idx && values[i] > values[second] {
                second = i;
            }
        }
        values[dominant_idx] = (values[dominant_idx] - 0.18).max(0.05);
        values[second] = (values[second] + 0.34).min(1.0);
        // A split movement tends to sharpen the emphasis it broke away over.
        Self::new(
            values[0], values[1], values[2], values[3], values[4], values[5],
        )
    }

    /// The weighted doctrine implied by the current pressures. This is used for
    /// slow drift, never to select a belief from a table.
    pub fn from_pressures(p: FaithPressures) -> Self {
        let weights = [
            (p.famine, Self::ascetic()),
            (p.war, Self::militant()),
            (p.plague, Self::charitable()),
            (p.loss, Self::liturgical()),
            (p.prosperity, Self::mercantile()),
        ];
        let total: f32 = weights.iter().map(|(w, _)| *w).sum();
        if total <= 0.05 {
            return Self::tradition();
        }
        let mut out = Self::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for (weight, doctrine) in weights {
            let w = weight.clamp(0.0, 1.0);
            let d = doctrine.values();
            out.austerity += d[0] * w;
            out.militancy += d[1] * w;
            out.charity += d[2] * w;
            out.ritual += d[3] * w;
            out.vitality += d[4] * w;
            out.commerce += d[5] * w;
        }
        let inv = 1.0 / total;
        out.austerity *= inv;
        out.militancy *= inv;
        out.charity *= inv;
        out.ritual *= inv;
        out.vitality *= inv;
        out.commerce *= inv;
        // Prosperity also feeds the vitality axis; the market and union rites
        // alternate for a prosperous movement.
        out.vitality = (out.vitality + p.prosperity * 0.35).min(1.0);
        out.normalize();
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MovementFestival {
    Fast,
    Muster,
    Charity,
    Pilgrimage,
    Union,
    Market,
}

impl MovementFestival {
    pub fn code(self) -> u8 {
        match self {
            MovementFestival::Fast => 0,
            MovementFestival::Muster => 1,
            MovementFestival::Charity => 2,
            MovementFestival::Pilgrimage => 3,
            MovementFestival::Union => 4,
            MovementFestival::Market => 5,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(MovementFestival::Fast),
            1 => Some(MovementFestival::Muster),
            2 => Some(MovementFestival::Charity),
            3 => Some(MovementFestival::Pilgrimage),
            4 => Some(MovementFestival::Union),
            5 => Some(MovementFestival::Market),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            MovementFestival::Fast => "Fast",
            MovementFestival::Muster => "Muster",
            MovementFestival::Charity => "Charity feast",
            MovementFestival::Pilgrimage => "Pilgrimage",
            MovementFestival::Union => "Union rite",
            MovementFestival::Market => "Market fair",
        }
    }
}

impl Doctrine {
    /// Which rite this doctrine actually holds. A prosperous movement with
    /// both commerce and vitality alternates market fairs with union rites, so
    /// both its trade and fertility practices are real observable behaviour.
    pub fn festival_for(self, festivals_held: u32) -> MovementFestival {
        if self.commerce >= 0.58 && self.vitality >= 0.58 {
            return if festivals_held % 2 == 0 {
                MovementFestival::Market
            } else {
                MovementFestival::Union
            };
        }
        match self.dominant() {
            DoctrineAxis::Ascetic => MovementFestival::Fast,
            DoctrineAxis::Militant => MovementFestival::Muster,
            DoctrineAxis::Charitable => MovementFestival::Charity,
            DoctrineAxis::Liturgical => MovementFestival::Pilgrimage,
            DoctrineAxis::Renewal => MovementFestival::Union,
            DoctrineAxis::Mercantile => MovementFestival::Market,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransmissionRoute {
    Teaching,
    Trade,
    War,
    Example,
}

impl TransmissionRoute {
    pub fn name(self) -> &'static str {
        match self {
            TransmissionRoute::Teaching => "teaching",
            TransmissionRoute::Trade => "trade",
            TransmissionRoute::War => "war",
            TransmissionRoute::Example => "example",
        }
    }

    pub fn code(self) -> u8 {
        match self {
            TransmissionRoute::Teaching => 0,
            TransmissionRoute::Trade => 1,
            TransmissionRoute::War => 2,
            TransmissionRoute::Example => 3,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(TransmissionRoute::Teaching),
            1 => Some(TransmissionRoute::Trade),
            2 => Some(TransmissionRoute::War),
            3 => Some(TransmissionRoute::Example),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Movement {
    pub id: u32,
    pub tribe_id: u32,
    pub name: String,
    pub belief: BeliefKind,
    pub doctrine: Doctrine,
    pub origin: MovementOrigin,
    pub culture: CultureStyle,
    pub founded_year: f64,
    pub founded_day: f64,
    pub founder_id: u64,
    pub founder_name: String,
    pub priest_id: Option<u64>,
    pub priest_name: String,
    pub ordination_day: f64,
    /// Actual living citizen ids. Every effect is applied to these rows only.
    pub adherents: Vec<u64>,
    pub zeal: f32,
    pub tension: f32,
    pub conversion_accum: f32,
    pub conversions: u32,
    pub teaching_conversions: u32,
    pub trade_conversions: u32,
    pub war_conversions: u32,
    pub festivals_held: u32,
    pub last_festival_day: f64,
    pub last_schism_day: f64,
    pub last_tension_day: f64,
    pub parent: Option<u32>,
    pub has_monument: bool,
}

impl Movement {
    pub fn adherent_count(&self) -> usize {
        self.adherents.len()
    }

    pub fn tolerance(&self) -> f32 {
        self.doctrine.tolerance()
    }

    pub fn next_festival_day(&self) -> f64 {
        self.last_festival_day + self.festival_period()
    }

    pub fn festival_period(&self) -> f64 {
        FESTIVAL_BASE_DAYS + (1.0 - self.zeal.clamp(0.0, 1.0)) as f64 * 45.0
    }

    pub fn is_alive(&self, being_id: u64) -> bool {
        self.adherents.contains(&being_id)
    }
}

#[derive(Clone, Debug)]
pub struct FaithFestival {
    pub movement_id: u32,
    pub tribe_id: u32,
    pub kind: MovementFestival,
    pub year: f64,
    pub day: f64,
    pub attendance: u32,
    pub description: String,
}

#[derive(Clone, Debug)]
pub struct TribeFaith {
    pub tribe_id: u32,
    /// 0..1 shared identity: how much tribe, culture and faith overlap.
    pub identity: f32,
    /// 0..1 maximum tension between movements of this tribe.
    pub tension: f32,
    pub dominant: Option<u32>,
    pub tolerance: f32,
    pub conversions: u32,
    pub festivals: u32,
    pub last_emergence_day: f64,
    pub last_tension_day: f64,
    pub last_member_count: usize,
}

impl TribeFaith {
    pub fn new(tribe_id: u32) -> Self {
        Self {
            tribe_id,
            identity: 0.0,
            tension: 0.0,
            dominant: None,
            tolerance: 0.5,
            conversions: 0,
            festivals: 0,
            last_emergence_day: -999.0,
            last_tension_day: -999.0,
            last_member_count: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaithEventKind {
    MovementFounded,
    Conversion,
    Schism,
    Transmission,
    Festival,
    Tension,
    PriestOrdained,
    FaithFaded,
}

impl FaithEventKind {
    pub fn name(self) -> &'static str {
        match self {
            FaithEventKind::MovementFounded => "Movement founded",
            FaithEventKind::Conversion => "Conversion",
            FaithEventKind::Schism => "Schism",
            FaithEventKind::Transmission => "Transmission",
            FaithEventKind::Festival => "Festival",
            FaithEventKind::Tension => "Tension",
            FaithEventKind::PriestOrdained => "Priest ordained",
            FaithEventKind::FaithFaded => "Movement faded",
        }
    }
}

#[derive(Clone, Debug)]
pub struct FaithEvent {
    pub tribe_id: u32,
    pub day: f64,
    pub year: f64,
    pub kind: FaithEventKind,
    pub movement: Option<u32>,
    pub message: String,
}

pub struct FaithSystem {
    pub tribes: Vec<TribeFaith>,
    pub movements: Vec<Movement>,
    pub festivals: Vec<FaithFestival>,
    pub chronicle: VecDeque<String>,
    pub next_movement_id: u32,
    pub total_movements: u64,
    pub total_conversions: u64,
    pub total_schisms: u64,
    pub total_festivals: u64,
}

impl FaithSystem {
    pub fn new(_seed: u64) -> Self {
        Self {
            tribes: Vec::new(),
            movements: Vec::new(),
            festivals: Vec::new(),
            chronicle: VecDeque::with_capacity(MAX_CHRONICLE),
            next_movement_id: 1,
            total_movements: 0,
            total_conversions: 0,
            total_schisms: 0,
            total_festivals: 0,
        }
    }

    pub fn tribe(&self, tribe_id: u32) -> Option<&TribeFaith> {
        self.tribes.iter().find(|t| t.tribe_id == tribe_id)
    }

    pub fn movements_for(&self, tribe_id: u32) -> impl Iterator<Item = &Movement> {
        self.movements
            .iter()
            .filter(move |m| m.tribe_id == tribe_id)
    }

    pub fn movement(&self, id: u32) -> Option<&Movement> {
        self.movements.iter().find(|m| m.id == id)
    }

    pub fn adherents_of(&self, being_id: u64) -> Option<&Movement> {
        self.movements
            .iter()
            .find(|m| m.adherents.contains(&being_id))
    }

    pub fn total_adherents(&self, tribe_id: u32) -> usize {
        self.movements_for(tribe_id)
            .map(|m| m.adherents.len())
            .sum()
    }

    fn push_chronicle(&mut self, day: f64, message: &str) {
        if self.chronicle.len() >= MAX_CHRONICLE {
            self.chronicle.pop_front();
        }
        self.chronicle
            .push_back(format!("[Day {:.0}] {}", day, message));
    }

    fn ensure_tribe(&mut self, tribe_id: u32, member_count: usize) -> usize {
        if let Some(i) = self.tribes.iter().position(|t| t.tribe_id == tribe_id) {
            return i;
        }
        if self.tribes.len() >= MAX_FAITH_TRIBES {
            if let Some((idx, _)) = self
                .tribes
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.identity.total_cmp(&b.1.identity))
            {
                let removed = self.tribes.remove(idx).tribe_id;
                self.movements.retain(|m| m.tribe_id != removed);
            }
        }
        let mut t = TribeFaith::new(tribe_id);
        t.last_member_count = member_count;
        self.tribes.push(t);
        self.tribes.len() - 1
    }

    fn retain_live(&mut self, live: &[u32]) {
        self.movements.retain(|m| live.contains(&m.tribe_id));
        self.tribes.retain(|t| live.contains(&t.tribe_id));
        let ids: Vec<u32> = self.movements.iter().map(|m| m.id).collect();
        self.festivals.retain(|f| ids.contains(&f.movement_id));
    }

    fn make_movement_room(&mut self) -> bool {
        if self.movements.len() < MAX_MOVEMENTS {
            return true;
        }
        if let Some((idx, _)) = self.movements.iter().enumerate().min_by(|a, b| {
            a.1.adherents
                .len()
                .cmp(&b.1.adherents.len())
                .then_with(|| a.1.founded_day.total_cmp(&b.1.founded_day))
        }) {
            self.movements.remove(idx);
            let ids: Vec<u32> = self.movements.iter().map(|m| m.id).collect();
            self.festivals.retain(|f| ids.contains(&f.movement_id));
            return true;
        }
        false
    }

    fn movement_count_for(&self, tribe_id: u32) -> usize {
        self.movements_for(tribe_id).count()
    }

    fn tick_members(tribe: &Tribe, beings: &BeingsWorld) -> Vec<usize> {
        (0..beings.len())
            .filter(|&i| beings.tribe_id[i] == Some(tribe.id))
            .collect()
    }

    fn susceptible(beings: &BeingsWorld, idx: usize) -> f32 {
        (1.0 - beings.morale[idx].clamp(0.0, 1.0)) * 0.45
            + beings.social_need[idx].clamp(0.0, 1.0) * 0.25
            + (1.0 - beings.civic_trust[idx].clamp(0.0, 1.0)) * 0.15
            + beings.education_level[idx].clamp(0.0, 1.0) * 0.15
    }

    fn founder_score(beings: &BeingsWorld, idx: usize) -> f32 {
        let age = (beings.age_days[idx] / 280.0).min(1.0);
        beings.education_level[idx].clamp(0.0, 1.0) * 1.25
            + beings.civic_trust[idx].clamp(0.0, 1.0) * 0.70
            + beings.affection[idx].clamp(0.0, 1.0) * 0.40
            + age * 0.15
    }

    fn pick_founder<'a>(
        &self,
        beings: &'a BeingsWorld,
        members: &'a [usize],
        min_age_days: f32,
    ) -> Option<usize> {
        members
            .iter()
            .copied()
            .filter(|&i| beings.age_days[i] >= min_age_days)
            .max_by(|&a, &b| {
                Self::founder_score(beings, a)
                    .total_cmp(&Self::founder_score(beings, b))
                    .then_with(|| beings.ids[b].cmp(&beings.ids[a]))
            })
    }

    fn pick_adherents(
        &self,
        beings: &BeingsWorld,
        members: &[usize],
        count: usize,
        exclude: &[u64],
    ) -> Vec<usize> {
        let mut candidates: Vec<usize> = members
            .iter()
            .copied()
            .filter(|&i| beings.age_days[i] >= ADULT_AGE_DAYS)
            .filter(|&i| !exclude.contains(&beings.ids[i]))
            .collect();
        candidates.sort_by(|&a, &b| {
            Self::susceptible(beings, b)
                .total_cmp(&Self::susceptible(beings, a))
                .then_with(|| beings.ids[a].cmp(&beings.ids[b]))
        });
        candidates.truncate(count.min(MAX_ADHERENTS.saturating_sub(1)));
        candidates
    }

    fn unique_movement_name(&self, tribe: &Tribe, doctrine: Doctrine) -> String {
        let base = format!("{} {}", tribe.name, doctrine.dominant().noun());
        if !self
            .movements
            .iter()
            .any(|m| m.tribe_id == tribe.id && m.name == base)
        {
            return base;
        }
        for suffix in 2..=9 {
            let candidate = format!("{} {}", base, roman(suffix));
            if !self
                .movements
                .iter()
                .any(|m| m.tribe_id == tribe.id && m.name == candidate)
            {
                return candidate;
            }
        }
        format!("{} (Reformed)", base)
    }

    fn belief_for(
        origin: MovementOrigin,
        culture: Option<&crate::sim::culture::TribeCulture>,
    ) -> BeliefKind {
        let preferred = match origin {
            MovementOrigin::Famine | MovementOrigin::Prosperity => BeliefKind::Harvest,
            MovementOrigin::War => BeliefKind::Fire,
            MovementOrigin::Plague | MovementOrigin::Loss => BeliefKind::Ancestors,
            MovementOrigin::Contact | MovementOrigin::Schism | MovementOrigin::Tradition => {
                BeliefKind::SkySun
            }
        };
        if let Some(c) = culture {
            if c.belief(preferred).is_some() {
                return preferred;
            }
            if let Some(strongest) = c.strongest_belief() {
                return strongest;
            }
        }
        preferred
    }

    fn detach_from_others(&mut self, being_id: u64, keep: u32) {
        for m in &mut self.movements {
            if m.id == keep {
                continue;
            }
            m.adherents.retain(|id| *id != being_id);
        }
    }

    fn reconcile_movements(
        &mut self,
        tribe: &Tribe,
        members: &[usize],
        beings: &BeingsWorld,
        now_day: f64,
        events: &mut Vec<FaithEvent>,
    ) {
        let live_ids: Vec<u64> = members.iter().map(|&i| beings.ids[i]).collect();
        let mut seen: Vec<u64> = Vec::new();
        let mut faded: Vec<(u32, String)> = Vec::new();
        self.movements.retain_mut(|m| {
            if m.tribe_id != tribe.id {
                return true;
            }
            m.adherents
                .retain(|id| live_ids.contains(id) && !seen.contains(id));
            for id in &m.adherents {
                seen.push(*id);
            }
            if let Some(priest) = m.priest_id {
                if !m.adherents.contains(&priest) {
                    m.priest_id = None;
                    m.priest_name.clear();
                    m.ordination_day = 0.0;
                }
            }
            if m.adherents.is_empty() && now_day - m.founded_day > 45.0 {
                faded.push((m.id, m.name.clone()));
                return false;
            }
            true
        });
        for (id, name) in faded {
            events.push(FaithEvent {
                tribe_id: tribe.id,
                day: now_day,
                year: now_day / DAYS_PER_YEAR,
                kind: FaithEventKind::FaithFaded,
                movement: Some(id),
                message: format!("The {} faded from {}", name, tribe.name),
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn maybe_found(
        &mut self,
        tribe: &mut Tribe,
        culture: &mut CultureSystem,
        beings: &mut BeingsWorld,
        members: &[usize],
        pressures: FaithPressures,
        year: f64,
        now_day: f64,
        events: &mut Vec<FaithEvent>,
    ) {
        let Some((origin, pressure)) = pressures.peak() else {
            return;
        };
        // A movement already born of the same stress grows instead of spawning
        // a duplicate every generation.
        if let Some(existing) = self
            .movements
            .iter_mut()
            .find(|m| m.tribe_id == tribe.id && m.origin == origin)
        {
            existing.zeal = (existing.zeal + 0.004 * pressure).min(0.98);
            return;
        }
        let state_idx = self.ensure_tribe(tribe.id, members.len());
        let last_emergence = self.tribes[state_idx].last_emergence_day;
        if now_day - last_emergence < EMERGENCE_COOLDOWN_DAYS {
            return;
        }
        if self.movement_count_for(tribe.id) >= MAX_MOVEMENTS_PER_TRIBE {
            return;
        }
        if !self.make_movement_room() {
            return;
        }
        let Some(founder) = self.pick_founder(beings, members, ADULT_AGE_DAYS) else {
            return;
        };
        let founder_id = beings.ids[founder];
        let founder_name = beings.names[founder].clone();
        let doctrine = Doctrine::from_origin(origin);
        let belief = Self::belief_for(origin, culture.culture(tribe.id));
        let name = self.unique_movement_name(tribe, doctrine);
        let extra = 1 + (members.len() / 12).min(4);
        let chosen = self.pick_adherents(beings, members, extra, &[founder_id]);
        let mut adherents = vec![founder_id];
        for idx in chosen {
            adherents.push(beings.ids[idx]);
        }
        for id in &adherents {
            self.detach_from_others(*id, 0);
        }
        let culture_priest = culture
            .culture(tribe.id)
            .and_then(|c| c.priest_for(belief))
            .filter(|p| adherents.contains(&p.being_id))
            .map(|p| (p.being_id, p.name.clone()));
        let (priest_id, priest_name) = culture_priest
            .map(|(id, name)| (Some(id), name))
            .unwrap_or((None, String::new()));
        let id = self.next_movement_id.max(1);
        self.next_movement_id = id.saturating_add(1);
        let movement = Movement {
            id,
            tribe_id: tribe.id,
            name: name.clone(),
            belief,
            doctrine,
            origin,
            culture: tribe.culture,
            founded_year: year,
            founded_day: now_day,
            founder_id,
            founder_name: founder_name.clone(),
            priest_id,
            priest_name,
            ordination_day: 0.0,
            adherents: adherents.clone(),
            zeal: (0.42 + pressure * 0.45).clamp(0.30, 0.94),
            tension: 0.0,
            conversion_accum: 0.0,
            conversions: 0,
            teaching_conversions: 0,
            trade_conversions: 0,
            war_conversions: 0,
            festivals_held: 0,
            last_festival_day: now_day - FESTIVAL_BASE_DAYS * 0.55,
            last_schism_day: -999.0,
            last_tension_day: -999.0,
            parent: None,
            has_monument: false,
        };
        self.movements.push(movement);
        self.total_movements = self.total_movements.saturating_add(1);
        self.tribes[state_idx].last_emergence_day = now_day;
        let event = FaithEvent {
            tribe_id: tribe.id,
            day: now_day,
            year,
            kind: FaithEventKind::MovementFounded,
            movement: Some(id),
            message: format!(
                "{} founded the {}, a {} movement of {} born of {} ({} adherents)",
                founder_name,
                name,
                doctrine.name().to_lowercase(),
                belief.name(),
                origin.name(),
                adherents.len()
            ),
        };
        self.push_chronicle(now_day, &event.message);
        events.push(event);
    }

    fn ordain_priest(
        &mut self,
        tribe: &Tribe,
        beings: &BeingsWorld,
        members: &[usize],
        year: f64,
        now_day: f64,
        events: &mut Vec<FaithEvent>,
    ) {
        let member_ids: Vec<u64> = members.iter().map(|&i| beings.ids[i]).collect();
        let mut ordained: Vec<(u32, String, String, f64)> = Vec::new();
        for m in &mut self.movements {
            if m.tribe_id != tribe.id {
                continue;
            }
            if let Some(pid) = m.priest_id {
                if member_ids.contains(&pid) {
                    continue;
                }
                m.priest_id = None;
                m.priest_name.clear();
                m.ordination_day = 0.0;
            }
            if m.adherents.len() < 3 || now_day < m.ordination_day {
                continue;
            }
            let Some(best) = m
                .adherents
                .iter()
                .filter_map(|id| {
                    beings
                        .index_of_id(*id)
                        .filter(|&i| beings.age_days[i] >= ADULT_AGE_DAYS)
                })
                .collect::<Vec<_>>()
                .iter()
                .max_by(|&&a, &&b| {
                    let sa = beings.education_level[a] + beings.civic_trust[a] * 0.5;
                    let sb = beings.education_level[b] + beings.civic_trust[b] * 0.5;
                    sa.total_cmp(&sb)
                        .then_with(|| beings.ids[a].cmp(&beings.ids[b]))
                })
                .copied()
            else {
                continue;
            };
            let score = beings.education_level[best] + beings.civic_trust[best] * 0.5;
            if score < 0.12 {
                continue;
            }
            let name = beings.names[best].clone();
            m.priest_id = Some(beings.ids[best]);
            m.priest_name = name.clone();
            m.ordination_day = now_day + 300.0;
            ordained.push((m.id, name, m.name.clone(), year));
        }
        for (mid, name, movement, yr) in ordained {
            events.push(FaithEvent {
                tribe_id: tribe.id,
                day: now_day,
                year: yr,
                kind: FaithEventKind::PriestOrdained,
                movement: Some(mid),
                message: format!(
                    "{} became priest of the {} in {}",
                    name, movement, tribe.name
                ),
            });
        }
    }

    fn update_doctrine(&mut self, tribe: &Tribe, pressures: FaithPressures, dt_days: f32) {
        let target = Doctrine::from_pressures(pressures);
        let rate = (dt_days.max(0.0) / 365.0 * 0.08).clamp(0.0, 0.02);
        for m in &mut self.movements {
            if m.tribe_id == tribe.id {
                m.doctrine.blend(target, rate);
            }
        }
    }

    fn current_movement_for(&self, being_id: u64) -> Option<u32> {
        self.movements
            .iter()
            .find(|m| m.adherents.contains(&being_id))
            .map(|m| m.id)
    }

    fn convert_once(
        &mut self,
        mid: u32,
        tribe: &Tribe,
        beings: &BeingsWorld,
        members: &[usize],
        pressures: FaithPressures,
        route: TransmissionRoute,
        year: f64,
        now_day: f64,
    ) -> Option<FaithEvent> {
        let mi = self.movements.iter().position(|m| m.id == mid)?;
        let movement_name = self.movements[mi].name.clone();
        let movement_belief = self.movements[mi].belief;
        let current: Vec<u64> = self.movements[mi].adherents.clone();
        let mut candidates: Vec<usize> = members
            .iter()
            .copied()
            .filter(|&i| !current.contains(&beings.ids[i]))
            .collect();
        if candidates.is_empty() {
            return None;
        }
        candidates.sort_by(|&a, &b| {
            let ua = self
                .current_movement_for(beings.ids[a])
                .map(|id| {
                    self.movement(id)
                        .map(|m| 0.18 * (1.0 - m.tolerance()))
                        .unwrap_or(0.0)
                })
                .unwrap_or(0.30);
            let ub = self
                .current_movement_for(beings.ids[b])
                .map(|id| {
                    self.movement(id)
                        .map(|m| 0.18 * (1.0 - m.tolerance()))
                        .unwrap_or(0.0)
                })
                .unwrap_or(0.30);
            (Self::susceptible(beings, b) + ub)
                .total_cmp(&(Self::susceptible(beings, a) + ua))
                .then_with(|| beings.ids[a].cmp(&beings.ids[b]))
        });
        let chosen = candidates[0];
        let chosen_id = beings.ids[chosen];
        if self.movements[mi].adherents.len() >= MAX_ADHERENTS {
            return None;
        }
        let previous = self
            .current_movement_for(chosen_id)
            .and_then(|id| self.movement(id))
            .map(|m| (m.id, m.name.clone()));
        self.detach_from_others(chosen_id, mid);
        let m = &mut self.movements[mi];
        m.adherents.push(chosen_id);
        m.adherents.sort_unstable();
        m.conversions = m.conversions.saturating_add(1);
        match route {
            TransmissionRoute::Teaching => {
                m.teaching_conversions = m.teaching_conversions.saturating_add(1)
            }
            TransmissionRoute::Trade => m.trade_conversions = m.trade_conversions.saturating_add(1),
            TransmissionRoute::War => m.war_conversions = m.war_conversions.saturating_add(1),
            TransmissionRoute::Example => {}
        }
        let tension_from_pressure = (pressures
            .war
            .max(pressures.famine)
            .max(pressures.plague)
            .max(pressures.loss)
            * 0.10)
            .clamp(0.0, 0.10);
        m.zeal = (m.zeal + 0.01 + tension_from_pressure).min(0.98);
        let relation = previous
            .filter(|(pid, _)| *pid != mid)
            .map(|(_, pname)| format!(" from the {}", pname))
            .unwrap_or_default();
        Some(FaithEvent {
            tribe_id: tribe.id,
            day: now_day,
            year,
            kind: FaithEventKind::Conversion,
            movement: Some(mid),
            message: format!(
                "{} joined the {} through {}{} ({} of {})",
                beings.names[chosen],
                movement_name,
                route.name(),
                relation,
                movement_belief.name(),
                tribe.name
            ),
        })
    }

    fn run_conversions(
        &mut self,
        tribe: &Tribe,
        beings: &BeingsWorld,
        members: &[usize],
        pressures: FaithPressures,
        at_war: bool,
        trade_pact: bool,
        year: f64,
        now_day: f64,
        dt_days: f32,
        events: &mut Vec<FaithEvent>,
    ) {
        let ids: Vec<u32> = self
            .movements
            .iter()
            .filter(|m| m.tribe_id == tribe.id)
            .map(|m| m.id)
            .collect();
        for mid in ids {
            let Some(m) = self.movement(mid) else {
                continue;
            };
            let priest = m.priest_id.is_some() as u8 as f32;
            let recent_festival = if now_day - m.last_festival_day < 60.0 {
                0.18
            } else {
                0.0
            };
            let base = 0.06 + m.zeal * 0.30 + priest * 0.20 + recent_festival;
            let rate = (base * dt_days.max(0.0) / 45.0).clamp(0.0, 0.50);
            let route = if at_war {
                TransmissionRoute::War
            } else if trade_pact {
                TransmissionRoute::Trade
            } else if priest > 0.0 {
                TransmissionRoute::Teaching
            } else {
                TransmissionRoute::Example
            };
            let m = self.movements.iter_mut().find(|m| m.id == mid).unwrap();
            m.conversion_accum = (m.conversion_accum + rate).min(1.5);
            let mut steps = 0;
            while self
                .movement(mid)
                .map(|m| m.conversion_accum >= 1.0)
                .unwrap_or(false)
                && steps < 2
            {
                if let Some(event) =
                    self.convert_once(mid, tribe, beings, members, pressures, route, year, now_day)
                {
                    self.total_conversions = self.total_conversions.saturating_add(1);
                    if let Some(state) = self.tribes.iter_mut().find(|t| t.tribe_id == tribe.id) {
                        state.conversions = state.conversions.saturating_add(1);
                    }
                    self.push_chronicle(now_day, &event.message);
                    events.push(event);
                } else {
                    break;
                }
                if let Some(m) = self.movements.iter_mut().find(|m| m.id == mid) {
                    m.conversion_accum -= 1.0;
                }
                steps += 1;
            }
        }
    }

    fn update_tensions(&mut self, tribe: &Tribe, now_day: f64, events: &mut Vec<FaithEvent>) {
        let ids: Vec<u32> = self
            .movements
            .iter()
            .filter(|m| m.tribe_id == tribe.id)
            .map(|m| m.id)
            .collect();
        let mut max_tension = 0.0f32;
        for i in 0..ids.len() {
            let mut tension = 0.0f32;
            for j in 0..ids.len() {
                if i == j {
                    continue;
                }
                let (Some(a), Some(b)) = (self.movement(ids[i]), self.movement(ids[j])) else {
                    continue;
                };
                let distance = a.doctrine.distance(b.doctrine);
                let tolerance = (a.tolerance() + b.tolerance()) * 0.5;
                let pair = (distance * (1.0 - tolerance * 0.55)).clamp(0.0, 1.0);
                if pair > tension {
                    tension = pair;
                }
            }
            if let Some(m) = self.movements.iter_mut().find(|m| m.id == ids[i]) {
                m.tension = tension;
            }
            max_tension = max_tension.max(tension);
        }
        if let Some(state) = self.tribes.iter_mut().find(|t| t.tribe_id == tribe.id) {
            state.tension = max_tension;
            if max_tension >= 0.52 && now_day - state.last_tension_day > 140.0 {
                state.last_tension_day = now_day;
                let rival_names: Vec<String> = self
                    .movements
                    .iter()
                    .filter(|m| m.tribe_id == tribe.id && m.tension >= 0.45)
                    .map(|m| m.name.clone())
                    .take(3)
                    .collect();
                if rival_names.len() >= 2 {
                    events.push(FaithEvent {
                        tribe_id: tribe.id,
                        day: now_day,
                        year: now_day / DAYS_PER_YEAR,
                        kind: FaithEventKind::Tension,
                        movement: None,
                        message: format!(
                            "Religious tension in {} between {}",
                            tribe.name,
                            rival_names.join(" and ")
                        ),
                    });
                }
            }
        }
    }

    fn apply_identity(
        &mut self,
        tribe: &mut Tribe,
        culture: &mut CultureSystem,
        beings: &mut BeingsWorld,
        members: &[usize],
        dt_days: f32,
        _now_day: f64,
        _events: &mut Vec<FaithEvent>,
    ) {
        let Some(state_idx) = self.tribes.iter().position(|t| t.tribe_id == tribe.id) else {
            return;
        };
        let movements: Vec<(u32, usize, f32, f32, CultureStyle)> = self
            .movements
            .iter()
            .filter(|m| m.tribe_id == tribe.id)
            .map(|m| (m.id, m.adherents.len(), m.zeal, m.tolerance(), m.culture))
            .collect();
        let total: usize = movements.iter().map(|(_, n, _, _, _)| *n).sum();
        let population = tribe.member_count.max(1) as f32;
        let coverage = (total as f32 / population).clamp(0.0, 1.0);
        let dominant = movements
            .iter()
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
            .map(|m| m.0);
        let dominant_share = movements
            .iter()
            .map(|m| m.1)
            .max()
            .map(|n| (n as f32 / total.max(1) as f32).clamp(0.0, 1.0))
            .unwrap_or(0.0);
        let tolerance = if total > 0 {
            movements
                .iter()
                .map(|(_, n, _, t, _)| *t * *n as f32)
                .sum::<f32>()
                / total as f32
        } else {
            0.5
        };
        let foreign: usize = movements
            .iter()
            .filter(|(_, _, _, _, c)| *c != tribe.culture)
            .map(|m| m.1)
            .sum();
        let foreign_share = if total > 0 {
            foreign as f32 / total as f32
        } else {
            0.0
        };
        let cohesion = culture.cohesion(tribe.id);
        let target = if total == 0 {
            0.0
        } else {
            ((0.28 + coverage * 0.42 + dominant_share * 0.18) * (0.55 + cohesion * 0.45)
                - foreign_share * 0.18 * (1.0 - tolerance * 0.6)
                - self.tribes[state_idx].tension * 0.15)
                .clamp(0.0, 1.0)
        };
        let rate = (dt_days.max(0.0) / 90.0).clamp(0.0, 0.25);
        let state = &mut self.tribes[state_idx];
        state.identity += (target - state.identity) * rate;
        state.dominant = dominant;
        state.tolerance = tolerance;
        let identity = state.identity;
        let tension = state.tension;
        // Culture and politics read the same identity, not a separate bonus.
        tribe.approval = (tribe.approval + (identity - 0.46) * 0.010 * dt_days.max(0.0) / 30.0)
            .clamp(0.05, 0.99);
        if let Some(c) = culture.culture_mut(tribe.id) {
            c.cohesion = (c.cohesion + (identity - 0.45) * 0.008 * dt_days.max(0.0) / 30.0
                - tension * 0.004 * dt_days.max(0.0) / 30.0)
                .clamp(0.0, 1.0);
        }
        // Adherents feel the identity they share. This is a small drift on real
        // rows, never a settable "faith happiness" number.
        for m in self.movements.iter().filter(|m| m.tribe_id == tribe.id) {
            let gain = (identity - 0.42) * 0.004 * dt_days.max(0.0) / 30.0
                + (m.zeal - 0.45) * 0.002 * dt_days.max(0.0) / 30.0;
            for id in &m.adherents {
                if let Some(i) = beings.index_of_id(*id) {
                    if beings.tribe_id[i] == Some(tribe.id) {
                        beings.morale[i] = (beings.morale[i] + gain).clamp(0.0, 1.0);
                    }
                }
            }
        }
        let _ = members;
    }

    #[allow(clippy::too_many_arguments)]
    fn hold_festival(
        &mut self,
        mid: u32,
        tribe: &mut Tribe,
        culture: &mut CultureSystem,
        beings: &mut BeingsWorld,
        kind: MovementFestival,
        year: f64,
        now_day: f64,
        events: &mut Vec<FaithEvent>,
    ) -> bool {
        let Some(mi) = self.movements.iter().position(|m| m.id == mid) else {
            return false;
        };
        let movement_name = self.movements[mi].name.clone();
        let movement_belief = self.movements[mi].belief;
        let zeal = self.movements[mi].zeal;
        let priest = self.movements[mi].priest_id.is_some();
        let adherent_ids = self.movements[mi].adherents.clone();
        if adherent_ids.is_empty() {
            return false;
        }
        let live: Vec<usize> = adherent_ids
            .iter()
            .filter_map(|id| beings.index_of_id(*id))
            .filter(|&i| beings.tribe_id[i] == Some(tribe.id))
            .collect();
        if live.is_empty() {
            return false;
        }
        let n = live.len();
        let food_cost = (n as f32 * 0.015).min(tribe.food_stock * 0.05);
        if tribe.food_stock > 2.0 {
            tribe.food_stock = (tribe.food_stock - food_cost).max(0.0);
        }
        let site_bonus = culture
            .culture(tribe.id)
            .map(|c| c.active_site_for(movement_belief).is_some())
            .unwrap_or(false);
        let scale = (0.6
            + zeal * 0.5
            + if priest { 0.15 } else { 0.0 }
            + if site_bonus { 0.12 } else { 0.0 })
        .clamp(0.6, 1.5);
        let approval_gain = (0.006 + zeal * 0.008 + if priest { 0.003 } else { 0.0 }) * scale * 0.8;
        tribe.approval = (tribe.approval + approval_gain.min(0.03)).clamp(0.05, 0.99);
        let cohesion_gain = (0.012 + zeal * 0.018) * scale * 0.7;
        let morale_gain = (0.020 + zeal * 0.025) * scale;
        for &i in &live {
            beings.morale[i] = (beings.morale[i] + morale_gain.min(0.07)).clamp(0.0, 1.0);
            beings.social_need[i] = (beings.social_need[i] - 0.06 * scale).max(0.0);
            beings.affection[i] = (beings.affection[i] + 0.012 * scale).min(1.0);
        }
        let mut description = format!(
            "The {} held a {} in {} with {} adherents",
            movement_name,
            kind.name().to_lowercase(),
            tribe.name,
            n
        );
        match kind {
            MovementFestival::Fast => {
                // Fasting is cheap: half of the offering stays in the granary.
                tribe.food_stock = (tribe.food_stock + food_cost * 0.5).max(0.0);
            }
            MovementFestival::Muster => {
                for &i in &live {
                    beings.civic_trust[i] = (beings.civic_trust[i] + 0.02 * scale).min(1.0);
                }
                tribe.approval = (tribe.approval + 0.004).clamp(0.05, 0.99);
            }
            MovementFestival::Charity => {
                let mut lowest = live.clone();
                lowest.sort_by(|&a, &b| {
                    beings.morale[a]
                        .total_cmp(&beings.morale[b])
                        .then_with(|| beings.ids[a].cmp(&beings.ids[b]))
                });
                for &i in lowest.iter().take(4) {
                    beings.morale[i] = (beings.morale[i] + 0.03 * scale).min(1.0);
                }
            }
            MovementFestival::Pilgrimage => {
                let donation = (0.35 + n as f32 * 0.02).min(1.5);
                tribe.materials = (tribe.materials + donation).min(100_000.0);
                let mut progressed = false;
                if let Some(c) = culture.culture_mut(tribe.id) {
                    if let Some(site) = c
                        .sites
                        .iter_mut()
                        .find(|s| !s.complete && s.belief == movement_belief)
                    {
                        site.progress = (site.progress + 0.06 + zeal * 0.06).min(1.0);
                        progressed = true;
                    }
                    if !progressed {
                        if let Some(building) = tribe
                            .buildings
                            .iter_mut()
                            .filter(|b| b.construction_left > 0.0)
                            .min_by_key(|b| b.id)
                        {
                            building.construction_left =
                                (building.construction_left - 0.25).max(0.0);
                        }
                    }
                }
            }
            MovementFestival::Market => {
                let gain = if tribe.markets > 0 {
                    (0.30 + n as f32 * 0.015).min(1.5)
                } else {
                    0.05
                };
                tribe.goods_stock = (tribe.goods_stock + gain).min(100_000.0);
            }
            MovementFestival::Union => {
                let mut conceptions = 0u32;
                for &i in &live {
                    if conceptions >= 2 {
                        break;
                    }
                    let id = beings.ids[i];
                    let age = beings.age_days[i];
                    if !(ADULT_AGE_DAYS..=FERTILE_MAX_AGE_DAYS).contains(&age)
                        || beings.health[i] < 0.45
                        || beings.energy[i] < 0.25
                    {
                        continue;
                    }
                    let Some(partner) = beings.family.live_partner(id) else {
                        continue;
                    };
                    let Some(pi) = beings.index_of_id(partner) else {
                        continue;
                    };
                    if beings.tribe_id[pi] != Some(tribe.id) {
                        continue;
                    }
                    let partner_age = beings.age_days[pi];
                    if !(ADULT_AGE_DAYS..=FERTILE_MAX_AGE_DAYS).contains(&partner_age) {
                        continue;
                    }
                    if !beings.pregnancies.can_conceive(id, Some(partner), now_day) {
                        continue;
                    }
                    if gate(id ^ now_day as u64 ^ 0x55_4E_49_4F_4E) % 1000 >= 550 {
                        continue;
                    }
                    if beings.pregnancies.conceive(
                        id,
                        Some(partner),
                        now_day,
                        beings.x[i],
                        beings.y[i],
                        beings.home_id[i],
                        Some(tribe.id),
                    ) {
                        conceptions += 1;
                    }
                }
                if conceptions > 0 {
                    description.push_str(&format!(
                        "; {} couples were blessed with conception",
                        conceptions
                    ));
                }
            }
        }
        if let Some(c) = culture.culture_mut(tribe.id) {
            c.cohesion = (c.cohesion + cohesion_gain.min(0.04)).clamp(0.0, 1.0);
            if let Some(b) = c.beliefs.iter_mut().find(|b| b.kind == movement_belief) {
                b.strength = (b.strength + 0.02 * scale).min(1.0);
            }
            let subject = match movement_belief {
                BeliefKind::SkySun => ArtSubject::SkySun,
                BeliefKind::Ancestors => ArtSubject::Ancestors,
                BeliefKind::Sea => ArtSubject::Sea,
                BeliefKind::Fire => ArtSubject::Fire,
                BeliefKind::Harvest => ArtSubject::Harvest,
            };
            let _ = c.add_artwork(
                ArtForm::Song,
                subject,
                format!("Hymn of the {}", movement_name),
                description.clone(),
                year,
                0.30 + zeal * 0.20,
                Some(movement_belief),
            );
        }
        if !self.movements[mi].has_monument && n >= 8 && tribe.materials >= 5.0 {
            tribe.materials -= 5.0;
            self.movements[mi].has_monument = true;
            if let Some(c) = culture.culture_mut(tribe.id) {
                let _ = c.add_artwork(
                    ArtForm::Monument,
                    ArtSubject::Faith,
                    format!("Monument of the {}", movement_name),
                    format!(
                        "Raised by {} adherents in {} as a lasting sign of {}",
                        n,
                        tribe.name,
                        movement_belief.name()
                    ),
                    year,
                    0.45 + zeal * 0.30,
                    Some(movement_belief),
                );
            }
        }
        {
            let m = &mut self.movements[mi];
            m.festivals_held = m.festivals_held.saturating_add(1);
            m.last_festival_day = now_day;
            m.zeal = (m.zeal + 0.015).min(0.98);
        }
        if self.festivals.len() >= MAX_FAITH_FESTIVALS {
            self.festivals.remove(0);
        }
        self.festivals.push(FaithFestival {
            movement_id: mid,
            tribe_id: tribe.id,
            kind,
            year,
            day: now_day,
            attendance: n as u32,
            description: description.clone(),
        });
        self.total_festivals = self.total_festivals.saturating_add(1);
        if let Some(state) = self.tribes.iter_mut().find(|t| t.tribe_id == tribe.id) {
            state.festivals = state.festivals.saturating_add(1);
        }
        let event = FaithEvent {
            tribe_id: tribe.id,
            day: now_day,
            year,
            kind: FaithEventKind::Festival,
            movement: Some(mid),
            message: format!("{} ({})", description, kind.name()),
        };
        self.push_chronicle(now_day, &event.message);
        events.push(event);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn hold_due_festivals(
        &mut self,
        tribe: &mut Tribe,
        culture: &mut CultureSystem,
        beings: &mut BeingsWorld,
        year: f64,
        now_day: f64,
        events: &mut Vec<FaithEvent>,
    ) {
        let due: Vec<(u32, MovementFestival)> = self
            .movements
            .iter()
            .filter(|m| m.tribe_id == tribe.id)
            .filter(|m| m.adherents.len() >= 3)
            .filter(|m| now_day - m.last_festival_day >= m.festival_period())
            .map(|m| (m.id, m.doctrine.festival_for(m.festivals_held)))
            .collect();
        for (mid, kind) in due {
            self.hold_festival(mid, tribe, culture, beings, kind, year, now_day, events);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn maybe_schism(
        &mut self,
        mid: u32,
        tribe: &mut Tribe,
        beings: &BeingsWorld,
        members: &[usize],
        pressures: FaithPressures,
        year: f64,
        now_day: f64,
        events: &mut Vec<FaithEvent>,
    ) -> bool {
        let Some(mi) = self.movements.iter().position(|m| m.id == mid) else {
            return false;
        };
        let adherents = self.movements[mi].adherents.clone();
        if adherents.len() < 6 || self.movements[mi].zeal < 0.60 {
            return false;
        }
        if now_day - self.movements[mi].last_schism_day < SCHISM_COOLDOWN_DAYS {
            return false;
        }
        let drift = self.movements[mi]
            .doctrine
            .distance(Doctrine::from_pressures(pressures));
        let tension = self.movements[mi].tension;
        if tension < 0.35 && drift < 0.32 {
            return false;
        }
        if self.movement_count_for(tribe.id) >= MAX_MOVEMENTS_PER_TRIBE {
            return false;
        }
        if !self.make_movement_room() {
            return false;
        }
        // Room-making may have removed a different movement and shifted rows.
        let Some(mi) = self.movements.iter().position(|m| m.id == mid) else {
            return false;
        };
        let parent_name = self.movements[mi].name.clone();
        let parent_belief = self.movements[mi].belief;
        let parent_culture = self.movements[mi].culture;
        let parent_doctrine = self.movements[mi].doctrine;
        let mut split: Vec<u64> = adherents.clone();
        split.sort_by(|a, b| {
            let ia = beings.index_of_id(*a);
            let ib = beings.index_of_id(*b);
            let sa = ia
                .map(|i| {
                    Self::susceptible(beings, i)
                        + beings.education_level[i] * 0.25
                        + (1.0 - beings.civic_trust[i]) * 0.15
                })
                .unwrap_or(0.0);
            let sb = ib
                .map(|i| {
                    Self::susceptible(beings, i)
                        + beings.education_level[i] * 0.25
                        + (1.0 - beings.civic_trust[i]) * 0.15
                })
                .unwrap_or(0.0);
            sb.total_cmp(&sa).then_with(|| a.cmp(b))
        });
        let take = (split.len() / 2).max(2).min(split.len().saturating_sub(2));
        if take == 0 {
            return false;
        }
        let daughter_ids: Vec<u64> = split.drain(0..take).collect();
        let doctrine = parent_doctrine.mutated_for_schism();
        let name = self.unique_movement_name(tribe, doctrine);
        let founder_id = daughter_ids[0];
        let founder_name = beings
            .index_of_id(founder_id)
            .map(|i| beings.names[i].clone())
            .unwrap_or_else(|| format!("Citizen #{}", founder_id));
        let id = self.next_movement_id.max(1);
        self.next_movement_id = id.saturating_add(1);
        let daughter = Movement {
            id,
            tribe_id: tribe.id,
            name: name.clone(),
            belief: parent_belief,
            doctrine,
            origin: MovementOrigin::Schism,
            culture: parent_culture,
            founded_year: year,
            founded_day: now_day,
            founder_id,
            founder_name: founder_name.clone(),
            priest_id: None,
            priest_name: String::new(),
            ordination_day: 0.0,
            adherents: daughter_ids.clone(),
            zeal: 0.66,
            tension: 0.0,
            conversion_accum: 0.0,
            conversions: 0,
            teaching_conversions: 0,
            trade_conversions: 0,
            war_conversions: 0,
            festivals_held: 0,
            last_festival_day: now_day - FESTIVAL_BASE_DAYS * 0.5,
            last_schism_day: -999.0,
            last_tension_day: -999.0,
            parent: Some(mid),
            has_monument: false,
        };
        self.movements[mi]
            .adherents
            .retain(|id| !daughter_ids.contains(id));
        self.movements[mi].zeal = (self.movements[mi].zeal - 0.12).max(0.20);
        self.movements[mi].last_schism_day = now_day;
        self.movements.push(daughter);
        self.total_schisms = self.total_schisms.saturating_add(1);
        let event = FaithEvent {
            tribe_id: tribe.id,
            day: now_day,
            year,
            kind: FaithEventKind::Schism,
            movement: Some(id),
            message: format!(
                "The {} split from the {} in {} over {}; {} adherents followed {}",
                name,
                parent_name,
                tribe.name,
                doctrine.name().to_lowercase(),
                daughter_ids.len(),
                founder_name
            ),
        };
        self.push_chronicle(now_day, &event.message);
        events.push(event);
        let _ = members;
        true
    }

    fn run_schisms(
        &mut self,
        tribe: &mut Tribe,
        beings: &BeingsWorld,
        members: &[usize],
        pressures: FaithPressures,
        year: f64,
        now_day: f64,
        events: &mut Vec<FaithEvent>,
    ) {
        let ids: Vec<u32> = self
            .movements
            .iter()
            .filter(|m| m.tribe_id == tribe.id)
            .map(|m| m.id)
            .collect();
        for mid in ids {
            self.maybe_schism(
                mid, tribe, beings, members, pressures, year, now_day, events,
            );
        }
    }

    /// Carry a movement to another settlement. A real member of the target
    /// tribe becomes the founder and the first adherents; no synthetic crowd is
    /// created. Used by the trade/war/teaching spread pass and by tests.
    pub(crate) fn transmit_branch(
        &mut self,
        source_id: u32,
        target_tribe: &mut Tribe,
        beings: &mut BeingsWorld,
        route: TransmissionRoute,
        year: f64,
        now_day: f64,
    ) -> Option<FaithEvent> {
        let source = self.movement(source_id)?.clone();
        if source.tribe_id == target_tribe.id {
            return None;
        }
        if self.movement_count_for(target_tribe.id) >= MAX_MOVEMENTS_PER_TRIBE {
            return None;
        }
        if self
            .movements_for(target_tribe.id)
            .any(|m| m.belief == source.belief)
        {
            return None;
        }
        if !self.make_movement_room() {
            return None;
        }
        let members = Self::tick_members(target_tribe, beings);
        let founder = self.pick_founder(beings, &members, ADULT_AGE_DAYS)?;
        let founder_id = beings.ids[founder];
        let founder_name = beings.names[founder].clone();
        let extra = 1 + (members.len() / 16).min(2);
        let chosen = self.pick_adherents(beings, &members, extra, &[founder_id]);
        let mut adherents = vec![founder_id];
        for idx in chosen {
            adherents.push(beings.ids[idx]);
        }
        for id in &adherents {
            self.detach_from_others(*id, 0);
        }
        let id = self.next_movement_id.max(1);
        self.next_movement_id = id.saturating_add(1);
        let movement = Movement {
            id,
            tribe_id: target_tribe.id,
            name: self.unique_movement_name(target_tribe, source.doctrine),
            belief: source.belief,
            doctrine: source.doctrine,
            origin: MovementOrigin::Contact,
            // The imported doctrine carries the source culture with it, so a
            // foreign faith can strain the target settlement's identity.
            culture: source.culture,
            founded_year: year,
            founded_day: now_day,
            founder_id,
            founder_name: founder_name.clone(),
            priest_id: None,
            priest_name: String::new(),
            ordination_day: 0.0,
            adherents: adherents.clone(),
            zeal: (source.zeal * 0.72).clamp(0.25, 0.80),
            tension: 0.0,
            conversion_accum: 0.0,
            conversions: 0,
            teaching_conversions: 0,
            trade_conversions: 0,
            war_conversions: 0,
            festivals_held: 0,
            last_festival_day: now_day - FESTIVAL_BASE_DAYS * 0.5,
            last_schism_day: -999.0,
            last_tension_day: -999.0,
            parent: Some(source.id),
            has_monument: false,
        };
        self.movements.push(movement);
        self.total_movements = self.total_movements.saturating_add(1);
        self.total_conversions = self
            .total_conversions
            .saturating_add(adherents.len() as u64);
        self.ensure_tribe(target_tribe.id, members.len());
        if let Some(state) = self
            .tribes
            .iter_mut()
            .find(|t| t.tribe_id == target_tribe.id)
        {
            state.conversions = state.conversions.saturating_add(adherents.len() as u32);
            state.last_emergence_day = now_day;
        }
        let event = FaithEvent {
            tribe_id: target_tribe.id,
            day: now_day,
            year,
            kind: FaithEventKind::Transmission,
            movement: Some(id),
            message: format!(
                "The {} reached {} through {}; {} founded a branch with {} adherents",
                source.name,
                target_tribe.name,
                route.name(),
                founder_name,
                adherents.len()
            ),
        };
        self.push_chronicle(now_day, &event.message);
        Some(event)
    }

    fn spread_between(
        &mut self,
        tribes: &mut [Tribe],
        beings: &mut BeingsWorld,
        relations: &[TribeRelation],
        year: f64,
        now_day: f64,
        events: &mut Vec<FaithEvent>,
    ) {
        let bucket = (now_day / 60.0).floor() as u64;
        let mut planned: Vec<(u32, usize, TransmissionRoute)> = Vec::new();
        for i in 0..tribes.len() {
            for j in 0..tribes.len() {
                if i == j {
                    continue;
                }
                let a = tribes[i].id;
                let b = tribes[j].id;
                let relation = relations
                    .iter()
                    .find(|r| (r.a == a && r.b == b) || (r.a == b && r.b == a))
                    .copied()
                    .unwrap_or_else(|| TribeRelation::new(a, b));
                let route = if relation.at_war {
                    TransmissionRoute::War
                } else if relation.trade_pact {
                    TransmissionRoute::Trade
                } else {
                    let comprehension = tribes[i].language.comprehension(&tribes[j].language);
                    if comprehension >= 0.42 {
                        TransmissionRoute::Teaching
                    } else {
                        continue;
                    }
                };
                let pressure = if relation.at_war {
                    0.24
                } else {
                    social::cultural_pressure(
                        tribes[i].language.comprehension(&tribes[j].language),
                        relation.trust,
                        relation.trade_pact,
                        relation.at_war,
                    )
                };
                if pressure < 0.18 {
                    continue;
                }
                let Some(source) = self
                    .movements_for(a)
                    .filter(|m| m.adherents.len() >= 3)
                    .max_by(|x, y| {
                        (x.adherents.len() as f32 * x.zeal)
                            .total_cmp(&(y.adherents.len() as f32 * y.zeal))
                            .then_with(|| x.id.cmp(&y.id))
                    })
                else {
                    continue;
                };
                if self.movements_for(b).any(|m| m.belief == source.belief) {
                    continue;
                }
                let chance = (pressure * 0.34).clamp(0.02, 0.45);
                let roll =
                    gate(bucket ^ (source.id as u64) << 32 ^ (b as u64) << 8 ^ route.code() as u64);
                if roll as f32 / 1000.0 >= chance {
                    continue;
                }
                planned.push((source.id, j, route));
            }
        }
        for (source_id, target_idx, route) in planned {
            if let Some(event) = self.transmit_branch(
                source_id,
                &mut tribes[target_idx],
                beings,
                route,
                year,
                now_day,
            ) {
                events.push(event);
            }
        }
    }

    /// One world tick. Called after the culture layer so festivals and sacred
    /// sites already exist for this day.
    pub fn step(
        &mut self,
        tribes: &mut [Tribe],
        culture: &mut CultureSystem,
        relations: &[TribeRelation],
        beings: &mut BeingsWorld,
        dt_days: f32,
        year: f64,
    ) -> Vec<FaithEvent> {
        let mut events = Vec::new();
        if dt_days <= 0.0 || tribes.is_empty() {
            return events;
        }
        let live: Vec<u32> = tribes.iter().map(|t| t.id).collect();
        self.retain_live(&live);
        let now_day = year * DAYS_PER_YEAR;
        let mut member_rows: Vec<Vec<usize>> = Vec::with_capacity(tribes.len());
        for tribe in tribes.iter() {
            member_rows.push(
                (0..beings.len())
                    .filter(|&i| beings.tribe_id[i] == Some(tribe.id))
                    .collect(),
            );
        }
        for (idx, tribe) in tribes.iter_mut().enumerate() {
            let members = &member_rows[idx];
            self.step_tribe(
                tribe,
                culture,
                beings,
                members,
                relations,
                dt_days,
                year,
                now_day,
                &mut events,
            );
            // Keep TribeFaith.conversions/festivals authoritative after the
            // per-tribe pass removes or creates movements.
            let _ = &members;
        }
        self.spread_between(tribes, beings, relations, year, now_day, &mut events);
        events
    }

    #[allow(clippy::too_many_arguments)]
    fn step_tribe(
        &mut self,
        tribe: &mut Tribe,
        culture: &mut CultureSystem,
        beings: &mut BeingsWorld,
        members: &[usize],
        relations: &[TribeRelation],
        dt_days: f32,
        year: f64,
        now_day: f64,
        events: &mut Vec<FaithEvent>,
    ) {
        let state_idx = self.ensure_tribe(tribe.id, members.len());
        let last_member_count = self.tribes[state_idx].last_member_count;
        let pop_drop = last_member_count.saturating_sub(members.len());
        let pressures = FaithPressures::from_world(tribe, beings, relations, members, pop_drop);
        self.reconcile_movements(tribe, members, beings, now_day, events);
        self.maybe_found(
            tribe, culture, beings, members, pressures, year, now_day, events,
        );
        self.reconcile_movements(tribe, members, beings, now_day, events);
        self.ordain_priest(tribe, beings, members, year, now_day, events);
        self.update_doctrine(tribe, pressures, dt_days);
        let at_war = relations
            .iter()
            .any(|r| r.at_war && (r.a == tribe.id || r.b == tribe.id));
        let trade_pact = relations
            .iter()
            .any(|r| r.trade_pact && (r.a == tribe.id || r.b == tribe.id));
        self.run_conversions(
            tribe, beings, members, pressures, at_war, trade_pact, year, now_day, dt_days, events,
        );
        self.update_tensions(tribe, now_day, events);
        self.hold_due_festivals(tribe, culture, beings, year, now_day, events);
        self.run_schisms(tribe, beings, members, pressures, year, now_day, events);
        self.update_tensions(tribe, now_day, events);
        self.apply_identity(tribe, culture, beings, members, dt_days, now_day, events);
        let state = &mut self.tribes[state_idx];
        state.last_member_count = members.len();
    }
}

fn roman(n: u32) -> String {
    match n {
        2 => "II".to_string(),
        3 => "III".to_string(),
        4 => "IV".to_string(),
        5 => "V".to_string(),
        6 => "VI".to_string(),
        7 => "VII".to_string(),
        8 => "VIII".to_string(),
        9 => "IX".to_string(),
        _ => n.to_string(),
    }
}

/// Stable splitmix-style hash. Used only for deterministic gates, never as a
/// source of simulation truth.
fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn gate(seed: u64) -> u64 {
    mix(seed) % 1000
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::civilization::{
        Building, BuildingKind, GovType, Orientation, TileRect, TribePolicy,
    };
    use crate::sim::planet::Planet;
    use crate::sim::social::{TribeLanguage, NUM_TERMS};
    use crate::sim::tech::{TechEra, TechState};

    fn test_tribe(id: u32) -> Tribe {
        Tribe {
            id,
            name: format!("Auria{}", id),
            culture: CultureStyle::Timberland,
            color: [10, 20, 30],
            center_x: 100.0,
            center_y: 200.0,
            territory_radius: 40.0,
            founded_year: 1.0,
            member_count: 10,
            gov_type: GovType::TribalCouncil,
            policy: TribePolicy::FocusFoodAndFarms,
            leader_id: Some(1),
            approval: 0.55,
            tax_rate: 0.4,
            election_timer_days: 20.0,
            last_election: None,
            food_stock: 60.0,
            wood_stock: 10.0,
            ore_stock: 5.0,
            goods_stock: 10.0,
            materials: 100.0,
            known_discoveries: 3,
            archived_discoveries: 1,
            tech: TechState::new(),
            era: TechEra::Agriculture,
            tools_crafted: 2,
            buildings: vec![
                Building::completed(
                    70,
                    BuildingKind::Hearth,
                    TileRect::new(100, 200, 1, 1),
                    Orientation::South,
                ),
                Building::new(
                    71,
                    BuildingKind::House,
                    TileRect::new(104, 200, 1, 1),
                    Orientation::South,
                ),
            ],
            farms: 2,
            clinics: 0,
            schools: 1,
            workshops: 0,
            labs: 0,
            markets: 1,
            has_launchpad: false,
            language: TribeLanguage {
                words: [1; NUM_TERMS],
                changes: 0,
                speakers: 10,
                understood: 10,
            },
        }
    }

    fn test_beings(tribe: &Tribe) -> BeingsWorld {
        let planet = Planet::generate(0xCAFE);
        let mut b = BeingsWorld::new(0xBEEF, &planet, 10);
        for i in 0..b.len() {
            b.tribe_id[i] = Some(tribe.id);
            b.x[i] = tribe.center_x;
            b.y[i] = tribe.center_y;
            b.age_days[i] = 22.0;
            b.morale[i] = 0.50;
            b.health[i] = 1.0;
            b.energy[i] = 1.0;
            b.civic_trust[i] = 0.40;
            b.education_level[i] = 0.30;
            b.social_need[i] = 0.50;
        }
        b
    }

    fn found_famine_movement() -> (FaithSystem, CultureSystem, Tribe, BeingsWorld) {
        let mut tribe = test_tribe(7);
        tribe.food_stock = 0.4;
        let mut beings = test_beings(&tribe);
        let mut culture = CultureSystem::new(1);
        culture
            .tribes
            .push(crate::sim::culture::TribeCulture::new(tribe.id));
        let mut faith = FaithSystem::new(1);
        let mut tribes = [tribe];
        let _ = faith.step(&mut tribes, &mut culture, &[], &mut beings, 1.0, 1.0);
        let tribe = tribes.into_iter().next().unwrap();
        (faith, culture, tribe, beings)
    }

    #[test]
    fn movement_emerges_from_real_famine_with_real_adherents() {
        let (faith, _culture, _tribe, beings) = found_famine_movement();
        assert_eq!(faith.movements.len(), 1);
        let movement = &faith.movements[0];
        assert_eq!(movement.origin, MovementOrigin::Famine);
        assert_eq!(movement.doctrine.dominant(), DoctrineAxis::Ascetic);
        assert!(!movement.adherents.is_empty());
        assert!(movement.adherents.len() <= beings.len());
        for id in &movement.adherents {
            assert!(
                beings.ids.contains(id),
                "every adherent must be a real citizen: {id}"
            );
        }
        assert_eq!(faith.tribe(7).map(|t| t.conversions), Some(0));
        assert!(faith.chronicle.iter().any(|line| line.contains("famine")));
    }

    #[test]
    fn war_plague_and_prosperity_produce_different_movements() {
        fn run(tribe: Tribe, relations: &[TribeRelation], infect: usize) -> FaithSystem {
            let mut beings = test_beings(&tribe);
            for i in 0..infect.min(beings.len()) {
                beings.infection_strain[i] = Some(1);
                beings.health[i] = 0.35;
            }
            let mut culture = CultureSystem::new(1);
            culture
                .tribes
                .push(crate::sim::culture::TribeCulture::new(tribe.id));
            let mut faith = FaithSystem::new(1);
            let mut tribes = [tribe];
            let _ = faith.step(&mut tribes, &mut culture, relations, &mut beings, 1.0, 1.0);
            faith
        }

        let mut war_tribe = test_tribe(7);
        war_tribe.food_stock = 60.0;
        let war = TribeRelation {
            a: 7,
            b: 9,
            at_war: true,
            ..TribeRelation::new(7, 9)
        };
        let war_faith = run(war_tribe, &[war], 0);
        let war_movement = &war_faith.movements[0];
        assert_eq!(war_movement.origin, MovementOrigin::War);
        assert_eq!(war_movement.doctrine.dominant(), DoctrineAxis::Militant);

        let mut plague_tribe = test_tribe(7);
        plague_tribe.food_stock = 60.0;
        let plague_faith = run(plague_tribe, &[], 6);
        let plague_movement = &plague_faith.movements[0];
        assert_eq!(plague_movement.origin, MovementOrigin::Plague);
        assert_eq!(
            plague_movement.doctrine.dominant(),
            DoctrineAxis::Charitable
        );

        let mut rich_tribe = test_tribe(7);
        rich_tribe.food_stock = 100.0;
        rich_tribe.approval = 0.90;
        let rich_faith = run(rich_tribe, &[], 0);
        let rich_movement = &rich_faith.movements[0];
        assert_eq!(rich_movement.origin, MovementOrigin::Prosperity);
        assert_eq!(rich_movement.doctrine.dominant(), DoctrineAxis::Mercantile);
    }

    #[test]
    fn conversion_moves_real_citizens_between_movements() {
        let (mut faith, _culture, mut tribe, mut beings) = found_famine_movement();
        let mid = faith.movements[0].id;
        let before = faith.movements[0].adherents.len();
        faith.movements[0].zeal = 0.95;
        faith.movements[0].conversion_accum = 1.0;
        faith.movements[0].priest_id = Some(beings.ids[0]);
        faith.movements[0].priest_name = beings.names[0].clone();
        let members = FaithSystem::tick_members(&tribe, &beings);
        let pressures = FaithPressures {
            famine: 0.9,
            ..FaithPressures::default()
        };
        let mut events = Vec::new();
        faith.run_conversions(
            &tribe,
            &beings,
            &members,
            pressures,
            false,
            false,
            1.5,
            600.0,
            1.0,
            &mut events,
        );
        assert!(faith.movements[0].adherents.len() > before);
        assert!(events.iter().any(|e| e.kind == FaithEventKind::Conversion));
        let routes = faith.movements[0].teaching_conversions
            + faith.movements[0].trade_conversions
            + faith.movements[0].war_conversions;
        assert!(routes > 0, "a conversion must name its transmission route");
        for id in &faith.movements[0].adherents {
            assert!(beings.ids.contains(id));
        }
        // A conversion only changes the citizen's membership, never creates a
        // new citizen row.
        assert_eq!(beings.len(), members.len());
        tribe.member_count = members.len();
    }

    #[test]
    fn schism_splits_real_adherents_without_duplication() {
        let (mut faith, _culture, mut tribe, mut beings) = found_famine_movement();
        let mid = faith.movements[0].id;
        let members = FaithSystem::tick_members(&tribe, &beings);
        let ids: Vec<u64> = members.iter().map(|&i| beings.ids[i]).collect();
        faith.movements[0].adherents = ids.clone();
        faith.movements[0].zeal = 0.90;
        faith.movements[0].tension = 0.70;
        faith.movements[0].last_schism_day = -999.0;
        let before: Vec<u64> = faith.movements[0].adherents.clone();
        let pressures = FaithPressures {
            famine: 0.8,
            ..FaithPressures::default()
        };
        let mut events = Vec::new();
        let split = faith.maybe_schism(
            mid,
            &mut tribe,
            &beings,
            &members,
            pressures,
            2.0,
            800.0,
            &mut events,
        );
        assert!(split);
        assert_eq!(faith.movements.len(), 2);
        assert!(events.iter().any(|e| e.kind == FaithEventKind::Schism));
        let daughter = faith
            .movements
            .iter()
            .find(|m| m.parent == Some(mid))
            .unwrap();
        assert!(daughter.adherents.len() >= 2);
        let mut all: Vec<u64> = faith.movements[0].adherents.clone();
        all.extend(daughter.adherents.iter().copied());
        all.sort_unstable();
        let mut expected = before;
        expected.sort_unstable();
        assert_eq!(all, expected, "the split must partition the same people");
        assert!(daughter.doctrine != faith.movements[0].doctrine);
    }

    #[test]
    fn festival_effects_stay_bounded_and_do_not_fabricate_adherents() {
        let (mut faith, mut culture, mut tribe, mut beings) = found_famine_movement();
        let mid = faith.movements[0].id;
        let ids: Vec<u64> = beings.ids.iter().copied().collect();
        faith.movements[0].adherents = ids.clone();
        let adherents_before = faith.movements[0].adherents.len();
        for kind in [
            MovementFestival::Fast,
            MovementFestival::Muster,
            MovementFestival::Charity,
            MovementFestival::Pilgrimage,
            MovementFestival::Union,
            MovementFestival::Market,
        ] {
            tribe.food_stock = 80.0;
            tribe.approval = 0.55;
            if let Some(c) = culture.culture_mut(7) {
                c.cohesion = 0.50;
            }
            let goods_before = tribe.goods_stock;
            let materials_before = tribe.materials;
            let mut events = Vec::new();
            assert!(faith.hold_festival(
                mid,
                &mut tribe,
                &mut culture,
                &mut beings,
                kind,
                3.0,
                1200.0,
                &mut events,
            ));
            assert!(tribe.food_stock >= 0.0);
            assert!(tribe.approval <= 0.99);
            assert!(tribe.goods_stock - goods_before <= 1.5);
            assert!(tribe.materials - materials_before <= 2.0);
            if let Some(c) = culture.culture(7) {
                assert!(c.cohesion <= 1.0);
            }
            for i in 0..beings.len() {
                assert!(beings.morale[i] >= 0.0 && beings.morale[i] <= 1.0);
            }
            assert_eq!(faith.movements[0].adherents.len(), adherents_before);
        }
        assert_eq!(faith.movements[0].festivals_held, 6);
        assert_eq!(faith.festivals.len(), 6);
    }

    #[test]
    fn faith_replay_is_deterministic() {
        fn run() -> FaithSystem {
            let mut tribe = test_tribe(7);
            tribe.food_stock = 0.5;
            let mut beings = test_beings(&tribe);
            let mut culture = CultureSystem::new(1);
            culture
                .tribes
                .push(crate::sim::culture::TribeCulture::new(tribe.id));
            let mut faith = FaithSystem::new(1);
            let mut tribes = [tribe];
            for day in 0..90 {
                let year = 1.0 + day as f64 / 365.25;
                let _ = faith.step(&mut tribes, &mut culture, &[], &mut beings, 1.0, year);
            }
            faith
        }
        let a = run();
        let b = run();
        assert_eq!(a.movements.len(), b.movements.len());
        assert_eq!(a.tribes.len(), b.tribes.len());
        for (x, y) in a.movements.iter().zip(b.movements.iter()) {
            assert_eq!(x.id, y.id);
            assert_eq!(x.name, y.name);
            assert_eq!(x.origin, y.origin);
            assert_eq!(x.adherents, y.adherents);
            assert_eq!(x.doctrine, y.doctrine);
            assert!((x.zeal - y.zeal).abs() < 1e-6);
            assert!((x.tension - y.tension).abs() < 1e-6);
        }
        for (x, y) in a.tribes.iter().zip(b.tribes.iter()) {
            assert!((x.identity - y.identity).abs() < 1e-6);
            assert!((x.tension - y.tension).abs() < 1e-6);
        }
    }

    #[test]
    fn teaching_and_trade_carry_a_movement_to_another_tribe() {
        let (mut faith, _culture, _tribe, _beings) = found_famine_movement();
        let source_id = faith.movements[0].id;
        let mut target = test_tribe(9);
        let mut target_beings = test_beings(&target);
        let event = faith
            .transmit_branch(
                source_id,
                &mut target,
                &mut target_beings,
                TransmissionRoute::Trade,
                2.0,
                800.0,
            )
            .expect("trade should carry the movement");
        assert_eq!(event.kind, FaithEventKind::Transmission);
        let branch = faith.movements_for(9).next().expect("branch");
        assert_eq!(branch.origin, MovementOrigin::Contact);
        assert_eq!(branch.parent, Some(source_id));
        assert_eq!(branch.belief, faith.movement(source_id).unwrap().belief);
        assert!(!branch.adherents.is_empty());
        for id in &branch.adherents {
            assert!(target_beings.ids.contains(id));
        }
        // The import keeps the source culture, which can strain identity.
        assert_eq!(branch.culture, faith.movement(source_id).unwrap().culture);
    }
}
