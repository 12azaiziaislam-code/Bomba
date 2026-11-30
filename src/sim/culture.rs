//! Emergent culture: beliefs, sacred sites, priesthood, rites, festivals and
//! art. Nothing in this module selects a belief from a script. Pressures come
//! from the tribe's real environment (coast, desert, forest fire, mountain),
//! from real production (harvests), from real losses (population drops, war)
//! and from contact with neighbours (language comprehension and trust).
//!
//! All collections are hard-bounded per tribe. The module is deterministic:
//! there is no RNG, and every decision is a threshold or a weighted score over
//! current world state.

use crate::sim::beings::BeingsWorld;
use crate::sim::civilization::{CitizenRole, TileRect, Tribe};
use crate::sim::planet::{Biome, Planet};
use crate::sim::social::{self, TribeRelation};
use std::collections::VecDeque;

pub const MAX_BELIEFS: usize = 4;
pub const MAX_RITES: usize = 6;
pub const MAX_ARTWORKS: usize = 8;
pub const MAX_SITES: usize = 3;
pub const MAX_FESTIVALS: usize = 12;
pub const MAX_CULTURE_TRIBES: usize = 64;
pub const MAX_CHRONICLE: usize = 96;

/// Occupancy ids for sacred sites live above the normal building id range so
/// the planet's single reservation grid can hold both without ambiguity.
pub const SACRED_OCCUPANCY_BASE: u32 = 0x8000_0000;

const DAYS_PER_YEAR: f64 = 365.25;
const HALF_YEAR: f64 = DAYS_PER_YEAR * 0.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BeliefKind {
    SkySun,
    Ancestors,
    Sea,
    Fire,
    Harvest,
}

impl BeliefKind {
    pub const ALL: [BeliefKind; 5] = [
        BeliefKind::SkySun,
        BeliefKind::Ancestors,
        BeliefKind::Sea,
        BeliefKind::Fire,
        BeliefKind::Harvest,
    ];

    pub fn code(self) -> u8 {
        match self {
            BeliefKind::SkySun => 0,
            BeliefKind::Ancestors => 1,
            BeliefKind::Sea => 2,
            BeliefKind::Fire => 3,
            BeliefKind::Harvest => 4,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(BeliefKind::SkySun),
            1 => Some(BeliefKind::Ancestors),
            2 => Some(BeliefKind::Sea),
            3 => Some(BeliefKind::Fire),
            4 => Some(BeliefKind::Harvest),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            BeliefKind::SkySun => "Sky and Sun",
            BeliefKind::Ancestors => "Ancestors",
            BeliefKind::Sea => "The Sea",
            BeliefKind::Fire => "Fire",
            BeliefKind::Harvest => "Harvest",
        }
    }

    /// Days between observances. Sea and harvest rites follow seasonal work;
    /// ancestor rites are slower and more formal.
    pub fn rite_period_days(self) -> f32 {
        match self {
            BeliefKind::SkySun => 45.0,
            BeliefKind::Ancestors => 80.0,
            BeliefKind::Sea => 60.0,
            BeliefKind::Fire => 50.0,
            BeliefKind::Harvest => 70.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BeliefOrigin {
    Land,
    Harvest,
    Fire,
    Loss,
    War,
    Contact,
    Tradition,
}

impl BeliefOrigin {
    pub fn code(self) -> u8 {
        match self {
            BeliefOrigin::Land => 0,
            BeliefOrigin::Harvest => 1,
            BeliefOrigin::Fire => 2,
            BeliefOrigin::Loss => 3,
            BeliefOrigin::War => 4,
            BeliefOrigin::Contact => 5,
            BeliefOrigin::Tradition => 6,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(BeliefOrigin::Land),
            1 => Some(BeliefOrigin::Harvest),
            2 => Some(BeliefOrigin::Fire),
            3 => Some(BeliefOrigin::Loss),
            4 => Some(BeliefOrigin::War),
            5 => Some(BeliefOrigin::Contact),
            6 => Some(BeliefOrigin::Tradition),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            BeliefOrigin::Land => "the land",
            BeliefOrigin::Harvest => "a great harvest",
            BeliefOrigin::Fire => "fire",
            BeliefOrigin::Loss => "loss",
            BeliefOrigin::War => "war",
            BeliefOrigin::Contact => "contact with neighbours",
            BeliefOrigin::Tradition => "inherited tradition",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Belief {
    pub kind: BeliefKind,
    /// 0..1. Strengthens when conditions keep pressing and decays when they do
    /// not, so a drought-born sky cult fades after generations of plenty.
    pub strength: f32,
    pub founded_year: f64,
    pub origin: BeliefOrigin,
    pub observances: u32,
}

#[derive(Clone, Debug)]
pub struct Rite {
    pub belief: BeliefKind,
    pub period_days: f32,
    pub next_day: f64,
    pub last_day: f64,
    pub performances: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArtForm {
    Mural,
    Song,
    Epic,
    Monument,
}

impl ArtForm {
    pub fn code(self) -> u8 {
        match self {
            ArtForm::Mural => 0,
            ArtForm::Song => 1,
            ArtForm::Epic => 2,
            ArtForm::Monument => 3,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(ArtForm::Mural),
            1 => Some(ArtForm::Song),
            2 => Some(ArtForm::Epic),
            3 => Some(ArtForm::Monument),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ArtForm::Mural => "Mural",
            ArtForm::Song => "Song",
            ArtForm::Epic => "Epic",
            ArtForm::Monument => "Monument",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArtSubject {
    SkySun,
    Ancestors,
    Sea,
    Fire,
    Harvest,
    Temple,
    Victory,
    Mourning,
    Foundation,
    Faith,
}

impl ArtSubject {
    pub fn code(self) -> u8 {
        match self {
            ArtSubject::SkySun => 0,
            ArtSubject::Ancestors => 1,
            ArtSubject::Sea => 2,
            ArtSubject::Fire => 3,
            ArtSubject::Harvest => 4,
            ArtSubject::Temple => 5,
            ArtSubject::Victory => 6,
            ArtSubject::Mourning => 7,
            ArtSubject::Foundation => 8,
            ArtSubject::Faith => 9,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(ArtSubject::SkySun),
            1 => Some(ArtSubject::Ancestors),
            2 => Some(ArtSubject::Sea),
            3 => Some(ArtSubject::Fire),
            4 => Some(ArtSubject::Harvest),
            5 => Some(ArtSubject::Temple),
            6 => Some(ArtSubject::Victory),
            7 => Some(ArtSubject::Mourning),
            8 => Some(ArtSubject::Foundation),
            9 => Some(ArtSubject::Faith),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ArtSubject::SkySun => "the sky",
            ArtSubject::Ancestors => "the ancestors",
            ArtSubject::Sea => "the sea",
            ArtSubject::Fire => "fire",
            ArtSubject::Harvest => "the harvest",
            ArtSubject::Temple => "the temple",
            ArtSubject::Victory => "victory",
            ArtSubject::Mourning => "the dead",
            ArtSubject::Foundation => "the founding",
            ArtSubject::Faith => "the faith",
        }
    }

    fn from_belief(kind: BeliefKind) -> Self {
        match kind {
            BeliefKind::SkySun => ArtSubject::SkySun,
            BeliefKind::Ancestors => ArtSubject::Ancestors,
            BeliefKind::Sea => ArtSubject::Sea,
            BeliefKind::Fire => ArtSubject::Fire,
            BeliefKind::Harvest => ArtSubject::Harvest,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Artwork {
    pub id: u32,
    pub form: ArtForm,
    pub subject: ArtSubject,
    pub title: String,
    pub description: String,
    pub year: f64,
    pub quality: f32,
    pub belief: Option<BeliefKind>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SacredSiteKind {
    Shrine,
    Temple,
}

impl SacredSiteKind {
    pub fn code(self) -> u8 {
        match self {
            SacredSiteKind::Shrine => 0,
            SacredSiteKind::Temple => 1,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(SacredSiteKind::Shrine),
            1 => Some(SacredSiteKind::Temple),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            SacredSiteKind::Shrine => "Shrine",
            SacredSiteKind::Temple => "Temple",
        }
    }

    pub fn footprint(self) -> f32 {
        match self {
            SacredSiteKind::Shrine => 2.0,
            SacredSiteKind::Temple => 3.0,
        }
    }

    pub fn material_cost(self) -> f32 {
        match self {
            SacredSiteKind::Shrine => 16.0,
            SacredSiteKind::Temple => 55.0,
        }
    }

    pub fn build_days(self) -> f32 {
        match self {
            SacredSiteKind::Shrine => 10.0,
            SacredSiteKind::Temple => 32.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SacredSite {
    pub id: u32,
    pub tribe_id: u32,
    pub kind: SacredSiteKind,
    pub belief: BeliefKind,
    pub rect: TileRect,
    /// 0..1 construction progress.
    pub progress: f32,
    pub complete: bool,
    /// Completion mural and announcement are emitted exactly once.
    pub celebrated: bool,
    pub built_year: f64,
}

impl SacredSite {
    pub fn occupancy_id(&self) -> u32 {
        SACRED_OCCUPANCY_BASE | (self.id & 0x7fff_ffff)
    }
}

#[derive(Clone, Debug)]
pub struct Priest {
    pub being_id: u64,
    pub name: String,
    pub belief: BeliefKind,
    /// 0..1. Grows with every rite and festival this priest leads.
    pub devotion: f32,
    pub ordained_year: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FestivalKind {
    Harvest,
    Solstice,
    Victory,
    Mourning,
}

impl FestivalKind {
    pub fn code(self) -> u8 {
        match self {
            FestivalKind::Harvest => 0,
            FestivalKind::Solstice => 1,
            FestivalKind::Victory => 2,
            FestivalKind::Mourning => 3,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(FestivalKind::Harvest),
            1 => Some(FestivalKind::Solstice),
            2 => Some(FestivalKind::Victory),
            3 => Some(FestivalKind::Mourning),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            FestivalKind::Harvest => "Harvest festival",
            FestivalKind::Solstice => "Solstice festival",
            FestivalKind::Victory => "Victory festival",
            FestivalKind::Mourning => "Mourning rite",
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            FestivalKind::Harvest => "🌾",
            FestivalKind::Solstice => "☀",
            FestivalKind::Victory => "🏆",
            FestivalKind::Mourning => "🕯",
        }
    }
}

#[derive(Clone, Debug)]
pub struct FestivalRecord {
    pub kind: FestivalKind,
    pub year: f64,
    pub day: f64,
    pub belief: BeliefKind,
    pub attendance: u32,
    pub description: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CultureEventKind {
    BeliefFounded,
    BeliefAdopted,
    RitePerformed,
    Festival,
    ArtCreated,
    SiteRequested,
    SiteCompleted,
    PriestOrdained,
}

impl CultureEventKind {
    pub fn name(self) -> &'static str {
        match self {
            CultureEventKind::BeliefFounded => "Belief founded",
            CultureEventKind::BeliefAdopted => "Belief adopted",
            CultureEventKind::RitePerformed => "Rite performed",
            CultureEventKind::Festival => "Festival",
            CultureEventKind::ArtCreated => "Art created",
            CultureEventKind::SiteRequested => "Sacred site requested",
            CultureEventKind::SiteCompleted => "Sacred site completed",
            CultureEventKind::PriestOrdained => "Priest ordained",
        }
    }
}

#[derive(Clone, Debug)]
pub struct CultureEvent {
    pub tribe_id: u32,
    pub day: f64,
    pub year: f64,
    pub kind: CultureEventKind,
    pub belief: Option<BeliefKind>,
    pub festival: Option<FestivalKind>,
    pub message: String,
}

/// Inputs that make a belief plausible. The step function fills these from
/// the planet, the tribe's production and its real losses; tests can construct
/// them directly to exercise the same emergence rules.
#[derive(Clone, Copy, Debug, Default)]
pub struct BeliefPressures {
    pub sun: f32,
    pub ancestors: f32,
    pub sea: f32,
    pub fire: f32,
    pub harvest: f32,
}

impl BeliefPressures {
    pub fn get(self, kind: BeliefKind) -> f32 {
        match kind {
            BeliefKind::SkySun => self.sun,
            BeliefKind::Ancestors => self.ancestors,
            BeliefKind::Sea => self.sea,
            BeliefKind::Fire => self.fire,
            BeliefKind::Harvest => self.harvest,
        }
    }

    pub fn set(&mut self, kind: BeliefKind, value: f32) {
        let value = value.clamp(0.0, 1.0);
        match kind {
            BeliefKind::SkySun => self.sun = value,
            BeliefKind::Ancestors => self.ancestors = value,
            BeliefKind::Sea => self.sea = value,
            BeliefKind::Fire => self.fire = value,
            BeliefKind::Harvest => self.harvest = value,
        }
    }

    /// Sky, sea and fire pressures read the real terrain and fire layer
    /// around the settlement. Harvest and ancestor pressure need production
    /// and demographic inputs, so they are filled by the caller.
    pub fn from_land(planet: &Planet, cx: f32, cy: f32) -> Self {
        let radius = 27i32;
        let mut samples = 0u32;
        let mut water = 0u32;
        let mut desert = 0u32;
        let mut forest = 0u32;
        let mut mountain = 0u32;
        let mut burning = 0u32;
        for oy in (-radius..=radius).step_by(3) {
            for ox in (-radius..=radius).step_by(3) {
                let idx = planet.idx_at(cx + ox as f32, cy + oy as f32);
                samples += 1;
                let biome = planet.biome[idx];
                if biome.is_water() {
                    water += 1;
                    continue;
                }
                match biome {
                    Biome::Desert | Biome::Savanna => desert += 1,
                    Biome::Forest | Biome::Taiga => forest += 1,
                    Biome::Mountain | Biome::SnowPeak => mountain += 1,
                    _ => {}
                }
                if planet.fire[idx] > 0.03 {
                    burning += 1;
                }
            }
        }
        let samples = samples.max(1) as f32;
        let water_fraction = water as f32 / samples;
        let desert_fraction = desert as f32 / samples;
        let forest_fraction = forest as f32 / samples;
        let mountain_fraction = mountain as f32 / samples;
        let fire_fraction = burning as f32 / samples;

        let sea = ((water_fraction - 0.10) * 1.8).clamp(0.0, 1.0);
        let sun = (desert_fraction * 1.35
            + (1.0 - forest_fraction) * 0.12
            + mountain_fraction * 0.15)
            .clamp(0.0, 1.0);
        let fire = (fire_fraction * 9.0).clamp(0.0, 1.0);
        Self {
            sun,
            ancestors: 0.0,
            sea,
            fire,
            harvest: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TribeCulture {
    pub tribe_id: u32,
    pub beliefs: Vec<Belief>,
    pub rites: Vec<Rite>,
    pub artworks: Vec<Artwork>,
    pub sites: Vec<SacredSite>,
    pub priests: Vec<Priest>,
    pub festivals: Vec<FestivalRecord>,
    /// 0..1 shared identity. Fed by beliefs, sacred sites, priests and recent
    /// festivals; worn down by hunger, war and losses.
    pub cohesion: f32,
    pub morale_bonus: f32,
    pub festivals_held: u32,
    pub rites_performed: u32,
    pub conversions: u32,
    pub last_calendar_day: f64,
    pub last_festival_day: f64,
    pub last_harvest_day: f64,
    pub last_rite_day: f64,
    pub last_member_count: usize,
    pub last_leader_id: Option<u64>,
    pub war_active: bool,
    pub war_start_day: f64,
    pub ordination_day: f64,
    pub next_art_id: u32,
}

impl TribeCulture {
    pub fn new(tribe_id: u32) -> Self {
        Self {
            tribe_id,
            beliefs: Vec::new(),
            rites: Vec::new(),
            artworks: Vec::new(),
            sites: Vec::new(),
            priests: Vec::new(),
            festivals: Vec::new(),
            cohesion: 0.45,
            morale_bonus: 0.0,
            festivals_held: 0,
            rites_performed: 0,
            conversions: 0,
            last_calendar_day: 0.0,
            last_festival_day: -999.0,
            last_harvest_day: -999.0,
            last_rite_day: -999.0,
            last_member_count: 0,
            last_leader_id: None,
            war_active: false,
            war_start_day: 0.0,
            ordination_day: 0.0,
            next_art_id: 1,
        }
    }

    pub fn belief(&self, kind: BeliefKind) -> Option<&Belief> {
        self.beliefs.iter().find(|b| b.kind == kind)
    }

    pub fn strongest_belief(&self) -> Option<BeliefKind> {
        self.beliefs
            .iter()
            .max_by(|a, b| a.strength.total_cmp(&b.strength))
            .map(|b| b.kind)
    }

    pub fn active_site_for(&self, kind: BeliefKind) -> Option<&SacredSite> {
        self.sites
            .iter()
            .find(|s| s.complete && s.belief == kind)
    }

    pub fn active_sites(&self) -> usize {
        self.sites.iter().filter(|s| s.complete).count()
    }

    pub fn priest_for(&self, kind: BeliefKind) -> Option<&Priest> {
        self.priests.iter().find(|p| p.belief == kind)
    }

    fn ensure_rite(&mut self, kind: BeliefKind, now_day: f64) {
        if self.rites.iter().any(|r| r.belief == kind) {
            return;
        }
        if self.rites.len() >= MAX_RITES {
            if let Some((idx, _)) = self
                .rites
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.next_day.total_cmp(&b.1.next_day))
            {
                self.rites.remove(idx);
            }
        }
        let period = kind.rite_period_days();
        self.rites.push(Rite {
            belief: kind,
            period_days: period,
            next_day: now_day + period as f64 * 0.4,
            last_day: -999.0,
            performances: 0,
        });
    }

    /// Add a belief without exceeding the per-tribe cap. If the tribe already
    /// holds the maximum, a clearly stronger new pressure replaces the weakest
    /// existing belief; otherwise the existing one is reinforced instead.
    pub fn adopt_belief(
        &mut self,
        kind: BeliefKind,
        strength: f32,
        year: f64,
        now_day: f64,
        origin: BeliefOrigin,
    ) -> bool {
        let strength = strength.clamp(0.05, 0.98);
        if let Some(existing) = self.beliefs.iter_mut().find(|b| b.kind == kind) {
            existing.strength = (existing.strength + strength * 0.35).min(1.0);
            self.ensure_rite(kind, now_day);
            return false;
        }
        if self.beliefs.len() >= MAX_BELIEFS {
            let weakest = self
                .beliefs
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.strength.total_cmp(&b.1.strength))
                .map(|(i, b)| (i, b.kind, b.strength));
            let Some((idx, weakest_kind, weakest_strength)) = weakest else {
                return false;
            };
            if strength <= weakest_strength + 0.12 {
                return false;
            }
            self.beliefs.remove(idx);
            self.rites.retain(|r| r.belief != weakest_kind);
        }
        self.beliefs.push(Belief {
            kind,
            strength,
            founded_year: year,
            origin,
            observances: 0,
        });
        self.ensure_rite(kind, now_day);
        true
    }

    /// Core emergence rule. Beliefs form when a real pressure stays above a
    /// threshold; they strengthen while it persists and decay while it fades.
    pub fn observe_pressures(
        &mut self,
        pressures: &BeliefPressures,
        year: f64,
        now_day: f64,
        dt_days: f32,
        events: &mut Vec<CultureEvent>,
    ) {
        for kind in BeliefKind::ALL {
            let pressure = pressures.get(kind).clamp(0.0, 1.0);
            if let Some(existing) = self.beliefs.iter_mut().find(|b| b.kind == kind) {
                let drift = (pressure - 0.25) * 0.010 * dt_days.max(0.0);
                existing.strength = (existing.strength + drift).clamp(0.05, 1.0);
            } else if pressure >= 0.30 {
                let origin = match kind {
                    BeliefKind::SkySun | BeliefKind::Sea => BeliefOrigin::Land,
                    BeliefKind::Ancestors => BeliefOrigin::Loss,
                    BeliefKind::Fire => BeliefOrigin::Fire,
                    BeliefKind::Harvest => BeliefOrigin::Harvest,
                };
                if self.adopt_belief(
                    kind,
                    (0.32 + (pressure - 0.30) * 0.75).min(0.88),
                    year,
                    now_day,
                    origin,
                ) {
                    events.push(CultureEvent {
                        tribe_id: self.tribe_id,
                        day: now_day,
                        year,
                        kind: CultureEventKind::BeliefFounded,
                        belief: Some(kind),
                        festival: None,
                        message: format!(
                            "{} began to venerate {} after {}",
                            self.tribe_name_placeholder(),
                            kind.name(),
                            origin.name()
                        ),
                    });
                }
            }
        }
        // Long-unpractised beliefs fade; the floor keeps a tiny ember alive
        // instead of producing noisy found/forget cycles.
        for belief in &mut self.beliefs {
            if belief.strength > 0.07 {
                belief.strength = (belief.strength - 0.0006 * dt_days.max(0.0)).max(0.05);
            }
        }
    }

    /// The tribe name is not stored in `TribeCulture`; events are rewritten by
    /// the caller when it has the tribe. This keeps the culture state independent
    /// of display strings for save stability.
    fn tribe_name_placeholder(&self) -> String {
        format!("Tribe #{}", self.tribe_id)
    }

    pub fn add_artwork(
        &mut self,
        form: ArtForm,
        subject: ArtSubject,
        title: String,
        description: String,
        year: f64,
        quality: f32,
        belief: Option<BeliefKind>,
    ) -> Option<u32> {
        let quality = quality.clamp(0.05, 1.0);
        if self.artworks.len() >= MAX_ARTWORKS {
            let weakest = self
                .artworks
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.quality.total_cmp(&b.1.quality))
                .map(|(i, _)| i);
            let Some(idx) = weakest else {
                return None;
            };
            if quality <= self.artworks[idx].quality + 0.03 {
                return None;
            }
            self.artworks.remove(idx);
        }
        let id = self.next_art_id;
        self.next_art_id = self.next_art_id.saturating_add(1);
        self.artworks.push(Artwork {
            id,
            form,
            subject,
            title,
            description,
            year,
            quality,
            belief,
        });
        Some(id)
    }

    fn member_indices(&self, beings: &BeingsWorld) -> Vec<usize> {
        (0..beings.len())
            .filter(|&i| beings.tribe_id[i] == Some(self.tribe_id))
            .collect()
    }

    fn update_priest(
        &mut self,
        tribe: &mut Tribe,
        beings: &mut BeingsWorld,
        year: f64,
        now_day: f64,
        events: &mut Vec<CultureEvent>,
    ) {
        // Remove stale priests (dead, migrated or no longer members).
        self.priests.retain(|p| {
            beings
                .index_of_id(p.being_id)
                .map(|i| beings.tribe_id[i] == Some(self.tribe_id))
                .unwrap_or(false)
        });
        let Some(belief) = self.strongest_belief() else {
            return;
        };
        if !self.priests.is_empty() && now_day < self.ordination_day {
            if let Some(p) = self.priests.iter_mut().find(|p| p.belief == belief) {
                // Devotion is a real accumulated record, not a fixed caste.
                p.devotion = (p.devotion + 0.0004).min(1.0);
            }
            return;
        }
        let members = self.member_indices(beings);
        let Some(&best) = members
            .iter()
            .filter(|&&i| beings.age_days[i] >= 14.0)
            .max_by(|&&a, &&b| {
                let sa = beings.education_level[a] * 1.5
                    + beings.affection[a] * 0.8
                    + beings.civic_trust[a] * 0.7
                    + (beings.age_days[a] / 365.25).min(0.4)
                    + if beings.role[a] == CitizenRole::Scholar {
                        0.25
                    } else {
                        0.0
                    };
                let sb = beings.education_level[b] * 1.5
                    + beings.affection[b] * 0.8
                    + beings.civic_trust[b] * 0.7
                    + (beings.age_days[b] / 365.25).min(0.4)
                    + if beings.role[b] == CitizenRole::Scholar {
                        0.25
                    } else {
                        0.0
                    };
                sa.total_cmp(&sb)
            })
        else {
            return;
        };
        let score = beings.education_level[best] + beings.civic_trust[best] * 0.5;
        if score < 0.12 {
            return;
        }
        let name = beings.names[best].clone();
        let being_id = beings.ids[best];
        self.priests.clear();
        self.priests.push(Priest {
            being_id,
            name: name.clone(),
            belief,
            devotion: (0.30 + beings.education_level[best] * 0.45).min(0.9),
            ordained_year: year,
        });
        self.ordination_day = now_day + 220.0;
        beings.affection[best] = (beings.affection[best] + 0.05).min(1.0);
        beings.civic_trust[best] = (beings.civic_trust[best] + 0.04).min(1.0);
        events.push(CultureEvent {
            tribe_id: self.tribe_id,
            day: now_day,
            year,
            kind: CultureEventKind::PriestOrdained,
            belief: Some(belief),
            festival: None,
            message: format!(
                "{} was ordained priest of {} in {}",
                name,
                belief.name(),
                tribe.name
            ),
        });
    }

    fn update_sites(
        &mut self,
        planet: &mut Planet,
        tribe: &mut Tribe,
        year: f64,
        now_day: f64,
        dt_days: f32,
        next_site_id: &mut u32,
        events: &mut Vec<CultureEvent>,
    ) {
        // Advance real construction. A sacred site is paid for up front in
        // treasury materials and then built by the settlement's labour.
        for site in &mut self.sites {
            if site.complete {
                continue;
            }
            let labour = (0.55 + tribe.member_count as f32 / 45.0).min(1.5);
            site.progress =
                (site.progress + dt_days.max(0.0) / site.kind.build_days() * labour).min(1.0);
            if site.progress >= 1.0 {
                site.complete = true;
                site.built_year = year;
            }
        }
        let completed: Vec<(u32, BeliefKind, SacredSiteKind)> = self
            .sites
            .iter()
            .filter(|s| s.complete && !s.celebrated)
            .map(|s| (s.id, s.belief, s.kind))
            .collect();
        for (id, belief, kind) in completed {
            if let Some(site) = self.sites.iter_mut().find(|s| s.id == id) {
                site.celebrated = true;
            }
            if let Some(b) = self.beliefs.iter_mut().find(|b| b.kind == belief) {
                b.strength = (b.strength + 0.12).min(1.0);
            }
            self.cohesion = (self.cohesion + 0.08).min(1.0);
            let quality = 0.55 + self.cohesion * 0.35 + (tribe.era as usize as f32) * 0.02;
            let title = format!("Mural of the {} of {}", kind.name(), belief.name());
            let description = format!(
                "Painted for the completion of {} #{} in {}",
                kind.name(),
                id,
                tribe.name
            );
            if self
                .add_artwork(
                    ArtForm::Mural,
                    ArtSubject::Temple,
                    title,
                    description.clone(),
                    year,
                    quality,
                    Some(belief),
                )
                .is_some()
            {
                events.push(CultureEvent {
                    tribe_id: self.tribe_id,
                    day: now_day,
                    year,
                    kind: CultureEventKind::ArtCreated,
                    belief: Some(belief),
                    festival: None,
                    message: format!(
                        "🎨 {}'s new mural honours {}",
                        tribe.name,
                        belief.name()
                    ),
                });
            }
            events.push(CultureEvent {
                tribe_id: self.tribe_id,
                day: now_day,
                year,
                kind: CultureEventKind::SiteCompleted,
                belief: Some(belief),
                festival: None,
                message: format!(
                    "⛩ {} completed a {} of {} (#{})",
                    tribe.name,
                    kind.name().to_lowercase(),
                    belief.name(),
                    id
                ),
            });
        }

        // Request at most one new sacred site per step. The strongest belief
        // with no site is preferred; a large, well-established cult earns a
        // temple rather than another shrine.
        if self.sites.len() >= MAX_SITES {
            return;
        }
        let candidate = self
            .beliefs
            .iter()
            .filter(|b| b.strength >= 0.52 && self.sites.iter().all(|s| s.belief != b.kind))
            .max_by(|a, b| a.strength.total_cmp(&b.strength))
            .map(|b| b.kind);
        let Some(belief) = candidate else {
            return;
        };
        let kind = if self.belief(belief).map(|b| b.strength).unwrap_or(0.0) >= 0.72
            && tribe.member_count >= 24
        {
            SacredSiteKind::Temple
        } else {
            SacredSiteKind::Shrine
        };
        let cost = kind.material_cost();
        if tribe.materials < cost {
            return;
        }
        let Some(rect) = find_sacred_rect(planet, tribe.center_x, tribe.center_y, kind) else {
            return;
        };
        tribe.materials -= cost;
        let id = *next_site_id;
        *next_site_id = next_site_id.saturating_add(1).max(1);
        let site = SacredSite {
            id,
            tribe_id: tribe.id,
            kind,
            belief,
            rect,
            progress: 0.0,
            complete: false,
            celebrated: false,
            built_year: 0.0,
        };
        planet.reserve_building_site(rect, site.occupancy_id());
        self.sites.push(site);
        events.push(CultureEvent {
            tribe_id: self.tribe_id,
            day: now_day,
            year,
            kind: CultureEventKind::SiteRequested,
            belief: Some(belief),
            festival: None,
            message: format!(
                "⛩ {} began a {} of {} ({:.0} materials)",
                tribe.name,
                kind.name().to_lowercase(),
                belief.name(),
                cost
            ),
        });
    }

    fn perform_rites(
        &mut self,
        tribe: &mut Tribe,
        beings: &mut BeingsWorld,
        year: f64,
        now_day: f64,
        events: &mut Vec<CultureEvent>,
    ) {
        let members = self.member_indices(beings);
        if members.is_empty() {
            return;
        }
        let mut due: Vec<usize> = Vec::new();
        for (i, rite) in self.rites.iter().enumerate() {
            if now_day >= rite.next_day {
                due.push(i);
            }
        }
        for i in due {
            let belief_kind = self.rites[i].belief;
            let Some(belief_strength) = self.belief(belief_kind).map(|b| b.strength) else {
                continue;
            };
            let period = self.rites[i].period_days as f64;
            self.rites[i].next_day = now_day + period;
            self.rites[i].last_day = now_day;
            self.rites[i].performances = self.rites[i].performances.saturating_add(1);
            if let Some(b) = self.beliefs.iter_mut().find(|b| b.kind == belief_kind) {
                b.observances = b.observances.saturating_add(1);
            }
            let site_bonus = if self.active_site_for(belief_kind).is_some() {
                1.0
            } else {
                0.0
            };
            let priest_bonus = self
                .priest_for(belief_kind)
                .map(|p| p.devotion)
                .unwrap_or(0.0);
            let era_bonus = (tribe.era as usize as f32 * 0.03).min(0.25);
            let effect = belief_strength
                * (0.35 + site_bonus * 0.35 + priest_bonus * 0.30 + era_bonus);
            if effect <= 0.02 {
                continue;
            }
            // Offerings are a real cost but never starve the settlement.
            let offering = (0.25 + tribe.member_count as f32 * 0.004).min(tribe.food_stock * 0.04);
            if offering > 0.0 && tribe.food_stock > 2.0 {
                tribe.food_stock -= offering;
            }
            tribe.approval = (tribe.approval + 0.006 * effect).clamp(0.05, 0.99);
            self.cohesion = (self.cohesion + 0.012 * effect).min(1.0);
            self.rites_performed = self.rites_performed.saturating_add(1);
            self.last_rite_day = now_day;
            let mut morale_gain = 0.010 * effect;
            for &m in &members {
                beings.morale[m] = (beings.morale[m] + morale_gain).min(1.0);
                beings.social_need[m] = (beings.social_need[m] - 0.012 * effect).max(0.0);
                beings.affection[m] = (beings.affection[m] + 0.004 * effect).min(1.0);
            }
            if let Some(p) = self.priests.iter_mut().find(|p| p.belief == belief_kind) {
                p.devotion = (p.devotion + 0.003 * effect).min(1.0);
            }
            events.push(CultureEvent {
                tribe_id: self.tribe_id,
                day: now_day,
                year,
                kind: CultureEventKind::RitePerformed,
                belief: Some(belief_kind),
                festival: None,
                message: format!(
                    "{} rite of {} held in {} ({:.0} attend)",
                    if site_bonus > 0.0 { "Temple" } else { "Village" },
                    belief_kind.name(),
                    tribe.name,
                    members.len()
                ),
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn hold_festival(
        &mut self,
        kind: FestivalKind,
        belief: BeliefKind,
        tribe: &mut Tribe,
        beings: &mut BeingsWorld,
        year: f64,
        now_day: f64,
        description: String,
        events: &mut Vec<CultureEvent>,
    ) {
        let members = self.member_indices(beings);
        if members.is_empty() {
            return;
        }
        let belief_strength = self.belief(belief).map(|b| b.strength).unwrap_or(0.0);
        let site_bonus = if self.active_site_for(belief).is_some() {
            1.0
        } else {
            0.0
        };
        let priest_bonus = self.priest_for(belief).map(|p| p.devotion).unwrap_or(0.0);
        let era_bonus = (tribe.era as usize as f32 * 0.025).min(0.2);
        let scale = (0.55 + belief_strength * 0.55 + site_bonus * 0.22 + priest_bonus * 0.20
            + era_bonus)
            .clamp(0.5, 1.7);

        let (approval_gain, cohesion_gain, morale_gain) = match kind {
            FestivalKind::Harvest => (0.040, 0.075, 0.075),
            FestivalKind::Solstice => (0.028, 0.065, 0.060),
            FestivalKind::Victory => (0.075, 0.110, 0.105),
            FestivalKind::Mourning => (0.020, 0.090, 0.050),
        };
        tribe.approval =
            (tribe.approval + approval_gain * scale * 0.35).clamp(0.05, 0.99);
        self.cohesion = (self.cohesion + cohesion_gain * scale * 0.35).min(1.0);
        self.morale_bonus = (self.cohesion - 0.5) * 0.4;
        let food_cost = match kind {
            FestivalKind::Harvest => (members.len() as f32 * 0.06).min(tribe.food_stock * 0.10),
            _ => (members.len() as f32 * 0.025).min(tribe.food_stock * 0.06),
        };
        if food_cost > 0.0 && tribe.food_stock > 2.0 {
            tribe.food_stock -= food_cost;
        }
        for &m in &members {
            beings.morale[m] = (beings.morale[m] + morale_gain * scale).min(1.0);
            beings.affection[m] = (beings.affection[m] + morale_gain * scale * 0.6).min(1.0);
            beings.civic_trust[m] =
                (beings.civic_trust[m] + morale_gain * scale * 0.35).min(1.0);
            beings.social_need[m] = (beings.social_need[m] - 0.10 * scale).max(0.0);
        }
        if let Some(b) = self.beliefs.iter_mut().find(|b| b.kind == belief) {
            b.strength = (b.strength + 0.05 * scale).min(1.0);
        }

        let (form, subject) = match kind {
            FestivalKind::Harvest => (ArtForm::Song, ArtSubject::Harvest),
            FestivalKind::Solstice => (ArtForm::Song, ArtSubject::SkySun),
            FestivalKind::Victory => (ArtForm::Epic, ArtSubject::Victory),
            FestivalKind::Mourning => (ArtForm::Epic, ArtSubject::Mourning),
        };
        let title = format!("{} of {}", form.name(), kind.name());
        let art_description = description.clone();
        if self
            .add_artwork(
                form,
                subject,
                title,
                art_description,
                year,
                0.45 + scale * 0.25,
                Some(belief),
            )
            .is_some()
        {
            events.push(CultureEvent {
                tribe_id: self.tribe_id,
                day: now_day,
                year,
                kind: CultureEventKind::ArtCreated,
                belief: Some(belief),
                festival: Some(kind),
                message: format!(
                    "🎨 {} composed a {} about {}",
                    tribe.name,
                    form.name().to_lowercase(),
                    description
                ),
            });
        }

        if self.festivals.len() >= MAX_FESTIVALS {
            self.festivals.remove(0);
        }
        self.festivals.push(FestivalRecord {
            kind,
            year,
            day: now_day,
            belief,
            attendance: members.len() as u32,
            description: description.clone(),
        });
        self.festivals_held = self.festivals_held.saturating_add(1);
        self.last_festival_day = now_day;
        if kind == FestivalKind::Harvest {
            self.last_harvest_day = now_day;
        }
        events.push(CultureEvent {
            tribe_id: self.tribe_id,
            day: now_day,
            year,
            kind: CultureEventKind::Festival,
            belief: Some(belief),
            festival: Some(kind),
            message: format!("{} {}", kind.icon(), description),
        });
    }

    fn maybe_hold_calendar_festival(
        &mut self,
        tribe: &mut Tribe,
        beings: &mut BeingsWorld,
        year: f64,
        now_day: f64,
        harvest: f32,
        at_war: bool,
        pop_drop: usize,
        events: &mut Vec<CultureEvent>,
    ) {
        // The calendar is real: the solstice is the half-year boundary, not a
        // random event. Harvest follows actual gathered food. Victory and
        // mourning follow the end of a war or a real loss of members.
        let solstice = crossed_cycle(self.last_calendar_day, now_day, HALF_YEAR);
        let was_at_war = self.war_active;
        let war_ended = was_at_war && !at_war && now_day - self.war_start_day >= 6.0;
        let leader_changed = self.last_leader_id.is_some()
            && tribe.leader_id.is_some()
            && self.last_leader_id != tribe.leader_id;
        let real_loss = pop_drop >= (tribe.member_count / 28).max(2);
        let mourning = real_loss || leader_changed;
        let harvest_threshold = (tribe.member_count as f32 * 0.012).max(0.8);
        let harvest_ready = harvest >= harvest_threshold
            && now_day - self.last_harvest_day > 180.0
            && self.last_calendar_day > 0.0;

        if mourning {
            if let Some(b) = self.belief(BeliefKind::Ancestors) {
                let s = b.strength;
                let _ = s;
            } else {
                self.adopt_belief(
                    BeliefKind::Ancestors,
                    (0.35 + pop_drop as f32 * 0.08).min(0.8),
                    year,
                    now_day,
                    BeliefOrigin::Loss,
                );
            }
            let lost = if pop_drop > 0 {
                pop_drop
            } else {
                1
            };
            self.hold_festival(
                FestivalKind::Mourning,
                BeliefKind::Ancestors,
                tribe,
                beings,
                year,
                now_day,
                format!(
                    "{} mourns {} lost this season and remembers the ancestors",
                    tribe.name, lost
                ),
                events,
            );
        } else if war_ended {
            let victory = tribe.approval >= 0.42;
            let belief = self.strongest_belief().unwrap_or(BeliefKind::SkySun);
            if victory {
                self.hold_festival(
                    FestivalKind::Victory,
                    belief,
                    tribe,
                    beings,
                    year,
                    now_day,
                    format!("{} celebrates the end of war and the return of its people", tribe.name),
                    events,
                );
            } else {
                self.hold_festival(
                    FestivalKind::Mourning,
                    BeliefKind::Ancestors,
                    tribe,
                    beings,
                    year,
                    now_day,
                    format!("{} honours those who did not return from war", tribe.name),
                    events,
                );
            }
        } else if solstice {
            let belief = if self.belief(BeliefKind::SkySun).is_some() {
                BeliefKind::SkySun
            } else {
                self.strongest_belief().unwrap_or(BeliefKind::SkySun)
            };
            self.hold_festival(
                FestivalKind::Solstice,
                belief,
                tribe,
                beings,
                year,
                now_day,
                format!("{} marks the solstice", tribe.name),
                events,
            );
        } else if harvest_ready {
            let belief = if self.belief(BeliefKind::Harvest).is_some() {
                BeliefKind::Harvest
            } else {
                self.strongest_belief().unwrap_or(BeliefKind::Harvest)
            };
            self.hold_festival(
                FestivalKind::Harvest,
                belief,
                tribe,
                beings,
                year,
                now_day,
                format!(
                    "{} brings in the harvest ({:.0} gathered) and gives thanks",
                    tribe.name, harvest
                ),
                events,
            );
        }
    }

    fn update_cohesion(
        &mut self,
        tribe: &mut Tribe,
        beings: &mut BeingsWorld,
        now_day: f64,
        at_war: bool,
        pop_drop: usize,
        dt_days: f32,
    ) {
        let belief_mass: f32 = self.beliefs.iter().map(|b| b.strength).sum::<f32>()
            / MAX_BELIEFS as f32;
        let site_mass = self.active_sites() as f32 / MAX_SITES as f32;
        let priest_mass = self
            .priests
            .iter()
            .map(|p| p.devotion)
            .fold(0.0_f32, f32::max);
        let recent_festival = if now_day - self.last_festival_day < 100.0 {
            0.08
        } else {
            0.0
        };
        let loss = pop_drop as f32 / tribe.member_count.max(1) as f32;
        let stress = loss * 1.6
            + if at_war { 0.12 } else { 0.0 }
            + if tribe.food_stock < tribe.member_count.max(1) as f32 * 0.4 {
                0.10
            } else {
                0.0
            };
        let target = (0.30 + belief_mass * 0.36 + site_mass * 0.14 + priest_mass * 0.10
            + recent_festival
            - stress)
            .clamp(0.0, 1.0);
        let rate = (dt_days.max(0.0) * 0.035).min(1.0);
        self.cohesion = (self.cohesion + (target - self.cohesion) * rate).clamp(0.0, 1.0);
        self.morale_bonus = (self.cohesion - 0.5) * 0.4;
        tribe.approval =
            (tribe.approval + (self.cohesion - 0.5) * 0.010 * dt_days.max(0.0))
                .clamp(0.05, 0.99);
        for i in 0..beings.len() {
            if beings.tribe_id[i] != Some(self.tribe_id) {
                continue;
            }
            let drift = (self.cohesion - 0.45) * 0.008 * dt_days.max(0.0);
            beings.morale[i] = (beings.morale[i] + drift).clamp(0.0, 1.0);
        }
    }

    /// One tribe's cultural tick. Public so integration tests can drive the
    /// same code path without simulating a whole world.
    #[allow(clippy::too_many_arguments)]
    pub fn step_tribe(
        &mut self,
        planet: &mut Planet,
        tribe: &mut Tribe,
        beings: &mut BeingsWorld,
        relations: &[TribeRelation],
        harvest: f32,
        dt_days: f32,
        year: f64,
        next_site_id: &mut u32,
        events: &mut Vec<CultureEvent>,
    ) {
        if dt_days <= 0.0 {
            return;
        }
        let now_day = year * DAYS_PER_YEAR;
        if self.last_calendar_day <= 0.0 {
            self.last_calendar_day = now_day;
        }
        let at_war = relations
            .iter()
            .any(|r| r.at_war && (r.a == tribe.id || r.b == tribe.id));
        if at_war && !self.war_active {
            self.war_start_day = now_day;
        }
        let pop_drop = if self.last_member_count == 0 {
            0
        } else {
            self.last_member_count.saturating_sub(tribe.member_count)
        };

        let mut pressures = BeliefPressures::from_land(planet, tribe.center_x, tribe.center_y);
        pressures.harvest = ((harvest / (tribe.member_count.max(1) as f32 * 0.02)).clamp(0.0, 1.0)
            * 0.9)
            .min(1.0);
        pressures.ancestors =
            (pop_drop as f32 / tribe.member_count.max(1) as f32 * 2.6).clamp(0.0, 1.0);
        if at_war {
            pressures.sun = (pressures.sun + 0.08).min(1.0);
        }
        self.observe_pressures(&pressures, year, now_day, dt_days, events);

        self.update_priest(tribe, beings, year, now_day, events);
        self.update_sites(planet, tribe, year, now_day, dt_days, next_site_id, events);
        self.perform_rites(tribe, beings, year, now_day, events);
        self.maybe_hold_calendar_festival(
            tribe,
            beings,
            year,
            now_day,
            harvest,
            at_war,
            pop_drop,
            events,
        );
        self.update_cohesion(tribe, beings, now_day, at_war, pop_drop, dt_days);

        self.last_member_count = tribe.member_count;
        self.last_leader_id = tribe.leader_id;
        self.war_active = at_war;
        self.last_calendar_day = now_day;
    }
}

fn crossed_cycle(last: f64, now: f64, period: f64) -> bool {
    if period <= 0.0 || now <= last {
        return false;
    }
    (now / period).floor() > (last / period).floor()
}

fn find_sacred_rect(
    planet: &Planet,
    cx: f32,
    cy: f32,
    kind: SacredSiteKind,
) -> Option<TileRect> {
    let base = TileRect::from_center_size(cx, cy, kind.footprint());
    if planet.rect_is_buildable(base) && !planet.road_within_rect(base, 1) {
        return Some(base);
    }
    for radius in 1i32..=14 {
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx.abs() != radius && dy.abs() != radius {
                    continue;
                }
                let rect = TileRect::new(base.x + dx * 2, base.y + dy * 2, base.w, base.h);
                if rect.y < 1 || rect.bottom() >= crate::sim::planet::GRID_H as i32 - 1 {
                    continue;
                }
                if planet.rect_is_buildable(rect) && !planet.road_within_rect(rect, 1) {
                    return Some(rect);
                }
            }
        }
    }
    None
}

pub struct CultureSystem {
    pub tribes: Vec<TribeCulture>,
    pub chronicle: VecDeque<String>,
    pub total_beliefs_founded: u64,
    pub total_conversions: u64,
    pub total_festivals: u64,
    pub next_site_id: u32,
}

impl CultureSystem {
    pub fn new(_seed: u64) -> Self {
        Self {
            tribes: Vec::new(),
            chronicle: VecDeque::with_capacity(MAX_CHRONICLE),
            total_beliefs_founded: 0,
            total_conversions: 0,
            total_festivals: 0,
            next_site_id: 1,
        }
    }

    pub fn new_site_id(&self) -> u32 {
        self.next_site_id
    }

    pub fn culture(&self, tribe_id: u32) -> Option<&TribeCulture> {
        self.tribes.iter().find(|c| c.tribe_id == tribe_id)
    }

    pub fn culture_mut(&mut self, tribe_id: u32) -> Option<&mut TribeCulture> {
        self.tribes.iter_mut().find(|c| c.tribe_id == tribe_id)
    }

    pub fn cohesion(&self, tribe_id: u32) -> f32 {
        self.culture(tribe_id)
            .map(|c| c.cohesion)
            .unwrap_or(0.45)
    }

    pub fn morale_bonus(&self, tribe_id: u32) -> f32 {
        self.culture(tribe_id)
            .map(|c| c.morale_bonus)
            .unwrap_or(0.0)
    }

    pub fn sites(&self) -> impl Iterator<Item = &SacredSite> {
        self.tribes.iter().flat_map(|c| c.sites.iter())
    }

    fn ensure_culture(&mut self, tribe_id: u32, member_count: usize) -> usize {
        if let Some(i) = self.tribes.iter().position(|c| c.tribe_id == tribe_id) {
            return i;
        }
        if self.tribes.len() >= MAX_CULTURE_TRIBES {
            // Deterministic replacement: forget the culture with the least
            // cohesion when a pathological world exceeds the cap.
            if let Some((idx, _)) = self
                .tribes
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.cohesion.total_cmp(&b.1.cohesion))
            {
                self.tribes.remove(idx);
            }
        }
        let mut c = TribeCulture::new(tribe_id);
        c.last_member_count = member_count;
        self.tribes.push(c);
        self.tribes.len() - 1
    }

    fn push_chronicle(&mut self, day: f64, message: &str) {
        if self.chronicle.len() >= MAX_CHRONICLE {
            self.chronicle.pop_front();
        }
        self.chronicle.push_back(format!("[Day {:.0}] {}", day, message));
    }

    /// Remove cultures for tribes that no longer exist and release their site
    /// reservations. Returns how many were removed.
    fn retain_live(&mut self, live: &[u32], planet: &mut Planet) -> usize {
        let mut removed = 0;
        let mut kept = Vec::with_capacity(self.tribes.len());
        for culture in self.tribes.drain(..) {
            if live.contains(&culture.tribe_id) {
                kept.push(culture);
            } else {
                for site in &culture.sites {
                    planet.clear_footprint_for(site.rect, site.occupancy_id());
                }
                removed += 1;
            }
        }
        self.tribes = kept;
        removed
    }

    /// Main integration point called from `CivilizationSystem::step`.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        planet: &mut Planet,
        tribes: &mut [Tribe],
        beings: &mut BeingsWorld,
        relations: &[TribeRelation],
        harvests: &[(u32, f32)],
        dt_days: f32,
        year: f64,
    ) -> Vec<CultureEvent> {
        let mut events = Vec::new();
        if dt_days <= 0.0 || tribes.is_empty() {
            return events;
        }
        let live: Vec<u32> = tribes.iter().map(|t| t.id).collect();
        self.retain_live(&live, planet);

        for tribe in tribes.iter_mut() {
            let harvest = harvests
                .iter()
                .find(|(id, _)| *id == tribe.id)
                .map(|(_, h)| *h)
                .unwrap_or(0.0);
            let ci = self.ensure_culture(tribe.id, tribe.member_count);
            let culture = &mut self.tribes[ci];
            let mut local_events = Vec::new();
            culture.step_tribe(
                planet,
                tribe,
                beings,
                relations,
                harvest,
                dt_days,
                year,
                &mut self.next_site_id,
                &mut local_events,
            );
            for event in &local_events {
                match event.kind {
                    CultureEventKind::BeliefFounded => {
                        self.total_beliefs_founded = self.total_beliefs_founded.saturating_add(1);
                    }
                    CultureEventKind::BeliefAdopted => {
                        self.total_conversions = self.total_conversions.saturating_add(1);
                    }
                    CultureEventKind::Festival => {
                        self.total_festivals = self.total_festivals.saturating_add(1);
                    }
                    _ => {}
                }
                let rewritten = rewrite_with_tribe_name(event, &tribe.name);
                self.push_chronicle(rewritten.day, &rewritten.message);
                events.push(rewritten);
            }
        }

        self.diffuse(relations, tribes, year, dt_days, &mut events);
        events
    }

    fn diffuse(
        &mut self,
        relations: &[TribeRelation],
        tribes: &[Tribe],
        year: f64,
        dt_days: f32,
        events: &mut Vec<CultureEvent>,
    ) {
        let now_day = year * DAYS_PER_YEAR;
        for i in 0..tribes.len() {
            for j in (i + 1)..tribes.len() {
                let a = tribes[i].id;
                let b = tribes[j].id;
                let relation = relations
                    .iter()
                    .find(|r| (r.a == a && r.b == b) || (r.a == b && r.b == a))
                    .copied()
                    .unwrap_or_else(|| TribeRelation::new(a, b));
                if relation.at_war {
                    continue;
                }
                let comprehension = tribes[i].language.comprehension(&tribes[j].language);
                let pressure = social::cultural_pressure(
                    comprehension,
                    relation.trust,
                    relation.trade_pact,
                    relation.at_war,
                );
                if pressure < 0.12 {
                    continue;
                }
                // Contact is symmetric but not equal: the tribe with more
                // established beliefs exports more readily.
                let a_mass: f32 = self
                    .culture(a)
                    .map(|c| c.beliefs.iter().map(|b| b.strength).sum())
                    .unwrap_or(0.0);
                let b_mass: f32 = self
                    .culture(b)
                    .map(|c| c.beliefs.iter().map(|b| b.strength).sum())
                    .unwrap_or(0.0);
                let rate = (pressure * dt_days.max(0.0) * 0.015).clamp(0.0, 0.5);
                let (source, target) = if a_mass >= b_mass { (a, b) } else { (b, a) };
                if let Some(event) = self.diffuse_pair(source, target, rate, now_day, year) {
                    self.total_conversions = self.total_conversions.saturating_add(1);
                    self.push_chronicle(event.day, &event.message);
                    events.push(event);
                }
                let (source, target) = (target, source);
                let rate_reverse = if a_mass >= b_mass { rate * 0.55 } else { rate };
                if rate_reverse > 0.0 {
                    if let Some(event) =
                        self.diffuse_pair(source, target, rate_reverse, now_day, year)
                    {
                        self.total_conversions = self.total_conversions.saturating_add(1);
                        self.push_chronicle(event.day, &event.message);
                        events.push(event);
                    }
                }
            }
        }
    }

    /// Transfer the strongest missing belief from `source` to `target`.
    /// Public(crate) so the diffusion test can drive the same rule without a
    /// full planet.
    pub(crate) fn diffuse_pair(
        &mut self,
        source: u32,
        target: u32,
        pressure: f32,
        now_day: f64,
        year: f64,
    ) -> Option<CultureEvent> {
        if pressure <= 0.0 || source == target {
            return None;
        }
        let si = self.tribes.iter().position(|c| c.tribe_id == source)?;
        let ti = self.tribes.iter().position(|c| c.tribe_id == target)?;
        if si == ti {
            return None;
        }
        let source_beliefs: Vec<(BeliefKind, f32)> = self.tribes[si]
            .beliefs
            .iter()
            .map(|b| (b.kind, b.strength))
            .collect();
        if source_beliefs.is_empty() {
            return None;
        }
        let target_kinds: Vec<BeliefKind> =
            self.tribes[ti].beliefs.iter().map(|b| b.kind).collect();
        let chosen = source_beliefs
            .iter()
            .filter(|(kind, _)| !target_kinds.contains(kind))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .copied();
        let Some((kind, source_strength)) = chosen else {
            // No new belief to adopt: strengthen a shared one slightly.
            if let Some((kind, _)) = source_beliefs
                .iter()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .copied()
            {
                if let Some(b) = self.tribes[ti].beliefs.iter_mut().find(|b| b.kind == kind) {
                    b.strength = (b.strength + pressure * 0.20).min(1.0);
                }
            }
            return None;
        };
        let adopted_strength = (source_strength * (0.35 + pressure * 0.55)).clamp(0.10, 0.75);
        let target_culture = &mut self.tribes[ti];
        if !target_culture.adopt_belief(
            kind,
            adopted_strength,
            year,
            now_day,
            BeliefOrigin::Contact,
        ) {
            return None;
        }
        target_culture.conversions = target_culture.conversions.saturating_add(1);
        Some(CultureEvent {
            tribe_id: target,
            day: now_day,
            year,
            kind: CultureEventKind::BeliefAdopted,
            belief: Some(kind),
            festival: None,
            message: format!(
                "Tribe #{} adopted the cult of {} from Tribe #{} through contact",
                target,
                kind.name(),
                source
            ),
        })
    }
}

fn rewrite_with_tribe_name(event: &CultureEvent, tribe_name: &str) -> CultureEvent {
    let mut out = event.clone();
    if out.message.contains("Tribe #") {
        // Placeholder messages are rare (belief founding and diffusion); the
        // caller has the real name and replaces the whole phrase.
        let placeholder = format!("Tribe #{}", out.tribe_id);
        out.message = out.message.replace(&placeholder, tribe_name);
    }
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn culture(id: u32) -> TribeCulture {
        TribeCulture::new(id)
    }

    #[test]
    fn beliefs_emerge_from_real_conditions_and_create_rites() {
        let mut c = culture(7);
        let p = BeliefPressures {
            harvest: 0.82,
            sea: 0.55,
            ..BeliefPressures::default()
        };
        c.observe_pressures(&p, 2.0, 500.0, 1.0, &mut Vec::new());
        assert!(c.belief(BeliefKind::Harvest).is_some(), "harvest cult");
        assert!(c.belief(BeliefKind::Sea).is_some(), "sea cult");
        assert_eq!(c.rites.len(), c.beliefs.len(), "every belief has a rite");
        assert!(c.beliefs.iter().all(|b| b.strength > 0.0));
    }

    #[test]
    fn beliefs_decay_when_conditions_disappear() {
        let mut c = culture(7);
        let strong = BeliefPressures {
            sun: 0.9,
            ..BeliefPressures::default()
        };
        c.observe_pressures(&strong, 1.0, 100.0, 1.0, &mut Vec::new());
        let before = c.belief(BeliefKind::SkySun).unwrap().strength;
        for i in 0..2_000 {
            c.observe_pressures(
                &BeliefPressures::default(),
                2.0,
                100.0 + i as f64,
                10.0,
                &mut Vec::new(),
            );
        }
        let after = c.belief(BeliefKind::SkySun).unwrap().strength;
        assert!(after < before, "cult must fade without pressure");
    }

    #[test]
    fn festivals_follow_the_calendar_and_raise_morale() {
        let mut c = culture(7);
        c.last_calendar_day = HALF_YEAR - 1.0;
        let mut tribe = test_tribe();
        let mut beings = test_beings(&tribe);
        let mut events = Vec::new();
        c.step_tribe(
            &mut test_planet(),
            &mut tribe,
            &mut beings,
            &[],
            0.0,
            1.0,
            1.0,
            &mut 1,
            &mut events,
        );
        assert!(
            events.iter().any(|e| e.kind == CultureEventKind::Festival),
            "solstice must be observed: {events:?}"
        );
        assert_eq!(c.festivals.len(), 1);
        assert_eq!(c.festivals[0].kind, FestivalKind::Solstice);
        assert!(beings.morale.iter().any(|m| *m > 0.55));
    }

    #[test]
    fn art_is_tied_to_real_events() {
        let mut c = culture(7);
        c.beliefs.push(Belief {
            kind: BeliefKind::Harvest,
            strength: 0.8,
            founded_year: 1.0,
            origin: BeliefOrigin::Harvest,
            observances: 0,
        });
        c.ensure_rite(BeliefKind::Harvest, 100.0);
        let mut tribe = test_tribe();
        let mut beings = test_beings(&tribe);
        let mut events = Vec::new();
        c.hold_festival(
            FestivalKind::Victory,
            BeliefKind::Harvest,
            &mut tribe,
            &mut beings,
            9.5,
            900.0,
            "Auria celebrates the end of the war with Kaelia".to_string(),
            &mut events,
        );
        assert_eq!(c.artworks.len(), 1);
        let art = &c.artworks[0];
        assert_eq!(art.subject, ArtSubject::Victory);
        assert!(art.description.contains("Auria"));
        assert!(art.description.contains("Kaelia"));
        assert_eq!(art.year, 9.5);
    }

    #[test]
    fn contact_diffuses_beliefs_between_tribes() {
        let mut system = CultureSystem::new(1);
        let mut source = culture(1);
        source.adopt_belief(BeliefKind::Sea, 0.9, 1.0, 100.0, BeliefOrigin::Land);
        let target = culture(2);
        system.tribes.push(source);
        system.tribes.push(target);
        let event = system
            .diffuse_pair(1, 2, 0.7, 130.0, 1.2)
            .expect("contact should carry a belief");
        assert_eq!(event.kind, CultureEventKind::BeliefAdopted);
        let adopted = system.culture(2).unwrap();
        assert!(adopted.belief(BeliefKind::Sea).is_some());
        assert!(adopted.rites.iter().any(|r| r.belief == BeliefKind::Sea));
    }

    #[test]
    fn collections_are_bounded() {
        let mut c = culture(7);
        for (i, kind) in BeliefKind::ALL.iter().enumerate() {
            for _ in 0..40 {
                c.adopt_belief(*kind, 0.95, 1.0, i as f64 * 50.0, BeliefOrigin::Tradition);
            }
            let _ = c.add_artwork(
                ArtForm::Epic,
                ArtSubject::Foundation,
                format!("work {i}"),
                "description".to_string(),
                1.0,
                0.5 + i as f32 * 0.05,
                Some(*kind),
            );
        }
        let mut tribe = test_tribe();
        let mut beings = test_beings(&tribe);
        for i in 0..30 {
            c.hold_festival(
                FestivalKind::Harvest,
                BeliefKind::Harvest,
                &mut tribe,
                &mut beings,
                1.0,
                i as f64,
                "festival".to_string(),
                &mut Vec::new(),
            );
        }
        assert!(c.beliefs.len() <= MAX_BELIEFS);
        assert!(c.rites.len() <= MAX_RITES);
        assert!(c.artworks.len() <= MAX_ARTWORKS);
        assert!(c.festivals.len() <= MAX_FESTIVALS);
        assert!(c.sites.len() <= MAX_SITES);
    }

    fn test_planet() -> Planet {
        Planet::generate(0xCAFE)
    }

    fn test_tribe() -> Tribe {
        use crate::sim::civilization::{
            Building, BuildingKind, CultureStyle, GovType, Orientation, TribePolicy,
        };
        use crate::sim::social::{TribeLanguage, NUM_TERMS};
        use crate::sim::tech::{TechEra, TechState};
        Tribe {
            id: 7,
            name: "Auria".to_string(),
            culture: CultureStyle::Timberland,
            color: [10, 20, 30],
            center_x: 100.0,
            center_y: 200.0,
            territory_radius: 40.0,
            founded_year: 1.0,
            member_count: 12,
            gov_type: GovType::TribalCouncil,
            policy: TribePolicy::FocusFoodAndFarms,
            leader_id: Some(1),
            approval: 0.5,
            tax_rate: 0.4,
            election_timer_days: 20.0,
            last_election: None,
            food_stock: 60.0,
            wood_stock: 10.0,
            ore_stock: 5.0,
            goods_stock: 4.0,
            materials: 200.0,
            known_discoveries: 3,
            archived_discoveries: 1,
            tech: TechState::new(),
            era: TechEra::Agriculture,
            tools_crafted: 2,
            buildings: vec![Building::completed(
                70,
                BuildingKind::Hearth,
                TileRect::new(100, 200, 1, 1),
                Orientation::South,
            )],
            farms: 2,
            clinics: 0,
            schools: 1,
            workshops: 0,
            labs: 0,
            markets: 0,
            has_launchpad: false,
            language: TribeLanguage {
                words: [1; NUM_TERMS],
                changes: 0,
                speakers: 12,
                understood: 12,
            },
        }
    }

    fn test_beings(tribe: &Tribe) -> BeingsWorld {
        let planet = test_planet();
        let mut b = BeingsWorld::new(0xBEEF, &planet, 8);
        for i in 0..b.len() {
            b.tribe_id[i] = Some(tribe.id);
            b.x[i] = tribe.center_x;
            b.y[i] = tribe.center_y;
            b.age_days[i] = 20.0 * 365.25;
            b.morale[i] = 0.55;
        }
        b
    }
}
