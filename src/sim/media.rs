//! Communication, mass media and the social dynamics they create.
//!
//! Media is not a global switch. Every settlement owns a small, physical
//! communication stack (press, radio, telephone, television, network node).
//! A story is created in one settlement and then propagates along the
//! settlement network with a per-medium range, speed, trust and censorship
//! filter. There are no world-wide opinion changes.
//!
//! The simulation deliberately keeps this layer cheap: at most
//! [`MAX_SETTLEMENTS`] settlements, [`MAX_STORIES`] live stories and one
//! coverage entry per settlement per story. The total work per tick is
//! therefore bounded by `MAX_STORIES * MAX_SETTLEMENTS^2`.

use crate::sim::brain::Discovery;
use crate::sim::civilization::{GovType, TechEra, Tribe, TribePolicy};
use crate::sim::social::TribeRelation;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::VecDeque;

pub const NUM_MEDIA: usize = 5;
pub const MAX_SETTLEMENTS: usize = 24;
pub const MAX_STORIES: usize = 48;
pub const MAX_MEDIA_LEVEL: u8 = 3;
const STORY_LIFETIME_DAYS: f64 = 120.0;
const AUTO_BUILD_INTERVAL_DAYS: f64 = 12.0;

/// A communication technology. Infrastructure is owned by a settlement and
/// gated by real discoveries plus the settlement's schools/workshops/markets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Medium {
    Print = 0,
    Radio = 1,
    Telephone = 2,
    Television = 3,
    Internet = 4,
}

impl Medium {
    pub const ALL: [Medium; NUM_MEDIA] = [
        Medium::Print,
        Medium::Radio,
        Medium::Telephone,
        Medium::Television,
        Medium::Internet,
    ];

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Medium::Print => "Printing press",
            Medium::Radio => "Radio",
            Medium::Telephone => "Telephone",
            Medium::Television => "Television",
            Medium::Internet => "Internet & social media",
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            Medium::Print => "press",
            Medium::Radio => "radio",
            Medium::Telephone => "phone",
            Medium::Television => "TV",
            Medium::Internet => "net",
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            Medium::Print => "📰",
            Medium::Radio => "📻",
            Medium::Telephone => "☎",
            Medium::Television => "📺",
            Medium::Internet => "🌐",
        }
    }

    /// Discovery bits that must all be present before this infrastructure can
    /// be built. These follow the existing technology tree rather than a
    /// separate media-only progression.
    pub fn tech_mask(self) -> u16 {
        let elec = Discovery::Electricity as u16;
        let eng = Discovery::Engineering as u16;
        match self {
            Medium::Print => Discovery::Writing as u16,
            Medium::Radio => elec,
            Medium::Telephone => elec | eng,
            Medium::Television => elec | eng,
            Medium::Internet => elec | Discovery::Computing as u16,
        }
    }

    /// Physical civic infrastructure required in addition to the discovery.
    pub fn required_building(self) -> &'static str {
        match self {
            Medium::Print => "Academy",
            Medium::Radio => "Workshop",
            Medium::Telephone => "Market",
            Medium::Television => "Lab",
            Medium::Internet => "Lab + Market",
        }
    }

    pub fn min_population(self) -> usize {
        match self {
            Medium::Print => 18,
            Medium::Radio => 28,
            Medium::Telephone => 24,
            Medium::Television => 36,
            Medium::Internet => 48,
        }
    }

    pub fn build_cost(self) -> f32 {
        match self {
            Medium::Print => 8.0,
            Medium::Radio => 16.0,
            Medium::Telephone => 12.0,
            Medium::Television => 22.0,
            Medium::Internet => 30.0,
        }
    }

    /// Broadcast media need a receiver. Print is physical (newspapers can be
    /// carried), but the reader must at least be literate.
    pub fn needs_receiver(self) -> bool {
        matches!(
            self,
            Medium::Radio | Medium::Telephone | Medium::Television | Medium::Internet
        )
    }

    /// Effective one-hop range in world tiles. Telephone and internet are
    /// point-to-point networks and have no geographic range limit.
    pub fn range(self, level: u8) -> Option<f32> {
        let l = level.max(1) as f32;
        match self {
            Medium::Print => Some(70.0 + 55.0 * l),
            Medium::Radio => Some(210.0 + 85.0 * l),
            Medium::Television => Some(240.0 + 100.0 * l),
            Medium::Telephone | Medium::Internet => None,
        }
    }

    /// Awareness growth per day at full signal. Print is slow, broadcast is
    /// fast, and networked media are fastest but least trusted.
    fn base_rate(self) -> f32 {
        match self {
            Medium::Print => 0.30,
            Medium::Radio => 1.15,
            Medium::Telephone => 0.45,
            Medium::Television => 1.00,
            Medium::Internet => 1.85,
        }
    }

    /// Used to choose a settlement's headline medium for rendering/UI.
    fn prominence(self) -> u8 {
        match self {
            Medium::Print => 1,
            Medium::Radio => 2,
            Medium::Television => 3,
            Medium::Telephone => 1,
            Medium::Internet => 4,
        }
    }
}

/// The tone and credibility envelope of a story. Individual stories can
/// override these defaults, but the kind decides how censorship, unrest and
/// celebrity affection react.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoryKind {
    Achievement,
    Culture,
    Scandal,
    Propaganda,
    Rumor,
    War,
    Disaster,
    Protest,
    Revolution,
}

impl StoryKind {
    pub fn name(self) -> &'static str {
        match self {
            StoryKind::Achievement => "achievement",
            StoryKind::Culture => "culture",
            StoryKind::Scandal => "scandal",
            StoryKind::Propaganda => "propaganda",
            StoryKind::Rumor => "rumor",
            StoryKind::War => "war",
            StoryKind::Disaster => "disaster",
            StoryKind::Protest => "protest",
            StoryKind::Revolution => "revolution",
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            StoryKind::Achievement => "🏛",
            StoryKind::Culture => "🎭",
            StoryKind::Scandal => "🗞",
            StoryKind::Propaganda => "📢",
            StoryKind::Rumor => "🌫",
            StoryKind::War => "⚔",
            StoryKind::Disaster => "🌪",
            StoryKind::Protest => "✊",
            StoryKind::Revolution => "🔥",
        }
    }

    pub fn defaults(self) -> (f32, f32, f32, f32) {
        // tone, credibility, salience, virality
        match self {
            StoryKind::Achievement => (0.55, 0.72, 0.80, 0.95),
            StoryKind::Culture => (0.45, 0.66, 0.70, 1.10),
            StoryKind::Scandal => (-0.78, 0.62, 1.20, 1.55),
            StoryKind::Propaganda => (0.52, 0.30, 0.90, 0.85),
            StoryKind::Rumor => (-0.52, 0.24, 1.05, 1.65),
            StoryKind::War => (-0.70, 0.74, 1.30, 1.20),
            StoryKind::Disaster => (-0.55, 0.78, 1.10, 1.30),
            StoryKind::Protest => (-0.48, 0.70, 1.15, 1.40),
            StoryKind::Revolution => (-0.20, 0.78, 1.50, 1.50),
        }
    }

    /// How much a receiving settlement's censorship fights this story.
    pub fn censor_sensitivity(self) -> f32 {
        match self {
            StoryKind::Scandal => 0.98,
            StoryKind::Protest => 0.90,
            StoryKind::Revolution => 0.85,
            StoryKind::Rumor => 0.76,
            StoryKind::War => 0.55,
            StoryKind::Disaster => 0.30,
            StoryKind::Achievement => 0.35,
            StoryKind::Culture => 0.22,
            // State propaganda is produced by the censor, not blocked by it.
            StoryKind::Propaganda => 0.04,
        }
    }

    /// Positive values increase unrest, negative values calm it.
    pub fn unrest_weight(self) -> f32 {
        match self {
            StoryKind::Achievement => -0.18,
            StoryKind::Culture => -0.20,
            StoryKind::Scandal => 0.58,
            StoryKind::Propaganda => -0.12,
            StoryKind::Rumor => 0.34,
            StoryKind::War => 0.46,
            StoryKind::Disaster => 0.52,
            StoryKind::Protest => 0.36,
            StoryKind::Revolution => 0.60,
        }
    }

    /// Effect on the affection people feel for the story's subject.
    pub fn celebrity_effect(self) -> f32 {
        match self {
            StoryKind::Achievement => 0.24,
            StoryKind::Culture => 0.20,
            StoryKind::Scandal => -0.34,
            StoryKind::Propaganda => 0.10,
            StoryKind::Rumor => -0.12,
            _ => 0.0,
        }
    }

    /// Base daily awareness decay. Rumors and scandals fade faster than
    /// achievements; official propaganda is buoyed by repetition.
    pub fn base_decay(self) -> f32 {
        match self {
            StoryKind::Achievement => 0.0015,
            StoryKind::Culture => 0.0018,
            StoryKind::Scandal => 0.0045,
            StoryKind::Propaganda => 0.0030,
            StoryKind::Rumor => 0.0160,
            StoryKind::War => 0.0022,
            StoryKind::Disaster => 0.0028,
            StoryKind::Protest => 0.0036,
            StoryKind::Revolution => 0.0024,
        }
    }

    /// War support is not the same as general mood: a state bulletin or a
    /// local war story can rally people even while approval falls.
    pub fn war_support_weight(self) -> f32 {
        match self {
            StoryKind::War => 0.22,
            StoryKind::Propaganda => 0.09,
            StoryKind::Achievement => 0.035,
            StoryKind::Disaster => 0.030,
            StoryKind::Scandal => -0.12,
            StoryKind::Rumor => -0.10,
            StoryKind::Protest => -0.07,
            StoryKind::Revolution => -0.14,
            StoryKind::Culture => 0.010,
        }
    }
}

/// Where a story came from. Source changes initial credibility, how fast the
/// story decays and whether a receiving settlement can expose it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorySource {
    /// Official state output, openly attributed.
    State,
    /// Openly attributed foreign publication.
    Foreign,
    /// Unattributed word of mouth.
    Rumor,
    /// A covert operation with a hidden sponsor.
    Covert,
}

impl StorySource {
    pub fn name(self) -> &'static str {
        match self {
            StorySource::State => "state",
            StorySource::Foreign => "foreign",
            StorySource::Rumor => "rumor",
            StorySource::Covert => "covert",
        }
    }

    pub fn credibility_multiplier(self) -> f32 {
        match self {
            StorySource::State => 1.0,
            StorySource::Foreign => 0.86,
            StorySource::Rumor => 0.66,
            StorySource::Covert => 0.72,
        }
    }

    pub fn decay_multiplier(self) -> f32 {
        match self {
            StorySource::State => 0.85,
            StorySource::Foreign => 1.0,
            StorySource::Rumor => 1.8,
            StorySource::Covert => 1.35,
        }
    }

    /// A hidden source can be exposed; official attributions cannot.
    pub fn hidden(self) -> bool {
        matches!(self, StorySource::Rumor | StorySource::Covert)
    }
}

/// A compact story publication request. Defaults come from the story kind;
/// callers may override any field.
#[derive(Clone, Debug)]
pub struct StorySpec {
    pub kind: StoryKind,
    pub title: String,
    pub subject_id: Option<u64>,
    pub source: StorySource,
    pub tone: f32,
    pub credibility: f32,
    pub salience: f32,
    pub virality: f32,
}

impl StorySpec {
    pub fn new(kind: StoryKind, title: impl Into<String>) -> Self {
        let (tone, credibility, salience, virality) = kind.defaults();
        Self {
            kind,
            title: title.into(),
            subject_id: None,
            source: StorySource::State,
            tone,
            credibility,
            salience,
            virality,
        }
    }

    pub fn with_source(mut self, source: StorySource) -> Self {
        self.source = source;
        self
    }

    /// Effective published credibility after the source penalty.
    pub fn effective_credibility(&self) -> f32 {
        (self.credibility * self.source.credibility_multiplier()).clamp(0.03, 1.0)
    }

    /// Effective daily decay after the source multiplier.
    pub fn effective_decay(&self) -> f32 {
        (self.kind.base_decay() * self.source.decay_multiplier()).clamp(0.0, 0.12)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Coverage {
    pub tribe_id: u32,
    pub awareness: f32,
    pub belief: f32,
    pub first_day: f64,
    pub via: Option<Medium>,
}

#[derive(Clone, Debug)]
pub struct Story {
    pub id: u32,
    pub origin_tribe: u32,
    pub kind: StoryKind,
    pub title: String,
    pub subject_id: Option<u64>,
    pub source: StorySource,
    pub tone: f32,
    pub credibility: f32,
    pub salience: f32,
    pub virality: f32,
    pub decay_per_day: f32,
    pub created_day: f64,
    pub origin_medium: Option<Medium>,
    pub coverage: Vec<Coverage>,
    pub blocked_transmissions: u32,
    pub peak_audience: f32,
    /// A hidden sponsor can be uncovered by a capable receiving settlement.
    pub exposed: bool,
    pub exposure_day: f64,
}

impl Story {
    /// Number of settlements where at least a tenth of the population has
    /// heard the story. This is the UI-facing "reach" number.
    pub fn aware_tribes(&self) -> usize {
        self.coverage.iter().filter(|c| c.awareness >= 0.10).count()
    }

    /// Population-weighted reach in 0..1. Awareness is not the same as belief.
    pub fn reach_weight(&self, settlements: &[SettlementMedia]) -> f32 {
        let mut total = 0.0f32;
        let mut heard = 0.0f32;
        for s in settlements {
            total += s.population.max(1) as f32;
            if let Some(c) = self.coverage.iter().find(|c| c.tribe_id == s.tribe_id) {
                heard += c.awareness * s.population.max(1) as f32;
            }
        }
        if total > 0.0 {
            (heard / total).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Per-settlement media, mood and political state. The vector is rebuilt from
/// the tribe list every tick, so it never holds stale settlements.
#[derive(Clone, Debug)]
pub struct SettlementMedia {
    pub tribe_id: u32,
    pub population: usize,
    pub x: f32,
    pub y: f32,
    pub era: TechEra,
    pub literate: bool,
    /// Infrastructure level for each [`Medium`], indexed by `Medium as usize`.
    pub levels: [u8; NUM_MEDIA],
    /// Trust in the local information system. This scales persuasion.
    pub trust: f32,
    /// Effective censorship pressure in 0..1. Derived from government, then
    /// slowly adjusted by unrest.
    pub censorship: f32,
    /// Aggregate public sentiment produced by stories, in -1..1.
    pub opinion: f32,
    /// Public unrest in 0..1. High unrest permits protests and revolutions.
    pub unrest: f32,
    /// Aggregate willingness to sustain a war, in 0..1. Conflict reads this.
    pub war_support: f32,
    /// Public morale in 0..1, built from approval, mood and war strain.
    pub morale: f32,
    /// Accumulated electoral pressure in -1..1. Negative values hurt the
    /// incumbent coalition at the next election; positive values help it.
    pub election_bias: f32,
    pub protest_days: f32,
    pub scandal_heat: f32,
    pub celebrity_id: Option<u64>,
    pub celebrity_affection: f32,
    pub dominant: Option<Medium>,
    pub active_stories: u32,
    pub last_build_day: f64,
    pub last_protest_day: f64,
    pub last_revolution_day: f64,
    /// Awareness received through each medium, for cheap city-level signals
    /// and future art/LOD decisions.
    pub exposure: [f32; NUM_MEDIA],
}

impl SettlementMedia {
    fn new(t: &Tribe) -> Self {
        let mut s = Self {
            tribe_id: t.id,
            population: t.member_count,
            x: t.center_x,
            y: t.center_y,
            era: t.era,
            literate: (t.known_discoveries & (Discovery::Writing as u16)) != 0,
            levels: [0; NUM_MEDIA],
            trust: 0.50,
            censorship: baseline_censorship(t.gov_type),
            opinion: 0.0,
            unrest: 0.0,
            war_support: 0.50,
            morale: 0.50,
            election_bias: 0.0,
            protest_days: 0.0,
            scandal_heat: 0.0,
            celebrity_id: t.leader_id,
            celebrity_affection: 0.50,
            dominant: None,
            active_stories: 0,
            last_build_day: f64::NEG_INFINITY,
            last_protest_day: f64::NEG_INFINITY,
            last_revolution_day: f64::NEG_INFINITY,
            exposure: [0.0; NUM_MEDIA],
        };
        s.dominant = s.best_medium();
        s
    }

    #[inline]
    pub fn level(&self, medium: Medium) -> u8 {
        self.levels[medium.index()]
    }

    #[inline]
    pub fn has(&self, medium: Medium) -> bool {
        self.level(medium) > 0
    }

    pub fn best_medium(&self) -> Option<Medium> {
        let mut best: Option<(u8, u8)> = None;
        for m in Medium::ALL {
            let level = self.level(m);
            if level == 0 {
                continue;
            }
            let score = level.saturating_mul(4) + m.prominence();
            if best.map(|(_, b)| score > b).unwrap_or(true) {
                best = Some((m as u8, score));
            }
        }
        best.map(|(m, _)| Medium::ALL[m as usize])
    }

    /// Cheap render signal: negative is discontent, positive is contentment.
    pub fn mood(&self) -> f32 {
        (0.7 * self.opinion + 0.3 * (0.5 - self.unrest)).clamp(-1.0, 1.0)
    }

    pub fn summary(&self) -> String {
        format!(
            "press {} radio {} phone {} TV {} net {}",
            self.level(Medium::Print),
            self.level(Medium::Radio),
            self.level(Medium::Telephone),
            self.level(Medium::Television),
            self.level(Medium::Internet)
        )
    }
}

/// Small copyable signal intended for renderer/UI use. No allocations and no
/// access to the story list are required.
#[derive(Clone, Copy, Debug)]
pub struct MoodSignal {
    pub tribe_id: u32,
    pub mood: f32,
    pub unrest: f32,
    pub opinion: f32,
    pub media_trust: f32,
    pub censorship: f32,
    pub war_support: f32,
    pub morale: f32,
    pub election_bias: f32,
    pub celebrity_id: Option<u64>,
    pub celebrity_affection: f32,
    pub dominant_medium: Option<Medium>,
    pub active_stories: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MediaStats {
    pub stories_created: u64,
    pub stories_retired: u64,
    pub transmissions: u64,
    pub censorship_blocks: u64,
    pub scandals: u64,
    pub propaganda: u64,
    pub rumors: u64,
    pub source_exposures: u64,
    pub protests: u64,
    pub revolutions: u64,
    pub celebrity_events: u64,
    pub total_exposure: f64,
}

#[derive(Clone, Copy, Debug)]
struct Transmission {
    story: u16,
    target: u16,
    delta: f32,
    via: u8,
    blocked: bool,
}

pub struct MediaSystem {
    pub settlements: Vec<SettlementMedia>,
    pub stories: Vec<Story>,
    pub event_log: VecDeque<String>,
    pub stats: MediaStats,
    /// Sandbox/test switch. Production worlds build media infrastructure as
    /// their material economy allows.
    pub auto_build: bool,
    next_story_id: u32,
    pub(crate) story_cooldown: f32,
    rng: StdRng,
    scratch: Vec<Transmission>,
    last_step_work: usize,
}

impl MediaSystem {
    pub fn new(seed: u64) -> Self {
        Self {
            settlements: Vec::with_capacity(MAX_SETTLEMENTS),
            stories: Vec::with_capacity(MAX_STORIES),
            event_log: VecDeque::with_capacity(60),
            stats: MediaStats::default(),
            auto_build: true,
            next_story_id: 1,
            story_cooldown: 24.0,
            rng: StdRng::seed_from_u64(seed ^ 0x4D45_4449_4121),
            scratch: Vec::with_capacity(MAX_STORIES * MAX_SETTLEMENTS * MAX_SETTLEMENTS),
            last_step_work: 0,
        }
    }

    /// Number of story/settlement route checks in the last tick. This is a
    /// cheap observability hook for the bounded-performance test and profiler.
    #[inline]
    pub fn last_step_work(&self) -> usize {
        self.last_step_work
    }

    /// Tech and physical-infrastructure gate for building a medium. No media
    /// can be constructed from a discovery alone.
    pub fn can_build(tribe: &Tribe, medium: Medium) -> bool {
        let d = tribe.known_discoveries;
        if (d & medium.tech_mask()) != medium.tech_mask() {
            return false;
        }
        if tribe.member_count < medium.min_population() {
            return false;
        }
        match medium {
            Medium::Print => tribe.schools > 0,
            Medium::Radio => tribe.workshops > 0,
            Medium::Telephone => tribe.markets > 0,
            Medium::Television => tribe.labs > 0,
            Medium::Internet => tribe.labs > 0 && tribe.markets > 0,
        }
    }

    /// Build one level of a settlement's communication infrastructure. This
    /// spends real materials from the tribe treasury.
    pub fn try_build(&mut self, tribe: &mut Tribe, medium: Medium, year: f64) -> bool {
        let mut sink = Vec::new();
        self.try_build_logged(tribe, medium, year, &mut sink)
    }

    fn try_build_logged(
        &mut self,
        tribe: &mut Tribe,
        medium: Medium,
        year: f64,
        logs: &mut Vec<String>,
    ) -> bool {
        if !Self::can_build(tribe, medium) {
            return false;
        }
        let idx = self.ensure_settlement(tribe);
        if self.settlements[idx].level(medium) >= MAX_MEDIA_LEVEL {
            return false;
        }
        if medium == Medium::Internet && !self.settlements[idx].has(Medium::Telephone) {
            return false;
        }
        let cost = medium.build_cost();
        if tribe.materials < cost {
            return false;
        }
        tribe.materials -= cost;
        self.settlements[idx].levels[medium.index()] += 1;
        self.settlements[idx].last_build_day = year * 365.25;
        self.settlements[idx].dominant = self.settlements[idx].best_medium();
        let level = self.settlements[idx].level(medium);
        let name = tribe.name.clone();
        self.emit(
            year,
            format!(
                "{} {} infrastructure completed in {} (level {})",
                medium.icon(),
                medium.name(),
                name,
                level
            ),
            logs,
        );
        true
    }

    /// Publish a story from one settlement. Returns the story id when the
    /// origin exists. Origin coverage is seeded here; every later effect must
    /// travel through the network in [`Self::step`].
    pub fn publish_story(&mut self, origin: &Tribe, spec: StorySpec, year: f64) -> Option<u32> {
        // Upsert only the origin. Never rebuild the whole network from one
        // tribe, or publishing would erase every other settlement's media.
        let origin_idx = self.sync_one_settlement(origin);

        if self.stories.len() >= MAX_STORIES {
            if let Some(idx) = self.lowest_value_story_index() {
                self.stories.remove(idx);
                self.stats.stories_retired += 1;
            }
        }

        let origin_medium = self.settlements[origin_idx].best_medium();
        let level = origin_medium
            .map(|m| self.settlements[origin_idx].level(m))
            .unwrap_or(0);
        let published_credibility = spec.effective_credibility();
        let published_decay = spec.effective_decay();
        let story = Story {
            id: self.next_story_id,
            origin_tribe: origin.id,
            kind: spec.kind,
            title: if spec.title.trim().is_empty() {
                format!("{} in {}", spec.kind.name(), origin.name)
            } else {
                spec.title
            },
            subject_id: spec.subject_id,
            source: spec.source,
            tone: spec.tone.clamp(-1.0, 1.0),
            credibility: published_credibility,
            salience: spec.salience.clamp(0.1, 2.0),
            virality: spec.virality.clamp(0.1, 2.5),
            decay_per_day: published_decay,
            created_day: year * 365.25,
            origin_medium,
            coverage: Vec::with_capacity(MAX_SETTLEMENTS),
            blocked_transmissions: 0,
            peak_audience: 0.0,
            exposed: false,
            exposure_day: 0.0,
        };
        // Local word of mouth is always real; infrastructure only makes it
        // faster and louder.
        let seed_awareness = if origin_medium.is_some() {
            (0.24 + 0.13 * level as f32).min(0.72)
        } else {
            0.22
        };
        let sid = story.id;
        self.stories.push(story);
        let sidx = self.stories.len() - 1;
        self.next_story_id = self.next_story_id.wrapping_add(1).max(1);
        self.stats.stories_created += 1;
        match spec.kind {
            StoryKind::Scandal => self.stats.scandals += 1,
            StoryKind::Propaganda => self.stats.propaganda += 1,
            StoryKind::Rumor => self.stats.rumors += 1,
            _ => {}
        }
        // Seed effects at the origin only. Everything beyond this point is
        // transported by the network.
        self.apply_story_delta(sidx, origin_idx, seed_awareness, origin_medium, year);
        let audience = self.story_audience_index(sidx);
        self.stories[sidx].peak_audience = audience;
        let title = self.stories[sidx].title.clone();
        let kind = self.stories[sidx].kind;
        let medium = self.stories[sidx]
            .origin_medium
            .map(|m| m.name())
            .unwrap_or("word of mouth");
        self.emit(
            year,
            format!(
                "{} {} from {} ({}) begins to circulate",
                kind.icon(),
                title,
                origin.name,
                medium
            ),
            &mut Vec::new(),
        );
        Some(sid)
    }

    pub fn step(
        &mut self,
        tribes: &mut [Tribe],
        relations: &[TribeRelation],
        dt_days: f32,
        year: f64,
        logs: &mut Vec<String>,
    ) {
        let dt = dt_days.clamp(0.0, 8.0);
        if dt <= 0.0 {
            return;
        }
        if tribes.is_empty() {
            self.settlements.clear();
            self.retire_stories(year);
            return;
        }

        self.sync_settlements(tribes);
        self.try_auto_build(tribes, year, logs);
        self.advance_stories(relations, dt, year, logs);
        self.decay_and_expose(dt, year, logs);
        self.update_politics(tribes, dt, year, logs);
        self.maybe_generate_story(tribes, relations, dt, year, logs);
        self.retire_stories(year);
    }

    fn sync_one_settlement(&mut self, t: &Tribe) -> usize {
        if let Some(i) = self.settlements.iter().position(|s| s.tribe_id == t.id) {
            let s = &mut self.settlements[i];
            s.population = t.member_count;
            s.x = t.center_x;
            s.y = t.center_y;
            s.era = t.era;
            s.literate = (t.known_discoveries & (Discovery::Writing as u16)) != 0;
            if s.celebrity_id != t.leader_id {
                s.celebrity_id = t.leader_id;
                s.celebrity_affection = 0.50;
            }
            s.dominant = s.best_medium();
            i
        } else {
            self.settlements.push(SettlementMedia::new(t));
            self.settlements.len() - 1
        }
    }

    fn sync_settlements(&mut self, tribes: &[Tribe]) {
        let old = std::mem::take(&mut self.settlements);
        let keep = tribes.len().min(MAX_SETTLEMENTS);
        self.settlements.reserve(keep);
        for t in tribes.iter().take(keep) {
            let mut s = old
                .iter()
                .find(|s| s.tribe_id == t.id)
                .cloned()
                .unwrap_or_else(|| SettlementMedia::new(t));
            s.population = t.member_count;
            s.x = t.center_x;
            s.y = t.center_y;
            s.era = t.era;
            s.literate = (t.known_discoveries & (Discovery::Writing as u16)) != 0;
            if s.celebrity_id != t.leader_id {
                s.celebrity_id = t.leader_id;
                s.celebrity_affection = 0.50;
            }
            s.dominant = s.best_medium();
            self.settlements.push(s);
        }
    }

    fn ensure_settlement(&mut self, tribe: &Tribe) -> usize {
        if let Some(i) = self.settlements.iter().position(|s| s.tribe_id == tribe.id) {
            return i;
        }
        self.settlements.push(SettlementMedia::new(tribe));
        self.settlements.len() - 1
    }

    fn try_auto_build(&mut self, tribes: &mut [Tribe], year: f64, logs: &mut Vec<String>) {
        if !self.auto_build {
            return;
        }
        let now = year * 365.25;
        for t in tribes.iter_mut().take(MAX_SETTLEMENTS) {
            let candidate = {
                let Some(s) = self.settlements.iter().find(|s| s.tribe_id == t.id) else {
                    continue;
                };
                if now - s.last_build_day < AUTO_BUILD_INTERVAL_DAYS
                    || t.materials < 8.0
                    || t.member_count < 18
                {
                    continue;
                }
                // Prefer the first infrastructure type with no local presence,
                // then upgrade an existing type. This produces a broad stack
                // instead of a single maxed-out medium.
                let mut choice = None;
                for m in Medium::ALL {
                    if s.level(m) == 0
                        && Self::can_build(t, m)
                        && (m != Medium::Internet || s.has(Medium::Telephone))
                        && t.materials >= m.build_cost()
                    {
                        choice = Some(m);
                        break;
                    }
                }
                if choice.is_none() {
                    for m in Medium::ALL {
                        if s.level(m) < MAX_MEDIA_LEVEL
                            && Self::can_build(t, m)
                            && (m != Medium::Internet || s.has(Medium::Telephone))
                            && t.materials >= m.build_cost()
                        {
                            choice = Some(m);
                            break;
                        }
                    }
                }
                choice
            };
            if let Some(m) = candidate {
                self.try_build_logged(t, m, year, logs);
            }
        }
    }

    fn advance_stories(
        &mut self,
        relations: &[TribeRelation],
        dt: f32,
        year: f64,
        _logs: &mut Vec<String>,
    ) {
        let mut transmissions = std::mem::take(&mut self.scratch);
        transmissions.clear();
        let mut work = 0usize;

        for si in 0..self.stories.len() {
            let story = &self.stories[si];
            for source_cov in &story.coverage {
                if source_cov.awareness < 0.035 {
                    continue;
                }
                let Some(src_idx) = self
                    .settlements
                    .iter()
                    .position(|s| s.tribe_id == source_cov.tribe_id)
                else {
                    continue;
                };
                let src = &self.settlements[src_idx];
                for ti in 0..self.settlements.len() {
                    let dst = &self.settlements[ti];
                    if dst.tribe_id == src.tribe_id {
                        continue;
                    }
                    work += 1;
                    let current = story
                        .coverage
                        .iter()
                        .find(|c| c.tribe_id == dst.tribe_id)
                        .map(|c| c.awareness)
                        .unwrap_or(0.0);
                    if current >= 0.985 {
                        continue;
                    }
                    let Some((medium, attenuation)) = route_between(src, dst, story, relations)
                    else {
                        continue;
                    };
                    let local_state =
                        story.kind == StoryKind::Propaganda && story.origin_tribe == dst.tribe_id;
                    let mut filter = if local_state {
                        1.0
                    } else {
                        let base =
                            (1.0 - dst.censorship * story.kind.censor_sensitivity()).max(0.0);
                        // Censorship escalates non-linearly: a free press leaks,
                        // a totalitarian filter nearly closes the border.
                        base.powf(1.0 + dst.censorship * 2.0)
                    };
                    let (_, at_war) = relation_state(relations, story.origin_tribe, dst.tribe_id);
                    if at_war {
                        filter *= 0.55;
                    }
                    let blocked = filter <= 0.02;
                    if blocked {
                        transmissions.push(Transmission {
                            story: si as u16,
                            target: ti as u16,
                            delta: 0.0,
                            via: medium.index() as u8,
                            blocked: true,
                        });
                        continue;
                    }
                    let src_level = src.level(medium);
                    let rate = medium.base_rate()
                        * (1.0 + 0.20 * src_level.saturating_sub(1) as f32)
                        * attenuation;
                    let delta = (source_cov.awareness
                        * story.salience
                        * story.virality
                        * rate
                        * dt
                        * 0.30
                        * (1.0 - current)
                        * filter)
                        .min(0.55);
                    if delta <= 1e-4 {
                        continue;
                    }
                    transmissions.push(Transmission {
                        story: si as u16,
                        target: ti as u16,
                        delta,
                        via: medium.index() as u8,
                        blocked: false,
                    });
                }
            }
        }

        for tr in transmissions.drain(..) {
            let si = tr.story as usize;
            let ti = tr.target as usize;
            if si >= self.stories.len() || ti >= self.settlements.len() {
                continue;
            }
            if tr.blocked {
                self.stories[si].blocked_transmissions =
                    self.stories[si].blocked_transmissions.saturating_add(1);
                self.stats.censorship_blocks = self.stats.censorship_blocks.saturating_add(1);
                continue;
            }
            let via = Medium::ALL.get(tr.via as usize).copied();
            self.apply_story_delta(si, ti, tr.delta, via, year);
            self.stats.transmissions = self.stats.transmissions.saturating_add(1);
        }
        self.scratch = transmissions;
        self.last_step_work = work;

        for si in 0..self.stories.len() {
            let audience = self.story_audience_index(si);
            let story = &mut self.stories[si];
            if audience > story.peak_audience {
                story.peak_audience = audience;
            }
        }
    }

    /// Rumors and covert stories fade physically (people stop repeating them)
    /// and can be exposed by a settlement with enough investigative capacity.
    /// Exposure is probabilistic and local: a hidden source is never known to
    /// every settlement at once.
    fn decay_and_expose(&mut self, dt: f32, year: f64, logs: &mut Vec<String>) {
        let now = year * 365.25;
        for si in 0..self.stories.len() {
            let story = &self.stories[si];
            if !story.source.hidden() || story.exposed {
                continue;
            }
            let mut exposed_here = false;
            for cov in &story.coverage {
                if cov.awareness < 0.16 {
                    continue;
                }
                let Some(s) = self.settlements.iter().find(|s| s.tribe_id == cov.tribe_id) else {
                    continue;
                };
                // Investigative capacity comes from literacy, media
                // institutions and a government that watches information.
                let capacity = 0.0018
                    + s.era as usize as f32 * 0.0007
                    + s.censorship * 0.0030
                    + (1.0 - s.trust) * 0.0012
                    + if s.has(Medium::Print) { 0.0010 } else { 0.0 };
                let chance = (capacity * dt * (0.6 + cov.awareness)).clamp(0.0, 0.30);
                if self.rng.gen_bool(chance as f64) {
                    exposed_here = true;
                    break;
                }
            }
            if exposed_here {
                let title = self.stories[si].title.clone();
                let source = self.stories[si].source.name();
                self.stories[si].exposed = true;
                self.stories[si].exposure_day = now;
                self.stories[si].credibility *= 0.55;
                self.stories[si].decay_per_day *= 1.7;
                self.stats.source_exposures = self.stats.source_exposures.saturating_add(1);
                self.emit(
                    year,
                    format!(
                        "🔎 The {source} source behind \"{}\" was exposed; its credibility collapses",
                        title
                    ),
                    logs,
                );
            }
        }

        for story in &mut self.stories {
            let factor = (1.0 - story.decay_per_day * dt).clamp(0.0, 1.0);
            for cov in &mut story.coverage {
                cov.awareness = (cov.awareness * factor).clamp(0.0, 1.0);
                cov.belief = (cov.belief * factor).clamp(0.0, 1.0);
            }
            if story.exposed {
                for cov in &mut story.coverage {
                    cov.belief *= 0.985;
                }
            }
        }
        // Exposed hidden sources reduce trust in the information system where
        // the story was heard. This is a real correction, not a display flag.
        for story in &self.stories {
            if !story.exposed {
                continue;
            }
            for cov in &story.coverage {
                if cov.awareness < 0.10 {
                    continue;
                }
                if let Some(s) = self.settlements.iter_mut().find(|s| s.tribe_id == cov.tribe_id) {
                    s.trust = (s.trust - 0.010 * dt).clamp(0.03, 0.97);
                }
            }
        }
    }

    fn apply_story_delta(
        &mut self,
        si: usize,
        target_idx: usize,
        delta: f32,
        via: Option<Medium>,
        year: f64,
    ) {
        if delta <= 1e-4 || si >= self.stories.len() || target_idx >= self.settlements.len() {
            return;
        }
        let target_tid = self.settlements[target_idx].tribe_id;
        let (kind, subject, tone, credibility, origin_tribe) = {
            let story = &self.stories[si];
            (
                story.kind,
                story.subject_id,
                story.tone,
                story.credibility,
                story.origin_tribe,
            )
        };
        // Local coverage is about this settlement's own government. News from
        // elsewhere can still change the mood, but a foreign leader's scandal
        // must not behave like a local scandal.
        let relevance = if origin_tribe == target_tid {
            1.0
        } else {
            match kind {
                StoryKind::War
                | StoryKind::Disaster
                | StoryKind::Protest
                | StoryKind::Revolution => 0.35,
                StoryKind::Achievement | StoryKind::Culture => 0.15,
                _ => 0.08,
            }
        };
        let trust = self.settlements[target_idx].trust;
        let belief = (credibility * (0.35 + trust * 0.65)).clamp(0.0, 1.0);

        {
            let coverage = &mut self.stories[si].coverage;
            if let Some(c) = coverage.iter_mut().find(|c| c.tribe_id == target_tid) {
                c.awareness = (c.awareness + delta).min(1.0);
                c.belief = (c.awareness * belief).min(1.0);
            } else {
                if coverage.len() >= MAX_SETTLEMENTS {
                    return;
                }
                coverage.push(Coverage {
                    tribe_id: target_tid,
                    awareness: delta.min(1.0),
                    belief: (delta * belief).min(1.0),
                    first_day: year * 365.25,
                    via,
                });
            }
        }

        let s = &mut self.settlements[target_idx];
        s.opinion = (s.opinion + delta * tone * belief * 0.35 * relevance).clamp(-1.0, 1.0);
        s.unrest =
            (s.unrest + delta * kind.unrest_weight() * belief * 0.45 * relevance).clamp(0.0, 1.0);
        s.trust = (s.trust + delta * (credibility - 0.50) * 0.06).clamp(0.03, 0.97);
        // War support and election pressure are separate from general mood.
        // Foreign stories have less purchase on local politics than the
        // settlement's own government output.
        s.war_support = (s.war_support
            + delta * kind.war_support_weight() * belief * relevance * 0.55)
            .clamp(0.0, 1.0);
        let political_bias = match kind {
            StoryKind::Scandal | StoryKind::Protest | StoryKind::Revolution | StoryKind::Rumor => {
                -1.0
            }
            StoryKind::Propaganda | StoryKind::Achievement | StoryKind::Culture => 1.0,
            _ => 0.0,
        };
        if political_bias != 0.0 {
            s.election_bias = (s.election_bias
                + delta * political_bias * belief * relevance * 0.22)
                .clamp(-1.0, 1.0);
        }
        if kind == StoryKind::Scandal {
            s.scandal_heat = (s.scandal_heat + delta * 0.80).min(1.0);
        }
        if let Some(subject) = subject {
            if s.celebrity_id == Some(subject) {
                s.celebrity_affection = (s.celebrity_affection
                    + delta * kind.celebrity_effect() * belief)
                    .clamp(0.0, 1.0);
                if kind.celebrity_effect().abs() > 0.01 {
                    self.stats.celebrity_events = self.stats.celebrity_events.saturating_add(1);
                }
            }
        }
        if let Some(m) = via {
            let e = &mut s.exposure[m.index()];
            *e = (*e + delta).min(4.0);
        }
        self.stats.total_exposure += delta as f64;
    }

    fn update_politics(
        &mut self,
        tribes: &mut [Tribe],
        dt: f32,
        year: f64,
        logs: &mut Vec<String>,
    ) {
        let now = year * 365.25;
        let mut events: Vec<String> = Vec::new();
        let mut revolutions: Vec<u32> = Vec::new();
        let mut protest_origins: Vec<u32> = Vec::new();
        let mut protest_count = 0u64;

        for i in 0..self.settlements.len() {
            let tid = self.settlements[i].tribe_id;
            let Some(ti) = tribes.iter().position(|t| t.id == tid) else {
                continue;
            };
            let active_stories = self
                .stories
                .iter()
                .filter(|s| {
                    s.coverage
                        .iter()
                        .any(|c| c.tribe_id == tid && c.awareness >= 0.10)
                })
                .count() as u32;
            let t = &mut tribes[ti];
            let s = &mut self.settlements[i];

            if s.celebrity_id != t.leader_id {
                s.celebrity_id = t.leader_id;
                s.celebrity_affection = 0.50;
            }
            s.active_stories = active_stories;

            // Governments tighten censorship under unrest. The change is slow
            // so a revolution does not instantly erase press freedom.
            let base = baseline_censorship(t.gov_type);
            let target = (base + if s.unrest > 0.50 { 0.22 } else { 0.0 }).clamp(0.0, 0.95);
            let censor_blend = (dt * 0.006).clamp(0.0, 0.25);
            s.censorship += (target - s.censorship) * censor_blend;

            // Public opinion is the mediated sentiment; approval is the
            // political result. Both are local to this settlement.
            let media_push = s.opinion * 0.055;
            let unrest_drag = s.unrest * 0.015;
            t.approval = (t.approval + (media_push - unrest_drag) * dt).clamp(0.05, 0.99);

            s.opinion = (s.opinion * (1.0 - (0.010 * dt).clamp(0.0, 0.30))).clamp(-1.0, 1.0);
            s.trust =
                (s.trust + (0.50 - s.trust) * (0.010 * dt).clamp(0.0, 0.25)).clamp(0.03, 0.97);
            s.scandal_heat =
                (s.scandal_heat * (1.0 - (0.020 * dt).clamp(0.0, 0.50))).clamp(0.0, 1.0);
            s.celebrity_affection = (s.celebrity_affection
                + (0.50 - s.celebrity_affection) * (0.005 * dt).clamp(0.0, 0.10))
            .clamp(0.0, 1.0);
            // War support returns to a neutral baseline unless events keep
            // stoking it. Election pressure likewise fades after the news
            // cycle.
            s.war_support =
                (s.war_support + (0.50 - s.war_support) * (0.0025 * dt).clamp(0.0, 0.08))
                    .clamp(0.0, 1.0);
            s.election_bias =
                (s.election_bias * (1.0 - (0.006 * dt).clamp(0.0, 0.20))).clamp(-1.0, 1.0);
            s.morale = (0.42 * t.approval
                + 0.33 * (0.5 + s.opinion * 0.5)
                + 0.15 * (1.0 - s.unrest)
                + 0.10 * (1.0 - (s.war_support - 0.5).abs() * 0.6))
                .clamp(0.0, 1.0);

            // Grievance from material politics and slow recovery.
            let grievance = ((0.55 - t.approval).max(0.0) * 0.020
                - if t.approval > 0.70 { 0.012 } else { 0.0 })
                * dt;
            s.unrest = (s.unrest + grievance - 0.003 * dt).clamp(0.0, 1.0);

            let protest_possible = t.member_count >= 24;
            if s.unrest > 0.50 && t.approval < 0.46 && protest_possible {
                s.protest_days += dt;
                if s.protest_days >= 2.0 && now - s.last_protest_day >= 24.0 {
                    s.last_protest_day = now;
                    protest_count += 1;
                    protest_origins.push(tid);
                    events.push(format!(
                        "✊ Protests in {} (unrest {:.0}%, approval {:.0}%)",
                        t.name,
                        s.unrest * 100.0,
                        t.approval * 100.0
                    ));
                }
            } else {
                s.protest_days = (s.protest_days - dt * 0.60).max(0.0);
            }

            if s.unrest > 0.80
                && s.protest_days > 12.0
                && t.approval < 0.34
                && t.member_count >= 20
                && now - s.last_revolution_day > 150.0
            {
                t.leader_id = None;
                t.gov_type = GovType::TribalCouncil;
                t.policy = TribePolicy::FocusFoodAndFarms;
                t.election_timer_days = 0.0;
                t.approval = 0.50;
                t.tax_rate = 0.45;
                t.materials *= 0.85;
                t.goods_stock *= 0.80;
                s.unrest = 0.35;
                s.protest_days = 0.0;
                s.opinion = 0.15;
                s.scandal_heat = 0.0;
                s.censorship = 0.10;
                s.celebrity_id = None;
                s.celebrity_affection = 0.50;
                s.last_revolution_day = now;
                revolutions.push(tid);
                events.push(format!(
                    "🔥 Revolution in {}! The government collapses; new elections will follow.",
                    t.name
                ));
            }
        }

        self.stats.protests = self.stats.protests.saturating_add(protest_count);
        for msg in events {
            self.emit(year, msg, logs);
        }
        for tid in protest_origins {
            let Some(t) = tribes.iter().find(|t| t.id == tid) else {
                continue;
            };
            let mut spec =
                StorySpec::new(StoryKind::Protest, format!("Unrest grows in {}", t.name));
            spec.subject_id = None;
            spec.salience = 1.2;
            spec.virality = 1.45;
            self.publish_story(t, spec, year);
        }
        for tid in revolutions {
            self.stats.revolutions = self.stats.revolutions.saturating_add(1);
            let Some(t) = tribes.iter().find(|t| t.id == tid) else {
                continue;
            };
            let mut spec =
                StorySpec::new(StoryKind::Revolution, format!("Revolution in {}", t.name));
            spec.salience = 1.5;
            spec.virality = 1.6;
            self.publish_story(t, spec, year);
        }
    }

    fn maybe_generate_story(
        &mut self,
        tribes: &[Tribe],
        relations: &[TribeRelation],
        dt: f32,
        year: f64,
        _logs: &mut Vec<String>,
    ) {
        self.story_cooldown -= dt;
        if self.story_cooldown > 0.0 {
            return;
        }
        self.story_cooldown = self.rng.gen_range(14.0..32.0);

        let candidates: Vec<usize> = (0..tribes.len().min(MAX_SETTLEMENTS))
            .filter(|&i| {
                self.settlements
                    .iter()
                    .find(|s| s.tribe_id == tribes[i].id)
                    .map(|s| s.best_medium().is_some())
                    .unwrap_or(false)
            })
            .collect();
        if candidates.is_empty() {
            self.story_cooldown = 20.0;
            return;
        }
        let oi = candidates[self.rng.gen_range(0..candidates.len())];

        let origin = &tribes[oi];
        let (approval, tax, gov, leader) = (
            origin.approval,
            origin.tax_rate,
            origin.gov_type,
            origin.leader_id,
        );
        let (censorship, unrest) = self
            .settlements
            .iter()
            .find(|s| s.tribe_id == origin.id)
            .map(|s| (s.censorship, s.unrest))
            .unwrap_or((0.0, 0.0));
        let war_enemy = relations
            .iter()
            .find(|r| r.at_war && (r.a == origin.id || r.b == origin.id))
            .map(|r| if r.a == origin.id { r.b } else { r.a })
            .and_then(|id| tribes.iter().find(|t| t.id == id))
            .map(|t| t.name.clone());

        let roll = self.rng.gen::<f32>();
        let scandal_bias = if approval < 0.52 || tax > 0.62 {
            0.16
        } else {
            0.0
        };
        let kind = if war_enemy.is_some() && roll < 0.20 {
            StoryKind::War
        } else if (censorship > 0.34 || gov == GovType::EmergencyRule)
            && unrest > 0.18
            && roll < 0.52
        {
            StoryKind::Propaganda
        } else if roll < 0.34 + scandal_bias {
            StoryKind::Scandal
        } else if roll < 0.44 + scandal_bias {
            StoryKind::Rumor
        } else if roll < 0.60 + scandal_bias {
            StoryKind::Achievement
        } else if roll < 0.77 + scandal_bias {
            StoryKind::Culture
        } else if roll < 0.88 {
            StoryKind::Disaster
        } else {
            StoryKind::Culture
        };

        let title = match kind {
            StoryKind::War => format!(
                "War with {}",
                war_enemy.as_deref().unwrap_or("a neighbouring village")
            ),
            StoryKind::Propaganda => {
                format!("State bulletin: {} stands firm", origin.name)
            }
            StoryKind::Scandal => {
                format!("Scandal surrounding {}'s leadership", origin.name)
            }
            StoryKind::Achievement => format!("Public works completed in {}", origin.name),
            StoryKind::Culture => format!("Festival unites {}", origin.name),
            StoryKind::Rumor => format!("Whispers about {}'s leadership", origin.name),
            StoryKind::Disaster => format!("Hardship strikes {}", origin.name),
            StoryKind::Protest => format!("Unrest grows in {}", origin.name),
            StoryKind::Revolution => format!("Revolution in {}", origin.name),
        };
        let mut spec = StorySpec::new(kind, title);
        if kind == StoryKind::Rumor {
            spec.source = StorySource::Rumor;
        }
        spec.subject_id = match kind {
            StoryKind::Achievement
            | StoryKind::Culture
            | StoryKind::Scandal
            | StoryKind::Rumor
            | StoryKind::Propaganda => leader,
            _ => None,
        };
        // A little variation keeps repeated stories from being identical.
        spec.tone = (spec.tone + self.rng.gen_range(-0.12..0.12)).clamp(-1.0, 1.0);
        spec.credibility = (spec.credibility + self.rng.gen_range(-0.12..0.12)).clamp(0.05, 1.0);
        spec.salience = (spec.salience + self.rng.gen_range(-0.15..0.20)).max(0.1);
        self.publish_story(origin, spec, year);
    }

    fn retire_stories(&mut self, year: f64) {
        let now = year * 365.25;
        let before = self.stories.len();
        self.stories
            .retain(|s| now - s.created_day < STORY_LIFETIME_DAYS && !s.coverage.is_empty());
        while self.stories.len() > MAX_STORIES {
            if let Some(idx) = self.lowest_value_story_index() {
                self.stories.remove(idx);
            } else {
                break;
            }
        }
        for story in &mut self.stories {
            story.coverage.retain(|c| c.awareness > 0.01);
            if story.coverage.len() > MAX_SETTLEMENTS {
                story
                    .coverage
                    .sort_by(|a, b| b.awareness.total_cmp(&a.awareness));
                story.coverage.truncate(MAX_SETTLEMENTS);
            }
        }
        self.stats.stories_retired = self
            .stats
            .stories_retired
            .saturating_add((before.saturating_sub(self.stories.len())) as u64);
    }

    fn lowest_value_story_index(&self) -> Option<usize> {
        self.stories
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                a.aware_tribes()
                    .cmp(&b.aware_tribes())
                    .then_with(|| a.created_day.total_cmp(&b.created_day))
            })
            .map(|(i, _)| i)
    }

    fn story_audience_index(&self, si: usize) -> f32 {
        let Some(story) = self.stories.get(si) else {
            return 0.0;
        };
        story
            .coverage
            .iter()
            .filter_map(|c| {
                self.settlements
                    .iter()
                    .find(|s| s.tribe_id == c.tribe_id)
                    .map(|s| c.awareness * s.population as f32)
            })
            .sum()
    }

    /// Reach of a story: settlements where at least 10% have heard of it.
    pub fn story_reach(&self, story_id: u32) -> usize {
        self.stories
            .iter()
            .find(|s| s.id == story_id)
            .map(Story::aware_tribes)
            .unwrap_or(0)
    }

    /// Awareness in one settlement, if the story reached it at all.
    pub fn story_awareness(&self, story_id: u32, tribe_id: u32) -> Option<f32> {
        self.stories
            .iter()
            .find(|s| s.id == story_id)
            .and_then(|s| {
                s.coverage
                    .iter()
                    .find(|c| c.tribe_id == tribe_id)
                    .map(|c| c.awareness)
            })
    }

    /// Population-weighted audience across all live stories.
    pub fn total_audience(&self) -> f32 {
        (0..self.stories.len())
            .map(|i| self.story_audience_index(i))
            .sum()
    }

    pub fn settlement(&self, tribe_id: u32) -> Option<&SettlementMedia> {
        self.settlements.iter().find(|s| s.tribe_id == tribe_id)
    }

    /// Register one settlement without running a full tick. Tests and UI
    /// actions that need political pressure before the first media step use
    /// this instead of reaching into the settlement vector.
    pub fn ensure_tribe(&mut self, tribe: &Tribe) -> usize {
        self.sync_one_settlement(tribe)
    }

    /// Applied by espionage and by open political campaigns. Values are
    /// clamped so repeated operations cannot manufacture certainty.
    pub fn apply_political_pressure(
        &mut self,
        tribe_id: u32,
        unrest: f32,
        approval_drag: f32,
        election_bias: f32,
        war_support: f32,
    ) -> bool {
        let Some(s) = self.settlements.iter_mut().find(|s| s.tribe_id == tribe_id) else {
            return false;
        };
        s.unrest = (s.unrest + unrest).clamp(0.0, 1.0);
        s.election_bias = (s.election_bias + election_bias).clamp(-1.0, 1.0);
        s.war_support = (s.war_support + war_support).clamp(0.0, 1.0);
        s.opinion = (s.opinion - approval_drag).clamp(-1.0, 1.0);
        true
    }

    pub fn war_support(&self, tribe_id: u32) -> f32 {
        self.settlement(tribe_id)
            .map(|s| s.war_support)
            .unwrap_or(0.5)
    }

    pub fn morale(&self, tribe_id: u32) -> f32 {
        self.settlement(tribe_id).map(|s| s.morale).unwrap_or(0.5)
    }

    pub fn election_bias(&self, tribe_id: u32) -> f32 {
        self.settlement(tribe_id)
            .map(|s| s.election_bias)
            .unwrap_or(0.0)
    }

    /// Read and soften the accumulated election pressure when a vote is held.
    pub fn consume_election_bias(&mut self, tribe_id: u32) -> f32 {
        let Some(s) = self.settlements.iter_mut().find(|s| s.tribe_id == tribe_id) else {
            return 0.0;
        };
        let bias = s.election_bias;
        s.election_bias *= 0.45;
        bias
    }

    /// Number of live stories that reached at least `threshold` awareness in
    /// this settlement. Used by the UI without exposing the whole story list.
    pub fn stories_heard_by(&self, tribe_id: u32, threshold: f32) -> usize {
        self.stories
            .iter()
            .filter(|s| {
                s.coverage
                    .iter()
                    .any(|c| c.tribe_id == tribe_id && c.awareness >= threshold)
            })
            .count()
    }

    /// O(settlements) lookup for drawing a settlement badge or an emotion
    /// glyph. The returned signal is deliberately small and copyable.
    pub fn mood_signal(&self, tribe_id: u32) -> Option<MoodSignal> {
        self.settlement(tribe_id).map(|s| MoodSignal {
            tribe_id: s.tribe_id,
            mood: s.mood(),
            unrest: s.unrest,
            opinion: s.opinion,
            media_trust: s.trust,
            censorship: s.censorship,
            war_support: s.war_support,
            morale: s.morale,
            election_bias: s.election_bias,
            celebrity_id: s.celebrity_id,
            celebrity_affection: s.celebrity_affection,
            dominant_medium: s.dominant,
            active_stories: s.active_stories,
        })
    }

    pub fn mood_signals(&self) -> Vec<MoodSignal> {
        self.settlements
            .iter()
            .filter_map(|s| self.mood_signal(s.tribe_id))
            .collect()
    }

    fn emit(&mut self, year: f64, msg: String, logs: &mut Vec<String>) {
        if self.event_log.len() >= 60 {
            self.event_log.pop_front();
        }
        self.event_log
            .push_back(format!("[Yr {:.1}] {}", year, msg));
        logs.push(msg);
    }
}

/// Censorship baseline by government type.
pub fn baseline_censorship(gov: GovType) -> f32 {
    match gov {
        GovType::TribalCouncil => 0.04,
        GovType::Chiefdom => 0.08,
        GovType::Kingdom => 0.20,
        GovType::Empire => 0.35,
        GovType::Republic => 0.16,
        GovType::Technocracy => 0.40,
        GovType::EmergencyRule => 0.78,
        GovType::Chiefdom => 0.10,
        GovType::Kingdom => 0.30,
        GovType::Empire => 0.55,
    }
}

fn relation_state(relations: &[TribeRelation], a: u32, b: u32) -> (bool, bool) {
    relations
        .iter()
        .find(|r| (r.a == a && r.b == b) || (r.a == b && r.b == a))
        .map(|r| (r.trade_pact, r.at_war))
        .unwrap_or((false, false))
}

fn wrapped_dx(x1: f32, x2: f32) -> f32 {
    let mut dx = x2 - x1;
    let half = crate::sim::planet::GRID_W as f32 * 0.5;
    if dx > half {
        dx -= crate::sim::planet::GRID_W as f32;
    } else if dx < -half {
        dx += crate::sim::planet::GRID_W as f32;
    }
    dx
}

/// Find the fastest available one-hop route for a story. The returned
/// attenuation is already distance-adjusted. There is no route without the
/// sender's infrastructure, and broadcast media need a receiver.
fn route_between(
    src: &SettlementMedia,
    dst: &SettlementMedia,
    story: &Story,
    relations: &[TribeRelation],
) -> Option<(Medium, f32)> {
    let (trade, at_war) = relation_state(relations, src.tribe_id, dst.tribe_id);
    let dist = (wrapped_dx(src.x, dst.x).powi(2) + (dst.y - src.y).powi(2)).sqrt();
    let mut best: Option<(Medium, f32)> = None;

    for m in Medium::ALL {
        let src_level = src.level(m);
        if src_level == 0 {
            continue;
        }
        if m == Medium::Print {
            if !dst.literate {
                continue;
            }
        } else if m.needs_receiver() && !dst.has(m) {
            continue;
        }
        let attenuation = if let Some(range) = m.range(src_level) {
            let effective = if m == Medium::Print && trade {
                range * 2.0
            } else {
                range
            };
            if dist > effective {
                continue;
            }
            let mut a = (1.0 - 0.70 * (dist / effective)).clamp(0.18, 1.0);
            if m == Medium::Print && trade {
                a = (a + 0.15).min(1.0);
            }
            a
        } else {
            // Telephone and internet are point-to-point networks.
            1.0
        };
        // Physical print/telephone links do not cross an active war.
        if at_war && matches!(m, Medium::Print | Medium::Telephone) {
            continue;
        }
        let rate = m.base_rate()
            * (1.0 + 0.20 * src_level.saturating_sub(1) as f32)
            * attenuation
            * story.salience.sqrt();
        if best.map(|(_, b)| rate > b).unwrap_or(true) {
            best = Some((m, attenuation));
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::brain::Discovery;
    use crate::sim::civilization::{CultureStyle, Tribe, TribePolicy};
    use crate::sim::social::TribeLanguage;
    use crate::sim::tech::TechState;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn test_tribe(id: u32, x: f32, y: f32, discoveries: u16) -> Tribe {
        let mut rng = StdRng::seed_from_u64(id as u64 * 97 + 5);
        Tribe {
            id,
            name: format!("Test{}", id),
            culture: CultureStyle::Verdant,
            color: [200, 140, 90],
            center_x: x,
            center_y: y,
            territory_radius: 42.0,
            founded_year: 0.0,
            member_count: 60,
            gov_type: GovType::TribalCouncil,
            policy: TribePolicy::FocusFoodAndFarms,
            leader_id: Some(10_000 + id as u64),
            approval: 0.70,
            tax_rate: 0.50,
            election_timer_days: 100.0,
            last_election: None,
            food_stock: 100.0,
            wood_stock: 30.0,
            ore_stock: 30.0,
            goods_stock: 20.0,
            materials: 300.0,
            known_discoveries: discoveries,
            archived_discoveries: discoveries,
            tech: TechState::new(),
            era: TechEra::from_discoveries(discoveries),
            tools_crafted: 0,
            buildings: Vec::new(),
            farms: 1,
            clinics: 0,
            schools: 1,
            workshops: 1,
            labs: 1,
            markets: 1,
            has_launchpad: false,
            language: TribeLanguage::new(&mut rng),
        }
    }

    fn media_world(tribes: &[Tribe]) -> MediaSystem {
        let mut media = MediaSystem::new(7);
        media.auto_build = false;
        media.story_cooldown = f32::MAX;
        media.sync_settlements(tribes);
        media
    }

    fn run_days(media: &mut MediaSystem, tribes: &mut [Tribe], days: usize) {
        for day in 0..days {
            let mut logs = Vec::new();
            media.step(tribes, &[], 1.0, day as f64 / 365.25, &mut logs);
        }
    }

    #[test]
    fn media_infrastructure_requires_tech_and_civic_buildings() {
        let writing = Discovery::Writing as u16;
        let mut tribe = test_tribe(1, 100.0, 400.0, writing);
        tribe.schools = 0;
        assert!(
            !MediaSystem::can_build(&tribe, Medium::Print),
            "a printing press needs an Academy"
        );
        tribe.schools = 1;
        assert!(MediaSystem::can_build(&tribe, Medium::Print));
        assert!(
            !MediaSystem::can_build(&tribe, Medium::Radio),
            "radio still needs Electricity"
        );

        let mut media = media_world(&[tribe.clone()]);
        let before = tribe.materials;
        assert!(media.try_build(&mut tribe, Medium::Print, 0.0));
        assert!(tribe.materials < before, "infrastructure costs materials");
        assert_eq!(media.settlement(1).unwrap().level(Medium::Print), 1);
        assert!(!media.try_build(&mut tribe, Medium::Radio, 0.0));
    }

    #[test]
    fn stories_propagate_through_the_settlement_network_only() {
        let writing = Discovery::Writing as u16;
        let mut tribes = vec![
            test_tribe(1, 100.0, 400.0, writing),
            test_tribe(2, 150.0, 400.0, writing),
            test_tribe(3, 200.0, 400.0, writing),
            test_tribe(4, 900.0, 400.0, writing),
        ];
        let mut media = media_world(&tribes);
        for s in &mut media.settlements {
            s.levels[Medium::Print.index()] = 1;
            s.literate = true;
        }
        media.settlements[0].levels[Medium::Print.index()] = 2;

        let spec = StorySpec::new(StoryKind::Achievement, "A new bridge opens");
        let id = media
            .publish_story(&tribes[0], spec, 0.0)
            .expect("story published");
        run_days(&mut media, &mut tribes, 60);

        assert_eq!(media.story_reach(id), 3, "A, B and C share a chain");
        assert!(
            media.story_awareness(id, 4).unwrap_or(0.0) < 0.05,
            "a distant settlement must not receive a global broadcast"
        );
        assert!(media.settlements[0].has(Medium::Print));
    }

    #[test]
    fn censorship_filters_foreign_stories() {
        let electricity = Discovery::Electricity as u16;
        let make = |censor: f32| {
            let mut tribes = vec![
                test_tribe(1, 100.0, 400.0, electricity),
                test_tribe(2, 160.0, 400.0, electricity),
            ];
            let mut media = media_world(&tribes);
            for s in &mut media.settlements {
                s.levels[Medium::Radio.index()] = 2;
            }
            media.settlements[1].censorship = censor;
            let spec = StorySpec::new(StoryKind::Scandal, "Minister's secret");
            let id = media
                .publish_story(&tribes[0], spec, 0.0)
                .expect("story published");
            run_days(&mut media, &mut tribes, 20);
            (media, id)
        };

        let (open, open_id) = make(0.02);
        let (closed, closed_id) = make(0.95);
        let open_aware = open.story_awareness(open_id, 2).unwrap_or(0.0);
        let closed_aware = closed.story_awareness(closed_id, 2).unwrap_or(0.0);
        assert!(
            open_aware > 0.20,
            "uncensored radio should reach {open_aware}"
        );
        assert!(
            closed_aware < open_aware * 0.55,
            "censorship should cut reach: open={open_aware} closed={closed_aware}"
        );
        assert!(closed.stats.censorship_blocks > 0);
    }

    #[test]
    fn positive_and_negative_media_shift_public_opinion() {
        let writing = Discovery::Writing as u16;
        let make = |kind: StoryKind, tone: f32| {
            let mut tribes = vec![test_tribe(1, 300.0, 400.0, writing)];
            let mut media = media_world(&tribes);
            media.settlements[0].levels[Medium::Print.index()] = 1;
            let mut spec = StorySpec::new(kind, "Local news");
            spec.tone = tone;
            spec.credibility = 0.85;
            spec.salience = 1.0;
            spec.virality = 1.0;
            spec.subject_id = tribes[0].leader_id;
            media
                .publish_story(&tribes[0], spec, 0.0)
                .expect("story published");
            run_days(&mut media, &mut tribes, 24);
            (tribes[0].approval, media.settlements[0].opinion)
        };

        let (good_approval, good_opinion) = make(StoryKind::Culture, 0.85);
        let (bad_approval, bad_opinion) = make(StoryKind::Scandal, -0.85);
        assert!(good_opinion > 0.0, "positive coverage should raise opinion");
        assert!(bad_opinion < 0.0, "scandal should lower opinion");
        assert!(
            good_approval > bad_approval + 0.02,
            "approval should follow mediated opinion: good={good_approval} bad={bad_approval}"
        );
        assert!(bad_approval < 0.70);
    }

    #[test]
    fn sustained_unrest_can_force_a_revolution() {
        let writing = Discovery::Writing as u16;
        let mut tribes = vec![test_tribe(1, 300.0, 400.0, writing)];
        let mut media = media_world(&tribes);
        media.settlements[0].levels[Medium::Print.index()] = 2;
        media.settlements[0].unrest = 0.90;
        media.settlements[0].protest_days = 20.0;
        media.settlements[0].last_revolution_day = f64::NEG_INFINITY;
        tribes[0].approval = 0.20;

        run_days(&mut media, &mut tribes, 2);
        assert_eq!(media.stats.revolutions, 1);
        assert!(tribes[0].leader_id.is_none());
        assert_eq!(tribes[0].gov_type, GovType::TribalCouncil);
        assert!(media.event_log.iter().any(|l| l.contains("Revolution")));
    }

    #[test]
    fn story_and_network_bookkeeping_stays_bounded() {
        let all_tech = u16::MAX;
        let mut tribes: Vec<Tribe> = (0..MAX_SETTLEMENTS)
            .map(|i| test_tribe((i + 1) as u32, 100.0 + i as f32 * 25.0, 400.0, all_tech))
            .collect();
        let mut media = media_world(&tribes);
        for s in &mut media.settlements {
            for m in Medium::ALL {
                s.levels[m.index()] = 1;
            }
            s.literate = true;
        }
        for i in 0..(MAX_STORIES as u32 + 20) {
            let kind = if i % 4 == 0 {
                StoryKind::Scandal
            } else {
                StoryKind::Culture
            };
            let spec = StorySpec::new(kind, format!("story {i}"));
            media.publish_story(&tribes[(i as usize) % tribes.len()], spec, i as f64);
        }
        assert_eq!(media.stories.len(), MAX_STORIES);

        let mut max_work = 0usize;
        for day in 0..120 {
            let mut logs = Vec::new();
            media.step(&mut tribes, &[], 1.0, day as f64 / 365.25, &mut logs);
            max_work = max_work.max(media.last_step_work());
            assert!(media.settlements.len() <= MAX_SETTLEMENTS);
            assert!(media.stories.len() <= MAX_STORIES);
            assert!(media
                .stories
                .iter()
                .all(|s| s.coverage.len() <= MAX_SETTLEMENTS));
        }
        assert!(
            max_work <= MAX_STORIES * MAX_SETTLEMENTS * MAX_SETTLEMENTS,
            "work per tick must stay bounded, got {max_work}"
        );
        assert!(media.stories.len() <= MAX_STORIES);
    }

    #[test]
    fn rumors_are_less_credible_and_decay_faster_than_news() {
        let writing = Discovery::Writing as u16;
        let mut tribes = vec![test_tribe(1, 300.0, 400.0, writing)];
        let mut media = media_world(&tribes);
        media.settlements[0].levels[Medium::Print.index()] = 2;
        let news = StorySpec::new(StoryKind::Culture, "A real festival");
        let rumor = StorySpec::new(StoryKind::Rumor, "A whispered scandal")
            .with_source(StorySource::Rumor);
        let news_id = media.publish_story(&tribes[0], news, 0.0).unwrap();
        let rumor_id = media.publish_story(&tribes[0], rumor, 0.0).unwrap();
        let news_cred = media
            .stories
            .iter()
            .find(|s| s.id == news_id)
            .unwrap()
            .credibility;
        let rumor_story = media.stories.iter().find(|s| s.id == rumor_id).unwrap();
        assert!(rumor_story.credibility < news_cred, "rumors start less credible");
        assert!(rumor_story.decay_per_day > 0.01);
        let rumor_decay = rumor_story.decay_per_day;
        let news_decay = media
            .stories
            .iter()
            .find(|s| s.id == news_id)
            .unwrap()
            .decay_per_day;
        assert!(rumor_decay > news_decay * 5.0);
        run_days(&mut media, &mut tribes, 20);
        let news_aware = media.story_awareness(news_id, 1).unwrap_or(0.0);
        let rumor_aware = media.story_awareness(rumor_id, 1).unwrap_or(0.0);
        assert!(
            rumor_aware < news_aware,
            "rumor should fade faster: rumor={rumor_aware} news={news_aware}"
        );
        assert!(media.stats.rumors >= 1);
    }

    #[test]
    fn war_support_and_election_pressure_come_from_stories() {
        let writing = Discovery::Writing as u16;
        let mut tribes = vec![test_tribe(1, 300.0, 400.0, writing)];
        let mut media = media_world(&tribes);
        media.settlements[0].levels[Medium::Print.index()] = 2;
        let mut war = StorySpec::new(StoryKind::War, "War at the border");
        war.credibility = 0.85;
        war.salience = 1.3;
        war.virality = 1.2;
        media.publish_story(&tribes[0], war, 0.0).unwrap();
        run_days(&mut media, &mut tribes, 12);
        assert!(
            media.war_support(1) > 0.50,
            "a credible local war story should rally support: {}",
            media.war_support(1)
        );

        let mut propaganda = StorySpec::new(StoryKind::Propaganda, "State bulletin");
        propaganda.credibility = 0.80;
        propaganda.salience = 1.2;
        media.publish_story(&tribes[0], propaganda, 1.0).unwrap();
        run_days(&mut media, &mut tribes, 10);
        assert!(
            media.election_bias(1) > 0.0,
            "state propaganda should help the incumbent coalition"
        );
        let bias = media.consume_election_bias(1);
        assert!(bias > 0.0);
        assert!(media.election_bias(1) < bias, "election pressure is consumed");
        assert!(media.morale(1) > 0.0 && media.morale(1) <= 1.0);
    }

    #[test]
    fn covert_pressure_and_rumor_sources_are_real_and_bounded() {
        let writing = Discovery::Writing as u16;
        let mut tribes = vec![test_tribe(1, 300.0, 400.0, writing)];
        let mut media = media_world(&tribes);
        media.settlements[0].levels[Medium::Print.index()] = 1;
        media.settlements[0].censorship = 0.70;
        let before = media.settlement(1).unwrap().trust;
        let mut budget = 0.0f32;
        for i in 0..16 {
            let spec = StorySpec::new(StoryKind::Rumor, format!("Hidden claim {i}"))
                .with_source(StorySource::Covert);
            media.publish_story(&tribes[0], spec, i as f64 * 2.0).unwrap();
            budget += 1.0;
        }
        run_days(&mut media, &mut tribes, 110);
        assert!(budget > 0.0);
        assert!(
            media.stats.source_exposures > 0,
            "repeated covert stories should eventually be exposed"
        );
        assert!(media.settlement(1).unwrap().trust <= before + 0.01);
        assert!(!StorySource::State.hidden());
        assert!(StorySource::Covert.decay_multiplier() > 1.0);

        let ok = media.apply_political_pressure(1, 0.05, 0.02, -0.20, -0.05);
        assert!(ok);
        assert!(media.election_bias(1) < 0.0);
        assert!(media.war_support(1) < 0.50);
        let s = media.settlement(1).unwrap();
        assert!(s.unrest >= 0.05 && s.unrest <= 1.0);
    }
}
