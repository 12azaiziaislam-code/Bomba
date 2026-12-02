//! Open-ended proto-language substrate.
//!
//! There are no words and no meanings here. The engine supplies a phoneme
//! inventory and a context vector; creatures invent sound sequences and bind
//! them to their own private contexts. The old Concept/SpeechAct layer is a
//! UI translation aid only and is deliberately not used by this module.

use std::cmp::Ordering;
use std::collections::HashMap;

use rand::Rng;
use rayon::prelude::*;

use crate::sim::gpu;

pub const MAX_SEQ: usize = 6;
pub const PHONEMES: [&str; 12] = ["a", "e", "i", "o", "u", "k", "t", "m", "n", "s", "r", "l"];
/// The first five phonemes are vowels; the rest are consonants. Morphology is
/// generated from this split, never from a fixed affix table.
pub const VOWEL_COUNT: usize = 5;
pub const CONTEXT_DIM: usize = 8;
pub const MAX_ENTRIES: usize = 96;

/// Vocabulary-spread analysis is an observer, never a simulation input. To
/// keep the inspector responsive on a large active population it samples at
/// most this many citizens, evenly spread across the supplied slice.
pub const SPREAD_MAX_CITIZENS: usize = 512;
/// Hard cap on real lexicon entries inspected by one analysis pass. Entries
/// beyond the per-citizen share are simply not part of that frame's readout.
pub const SPREAD_MAX_ENTRIES: usize = 12_000;
/// Hard cap on distinct meaning clusters. If the cap is reached, later
/// contexts that match no cluster still count as held words, but they are not
/// forced into a wrong meaning for convergence.
pub const SPREAD_MAX_MEANINGS: usize = 256;
/// A form held by this many distinct citizens or more is a shared word.
pub const SPREAD_SHARED_SPEAKERS: usize = 3;

/// A known context this close to what a creature is experiencing counts as
/// "the same meaning" for variant competition. Also the per-query gate used by
/// the batched (GPU or CPU) grounding pass.
pub const SAME_MEANING_RADIUS: f32 = 0.26;

#[inline]
pub fn is_vowel(p: u8) -> bool {
    (p as usize) < VOWEL_COUNT
}

#[inline]
pub fn is_consonant(p: u8) -> bool {
    (p as usize) < PHONEMES.len() && !is_vowel(p)
}

/// The eight axes a creature samples from its real situation before speaking.
/// Positive values mean "more of" the axis (full, abundant, close predator,
/// lonely, dangerous, crowded with kin, advanced, sick); negative means less.
pub const CONTEXT_AXES: [&str; CONTEXT_DIM] = [
    "energy", "food", "predator", "social", "hazard", "kin", "tech", "sickness",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SoundSeq {
    pub len: u8,
    pub phones: [u8; MAX_SEQ],
}

impl SoundSeq {
    /// Smallest valid form. Used as a neutral placeholder for generated
    /// morphology tables, which are still bounded by `MAX_SEQ`.
    pub const ZERO: Self = Self {
        len: 1,
        phones: [0; MAX_SEQ],
    };

    pub fn random<R: Rng>(rng: &mut R) -> Self {
        let len = rng.gen_range(2..=4) as u8;
        let mut phones = [0u8; MAX_SEQ];
        for p in phones.iter_mut().take(len as usize) {
            *p = rng.gen_range(0..PHONEMES.len()) as u8;
        }
        Self { len, phones }
    }

    /// Validated constructor used by save/load. A corrupt length or phoneme
    /// index is rejected instead of panicking later in `text()`.
    pub fn from_parts(len: u8, phones: [u8; MAX_SEQ]) -> Option<Self> {
        if len == 0 || len as usize > MAX_SEQ {
            return None;
        }
        if phones[..len as usize]
            .iter()
            .any(|&p| p as usize >= PHONEMES.len())
        {
            return None;
        }
        Some(Self { len, phones })
    }

    pub fn text(self) -> String {
        self.phones[..self.len as usize]
            .iter()
            .map(|&p| PHONEMES[p as usize])
            .collect()
    }

    /// Derive a pronounceable sound sequence from an invented-language word.
    /// Nibbles are folded into the phoneme inventory, so every written symbol
    /// stays inside the creatures' own sound system.
    pub fn from_word(word: u16) -> Self {
        let mut phones = [0u8; MAX_SEQ];
        phones[0] = (((word >> 4) & 0x0f) as usize % PHONEMES.len()) as u8;
        phones[1] = ((word & 0x0f) as usize % PHONEMES.len()) as u8;
        Self { len: 2, phones }
    }

    /// Build a sound from an explicit phoneme list. Rejects empty or over-long
    /// forms and out-of-inventory phonemes, so callers that generate affixes
    /// cannot produce an unpronounceable sequence.
    pub fn from_phones(phones: &[u8]) -> Option<Self> {
        if phones.is_empty() || phones.len() > MAX_SEQ {
            return None;
        }
        if phones.iter().any(|&p| p as usize >= PHONEMES.len()) {
            return None;
        }
        let mut out = [0u8; MAX_SEQ];
        out[..phones.len()].copy_from_slice(phones);
        Some(Self {
            len: phones.len() as u8,
            phones: out,
        })
    }

    #[inline]
    pub fn phonemes(self) -> impl Iterator<Item = u8> {
        (0..self.len as usize).map(move |i| self.phones[i])
    }

    #[inline]
    pub fn last(self) -> u8 {
        self.phones[(self.len as usize).saturating_sub(1)]
    }

    /// Concatenate two forms, bounded by `MAX_SEQ`. Affixation never produces
    /// an unbounded word: excess phonemes are dropped from the end.
    pub fn concat(self, other: Self) -> Self {
        let mut phones = [0u8; MAX_SEQ];
        let mut len = 0usize;
        for p in self.phonemes().chain(other.phonemes()) {
            if len >= MAX_SEQ {
                break;
            }
            phones[len] = p;
            len += 1;
        }
        Self {
            len: len.max(1) as u8,
            phones,
        }
    }

    /// Same underlying form (no similarity slack). Used by grammar comparison.
    pub fn same_form(self, other: Self) -> bool {
        self.len == other.len && self.phones[..self.len as usize] == other.phones[..other.len as usize]
    }

    /// Analytic two-syllable word used by the grammar layer. The form itself
    /// is unchanged; this is only the view the parser indexes (its first two
    /// phonemes). One-phone forms repeat their only phoneme.
    pub fn analytic_word(self) -> u16 {
        let first = self.phones[0] as u16;
        let second = if self.len > 1 {
            self.phones[1] as u16
        } else {
            first
        };
        (first << 4) | second
    }

    pub fn similarity(self, other: Self) -> u8 {
        let n = self.len.min(other.len) as usize;
        let same = (0..n)
            .filter(|&i| self.phones[i] == other.phones[i])
            .count();
        (same * 100 / n.max(1)) as u8
    }

    /// One-phoneme imitation error. Learners rarely copy a word exactly, and
    /// this is the substrate for dialect drift: the same underlying form can
    /// split into variants that then compete by prestige.
    pub fn mutated<R: Rng>(self, rng: &mut R) -> Self {
        let mut out = self;
        let i = rng.gen_range(0..out.len as usize);
        let mut p = rng.gen_range(0..PHONEMES.len()) as u8;
        if p == out.phones[i] {
            p = (p + 1) % PHONEMES.len() as u8;
        }
        out.phones[i] = p;
        out
    }
}

/// What a learner knows about the person it is copying. Transmission is not a
/// constant: attention to a close, prestigious, more-skilled model is faithful,
/// while a distracted learner copies noisily. `child` models the tendency of
/// young learners to over-regularize what they hear.
#[derive(Clone, Copy, Debug)]
pub struct SpeakerProfile {
    /// 0..1 social standing / success of the model.
    pub prestige: f32,
    /// Signed skill difference (model - learner); positive means the model is
    /// better at the domain being discussed.
    pub skill_gap: f32,
    /// 0..1 relationship quality / proximity / attention.
    pub closeness: f32,
    /// Young learners over-regularize and add noise.
    pub child: bool,
}

impl SpeakerProfile {
    pub const fn neutral() -> Self {
        Self {
            prestige: 0.3,
            skill_gap: 0.0,
            closeness: 0.5,
            child: false,
        }
    }

    /// How much of the utterance is actually attended to.
    pub fn attention(self) -> f32 {
        let base = self.closeness.clamp(0.0, 1.0) * (0.35 + 0.65 * self.prestige.clamp(0.0, 1.0));
        if self.child {
            base * 0.85
        } else {
            base
        }
        .clamp(0.0, 1.0)
    }

    /// Copy fidelity in 0..1. Relationship and prestige raise it; a large
    /// positive skill gap makes the learner imitate the model more carefully.
    pub fn fidelity(self) -> f32 {
        let gap = self.skill_gap.clamp(-1.0, 1.0).max(0.0);
        let f = 0.30
            + 0.34 * self.closeness.clamp(0.0, 1.0)
            + 0.20 * self.prestige.clamp(0.0, 1.0)
            + 0.16 * gap;
        let f = if self.child { f - 0.08 } else { f };
        f.clamp(0.10, 0.98)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextVec {
    pub v: [i16; CONTEXT_DIM],
}

impl ContextVec {
    pub const ZERO: Self = Self {
        v: [0; CONTEXT_DIM],
    };

    pub fn new(v: [i16; CONTEXT_DIM]) -> Self {
        Self { v }
    }

    /// Strongest axis and its signed value. Used by the inspector to describe
    /// what a creature was experiencing when it invented a sound.
    pub fn dominant_axis(self) -> (usize, i16) {
        let mut best = 0usize;
        let mut best_abs = 0i16;
        for (i, v) in self.v.iter().enumerate() {
            let a = v.saturating_abs();
            if a > best_abs {
                best_abs = a;
                best = i;
            }
        }
        (best, self.v[best])
    }

    /// Compact inspector label. The natural-language phrase is deliberately
    /// shared with [`ContextVec::describe`], so the lexicon panel and the
    /// conversation log name the same lived meaning the same way.
    pub fn summary(self) -> String {
        self.describe()
    }

    /// Plain-language meaning for the inspector: what the speaker was living
    /// through when it used or invented this word. This is a translation aid
    /// only; the simulation never stores these strings.
    pub fn describe(self) -> String {
        let (axis, value) = self.dominant_axis();
        if value.abs() < 120 {
            return "everyday mood".to_string();
        }
        let high = value > 0;
        let text = match axis {
            0 => {
                if high {
                    "restless energy"
                } else {
                    "tired / low energy"
                }
            }
            1 => {
                if high {
                    "full belly"
                } else {
                    "hungry"
                }
            }
            2 => {
                if high {
                    "predator nearby"
                } else {
                    "feels safe"
                }
            }
            3 => {
                // High social need means unmet company, not satisfaction.
                if high {
                    "lonely, wants company"
                } else {
                    "content and not lonely"
                }
            }
            4 => {
                if high {
                    "in danger"
                } else {
                    "safe ground"
                }
            }
            5 => {
                if high {
                    "kin nearby"
                } else {
                    "alone"
                }
            }
            6 => {
                if high {
                    "tools at hand"
                } else {
                    "no tools yet"
                }
            }
            7 => {
                if high {
                    "sick"
                } else {
                    "healthy"
                }
            }
            _ => "everyday mood",
        };
        text.to_string()
    }

    pub fn distance(self, other: Self) -> f32 {
        let sum: f32 = self
            .v
            .iter()
            .zip(other.v.iter())
            .map(|(a, b)| {
                let d = (*a as f32 - *b as f32) / 1000.0;
                d * d
            })
            .sum();
        sum.sqrt()
    }

    pub fn blend(self, other: Self, t: f32) -> Self {
        let mut v = [0i16; CONTEXT_DIM];
        for i in 0..CONTEXT_DIM {
            v[i] = (self.v[i] as f32 * (1.0 - t) + other.v[i] as f32 * t) as i16;
        }
        Self { v }
    }
}

/// What a citizen is most likely to talk about right now. A topic is a
/// communicative focus chosen from real state, role and current action; it is
/// not a stored concept and never replaces the context vector the simulation
/// actually binds sounds to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Topic {
    Hunger,
    Social,
    Work,
    Danger,
    Health,
    Rest,
    Home,
}

impl Topic {
    pub const ALL: [Topic; 7] = [
        Topic::Hunger,
        Topic::Social,
        Topic::Work,
        Topic::Danger,
        Topic::Health,
        Topic::Rest,
        Topic::Home,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Topic::Hunger => "hunger",
            Topic::Social => "social",
            Topic::Work => "work",
            Topic::Danger => "danger",
            Topic::Health => "health",
            Topic::Rest => "rest",
            Topic::Home => "home",
        }
    }

    fn index(self) -> usize {
        match self {
            Topic::Hunger => 0,
            Topic::Social => 1,
            Topic::Work => 2,
            Topic::Danger => 3,
            Topic::Health => 4,
            Topic::Rest => 5,
            Topic::Home => 6,
        }
    }
}

/// Weakest real topic urgency that is worth constructing a focused context
/// for. Below this the citizen is simply comfortable, and the ordinary lived
/// context is used instead of inventing a need that is not there.
const TOPIC_MIN_STRENGTH: f32 = 0.18;
/// Jitter is only large enough to break near-ties between equally real needs.
const TOPIC_JITTER: f32 = 0.20;
const TOPIC_ANCHOR_MIN: i16 = 300;
const TOPIC_ANCHOR_MAX: i16 = 940;
/// Other axes stay below the selected axis so the spoken meaning is readable,
/// while still carrying real values where they exist.
const TOPIC_OTHER_RATIO: f32 = 0.72;
/// Absence of danger is a weak signal, not a maximal "safe" claim.
const HAZARD_REAL_CAP: i16 = 620;
/// A safe-home word must not overclaim a perfectly hazard-free world.
const HOME_ANCHOR_MAX: i16 = 620;

/// Normalized real state used to choose one communicative topic and build its
/// context vector. `work`, `rest` and `home` are activity strengths derived
/// from the citizen's role and current action, not constants.
#[derive(Clone, Copy, Debug)]
pub struct LivedState {
    pub id: u64,
    pub tick: u64,
    /// 0..1 personal energy.
    pub energy: f32,
    /// 0..1 available or remembered food.
    pub food: f32,
    /// 0..1 predator proximity signal; 0 means no predator in range.
    pub predator: f32,
    /// 0..1 unmet social need; high means wants company.
    pub social_need: f32,
    /// 0..1 perceived hazard at the current position.
    pub hazard: f32,
    /// 0..1 kin presence around the citizen.
    pub kin: f32,
    /// 0..1 technical knowledge / discovered tools.
    pub tech: f32,
    /// 0..1 sickness or injury burden.
    pub sickness: f32,
    /// 0..1 physical health; low values add to the sickness burden.
    pub health: f32,
    pub has_tool: bool,
    /// 0..1 strength of the current work/study/build activity.
    pub work: f32,
    /// 0..1 strength of the current rest activity.
    pub rest: f32,
    /// 0..1 closeness to home.
    pub home: f32,
}

impl Default for LivedState {
    fn default() -> Self {
        Self {
            id: 0,
            tick: 0,
            energy: 0.8,
            food: 0.6,
            predator: 0.0,
            social_need: 0.2,
            hazard: 0.0,
            kin: 0.0,
            tech: 0.0,
            sickness: 0.0,
            health: 1.0,
            has_tool: false,
            work: 0.0,
            rest: 0.0,
            home: 0.0,
        }
    }
}

impl LivedState {
    #[inline]
    fn unit(value: f32) -> f32 {
        if value.is_finite() {
            value.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    #[inline]
    fn signed(value: f32) -> i16 {
        (value.clamp(-1.0, 1.0) * 1000.0) as i16
    }

    #[inline]
    fn illness(self) -> f32 {
        Self::unit(self.sickness.max(1.0 - Self::unit(self.health)))
    }

    /// Urgency of every topic, in [`Topic::ALL`] order. Only real state feeds
    /// these scores; a peaceful map therefore gives danger a near-zero score
    /// instead of letting an absent hazard dominate.
    pub fn scores(self) -> [f32; 7] {
        let energy = Self::unit(self.energy);
        let food = Self::unit(self.food);
        let predator = Self::unit(self.predator);
        let social = Self::unit(self.social_need);
        let hazard = Self::unit(self.hazard);
        let kin = Self::unit(self.kin);
        let tech = Self::unit(self.tech);
        let illness = self.illness();
        let work = Self::unit(self.work);
        let rest = Self::unit(self.rest);
        let home = Self::unit(self.home);
        [
            (0.85 * (1.0 - energy) + 0.35 * (1.0 - food)).clamp(0.0, 1.0),
            (0.90 * social + 0.18 * (1.0 - kin)).clamp(0.0, 1.0),
            (0.85 * work + 0.20 * tech + if self.has_tool { 0.10 } else { 0.0 })
                .clamp(0.0, 1.0),
            (1.05 * hazard + 0.95 * predator).clamp(0.0, 1.0),
            (1.05 * illness).clamp(0.0, 1.0),
            (0.90 * (1.0 - energy) + 0.60 * rest).clamp(0.0, 1.0),
            (0.30 * home + 0.12 * rest).clamp(0.0, 1.0),
        ]
    }

    /// Deterministic topic choice. `seed` and the citizen's stable id spread
    /// near-ties so a crowd does not all repeat the same meaning, while a
    /// genuinely urgent need still wins over the jitter.
    pub fn select_topic(self, seed: u64) -> Topic {
        let scores = self.scores();
        let mut best = Topic::Hunger;
        let mut best_score = f32::NEG_INFINITY;
        for (i, topic) in Topic::ALL.iter().copied().enumerate() {
            if scores[i] <= 0.0 {
                continue;
            }
            let jitter = topic_jitter(seed, self.id, self.tick, i) * TOPIC_JITTER;
            let score = scores[i] + jitter;
            if score > best_score {
                best_score = score;
                best = topic;
            }
        }
        best
    }

    /// Context vector for the strongest lived topic, or the unfocused lived
    /// context when no need is strong enough to talk about.
    pub fn context(self, seed: u64) -> ContextVec {
        let topic = self.select_topic(seed);
        let strength = self.scores()[topic.index()];
        if strength < TOPIC_MIN_STRENGTH {
            return self.real_context();
        }
        self.context_for_score(topic, strength)
    }

    /// Context vector for an explicitly chosen topic. Public so tests and
    /// inspection tools can compare topics without depending on jitter.
    pub fn context_for(self, topic: Topic) -> ContextVec {
        let strength = self.scores()[topic.index()];
        if strength < TOPIC_MIN_STRENGTH {
            return self.real_context();
        }
        self.context_for_score(topic, strength)
    }

    /// Unfocused context: every axis is real, but an absent hazard or predator
    /// is capped so a peaceful map cannot swamp the other axes.
    pub fn real_context(self) -> ContextVec {
        let energy = Self::unit(self.energy);
        let food = Self::unit(self.food);
        let predator = Self::unit(self.predator);
        let social = Self::unit(self.social_need);
        let hazard = Self::unit(self.hazard);
        let kin = Self::unit(self.kin);
        let tech = Self::unit(self.tech);
        let illness = self.illness();
        let mut v = [
            Self::signed(energy * 2.0 - 1.0),
            Self::signed(food * 2.0 - 1.0),
            // Absence of a threat, tool or illness is neutral, not a maximal
            // low value. Only a focused topic may claim the low pole.
            Self::signed(predator),
            Self::signed(social * 2.0 - 1.0),
            Self::signed(hazard),
            Self::signed(kin * 2.0 - 1.0),
            Self::signed(tech),
            Self::signed(illness),
        ];
        v[2] = v[2].clamp(0, HAZARD_REAL_CAP);
        v[4] = v[4].clamp(0, HAZARD_REAL_CAP);
        ContextVec::new(v)
    }

    fn context_for_score(self, topic: Topic, strength: f32) -> ContextVec {
        let energy = Self::unit(self.energy);
        let food = Self::unit(self.food);
        let predator = Self::unit(self.predator);
        let social = Self::unit(self.social_need);
        let hazard = Self::unit(self.hazard);
        let kin = Self::unit(self.kin);
        let tech = Self::unit(self.tech);
        let illness = self.illness();
        let mut v = [
            Self::signed(energy * 2.0 - 1.0),
            Self::signed(food * 2.0 - 1.0),
            Self::signed(predator),
            Self::signed(social * 2.0 - 1.0),
            Self::signed(hazard),
            Self::signed(kin * 2.0 - 1.0),
            Self::signed(tech),
            Self::signed(illness),
        ];
        v[2] = v[2].clamp(0, HAZARD_REAL_CAP);
        v[4] = v[4].clamp(0, HAZARD_REAL_CAP);

        let strength = if strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let anchor = TOPIC_ANCHOR_MIN
            + ((TOPIC_ANCHOR_MAX - TOPIC_ANCHOR_MIN) as f32 * strength) as i16;
        let other_cap = (anchor as f32 * TOPIC_OTHER_RATIO) as i16;
        for value in &mut v {
            *value = (*value).clamp(-other_cap, other_cap);
        }

        match topic {
            Topic::Hunger => v[1] = -anchor,
            Topic::Social => {
                // Social attention is either unmet company or kin who are
                // actually present. Use whichever real signal is stronger.
                if kin >= 0.5 && social < kin * 0.75 {
                    v[5] = anchor;
                    v[3] = v[3].min(other_cap);
                } else {
                    v[3] = anchor;
                    v[5] = v[5].min(other_cap);
                }
            }
            Topic::Work => {
                // A tool-user talks about tools; a worker without tools talks
                // about that absence. Both are real poles of the same axis.
                let has_real_tools = tech >= 0.35 || self.has_tool;
                v[6] = if has_real_tools { anchor } else { -anchor };
            }
            Topic::Danger => {
                // Carry the real threat that caused the topic: a predator is
                // not forced through a near-zero hazard axis.
                if predator > hazard && predator > 0.0 {
                    v[2] = anchor;
                    v[4] = v[4].min(other_cap);
                } else {
                    v[4] = anchor;
                    v[2] = v[2].min(other_cap);
                }
            }
            Topic::Health => v[7] = anchor,
            Topic::Rest => v[0] = -anchor,
            Topic::Home => {
                let safe = anchor.min(HOME_ANCHOR_MAX);
                let cap = (safe as f32 * TOPIC_OTHER_RATIO) as i16;
                for (i, value) in v.iter_mut().enumerate() {
                    *value = (*value).clamp(-cap, cap);
                    if i == 4 {
                        *value = -safe;
                    }
                }
            }
        }
        ContextVec::new(v)
    }
}

/// Deterministic -0.5..0.5 jitter. SplitMix64 keeps it stable across platforms
/// and costs no RNG stream, so adding a topic never changes the world's random
/// sequence or save format.
fn topic_jitter(seed: u64, id: u64, tick: u64, index: usize) -> f32 {
    let mut x = seed
        ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ tick.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (index as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x >> 40) as f32 / ((1u64 << 24) as f32)) - 0.5
}

#[derive(Clone, Debug)]
pub struct LexEntry {
    pub sound: SoundSeq,
    pub context: ContextVec,
    pub strength: f32,
    pub uses: u32,
    /// 0..1 evidence that this sound really refers to `context`. Raised only
    /// by grounded exposure (hearing the word while the referent is present)
    /// and lowered by contradiction or long silence.
    pub confidence: f32,
}

#[derive(Clone, Debug, Default)]
pub struct ProtoLexicon {
    pub entries: Vec<LexEntry>,
    pub invented: u64,
    pub learned: u64,
}

/// Precomputed nearest-knowledge result for one listener's grounding step.
///
/// The per-being loop used to scan a lexicon twice (sound similarity, then
/// distance). That scan is now hoisted into one batched pass per tick so an
/// optional GPU accelerator can evaluate every listener at once; the loop only
/// applies the resulting learning update.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GroundingHint {
    /// First entry whose sound is ≥80% similar, if any. When set, the listener
    /// already knows the form and no distance matching is needed.
    pub exact: Option<usize>,
    /// Nearest entry inside [`SAME_MEANING_RADIUS`], with its exact distance.
    pub same_meaning: Option<(usize, f32)>,
}

impl ProtoLexicon {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Forms strong enough that the creature can use them in production.
    /// This mirrors the strength gate in [`ProtoLexicon::say`], so a composed
    /// utterance can never contain a form the speaker does not hold.
    pub fn known_forms(&self) -> impl Iterator<Item = (usize, &LexEntry)> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.strength > 0.15)
    }

    /// Cultural transmission to a child: most of the parent's private sounds
    /// survive, but occasional phoneme drift keeps lineages from freezing.
    pub fn inherit<R: Rng>(&self, rng: &mut R) -> Self {
        let mut child = Self::new();
        for e in self.entries.iter().take(MAX_ENTRIES) {
            let mut sound = e.sound;
            if rng.gen_bool(0.10) {
                let i = rng.gen_range(0..sound.len as usize);
                sound.phones[i] = rng.gen_range(0..PHONEMES.len()) as u8;
            }
            child.entries.push(LexEntry {
                sound,
                context: e.context,
                strength: (e.strength * 0.80).max(0.20),
                uses: 0,
                confidence: (e.confidence * 0.65).max(0.05),
            });
        }
        child
    }

    /// Produce a sound for this internal context. If no learned sound fits,
    /// the creature invents one. This is the only source of new words.
    pub fn say<R: Rng>(&mut self, context: ContextVec, rng: &mut R) -> SoundSeq {
        let mut best: Option<(usize, f32)> = None;
        for (i, e) in self.entries.iter().enumerate() {
            let d = e.context.distance(context);
            if e.strength > 0.15 && d < 0.55 {
                if best.map(|(_, bd)| d < bd).unwrap_or(true) {
                    best = Some((i, d));
                }
            }
        }
        if let Some((i, d)) = best {
            let fit = (1.0 - d / 0.55).clamp(0.0, 1.0);
            let e = &mut self.entries[i];
            e.uses = e.uses.saturating_add(1);
            e.strength = (e.strength + 0.012 * fit).min(1.0);
            // Speaking a word in the situation that evoked it is practice:
            // the meaning drifts toward what the speaker is actually living,
            // and confidence grows only while the fit is real.
            e.confidence = (e.confidence + 0.02 * fit * (1.0 - e.confidence)).min(1.0);
            e.context = e.context.blend(context, 0.04 * fit);
            return e.sound;
        }
        let sound = SoundSeq::random(rng);
        // A creature that cannot express itself is also not practising its
        // old forms: unused words lose a little grounding before the new coinage
        // is added. This is language loss, not a permanent hard-coded reset.
        self.decay_grounding(1.0);
        self.entries.push(LexEntry {
            sound,
            context,
            strength: 0.35,
            uses: 0,
            confidence: 0.30,
        });
        self.invented += 1;
        self.prune();
        sound
    }

    /// Hear a sound in a context. The listener either strengthens an existing
    /// association or learns a new one if the outcome was positive.
    pub fn hear(&mut self, sound: SoundSeq, context: ContextVec, reward: f32) {
        let mut found: Option<usize> = None;
        for (i, e) in self.entries.iter().enumerate() {
            if e.sound.similarity(sound) >= 80 {
                found = Some(i);
                break;
            }
        }
        if let Some(i) = found {
            let e = &mut self.entries[i];
            if reward > 0.0 {
                e.context = e.context.blend(context, 0.12);
                e.strength = (e.strength + reward * 0.08).min(1.0);
            } else {
                e.strength = (e.strength - 0.02).max(0.0);
            }
            e.uses += 1;
        } else if reward > 0.0 {
            self.entries.push(LexEntry {
                sound,
                context,
                strength: (0.25 + reward * 0.1).min(0.8),
                uses: 1,
                confidence: (0.18 + reward * 0.10).min(0.75),
            });
            self.learned += 1;
            self.prune();
        }
    }

    /// Grounded, socially weighted learning. The listener infers meaning only
    /// from co-occurrence with the real situation vector, not from a table. The
    /// model's prestige, relationship, skill gap and age decide how faithfully
    /// the sound is copied, so variants drift and spread instead of freezing.
    ///
    /// Returns the attention weight actually applied (useful for tests and
    /// telemetry). A non-positive reward with no prior knowledge teaches
    /// nothing.
    pub fn hear_from<R: Rng>(
        &mut self,
        sound: SoundSeq,
        context: ContextVec,
        reward: f32,
        profile: SpeakerProfile,
        rng: &mut R,
    ) -> f32 {
        let hint = self.grounding_hint(sound, context);
        self.hear_from_prepared(sound, context, reward, profile, hint, rng)
    }

    /// The two lexicon scans [`hear_from`] needs, without any mutation. Used by
    /// the batched per-tick grounding pass and by `hear_from` itself.
    pub fn grounding_hint(&self, sound: SoundSeq, context: ContextVec) -> GroundingHint {
        let exact = self.exact_sound_index(sound);
        GroundingHint {
            exact,
            same_meaning: if exact.is_none() {
                self.same_meaning_index(context)
            } else {
                None
            },
        }
    }

    /// First stored form that is ≥80% similar to `sound`.
    pub fn exact_sound_index(&self, sound: SoundSeq) -> Option<usize> {
        self.entries
            .iter()
            .position(|e| e.sound.similarity(sound) >= 80)
    }

    /// Nearest stored context inside [`SAME_MEANING_RADIUS`]. Strict `<` keeps
    /// the lowest entry index on ties, matching the GPU kernel.
    pub fn same_meaning_index(&self, context: ContextVec) -> Option<(usize, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (i, e) in self.entries.iter().enumerate() {
            let d = e.context.distance(context);
            if d < SAME_MEANING_RADIUS && best.map(|(_, bd)| d < bd).unwrap_or(true) {
                best = Some((i, d));
            }
        }
        best
    }

    /// [`hear_from`] with the lexicon lookups already resolved. Results are
    /// identical; this only avoids rescanning entries when a batch pass has
    /// already done it.
    pub fn hear_from_prepared<R: Rng>(
        &mut self,
        sound: SoundSeq,
        context: ContextVec,
        reward: f32,
        profile: SpeakerProfile,
        hint: GroundingHint,
        rng: &mut R,
    ) -> f32 {
        let reward = reward.clamp(-0.5, 1.0);
        let attention = profile.attention();
        let fidelity = profile.fidelity();

        let exact = hint.exact;
        let same_meaning = hint.same_meaning;

        if let Some(i) = exact {
            if i >= self.entries.len() {
                return 0.0;
            }
            let e = &mut self.entries[i];
            e.uses = e.uses.saturating_add(1);
            if reward > 0.0 {
                let w = (0.04 + 0.16 * attention * (0.5 + reward * 0.5)).clamp(0.0, 0.26);
                e.context = e.context.blend(context, w);
                e.strength = (e.strength + reward * 0.06 * (0.4 + attention)).min(1.0);
                // Grounded evidence: only a positive, attended outcome raises
                // confidence, and it saturates instead of growing forever.
                e.confidence =
                    (e.confidence + reward * attention * (1.0 - e.confidence) * 0.30).min(1.0);
            } else {
                e.strength = (e.strength - 0.015).max(0.0);
                e.confidence = (e.confidence - 0.02 * (1.0 - attention * 0.5)).max(0.0);
            }
            return attention;
        }

        if reward <= 0.0 {
            return 0.0;
        }

        // Variant competition: the same meaning already has a different form.
        // A prestigious model can replace a learner's variant; a marginal
        // speaker cannot, so rare forms really are lost.
        if let Some((i, _)) = same_meaning {
            let incumbent = self.entries[i].confidence;
            // A well-grounded word is not replaced by a passing remark. The
            // challenger has to be attended to, and a child still yields more
            // readily than an adult who has used the old form for a long time.
            let pull = (0.12
                + 0.55 * profile.prestige.clamp(0.0, 1.0)
                + 0.28 * reward.max(0.0))
                * attention
                + if profile.child { 0.18 } else { 0.0 };
            let gate = incumbent * if profile.child { 0.45 } else { 0.70 };
            if pull > gate && rng.gen_bool(pull.clamp(0.05, 0.90) as f64) {
                let adopt = if rng.gen_bool(((1.0 - fidelity) * 0.45) as f64) {
                    sound.mutated(rng)
                } else {
                    sound
                };
                let e = &mut self.entries[i];
                e.sound = adopt;
                e.context = e.context.blend(context, 0.10);
                e.strength = (e.strength + 0.05).min(1.0);
                e.confidence = (e.confidence + 0.07 * attention).min(1.0);
                e.uses = e.uses.saturating_add(1);
            } else {
                let e = &mut self.entries[i];
                e.uses = e.uses.saturating_add(1);
                e.context = e.context.blend(context, 0.03 * attention);
                e.confidence = (e.confidence + 0.01 * attention * (1.0 - e.confidence)).min(1.0);
            }
            return attention;
        }

        // New word: imitation error is likelier when attention/fidelity is low.
        let learned = if rng.gen_bool(((1.0 - fidelity) * 0.45).clamp(0.0, 0.45) as f64) {
            sound.mutated(rng)
        } else {
            sound
        };
        self.entries.push(LexEntry {
            sound: learned,
            context,
            strength: (0.22 + reward * attention * 0.25).min(0.75),
            uses: 1,
            confidence: (0.10 + reward * attention * 0.30).min(0.75),
        });
        self.learned += 1;
        self.prune();
        attention
    }

    /// Confidence that `sound` refers to its stored context, as this creature
    /// understands it.
    pub fn confidence_for(&self, sound: SoundSeq) -> f32 {
        self.entries
            .iter()
            .filter(|e| e.sound.similarity(sound) >= 80)
            .map(|e| e.confidence)
            .fold(0.0, f32::max)
    }

    /// Long silence. Unused words lose grounding and are eventually forgotten;
    /// the creature can re-invent a form later, which is rediscovery rather
    /// than a permanent hard-coded loss.
    pub fn decay_grounding(&mut self, dt_days: f32) {
        let d = dt_days.clamp(0.0, 30.0);
        if d <= 0.0 {
            return;
        }
        let conf_keep = (1.0 - 0.010 * d).clamp(0.55, 1.0);
        let str_keep = (1.0 - 0.004 * d).clamp(0.75, 1.0);
        for e in &mut self.entries {
            e.confidence = (e.confidence * conf_keep).clamp(0.0, 1.0);
            e.strength = (e.strength * str_keep).clamp(0.0, 1.0);
        }
        self.entries
            .retain(|e| e.strength > 0.05 || e.confidence > 0.04);
        self.prune();
    }

    /// Approximate meaning for an observer, or None if the sound is unknown.
    pub fn nearest(&self, sound: SoundSeq) -> Option<ContextVec> {
        self.entries
            .iter()
            .filter(|e| e.sound.similarity(sound) >= 60)
            .max_by(|a, b| a.strength.total_cmp(&b.strength))
            .map(|e| e.context)
    }

    fn prune(&mut self) {
        // Insertion happens once per heard word; a full sort of the lexicon on
        // every overflow was the expensive part. Keeping the strongest
        // `MAX_ENTRIES` only needs the weakest row, so remove that (the last
        // minimum, matching the stable sort's tie-break) until the cap holds.
        while self.entries.len() > MAX_ENTRIES {
            let mut worst = 0usize;
            for (index, entry) in self.entries.iter().enumerate() {
                if entry.strength <= self.entries[worst].strength {
                    worst = index;
                }
            }
            self.entries.swap_remove(worst);
        }
    }
}

/// One real sound form held by one or more citizens.
///
/// Forms are deduplicated by exact identity (`SoundSeq::text`). Near-identical
/// forms deliberately stay separate: they are dialect variants, not duplicates.
#[derive(Clone, Debug, PartialEq)]
pub struct WordSpread {
    pub sound: SoundSeq,
    /// Distinct citizens whose lexicons contain this exact form.
    pub speakers: usize,
    /// Sum of the real `LexEntry::uses` counters for this form.
    pub uses: u32,
    /// Mean stated confidence across the matching entries.
    pub mean_confidence: f32,
}

/// A cluster of entries whose stored contexts are within
/// [`SAME_MEANING_RADIUS`] of the cluster's first context.
#[derive(Clone, Debug, PartialEq)]
pub struct MeaningSpread {
    /// The first real context that founded this cluster.
    pub context: ContextVec,
    /// Distinct citizens holding at least one entry in this meaning.
    pub speakers: usize,
    /// Sum of the real `LexEntry::uses` counters in this meaning.
    pub uses: u32,
    /// Mean stated confidence across the matching entries.
    pub mean_confidence: f32,
    /// Distinct forms, sorted by uses (descending), then speakers, then form.
    /// The first element is the leading form.
    pub variants: Vec<WordSpread>,
}

impl MeaningSpread {
    /// The leading variant, or `None` for an empty cluster.
    pub fn top_form(&self) -> Option<&WordSpread> {
        self.variants.first()
    }

    /// Share of this meaning's recorded uses that went to the leading form.
    /// `None` when the meaning has never been used.
    pub fn top_form_share(&self) -> Option<f32> {
        let top = self.variants.first()?;
        if self.uses == 0 {
            return None;
        }
        Some(top.uses as f32 / self.uses as f32)
    }

    /// Alternative forms beside the leading form.
    pub fn dialect_variants(&self) -> usize {
        self.variants.len().saturating_sub(1)
    }
}

/// Read-only vocabulary-spread metrics over a bounded sample of the supplied
/// lexicons. No global vocabulary is created and the simulation is untouched.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VocabularySpread {
    /// Citizens offered to [`VocabularySpread::analyze`].
    pub citizens_total: usize,
    /// Citizens actually sampled; equal to `citizens_total` below the cap.
    pub citizens_sampled: usize,
    /// Real lexicon entries inspected.
    pub entries: usize,
    /// Entries that had no free meaning cluster after the cap was reached.
    pub unclustered_entries: usize,
    /// Meaning clusters, sorted by uses (descending), then speakers, then context.
    pub meanings: Vec<MeaningSpread>,
    /// All exact forms held across the sample, sorted by uses then speakers.
    pub words: Vec<WordSpread>,
    /// Forms held by exactly one citizen.
    pub private_words: usize,
    /// Forms held by [`SPREAD_SHARED_SPEAKERS`] or more citizens.
    pub shared_words: usize,
    /// Meanings with more than one distinct form.
    pub dialect_meanings: usize,
    /// Extra forms beside the leading form, summed over all meanings.
    pub dialect_variants: usize,
    /// Shares of recorded uses on each meaning's leading form, pooled over
    /// all meanings. `None` until some analysed word has been used.
    pub convergence: Option<f32>,
    /// Uses-weighted mean confidence of the leading forms. `None` without uses.
    pub top_form_confidence: Option<f32>,
    /// Mean stated confidence of every analysed entry.
    pub mean_confidence: f32,
}

impl VocabularySpread {
    /// Measure how far invented forms have spread. The pass is bounded by
    /// [`SPREAD_MAX_CITIZENS`], [`SPREAD_MAX_ENTRIES`] and
    /// [`SPREAD_MAX_MEANINGS`], so it is safe to call from the inspector on a
    /// population of thousands. Citizen sampling uses a deterministic stride,
    /// and all output vectors have a deterministic total order.
    pub fn analyze(lexicons: &[ProtoLexicon]) -> Self {
        let mut out = Self {
            citizens_total: lexicons.len(),
            ..Self::default()
        };
        if lexicons.is_empty() {
            return out;
        }

        out.citizens_sampled = lexicons.len().min(SPREAD_MAX_CITIZENS);
        let entry_share = (SPREAD_MAX_ENTRIES / out.citizens_sampled.max(1)).max(1);

        let mut words: Vec<WordAccum> = Vec::new();
        let mut word_index: HashMap<String, usize> = HashMap::new();
        let mut meanings: Vec<MeaningAccum> = Vec::new();
        let mut confidence_sum = 0.0f64;

        for k in 0..out.citizens_sampled {
            // Even stride over the active slice: both ends of a large
            // population are represented, and the result is deterministic.
            let citizen = if out.citizens_sampled == lexicons.len() {
                k
            } else {
                k * lexicons.len() / out.citizens_sampled
            };
            for entry in lexicons[citizen].entries.iter().take(entry_share) {
                out.entries += 1;
                let confidence = if entry.confidence.is_finite() {
                    entry.confidence.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                confidence_sum += confidence as f64;

                let sound = entry.sound;
                let key = sound.text();
                let word_idx = match word_index.get(&key) {
                    Some(&idx) => idx,
                    None => {
                        words.push(WordAccum::new(sound));
                        let idx = words.len() - 1;
                        word_index.insert(key, idx);
                        idx
                    }
                };
                words[word_idx].observe(citizen, entry.uses, confidence);

                // Meaning groups are anchored on a real observed context. A
                // strict `<` keeps the lowest cluster index on ties.
                let mut best: Option<(usize, f32)> = None;
                for (idx, group) in meanings.iter().enumerate() {
                    let distance = group.context.distance(entry.context);
                    if distance < SAME_MEANING_RADIUS
                        && best.map(|(_, best_d)| distance < best_d).unwrap_or(true)
                    {
                        best = Some((idx, distance));
                    }
                }
                let group_idx = if let Some((idx, _)) = best {
                    idx
                } else if meanings.len() < SPREAD_MAX_MEANINGS {
                    meanings.push(MeaningAccum::new(entry.context));
                    meanings.len() - 1
                } else {
                    out.unclustered_entries += 1;
                    continue;
                };
                meanings[group_idx].observe(citizen, sound, entry.uses, confidence);
            }
        }

        out.mean_confidence = if out.entries == 0 {
            0.0
        } else {
            (confidence_sum / out.entries as f64) as f32
        };

        words.sort_by(word_order);
        out.words = words.into_iter().map(WordAccum::finish).collect();
        out.private_words = out.words.iter().filter(|w| w.speakers == 1).count();
        out.shared_words = out
            .words
            .iter()
            .filter(|w| w.speakers >= SPREAD_SHARED_SPEAKERS)
            .count();

        meanings.sort_by(|a, b| {
            b.uses
                .cmp(&a.uses)
                .then_with(|| b.speakers.cmp(&a.speakers))
                .then_with(|| a.context.v.cmp(&b.context.v))
        });
        out.meanings = meanings.into_iter().map(MeaningAccum::finish).collect();
        out.dialect_meanings = out
            .meanings
            .iter()
            .filter(|meaning| meaning.variants.len() > 1)
            .count();
        out.dialect_variants = out
            .meanings
            .iter()
            .map(MeaningSpread::dialect_variants)
            .sum();

        let mut total_uses = 0u64;
        let mut top_uses = 0u64;
        let mut confidence_weight = 0u64;
        let mut confidence_total = 0.0f64;
        for meaning in &out.meanings {
            total_uses += meaning.uses as u64;
            if let Some(top) = meaning.variants.first() {
                top_uses += top.uses as u64;
                let weight = top.uses as u64;
                if weight > 0 {
                    confidence_weight += weight;
                    confidence_total += top.mean_confidence as f64 * weight as f64;
                }
            }
        }
        out.convergence = if total_uses == 0 {
            None
        } else {
            Some(top_uses as f32 / total_uses as f32)
        };
        out.top_form_confidence = if confidence_weight == 0 {
            None
        } else {
            Some((confidence_total / confidence_weight as f64) as f32)
        };
        out
    }
}

struct WordAccum {
    sound: SoundSeq,
    last_speaker: Option<usize>,
    speakers: usize,
    uses: u32,
    confidence_sum: f64,
    entries: u32,
}

impl WordAccum {
    fn new(sound: SoundSeq) -> Self {
        Self {
            sound,
            last_speaker: None,
            speakers: 0,
            uses: 0,
            confidence_sum: 0.0,
            entries: 0,
        }
    }

    fn observe(&mut self, citizen: usize, uses: u32, confidence: f32) {
        if self.last_speaker != Some(citizen) {
            self.last_speaker = Some(citizen);
            self.speakers += 1;
        }
        self.uses = self.uses.saturating_add(uses);
        self.confidence_sum += confidence as f64;
        self.entries = self.entries.saturating_add(1);
    }

    fn finish(self) -> WordSpread {
        WordSpread {
            sound: self.sound,
            speakers: self.speakers,
            uses: self.uses,
            mean_confidence: if self.entries == 0 {
                0.0
            } else {
                (self.confidence_sum / self.entries as f64) as f32
            },
        }
    }
}

fn word_order(a: &WordAccum, b: &WordAccum) -> Ordering {
    b.uses
        .cmp(&a.uses)
        .then_with(|| b.speakers.cmp(&a.speakers))
        .then_with(|| a.sound.len.cmp(&b.sound.len))
        .then_with(|| a.sound.phones.cmp(&b.sound.phones))
}

struct MeaningAccum {
    context: ContextVec,
    last_speaker: Option<usize>,
    speakers: usize,
    uses: u32,
    confidence_sum: f64,
    entries: u32,
    variants: Vec<WordAccum>,
    variant_index: HashMap<String, usize>,
}

impl MeaningAccum {
    fn new(context: ContextVec) -> Self {
        Self {
            context,
            last_speaker: None,
            speakers: 0,
            uses: 0,
            confidence_sum: 0.0,
            entries: 0,
            variants: Vec::new(),
            variant_index: HashMap::new(),
        }
    }

    fn observe(&mut self, citizen: usize, sound: SoundSeq, uses: u32, confidence: f32) {
        if self.last_speaker != Some(citizen) {
            self.last_speaker = Some(citizen);
            self.speakers += 1;
        }
        self.uses = self.uses.saturating_add(uses);
        self.confidence_sum += confidence as f64;
        self.entries = self.entries.saturating_add(1);

        let key = sound.text();
        let variant_idx = match self.variant_index.get(&key) {
            Some(&idx) => idx,
            None => {
                self.variants.push(WordAccum::new(sound));
                let idx = self.variants.len() - 1;
                self.variant_index.insert(key, idx);
                idx
            }
        };
        self.variants[variant_idx].observe(citizen, uses, confidence);
    }

    fn finish(mut self) -> MeaningSpread {
        self.variants.sort_by(word_order);
        MeaningSpread {
            context: self.context,
            speakers: self.speakers,
            uses: self.uses,
            mean_confidence: if self.entries == 0 {
                0.0
            } else {
                (self.confidence_sum / self.entries as f64) as f32
            },
            variants: self.variants.into_iter().map(WordAccum::finish).collect(),
        }
    }
}

/// Batched per-tick grounding pass.
///
/// `sounds[i]`/`queries[i]` describe listener `i` (both `None` when the being
/// is not hearing anyone this tick). Every pending listener's private lexicon
/// is flattened into one contiguous entry array and matched in a single batch
/// through [`gpu::Accelerator`], which routes to the GPU only when the batch
/// clears [`gpu::GPU_MIN_BATCH_PAIRS`] and an adapter is enabled; otherwise the
/// identical CPU kernel runs.
///
/// The returned hints are exactly what [`ProtoLexicon::grounding_hint`] would
/// return. The winning distance is recomputed on the CPU and the radius gate is
/// re-applied, so a GPU rounding difference can never flip the
/// "same meaning" decision; only a near-tie between two entries can change
/// *which* entry wins, within [`gpu::PARITY_TOLERANCE`].
pub fn grounding_hints(
    lexicons: &[ProtoLexicon],
    sounds: &[Option<SoundSeq>],
    queries: &[Option<ContextVec>],
    accel: &mut gpu::Accelerator,
) -> Vec<GroundingHint> {
    let n = lexicons.len().min(sounds.len()).min(queries.len());
    let mut hints = vec![GroundingHint::default(); n];

    // Sound lookups are cheap but independent per listener; do them in
    // parallel, then keep the deterministic row order for the batch below.
    let exact_scan: Vec<(Option<usize>, bool)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (Some(sound), Some(_)) = (sounds[i], queries[i]) else {
                return (None, false);
            };
            let exact = lexicons[i].exact_sound_index(sound);
            let pending = exact.is_none() && !lexicons[i].entries.is_empty();
            (exact, pending)
        })
        .collect();
    let mut pending: Vec<usize> = Vec::new();
    for (i, (exact, wants)) in exact_scan.into_iter().enumerate() {
        hints[i].exact = exact;
        if wants {
            pending.push(i);
        }
    }
    if pending.is_empty() {
        return hints;
    }

    // Without an enabled accelerator, use the per-lexicon CPU scan directly:
    // zero flattening cost and bit-identical to `hear_from`.
    if !accel.is_enabled() {
        // Each listener scans only its own lexicon, so this independent work
        // parallelizes without changing the result or the RNG stream.
        let matches: Vec<Option<(usize, f32)>> = pending
            .par_iter()
            .map(|&i| lexicons[i].same_meaning_index(queries[i].unwrap()))
            .collect();
        for (&i, meaning) in pending.iter().zip(matches) {
            hints[i].same_meaning = meaning;
        }
        return hints;
    }

    let mut entries: Vec<[i16; CONTEXT_DIM]> = Vec::new();
    let mut starts: Vec<u32> = Vec::with_capacity(pending.len());
    let mut lens: Vec<u32> = Vec::with_capacity(pending.len());
    let mut batch_queries: Vec<[i16; CONTEXT_DIM]> = Vec::with_capacity(pending.len());
    for &i in &pending {
        starts.push(entries.len() as u32);
        lens.push(lexicons[i].entries.len() as u32);
        entries.extend(lexicons[i].entries.iter().map(|e| e.context.v));
        batch_queries.push(queries[i].unwrap().v);
    }

    let matches = accel.nearest_matches_ranged(&batch_queries, &entries, &starts, &lens);
    for (k, &i) in pending.iter().enumerate() {
        let Some(m) = matches.get(k) else { continue };
        let start = starts[k] as usize;
        let end = start.saturating_add(lens[k] as usize).min(entries.len());
        let idx = m.index as usize;
        if idx < start || idx >= end {
            continue;
        }
        let ctx = queries[i].unwrap();
        // Recompute exactly so the radius gate is decided in CPU precision.
        let dist = lexicons[i].entries[idx - start].context.distance(ctx);
        if dist < SAME_MEANING_RADIUS {
            hints[i].same_meaning = Some((idx - start, dist));
        } else if accel.last_route == gpu::BatchRoute::Gpu {
            // Borderline GPU result: redo this one query exactly on the CPU so
            // an approximate distance cannot suppress a real same-meaning hit.
            hints[i].same_meaning = lexicons[i].same_meaning_index(ctx);
        }
    }
    hints
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn creatures_invent_and_learn_open_sounds() {
        let mut rng = StdRng::seed_from_u64(5);
        let ctx = ContextVec::new([100, 0, -50, 20, 0, 0, 0, 0]);
        let mut speaker = ProtoLexicon::new();
        let mut listener = ProtoLexicon::new();
        let word = speaker.say(ctx, &mut rng);
        assert!(!word.text().is_empty());
        assert_eq!(listener.len(), 0);
        listener.hear(word, ctx, 1.0);
        assert_eq!(listener.len(), 1);
        assert!(listener.nearest(word).is_some());
    }

    #[test]
    fn written_sound_symbols_stay_inside_the_phoneme_inventory() {
        let seq = SoundSeq::from_word(0xAB);
        assert_eq!(seq.len, 2);
        assert!(seq.phones[0] < PHONEMES.len() as u8);
        assert!(seq.phones[1] < PHONEMES.len() as u8);
        assert!(!seq.text().is_empty());
    }

    #[test]
    fn two_creatures_converge_on_the_same_invented_sound() {
        let mut rng = StdRng::seed_from_u64(17);
        let ctx = ContextVec::new([420, 700, -600, 200, -800, 300, -150, -900]);
        let mut speaker = ProtoLexicon::new();
        let mut listener = ProtoLexicon::new();

        let invented = speaker.say(ctx, &mut rng);
        for _ in 0..8 {
            listener.hear(invented, ctx, 1.0);
        }

        let reply = listener.say(ctx, &mut rng);
        assert_eq!(
            reply.text(),
            invented.text(),
            "listener should reuse the grounded sound"
        );
        assert!(speaker.nearest(reply).is_some());
        assert!(listener.nearest(invented).is_some());
    }

    #[test]
    fn unknown_sound_has_no_human_translation() {
        let mut rng = StdRng::seed_from_u64(23);
        let mut lex = ProtoLexicon::new();
        let ctx = ContextVec::new([-900, -500, 800, 0, 0, 0, 0, 0]);
        let known = lex.say(ctx, &mut rng);
        assert!(lex.nearest(known).is_some());

        let mut unknown = known;
        // Make every phoneme different so the similarity gate cannot match.
        for p in unknown.phones.iter_mut().take(unknown.len as usize) {
            *p = (*p + 5) % PHONEMES.len() as u8;
        }
        assert!(lex.nearest(unknown).is_none());
    }

    #[test]
    fn invented_language_is_bounded() {
        let mut rng = StdRng::seed_from_u64(6);
        let mut lex = ProtoLexicon::new();
        for i in 0..500 {
            let ctx = ContextVec::new([i as i16 % 100, 0, 0, 0, 0, 0, 0, 0]);
            let _ = lex.say(ctx, &mut rng);
        }
        assert!(lex.len() <= MAX_ENTRIES);
        for i in 0..500 {
            let sound = SoundSeq::random(&mut rng);
            let ctx = ContextVec::new([0, i as i16 % 100, 0, 0, 0, 0, 0, 0]);
            lex.hear(sound, ctx, 0.8);
        }
        assert!(lex.len() <= MAX_ENTRIES);
    }

    fn grounded_profile() -> SpeakerProfile {
        SpeakerProfile {
            prestige: 0.85,
            skill_gap: 0.6,
            closeness: 0.9,
            child: false,
        }
    }

    #[test]
    fn context_describe_is_plain_language() {
        assert_eq!(
            ContextVec::new([0, -800, 0, 0, 0, 0, 0, 0]).describe(),
            "hungry"
        );
        assert_eq!(
            ContextVec::new([0, 900, 0, 0, 0, 0, 0, 0]).describe(),
            "full belly"
        );
        assert_eq!(
            ContextVec::new([0, 0, 0, 0, 0, 0, 0, 0]).describe(),
            "everyday mood"
        );
    }

    #[test]
    fn context_describe_names_both_poles() {
        let cases: [([i16; CONTEXT_DIM], &str); 14] = [
            ([0, 0, 900, 0, 0, 0, 0, 0], "predator nearby"),
            ([0, 0, -900, 0, 0, 0, 0, 0], "feels safe"),
            ([0, 0, 0, 900, 0, 0, 0, 0], "wants company"),
            ([0, 0, 0, -900, 0, 0, 0, 0], "not lonely"),
            ([0, 0, 0, 0, 900, 0, 0, 0], "in danger"),
            ([0, 0, 0, 0, -900, 0, 0, 0], "safe ground"),
            ([0, 0, 0, 0, 0, 900, 0, 0], "kin nearby"),
            ([0, 0, 0, 0, 0, -900, 0, 0], "alone"),
            ([0, 0, 0, 0, 0, 0, 900, 0], "tools"),
            ([0, 0, 0, 0, 0, 0, -900, 0], "no tools"),
            ([0, 0, 0, 0, 0, 0, 0, 900], "sick"),
            ([0, 0, 0, 0, 0, 0, 0, -900], "healthy"),
            ([-900, 0, 0, 0, 0, 0, 0, 0], "tired"),
            ([900, 0, 0, 0, 0, 0, 0, 0], "restless"),
        ];
        for (v, phrase) in cases {
            let text = ContextVec::new(v).describe();
            assert!(
                text.contains(phrase),
                "expected {phrase:?} in {text:?} for {v:?}"
            );
        }
    }

    fn lived_state(topic: Topic) -> LivedState {
        let calm = LivedState {
            id: 9,
            tick: 11,
            energy: 0.90,
            food: 0.90,
            social_need: 0.0,
            kin: 1.0,
            ..LivedState::default()
        };
        match topic {
            Topic::Hunger => LivedState {
                energy: 0.10,
                food: 0.10,
                ..calm
            },
            Topic::Social => LivedState {
                social_need: 0.95,
                kin: 0.0,
                ..calm
            },
            Topic::Work => LivedState {
                work: 0.95,
                tech: 0.70,
                has_tool: true,
                ..calm
            },
            Topic::Danger => LivedState {
                hazard: 0.90,
                predator: 0.20,
                ..calm
            },
            Topic::Health => LivedState {
                sickness: 0.95,
                health: 0.30,
                ..calm
            },
            Topic::Rest => LivedState {
                energy: 0.15,
                food: 0.90,
                rest: 1.0,
                ..calm
            },
            Topic::Home => LivedState { home: 1.0, ..calm },
        }
    }

    #[test]
    fn lived_topics_follow_strong_real_needs() {
        for topic in Topic::ALL {
            assert_eq!(
                lived_state(topic).select_topic(7),
                topic,
                "{} should win its own scenario",
                topic.name()
            );
        }
    }

    #[test]
    fn social_topic_can_name_present_kin() {
        let state = LivedState {
            social_need: 0.40,
            kin: 1.0,
            ..LivedState::default()
        };
        let text = state.context_for(Topic::Social).describe();
        assert!(text.contains("kin nearby"), "expected kin focus, got {text:?}");
    }

    #[test]
    fn lived_topics_produce_distinct_english_meanings() {
        let meanings: Vec<String> = Topic::ALL
            .iter()
            .map(|&topic| lived_state(topic).context(13).describe())
            .collect();
        for phrase in [
            "hungry",
            "wants company",
            "tools at hand",
            "in danger",
            "sick",
            "tired",
            "safe ground",
        ] {
            assert!(
                meanings.iter().any(|meaning| meaning.contains(phrase)),
                "missing {phrase:?} in {meanings:?}"
            );
        }
        let unique: std::collections::BTreeSet<&String> = meanings.iter().collect();
        assert!(
            unique.len() >= 5,
            "topics collapsed onto too few meanings: {meanings:?}"
        );
    }

    #[test]
    fn near_zero_hazard_cannot_swamp_a_peaceful_map() {
        let peaceful = LivedState {
            id: 4,
            tick: 9,
            energy: 0.82,
            food: 0.68,
            social_need: 0.52,
            kin: 0.15,
            hazard: 0.0,
            predator: 0.0,
            tech: 0.15,
            ..LivedState::default()
        };
        for seed in 0..128 {
            let ctx = peaceful.context(seed);
            assert!(
                ctx.v[4].abs() <= HAZARD_REAL_CAP,
                "hazard escaped its peaceful clamp: {:?}",
                ctx.v
            );
            assert_ne!(
                ctx.dominant_axis().0,
                4,
                "zero hazard dominated a lived topic: {} {:?}",
                ctx.describe(),
                ctx.v
            );
            assert_ne!(
                ctx.describe(),
                "safe ground",
                "a peaceful map must not always talk about safety: {:?}",
                ctx.v
            );
        }
        let raw = peaceful.real_context();
        assert!(raw.v[4] <= HAZARD_REAL_CAP);
        assert_ne!(raw.dominant_axis().0, 4);
    }

    #[test]
    fn topic_selection_is_deterministic_and_bounded() {
        let near_tie = LivedState {
            id: 3,
            tick: 5,
            energy: 0.55,
            food: 0.55,
            social_need: 0.55,
            kin: 0.30,
            hazard: 0.15,
            predator: 0.0,
            tech: 0.10,
            sickness: 0.0,
            health: 1.0,
            has_tool: false,
            work: 0.30,
            rest: 0.0,
            home: 0.40,
        };
        for seed in [0, 1, 42, 7_777] {
            assert_eq!(near_tie.select_topic(seed), near_tie.select_topic(seed));
            assert_eq!(near_tie.context(seed), near_tie.context(seed));
        }

        let by_id: std::collections::BTreeSet<Topic> = (0..128)
            .map(|id| LivedState { id, ..near_tie }.select_topic(1))
            .collect();
        assert!(
            by_id.len() > 1,
            "id jitter should break a near-tie: {by_id:?}"
        );
        let by_seed: std::collections::BTreeSet<Topic> = (0..128)
            .map(|seed| near_tie.select_topic(seed))
            .collect();
        assert!(
            by_seed.len() > 1,
            "seed jitter should break a near-tie: {by_seed:?}"
        );

        for topic in Topic::ALL {
            let state = lived_state(topic);
            for seed in 0..32 {
                let ctx = state.context(seed);
                assert!(
                    ctx.v.iter().all(|value| (-1000..=1000).contains(value)),
                    "{} escaped the context bounds: {:?}",
                    topic.name(),
                    ctx.v
                );
            }
        }
    }

    #[test]
    fn a_population_lexicon_covers_several_lived_meanings() {
        let mut rng = StdRng::seed_from_u64(404);
        let mut top_meanings = std::collections::BTreeSet::new();
        for topic in Topic::ALL {
            let mut lex = ProtoLexicon::new();
            for tick in 0..12u64 {
                let state = LivedState {
                    id: topic as u64 + 1,
                    tick,
                    ..lived_state(topic)
                };
                let _ = lex.say(state.context(0x51AD), &mut rng);
            }
            let strongest = lex
                .entries
                .iter()
                .max_by(|a, b| {
                    a.uses
                        .cmp(&b.uses)
                        .then_with(|| a.strength.total_cmp(&b.strength))
                })
                .expect("topic should invent a sound");
            top_meanings.insert(strongest.context.describe());
        }
        assert!(
            top_meanings.len() >= 5,
            "a lived population collapsed onto one meaning: {top_meanings:?}"
        );
        for phrase in ["hungry", "wants company", "tools", "danger", "sick"] {
            assert!(
                top_meanings.iter().any(|meaning| meaning.contains(phrase)),
                "missing {phrase:?} in the aggregated lexicon: {top_meanings:?}"
            );
        }
    }

    #[test]
    fn meaning_confidence_rises_with_grounded_exposure_and_fades_without_it() {
        use rand::Rng;
        let mut rng = StdRng::seed_from_u64(31);
        let ctx = ContextVec::new([500, 700, -200, 100, 0, 300, 0, 0]);
        let mut lex = ProtoLexicon::new();
        let word = lex.say(ctx, &mut rng);
        let before = lex.confidence_for(word);

        for _ in 0..24 {
            lex.hear_from(word, ctx, 1.0, grounded_profile(), &mut rng);
        }
        let after = lex.confidence_for(word);
        assert!(
            after > before + 0.15,
            "grounded exposure must raise confidence: {before} -> {after}"
        );

        // Silence: no referent, no teaching, so the association fades.
        for _ in 0..6 {
            lex.decay_grounding(30.0);
        }
        let faded = lex.confidence_for(word);
        assert!(
            faded < after * 0.6,
            "confidence must decay without grounded exposure: {after} -> {faded}"
        );
        let _ = rng.gen_bool(1.0);
    }

    #[test]
    fn transmission_drifts_between_learners() {
        let mut rng = StdRng::seed_from_u64(77);
        let ctx = ContextVec::new([200, -300, 800, 0, 100, 0, 0, -400]);
        let mut speaker = ProtoLexicon::new();
        let word = speaker.say(ctx, &mut rng);
        // A distracted, low-status model gives learners a noisy copy.
        let profile = SpeakerProfile {
            prestige: 0.05,
            skill_gap: -0.2,
            closeness: 0.1,
            child: false,
        };
        let mut forms = std::collections::BTreeSet::new();
        for _ in 0..24 {
            let mut learner = ProtoLexicon::new();
            learner.hear_from(word, ctx, 1.0, profile, &mut rng);
            forms.insert(learner.entries[0].sound.text());
        }
        assert!(
            forms.len() > 1,
            "low-fidelity imitation should produce more than one variant"
        );
    }

    #[test]
    fn prestige_bias_spreads_a_successful_speakers_variant() {
        use rand::Rng;
        let mut rng = StdRng::seed_from_u64(101);
        let ctx = ContextVec::new([750, 650, -500, 400, 0, 0, 0, 0]);
        let mut base = ProtoLexicon::new();
        let s1 = base.say(ctx, &mut rng);
        let mut s2 = s1;
        for p in s2.phones.iter_mut().take(s2.len as usize) {
            *p = (*p + 5) % PHONEMES.len() as u8;
        }

        let mut high = ProtoLexicon::new();
        let mut low = ProtoLexicon::new();
        high.hear_from(s2, ctx, 1.0, SpeakerProfile::neutral(), &mut rng);
        low.hear_from(s2, ctx, 1.0, SpeakerProfile::neutral(), &mut rng);

        let famous = SpeakerProfile {
            prestige: 0.95,
            skill_gap: 0.9,
            closeness: 0.95,
            child: false,
        };
        let marginal = SpeakerProfile {
            prestige: 0.02,
            skill_gap: 0.0,
            closeness: 0.10,
            child: false,
        };
        for _ in 0..12 {
            high.hear_from(s1, ctx, 1.0, famous, &mut rng);
            low.hear_from(s1, ctx, 1.0, marginal, &mut rng);
        }
        let high_switched = high.nearest(s1).is_some();
        let low_switched = low.nearest(s1).is_some();
        assert!(
            high_switched,
            "high-prestige speaker's variant should be adopted"
        );
        assert!(
            !low_switched,
            "a marginal speaker should not overturn an established variant"
        );
        let _ = rng.gen_bool(1.0);
    }

    #[test]
    fn fidelity_tracks_relationship_attention_and_skill_gap() {
        let close = SpeakerProfile {
            prestige: 0.8,
            skill_gap: 0.8,
            closeness: 0.9,
            child: false,
        };
        let distant = SpeakerProfile {
            prestige: 0.1,
            skill_gap: 0.0,
            closeness: 0.1,
            child: false,
        };
        assert!(close.fidelity() > distant.fidelity() + 0.25);
        assert!(close.attention() > distant.attention() + 0.25);
        // Young learners attend but copy less faithfully (over-regularization).
        let child = SpeakerProfile {
            child: true,
            ..close
        };
        assert!(child.fidelity() < close.fidelity());
    }

    #[test]
    fn grounded_lexicon_stays_bounded_over_long_runs() {
        use rand::Rng;
        let mut rng = StdRng::seed_from_u64(9);
        let mut lex = ProtoLexicon::new();
        for i in 0..8000u32 {
            let a = ((i * 37) % 2000) as i16 - 1000;
            let b = ((i * 91) % 2000) as i16 - 1000;
            let ctx = ContextVec::new([a, b, 0, 0, 0, 0, 0, 0]);
            let sound = lex.say(ctx, &mut rng);
            let profile = SpeakerProfile {
                prestige: rng.gen_range(0.0..1.0),
                skill_gap: rng.gen_range(-1.0..1.0),
                closeness: rng.gen_range(0.0..1.0),
                child: false,
            };
            lex.hear_from(sound, ctx, 0.8, profile, &mut rng);
        }
        lex.decay_grounding(5.0);
        assert!(lex.len() <= MAX_ENTRIES);
        assert!(lex.entries.iter().all(|e| e.confidence.is_finite()));
    }

    fn form(phones: &[u8]) -> SoundSeq {
        SoundSeq::from_phones(phones).expect("test form stays inside the inventory")
    }

    fn test_lexicon(entries: &[(SoundSeq, ContextVec, u32, f32)]) -> ProtoLexicon {
        let mut lex = ProtoLexicon::new();
        for &(sound, context, uses, confidence) in entries {
            lex.entries.push(LexEntry {
                sound,
                context,
                strength: 0.5,
                uses,
                confidence,
            });
        }
        lex
    }

    #[test]
    fn vocabulary_spread_counts_known_sharing() {
        let ka = form(&[5, 0]);
        let ta = form(&[6, 0]);
        let ma = form(&[7, 0]);
        let na = form(&[8, 0]);
        let a = ContextVec::new([600, 400, -300, 200, 0, 0, 0, 0]);
        let b = ContextVec::new([-700, -500, 600, 100, 0, 0, 0, 0]);
        let c = ContextVec::new([0, 0, 0, 0, 800, -800, 300, 0]);
        let lexicons = vec![
            test_lexicon(&[
                (ka, a, 2, 0.6),
                (ta, a, 1, 0.4),
                (ma, b, 2, 0.5),
                (na, c, 1, 0.3),
            ]),
            test_lexicon(&[(ka, a, 3, 0.7), (ma, b, 2, 0.6)]),
            test_lexicon(&[(ka, a, 4, 0.8), (ka, a, 1, 0.9)]),
        ];

        let spread = VocabularySpread::analyze(&lexicons);
        assert_eq!(spread.citizens_total, 3);
        assert_eq!(spread.citizens_sampled, 3);
        assert_eq!(spread.entries, 8);
        assert_eq!(spread.words.len(), 4);
        assert_eq!(spread.private_words, 2);
        assert_eq!(spread.shared_words, 1);
        assert_eq!(spread.meanings.len(), 3);
        assert_eq!(spread.dialect_meanings, 1);
        assert_eq!(spread.dialect_variants, 1);
        assert!((spread.mean_confidence - 0.6).abs() < 1e-5);

        let convergence = spread.convergence.expect("recorded uses exist");
        assert!((convergence - 15.0 / 16.0).abs() < 1e-5);

        let meaning_a = spread
            .meanings
            .iter()
            .find(|meaning| meaning.context == a)
            .expect("the shared meaning cluster exists");
        assert_eq!(meaning_a.speakers, 3);
        assert_eq!(meaning_a.uses, 11);
        assert_eq!(meaning_a.variants.len(), 2);
        assert_eq!(meaning_a.top_form().map(|word| word.sound), Some(ka));
        assert!((meaning_a.top_form_share().unwrap() - 10.0 / 11.0).abs() < 1e-5);
    }

    #[test]
    fn vocabulary_spread_counts_a_speaker_once_per_form() {
        let ka = form(&[5, 0]);
        let a = ContextVec::new([400, 0, 0, 0, 0, 0, 0, 0]);
        let b = ContextVec::new([-400, 0, 0, 0, 0, 0, 0, 0]);
        let lexicons = vec![
            test_lexicon(&[(ka, a, 2, 0.5), (ka, b, 1, 0.5)]),
            test_lexicon(&[(ka, a, 3, 0.5)]),
        ];

        let spread = VocabularySpread::analyze(&lexicons);
        assert_eq!(spread.words.len(), 1);
        assert_eq!(spread.words[0].sound, ka);
        assert_eq!(spread.words[0].speakers, 2);
        assert_eq!(spread.words[0].uses, 6);
        assert_eq!(spread.meanings.len(), 2);
        assert_eq!(spread.meanings[0].speakers, 2);
    }

    #[test]
    fn vocabulary_spread_private_and_shared_boundaries() {
        let one = form(&[5, 0]);
        let two = form(&[6, 0]);
        let three = form(&[7, 0]);
        let ctx = ContextVec::new([250, -100, 300, 0, 0, 0, 0, 0]);
        let lexicons = vec![
            test_lexicon(&[(one, ctx, 3, 0.5), (two, ctx, 2, 0.5), (three, ctx, 1, 0.5)]),
            test_lexicon(&[(two, ctx, 1, 0.5), (three, ctx, 1, 0.5)]),
            test_lexicon(&[(three, ctx, 1, 0.5)]),
        ];

        let spread = VocabularySpread::analyze(&lexicons);
        assert_eq!(spread.words.len(), 3);
        assert_eq!(spread.private_words, 1);
        assert_eq!(spread.shared_words, 1);
        // The two-speaker form is neither private nor shared.
        assert_eq!(spread.private_words + spread.shared_words, 2);
        let two_speakers = spread.words.iter().find(|word| word.sound == two).unwrap();
        assert_eq!(two_speakers.speakers, 2);
    }

    #[test]
    fn vocabulary_spread_reports_dialects_and_convergence() {
        let x = form(&[5, 0]);
        let y = form(&[6, 0]);
        let w = form(&[7, 0]);
        let z = form(&[8, 0]);
        let a = ContextVec::new([800, 100, 0, 0, 0, 0, 0, 0]);
        let b = ContextVec::new([-800, 0, 0, 0, 0, 0, 0, 0]);
        let lexicons = vec![
            test_lexicon(&[(x, a, 5, 0.8), (z, b, 1, 0.6)]),
            test_lexicon(&[(y, a, 3, 0.5)]),
            test_lexicon(&[(w, a, 2, 0.4)]),
        ];

        let spread = VocabularySpread::analyze(&lexicons);
        assert_eq!(spread.meanings.len(), 2);
        let dialect = spread
            .meanings
            .iter()
            .find(|meaning| meaning.context == a)
            .unwrap();
        assert_eq!(dialect.variants.len(), 3);
        assert_eq!(dialect.dialect_variants(), 2);
        assert_eq!(dialect.speakers, 3);
        assert_eq!(spread.dialect_meanings, 1);
        assert_eq!(spread.dialect_variants, 2);
        assert!((dialect.top_form_share().unwrap() - 0.5).abs() < 1e-5);
        assert!((spread.convergence.unwrap() - 6.0 / 11.0).abs() < 1e-5);
        assert!((spread.mean_confidence - 0.575).abs() < 1e-5);
        assert!((spread.top_form_confidence.unwrap() - 0.766_666_7).abs() < 1e-5);
    }

    #[test]
    fn vocabulary_spread_is_deterministic_and_ordered() {
        let ka = form(&[5, 0]);
        let ta = form(&[6, 0]);
        let sa = form(&[9, 0]);
        let ma = form(&[7, 0]);
        let a = ContextVec::new([500, 0, 0, 0, 0, 0, 0, 0]);
        let b = ContextVec::new([-900, 0, 0, 0, 0, 0, 0, 0]);
        let lexicons = vec![
            test_lexicon(&[(ta, a, 2, 0.5), (sa, a, 2, 0.5), (ma, b, 4, 0.5)]),
            test_lexicon(&[(ka, a, 4, 0.5)]),
        ];

        let first = VocabularySpread::analyze(&lexicons);
        let second = VocabularySpread::analyze(&lexicons);
        assert_eq!(first, second);

        let word_texts: Vec<String> = first.words.iter().map(|word| word.sound.text()).collect();
        let words: Vec<&str> = word_texts.iter().map(String::as_str).collect();
        // Uses descending, then speakers, then form. `ka` and `ma` both have
        // four uses; `ka` has two speakers, so it leads.
        assert_eq!(words, vec!["ka", "ma", "ta", "sa"]);
        assert_eq!(first.meanings[0].context, a);
        assert_eq!(first.meanings[0].top_form().unwrap().sound, ka);
    }

    #[test]
    fn vocabulary_spread_empty_world_is_safe() {
        let empty = VocabularySpread::analyze(&[]);
        assert_eq!(empty.citizens_total, 0);
        assert_eq!(empty.citizens_sampled, 0);
        assert_eq!(empty.entries, 0);
        assert!(empty.words.is_empty());
        assert!(empty.meanings.is_empty());
        assert_eq!(empty.private_words, 0);
        assert_eq!(empty.shared_words, 0);
        assert!(empty.convergence.is_none());
        assert!(empty.top_form_confidence.is_none());
        assert_eq!(empty.mean_confidence, 0.0);

        let mut silent = ProtoLexicon::new();
        silent.invented = 10_000;
        silent.learned = 10_000;
        let spread = VocabularySpread::analyze(&[silent]);
        assert_eq!(spread.citizens_sampled, 1);
        assert_eq!(spread.entries, 0);
        assert!(spread.words.is_empty());
    }

    #[test]
    fn vocabulary_spread_is_bounded_on_ten_thousand_lexicons() {
        use std::time::{Duration, Instant};
        let ctx = ContextVec::new([300, -200, 100, 0, 0, 0, 0, 0]);
        let mut template = ProtoLexicon::new();
        for i in 0..MAX_ENTRIES {
            let sound = form(&[
                (i % PHONEMES.len()) as u8,
                ((i / PHONEMES.len()) % PHONEMES.len()) as u8,
            ]);
            template.entries.push(LexEntry {
                sound,
                context: ctx,
                strength: 0.5,
                uses: (i as u32) % 7,
                confidence: 0.25 + (i % 5) as f32 * 0.1,
            });
        }
        let lexicons: Vec<ProtoLexicon> = (0..10_000).map(|_| template.clone()).collect();

        let started = Instant::now();
        let spread = VocabularySpread::analyze(&lexicons);
        let elapsed = started.elapsed();

        assert_eq!(spread.citizens_total, 10_000);
        assert_eq!(spread.citizens_sampled, SPREAD_MAX_CITIZENS);
        assert!(spread.entries <= SPREAD_MAX_ENTRIES);
        assert!(spread.meanings.len() <= SPREAD_MAX_MEANINGS);
        assert!(spread.words.len() <= spread.entries);
        assert!(spread.mean_confidence.is_finite());
        assert!(
            elapsed < Duration::from_secs(5),
            "bounded analysis took {elapsed:?}"
        );
    }
}
