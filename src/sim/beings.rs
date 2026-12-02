use crate::sim::aftermath::{DeathPulse, MAX_DEATH_PULSES};
use crate::sim::autonomy::{
    work_window_open, Action as AutonomyAction, AutonomySystem, Goal, Intent as AutonomyIntent,
    MindSeed, Outcome, Situation,
};
use crate::sim::beliefs::{
    BeliefSource, BeliefSystem, CLINIC_EFFICACY, DISEASE_AIR, DISEASE_ANIMAL, DISEASE_NEIGHBOUR,
    DISEASE_WATER, TOOL_EFFICACY,
};
use crate::sim::brain::{Discovery, NeuralBrain, NUM_INPUTS, NUM_OUTPUTS};
use crate::sim::civilization::{CitizenRole, CultureStyle, TechEra};
use crate::sim::cohorts::{
    cohort_region_at, cohort_region_center, CohortSystem, ACTIVE_REGION, COHORT_REGIONS,
};
use crate::sim::courtship::{CourtshipSystem, PairKind};
use crate::sim::fauna::{FaunaWorld, SpatialGrid};
use crate::sim::family::{FamilyRegistry, Pregnancy, PregnancyRegistry};
use crate::sim::hazards::HazardsSystem;
use crate::sim::injury::{
    BodyLocation, DistressKind, Injury, InjurySet, InjuryType, InjuryWorld, MassacreRecord,
};
use crate::sim::innovation::{Experiment, ExperimentContext, InnovationSystem, Need};
use crate::sim::gpu;
use crate::sim::language::{
    quantize_word, CommContext, LanguageTracker, Lexicon, SemRole, WordEntryStats,
};
use crate::sim::live_culture::{
    LessonKind, LiveCulture, LiveCultureReport, LiveTools, RepairOutcome, TeachOutcome, ToolAttempt,
    TRAITS,
};
use crate::sim::live_signal::{
    LiveSignalCode, LiveSignalMeaning, LiveSignalReport, LiveSignalTelemetry,
    LIVE_SIGNAL_LEARNING_RATE,
};
use crate::sim::openended::{LiveObservation, LiveOpenEnded, LiveOpenEndedMetrics};
use crate::sim::planet::{Biome, Planet, GRID_H, GRID_W};
use crate::sim::proto_language::{
    ContextVec, LivedState, ProtoLexicon, SoundSeq, SpeakerProfile,
};
use crate::sim::schools::{Curriculum, Schools, SUBJECT_COUNT};
use crate::sim::sentence::{compose_sentence, SentenceSituation, SpokenSentence};
use crate::sim::social::{act_term, concept_term, SocialPolicy, Utterance, NUM_TERMS};
use crate::sim::trace::{action_from_outputs, BeingTrace, TraceEntry};
use crate::ui::pixel_sprites::ReactionEmote;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::f32::consts::TAU;
use std::time::Instant;

/// Minimum centre-to-centre distance (in map tiles) citizens try to keep.
/// Roughly one body width: enough that sprites, shadows and faces do not merge
/// into a single clump at normal zoom.
pub const CITIZEN_PERSONAL_SPACE: f32 = 0.72;

/// Even when the camera focus sits over empty ground, a populated world keeps
/// at least this many citizens fully simulated. They are existing dormant
/// rows, not new people; the bound keeps the LOD cost fixed.
pub const MIN_ACTIVE_FOCUS: usize = 16;

/// Domain separator for deterministic topic jitter. It is hashed with the
/// citizen's stable id and the tick; it never consumes the world RNG.
const PROTO_TOPIC_SEED: u64 = 0x51AD_7A11_C0DE_0001;

/// Per-section timings reported by the 2,500-citizen benchmark. They are
/// accumulated per citizen and added to the phase probe once per frame.
#[cfg(all(test, feature = "perf-sections"))]
const APPLY_SECTION_NAMES: [&str; 10] = [
    "apply.state",
    "apply.move",
    "apply.work",
    "apply.energy",
    "apply.innovat",
    "apply.trade",
    "apply.combat",
    "apply.injury",
    "apply.repro",
    "apply.death",
];
/// Hard cap on how far personal-space separation may move somebody per tick.
const MAX_SEPARATION_STEP: f32 = 0.24;
const SEPARATION_CELL: f32 = 1.25;
/// Comparison budget per citizen, so a pathological pile cannot make the
/// separation pass quadratic. Normal crowds touch a handful of neighbours.
const SEPARATION_NEIGHBOR_BUDGET: usize = 32;

fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic pseudo-random unit vector for a citizen id. Used for exact
/// overlaps (two citizens on the same point) and for resting/work slots, so
/// the same world always resolves a clump the same way.
fn crowd_direction(id: u64) -> (f32, f32) {
    let h = splitmix64(id ^ 0xA5A5_5A5A_C3C3_3C3C);
    let a = ((h & 0xFFFF) as f32 / 65535.0) * TAU;
    (a.cos(), a.sin())
}

/// Deterministic offset around a shared destination (home, desk, work
/// station). Spreads many citizens assigned to the same building instead of
/// letting them converge on one exact tile.
fn crowd_offset(id: u64, salt: u64, base: f32, span: f32) -> (f32, f32) {
    let h = splitmix64(id ^ salt);
    let a = ((h & 0xFFFF) as f32 / 65535.0) * TAU;
    let r = base + (((h >> 16) & 0xFF) as f32 / 255.0) * span;
    (a.cos() * r, a.sin() * r)
}

/// At most this many citizens in one settlement may socialise at the same
/// time. A settlement keeps its duties and public life instead of turning its
/// whole adult population into one crowd around the hearth.
pub const SOCIAL_GATHERING_CAP: usize = 12;
/// Children and enrolled students gather in smaller groups.
pub const CHILD_SOCIAL_GATHERING_CAP: usize = 5;
/// Golden angle. Successive social slot ranks rotate by this much, so a group
/// never lands on evenly spaced compass points.
pub const SOCIAL_SLOT_GOLDEN_ANGLE: f32 = 2.399_963_2;
pub const SOCIAL_SLOT_MIN_RADIUS: f32 = 1.5;
pub const SOCIAL_SLOT_MAX_RADIUS: f32 = 3.5;
/// Venues closer than this are treated as the same public place.
const SOCIAL_VENUE_SPACING: f32 = 6.0;

fn unit_hash(mut z: u64) -> f32 {
    (splitmix64(z ^ 0xD1B5_4A32_D192_ED03) >> 40) as f32 / (1u32 << 24) as f32
}

fn social_distance2(ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let dx = SpatialGrid::wrapped_dx(ax, bx);
    let dy = ay - by;
    dx * dx + dy * dy
}

/// Deterministic social slot around a venue. `rank` is the attendee's index
/// inside that venue's group. The golden-angle rotation is jittered by the
/// citizen id/day hash, and the radius varies in 1.5..3.5 tiles, producing a
/// loose cluster instead of a geometric ring.
pub fn social_slot_offset(id: u64, day: u64, venue_key: u64, rank: usize) -> (f32, f32) {
    let h = splitmix64(
        id ^ day.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ venue_key.rotate_left(29)
            ^ (rank as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93),
    );
    let jitter = (unit_hash(h) - 0.5) * 0.42;
    let angle = rank as f32 * SOCIAL_SLOT_GOLDEN_ANGLE + jitter;
    let radius = SOCIAL_SLOT_MIN_RADIUS
        + unit_hash(h.rotate_left(23)) * (SOCIAL_SLOT_MAX_RADIUS - SOCIAL_SLOT_MIN_RADIUS);
    (angle.cos() * radius, angle.sin() * radius)
}

/// Absolute world target for one attendee's social slot.
pub fn social_slot_target(
    venue: (f32, f32),
    id: u64,
    day: u64,
    venue_key: u64,
    rank: usize,
) -> (f32, f32) {
    let (ox, oy) = social_slot_offset(id, day, venue_key, rank);
    let x = (venue.0 + ox).rem_euclid(GRID_W as f32);
    let y = (venue.1 + oy).clamp(10.0, (GRID_H - 11) as f32);
    (x, y)
}

const FIRST_NAMES: [&str; 32] = [
    "Arin", "Lyra", "Tarek", "Nora", "Kael", "Zara", "Sora", "Vael", "Mira", "Omar", "Elia",
    "Rami", "Dara", "Yuna", "Zayd", "Lina", "Cael", "Maya", "Orin", "Hana", "Jude", "Rhea", "Sami",
    "Tala", "Nilo", "Eira", "Bram", "Kira", "Aiden", "Leila", "Idris", "Nadia",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Personality {
    Brave,
    Curious,
    Industrious,
    Social,
    Cautious,
}

impl Personality {
    pub fn name(self) -> &'static str {
        match self {
            Personality::Brave => "Brave",
            Personality::Curious => "Curious",
            Personality::Industrious => "Industrious",
            Personality::Social => "Social",
            Personality::Cautious => "Cautious",
        }
    }

    pub fn random<R: Rng>(rng: &mut R) -> Self {
        match rng.gen_range(0..5) {
            0 => Personality::Brave,
            1 => Personality::Curious,
            2 => Personality::Industrious,
            3 => Personality::Social,
            _ => Personality::Cautious,
        }
    }
}

/// Why a being died. Causes are assigned from state that already exists in the
/// simulation (age, infection, wounds, hazard exposure, combat damage), so this
/// adds bookkeeping rather than new scripted mortality.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeathCause {
    OldAge,
    Starvation,
    Predation,
    Disease,
    Wound,
    Bleeding,
    Infection,
    Shock,
    Disaster,
    Combat,
    Nuclear,
    Unknown,
}

impl DeathCause {
    pub const ALL: [DeathCause; 12] = [
        DeathCause::OldAge,
        DeathCause::Starvation,
        DeathCause::Predation,
        DeathCause::Disease,
        DeathCause::Wound,
        DeathCause::Bleeding,
        DeathCause::Infection,
        DeathCause::Shock,
        DeathCause::Disaster,
        DeathCause::Combat,
        DeathCause::Nuclear,
        DeathCause::Unknown,
    ];

    pub fn name(self) -> &'static str {
        match self {
            DeathCause::OldAge => "old age",
            DeathCause::Starvation => "starvation",
            DeathCause::Predation => "predation",
            DeathCause::Disease => "disease",
            DeathCause::Wound => "wounds",
            DeathCause::Bleeding => "blood loss",
            DeathCause::Infection => "wound infection",
            DeathCause::Shock => "shock",
            DeathCause::Disaster => "disaster",
            DeathCause::Combat => "combat",
            DeathCause::Nuclear => "nuclear blast/fallout",
            DeathCause::Unknown => "unknown",
        }
    }

    fn index(self) -> usize {
        match self {
            DeathCause::OldAge => 0,
            DeathCause::Starvation => 1,
            DeathCause::Predation => 2,
            DeathCause::Disease => 3,
            DeathCause::Wound => 4,
            DeathCause::Bleeding => 5,
            DeathCause::Infection => 6,
            DeathCause::Shock => 7,
            DeathCause::Disaster => 8,
            DeathCause::Combat => 9,
            DeathCause::Nuclear => 10,
            DeathCause::Unknown => 11,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DeathCounts {
    pub old_age: u64,
    pub starvation: u64,
    pub predation: u64,
    pub disease: u64,
    pub wound: u64,
    pub bleeding: u64,
    pub infection: u64,
    pub shock: u64,
    pub disaster: u64,
    pub combat: u64,
    pub nuclear: u64,
    pub unknown: u64,
}

impl DeathCounts {
    pub fn add(&mut self, cause: DeathCause) {
        match cause {
            DeathCause::OldAge => self.old_age += 1,
            DeathCause::Starvation => self.starvation += 1,
            DeathCause::Predation => self.predation += 1,
            DeathCause::Disease => self.disease += 1,
            DeathCause::Wound => self.wound += 1,
            DeathCause::Bleeding => self.bleeding += 1,
            DeathCause::Infection => self.infection += 1,
            DeathCause::Shock => self.shock += 1,
            DeathCause::Disaster => self.disaster += 1,
            DeathCause::Combat => self.combat += 1,
            DeathCause::Nuclear => self.nuclear += 1,
            DeathCause::Unknown => self.unknown += 1,
        }
    }

    pub fn get(&self, cause: DeathCause) -> u64 {
        match cause {
            DeathCause::OldAge => self.old_age,
            DeathCause::Starvation => self.starvation,
            DeathCause::Predation => self.predation,
            DeathCause::Disease => self.disease,
            DeathCause::Wound => self.wound,
            DeathCause::Bleeding => self.bleeding,
            DeathCause::Infection => self.infection,
            DeathCause::Shock => self.shock,
            DeathCause::Disaster => self.disaster,
            DeathCause::Combat => self.combat,
            DeathCause::Nuclear => self.nuclear,
            DeathCause::Unknown => self.unknown,
        }
    }

    pub fn total(&self) -> u64 {
        self.old_age
            + self.starvation
            + self.predation
            + self.disease
            + self.wound
            + self.bleeding
            + self.infection
            + self.shock
            + self.disaster
            + self.combat
            + self.nuclear
            + self.unknown
    }
}

#[derive(Clone, Debug)]
pub struct DeathRecord {
    pub year: f64,
    pub name: String,
    pub cause: DeathCause,
    pub age_days: f32,
}

/// Result of one area-damage pulse (industrial accident, battle, nuclear
/// strike, ...). Killed beings are marked for removal on the next step; the
/// report lets the caller account for casualties immediately.
#[derive(Clone, Copy, Debug, Default)]
pub struct DamageReport {
    pub exposed: u32,
    pub injured: u32,
    pub killed: u32,
    pub displaced: u32,
}

#[derive(Clone, Debug)]
pub struct BeingGenome {
    pub speed_gene: f32,
    pub sensor_range: f32,
    pub immunity_gene: f32,
    /// Heritable multiplier on maximum lifespan. Selection shapes it over
    /// generations instead of a single hard-coded death age.
    pub longevity_gene: f32,
    /// Heritable mutation probability. 0.20 is the neutral baseline; the
    /// value scales both body-gene and brain-gene mutation in the child.
    /// Selection can tune it like any other trait, so lineages can become
    /// more exploratory or more conservative without a global constant.
    pub mutation_rate: f32,
    pub hue: f32,
    pub skin_tone: [u8; 3],
    pub hair_color: [u8; 3],
    pub lineage_id: u32,
}

impl BeingGenome {
    pub fn random_for_biome<R: Rng>(rng: &mut R, lineage_id: u32, biome: Biome) -> Self {
        let (skin_tone, hair_color) = match biome {
            Biome::Desert | Biome::Savanna => ([182, 126, 86], [34, 24, 20]),
            Biome::Tundra | Biome::Taiga | Biome::SnowPeak => ([238, 204, 182], [135, 92, 52]),
            Biome::Forest => ([218, 174, 140], [74, 46, 30]),
            _ => ([204, 152, 114], [46, 32, 24]),
        };
        Self {
            speed_gene: rng.gen_range(0.90..1.18),
            sensor_range: rng.gen_range(24.0..36.0),
            immunity_gene: rng.gen_range(0.05..0.95),
            longevity_gene: rng.gen_range(0.80..1.20),
            mutation_rate: rng.gen_range(0.10..0.30),
            hue: rng.gen_range(0.0..1.0),
            skin_tone,
            hair_color,
            lineage_id,
        }
    }

    /// Relative mutation pressure of this lineage. 1.0 is the neutral value;
    /// the same multiplier is passed to the brain so body and mind evolve
    /// together instead of using two unrelated constants.
    pub fn mutation_scale(&self) -> f32 {
        (self.mutation_rate / 0.20).clamp(0.25, 3.0)
    }

    pub fn mutate<R: Rng>(&self, rng: &mut R) -> Self {
        let mut child = self.clone();
        let scale = self.mutation_scale();
        let p = |base: f32| ((base * scale).clamp(0.01, 0.90)) as f64;
        if rng.gen_bool(p(0.25)) {
            child.speed_gene = (child.speed_gene + rng.gen_range(-0.06..0.06)).clamp(0.7, 1.6);
        }
        if rng.gen_bool(p(0.25)) {
            child.sensor_range = (child.sensor_range + rng.gen_range(-2.0..2.0)).clamp(16.0, 52.0);
        }
        if rng.gen_bool(p(0.30)) {
            child.immunity_gene =
                (child.immunity_gene + rng.gen_range(-0.08..0.08)).clamp(0.0, 1.0);
        }
        if rng.gen_bool(p(0.25)) {
            child.longevity_gene =
                (child.longevity_gene + rng.gen_range(-0.05..0.05)).clamp(0.60, 1.60);
        }
        if rng.gen_bool(p(0.25)) {
            child.mutation_rate =
                (child.mutation_rate + rng.gen_range(-0.035..0.035)).clamp(0.04, 0.60);
        }
        if rng.gen_bool(p(0.35)) {
            child.hue = (child.hue + rng.gen_range(-0.025..0.025)).rem_euclid(1.0);
        }
        child
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum InteriorActivity {
    #[default]
    Idle,
    Resting,
    Working,
    Studying,
}

impl InteriorActivity {
    pub fn name(self) -> &'static str {
        match self {
            InteriorActivity::Idle => "Idle",
            InteriorActivity::Resting => "Resting",
            InteriorActivity::Working => "Working",
            InteriorActivity::Studying => "Studying",
        }
    }
}

/// Quantize a continuously advancing walk phase into the four-frame cycle used
/// by the packed humanoid sheet. `TAU` is split into equal quarters, so frame
/// changes happen at fixed phase boundaries and a citizen cannot jitter between
/// poses on consecutive ticks while its phase barely moves.
#[inline]
pub fn walk_frame_from_phase(phase: f32) -> u8 {
    let phase = if phase.is_finite() { phase } else { 0.0 };
    let quarter = std::f32::consts::TAU * 0.25;
    ((phase.rem_euclid(std::f32::consts::TAU) / quarter).floor() as u32 % 4) as u8
}

#[derive(Clone, Debug)]
pub struct BeingSnapshot {
    pub id: u64,
    pub name: String,
    pub personality: Personality,
    pub culture: CultureStyle,
    pub era: TechEra,
    pub generation: u32,
    pub lineage_id: u32,
    pub hue: f32,
    pub skin_tone: [u8; 3],
    pub hair_color: [u8; 3],
    pub x: f32,
    pub y: f32,
    pub energy: f32,
    pub max_energy: f32,
    pub health: f32,
    pub wounds: f32,
    pub bleeding: f32,
    pub pain: f32,
    pub shock: f32,
    pub morale: f32,
    /// Detailed, bounded injuries for inspection UI. Never rendered as gore.
    pub injuries: Vec<Injury>,
    pub age_days: f32,
    /// Walk-cycle frame (0..3) at snapshot time. The inspector portrait uses
    /// this so its body/tool pose matches the world sprite exactly.
    pub walk_frame: u8,
    pub sensor_range: f32,
    pub speed_gene: f32,
    pub immunity_gene: f32,
    /// Heritable mutation gene, shown in the inspector as a percentage.
    pub mutation_rate: f32,
    pub recovered_immunity: f32,
    pub infected_strain: Option<u32>,
    pub speaking: bool,
    pub spoken_word: u8,
    pub spoken_ctx: CommContext,
    pub heard_word: Option<u8>,
    pub heard_meaning: f32,
    pub heard_trust: f32,
    pub social_need: f32,
    pub last_spoken: Option<Utterance>,
    pub heard_utterance: Option<Utterance>,
    pub mem_food_str: f32,
    pub food_eaten: f32,
    pub prey_hunted: u32,
    pub offspring_count: u32,
    pub tribe_id: Option<u32>,
    pub home_id: Option<u32>,
    pub work_id: Option<u32>,
    pub inside_home: bool,
    pub inside_building: Option<u32>,
    pub interior_room: u8,
    pub interior_activity: InteriorActivity,
    pub school_building_id: Option<u32>,
    pub work_building_id: Option<u32>,
    pub working: bool,
    pub affection: f32,
    pub civic_trust: f32,
    pub role: CitizenRole,
    pub has_tool: bool,
    /// Remaining tool durability (`0..=100`). Zero means broken.
    pub tool_durability: f32,
    /// Learned tool skill in `0..=1`.
    pub tool_skill: f32,
    /// Tool tasks attempted by this citizen.
    pub tool_uses: u32,
    /// Best live organic skill level for this citizen.
    pub culture_best: f32,
    /// Mean live organic skill level for this citizen.
    pub culture_mean: f32,
    pub carried_mats: f32,
    pub food_inv: f32,
    pub wood_inv: f32,
    pub ore_inv: f32,
    pub goods_inv: f32,
    pub wealth: f32,
    pub education_level: f32,
    pub studying_at_school: bool,
    pub discoveries: u16,
    pub emote: ReactionEmote,
    pub fitness: f32,
    pub bio: Vec<String>,
    pub brain: NeuralBrain,
    pub lexicon: Lexicon,
    /// This individual's open-ended invented vocabulary.
    pub proto_lexicon: ProtoLexicon,
    /// This individual's live production/interpretation signal code.
    pub live_signal_code: LiveSignalCode,
    /// Most recent invented sound and the situation that produced it.
    pub last_sound: Option<SoundSeq>,
    pub last_sound_context: Option<ContextVec>,
    /// Most recent sound this individual heard from a nearby speaker.
    pub heard_sound: Option<SoundSeq>,
    pub heard_sound_context: Option<ContextVec>,
    pub heard_sound_reward: f32,
    pub last_outputs: [f32; NUM_OUTPUTS],
}

/// A real kinship edge resolved to a display name for the inspector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilyRelation {
    pub id: u64,
    pub kind: &'static str,
    pub name: String,
}

/// A birth is consumed by the civilization layer to stage a public event.
/// The child itself is inserted into the world after the per-being loop, so
/// this record deliberately carries parent/place data instead of an index.
#[derive(Clone, Debug)]
pub struct BirthRecord {
    pub child_name: String,
    pub parent_id: u64,
    pub parent_name: String,
    /// Real co-parent when the birth had one; never fabricated.
    pub second_parent_id: Option<u64>,
    pub second_parent_name: Option<String>,
    pub tribe_id: Option<u32>,
    pub home_id: Option<u32>,
    pub x: f32,
    pub y: f32,
    pub year: f64,
    pub at_home: bool,
}

/// Per-tick, per-being view of real kin. Built once from the family registry so
/// the hot brain/autonomy loops do not scan relationships per agent.
#[derive(Clone, Copy, Debug, Default)]
struct KinProximity {
    /// Living partner + children + parents within a short social radius.
    nearby: u8,
    /// Closest linked kin, as a row index and distance in tiles.
    nearest: Option<(usize, f32)>,
    living_children: u8,
    has_partner: bool,
    partner_bond: f32,
}

struct BeingDecision {
    angle: f32,
    speed: f32,
    eat_hunt: f32,
    sprint: bool,
    reproduce: bool,
    speaking: bool,
    spoken_word: u8,
    spoken_ctx: CommContext,
    /// Situation vector used to invent/reuse this tick's open sound.
    proto_context: ContextVec,
    /// Grounded referent reported by the live emergent signal channel.
    live_context: LiveSignalMeaning,
    heard_word: Option<u8>,
    heard_meaning: f32,
    heard_pos: Option<(f32, f32, CommContext, f32)>,
    heard_speaker_idx: Option<usize>,
    nearest_kin_idx: Option<(usize, f32)>,
    prey_target: Option<usize>,
    pred_near_d2: f32,
    pred_spotted: bool,
    hazard_here: f32,
    going_home: bool,
    going_to_school: bool,
    going_to_work: bool,
    harvest_drive: f32,
    invent_teach_drive: f32,
    dialogue_drive: f32,
    dialogue_topic: f32,
    give_drive: f32,
    fight_flee: f32,
    migrate_drive: f32,
    rest_drive: f32,
    freshly_thought: bool,
    outputs: [f32; NUM_OUTPUTS],
}

/// Swap two complete being rows across every parallel array.  Keeping this in
/// one place makes the active/dormant LOD partition much harder to corrupt.
macro_rules! being_rows_swap {
    ($s:expr, $a:expr, $b:expr) => {{
        $s.ids.swap($a, $b);
        $s.names.swap($a, $b);
        $s.personality.swap($a, $b);
        $s.culture.swap($a, $b);
        $s.era.swap($a, $b);
        $s.x.swap($a, $b);
        $s.y.swap($a, $b);
        $s.angle.swap($a, $b);
        $s.walk_phase.swap($a, $b);
        $s.energy.swap($a, $b);
        $s.max_energy.swap($a, $b);
        $s.age_days.swap($a, $b);
        $s.generation.swap($a, $b);
        $s.genome.swap($a, $b);
        $s.brains.swap($a, $b);
        $s.traces.swap($a, $b);
        $s.lexicons.swap($a, $b);
        $s.live_signal_codes.swap($a, $b);
        $s.speaking.swap($a, $b);
        $s.spoken_word.swap($a, $b);
        $s.spoken_ctx.swap($a, $b);
        $s.heard_word.swap($a, $b);
        $s.heard_meaning.swap($a, $b);
        $s.heard_trust.swap($a, $b);
        $s.social_need.swap($a, $b);
        $s.social_words.swap($a, $b);
        $s.social_conf.swap($a, $b);
        $s.last_spoken.swap($a, $b);
        $s.heard_utterance.swap($a, $b);
        $s.social_policies.swap($a, $b);
        $s.mem_food_x.swap($a, $b);
        $s.mem_food_y.swap($a, $b);
        $s.mem_food_str.swap($a, $b);
        $s.infection_strain.swap($a, $b);
        $s.infection_days.swap($a, $b);
        $s.recovered_immunity.swap($a, $b);
        $s.health.swap($a, $b);
        $s.wounds.swap($a, $b);
        $s.bleeding.swap($a, $b);
        $s.pain.swap($a, $b);
        $s.injuries.swap($a, $b);
        $s.shock.swap($a, $b);
        $s.morale.swap($a, $b);
        $s.death_cause.swap($a, $b);
        $s.carried_mats.swap($a, $b);
        $s.food_inv.swap($a, $b);
        $s.wood_inv.swap($a, $b);
        $s.ore_inv.swap($a, $b);
        $s.goods_inv.swap($a, $b);
        $s.wealth.swap($a, $b);
        $s.education_level.swap($a, $b);
        $s.school_x.swap($a, $b);
        $s.school_y.swap($a, $b);
        $s.has_school_target.swap($a, $b);
        $s.studying_at_school.swap($a, $b);
        $s.school_archive_mask.swap($a, $b);
        $s.school_attendance_days.swap($a, $b);
        $s.school_absences.swap($a, $b);
        $s.school_curriculum.swap($a, $b);
        $s.school_graduated.swap($a, $b);
        $s.school_dropped_out.swap($a, $b);
        $s.school_lesson_timer.swap($a, $b);
        $s.school_teacher_id.swap($a, $b);
        $s.school_teacher_quality.swap($a, $b);
        $s.school_teaching_days.swap($a, $b);
        $s.discoveries.swap($a, $b);
        $s.build_intent.swap($a, $b);
        $s.has_will.swap($a, $b);
        $s.emote.swap($a, $b);
        $s.emote_timer.swap($a, $b);
        $s.tribe_id.swap($a, $b);
        $s.home_id.swap($a, $b);
        $s.home_x.swap($a, $b);
        $s.home_y.swap($a, $b);
        $s.inside_home.swap($a, $b);
        $s.role.swap($a, $b);
        $s.has_tool.swap($a, $b);
        $s.live_culture.swap($a, $b);
        $s.live_tools.swap($a, $b);
        $s.bios.swap($a, $b);
        $s.food_eaten.swap($a, $b);
        $s.prey_hunted.swap($a, $b);
        $s.offspring_count.swap($a, $b);
        $s.last_outputs.swap($a, $b);
        $s.mine_entrance.swap($a, $b);
        $s.mine_x.swap($a, $b);
        $s.mine_y.swap($a, $b);
        $s.cohort_region.swap($a, $b);
        $s.autonomy.swap($a, $b);
        $s.innovation.swap($a, $b);
        $s.beliefs.swap($a, $b);
    }};
}

/// Pop the last complete being row.
macro_rules! being_rows_pop {
    ($s:expr) => {{
        let _ = $s.ids.pop();
        let _ = $s.names.pop();
        let _ = $s.personality.pop();
        let _ = $s.culture.pop();
        let _ = $s.era.pop();
        let _ = $s.x.pop();
        let _ = $s.y.pop();
        let _ = $s.angle.pop();
        let _ = $s.walk_phase.pop();
        let _ = $s.energy.pop();
        let _ = $s.max_energy.pop();
        let _ = $s.age_days.pop();
        let _ = $s.generation.pop();
        let _ = $s.genome.pop();
        let _ = $s.brains.pop();
        let _ = $s.traces.pop();
        let _ = $s.lexicons.pop();
        let _ = $s.live_signal_codes.pop();
        let _ = $s.speaking.pop();
        let _ = $s.spoken_word.pop();
        let _ = $s.spoken_ctx.pop();
        let _ = $s.heard_word.pop();
        let _ = $s.heard_meaning.pop();
        let _ = $s.heard_trust.pop();
        let _ = $s.social_need.pop();
        let _ = $s.social_words.pop();
        let _ = $s.social_conf.pop();
        let _ = $s.last_spoken.pop();
        let _ = $s.heard_utterance.pop();
        let _ = $s.social_policies.pop();
        let _ = $s.mem_food_x.pop();
        let _ = $s.mem_food_y.pop();
        let _ = $s.mem_food_str.pop();
        let _ = $s.infection_strain.pop();
        let _ = $s.infection_days.pop();
        let _ = $s.recovered_immunity.pop();
        let _ = $s.health.pop();
        let _ = $s.wounds.pop();
        let _ = $s.bleeding.pop();
        let _ = $s.pain.pop();
        let _ = $s.injuries.pop();
        let _ = $s.shock.pop();
        let _ = $s.morale.pop();
        let _ = $s.death_cause.pop();
        let _ = $s.carried_mats.pop();
        let _ = $s.food_inv.pop();
        let _ = $s.wood_inv.pop();
        let _ = $s.ore_inv.pop();
        let _ = $s.goods_inv.pop();
        let _ = $s.wealth.pop();
        let _ = $s.education_level.pop();
        let _ = $s.school_x.pop();
        let _ = $s.school_y.pop();
        let _ = $s.has_school_target.pop();
        let _ = $s.studying_at_school.pop();
        let _ = $s.school_archive_mask.pop();
        let _ = $s.school_attendance_days.pop();
        let _ = $s.school_absences.pop();
        let _ = $s.school_curriculum.pop();
        let _ = $s.school_graduated.pop();
        let _ = $s.school_dropped_out.pop();
        let _ = $s.school_lesson_timer.pop();
        let _ = $s.school_teacher_id.pop();
        let _ = $s.school_teacher_quality.pop();
        let _ = $s.school_teaching_days.pop();
        let _ = $s.discoveries.pop();
        let _ = $s.build_intent.pop();
        let _ = $s.has_will.pop();
        let _ = $s.emote.pop();
        let _ = $s.emote_timer.pop();
        let _ = $s.tribe_id.pop();
        let _ = $s.home_id.pop();
        let _ = $s.home_x.pop();
        let _ = $s.home_y.pop();
        let _ = $s.inside_home.pop();
        let _ = $s.role.pop();
        let _ = $s.has_tool.pop();
        $s.live_culture.pop();
        $s.live_tools.pop();
        let _ = $s.bios.pop();
        let _ = $s.food_eaten.pop();
        let _ = $s.prey_hunted.pop();
        let _ = $s.offspring_count.pop();
        let _ = $s.last_outputs.pop();
        let _ = $s.mine_entrance.pop();
        let _ = $s.mine_x.pop();
        let _ = $s.mine_y.pop();
        let _ = $s.cohort_region.pop();
        $s.autonomy.pop();
        $s.innovation.pop();
        $s.beliefs.pop();
    }};
}

pub struct BeingSpatialGrid {
    cell_size: f32,
    cols: usize,
    rows: usize,
    heads: Vec<i32>,
    next: Vec<i32>,
}

impl BeingSpatialGrid {
    pub fn new(cell_size: f32) -> Self {
        let cols = ((GRID_W as f32) / cell_size).ceil() as usize;
        let rows = ((GRID_H as f32) / cell_size).ceil() as usize;
        Self {
            cell_size,
            cols,
            rows,
            heads: vec![-1; cols * rows],
            next: Vec::new(),
        }
    }

    pub fn rebuild(&mut self, xs: &[f32], ys: &[f32]) {
        self.heads.fill(-1);
        self.next.resize(xs.len(), -1);
        self.next.fill(-1);
        for i in 0..xs.len() {
            let cx =
                ((xs[i] / self.cell_size).floor() as i32).rem_euclid(self.cols as i32) as usize;
            let cy =
                ((ys[i] / self.cell_size).floor() as i32).clamp(0, (self.rows - 1) as i32) as usize;
            let cell = cy * self.cols + cx;
            self.next[i] = self.heads[cell];
            self.heads[cell] = i as i32;
        }
    }

    pub fn nearest_kin(
        &self,
        self_idx: usize,
        qx: f32,
        qy: f32,
        radius: f32,
        xs: &[f32],
        ys: &[f32],
        speaking: &[bool],
        spoken_word: &[u8],
        infected: &[Option<u32>],
    ) -> (
        Option<(usize, f32, f32, f32)>,
        Option<(usize, u8)>,
        usize,
        usize,
    ) {
        let cell_r = (radius / self.cell_size).ceil() as i32;
        let cx0 = (qx / self.cell_size).floor() as i32;
        let cy0 = (qy / self.cell_size).floor() as i32;
        let r2 = radius * radius;

        let mut best = None;
        let mut best_d2 = r2;
        let mut best_speaker: Option<(usize, u8)> = None;
        let mut best_sp_d2 = r2;
        let mut nearby_count = 0;
        let mut nearby_sick = 0;

        for dy in -cell_r..=cell_r {
            let cy = cy0 + dy;
            if cy < 0 || cy >= self.rows as i32 {
                continue;
            }
            for dx in -cell_r..=cell_r {
                let cx = (cx0 + dx).rem_euclid(self.cols as i32) as usize;
                let mut cur = self.heads[(cy as usize) * self.cols + cx];
                while cur >= 0 {
                    let idx = cur as usize;
                    cur = self.next[idx];
                    if idx == self_idx {
                        continue;
                    }
                    let ddx = SpatialGrid::wrapped_dx(qx, xs[idx]);
                    let ddy = ys[idx] - qy;
                    let d2 = ddx * ddx + ddy * ddy;
                    if d2 < r2 {
                        if d2 < 90.0 {
                            nearby_count += 1;
                            if infected[idx].is_some() {
                                nearby_sick += 1;
                            }
                        }
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best = Some((idx, ddx, ddy, d2.sqrt()));
                        }
                        if speaking[idx] && d2 < best_sp_d2 {
                            best_sp_d2 = d2;
                            best_speaker = Some((idx, spoken_word[idx]));
                        }
                    }
                }
            }
        }
        (best, best_speaker, nearby_count, nearby_sick)
    }
}

/// Push overlapping active citizens apart. Pure and deterministic: it uses a
/// fine bucket grid (one pass over `n`), a per-tick displacement cap and an
/// id-derived direction for exact overlaps, so stopping on the same target no
/// longer means sharing the same point forever.
///
/// `blocked` rejects water/building-footprint destinations. Returns how many
/// citizens were moved.
pub fn resolve_personal_space<F>(
    xs: &mut [f32],
    ys: &mut [f32],
    ids: &[u64],
    active: &[bool],
    blocked: F,
) -> usize
where
    F: Fn(f32, f32) -> bool + Sync,
{
    let n = xs.len().min(ys.len()).min(ids.len()).min(active.len());
    if n < 2 {
        return 0;
    }
    // A sorted (cell, row) list is cheaper than a HashMap of per-cell Vecs in
    // a dense crowd: one allocation, one sort, and binary-searched cell ranges.
    let cell_key = |x: f32, y: f32| -> u64 {
        let cx = (x / SEPARATION_CELL).floor() as i32 as u32;
        let cy = (y / SEPARATION_CELL).floor() as i32 as u32;
        ((cy as u64) << 32) | cx as u64
    };
    let mut cells: Vec<(u64, usize)> = Vec::with_capacity(n);
    for (i, a) in active.iter().enumerate().take(n) {
        if *a {
            cells.push((cell_key(xs[i], ys[i]), i));
        }
    }
    // Stable sort preserves row order inside a cell, exactly like the old
    // HashMap bucket order, so the floating-point push sums stay identical.
    cells.sort_by_key(|row| row.0);

    // Every push is derived from the same frozen snapshot. That makes the
    // result independent of row order and lets the neighbor scans run in
    // parallel; the displacement pass below stays sequential and bounded.
    let pushes: Vec<(f32, f32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            if !active[i] {
                return (0.0, 0.0);
            }
            let xi = xs[i];
            let yi = ys[i];
            let cx = (xi / SEPARATION_CELL).floor() as i32;
            let cy = (yi / SEPARATION_CELL).floor() as i32;
            let mut push_x = 0.0_f32;
            let mut push_y = 0.0_f32;
            let mut checks = 0usize;

            'cells: for oy in -1..=1 {
                for ox in -1..=1 {
                    let key = (((cy + oy) as u32 as u64) << 32) | ((cx + ox) as u32 as u64);
                    let start = cells.partition_point(|row| row.0 < key);
                    for &(cell, j) in &cells[start..] {
                        if cell != key {
                            break;
                        }
                        if j == i {
                            continue;
                        }
                        checks += 1;
                        if checks > SEPARATION_NEIGHBOR_BUDGET {
                            break 'cells;
                        }
                        let dx = SpatialGrid::wrapped_dx(xi, xs[j]);
                        let dy = ys[j] - yi;
                        let d2 = dx * dx + dy * dy;
                        if d2 >= CITIZEN_PERSONAL_SPACE * CITIZEN_PERSONAL_SPACE {
                            continue;
                        }
                        let d = d2.sqrt();
                        if d > 1e-4 {
                            let w =
                                (CITIZEN_PERSONAL_SPACE - d) / CITIZEN_PERSONAL_SPACE * 0.55;
                            push_x -= dx / d * w;
                            push_y -= dy / d * w;
                        } else {
                            // Exact stack: each citizen takes a stable, id-derived
                            // direction. Nobody is left on the same point.
                            let (ux, uy) = crowd_direction(ids[i] ^ ids[j].rotate_left(17));
                            push_x += ux * 0.60;
                            push_y += uy * 0.60;
                        }
                    }
                }
            }
            (push_x, push_y)
        })
        .collect();

    let mut moved = 0usize;
    for i in 0..n {
        if !active[i] {
            continue;
        }
        let (push_x, push_y) = pushes[i];
        let mag = (push_x * push_x + push_y * push_y).sqrt();
        if mag < 1e-5 {
            continue;
        }
        let xi = xs[i];
        let yi = ys[i];
        let scale = (MAX_SEPARATION_STEP / mag).min(1.0);
        let nx = (xi + push_x * scale).rem_euclid(GRID_W as f32);
        let ny = (yi + push_y * scale).clamp(10.0, (GRID_H - 11) as f32);
        if !blocked(nx, ny) {
            xs[i] = nx;
            ys[i] = ny;
            moved += 1;
        } else if !blocked(nx, yi) {
            xs[i] = nx;
            moved += 1;
        } else if !blocked(xi, ny) {
            ys[i] = ny;
            moved += 1;
        }
    }
    moved
}

/// One line recently spoken in the world. Kept in memory only (never saved)
/// for the language inspector: the spoken surface (a single sound or a full
/// sentence), the situation that produced it, how many nearby citizens
/// actually decoded it, and an optional listener reply.
#[derive(Clone, Debug, PartialEq)]
pub struct SpokenLine {
    pub speaker_id: u64,
    pub speaker: String,
    pub sound: String,
    pub meaning: String,
    pub year: f64,
    /// Real decoders counted in the hearing pass, not a pre-hearing guess.
    pub listeners: u16,
    /// Up to [`MAX_LISTENER_NAMES`] of those decoders, in row order.
    pub listener_names: Vec<String>,
    /// The listener's own answer on the next tick, if it chose to reply.
    pub reply: Option<SpokenReply>,
    /// Grammar-ordered multi-word utterance spoken on this line, when the
    /// speaker's tribe had a learned grammar and enough real forms. In-memory
    /// only: the save version is unchanged.
    pub sentence: Option<SpokenSentence>,
}

/// A turn-taking answer attached to the line that prompted it. The sound is
/// the listener's own production from its own lexicon and situation; it is
/// never copied from the speaker.
#[derive(Clone, Debug, PartialEq)]
pub struct SpokenReply {
    pub listener_id: u64,
    pub listener: String,
    pub sound: String,
    pub meaning: String,
    pub year: f64,
    /// Real decoders of the reply sound in the following hearing pass.
    pub listeners: u16,
    pub listener_names: Vec<String>,
}

/// A reply promised for the next tick. Stable citizen ids keep the target
/// valid across row swaps and LOD parking; nothing here is persisted.
#[derive(Clone, Debug, PartialEq)]
pub struct PendingReply {
    pub speaker_id: u64,
    pub listener_id: u64,
    pub parent_sound: SoundSeq,
    pub due_tick: u64,
}

pub const MAX_RECENT_SPEECH: usize = 48;
/// The dialogue log shows at most this many names per line.
pub const MAX_LISTENER_NAMES: usize = 4;
/// A bounded turn-taking queue. A full queue drops new replies, never grows.
pub const MAX_PENDING_REPLIES: usize = 64;
/// Minimum grounding reward before a listener is willing to answer.
const REPLY_MIN_REWARD: f32 = 0.10;
/// Minimum social need before a listener spends a turn replying.
const REPLY_MIN_SOCIAL_NEED: f32 = 0.12;
/// A queued reply older than this many ticks is stale and discarded.
const REPLY_MAX_AGE_TICKS: u64 = 4;

/// One reply actually produced this tick, kept only long enough to attach it
/// to the parent dialogue entry after every listener has grounded its sound.
#[derive(Clone, Copy, Debug)]
struct ReplyEmission {
    parent_speaker_id: u64,
    parent_sound: SoundSeq,
    reply_sound: SoundSeq,
    reply_context: ContextVec,
}

pub struct BeingsWorld {
    pub ids: Vec<u64>,
    pub names: Vec<String>,
    pub personality: Vec<Personality>,
    pub culture: Vec<CultureStyle>,
    pub era: Vec<TechEra>,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub angle: Vec<f32>,
    pub walk_phase: Vec<f32>,
    pub energy: Vec<f32>,
    pub max_energy: Vec<f32>,
    pub age_days: Vec<f32>,
    pub generation: Vec<u32>,
    pub genome: Vec<BeingGenome>,
    pub brains: Vec<NeuralBrain>,
    /// Bounded per-being decision traces, one row per brain. In-memory only;
    /// never serialized with the world.
    pub traces: Vec<BeingTrace>,
    pub lexicons: Vec<Lexicon>,
    /// Per-individual open-ended proto-language. The old `Lexicon` above is
    /// kept for the fixed Concept/SpeechAct diplomacy layer.
    pub proto_lexicons: Vec<ProtoLexicon>,
    /// Bounded recent spoken lines for the language inspector. Transient: not
    /// part of the save file.
    pub recent_speech: VecDeque<SpokenLine>,
    /// Bounded turn-taking queue for replies owed on the next tick. Also
    /// transient; stable ids are used so it never depends on row order.
    pub pending_replies: VecDeque<PendingReply>,
    /// Per-citizen emergent referential code used by the live speech path.
    /// In-memory only: a world save does not store it (the save version is
    /// unchanged); loaded citizens are re-seeded deterministically from id.
    pub live_signal_codes: Vec<LiveSignalCode>,
    /// Live-only signal measurements. Never populated from the standalone lab.
    pub live_signal: LiveSignalTelemetry,
    pub last_sound: Vec<Option<SoundSeq>>,
    pub last_sound_context: Vec<Option<ContextVec>>,
    pub heard_sound: Vec<Option<SoundSeq>>,
    pub heard_sound_context: Vec<Option<ContextVec>>,
    pub heard_sound_reward: Vec<f32>,

    // Communication & Cognitive Memory
    pub speaking: Vec<bool>,
    pub spoken_word: Vec<u8>,
    pub spoken_ctx: Vec<CommContext>,
    pub heard_word: Vec<Option<u8>>,
    pub heard_meaning: Vec<f32>,
    pub heard_trust: Vec<f32>,
    pub social_need: Vec<f32>,
    /// Per-being vocabulary: the same term can have a different word for
    /// each individual. This is the substrate for dialect learning.
    pub social_words: Vec<[u16; NUM_TERMS]>,
    pub social_conf: Vec<[u8; NUM_TERMS]>,
    pub last_spoken: Vec<Option<Utterance>>,
    pub heard_utterance: Vec<Option<Utterance>>,
    pub social_policies: Vec<SocialPolicy>,
    pub mem_food_x: Vec<f32>,
    pub mem_food_y: Vec<f32>,
    pub mem_food_str: Vec<f32>,

    // Health & Immunity
    pub infection_strain: Vec<Option<u32>>,
    pub infection_days: Vec<f32>,
    pub recovered_immunity: Vec<f32>,

    // Bounded physical condition. health is 0.0..1.0; wounds/bleeding/pain are
    // normalized severity, not body-part gore. All four decay or heal in step().
    pub health: Vec<f32>,
    pub wounds: Vec<f32>,
    pub bleeding: Vec<f32>,
    pub pain: Vec<f32>,
    /// Detailed injuries (type, location, severity, treatment) behind the
    /// aggregate vectors above. Bounded per being.
    pub injuries: Vec<InjurySet>,
    /// Acute shock 0..1; high values incapacitate movement and decisions.
    pub shock: Vec<f32>,
    /// Collective/individual morale 0..1; distress and massacres lower it.
    pub morale: Vec<f32>,
    /// World-level blood decals, distress signals and massacre memory.
    pub injury: InjuryWorld,
    /// Set when damage marks a being for death; consumed by the removal pass.
    pub death_cause: Vec<Option<DeathCause>>,
    pub death_counts: DeathCounts,
    pub recent_deaths: VecDeque<DeathRecord>,
    /// Death positions/causes since the last drain, consumed by the simulation
    /// to leave graves/corpses. Bounded; never part of the save stream.
    pub pending_remnant_deaths: Vec<(f32, f32, DeathCause)>,
    /// Bounded per-step death reports (where, for which tribe, why) drained by
    /// `Simulation` into the aftermath chronicle. In-memory only; never saved.
    pub death_pulses: VecDeque<DeathPulse>,

    // Agency: Materials, Inventories, Economy, Education, Discoveries, Reactions, Homes
    pub carried_mats: Vec<f32>,
    pub food_inv: Vec<f32>,
    pub wood_inv: Vec<f32>,
    pub ore_inv: Vec<f32>,
    pub goods_inv: Vec<f32>,
    pub wealth: Vec<f32>,
    pub education_level: Vec<f32>,
    pub school_x: Vec<f32>,
    pub school_y: Vec<f32>,
    pub school_building_id: Vec<Option<u32>>,
    pub has_school_target: Vec<bool>,
    pub studying_at_school: Vec<bool>,
    pub school_archive_mask: Vec<u16>,
    /// Live classroom state. In-memory only; rebuilt from persisted citizens.
    pub school_attendance_days: Vec<f32>,
    pub school_absences: Vec<f32>,
    pub school_curriculum: Vec<[f32; SUBJECT_COUNT]>,
    pub school_graduated: Vec<bool>,
    pub school_dropped_out: Vec<bool>,
    pub school_lesson_timer: Vec<f32>,
    pub school_teacher_id: Vec<Option<u64>>,
    pub school_teacher_quality: Vec<f32>,
    pub school_teaching_days: Vec<f32>,
    /// Roster/capacity/effects for every operational Academy.
    pub schools: Schools,
    /// Workplaces are physical buildings. A worker walks there during the day
    /// and is visible inside the Workshop, Lab, Farm or Clinic at deep zoom.
    pub work_id: Vec<Option<u32>>,
    pub work_x: Vec<f32>,
    pub work_y: Vec<f32>,
    pub has_work_target: Vec<bool>,
    pub working: Vec<bool>,
    pub discoveries: Vec<u16>,
    pub build_intent: Vec<bool>,
    pub has_will: Vec<bool>,
    pub emote: Vec<ReactionEmote>,
    pub emote_timer: Vec<f32>,

    pub tribe_id: Vec<Option<u32>>,
    pub home_id: Vec<Option<u32>>,
    pub home_x: Vec<f32>,
    pub home_y: Vec<f32>,
    pub inside_home: Vec<bool>,
    /// General interior state (home or workplace).
    pub inside_building: Vec<Option<u32>>,
    pub interior_room: Vec<u8>,
    pub interior_activity: Vec<InteriorActivity>,
    /// Warmth toward neighbours and confidence in shared institutions. Both
    /// grow through public life and are strongest in cultures with schools,
    /// markets and regular assemblies.
    pub affection: Vec<f32>,
    pub civic_trust: Vec<f32>,
    /// Mine entrance assignment. The entrance itself lives in
    /// [`crate::sim::underground::UndergroundWorld`]; these vectors let the
    /// movement layer route the individual to the portal when the shift is
    /// active. `None` means no mining shift.
    pub mine_entrance: Vec<Option<u32>>,
    pub mine_x: Vec<f32>,
    pub mine_y: Vec<f32>,
    pub role: Vec<CitizenRole>,
    /// Physical tool possession. The renderer reads this; actual usefulness is
    /// decided by the hidden durability/skill in `live_tools`.
    pub has_tool: Vec<bool>,
    /// Live cumulative culture (organic skill levels, archives, lessons).
    /// In-memory only; rebuilt from persisted discoveries on load.
    pub live_culture: LiveCulture,
    /// Per-citizen tool durability and learned tool skill. In-memory only.
    pub live_tools: LiveTools,
    pub bios: Vec<VecDeque<String>>,

    pub food_eaten: Vec<f32>,
    pub prey_hunted: Vec<u32>,
    pub offspring_count: Vec<u32>,
    pub last_outputs: Vec<[f32; NUM_OUTPUTS]>,

    pub spatial: BeingSpatialGrid,
    pub language_tracker: LanguageTracker,
    pub dictionary: Vec<WordEntryStats>,
    /// Optional compute accelerator for the batched language-grounding pass.
    /// Construction is lazy: no adapter is probed until `set_gpu_enabled(true)`
    /// is called on the owning [`crate::sim::Simulation`].
    pub gpu: gpu::Accelerator,
    /// Long-horizon goals, plans and bounded memory for every living being.
    pub autonomy: AutonomySystem,
    /// Per-citizen trial-and-error learning and the bounded buffer of skills
    /// currently being demonstrated to neighbours.
    pub innovation: InnovationSystem,
    /// Live novelty archive, lineage niche grid and curriculum. Sampled from
    /// real citizen behaviour; only reorders eligible mates inside births.
    pub openended: LiveOpenEnded,
    /// What each citizen believes, including claims that are wrong. Observation
    /// forms beliefs, speech spreads them, and decisions consult them.
    pub beliefs: BeliefSystem,
    /// Real partners, parents and children keyed by stable citizen id. Swap- and
    /// load-safe because it never stores row indices.
    pub family: FamilyRegistry,
    /// Real pregnancies and birth spacing, keyed by stable citizen id. A child
    /// is only created when its due day is reached, never on the conception
    /// decision itself.
    pub pregnancies: PregnancyRegistry,
    /// Civilizations do not normally produce single-parent births. Tests and
    /// explicit scenarios can opt in; even then the conditions are extreme.
    pub allow_single_parent_births: bool,
    /// Fraction of *newborn founders* that receive the deep recurrent brain.
    /// Children always inherit their parent's architecture. 0.0 disables the
    /// recurrent lineage, 1.0 makes it universal. 0.5 runs a real competition
    /// between the two architectures in the same world.
    pub rnn_share: f32,

    next_id: u64,
    next_lineage: u32,
    rng: StdRng,

    // Telemetry metrics
    pub total_births: u64,
    pub total_deaths: u64,
    pub home_births: u64,
    pub recent_births: VecDeque<BirthRecord>,
    pub total_inventions: u64,
    pub total_p2p_trades: u64,
    pub total_school_graduations: u64,
    pub extinction_reboots: u64,
    pub max_generation: u32,
    pub avg_hidden_neurons: f32,
    pub avg_connections: f32,
    pub avg_complexity: f32,
    pub max_complexity: f32,
    pub avg_immunity: f32,
    pub infected_count: usize,
    pub signaling_ratio: f32,
    pub last_step_ms: f32,
    pub nursery_enabled: bool,
    /// Camera focus used for cognition LOD: (x, y, radius in tiles).
    pub cognition_focus: (f32, f32, f32),
    /// LOD state for every being: `ACTIVE_REGION` for a fully simulated row,
    /// otherwise the coarse region it is parked in.
    pub cohort_region: Vec<u16>,
    /// Number of fully simulated rows. Rows `[0..active_count)` are active;
    /// rows `[active_count..len)` are dormant cohort members.
    pub active_count: usize,
    /// Maximum number of near/far transitions applied in one tick.  This
    /// bounds the cost of a fast camera pan.
    pub cohort_transition_budget: usize,
    /// Maximum number of cohort spawns/removals applied in one tick, so a
    /// long catch-up interval cannot stall a frame.
    pub cohort_reconcile_budget: usize,
    /// Revision of the cohort demography last reconciled into the dormant set.
    pub cohort_revision_seen: u64,
    /// Statistical births/deaths applied while off-camera.
    pub cohort_births: u64,
    pub cohort_deaths: u64,
    /// Allows tests and the UI to temporarily disable spatial LOD.
    pub cohort_lod_enabled: bool,
    /// Hard ceiling on fully simulated (thinking) rows. `0` means unlimited,
    /// which preserves the historical camera-only LOD. When set, the farthest
    /// active rows beyond the cap are parked using their regional cohort, and
    /// dormant rows are not woken past the cap. A live 10k world therefore
    /// keeps a bounded cognition budget no matter how wide the camera focus is.
    pub max_active_cognition: usize,
    pub step_count: u64,
    pub full_think_count: usize,
    pub skipped_think_count: usize,
    pub avg_social_need: f32,
    pub avg_heard_trust: f32,
    /// Mean normalized curiosity reward carried by living brains.
    pub avg_curiosity: f32,
    /// Mean learned competence in `[0, 1]`.
    pub avg_competence: f32,
    /// Mean normalized world-model learning progress in `[0, 1]`.
    pub avg_learning_progress: f32,
    /// Fraction of living beings whose current goal is Explore.
    pub exploration_pct: f32,
    /// Cumulative real outcomes that succeeded / failed.
    pub goal_successes: u64,
    pub goal_failures: u64,
    /// Cumulative real explorations and inventions are recorded separately
    /// from autonomy reports; inventions stay in `total_inventions`.
    pub total_explorations: u64,
}

impl BeingsWorld {
    /// Backward-compatible log append without named decoders.
    pub fn note_speech(
        &mut self,
        speaker_id: u64,
        speaker: String,
        sound: String,
        meaning: String,
        year: f64,
        listeners: u16,
    ) {
        self.note_spoken_line(
            speaker_id,
            speaker,
            sound,
            meaning,
            year,
            listeners,
            Vec::new(),
            None,
        );
    }

    /// Append one spoken line with the real decoder names collected by the
    /// hearing pass, de-duplicating an immediate repeat and keeping the ring
    /// bounded. Names are capped at [`MAX_LISTENER_NAMES`].
    pub fn note_speech_with_listeners(
        &mut self,
        speaker_id: u64,
        speaker: String,
        sound: String,
        meaning: String,
        year: f64,
        listeners: u16,
        listener_names: Vec<String>,
    ) {
        self.note_spoken_line(
            speaker_id,
            speaker,
            sound,
            meaning,
            year,
            listeners,
            listener_names,
            None,
        );
    }

    /// Append one spoken line that may also carry a grammar-ordered sentence.
    /// The ring and the immediate-repeat rule are identical to `note_speech`.
    #[allow(clippy::too_many_arguments)]
    pub fn note_speech_with_sentence(
        &mut self,
        speaker_id: u64,
        speaker: String,
        sound: String,
        meaning: String,
        year: f64,
        listeners: u16,
        sentence: Option<SpokenSentence>,
    ) {
        self.note_spoken_line(
            speaker_id,
            speaker,
            sound,
            meaning,
            year,
            listeners,
            Vec::new(),
            sentence,
        );
    }

    /// Full live path: real decoder names and a grammar-ordered sentence on
    /// the same line.
    #[allow(clippy::too_many_arguments)]
    pub fn note_speech_with_listeners_and_sentence(
        &mut self,
        speaker_id: u64,
        speaker: String,
        sound: String,
        meaning: String,
        year: f64,
        listeners: u16,
        listener_names: Vec<String>,
        sentence: Option<SpokenSentence>,
    ) {
        self.note_spoken_line(
            speaker_id,
            speaker,
            sound,
            meaning,
            year,
            listeners,
            listener_names,
            sentence,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn note_spoken_line(
        &mut self,
        speaker_id: u64,
        speaker: String,
        sound: String,
        meaning: String,
        year: f64,
        listeners: u16,
        listener_names: Vec<String>,
        sentence: Option<SpokenSentence>,
    ) {
        let mut names = listener_names;
        names.truncate(MAX_LISTENER_NAMES);
        let sentence_sounds = sentence.as_ref().map(|s| s.sounds_text());
        let duplicate = self
            .recent_speech
            .back()
            .map(|line| {
                line.speaker_id == speaker_id
                    && line.sound == sound
                    && line.sentence.as_ref().map(|s| s.sounds_text()) == sentence_sounds
            })
            .unwrap_or(false);
        if duplicate {
            // A citizen repeating the same form is one conversation entry.
            // Keep the strongest observed audience instead of appending a
            // wall of identical lines.
            if let Some(line) = self.recent_speech.back_mut() {
                line.listeners = line.listeners.max(listeners);
                line.year = year;
                if line.meaning.is_empty() {
                    line.meaning = meaning;
                }
                for name in names {
                    if line.listener_names.len() >= MAX_LISTENER_NAMES {
                        break;
                    }
                    if !line.listener_names.contains(&name) {
                        line.listener_names.push(name);
                    }
                }
            }
            return;
        }
        self.recent_speech.push_back(SpokenLine {
            speaker_id,
            speaker,
            sound,
            meaning,
            year,
            listeners,
            listener_names: names,
            reply: None,
            sentence,
        });
        while self.recent_speech.len() > MAX_RECENT_SPEECH {
            self.recent_speech.pop_front();
        }
    }

    /// Attach a listener's own answer to the most recent line from `speaker_id`
    /// that used `sound`. Returns false when that line has already left the
    /// bounded log, so the caller can keep the reply as its own line instead.
    pub fn note_reply(
        &mut self,
        speaker_id: u64,
        sound: SoundSeq,
        reply: SpokenReply,
    ) -> bool {
        let text = sound.text();
        for line in self.recent_speech.iter_mut().rev() {
            if line.speaker_id == speaker_id && line.sound == text {
                line.reply = Some(reply);
                return true;
            }
        }
        false
    }

    /// True when the line this sound belongs to has already been answered.
    /// Used to stop a repeated "tkmk" from collecting a fresh reply every tick.
    fn line_already_answered(&self, speaker_id: u64, sound: SoundSeq) -> bool {
        let text = sound.text();
        self.recent_speech
            .iter()
            .rev()
            .any(|line| line.speaker_id == speaker_id && line.sound == text && line.reply.is_some())
    }

    /// Queue a reply for the next tick. The queue is bounded and de-duplicated
    /// by parent utterance, so several listeners grounding the same sound in
    /// one tick produce one turn, not a chorus.
    fn enqueue_reply(
        &mut self,
        speaker_id: u64,
        listener_id: u64,
        parent_sound: SoundSeq,
    ) -> bool {
        if self.pending_replies.len() >= MAX_PENDING_REPLIES {
            return false;
        }
        if self
            .pending_replies
            .iter()
            .any(|p| p.speaker_id == speaker_id && p.parent_sound.same_form(parent_sound))
        {
            return false;
        }
        // One owed turn per listener keeps turn-taking orderly even if several
        // neighbours addressed this citizen in the same tick.
        if self
            .pending_replies
            .iter()
            .any(|p| p.listener_id == listener_id)
        {
            return false;
        }
        self.pending_replies.push_back(PendingReply {
            speaker_id,
            listener_id,
            parent_sound,
            due_tick: self.step_count.saturating_add(1),
        });
        true
    }

    /// Drain replies that are due now. Stale entries are dropped without
    /// blocking the queue; because entries are appended in due-tick order, a
    /// future front ends the drain.
    fn take_due_replies(&mut self) -> Vec<PendingReply> {
        let now = self.step_count;
        let mut due = Vec::new();
        while let Some(front) = self.pending_replies.front() {
            if front.due_tick > now {
                break;
            }
            let Some(reply) = self.pending_replies.pop_front() else {
                break;
            };
            if now.saturating_sub(reply.due_tick) <= REPLY_MAX_AGE_TICKS {
                due.push(reply);
            }
        }
        due
    }

    pub fn new(seed: u64, planet: &Planet, initial_count: usize) -> Self {
        let mut w = Self {
            ids: Vec::with_capacity(2048),
            names: Vec::with_capacity(2048),
            personality: Vec::with_capacity(2048),
            culture: Vec::with_capacity(2048),
            era: Vec::with_capacity(2048),
            x: Vec::with_capacity(2048),
            y: Vec::with_capacity(2048),
            angle: Vec::with_capacity(2048),
            walk_phase: Vec::with_capacity(2048),
            energy: Vec::with_capacity(2048),
            max_energy: Vec::with_capacity(2048),
            age_days: Vec::with_capacity(2048),
            generation: Vec::with_capacity(2048),
            genome: Vec::with_capacity(2048),
            brains: Vec::with_capacity(2048),
            traces: Vec::with_capacity(2048),
            lexicons: Vec::with_capacity(2048),
            proto_lexicons: Vec::with_capacity(2048),
            live_signal_codes: Vec::with_capacity(2048),
            live_signal: LiveSignalTelemetry::new(),
            last_sound: Vec::with_capacity(2048),
            last_sound_context: Vec::with_capacity(2048),
            heard_sound: Vec::with_capacity(2048),
            heard_sound_context: Vec::with_capacity(2048),
            heard_sound_reward: Vec::with_capacity(2048),
            speaking: Vec::with_capacity(2048),
            spoken_word: Vec::with_capacity(2048),
            spoken_ctx: Vec::with_capacity(2048),
            heard_word: Vec::with_capacity(2048),
            heard_meaning: Vec::with_capacity(2048),
            heard_trust: Vec::with_capacity(2048),
            social_need: Vec::with_capacity(2048),
            social_words: Vec::with_capacity(2048),
            social_conf: Vec::with_capacity(2048),
            last_spoken: Vec::with_capacity(2048),
            heard_utterance: Vec::with_capacity(2048),
            social_policies: Vec::with_capacity(2048),
            mem_food_x: Vec::with_capacity(2048),
            mem_food_y: Vec::with_capacity(2048),
            mem_food_str: Vec::with_capacity(2048),
            infection_strain: Vec::with_capacity(2048),
            infection_days: Vec::with_capacity(2048),
            recovered_immunity: Vec::with_capacity(2048),
            health: Vec::with_capacity(2048),
            wounds: Vec::with_capacity(2048),
            bleeding: Vec::with_capacity(2048),
            pain: Vec::with_capacity(2048),
            injuries: Vec::with_capacity(2048),
            shock: Vec::with_capacity(2048),
            morale: Vec::with_capacity(2048),
            injury: InjuryWorld::default(),
            death_cause: Vec::with_capacity(2048),
            death_counts: DeathCounts::default(),
            recent_deaths: VecDeque::with_capacity(32),
            recent_speech: VecDeque::with_capacity(MAX_RECENT_SPEECH),
            pending_replies: VecDeque::with_capacity(MAX_PENDING_REPLIES),
            pending_remnant_deaths: Vec::with_capacity(64),
            death_pulses: VecDeque::with_capacity(MAX_DEATH_PULSES),
            carried_mats: Vec::with_capacity(2048),
            food_inv: Vec::with_capacity(2048),
            wood_inv: Vec::with_capacity(2048),
            ore_inv: Vec::with_capacity(2048),
            goods_inv: Vec::with_capacity(2048),
            wealth: Vec::with_capacity(2048),
            education_level: Vec::with_capacity(2048),
            school_x: Vec::with_capacity(2048),
            school_y: Vec::with_capacity(2048),
            school_building_id: Vec::with_capacity(2048),
            has_school_target: Vec::with_capacity(2048),
            studying_at_school: Vec::with_capacity(2048),
            school_archive_mask: Vec::with_capacity(2048),
            school_attendance_days: Vec::with_capacity(2048),
            school_absences: Vec::with_capacity(2048),
            school_curriculum: Vec::with_capacity(2048),
            school_graduated: Vec::with_capacity(2048),
            school_dropped_out: Vec::with_capacity(2048),
            school_lesson_timer: Vec::with_capacity(2048),
            school_teacher_id: Vec::with_capacity(2048),
            school_teacher_quality: Vec::with_capacity(2048),
            school_teaching_days: Vec::with_capacity(2048),
            schools: Schools::new(),
            work_id: Vec::with_capacity(2048),
            work_x: Vec::with_capacity(2048),
            work_y: Vec::with_capacity(2048),
            has_work_target: Vec::with_capacity(2048),
            working: Vec::with_capacity(2048),
            discoveries: Vec::with_capacity(2048),
            build_intent: Vec::with_capacity(2048),
            has_will: Vec::with_capacity(2048),
            emote: Vec::with_capacity(2048),
            emote_timer: Vec::with_capacity(2048),
            tribe_id: Vec::with_capacity(2048),
            home_id: Vec::with_capacity(2048),
            home_x: Vec::with_capacity(2048),
            home_y: Vec::with_capacity(2048),
            inside_home: Vec::with_capacity(2048),
            inside_building: Vec::with_capacity(2048),
            interior_room: Vec::with_capacity(2048),
            interior_activity: Vec::with_capacity(2048),
            affection: Vec::with_capacity(2048),
            civic_trust: Vec::with_capacity(2048),
            mine_entrance: Vec::with_capacity(2048),
            mine_x: Vec::with_capacity(2048),
            mine_y: Vec::with_capacity(2048),
            role: Vec::with_capacity(2048),
            has_tool: Vec::with_capacity(2048),
            live_culture: LiveCulture::new(seed),
            live_tools: LiveTools::new(),
            bios: Vec::with_capacity(2048),
            food_eaten: Vec::with_capacity(2048),
            prey_hunted: Vec::with_capacity(2048),
            offspring_count: Vec::with_capacity(2048),
            last_outputs: Vec::with_capacity(2048),
            spatial: BeingSpatialGrid::new(20.0),
            language_tracker: LanguageTracker::new(),
            dictionary: Vec::new(),
            gpu: gpu::Accelerator::new(),
            autonomy: AutonomySystem::new(),
            innovation: InnovationSystem::new(seed),
            openended: LiveOpenEnded::new(seed),
            beliefs: BeliefSystem::new(),
            family: FamilyRegistry::new(),
            pregnancies: PregnancyRegistry::new(),
            allow_single_parent_births: false,
            rnn_share: 0.5,
            next_id: 1,
            next_lineage: 1,
            rng: StdRng::seed_from_u64(seed ^ 0xA1_B2_C3_D4),
            total_births: 0,
            total_deaths: 0,
            home_births: 0,
            recent_births: VecDeque::with_capacity(64),
            total_inventions: 0,
            total_p2p_trades: 0,
            total_school_graduations: 0,
            extinction_reboots: 0,
            max_generation: 1,
            avg_hidden_neurons: 2.0,
            avg_connections: 0.0,
            avg_complexity: 0.0,
            max_complexity: 0.0,
            avg_immunity: 0.5,
            infected_count: 0,
            signaling_ratio: 0.0,
            last_step_ms: 0.0,
            nursery_enabled: true,
            cognition_focus: (GRID_W as f32 * 0.5, GRID_H as f32 * 0.5, 1_000_000.0),
            cohort_region: Vec::with_capacity(2048),
            active_count: 0,
            cohort_transition_budget: 256,
            cohort_reconcile_budget: 2_048,
            cohort_revision_seen: 0,
            cohort_births: 0,
            cohort_deaths: 0,
            cohort_lod_enabled: true,
            max_active_cognition: 0,
            step_count: 0,
            full_think_count: 0,
            skipped_think_count: 0,
            avg_social_need: 0.35,
            avg_heard_trust: 0.5,
            avg_curiosity: 0.0,
            avg_competence: 0.0,
            avg_learning_progress: 0.0,
            exploration_pct: 0.0,
            goal_successes: 0,
            goal_failures: 0,
            total_explorations: 0,
        };
        w.spawn_proto_beings(planet, initial_count);
        w.recompute_stats();
        w
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Live emergent-signal metrics built only from events observed in this
    /// world. Never sourced from the standalone signaling lab.
    pub fn live_signal_report(&self) -> LiveSignalReport {
        self.live_signal.report()
    }

    /// Create a founder brain. Founders are split between the NEAT brain and
    /// the deep recurrent brain; descendants inherit whichever architecture
    /// their parent had.
    pub fn new_brain(&mut self) -> NeuralBrain {
        if self.rng.gen::<f32>() < self.rnn_share.clamp(0.0, 1.0) {
            NeuralBrain::new_recurrent(&mut self.rng)
        } else {
            NeuralBrain::new_minimal(&mut self.rng)
        }
    }

    /// `(neat, recurrent)` counts over the whole population. Used by the UI
    /// and by experiments that want to know which lineage is winning.
    pub fn architecture_census(&self) -> (usize, usize) {
        let recurrent = self
            .brains
            .iter()
            .take(self.len())
            .filter(|b| b.is_recurrent())
            .count();
        (self.len().saturating_sub(recurrent), recurrent)
    }

    /// Take the deaths recorded since the last call so the world can leave
    /// graves, corpses and plague markers behind.
    pub fn drain_remnant_deaths(&mut self) -> Vec<(f32, f32, DeathCause)> {
        std::mem::take(&mut self.pending_remnant_deaths)
    }

    pub fn add_bio(&mut self, idx: usize, year: f64, event: String) {
        if let Some(bio) = self.bios.get_mut(idx) {
            if bio.len() >= 8 {
                bio.pop_front();
            }
            bio.push_back(format!("[Yr {:.1}] {}", year, event));
        }
    }

    /// Drain births recorded during the most recent movement tick. The
    /// civilization layer turns these into public celebrations.
    pub fn take_births(&mut self) -> Vec<BirthRecord> {
        self.recent_births.drain(..).collect()
    }

    pub fn trigger_emote(&mut self, idx: usize, em: ReactionEmote, dur_days: f32) {
        self.emote[idx] = em;
        self.emote_timer[idx] = dur_days;
    }

    pub fn spawn_proto_beings(&mut self, planet: &Planet, count: usize) {
        self.ensure_lod_layout();
        if count == 0 {
            self.recompute_stats();
            return;
        }
        // Early humans live in bands, not uniformly scattered across a
        // continent. Cluster the initial population around a few land centres
        // so proto-villages can actually form and sustain themselves.
        let bands = ((count + 39) / 40).clamp(1, 12);
        let mut centers: Vec<(f32, f32)> = Vec::with_capacity(bands);
        let mut center_attempts = 0;
        while centers.len() < bands && center_attempts < bands * 300 {
            center_attempts += 1;
            let px = self.rng.gen_range(0.0..GRID_W as f32);
            let py = self.rng.gen_range(50.0..(GRID_H as f32 - 50.0));
            let idx = planet.idx_at(px, py);
            if planet.biome[idx].is_water() || planet.biomass[idx] <= 0.14 {
                continue;
            }
            if centers.iter().all(|&(x, y)| {
                SpatialGrid::wrapped_dx(px, x).powi(2) + (py - y).powi(2) > 70.0 * 70.0
            }) {
                centers.push((px, py));
            }
        }
        if centers.is_empty() {
            centers.push((GRID_W as f32 * 0.5, GRID_H as f32 * 0.5));
        }
        let per = count / centers.len();
        let extra = count % centers.len();
        for (bi, &(cx, cy)) in centers.iter().enumerate() {
            let members = per + if bi < extra { 1 } else { 0 };
            for _ in 0..members {
                let mut px = cx;
                let mut py = cy;
                let mut biome = planet.biome[planet.idx_at(px, py)];
                for _ in 0..24 {
                    let angle = self.rng.gen_range(0.0..TAU);
                    let radius = self.rng.gen_range(3.0..16.0);
                    px = (cx + angle.cos() * radius).rem_euclid(GRID_W as f32);
                    py = (cy + angle.sin() * radius).clamp(10.0, GRID_H as f32 - 10.0);
                    let idx = planet.idx_at(px, py);
                    biome = planet.biome[idx];
                    if !biome.is_water() && planet.biomass[idx] > 0.10 {
                        break;
                    }
                }
                let lin = self.next_lineage;
                self.next_lineage += 1;
                let g = BeingGenome::random_for_biome(&mut self.rng, lin, biome);
                let pers = Personality::random(&mut self.rng);
                let cult = CultureStyle::from_biome(biome);
                let b = self.new_brain();
                let lex = Lexicon::new(&mut self.rng);
                let ang = self.rng.gen_range(0.0..TAU);
                let name = FIRST_NAMES[self.rng.gen_range(0..FIRST_NAMES.len())].to_string();
                self.push_being(
                    name,
                    pers,
                    cult,
                    TechEra::StoneAndFire,
                    px,
                    py,
                    ang,
                    88.0,
                    125.0,
                    1,
                    g,
                    b,
                    lex,
                    ProtoLexicon::new(),
                    LiveSignalCode::newborn(
                        self.next_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x51A9_1E11_0000_0001,
                    ),
                    0.0,
                    0,
                    None,
                    None,
                    "Awakened with zero technology".to_string(),
                    None,
                );
            }
        }
        self.recompute_stats();
    }

    /// Number of fully simulated (near-camera) beings.
    #[inline]
    pub fn active_len(&self) -> usize {
        self.active_count.min(self.ids.len())
    }

    /// Number of parked, statistically simulated beings.
    #[inline]
    pub fn cohort_len(&self) -> usize {
        self.ids.len().saturating_sub(self.active_len())
    }

    /// Repartition all rows so every `ACTIVE_REGION` row is before every
    /// dormant row.  Returns `true` when LOD metadata was missing and had to be
    /// rebuilt (for example after loading an older world save).
    pub fn ensure_lod_layout(&mut self) -> bool {
        let n = self.ids.len();
        if n == 0 {
            self.cohort_region.clear();
            self.active_count = 0;
            return false;
        }
        let rebuilt = self.cohort_region.len() != n;
        if rebuilt {
            self.cohort_region = vec![ACTIVE_REGION; n];
        }
        let mut a = 0usize;
        let mut b = n;
        while a < b {
            if self.cohort_region[a] == ACTIVE_REGION {
                a += 1;
            } else if self.cohort_region[b - 1] != ACTIVE_REGION {
                b -= 1;
            } else {
                being_rows_swap!(self, a, b - 1);
                a += 1;
                b -= 1;
            }
        }
        self.active_count = a;
        rebuilt
    }

    #[inline]
    fn swap_rows(&mut self, a: usize, b: usize) {
        if a != b {
            being_rows_swap!(self, a, b);
        }
    }

    /// Remove one active row without disturbing the dormant suffix.
    fn remove_active_being(&mut self, i: usize) {
        let active = self.active_len();
        debug_assert!(i < active);
        let dead_id = self.ids[i];
        let last = self.ids.len() - 1;
        self.swap_rows(i, active - 1);
        if active - 1 != last {
            self.swap_rows(active - 1, last);
        }
        being_rows_pop!(self);
        self.family.remove(dead_id);
        self.pregnancies.remove(dead_id);
        self.active_count = active - 1;
        self.total_deaths += 1;
    }

    /// Remove one dormant row.  Used when the regional cohort reports deaths.
    fn remove_dormant_being(&mut self, i: usize) {
        let active = self.active_len();
        debug_assert!(i >= active);
        let dead_id = self.ids[i];
        let last = self.ids.len() - 1;
        if i != last {
            self.swap_rows(i, last);
        }
        being_rows_pop!(self);
        self.family.remove(dead_id);
        self.pregnancies.remove(dead_id);
    }

    /// Park an active being.  The row is moved to the dormant suffix and its
    /// energy/age are folded into the regional aggregate.  It is not a death.
    fn retire_being(&mut self, i: usize, cohorts: &mut CohortSystem) {
        let region = cohort_region_at(self.x[i], self.y[i]);
        let energy = (self.energy[i] / self.max_energy[i].max(0.001)).clamp(0.0, 1.0);
        let age = self.age_days[i];
        let active = self.active_len();
        let target = active - 1;
        self.swap_rows(i, target);
        self.cohort_region[target] = region as u16;
        self.active_count = active - 1;
        cohorts.admit_being(region, energy, age);
        self.speaking[target] = false;
        self.inside_home[target] = false;
        self.studying_at_school[target] = false;
    }

    /// Wake a dormant being using its regional cohort aggregate.  The row is
    /// moved back into the active prefix and is not counted twice.
    fn activate_being(&mut self, i: usize, planet: &Planet, cohorts: &mut CohortSystem) {
        let region = self.cohort_region[i] as usize;
        if region >= COHORT_REGIONS {
            return;
        }
        let cell = cohorts.beings.cells[region].clone();
        cohorts.release_being(region);
        let active = self.active_len();
        if i != active {
            self.swap_rows(i, active);
        }
        self.cohort_region[active] = ACTIVE_REGION;
        self.active_count = active + 1;

        if let Some((sx, sy)) = spawn_position_in_region(planet, region, &mut self.rng) {
            self.x[active] = sx;
            self.y[active] = sy;
            self.angle[active] = self.rng.gen_range(0.0..TAU);
        }
        let frac = (0.30 + 0.55 * cell.energy).clamp(0.30, 0.90);
        self.energy[active] =
            (self.max_energy[active] * frac).max(self.energy[active].min(self.max_energy[active]));
        // Keep the individual's own age. `cell.age` is the regional mean on the
        // calendar clock; active beings age on the compressed biological clock
        // (`step` caps its dt), so copying the mean would wake a young adult as
        // an elder and kill it of old age on the next tick. The cohort's
        // statistical deaths already account for off-camera mortality.
        self.age_days[active] = self.age_days[active].max(0.0).min(600.0);
        self.speaking[active] = false;
        self.inside_home[active] = false;
        self.studying_at_school[active] = false;
        self.build_intent[active] = false;
    }

    /// Move beings between full simulation and regional cohorts according to
    /// the camera focus.  This is called every tick but only performs a
    /// bounded number of transitions, so a fast camera pan cannot stall the
    /// frame.
    pub fn sync_cohort_lod(
        &mut self,
        planet: &Planet,
        cohorts: &mut CohortSystem,
        focus: (f32, f32, f32),
        budget: usize,
    ) -> usize {
        let rebuilt = self.ensure_lod_layout();
        if rebuilt {
            cohorts.reset_beings();
            self.cohort_revision_seen = cohorts.beings.demography_revision;
        }
        if !self.cohort_lod_enabled || !focus.0.is_finite() || !focus.1.is_finite() {
            return 0;
        }
        let (fx, fy, radius) = focus;
        let budget = budget.max(1);
        // `0` keeps the historical unbounded camera LOD. A non-zero value is a
        // hard cognition budget for very large populations.
        let cap = if self.max_active_cognition == 0 {
            usize::MAX
        } else {
            self.max_active_cognition.max(1)
        };
        let mut converted = 0usize;

        // Near -> far. Park agents a comfortable margin beyond the visible
        // focus; `radius + 160` keeps the hysteresis band wide enough that a
        // region cannot flicker between full and cohort simulation. A small
        // core is never parked: a populated world must always keep some
        // citizens thinking and working, even if the camera focus sits over a
        // region whose parked rows have drifted elsewhere.
        let far_radius = (radius.max(0.0) + 160.0).max(48.0);
        let far_r2 = far_radius * far_radius;
        if radius < 100_000.0 {
            let mut i = 0usize;
            while i < self.active_len()
                && converted < budget
                && self.active_len() > MIN_ACTIVE_FOCUS
            {
                let dx = SpatialGrid::wrapped_dx(self.x[i], fx);
                let dy = self.y[i] - fy;
                if dx * dx + dy * dy > far_r2 {
                    self.retire_being(i, cohorts);
                    converted += 1;
                } else {
                    i += 1;
                }
            }
        }

        // Hard cognition cap. The farthest active rows are parked first, so
        // the rows that remain fully simulated are the ones closest to the
        // camera focus. This is a bounded, deterministic transition: it runs
        // only while the population is over budget and never invents rows.
        if self.active_len() > cap {
            let active = self.active_len();
            let park = active - cap;
            let mut ranked: Vec<(f32, usize)> = (0..active)
                .map(|i| {
                    let dx = SpatialGrid::wrapped_dx(self.x[i], fx);
                    let dy = self.y[i] - fy;
                    (dx * dx + dy * dy, i)
                })
                .collect();
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut retire = vec![false; active];
            for &(_, i) in ranked.iter().take(park) {
                retire[i] = true;
            }
            let mut i = 0usize;
            while i < self.active_len() {
                if retire[i] {
                    self.retire_being(i, cohorts);
                    // The row swapped in from the old active boundary inherits
                    // that row's parking decision.
                    retire[i] = retire[self.active_len()];
                    converted += 1;
                } else {
                    i += 1;
                }
            }
        }

        // Far -> near.  Region centres give a stable hysteresis band so a
        // parked row does not flicker across the focus boundary.
        let near_radius = if radius <= 0.0 {
            0.0
        } else {
            (radius + 32.0).max(24.0)
        };
        let near_r2 = near_radius * near_radius;
        let wake_all = radius >= 100_000.0;
        // One cheap region table replaces per-row distance math for dormant
        // rows far from the focus. The test is bit-identical to the row-level
        // centre distance test used before.
        let mut near_region = [false; COHORT_REGIONS];
        if !wake_all {
            for (region, near) in near_region.iter_mut().enumerate() {
                let (rx, ry) = cohort_region_center(region);
                let dx = SpatialGrid::wrapped_dx(rx, fx);
                let dy = ry - fy;
                *near = dx * dx + dy * dy <= near_r2;
            }
        }
        if self.active_len() < cap {
            let mut i = self.active_len();
            while i < self.ids.len() && converted < budget && self.active_len() < cap {
                let region = self.cohort_region[i] as usize;
                if region >= COHORT_REGIONS {
                    // Defensive: malformed row, make it active again.
                    self.activate_being(i, planet, cohorts);
                    converted += 1;
                    i = i.max(self.active_len());
                    continue;
                }
                if !wake_all && !near_region[region] {
                    i += 1;
                    continue;
                }
                self.activate_being(i, planet, cohorts);
                converted += 1;
                i = i.max(self.active_len());
            }
        }

        // If the focus area has no parked rows, the settlement's people have
        // drifted to another region. Wake the nearest dormant citizens until
        // the world has a real working core again. This activates existing
        // rows only; it never creates people or resources.
        if self.active_len() < MIN_ACTIVE_FOCUS && self.active_len() < self.ids.len() {
            let mut woken = 0usize;
            while self.active_len() < MIN_ACTIVE_FOCUS && self.active_len() < self.ids.len() {
                let mut best: Option<(f32, usize)> = None;
                for j in self.active_len()..self.ids.len() {
                    let region = self.cohort_region[j] as usize;
                    let (rx, ry) = if region < COHORT_REGIONS {
                        cohort_region_center(region)
                    } else {
                        (self.x[j], self.y[j])
                    };
                    let dx = SpatialGrid::wrapped_dx(rx, fx);
                    let dy = ry - fy;
                    let d2 = dx * dx + dy * dy;
                    if best.map_or(true, |(bd, _)| d2 < bd) {
                        best = Some((d2, j));
                    }
                }
                let Some((_, j)) = best else {
                    break;
                };
                // A dormant row without a valid region cannot be released
                // from a cohort cell; repair it from its own position first.
                if self.cohort_region[j] as usize >= COHORT_REGIONS {
                    self.cohort_region[j] = cohort_region_at(self.x[j], self.y[j]) as u16;
                }
                self.activate_being(j, planet, cohorts);
                woken += 1;
            }
            converted += woken;
        }
        converted
    }

    /// Reconcile dormant rows with the authoritative cohort targets.  Births
    /// create parked rows, deaths remove them; migration simply moves the
    /// target between regions.  Because every dormant row belongs to exactly
    /// one cohort cell, active + dormant population is always conserved.
    /// When the configured total budget is below the number of rows already
    /// alive, surplus dormant rows are retired first; active citizens are
    /// never deleted.
    pub fn reconcile_cohorts(
        &mut self,
        planet: &Planet,
        cohorts: &mut CohortSystem,
        max_beings: usize,
    ) -> (usize, usize) {
        self.ensure_lod_layout();

        // Hard total budget: if the configured citizen budget is below the
        // population the world was born with, shed dormant (off-camera) rows
        // rather than freezing every conception forever. Active citizens are
        // never removed; the surplus leaves the regional statistical layer and
        // the targets are aligned so `reconcile_cohorts` cannot respawn it.
        let mut trimmed = 0usize;
        if self.ids.len() > max_beings {
            let mut excess = self.ids.len() - max_beings;
            let mut trim_at = self.active_len();
            while trim_at < self.ids.len() && excess > 0 {
                let region = self.cohort_region[trim_at] as usize;
                if region < COHORT_REGIONS {
                    self.remove_dormant_being(trim_at);
                    let left = cohorts.beings.cells[region].population.saturating_sub(1);
                    cohorts.beings.align_population(region, left);
                    excess -= 1;
                    trimmed += 1;
                } else {
                    trim_at += 1;
                }
            }
        }

        if cohorts.beings.demography_revision == self.cohort_revision_seen {
            return (0, trimmed);
        }

        let mut actual = [0u32; COHORT_REGIONS];
        for i in self.active_len()..self.ids.len() {
            let region = self.cohort_region[i] as usize;
            if region < COHORT_REGIONS {
                actual[region] += 1;
            }
        }

        // Remove rows beyond the cohort target (deaths/emigration).  Work is
        // capped; a partially reconciled update simply leaves the revision
        // dirty and continues next tick.
        let budget = self.cohort_reconcile_budget.max(1);
        let mut ops = 0usize;
        let mut complete = true;
        let mut removed = 0usize;
        let mut i = self.active_len();
        while i < self.ids.len() {
            if ops >= budget {
                complete = false;
                break;
            }
            let region = self.cohort_region[i] as usize;
            let target = cohorts
                .beings
                .cells
                .get(region)
                .map(|c| c.population)
                .unwrap_or(0);
            if region < COHORT_REGIONS && actual[region] > target {
                actual[region] -= 1;
                self.remove_dormant_being(i);
                removed += 1;
                ops += 1;
            } else {
                i += 1;
            }
        }

        // Spawn rows for statistical births/immigration, respecting the hard
        // total cap.
        let mut spawned = 0usize;
        if complete {
            for region in 0..COHORT_REGIONS {
                let target = cohorts.beings.cells[region].population;
                while actual[region] < target {
                    if ops >= budget {
                        complete = false;
                        break;
                    }
                    if self.ids.len() >= max_beings {
                        cohorts.beings.align_population(region, actual[region]);
                        break;
                    }
                    if self.spawn_cohort_newborn(planet, region) {
                        actual[region] += 1;
                        spawned += 1;
                        ops += 1;
                    } else {
                        cohorts.beings.align_population(region, actual[region]);
                        break;
                    }
                }
                if !complete {
                    break;
                }
            }
        }

        self.cohort_births = self.cohort_births.saturating_add(spawned as u64);
        self.cohort_deaths = self.cohort_deaths.saturating_add(removed as u64);
        self.total_births = self.total_births.saturating_add(spawned as u64);
        self.total_deaths = self.total_deaths.saturating_add(removed as u64);
        if complete {
            self.cohort_revision_seen = cohorts.beings.demography_revision;
        }
        (spawned, removed)
    }

    /// Create one dormant newborn in a region without calling `admit` (the
    /// cohort target already contains this birth).
    fn spawn_cohort_newborn(&mut self, planet: &Planet, region: usize) -> bool {
        let Some((px, py)) = spawn_position_in_region(planet, region, &mut self.rng) else {
            return false;
        };
        let biome = planet.biome[planet.idx_at(px, py)];
        if biome.is_water() {
            return false;
        }
        let lin = self.next_lineage;
        self.next_lineage += 1;
        let genome = BeingGenome::random_for_biome(&mut self.rng, lin, biome);
        let personality = Personality::random(&mut self.rng);
        let culture = CultureStyle::from_biome(biome);
        let brain = self.new_brain();
        let lex = Lexicon::new(&mut self.rng);
        let name = FIRST_NAMES[self.rng.gen_range(0..FIRST_NAMES.len())].to_string();
        let energy = self.rng.gen_range(70.0..105.0);
        let angle = self.rng.gen_range(0.0..TAU);
        self.push_being(
            name,
            personality,
            culture,
            TechEra::StoneAndFire,
            px,
            py,
            angle,
            energy,
            125.0,
            1,
            genome,
            brain,
            lex,
            ProtoLexicon::new(),
            LiveSignalCode::newborn(
                self.next_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x51A9_1E11_0000_0001,
            ),
            0.0,
            0,
            None,
            None,
            "Born in regional cohort".to_string(),
            None,
        );
        // `push_being` inserted at the active boundary. Park the row again.
        let idx = self.active_len() - 1;
        self.cohort_region[idx] = region as u16;
        self.active_count = idx;
        // A statistical birth is a newborn, not an elder. The cell's mean age
        // belongs to the whole regional cohort; inheriting it would make every
        // cohort-born child immediately old enough to die of old age.
        self.age_days[idx] = 0.0;
        self.speaking[idx] = false;
        self.inside_home[idx] = false;
        self.studying_at_school[idx] = false;
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn push_being(
        &mut self,
        name: String,
        personality: Personality,
        culture: CultureStyle,
        era: TechEra,
        px: f32,
        py: f32,
        ang: f32,
        energy: f32,
        max_energy: f32,
        generation: u32,
        genome: BeingGenome,
        brain: NeuralBrain,
        lexicon: Lexicon,
        proto_lexicon: ProtoLexicon,
        live_signal: LiveSignalCode,
        recovered_imm: f32,
        discoveries: u16,
        tribe_id: Option<u32>,
        home_id: Option<u32>,
        birth_note: String,
        inherited_mind: Option<MindSeed>,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let lineage_id = genome.lineage_id;
        let mut bio = VecDeque::with_capacity(8);
        bio.push_back(birth_note);

        self.ids.push(id);
        self.names.push(name);
        self.personality.push(personality);
        self.culture.push(culture);
        self.era.push(era);
        self.x.push(px);
        self.y.push(py);
        self.angle.push(ang);
        self.walk_phase.push(0.0);
        self.energy.push(energy);
        self.max_energy.push(max_energy);
        self.age_days.push(0.0);
        self.generation.push(generation);
        self.genome.push(genome);
        self.brains.push(brain);
        self.traces.push(BeingTrace::new());
        self.lexicons.push(lexicon);
        self.proto_lexicons.push(proto_lexicon);
        self.live_signal_codes.push(live_signal);
        self.last_sound.push(None);
        self.last_sound_context.push(None);
        self.heard_sound.push(None);
        self.heard_sound_context.push(None);
        self.heard_sound_reward.push(0.0);
        self.speaking.push(false);
        self.spoken_word.push(0);
        self.spoken_ctx.push(CommContext::Gather);
        self.heard_word.push(None);
        self.heard_meaning.push(0.0);
        self.heard_trust.push(0.5);
        self.social_need
            .push(if personality == Personality::Social {
                0.55
            } else {
                0.35
            });
        self.social_words.push([0; NUM_TERMS]);
        self.social_conf.push([0; NUM_TERMS]);
        self.last_spoken.push(None);
        self.heard_utterance.push(None);
        self.social_policies.push(SocialPolicy::new(&mut self.rng));
        self.mem_food_x.push(px);
        self.mem_food_y.push(py);
        self.mem_food_str.push(0.0);
        self.infection_strain.push(None);
        self.infection_days.push(0.0);
        self.recovered_immunity.push(recovered_imm);
        self.health.push(1.0);
        self.wounds.push(0.0);
        self.bleeding.push(0.0);
        self.pain.push(0.0);
        self.injuries.push(InjurySet::default());
        self.shock.push(0.0);
        self.morale.push(0.55);
        self.death_cause.push(None);
        self.carried_mats.push(0.0);
        self.food_inv.push(0.0);
        self.wood_inv.push(0.0);
        self.ore_inv.push(0.0);
        self.goods_inv.push(0.0);
        self.wealth.push(0.0);
        self.education_level.push(0.0);
        self.school_x.push(px);
        self.school_y.push(py);
        self.school_building_id.push(None);
        self.has_school_target.push(false);
        self.studying_at_school.push(false);
        self.school_archive_mask.push(0);
        self.school_attendance_days.push(0.0);
        self.school_absences.push(0.0);
        self.school_curriculum.push([0.0; SUBJECT_COUNT]);
        self.school_graduated.push(false);
        self.school_dropped_out.push(false);
        self.school_lesson_timer.push(0.0);
        self.school_teacher_id.push(None);
        self.school_teacher_quality.push(0.0);
        self.school_teaching_days.push(0.0);
        self.work_id.push(None);
        self.work_x.push(px);
        self.work_y.push(py);
        self.has_work_target.push(false);
        self.working.push(false);
        self.discoveries.push(discoveries);
        self.live_culture.push_being(id, discoveries);
        self.build_intent.push(false);
        self.has_will.push(false);
        self.emote.push(ReactionEmote::None);
        self.emote_timer.push(0.0);
        self.tribe_id.push(tribe_id);
        self.home_id.push(home_id);
        self.home_x.push(px);
        self.home_y.push(py);
        self.inside_home.push(false);
        self.inside_building.push(None);
        self.interior_room.push(0);
        self.interior_activity.push(InteriorActivity::Idle);
        self.affection.push(if personality == Personality::Social {
            0.42
        } else {
            0.28
        });
        self.civic_trust.push(0.45);
        self.work_id.push(None);
        self.work_x.push(px);
        self.work_y.push(py);
        self.mine_entrance.push(None);
        self.mine_x.push(px);
        self.mine_y.push(py);
        self.role.push(CitizenRole::Forager);
        self.has_tool.push(false);
        self.live_tools.push_being(id, false);
        self.bios.push(bio);
        self.food_eaten.push(0.0);
        self.prey_hunted.push(0);
        self.offspring_count.push(0);
        self.last_outputs.push([0.0; NUM_OUTPUTS]);
        self.cohort_region.push(ACTIVE_REGION);
        self.autonomy.push_being(
            id,
            personality,
            culture,
            id.wrapping_mul(0x9E37_79B9_7F4A_7C15),
            inherited_mind,
        );
        self.innovation.push_being(id);
        self.beliefs.push_being(id);
        self.family.register(id, lineage_id, generation);
        let new_idx = self.ids.len() - 1;
        let active = self.active_count.min(new_idx);
        if new_idx != active {
            being_rows_swap!(self, new_idx, active);
        }
        self.active_count = active + 1;
        id
    }

    /// Transition a citizen through the door into a building interior. The
    /// caller is responsible for choosing an existing room index.
    pub fn enter_building(
        &mut self,
        idx: usize,
        building_id: u32,
        room: u8,
        activity: InteriorActivity,
    ) {
        if idx >= self.ids.len() {
            return;
        }
        self.inside_building[idx] = Some(building_id);
        self.interior_room[idx] = room;
        self.interior_activity[idx] = activity;
        self.inside_home[idx] = self.home_id[idx] == Some(building_id);
    }

    /// Leave the current interior and return to the exterior representation.
    pub fn leave_building(&mut self, idx: usize) {
        if idx >= self.ids.len() {
            return;
        }
        self.inside_building[idx] = None;
        self.interior_room[idx] = 0;
        self.interior_activity[idx] = InteriorActivity::Idle;
        self.inside_home[idx] = false;
    }

    pub fn inside_building_id(&self, idx: usize) -> Option<u32> {
        self.inside_building.get(idx).copied().flatten()
    }

    /// Rebuilds per-being health vectors after a legacy world load, where the
    /// save format predates these fields. Runtime-created beings always match;
    /// this keeps old saves usable without touching the save format.
    pub fn ensure_health_arrays(&mut self) {
        let n = self.ids.len();
        if self.health.len() != n {
            self.health.resize(n, 1.0);
        }
        if self.wounds.len() != n {
            self.wounds.resize(n, 0.0);
        }
        if self.bleeding.len() != n {
            self.bleeding.resize(n, 0.0);
        }
        if self.pain.len() != n {
            self.pain.resize(n, 0.0);
        }
        if self.injuries.len() != n {
            self.injuries.resize(n, InjurySet::default());
        }
        if self.shock.len() != n {
            self.shock.resize(n, 0.0);
        }
        if self.morale.len() != n {
            self.morale.resize(n, 0.55);
        }
        if self.death_cause.len() != n {
            self.death_cause.resize(n, None);
        }
        // Traces are runtime-only and are rebuilt empty on load; keep one row
        // per brain after any restore path that bypassed `push_being`.
        if self.traces.len() != n {
            self.traces.resize_with(n, BeingTrace::new);
        }
    }

    /// A restored world replaces being rows without going through
    /// `push_being`. Rebuild the experimentation minds by stable citizen id so
    /// trial history (if the checkpoint carried it) survives a load.
    pub fn ensure_innovation_sync(&mut self) {
        self.innovation.ensure_synced(&self.ids);
    }

    /// Restore belief books after a world load. Rows are matched by stable
    /// citizen id; a save that predates the belief layer gets empty books, so
    /// nothing is invented about citizens the checkpoint never recorded.
    pub fn ensure_belief_sync(&mut self) {
        self.beliefs.ensure_synced(&self.ids);
    }

    /// Decision: would this citizen voluntarily exchange goods with another
    /// row? A believed traitor is refused even when the partner is standing
    /// right there with a fair offer.
    pub fn willing_to_trade(&self, idx: usize, partner_idx: usize) -> bool {
        let Some(partner_id) = self.ids.get(partner_idx) else {
            return false;
        };
        self.beliefs.trust_of(idx, *partner_id) >= crate::sim::beliefs::TRADE_TRUST_FLOOR
    }

    /// Decision: does this citizen accept a working treatment? A citizen who
    /// believes the clinic made them worse will refuse care.
    pub fn accepts_treatment(&self, idx: usize) -> bool {
        !self.beliefs.rejects_treatment(idx)
    }

    /// Decision: does this citizen accept a crafted tool? A citizen who
    /// believes tools fail will leave the materials in the store.
    pub fn adopts_tools(&self, idx: usize) -> bool {
        !self.beliefs.rejects_tools(idx)
    }

    /// Reconcile live culture/tool rows with the living population after a
    /// load. Levels are rebuilt from persisted discoveries; tool durability is
    /// not saved and a carried tool is restored fresh.
    pub fn ensure_live_culture_sync(&mut self) {
        self.live_culture.ensure_synced(&self.ids, &self.discoveries);
        self.live_tools.ensure_synced(&self.ids, &self.has_tool);
    }

    /// A tool helps only while it is physically carried and has durability.
    pub fn has_working_tool(&self, idx: usize) -> bool {
        self.has_tool.get(idx).copied().unwrap_or(false) && self.live_tools.is_working(idx)
    }

    /// Effective tool power in `0..=1` (`0` with no tool or a broken one).
    pub fn tool_power_at(&self, idx: usize) -> f32 {
        if self.has_tool.get(idx).copied().unwrap_or(false) {
            self.live_tools.power(idx)
        } else {
            0.0
        }
    }

    /// Give a freshly crafted tool. This is the only live path that grants one;
    /// the civilization layer calls it after paying real materials.
    pub fn craft_tool(&mut self, idx: usize) {
        if idx < self.ids.len() {
            self.has_tool[idx] = true;
            self.live_tools.grant(idx);
        }
    }

    /// Score one real tool task for a living citizen. `roll` is a fresh draw
    /// from the world RNG; success and wear are decided here, not scripted.
    pub fn live_tool_attempt(&mut self, idx: usize, difficulty: f32, roll: f32) -> ToolAttempt {
        let competence = if idx < self.ids.len() {
            (0.05 + 0.45 * self.education_level[idx].clamp(0.0, 1.0)
                + 0.25 * self.brains[idx].competence.clamp(0.0, 1.0))
            .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let possession = self.has_tool.get(idx).copied().unwrap_or(false);
        self.live_tools
            .attempt(idx, possession, competence, difficulty, roll)
    }

    /// Attempt a repair at home or at a workplace. Consumes one unit of carried
    /// material per attempt, whether or not the repair succeeds.
    pub fn live_tool_repair(&mut self, idx: usize, roll: f32) -> Option<RepairOutcome> {
        if idx >= self.ids.len() || !self.has_tool[idx] || self.carried_mats[idx] < 1.0 {
            return None;
        }
        if self.live_tools.durability_at(idx)
            >= crate::sim::live_culture::MAX_DURABILITY - 0.01
        {
            return None;
        }
        let outcome = self.live_tools.repair(idx, true, roll)?;
        self.carried_mats[idx] = (self.carried_mats[idx] - 1.0).max(0.0);
        Some(outcome)
    }

    /// Relationship quality used by a real lesson. Parent/child and partners
    /// are privileged; unrelated neighbours earn fidelity through proximity
    /// and affection.
    fn lesson_relationship(&self, teacher: usize, learner: usize) -> f32 {
        let (Some(&teacher_id), Some(&learner_id)) = (self.ids.get(teacher), self.ids.get(learner))
        else {
            return 0.1;
        };
        let parent_child = self.family.parents_of(learner_id).contains(&teacher_id)
            || self.family.parents_of(teacher_id).contains(&learner_id);
        if parent_child {
            return 0.95;
        }
        if self.family.partner_of(teacher_id) == Some(learner_id)
            || self.family.partner_of(learner_id) == Some(teacher_id)
        {
            return 0.90;
        }
        if self.family.is_kin(teacher_id, learner_id) {
            return 0.75;
        }
        let dx = SpatialGrid::wrapped_dx(self.x[teacher], self.x[learner]);
        let dy = self.y[learner] - self.y[teacher];
        let proximity = (1.0 - (dx * dx + dy * dy).sqrt() / 12.0).clamp(0.0, 1.0);
        (0.10 + 0.50 * proximity + 0.35 * self.affection[learner].clamp(0.0, 1.0))
            .clamp(0.0, 0.95)
    }

    /// Teach the best available skill in either direction. Only living citizens
    /// with a real skill gap produce a lesson. On success the learner also gains
    /// the persisted discovery bit, so a taught recipe/tool is actually usable.
    pub fn live_culture_teach_between(&mut self, a: usize, b: usize) -> Option<TeachOutcome> {
        if a == b || a >= self.ids.len() || b >= self.ids.len() {
            return None;
        }
        let forward = self
            .live_culture
            .lesson_for_known(a, b, self.discoveries[b]);
        let backward = self
            .live_culture
            .lesson_for_known(b, a, self.discoveries[a]);
        let (teacher, learner, trait_index) = match (forward, backward) {
            (Some((trait_index, _, _)), Some((back_index, _, _))) => {
                let f_gap = self.live_culture.level(a, trait_index)
                    - self.live_culture.level(b, trait_index);
                let b_gap = self.live_culture.level(b, back_index)
                    - self.live_culture.level(a, back_index);
                if f_gap >= b_gap {
                    (a, b, trait_index)
                } else {
                    (b, a, back_index)
                }
            }
            (Some((trait_index, _, _)), None) => (a, b, trait_index),
            (None, Some((trait_index, _, _))) => (b, a, trait_index),
            (None, None) => return None,
        };

        let dx = SpatialGrid::wrapped_dx(self.x[teacher], self.x[learner]);
        let dy = self.y[learner] - self.y[teacher];
        let proximity = (1.0 - (dx * dx + dy * dy).sqrt() / 12.0).clamp(0.0, 1.0);
        let relationship = self.lesson_relationship(teacher, learner);
        let attention = (0.25 + 0.50 * proximity + 0.25 * self.affection[learner])
            .clamp(0.05, 1.0);
        let skill_gap =
            (self.education_level[teacher] - self.education_level[learner]).clamp(-1.0, 1.0);
        let teacher_id = self.ids[teacher];
        let learner_id = self.ids[learner];
        let vertical = self.family.parents_of(learner_id).contains(&teacher_id)
            || self.family.parents_of(teacher_id).contains(&learner_id);
        let kind = if vertical {
            LessonKind::Vertical
        } else {
            LessonKind::Peer
        };
        let outcome = self.live_culture.teach(
            teacher,
            learner,
            trait_index,
            relationship,
            attention,
            skill_gap,
            kind,
        )?;
        let discovery = TRAITS[trait_index];
        self.discoveries[learner] |= discovery as u16;
        self.education_level[learner] = (self.education_level[learner] + 0.008).min(1.0);
        self.autonomy.record(
            learner,
            Outcome::Taught,
            self.age_days[learner] as f64,
            0.25,
        );
        Some(outcome)
    }

    /// Mirror the institutional archive union into the live culture layer.
    pub fn sync_cultural_archive(&mut self, mask: u16) {
        self.live_culture.sync_archive_mask(mask);
    }

    /// One real classroom lesson. The teacher's own live skill is the source;
    /// only organic discoveries can be copied. Institutional technology is
    /// never granted here, no matter what the archive contains.
    pub fn school_lesson_between(
        &mut self,
        teacher: usize,
        learner: usize,
        quality: f32,
        books: u32,
    ) -> Option<TeachOutcome> {
        if teacher == learner || teacher >= self.ids.len() || learner >= self.ids.len() {
            return None;
        }
        let (trait_index, _, _) = self
            .live_culture
            .lesson_for_known(teacher, learner, self.discoveries[learner])?;
        let quality = if quality.is_finite() {
            quality.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let books_factor = (books as f32 / 12.0).clamp(0.0, 1.0);
        let relationship = (0.25 + 0.55 * quality).clamp(0.05, 0.95);
        let attention = (0.40 + 0.40 * quality + 0.20 * books_factor).clamp(0.05, 1.0);
        let skill_gap =
            (self.education_level[teacher] - self.education_level[learner]).clamp(-1.0, 1.0);
        let outcome = self.live_culture.teach(
            teacher,
            learner,
            trait_index,
            relationship,
            attention,
            skill_gap,
            LessonKind::Book,
        )?;
        self.discoveries[learner] |= TRAITS[trait_index] as u16;
        self.education_level[learner] = (self.education_level[learner] + 0.006).min(1.0);
        self.school_teaching_days[teacher] =
            (self.school_teaching_days[teacher] + 0.20).min(4000.0);
        Some(outcome)
    }

    /// Advance one attending student by a classroom day. Returns `true` when
    /// the student was actually in class. Only attendance produces curriculum,
    /// literacy, lessons or graduation.
    pub fn school_attendance_step(
        &mut self,
        idx: usize,
        dt: f32,
        curriculum: Curriculum,
        quality: f32,
        books: u32,
    ) -> bool {
        if idx >= self.ids.len() || dt <= 0.0 || !self.school_building_id[idx].is_some() {
            return false;
        }
        let dt = dt.clamp(0.0, 1.5);
        if dt <= 0.0 {
            return false;
        }
        let quality = if quality.is_finite() {
            quality.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let books_factor = (books as f32 / 12.0).clamp(0.0, 1.0);
        let attention =
            (0.35 + 0.45 * curriculum.weight(crate::sim::schools::Subject::Reading) + 0.20 * books_factor)
                .clamp(0.05, 1.0);
        for subject in crate::sim::schools::Subject::ALL {
            let gain = crate::sim::schools::daily_gain(
                curriculum.weight(subject),
                quality,
                books,
                attention,
            ) * dt;
            let slot = subject.index();
            self.school_curriculum[idx][slot] =
                (self.school_curriculum[idx][slot] + gain).clamp(0.0, 1.0);
        }
        let reading = self.school_curriculum[idx][crate::sim::schools::Subject::Reading.index()];
        self.education_level[idx] = (self.education_level[idx]
            + crate::sim::schools::literacy_gain(reading, quality) * dt)
            .min(1.0);
        self.school_attendance_days[idx] =
            (self.school_attendance_days[idx] + dt).min(80_000.0);
        self.school_absences[idx] = 0.0;

        if let Some(building_id) = self.school_building_id[idx] {
            self.schools.note_attendance(building_id, dt);
        }

        if !self.school_graduated[idx]
            && crate::sim::schools::ready_to_graduate(&self.school_curriculum[idx])
        {
            self.school_graduated[idx] = true;
            self.total_school_graduations = self.total_school_graduations.saturating_add(1);
            if let Some(building_id) = self.school_building_id[idx] {
                self.schools.note_graduation(building_id);
            }
        }

        self.school_lesson_timer[idx] -= dt;
        if self.school_lesson_timer[idx] <= 0.0
            && reading >= crate::sim::schools::READING_FOR_BOOKS
        {
            self.school_lesson_timer[idx] = crate::sim::schools::LESSON_INTERVAL_DAYS;
            if let Some(teacher_id) = self.school_teacher_id[idx] {
                if let Some(teacher) = self.ids.iter().position(|id| *id == teacher_id) {
                    if self.school_lesson_between(teacher, idx, quality, books).is_some() {
                        if let Some(building_id) = self.school_building_id[idx] {
                            self.schools.note_lesson(building_id);
                        }
                    }
                }
            }
        }
        true
    }

    /// Record a missed classroom day. A long absence is a real dropout, not a
    /// scripted event: the student loses the school assignment and must be
    /// admitted again later.
    pub fn school_mark_absent(&mut self, idx: usize, dt: f32) -> bool {
        if idx >= self.ids.len() || dt <= 0.0 {
            return false;
        }
        if self.school_building_id[idx].is_none() {
            return false;
        }
        let dt = dt.clamp(0.0, 1.5);
        self.school_absences[idx] = (self.school_absences[idx] + dt).min(10_000.0);
        if !self.school_dropped_out[idx]
            && self.school_absences[idx] >= crate::sim::schools::ABSENCE_DROPOUT_DAYS
        {
            self.school_dropped_out[idx] = true;
            self.has_school_target[idx] = false;
            if let Some(building_id) = self.school_building_id[idx] {
                self.schools.note_dropout(building_id);
            }
            self.school_building_id[idx] = None;
            self.school_teacher_id[idx] = None;
            self.school_teacher_quality[idx] = 0.0;
            return true;
        }
        false
    }

    /// Best/mean word confidence among living proto-lexicons. This is a real
    /// measurement of what citizens currently understand, not a lab number.
    fn live_word_levels(&self) -> (f32, f32) {
        let mut best = 0.0f32;
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for lexicon in &self.proto_lexicons {
            for entry in &lexicon.entries {
                let confidence = entry.confidence.clamp(0.0, 1.0);
                best = best.max(confidence);
                sum += confidence;
                count += 1;
            }
        }
        if count == 0 {
            (0.0, 0.0)
        } else {
            (best, sum / count as f32)
        }
    }

    /// Honest live culture/tool telemetry for the research panel and tests.
    pub fn live_culture_report(&self, elapsed_days: f64) -> LiveCultureReport {
        let (word_best, word_mean) = self.live_word_levels();
        self.live_culture.report(
            word_best,
            word_mean,
            &self.live_tools,
            self.ids.len(),
            elapsed_days,
        )
    }

    /// Effective strength of this citizen's remembered food spot after their
    /// beliefs about that patch are applied.
    pub fn believed_food_strength(&self, idx: usize) -> f32 {
        if idx >= self.len() {
            return 0.0;
        }
        (self.mem_food_str[idx]
            * self
                .beliefs
                .food_memory_bias(idx, self.mem_food_x[idx], self.mem_food_y[idx]))
        .clamp(0.0, 1.0)
    }

    /// Retell one belief from `speaker` to `listener` when they talk. Fidelity
    /// combines proximity, warmth and the listener's trust in the speaker; a
    /// distrusted gossip is discounted. Bounded to at most one claim per
    /// conversation and gated probabilistically.
    fn spread_belief(
        &mut self,
        listener: usize,
        speaker: usize,
        fidelity: f32,
        day: f64,
    ) {
        if listener == speaker || listener >= self.len() || speaker >= self.len() {
            return;
        }
        let fidelity = fidelity.clamp(0.0, 1.0);
        if fidelity <= 0.10 {
            return;
        }
        // Talking is frequent; actually passing on a claim is not.
        let chance = (0.02 + 0.11 * fidelity).clamp(0.0, 0.25);
        if !self.rng.gen_bool(chance as f64) {
            return;
        }
        let source = if fidelity > 0.62 {
            BeliefSource::Teaching
        } else {
            BeliefSource::Gossip
        };
        self.beliefs
            .transmit(speaker, listener, fidelity, source, day, &mut self.rng);
    }

    /// Public entry point for the speech/diplomacy layer: one successful
    /// utterance can carry one claim from speaker to listener.
    pub fn transmit_belief(&mut self, speaker: usize, listener: usize, fidelity: f32, day: f64) {
        self.spread_belief(listener, speaker, fidelity, day);
    }

    /// Explain a sickness with a local, fallible heuristic. The attribution is
    /// not ground truth: it is what the citizen noticed (or thought they
    /// noticed) around the time they fell ill.
    fn attribute_own_sickness(&mut self, idx: usize, nearby_sick: usize, day: f64) {
        if self.beliefs.knows_disease_cause(idx) {
            return;
        }
        // Local and fallible: sick neighbours, a recent kill, thirst, or simply
        // bad air. None of these is checked against the pathogen model.
        let cause = if nearby_sick >= 2 {
            DISEASE_NEIGHBOUR
        } else if self.prey_hunted[idx] > 0 {
            DISEASE_ANIMAL
        } else if self.rng.gen_bool(0.40) {
            DISEASE_WATER
        } else {
            DISEASE_AIR
        };
        self.beliefs
            .attribute_disease(idx, cause, 0.55, day, &mut self.rng);
        // A minority blame the healer's ward. That false cause is what can make
        // a citizen refuse a treatment that actually works.
        if self.rng.gen_bool(0.18) {
            self.beliefs.observe_efficacy(
                idx,
                CLINIC_EFFICACY,
                false,
                0.45,
                day,
                &mut self.rng,
            );
        }
    }

    #[inline]
    pub fn health_at(&self, idx: usize) -> f32 {
        self.health.get(idx).copied().unwrap_or(1.0)
    }

    #[inline]
    pub fn wounds_at(&self, idx: usize) -> f32 {
        self.wounds.get(idx).copied().unwrap_or(0.0)
    }

    #[inline]
    pub fn bleeding_at(&self, idx: usize) -> f32 {
        self.bleeding.get(idx).copied().unwrap_or(0.0)
    }

    #[inline]
    pub fn pain_at(&self, idx: usize) -> f32 {
        self.pain.get(idx).copied().unwrap_or(0.0)
    }

    #[inline]
    pub fn shock_at(&self, idx: usize) -> f32 {
        self.shock.get(idx).copied().unwrap_or(0.0)
    }

    #[inline]
    pub fn morale_at(&self, idx: usize) -> f32 {
        self.morale.get(idx).copied().unwrap_or(0.55)
    }

    #[inline]
    pub fn injuries_at(&self, idx: usize) -> Option<&InjurySet> {
        self.injuries.get(idx)
    }

    /// Deterministic injury classification from a damage cause and a stable
    /// hash of the victim. No RNG is consumed, so replays stay reproducible.
    fn classify_damage(cause: DeathCause, hash: u64) -> (InjuryType, BodyLocation) {
        let kind = match cause {
            DeathCause::Combat => {
                if hash & 1 == 0 {
                    InjuryType::Stab
                } else {
                    InjuryType::Cut
                }
            }
            DeathCause::Predation => {
                if hash & 1 == 0 {
                    InjuryType::Cut
                } else {
                    InjuryType::Crush
                }
            }
            DeathCause::Nuclear => InjuryType::Burn,
            DeathCause::Disaster => match (hash >> 3) % 3 {
                0 => InjuryType::Burn,
                1 => InjuryType::Crush,
                _ => InjuryType::Fracture,
            },
            DeathCause::Bleeding => InjuryType::Cut,
            DeathCause::Infection => InjuryType::Stab,
            _ => InjuryType::Crush,
        };
        (kind, BodyLocation::from_hash(hash >> 8))
    }

    /// Adds one bounded injury and immediately updates the aggregate
    /// wounds/bleeding/pain/shock vectors, blood decals and distress signals.
    pub fn add_injury(
        &mut self,
        idx: usize,
        kind: InjuryType,
        location: BodyLocation,
        severity: f32,
    ) -> bool {
        let n = self.ids.len();
        if idx >= n {
            return false;
        }
        self.ensure_health_arrays();
        let severity = severity.clamp(0.01, 1.0);
        self.injuries[idx].add(Injury::new(kind, location, severity));
        self.shock[idx] = self.shock[idx]
            .max(severity.powf(1.4) * kind.shock_factor() * location.shock_mult())
            .clamp(0.0, 1.0);
        self.wounds[idx] = self.injuries[idx].severity();
        self.bleeding[idx] = self.injuries[idx].bleeding();
        self.pain[idx] = self.pain[idx].max(self.injuries[idx].pain());
        let x = self.x[idx];
        let y = self.y[idx];
        // Routine predation nips must stay cheap; serious trauma leaves a
        // stain and an audible signal.
        if severity >= 0.28 {
            self.injury.blood.spawn(x, y, (severity * 0.32).clamp(0.03, 0.55));
        }
        if severity > 0.36 {
            let signal = if severity > 0.78 {
                DistressKind::Scream
            } else {
                DistressKind::Agonized
            };
            self.injury
                .distress
                .emit(x, y, severity, signal, self.ids[idx]);
        }
        true
    }

    /// Applies pending screams/agonized signals to nearby listeners and
    /// returns how many beings heard at least one signal this tick.
    pub fn process_distress_events(&mut self) -> usize {
        let events = self.injury.distress.drain_pending();
        if events.is_empty() {
            return 0;
        }
        let n = self.active_len();
        let mut heard = 0usize;
        for ev in events {
            let radius = ev.radius();
            let r2 = radius * radius;
            for i in 0..n {
                if self.ids[i] == ev.source_id {
                    continue;
                }
                let dx = SpatialGrid::wrapped_dx(self.x[i], ev.x);
                let dy = self.y[i] - ev.y;
                let d2 = dx * dx + dy * dy;
                if d2 > r2 {
                    continue;
                }
                let dist = d2.sqrt();
                let proximity = (1.0 - dist / radius.max(0.1)).clamp(0.0, 1.0);
                let sensitivity = match self.personality[i] {
                    Personality::Brave => 0.45,
                    Personality::Cautious => 1.25,
                    _ => 1.0,
                };
                let loss = (ev.intensity * proximity * 0.16 * sensitivity).clamp(0.0, 0.25);
                self.morale[i] = (self.morale[i] - loss).clamp(0.0, 1.0);
                if loss > 0.015 && self.emote_timer[i] <= 0.0 {
                    self.emote[i] = ReactionEmote::Alert;
                    self.emote_timer[i] = 1.5;
                }
                heard += 1;
            }
        }
        self.injury.distress.total_heard =
            self.injury.distress.total_heard.saturating_add(heard as u64);
        heard
    }

    /// Records a massacre into bounded history. Callers remain responsible for
    /// relationship/political effects.
    pub fn record_massacre(&mut self, record: MassacreRecord) -> bool {
        let recorded = self.injury.record_massacre(record);
        if recorded {
            if let Some(rec) = self.injury.massacres.back().cloned() {
                self.injury.distress.emit(
                    rec.x,
                    rec.y,
                    1.0,
                    DistressKind::DeathRattle,
                    u64::MAX,
                );
            }
        }
        recorded
    }

    /// Infects up to `count` beings within a radius. Deterministic: nearest
    /// beings are exposed first, so a lab leak has a local patient cluster
    /// instead of a global cosmetic outbreak.
    pub fn infect_near(
        &mut self,
        cx: f32,
        cy: f32,
        radius: f32,
        strain_id: u32,
        duration_days: f32,
        count: usize,
    ) -> usize {
        let mut candidates: Vec<(usize, f32)> = Vec::new();
        for i in 0..self.ids.len() {
            if self.infection_strain[i].is_some() {
                continue;
            }
            let dx = SpatialGrid::wrapped_dx(self.x[i], cx);
            let dy = self.y[i] - cy;
            let d2 = dx * dx + dy * dy;
            if d2 <= radius * radius {
                candidates.push((i, d2));
            }
        }
        candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut infected = 0usize;
        for (i, _) in candidates.into_iter().take(count) {
            self.infection_strain[i] = Some(strain_id);
            self.infection_days[i] = duration_days.max(1.0);
            infected += 1;
        }
        infected
    }

    /// Applies a bounded, deterministic area-damage pulse around a world point.
    /// Damage falls off with distance; being inside a home gives shelter.
    /// Survivors with heavy exposure are displaced (refugees), and lethal
    /// exposure records the supplied cause for the next removal pass.
    pub fn apply_area_damage(
        &mut self,
        cx: f32,
        cy: f32,
        radius: f32,
        severity: f32,
        cause: DeathCause,
    ) -> DamageReport {
        self.ensure_health_arrays();
        let mut report = DamageReport::default();
        let radius = radius.max(0.1);
        let severity = severity.clamp(0.0, 4.0);
        if severity <= 0.0 {
            return report;
        }
        for i in 0..self.ids.len() {
            if self.health[i] <= 0.0 {
                continue;
            }
            let dx = SpatialGrid::wrapped_dx(self.x[i], cx);
            let dy = self.y[i] - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist >= radius {
                continue;
            }
            let mut exposure = (1.0 - dist / radius).powf(1.35) * severity;
            if self.inside_home[i] {
                exposure *= 0.28;
            }
            if exposure <= 0.01 {
                continue;
            }
            report.exposed += 1;
            self.health[i] = (self.health[i] - exposure * 0.75).clamp(0.0, 1.0);
            self.energy[i] -= exposure * 42.0;

            // Deterministic wound typing from the victim's stable id and
            // position; no RNG is consumed by damage pulses.
            let hash = self.ids[i]
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (self.x[i].to_bits() as u64).rotate_left(17)
                ^ (self.y[i].to_bits() as u64).rotate_left(31);
            let (kind, location) = Self::classify_damage(cause, hash);
            let severity = (exposure * 0.90).clamp(0.01, 1.0);
            self.add_injury(i, kind, location, severity);

            if self.health[i] <= 0.0 || self.energy[i] <= 0.0 {
                self.health[i] = 0.0;
                self.energy[i] = 0.0;
                if self.death_cause[i].is_none() {
                    self.death_cause[i] = Some(cause);
                }
                self.injury.blood.spawn(self.x[i], self.y[i], 0.65);
                self.injury.distress.emit(
                    self.x[i],
                    self.y[i],
                    1.0,
                    DistressKind::DeathRattle,
                    self.ids[i],
                );
                report.killed += 1;
            } else {
                report.injured += 1;
                if exposure > 0.38 {
                    report.displaced += 1;
                    self.tribe_id[i] = None;
                    self.home_id[i] = None;
                    self.home_x[i] = self.x[i];
                    self.home_y[i] = self.y[i];
                    self.inside_home[i] = false;
                    // Move survivors away from the epicenter so they do not
                    // instantly re-settle inside the damaged zone.
                    let push = radius + 6.0;
                    let (ux, uy) = if dist > 1e-3 {
                        (dx / dist, dy / dist)
                    } else {
                        (1.0, 0.0)
                    };
                    self.x[i] = (cx + ux * push).rem_euclid(GRID_W as f32);
                    self.y[i] = (cy + uy * push).clamp(10.0, (GRID_H - 11) as f32);
                }
            }
        }
        report
    }

    /// Build a compact situation for every being and let its mind plan. This
    /// runs before the parallel reflex pass and is the only sequential
    /// autonomy work in the hot loop.
    fn compute_autonomy_intents(
        &mut self,
        planet: &Planet,
        hazards: &HazardsSystem,
        day_phase: f32,
        dt_days: f32,
        day: f64,
        kin_proximity: &[KinProximity],
    ) -> Vec<AutonomyIntent> {
        let n = self.active_len();
        if n == 0 {
            return Vec::new();
        }
        // Dormant rows do not plan. Averaging only over the active prefix keeps
        // the same numbers as before when the whole population is active.
        let avg_wealth = (self.wealth[..n].iter().sum::<f32>() / n as f32).max(8.0);
        let (focus_x, focus_y, focus_radius) = self.cognition_focus;
        let focus_r2 = focus_radius * focus_radius;
        // At high speed a substep can cover a large slice of a day. Planning
        // every tick would be wasteful, so minds refresh on a bounded stride
        // and keep executing their cached intention in between. Normal-speed
        // play still refreshes every tick.
        let global_stride = if dt_days > 0.60 {
            8
        } else if dt_days > 0.30 {
            4
        } else if dt_days > 0.12 {
            2
        } else {
            1
        };
        let step_count = self.step_count;
        // Building each `Situation` is read-only, and `plan_minds` below only
        // touches the owning mind row. Both passes are therefore independent
        // per citizen and run in parallel with identical results.
        let situations: Vec<Option<Situation>> = (0..n)
            .into_par_iter()
            .map(|i| {
                // Autonomy uses the same cognition LOD as the reflex brain. A
                // distant being keeps its last intention for a few ticks
                // instead of paying planning cost on every substep.
                let dxf = SpatialGrid::wrapped_dx(self.x[i], focus_x);
                let dyf = self.y[i] - focus_y;
                let d2f = dxf * dxf + dyf * dyf;
                let interval = if d2f <= focus_r2 {
                    1
                } else if d2f <= focus_r2 * 4.0 {
                    2
                } else if d2f <= focus_r2 * 16.0 {
                    4
                } else {
                    8
                };
                let interval = interval.max(global_stride);
                let due = ((step_count as usize).wrapping_add(i) & (interval - 1)) == 0;
                if !due {
                    return None;
                }
                let x = self.x[i];
                let y = self.y[i];
                let food = planet.biomass[planet.idx_at(x, y)];
                let danger = hazards.hazard_at(x, y);
                let health = if self.infection_strain[i].is_some() {
                    0.55
                } else {
                    1.0
                };
                let home = self
                    .home_id[i]
                    .map(|_| (self.home_x[i], self.home_y[i]));
                let school = if self.has_school_target[i] {
                    Some((self.school_x[i], self.school_y[i]))
                } else {
                    None
                };
                let school_gap = school.is_some()
                    && (self.school_archive_mask[i] & !self.discoveries[i]) != 0;
                let work = self.work_id[i].map(|_| (self.work_x[i], self.work_y[i]));
                let tech = self.discoveries[i].count_ones() as f32 / 14.0;
                let status =
                    (self.education_level[i] * 0.55 + tech * 0.30 + (self.wealth[i] / 200.0).min(0.15))
                        .clamp(0.0, 1.0);
                let lifespan = (280.0 * self.genome[i].longevity_gene).max(1.0);
                let openness = self
                    .autonomy
                    .mind(i)
                    .map(|m| m.culture_openness)
                    .unwrap_or(0.5);
                // A wild frontier is always visible, but a settled citizen still
                // needs a strong learned Explore goal to choose it over work and
                // family. Nomads get an extra pull because they have no home.
                let frontier = {
                    let base = (self.ids[i] as f32 * 0.618_034 + step_count as f32 * 0.071)
                        .rem_euclid(TAU);
                    let dist = 70.0 + (self.ids[i] % 91) as f32;
                    let mut found = None;
                    for k in 0..4 {
                        let a = base + k as f32 * TAU / 4.0;
                        let cx = (x + a.cos() * dist).rem_euclid(GRID_W as f32);
                        let cy = (y + a.sin() * dist).clamp(9.0, (GRID_H - 10) as f32);
                        if !planet.is_water_at(cx, cy) {
                            found = Some((cx, cy));
                            break;
                        }
                    }
                    found
                };
                let kin = kin_proximity.get(i).copied().unwrap_or_default();
                let kin_target = kin
                    .nearest
                    .map(|(j, _)| (self.x[j], self.y[j]));
                Some(Situation {
                    day,
                    x,
                    y,
                    world_w: GRID_W as f32,
                    world_h: GRID_H as f32,
                    energy_frac: (self.energy[i] / self.max_energy[i]).clamp(0.0, 1.0),
                    local_food: food,
                    danger,
                    health,
                    social_need: self.social_need[i],
                    wealth: self.wealth[i],
                    peer_wealth: avg_wealth,
                    status,
                    age_frac: (self.age_days[i] / lifespan).clamp(0.0, 1.0),
                    offspring: kin.living_children as u32,
                    kin_nearby: kin.nearby,
                    has_partner: kin.has_partner,
                    partner_bond: kin.partner_bond,
                    kin_target,
                    home,
                    school,
                    work,
                    work_window: work_window_open(day_phase),
                    leader: None,
                    school_gap,
                    trade_available: work.is_some(),
                    frontier,
                    tribe_center: None,
                    grievance: 0.0,
                    culture_openness: openness,
                    day_phase,
                })
            })
            .collect();
        let mut intents = self.autonomy.plan_minds(&situations, dt_days, day);
        self.shape_social_life(&mut intents, day, day_phase);
        intents
    }

    /// Children and enrolled students socialise in smaller groups near home
    /// or school, never around the settlement's central fire.
    fn is_social_child(&self, i: usize) -> bool {
        let age_years = self.age_days[i] / 365.25;
        age_years < 18.0 || (self.has_school_target[i] && self.work_id[i].is_none())
    }

    /// Deterministic attendance priority. Loneliness is the main term; the
    /// id/day hash breaks ties differently every day, so the same dozen
    /// citizens do not monopolise the gathering forever.
    fn social_priority(&self, i: usize, day_key: u64) -> f32 {
        let jitter = unit_hash(self.ids[i] ^ day_key.wrapping_mul(0xA24B_AED4_963E_E407));
        self.social_need[i].clamp(0.0, 1.0) * 0.85 + jitter * 0.15
    }

    /// The settlement's public centre. Homes cluster around the hearth, so
    /// their mean is a stable, save-free stand-in for the fire/plaza.
    fn settlement_social_core(&self, members: &[usize]) -> (f32, f32) {
        let mut sx = 0.0_f32;
        let mut sy = 0.0_f32;
        let mut count = 0usize;
        for &i in members {
            if self.home_id[i].is_some() {
                sx += self.home_x[i];
                sy += self.home_y[i];
                count += 1;
            }
        }
        if count == 0 {
            for &i in members {
                sx += self.x[i];
                sy += self.y[i];
                count += 1;
            }
        }
        if count == 0 {
            (0.0, 0.0)
        } else {
            (sx / count as f32, sy / count as f32)
        }
    }

    /// The busiest real workplace away from the central hearth serves as the
    /// market/plaza venue. It is derived from existing `work_id` assignments,
    /// not from a new building registry or save field.
    fn settlement_social_market(
        &self,
        members: &[usize],
        core: (f32, f32),
    ) -> Option<(f32, f32)> {
        let mut counts: BTreeMap<(u32, u32), (usize, f32, f32)> = BTreeMap::new();
        for &i in members {
            if self.work_id[i].is_none() {
                continue;
            }
            let (wx, wy) = (self.work_x[i], self.work_y[i]);
            if !wx.is_finite() || !wy.is_finite() {
                continue;
            }
            if social_distance2(wx, wy, core.0, core.1)
                < SOCIAL_VENUE_SPACING * SOCIAL_VENUE_SPACING
            {
                continue;
            }
            let row = counts.entry((wx.to_bits(), wy.to_bits())).or_insert((0, wx, wy));
            row.0 += 1;
        }
        let mut rows: Vec<(usize, f32, f32)> = counts.into_values().collect();
        rows.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| a.1.total_cmp(&b.1))
                .then_with(|| a.2.total_cmp(&b.2))
        });
        rows.first().map(|&(_, x, y)| (x, y))
    }

    /// A denied social plan falls back to a real duty instead of lingering at
    /// the venue as a visible extra body.
    fn denied_social_intent(
        &self,
        i: usize,
        day_phase: f32,
        mut intent: AutonomyIntent,
    ) -> AutonomyIntent {
        if self.work_id[i].is_some() && work_window_open(day_phase) {
            intent.action = AutonomyAction::Work;
            intent.target = Some((self.work_x[i], self.work_y[i]));
        } else if self.has_school_target[i] && work_window_open(day_phase) {
            intent.action = AutonomyAction::Study;
            intent.target = Some((self.school_x[i], self.school_y[i]));
        } else if self.home_id[i].is_some() {
            intent.action = AutonomyAction::Rest;
            intent.target = Some((self.home_x[i], self.home_y[i]));
        } else {
            intent.action = AutonomyAction::Forage;
            intent.target = None;
        }
        intent
    }

    /// Cap and place social life after the individual plans are built.
    ///
    /// This is deliberately a settlement-level pass: autonomy can decide that
    /// one person wants company, but only the settlement knows how many people
    /// are already out and where the public places are. No state is stored,
    /// so the whole policy is derived from ids, day, needs, homes and jobs.
    fn shape_social_life(&mut self, intents: &mut [AutonomyIntent], day: f64, day_phase: f32) {
        let n = intents.len().min(self.ids.len());
        if n == 0 {
            return;
        }
        let social_total = intents[..n]
            .iter()
            .filter(|intent| intent.action == AutonomyAction::Socialize)
            .count();
        // A lone citizen keeps exactly the plan autonomy produced. There is no
        // crowd to cap and no reason to move their chosen meeting place.
        if social_total <= 1 {
            return;
        }

        let day_key = if day.is_finite() && day >= 0.0 {
            day.floor() as u64
        } else {
            0
        };
        let mut members_by_tribe: BTreeMap<Option<u32>, Vec<usize>> = BTreeMap::new();
        let mut candidates_by_tribe: BTreeMap<Option<u32>, Vec<usize>> = BTreeMap::new();
        for i in 0..n {
            members_by_tribe
                .entry(self.tribe_id[i])
                .or_default()
                .push(i);
            if intents[i].action == AutonomyAction::Socialize {
                candidates_by_tribe
                    .entry(self.tribe_id[i])
                    .or_default()
                    .push(i);
            }
        }

        for (tribe, mut candidates) in candidates_by_tribe {
            // A lone socialiser in a settlement keeps the meeting place its
            // own mind chose; there is no crowd to redistribute.
            if candidates.len() <= 1 {
                continue;
            }
            let all_members = members_by_tribe
                .get(&tribe)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            candidates.sort_by(|&a, &b| {
                self.social_priority(b, day_key)
                    .total_cmp(&self.social_priority(a, day_key))
                    .then_with(|| self.ids[a].cmp(&self.ids[b]))
            });

            let mut children = Vec::new();
            let mut adults = Vec::new();
            let mut denied = Vec::new();
            for &i in &candidates {
                if self.is_social_child(i) {
                    if children.len() < CHILD_SOCIAL_GATHERING_CAP {
                        children.push(i);
                    } else {
                        denied.push(i);
                    }
                } else {
                    adults.push(i);
                }
            }
            let adult_room = SOCIAL_GATHERING_CAP.saturating_sub(children.len());
            let mut selected_adults = Vec::with_capacity(adults.len().min(adult_room));
            for (pos, &i) in adults.iter().enumerate() {
                if pos < adult_room {
                    selected_adults.push(i);
                } else {
                    denied.push(i);
                }
            }

            let core = self.settlement_social_core(all_members);
            let market = self.settlement_social_market(all_members, core);
            let core_key = 0x4845_4152_5448_0001_u64;
            let market_key = 0x4D41_524B_4554_0002_u64;
            let tribe_key = tribe.unwrap_or(0) as u64;
            let venue_shift = (splitmix64(day_key ^ tribe_key.rotate_left(19)) % 8) as usize;

            let mut choices: Vec<u8> = vec![0];
            if market.is_some() {
                choices.push(1);
            }
            if selected_adults.iter().any(|&i| self.home_id[i].is_some()) {
                choices.push(2);
            }
            let mut slot_ranks: BTreeMap<u64, usize> = BTreeMap::new();
            for (rank, &i) in selected_adults.iter().enumerate() {
                let choice = choices[(rank + venue_shift) % choices.len()];
                let (venue, key) = match choice {
                    1 => (market.unwrap_or(core), market_key),
                    2 if self.home_id[i].is_some() => (
                        (self.home_x[i], self.home_y[i]),
                        0x484F_4D45_0000_0000_u64
                            ^ self.home_id[i].map(u64::from).unwrap_or(0),
                    ),
                    _ => (core, core_key),
                };
                let slot_rank = slot_ranks.entry(key).or_insert(0);
                intents[i].target = Some(social_slot_target(
                    venue,
                    self.ids[i],
                    day_key,
                    key,
                    *slot_rank,
                ));
                *slot_rank += 1;
                self.autonomy.set_cached_intent(i, intents[i]);
            }

            for &i in &children {
                let (venue, key) = if self.has_school_target[i] {
                    (
                        (self.school_x[i], self.school_y[i]),
                        0x5343_484F_4F4C_0000_u64
                            ^ self.school_building_id[i].map(u64::from).unwrap_or(0),
                    )
                } else if self.home_id[i].is_some() {
                    (
                        (self.home_x[i], self.home_y[i]),
                        0x484F_4D45_0000_0000_u64
                            ^ self.home_id[i].map(u64::from).unwrap_or(0),
                    )
                } else {
                    (core, core_key)
                };
                let slot_rank = slot_ranks.entry(key).or_insert(0);
                intents[i].target = Some(social_slot_target(
                    venue,
                    self.ids[i],
                    day_key,
                    key,
                    *slot_rank,
                ));
                *slot_rank += 1;
                self.autonomy.set_cached_intent(i, intents[i]);
            }

            for &i in &denied {
                intents[i] = self.denied_social_intent(i, day_phase, intents[i]);
                self.autonomy.set_cached_intent(i, intents[i]);
            }
        }
    }

    pub fn step(
        &mut self,
        planet: &mut Planet,
        fauna: &mut FaunaWorld,
        hazards: &mut HazardsSystem,
        dt_days: f32,
        year: f64,
        day_phase: f32,
        max_beings: usize,
        cohorts: &mut CohortSystem,
        courtship: &mut CourtshipSystem,
    ) {
        let t0 = Instant::now();
        #[cfg(test)]
        let mut phase = t0;
        self.step_count = self.step_count.wrapping_add(1);
        self.full_think_count = 0;
        self.skipped_think_count = 0;
        self.ensure_health_arrays();
        // Blood fades and old distress signals expire regardless of how many
        // agents are currently active.
        self.injury.step(dt_days);
        self.ensure_lod_layout();
        self.sync_cohort_lod(
            planet,
            cohorts,
            self.cognition_focus,
            self.cohort_transition_budget,
        );
        self.reconcile_cohorts(planet, cohorts, max_beings);
        let n = self.active_len();
        if self.ids.is_empty() {
            if self.nursery_enabled {
                self.extinction_reboots += 1;
                self.spawn_proto_beings(planet, 160);
            }
            self.last_step_ms = 0.0;
            return;
        }
        if dt_days <= 0.0 || n == 0 {
            self.last_step_ms = 0.0;
            return;
        }

        // Pending screams/agonized signals from the previous tick affect
        // morale before this tick's decisions are made.
        self.process_distress_events();

        // Restored worlds replace the parallel being vectors wholesale; keep
        // the autonomy minds aligned by stable citizen id.
        let mind_seed = self
            .ids
            .first()
            .copied()
            .unwrap_or(1)
            .wrapping_mul(0xA24B_AED4_963E_E407);
        self.autonomy.ensure_synced(
            &self.ids,
            &self.personality,
            &self.culture,
            mind_seed,
        );
        self.innovation.ensure_synced(&self.ids);
        // Live culture/tool rows follow the same stable-id contract. On a
        // fresh world they are already parallel; after a load they are rebuilt
        // from persisted discoveries and the physical `has_tool` flag.
        self.ensure_live_culture_sync();

        // Belief rows are aligned by stable citizen id and hearsay forgets
        // slowly. This is also the migration point for saves that predate the
        // belief layer.
        self.beliefs.ensure_synced(&self.ids);
        self.beliefs.tick(dt_days as f64);

        // Autonomy plans before the reflex brains think, so a learned goal can
        // pre-empt the older scripted home/school/work priorities below.
        let autonomy_day = year * 365.25;
        self.innovation.expire_demos(autonomy_day as f32);
        #[cfg(test)]
        crate::sim::perf_probe::lap("beings.sync", &mut phase);
        // Real partnerships form from mutual remembered bonds, then every
        // planner sees the resulting partner/children/kin geography. One
        // id->row map serves both passes instead of rebuilding it twice.
        #[cfg(test)]
        let mut plan_at = Instant::now();
        let idx_of = self.id_index_map();
        #[cfg(test)]
        crate::sim::perf_probe::add("beings.idmap", plan_at);
        #[cfg(test)]
        let mut plan_at = Instant::now();
        // Bond formation is a slow social process, not a reflex. Rechecking it
        // every tick is redundant; a short cadence only delays a new
        // partnership by a few frames while everyone keeps their full
        // remembered bonds in between.
        if self.step_count % 4 == 0 {
            self.update_partnerships(year, autonomy_day, &idx_of);
        }
        #[cfg(test)]
        crate::sim::perf_probe::add("beings.partnerships", plan_at);
        #[cfg(test)]
        let mut plan_at = Instant::now();
        let kin_proximity = self.real_kin_proximity(&idx_of);
        #[cfg(test)]
        crate::sim::perf_probe::add("beings.kin", plan_at);
        #[cfg(test)]
        let mut plan_at = Instant::now();
        let autonomy_intents = self.compute_autonomy_intents(
            planet,
            hazards,
            day_phase,
            dt_days.min(0.45),
            autonomy_day,
            &kin_proximity,
        );
        #[cfg(test)]
        crate::sim::perf_probe::add("beings.intents", plan_at);
        #[cfg(test)]
        crate::sim::perf_probe::lap("beings.autonomy", &mut phase);

        for strain in &mut hazards.strains {
            if strain.total_cases == 0 && n > 0 {
                let seeds = 4.min(n);
                for _ in 0..seeds {
                    let idx = self.rng.gen_range(0..n);
                    if self.infection_strain[idx].is_none() {
                        self.infection_strain[idx] = Some(strain.id);
                        self.infection_days[idx] = strain.duration_days;
                        strain.total_cases += 1;
                        hazards.total_infections += 1;
                    }
                }
            }
        }

        let sim_dt = dt_days.min(0.45);
        self.spatial.rebuild(&self.x[..n], &self.y[..n]);
        let fauna_active = fauna.active_len();
        fauna
            .spatial
            .rebuild(&fauna.x[..fauna_active], &fauna.y[..fauna_active]);

        let ids = &self.ids;
        let xs = &self.x;
        let ys = &self.y;        let angles = &self.angle;
        let energies = &self.energy;
        let max_energies = &self.max_energy;
        let healths = &self.health;
        let pains = &self.pain;
        let shocks = &self.shock;
        let morales = &self.morale;
        let ages = &self.age_days;
        let genomes = &self.genome;
        let personalities = &self.personality;
        let home_ids = &self.home_id;
        let hxs = &self.home_x;
        let hys = &self.home_y;
        let lexicons = &self.lexicons;
        let speaking = &self.speaking;
        let spoken_word = &self.spoken_word;
        let infected = &self.infection_strain;
        let mem_fx = &self.mem_food_x;
        let mem_fy = &self.mem_food_y;
        let mem_fstr = &self.mem_food_str;
        let carried_mats = &self.carried_mats;
        let discoveries = &self.discoveries;
        let has_school = &self.has_school_target;
        let school_xs = &self.school_x;
        let school_ys = &self.school_y;
        let has_work = &self.has_work_target;
        let work_xs = &self.work_x;
        let work_ys = &self.work_y;
        let work_ids = &self.work_id;
        let mine_entrances = &self.mine_entrance;
        let mine_xs = &self.mine_x;
        let mine_ys = &self.mine_y;
        let b_spatial = &self.spatial;
        let f_spatial = &fauna.spatial;
        let fx = &fauna.x;
        let fy = &fauna.y;
        let fsp = &fauna.species;
        let planet_ref: &Planet = planet;
        let hazards_ref: &HazardsSystem = hazards;
        let last_outputs = &self.last_outputs;
        let social_needs = &self.social_need;
        let heard_trusts = &self.heard_trust;
        let has_tools = &self.has_tool;
        let roles = &self.role;
        let inside_homes = &self.inside_home;
        let wealths = &self.wealth;
        let autonomy_ints = &autonomy_intents;
        let kin_prox = &kin_proximity;
        let (focus_x, focus_y, focus_radius) = self.cognition_focus;
        let focus_r2 = focus_radius * focus_radius;
        let tick = self.step_count;

        // Belief-shaped perception for this tick. Citizens steer by what they
        // think they know: a believed-poisoned patch weakens the remembered
        // food pull, and believed danger is fed to the brain exactly like a
        // real hazard (without applying any real damage).
        let (belief_food_bias, belief_danger): (Vec<f32>, Vec<f32>) = (0..n)
            .into_par_iter()
            .map(|i| {
                (
                    self.beliefs.food_memory_bias(
                        i,
                        self.mem_food_x[i],
                        self.mem_food_y[i],
                    ),
                    self.beliefs.believed_danger(i, self.x[i], self.y[i]),
                )
            })
            .unzip();
        #[cfg(test)]
        crate::sim::perf_probe::lap("beings.beliefs", &mut phase);

        let mut decisions: Vec<BeingDecision> = Vec::with_capacity(n);
        // Full-thought traces are written straight into their own bounded ring
        // from the parallel pass. Each row owns its trace, so this is the same
        // push the sequential apply loop used to do, without copying the large
        // `TraceEntry` through `BeingDecision` first.
        if self.traces.len() < n {
            self.traces.resize_with(n, BeingTrace::new);
        }
        let trace_rows: &mut [BeingTrace] = &mut self.traces[..n];
        self.brains[..n]
            .par_iter_mut()
            .zip(trace_rows.par_iter_mut())
            .enumerate()
            .map(|(i, (brain, trace))| {
                let qx = xs[i];
                let qy = ys[i];
                let ang = angles[i];
                let range = genomes[i].sensor_range;

                // Cognition LOD: agents near the camera think every tick,
                // distant agents refresh their brain every 2-4 ticks and keep
                // acting on their last intention. This is the main safeguard
                // that lets the population grow without melting the CPU.
                let dxf = SpatialGrid::wrapped_dx(qx, focus_x);
                let dyf = qy - focus_y;
                let d2f = dxf * dxf + dyf * dyf;
                let interval = if d2f <= focus_r2 {
                    1
                } else if d2f <= focus_r2 * 4.0 {
                    2
                } else if d2f <= focus_r2 * 16.0 {
                    4
                } else {
                    8
                };
                let due = ((tick as usize).wrapping_add(i) & (interval - 1)) == 0;
                if !due {
                    let out = last_outputs[i];
                    let sprint = out[3] > 0.35 && energies[i] > 20.0;
                    let mut base_speed =
                        (out[1] * 0.55 + 0.55).clamp(0.15, 1.15) * 9.0 * genomes[i].speed_gene;
                    if infected[i].is_some() {
                        base_speed *= 0.82;
                    }
                    let speed = if sprint { base_speed * 1.6 } else { base_speed };
                    let mut cached_angle = wrap_angle(ang + out[0] * 2.8 * sim_dt);
                    let autonomous = autonomy_ints[i];
                    let mining = mine_entrances[i].is_some();
                    let going_home = autonomous.action == AutonomyAction::Rest;
                    let going_to_school = autonomous.action == AutonomyAction::Study;
                    let going_to_work = autonomous.action == AutonomyAction::Work
                        && (work_ids[i].is_some() || mining);
                    let steering = match autonomous.action {
                        AutonomyAction::Rest if home_ids[i].is_some() => {
                            let (ox, oy) = crowd_offset(ids[i], 0x1001, 0.35, 0.85);
                            Some((hxs[i] + ox, hys[i] + oy))
                        }
                        AutonomyAction::Study if has_school[i] => {
                            let (ox, oy) = crowd_offset(ids[i], 0x2002, 2.2, 3.8);
                            Some((school_xs[i] + ox, school_ys[i] + oy))
                        }
                        AutonomyAction::Work if work_ids[i].is_some() => {
                            let (ox, oy) = crowd_offset(ids[i], 0x3003, 0.7, 1.8);
                            Some((work_xs[i] + ox, work_ys[i] + oy))
                        }
                        AutonomyAction::Work if mining => Some((mine_xs[i], mine_ys[i])),
                        AutonomyAction::Explore
                        | AutonomyAction::Socialize
                        | AutonomyAction::SeekStatus => autonomous.target,
                        _ if mining && energies[i] > max_energies[i] * 0.35 => {
                            Some((mine_xs[i], mine_ys[i]))
                        }
                        _ => None,
                    };
                    if let Some((tx, ty)) = steering {
                        let dx = SpatialGrid::wrapped_dx(qx, tx);
                        let dy = ty - qy;
                        if dx * dx + dy * dy > 1.8 * 1.8 {
                            let trust = plan_trust(autonomous.urgency, out[13]);
                            cached_angle = follow_heading(cached_angle, dy.atan2(dx), trust);
                        }
                    }
                    let condition = (0.55 + healths[i] * 0.45 - pains[i] * 0.25).clamp(0.35, 1.0);
                    let speed = speed * condition;
                    return BeingDecision {
                        angle: cached_angle,
                        speed,
                        eat_hunt: out[2],
                        sprint,
                        reproduce: out[4] > 0.1,
                        speaking: false,
                        spoken_word: 0,
                        spoken_ctx: CommContext::Gather,
                        proto_context: ContextVec::ZERO,
                        live_context: LiveSignalMeaning::Place,
                        heard_word: None,
                        heard_meaning: 0.0,
                        heard_pos: None,
                        heard_speaker_idx: None,
                        nearest_kin_idx: None,
                        prey_target: None,
                        pred_near_d2: 999.0,
                        pred_spotted: false,
                        hazard_here: 0.0,
                        going_home,
                        going_to_school,
                        going_to_work,
                        harvest_drive: out[8],
                        invent_teach_drive: out[9],
                        dialogue_drive: out[10],
                        dialogue_topic: out[11],
                        give_drive: out[12],
                        fight_flee: out[13],
                        migrate_drive: out[14],
                        rest_drive: out[15],
                        freshly_thought: false,
                        outputs: out,
                    };
                }

                let (sin_a, cos_a) = ang.sin_cos();

                let local_food = planet_ref.biomass[planet_ref.idx_at(qx, qy)];
                let fwd_x = (qx + cos_a * 4.5).rem_euclid(GRID_W as f32);
                let fwd_y = (qy + sin_a * 4.5).clamp(8.0, (GRID_H - 9) as f32);
                let back_x = (qx - cos_a * 4.0).rem_euclid(GRID_W as f32);
                let back_y = (qy - sin_a * 4.0).clamp(8.0, (GRID_H - 9) as f32);
                let left_x = (qx - sin_a * 4.5).rem_euclid(GRID_W as f32);
                let left_y = (qy + cos_a * 4.5).clamp(8.0, (GRID_H - 9) as f32);
                let right_x = (qx + sin_a * 4.5).rem_euclid(GRID_W as f32);
                let right_y = (qy - cos_a * 4.5).clamp(8.0, (GRID_H - 9) as f32);

                let food_fwd = (planet_ref.biomass[planet_ref.idx_at(fwd_x, fwd_y)]
                    - planet_ref.biomass[planet_ref.idx_at(back_x, back_y)])
                .clamp(-1.0, 1.0);
                let food_side = (planet_ref.biomass[planet_ref.idx_at(left_x, left_y)]
                    - planet_ref.biomass[planet_ref.idx_at(right_x, right_y)])
                .clamp(-1.0, 1.0);

                let water_ahead = if planet_ref.is_water_at(fwd_x, fwd_y)
                    || qy < 14.0
                    || qy > (GRID_H - 15) as f32
                {
                    1.0
                } else {
                    0.0
                };

                let mut prey_dist_norm = 0.0;
                let mut prey_ang_norm = 0.0;
                let mut prey_target = None;
                if let Some((h_idx, hdx, hdy, hd2)) =
                    f_spatial.query_nearest_prey(usize::MAX, qx, qy, range, fx, fy, fsp, false)
                {
                    let d = hd2.sqrt();
                    prey_dist_norm = (1.0 - d / range).clamp(0.0, 1.0);
                    prey_ang_norm = wrap_angle(hdy.atan2(hdx) - ang) / std::f32::consts::PI;
                    if d < 3.5 {
                        prey_target = Some(h_idx);
                    }
                }

                let mut pred_dist_norm = 0.0;
                let mut pred_ang_norm = 0.0;
                let mut pred_near_d2 = 999.0_f32;
                let mut pred_spotted = false;
                if let Some((_, pdx, pdy, pd2)) =
                    f_spatial.query_nearest_prey(usize::MAX, qx, qy, range, fx, fy, fsp, true)
                {
                    pred_near_d2 = pd2;
                    let d = pd2.sqrt();
                    pred_dist_norm = (1.0 - d / range).clamp(0.0, 1.0);
                    pred_ang_norm = wrap_angle(pdy.atan2(pdx) - ang) / std::f32::consts::PI;
                    if d < 14.0 {
                        pred_spotted = true;
                    }
                }

                let (kin_res, speaker_res, nearby_kin, nearby_sick) = b_spatial.nearest_kin(
                    i,
                    qx,
                    qy,
                    range,
                    xs,
                    ys,
                    speaking,
                    spoken_word,
                    infected,
                );
                let real_kin = kin_prox.get(i).copied().unwrap_or_default();
                let (mut kin_dist_norm, mut kin_ang_norm, mut nearest_kin_idx) = match kin_res {
                    Some((k_idx, kdx, kdy, kd)) => (
                        (1.0 - kd / range).clamp(0.0, 1.0),
                        wrap_angle(kdy.atan2(kdx) - ang) / std::f32::consts::PI,
                        Some((k_idx, kd)),
                    ),
                    None => (0.0, 0.0, None),
                };
                // Prefer a real partner/child/parent over an unrelated person
                // when one is in sensor range. Proximity still supplies the
                // crowd count, but kinship gets the social attention.
                if let Some((kin_idx, kin_d)) = real_kin.nearest {
                    if kin_idx < n {
                        let kdx = SpatialGrid::wrapped_dx(qx, xs[kin_idx]);
                        let kdy = ys[kin_idx] - qy;
                        kin_dist_norm = (1.0 - kin_d / range).clamp(0.0, 1.0);
                        kin_ang_norm =
                            wrap_angle(kdy.atan2(kdx) - ang) / std::f32::consts::PI;
                        nearest_kin_idx = Some((kin_idx, kin_d));
                    }
                }
                let nearby_kin = (nearby_kin + real_kin.nearby as usize * 2).min(8);

                let mut heard_word = None;
                let mut heard_meaning = 0.0_f32;
                let mut heard_pos = None;
                let mut heard_speaker_idx = None;
                if let Some((sp_idx, w)) = speaker_res {
                    heard_speaker_idx = Some(sp_idx);
                    heard_word = Some(w);
                    let (dom_ctx, conf) = lexicons[i].dominant_meaning(w as usize);
                    heard_meaning = match dom_ctx {
                        CommContext::Food | CommContext::Gather => conf,
                        CommContext::Predator | CommContext::Disease | CommContext::Disaster => {
                            -conf
                        }
                    };
                    heard_pos = Some((xs[sp_idx], ys[sp_idx], dom_ctx, conf));
                }

                let mdx = SpatialGrid::wrapped_dx(qx, mem_fx[i]);
                let mdy = mem_fy[i] - qy;
                // A citizen who believes the remembered patch is bad barely
                // steers toward it, even when it is genuinely rich food.
                let mem_strength = (mem_fstr[i] * belief_food_bias[i]).clamp(0.0, 1.0);
                let mem_ang_norm = if mem_strength > 0.05 {
                    wrap_angle(mdy.atan2(mdx) - ang) / std::f32::consts::PI
                } else {
                    0.0
                };

                let sickness = if infected[i].is_some() {
                    1.0
                } else {
                    (nearby_sick as f32 * 0.2).min(0.75)
                };
                let hazard_here = hazards_ref.hazard_at(qx, qy);
                let perceived_hazard = hazard_here.max(belief_danger[i] * 0.85).clamp(0.0, 1.0);
                let tech_norm = (discoveries[i].count_ones() as f32) / 14.0;

                let (home_dist, home_dir) = if home_ids[i].is_some() {
                    let hdx = SpatialGrid::wrapped_dx(qx, hxs[i]);
                    let hdy = hys[i] - qy;
                    let d = (hdx * hdx + hdy * hdy).sqrt();
                    let dir = if d > 1e-3 {
                        (hdy.atan2(hdx) - ang).cos()
                    } else {
                        1.0
                    };
                    ((d / 60.0).clamp(0.0, 1.0), dir.clamp(-1.0, 1.0))
                } else {
                    (1.0, 0.0)
                };
                let home_focus = if home_ids[i].is_some() {
                    if inside_homes[i] {
                        1.0
                    } else {
                        (1.0 - home_dist).clamp(0.0, 1.0)
                    }
                } else {
                    0.0
                };
                // Select what this citizen is actually living through before
                // it speaks. The topic anchors one real need/activity, and all
                // other axes keep their real values below that anchor. This is
                // what stops a peaceful map's near-zero hazard from turning
                // every invented word into "safe ground".
                let lived = LivedState {
                    id: ids[i],
                    tick,
                    energy: (energies[i] / max_energies[i]).clamp(0.0, 1.0),
                    food: (local_food * 0.70 + mem_strength * 0.30).clamp(0.0, 1.0),
                    predator: pred_dist_norm,
                    social_need: social_needs[i],
                    hazard: perceived_hazard,
                    kin: (nearby_kin as f32 / 8.0).clamp(0.0, 1.0),
                    tech: tech_norm,
                    sickness,
                    health: healths[i],
                    has_tool: has_tools[i],
                    work: work_focus(roles[i], autonomy_ints[i].action),
                    rest: if autonomy_ints[i].action == AutonomyAction::Rest {
                        1.0
                    } else {
                        0.0
                    },
                    home: home_focus,
                };
                let proto_context = lived.context(PROTO_TOPIC_SEED);
                let season = (year * std::f64::consts::TAU).sin() as f32;
                let heard_trust_v = heard_trusts[i].clamp(0.0, 1.0);
                let novelty = (1.0 - mem_strength).clamp(0.0, 1.0);

                let inputs: [f32; NUM_INPUTS] = [
                    1.0,
                    (energies[i] / max_energies[i]).clamp(0.0, 1.0),
                    (ages[i] / 280.0).clamp(0.0, 1.0),
                    local_food.clamp(0.0, 1.0),
                    food_fwd,
                    food_side,
                    prey_dist_norm,
                    prey_ang_norm,
                    pred_dist_norm,
                    pred_ang_norm,
                    kin_dist_norm,
                    kin_ang_norm,
                    water_ahead,
                    heard_meaning.clamp(-1.0, 1.0),
                    mem_ang_norm,
                    mem_strength,
                    sickness,
                    perceived_hazard.clamp(0.0, 1.0),
                    (carried_mats[i] / 12.0).clamp(0.0, 1.0),
                    tech_norm,
                    home_dist,
                    home_dir,
                    social_needs[i].clamp(0.0, 1.0),
                    (nearby_kin as f32 / 8.0).clamp(0.0, 1.0),
                    day_phase.clamp(0.0, 1.0),
                    season,
                    0.0,
                    0.0,
                    heard_trust_v,
                    if has_tools[i] { 1.0 } else { 0.0 },
                    (wealths[i] / 100.0).clamp(0.0, 1.0),
                    novelty,
                ];

                let out = brain.forward(&inputs);
                brain.observe_world(&inputs, &out);
                trace.push(TraceEntry {
                    tick,
                    day: autonomy_day,
                    inputs,
                    outputs: out,
                    action: action_from_outputs(&out),
                    reward: 0.0,
                    energy: energies[i],
                    recurrent: brain.is_recurrent(),
                });
                let mut new_ang = wrap_angle(ang + out[0] * 2.8 * sim_dt);
                let sprint = out[3] > 0.35 && energies[i] > 20.0;
                let mut base_speed =
                    (out[1] * 0.55 + 0.55).clamp(0.15, 1.15) * 9.0 * genomes[i].speed_gene;
                if infected[i].is_some() {
                    base_speed *= 0.82;
                }
                let mut speed = if sprint { base_speed * 1.6 } else { base_speed };
                // Pain slows every action; shock can incapacitate outright.
                speed *= (0.55 + healths[i] * 0.45
                    - pains[i] * 0.25
                    - shocks[i] * 0.55
                    + (morales[i] - 0.55) * 0.20)
                    .clamp(0.0, 1.0);
                if shocks[i] > 0.62 {
                    speed *= (1.0 - (shocks[i] - 0.62) * 2.6).clamp(0.0, 1.0);
                }
                // Flooded ground is a real, bounded movement cost. It is read
                // from the existing standing-water field, so no save data or
                // new simulation state is introduced.
                let flood = planet_ref.standing_water[planet_ref.idx_at(qx, qy)];
                if flood.is_finite() && flood > 0.10 {
                    speed *= 1.0 - ((flood - 0.10) * 0.55).clamp(0.0, 0.42);
                }

                // The long-horizon plan decides home, school and work goals.
                // How tightly the body follows that plan is the learned weight
                // of the goal, not a hard override. A predator or a hazard
                // hands the turn back to the reflex brain.
                let autonomous = autonomy_ints[i];
                let steer_trust = plan_trust(
                    autonomous.urgency,
                    out[13].max(if pred_spotted || perceived_hazard > 0.25 {
                        0.5
                    } else {
                        0.0
                    }),
                );
                let mut going_home = false;
                let mut going_to_school = false;
                let mut going_to_work = false;
                if autonomous.action == AutonomyAction::Rest && home_ids[i].is_some() {
                    let (ox, oy) = crowd_offset(ids[i], 0x1001, 0.35, 0.85);
                    let hx = hxs[i] + ox;
                    let hy = hys[i] + oy;
                    let hdx = SpatialGrid::wrapped_dx(qx, hx);
                    let hdy = hy - qy;
                    let hd2 = hdx * hdx + hdy * hdy;
                    if hd2 > 1.8 * 1.8 {
                        new_ang = follow_heading(new_ang, hdy.atan2(hdx), steer_trust);
                    } else {
                        speed *= 0.15;
                    }
                    going_home = true;
                } else if autonomous.action == AutonomyAction::Study && has_school[i] {
                    let (seat_x, seat_y) = crowd_offset(ids[i], 0x2002, 2.2, 3.8);
                    let sx_target = school_xs[i] + seat_x;
                    let sy_target = school_ys[i] + seat_y;
                    let sdx = SpatialGrid::wrapped_dx(qx, sx_target);
                    let sdy = sy_target - qy;
                    let sd2 = sdx * sdx + sdy * sdy;
                    if sd2 > 1.8 * 1.8 {
                        new_ang = follow_heading(new_ang, sdy.atan2(sdx), steer_trust);
                    } else {
                        speed *= 0.20;
                    }
                    going_to_school = true;
                } else if autonomous.action == AutonomyAction::Work
                    && (work_ids[i].is_some() || mine_entrances[i].is_some())
                {
                    // Daily commute: artisans, scholars, healers and miners
                    // actually walk to their workplace or mine portal and can
                    // be watched working inside at deep zoom.
                    let (wx_target, wy_target) = if mine_entrances[i].is_some()
                        && work_ids[i].is_none()
                    {
                        (mine_xs[i], mine_ys[i])
                    } else {
                        let (ox, oy) = crowd_offset(ids[i], 0x3003, 0.7, 1.8);
                        (work_xs[i] + ox, work_ys[i] + oy)
                    };
                    let wdx = SpatialGrid::wrapped_dx(qx, wx_target);
                    let wdy = wy_target - qy;
                    let wd2 = wdx * wdx + wdy * wdy;
                    if wd2 > 2.4 * 2.4 {
                        new_ang = follow_heading(new_ang, wdy.atan2(wdx), steer_trust);
                    } else {
                        speed *= 0.18;
                    }
                    going_to_work = true;
                } else if matches!(
                    autonomous.action,
                    AutonomyAction::Explore
                        | AutonomyAction::Socialize
                        | AutonomyAction::SeekStatus
                ) {
                    if let Some((tx, ty)) = autonomous.target {
                        let tdx = SpatialGrid::wrapped_dx(qx, tx);
                        let tdy = ty - qy;
                        let td2 = tdx * tdx + tdy * tdy;
                        if td2 > 1.8 * 1.8 {
                            new_ang = follow_heading(new_ang, tdy.atan2(tdx), steer_trust);
                        } else {
                            speed *= 0.25;
                        }
                    }
                } else if let Some((k_idx, kd)) = nearest_kin_idx {
                    // Personal spacing is a soft bias. The brain still owns most
                    // of the turn, so a crowd does not all snap onto one vector.
                    if kd < 2.2 {
                        let away_x = SpatialGrid::wrapped_dx(xs[k_idx], qx);
                        let away_y = qy - ys[k_idx];
                        new_ang = follow_heading(new_ang, away_y.atan2(away_x), 0.45);
                    }
                }

                let speak_thresh = if personalities[i] == Personality::Social {
                    0.22
                } else {
                    0.36
                };
                let is_speaking = out[7] > speak_thresh;
                let word = quantize_word(out[5], out[6]) as u8;
                let ctx = if hazard_here > 0.15 {
                    CommContext::Disaster
                } else if pred_dist_norm > 0.62 {
                    CommContext::Predator
                } else if infected[i].is_some() {
                    CommContext::Disease
                } else if local_food > 0.24 || prey_target.is_some() {
                    CommContext::Food
                } else {
                    CommContext::Gather
                };
                // The live referential channel reports the situation that is
                // actually salient right now. It is derived from world state,
                // never from a predefined word list.
                let live_context = if hazard_here > 0.15
                    || pred_dist_norm > 0.62
                    || pred_spotted
                {
                    LiveSignalMeaning::Danger
                } else if local_food > 0.24 || prey_target.is_some() {
                    LiveSignalMeaning::Food
                } else if nearby_kin > 0 || nearest_kin_idx.is_some() {
                    LiveSignalMeaning::Kin
                } else {
                    LiveSignalMeaning::Place
                };

                BeingDecision {
                    angle: new_ang,
                    speed,
                    eat_hunt: out[2],
                    sprint,
                    reproduce: out[4] > 0.1,
                    speaking: is_speaking,
                    spoken_word: word,
                    spoken_ctx: ctx,
                    proto_context,
                    live_context,
                    heard_word,
                    heard_meaning,
                    heard_pos,
                    heard_speaker_idx,
                    nearest_kin_idx,
                    prey_target,
                    pred_near_d2,
                    pred_spotted,
                    hazard_here,
                    going_home,
                    going_to_school,
                    going_to_work,
                    harvest_drive: out[8],
                    invent_teach_drive: out[9],
                    dialogue_drive: out[10],
                    dialogue_topic: out[11],
                    give_drive: out[12],
                    fight_flee: out[13],
                    migrate_drive: out[14],
                    rest_drive: out[15],
                    freshly_thought: true,
                    outputs: out,
                }
            })
            .collect_into_vec(&mut decisions);
        #[cfg(test)]
        crate::sim::perf_probe::lap("beings.decisions", &mut phase);

        // Open-ended speech is generated sequentially after the parallel brain
        // pass because inventing/strengthening a word mutates the speaker's
        // private lexicon and the world RNG. Every speaking being gets exactly
        // one sound this tick; listeners can then ground it against their own
        // situation vector.
        let mut tick_sounds: Vec<Option<SoundSeq>> = vec![None; n];
        let mut tick_sound_contexts: Vec<Option<ContextVec>> = vec![None; n];
        // Two-word surface utterances built from what a citizen actually said
        // this tick and the word it used last tick. Listeners parse these with
        // their community grammar; nothing here imposes an order.
        let mut tick_utterances: Vec<Option<([u16; 2], [SemRole; 2])>> = vec![None; n];
        // Grammar-ordered sentences composed from real known forms. One per
        // speaking citizen at most; in-memory only.
        let mut tick_sentences: Vec<Option<SpokenSentence>> = vec![None; n];
        // The live referential code rides on the same speech act. A citizen
        // that has something to report emits one bounded symbol from its own
        // production table; no global vocabulary exists.
        let mut tick_live_symbols: Vec<Option<usize>> = vec![None; n];
        let mut tick_live_contexts: Vec<Option<LiveSignalMeaning>> = vec![None; n];
        for i in 0..n {
            if decisions[i].speaking {
                let ctx = decisions[i].proto_context;
                let sound = self.proto_lexicons[i].say(ctx, &mut self.rng);
                tick_sounds[i] = Some(sound);
                tick_sound_contexts[i] = Some(ctx);
                // The previous tick's word is still in `spoken_word` because
                // the apply pass has not run yet. Two grounded words form the
                // utterance a neighbour can parse.
                let previous_word = self.spoken_word[i] as u16;
                let previous_role = SemRole::from_context(self.spoken_ctx[i]);
                let current_role = SemRole::from_context(decisions[i].spoken_ctx);
                tick_utterances[i] = Some((
                    [previous_word, decisions[i].spoken_word as u16],
                    [previous_role, current_role],
                ));
                // A tribe with a learned grammar can express the roles that
                // are actually grounded in this situation. Composition uses
                // only forms already present in the speaker's lexicon; it
                // never invents a word at display time.
                if let Some(tribe_id) = self.tribe_id[i] {
                    if let Some(grammar) = self.language_tracker.grammar(tribe_id) {
                        let v = decisions[i].proto_context.v;
                        let situation = SentenceSituation {
                            // A nearby kin member is a real actor/topic. The
                            // kin axis is the speaker's own grounded sense of
                            // company.
                            agent: decisions[i].nearest_kin_idx.is_some() || v[5] > 120,
                            // An event is salient when danger, sickness, a
                            // hunt, a fight, fatigue, hunger or isolation is
                            // actually present.
                            action: matches!(
                                decisions[i].spoken_ctx,
                                CommContext::Predator
                                    | CommContext::Disease
                                    | CommContext::Disaster
                            ) || decisions[i].prey_target.is_some()
                                || decisions[i].hazard_here > 0.10
                                || decisions[i].fight_flee > 0.55
                                || v[0] > 500
                                || v[1] < -500
                                || v[3] > 500
                                || v[5] < -500
                                || v[7] > 300,
                            // A food or tool referent is present.
                            object: decisions[i].spoken_ctx == CommContext::Food
                                || decisions[i].prey_target.is_some()
                                || v[1] > 120
                                || v[6] > 120,
                            // The parser keeps a place slot, but this producer
                            // only emits the three grounded roles above.
                            place: false,
                        };
                        let sentence =
                            compose_sentence(&self.proto_lexicons[i], grammar, situation);
                        if sentence.len() >= 2 {
                            tick_sentences[i] = Some(sentence);
                        }
                    }
                }
                let meaning = decisions[i].live_context;
                let symbol = self.live_signal_codes[i].produce(meaning);
                tick_live_symbols[i] = Some(symbol);
                tick_live_contexts[i] = Some(meaning);
                self.live_signal
                    .record_production(self.tribe_id[i], symbol, meaning);
            }
        }
        #[cfg(test)]
        crate::sim::perf_probe::lap("beings.speech", &mut phase);

        // Turn-taking: drain replies owed for this tick. Each answer is
        // produced from the listener's own current situation and lexicon; it
        // deliberately does not copy the prompting sound. A listener that is
        // already speaking this tick uses its own independently produced sound
        // as the answer, so no citizen ever emits two sounds in one tick.
        let mut reply_emissions: Vec<Option<ReplyEmission>> = vec![None; n];
        for pending in self.take_due_replies() {
            let Some(&listener) = idx_of.get(&pending.listener_id) else {
                continue;
            };
            if listener >= n || self.ids[listener] != pending.listener_id {
                continue;
            }
            let (reply_sound, reply_context) = if let Some(sound) = tick_sounds[listener] {
                (
                    sound,
                    tick_sound_contexts[listener].unwrap_or(decisions[listener].proto_context),
                )
            } else {
                let context = decisions[listener].proto_context;
                let sound = self.proto_lexicons[listener].say(context, &mut self.rng);
                tick_sounds[listener] = Some(sound);
                tick_sound_contexts[listener] = Some(context);
                (sound, context)
            };
            reply_emissions[listener] = Some(ReplyEmission {
                parent_speaker_id: pending.speaker_id,
                parent_sound: pending.parent_sound,
                reply_sound,
                reply_context,
            });
        }
        // A reply is speech for the next hearing pass even when the brain did
        // not independently choose to speak this tick.
        for i in 0..n {
            if reply_emissions[i].is_some() {
                self.speaking[i] = true;
            }
        }

        // Batched grounding prepass. Every listener that will hear a speaker
        // this tick is resolved in one batch: the optional GPU accelerator runs
        // it when enabled and the batch is large enough, otherwise the identical
        // deterministic CPU kernel does. The per-being loop below only applies
        // the resulting learning update.
        let mut hearing_sounds: Vec<Option<SoundSeq>> = vec![None; n];
        let mut hearing_queries: Vec<Option<ContextVec>> = vec![None; n];
        for i in 0..n {
            if let Some(spk) = decisions[i].heard_speaker_idx {
                if spk < n && spk != i {
                    if let Some(sound) = tick_sounds[spk].or(self.last_sound[spk]) {
                        hearing_sounds[i] = Some(sound);
                        hearing_queries[i] = Some(decisions[i].proto_context);
                    }
                }
            }
        }
        let grounding = crate::sim::proto_language::grounding_hints(
            &self.proto_lexicons,
            &hearing_sounds,
            &hearing_queries,
            &mut self.gpu,
        );
        #[cfg(test)]
        crate::sim::perf_probe::lap("beings.language", &mut phase);

        let mut dead = vec![false; n];
        let mut rewarded = vec![0.0f32; n];
        // Positive listener feedback per speaking citizen, applied to the
        // sender's production table after the per-being pass.
        let mut live_feedback = vec![0.0f32; n];
        let mut live_feedback_count = vec![0u32; n];
        // Honest audience telemetry: filled only when a listener's
        // `hear_from_prepared` call actually grounds the sound with a positive
        // reward. This is the number shown in the dialogue log.
        let mut decoded_counts = vec![0u16; n];
        let mut decoded_names: Vec<[u32; MAX_LISTENER_NAMES]> =
            vec![[u32::MAX; MAX_LISTENER_NAMES]; n];
        let mut prey_killed = Vec::new();
        let mut newborns: Vec<(
            String,
            Personality,
            CultureStyle,
            TechEra,
            f32,
            f32,
            f32,
            f32,
            f32,
            u32,
            BeingGenome,
            NeuralBrain,
            Lexicon,
            ProtoLexicon,
            LiveSignalCode,
            f32,
            u16,
            Option<u32>,
            Option<u32>,
            String,
            SocialPolicy,
            MindSeed,
            u64,
            Option<u64>,
            u32,
        )> = Vec::new();

        #[cfg(all(test, feature = "perf-sections"))]
        let mut apply_sections = [0.0_f64; 10];
        #[cfg(all(test, feature = "perf-sections"))]
        macro_rules! lap_section {
            ($idx:expr, $at:ident) => {{
                let now = Instant::now();
                apply_sections[$idx] += now.duration_since($at).as_secs_f64() * 1_000.0;
                $at = now;
            }};
        }
        for i in 0..n {
            #[cfg(test)]
            let mut section_at = Instant::now();
            let dec = &decisions[i];
            self.angle[i] = dec.angle;
            self.speaking[i] = dec.speaking || reply_emissions[i].is_some();
            self.spoken_word[i] = dec.spoken_word;
            self.spoken_ctx[i] = dec.spoken_ctx;
            self.heard_word[i] = dec.heard_word;
            self.heard_meaning[i] = dec.heard_meaning;
            self.last_outputs[i] = dec.outputs;
            self.build_intent[i] = false;
            if dec.freshly_thought {
                self.full_think_count += 1;
            } else {
                self.skipped_think_count += 1;
            }

            // Remember the people this being actually met. Affinity is high
            // for close kin and decays on the simulated clock.
            if let Some((k_idx, kd)) = dec.nearest_kin_idx {
                if k_idx < n && k_idx != i && kd < 18.0 {
                    let affinity =
                        (0.85 - kd / 24.0).clamp(-0.4, 0.9);
                    self.autonomy.remember_person(
                        i,
                        self.ids[k_idx],
                        self.x[k_idx],
                        self.y[k_idx],
                        affinity,
                        autonomy_day,
                    );
                    if dec.speaking && self.rng.gen_bool(0.05) {
                        self.autonomy
                            .record(i, Outcome::Socialized, autonomy_day, 1.0);
                    }
                }
            }

            if let Some(sound) = tick_sounds[i] {
                self.last_sound[i] = Some(sound);
                self.last_sound_context[i] = tick_sound_contexts[i];
                // Dialogue lines are appended after every listener has been
                // processed, so their counts come from real grounding results
                // rather than the pre-hearing proximity decision.
            }

            // Ground the heard sound against this listener's own situation.
            // Agreement between speaker and listener contexts is the reward
            // signal that lets dialects converge instead of staying noise.
            let mut heard_sound = None;
            let mut heard_sound_context = None;
            let mut heard_sound_reward = 0.0;
            if let Some(sound) = hearing_sounds[i] {
                if let Some(spk) = dec.heard_speaker_idx {
                    if spk < n && spk != i {
                        let speaker_ctx = tick_sound_contexts[spk]
                            .or(self.last_sound_context[spk])
                            .unwrap_or(dec.proto_context);
                        let my_ctx = dec.proto_context;
                        let dx = SpatialGrid::wrapped_dx(self.x[i], self.x[spk]);
                        let dy = self.y[spk] - self.y[i];
                        let dist = (dx * dx + dy * dy).sqrt();
                        let range = self.genome[i].sensor_range.max(1.0);
                        let proximity = (1.0 - dist / range).clamp(0.0, 1.0);
                        let agreement = (1.0 - speaker_ctx.distance(my_ctx) * 0.7).clamp(-0.5, 1.0);
                        let reward = (agreement * 0.75 + proximity * 0.25).clamp(-0.5, 1.0);
                        // Cultural learning is weighted by who is speaking:
                        // close, successful, more-skilled models are copied
                        // faithfully, distant or marginal ones noisily.
                        let prestige = (self.education_level[spk] * 0.50
                            + (self.wealth[spk] / 60.0).clamp(0.0, 0.30)
                            + if self.has_working_tool(spk) { 0.10 } else { 0.0 })
                        .clamp(0.0, 1.0);
                        let closeness =
                            (proximity * 0.65 + self.affection[i] * 0.25 + 0.10).clamp(0.0, 1.0);
                        let skill_gap = (self.education_level[spk] - self.education_level[i])
                            .clamp(-1.0, 1.0);
                        let profile = SpeakerProfile {
                            prestige,
                            skill_gap,
                            closeness,
                            child: self.age_days[i] < 10.0,
                        };
                        let learned_before = self.proto_lexicons[i].learned;
                        let attention = self.proto_lexicons[i].hear_from_prepared(
                            sound,
                            my_ctx,
                            reward,
                            profile,
                            grounding[i],
                            &mut self.rng,
                        );
                        // A decoder is only counted after its lexicon was
                        // actually updated for a positive, attended outcome. A
                        // nearby citizen that could not ground the sound is not
                        // a listener, which is why the old pre-hearing count
                        // overstated every line.
                        if attention > 0.0 && reward > 0.0 {
                            let slot = decoded_counts[spk] as usize;
                            decoded_counts[spk] = decoded_counts[spk].saturating_add(1);
                            if slot < MAX_LISTENER_NAMES {
                                decoded_names[spk][slot] = i as u32;
                            }
                            // Turn-taking: a listener with a social need and a
                            // positive grounding gets the next turn. The answer
                            // is produced next tick from its own context, never
                            // copied from the speaker.
                            let socially_attentive = self.social_need[i]
                                >= REPLY_MIN_SOCIAL_NEED
                                || self.personality[i] == Personality::Social
                                || profile.attention() >= 0.30;
                            let already_answering = reply_emissions.iter().flatten().any(|r| {
                                r.parent_speaker_id == self.ids[spk]
                                    && r.parent_sound.same_form(sound)
                            });
                            if reward >= REPLY_MIN_REWARD
                                && socially_attentive
                                && !already_answering
                                && !self.line_already_answered(self.ids[spk], sound)
                            {
                                self.enqueue_reply(
                                    self.ids[spk],
                                    self.ids[i],
                                    sound,
                                );
                            }
                        }
                        // Ground the live symbol against the listener's own
                        // real situation. The listener updates its private
                        // interpretation table only when the exchange fitted
                        // that situation; the speaker gets the same success
                        // signal and can reinforce its production choice.
                        if let (Some(symbol), Some(speaker_meaning)) =
                            (tick_live_symbols[spk], tick_live_contexts[spk])
                        {
                            let my_meaning = dec.live_context;
                            let predicted = self.live_signal_codes[i].decode(symbol);
                            self.live_signal
                                .record_decoding(self.tribe_id[i], predicted == speaker_meaning);
                            self.live_signal_codes[i].observe(
                                symbol,
                                my_meaning,
                                reward,
                                LIVE_SIGNAL_LEARNING_RATE,
                            );
                            if reward > 0.10 {
                                // A successful exchange also nudges the
                                // listener's own production toward the form it
                                // understood, which is how independent codes
                                // become a shared convention.
                                self.live_signal_codes[i].align_production(
                                    my_meaning,
                                    symbol,
                                    reward,
                                    LIVE_SIGNAL_LEARNING_RATE,
                                );
                                live_feedback[spk] += reward;
                                live_feedback_count[spk] =
                                    live_feedback_count[spk].saturating_add(1);
                            }
                        }
                        // Parse the speaker's utterance with this listener's
                        // community grammar. A multi-word sentence is parsed in
                        // full; the old two-word surface form remains the
                        // fallback when no sentence was composed. The grounded
                        // agreement reward decides whether the convention is
                        // reinforced, so grammar is learned from comprehension.
                        if (i & 3) == 0 {
                            let language = crate::sim::social::TribeLanguage {
                                words: self.social_words[i],
                                changes: 0,
                                speakers: 0,
                                understood: 0,
                            };
                            let tribe_id = self.tribe_id[i];
                            let child = self.age_days[i] < 10.0;
                            if let Some(tribe_id) = tribe_id {
                                // Grounded exchanges teach; a sequence heard
                                // while the listener's own situation does not
                                // agree is still parsed, but it must not
                                // strengthen the community's forms.
                                let grounded = reward > 0.05;
                                if let Some(sentence) = &tick_sentences[spk] {
                                    let words: Vec<u16> =
                                        sentence.words.iter().map(|w| w.word).collect();
                                    let roles: Vec<SemRole> =
                                        sentence.words.iter().map(|w| w.role).collect();
                                    if grounded {
                                        self.language_tracker.observe_grammar(
                                            tribe_id,
                                            &language,
                                            &words,
                                            &roles,
                                            reward,
                                            profile.attention(),
                                            child,
                                        );
                                    } else {
                                        let _ = self.language_tracker.parse_utterance(
                                            tribe_id, &words, &roles,
                                        );
                                    }
                                } else if let Some((utterance, roles)) = tick_utterances[spk] {
                                    if grounded {
                                        self.language_tracker.observe_grammar(
                                            tribe_id,
                                            &language,
                                            &utterance,
                                            &roles,
                                            reward,
                                            profile.attention(),
                                            child,
                                        );
                                    } else {
                                        let _ = self.language_tracker.parse_utterance(
                                            tribe_id,
                                            &utterance,
                                            &roles,
                                        );
                                    }
                                }
                            }
                        }
                        // Count an actual word acquisition, not every exposure.
                        // Reinforcing a known form is practice; a new form is a
                        // transmission and carries the listener's real
                        // attention/fidelity into the live culture panel.
                        if self.proto_lexicons[i].learned > learned_before {
                            self.live_culture
                                .record_word_transmission(profile.fidelity(), profile.attention());
                        }
                        // Conversation is also where beliefs travel. A close,
                        // trusted speaker is retold faithfully; a distrusted
                        // one is heavily discounted by `trust_of`.
                        let listener_trust = self.beliefs.trust_of(i, self.ids[spk]);
                        let fidelity =
                            (closeness * 0.45 + listener_trust * 0.40 + proximity * 0.15)
                                .clamp(0.0, 1.0);
                        self.spread_belief(i, spk, fidelity, autonomy_day);
                        heard_sound = Some(sound);
                        heard_sound_context = Some(speaker_ctx);
                        heard_sound_reward = reward;
                    }
                }
            }
            if let Some(sound) = heard_sound {
                self.heard_sound[i] = Some(sound);
                self.heard_sound_context[i] = heard_sound_context;
                self.heard_sound_reward[i] = heard_sound_reward;
            }

            // A slow social hunger: isolation raises it, conversation and
            // companionship lower it. It feeds directly into the brain.
            let social_delta = if dec.speaking
                || reply_emissions[i].is_some()
                || dec.heard_word.is_some()
                || heard_sound.is_some()
            {
                -0.30 * sim_dt
            } else if dec.nearest_kin_idx.is_some() {
                0.002 * sim_dt
            } else {
                0.018 * sim_dt
            };
            self.social_need[i] = (self.social_need[i] + social_delta).clamp(0.0, 1.0);
            // Attachment cools slowly when nobody gathers. Public life in the
            // civilization layer is the counter-force.
            self.affection[i] = (self.affection[i] - 0.0007 * sim_dt).max(0.0);
            self.civic_trust[i] = (self.civic_trust[i] - 0.00035 * sim_dt).clamp(0.0, 1.0);

            if self.emote_timer[i] > 0.0 {
                self.emote_timer[i] -= sim_dt;
                if self.emote_timer[i] <= 0.0 {
                    self.emote[i] = ReactionEmote::None;
                }
            }

            if dec.speaking {
                let w = dec.spoken_word as usize;
                self.language_tracker.record(w, dec.spoken_ctx);
                self.lexicons[i].reinforce(w, dec.spoken_ctx, 0.035);
            }

            if let Some((spx, spy, CommContext::Food, conf)) = dec.heard_pos {
                if conf > 0.30 && self.mem_food_str[i] < 0.35 {
                    self.mem_food_x[i] = spx;
                    self.mem_food_y[i] = spy;
                    self.mem_food_str[i] = (conf * 0.75).clamp(0.2, 0.8);
                }
            }
            self.mem_food_str[i] = (self.mem_food_str[i] - 0.015 * sim_dt).max(0.0);
            #[cfg(all(test, feature = "perf-sections"))]
            lap_section!(0, section_at);

            // Interior state. A citizen that has entered a building stays
            // there while resting or during the work window, then exits
            // through the door back to the exterior representation.
            self.inside_home[i] = self.inside_building[i]
                .map(|bid| self.home_id[i] == Some(bid))
                .unwrap_or(false);
            if let Some(bid) = self.inside_building[i] {
                let is_home = self.home_id[i] == Some(bid);
                let stay = if is_home {
                    self.energy[i] < self.max_energy[i] * 0.92 || dec.going_home
                } else if self.work_id[i] == Some(bid) {
                    // Stay while this person's own plan still says "work".
                    // There is no fixed clock window: a learned Wealth plan,
                    // a construction commitment or an urgent duty decides.
                    matches!(
                        autonomy_intents[i].action,
                        AutonomyAction::Work | AutonomyAction::Build
                    ) && self.energy[i] > self.max_energy[i] * 0.20
                        && self.social_need[i] < 0.90
                } else {
                    false
                };
                if !stay {
                    self.leave_building(i);
                    if is_home {
                        self.x[i] = self.home_x[i];
                        self.y[i] = self.home_y[i];
                    } else {
                        self.x[i] = self.work_x[i];
                        self.y[i] = self.work_y[i];
                    }
                }
            }
            let mut reward = 0.0_f32;
            let inside_now = self.inside_building[i].is_some();
            if inside_now {
                self.inside_home[i] = self.home_id[i] == self.inside_building[i];
                self.interior_activity[i] = if self.inside_home[i] {
                    InteriorActivity::Resting
                } else {
                    InteriorActivity::Working
                };
                // Resting at home only halves the drain (see `home_discount`);
                // it does not create energy from nothing. Free overnight
                // regeneration was why citizens could sit for a year without
                // eating and never starve.
                self.inside_home[i] = self.home_id[i] == self.inside_building[i];
                self.walk_phase[i] = settle_gait(self.walk_phase[i], sim_dt);
            } else {
                let (sin_a, cos_a) = dec.angle.sin_cos();
                let nx = (self.x[i] + cos_a * dec.speed * sim_dt).rem_euclid(GRID_W as f32);
                let ny = (self.y[i] + sin_a * dec.speed * sim_dt).clamp(10.0, (GRID_H - 11) as f32);

                if !planet.is_water_at(nx, ny) {
                    self.x[i] = nx;
                    self.y[i] = ny;
                    self.walk_phase[i] = advance_gait(self.walk_phase[i], dec.speed, sim_dt);
                    // Citizens near a village gradually wear dirt/cobblestone
                    // roads. This is labour plus material, not a free visual:
                    // a road needs an agricultural settlement, a tool and a
                    // small amount of carried stone/wood.
                    if self.tribe_id[i].is_some()
                        && self.era[i] >= TechEra::Agriculture
                        && self.has_working_tool(i)
                        && self.carried_mats[i] >= 0.02
                        && self.rng.gen_bool(0.14)
                    {
                        planet.wear_road_at(nx, ny);
                        self.carried_mats[i] = (self.carried_mats[i] - 0.01).max(0.0);
                    }
                } else {
                    self.angle[i] = wrap_angle(self.angle[i] + std::f32::consts::PI * 0.75);
                    reward -= 0.15;
                }

                self.inside_home[i] = false;
                if dec.going_home {
                    if let Some(hid) = self.home_id[i] {
                        let hdx = SpatialGrid::wrapped_dx(self.x[i], self.home_x[i]);
                        let hdy = self.home_y[i] - self.y[i];
                        if hdx * hdx + hdy * hdy <= 2.0 * 2.0 {
                            self.enter_building(i, hid, 0, InteriorActivity::Resting);
                            self.autonomy
                                .record(i, Outcome::Rested, autonomy_day, 1.0);
                        }
                    }
                }
                if self.inside_building[i].is_none() && dec.going_to_work {
                    if let Some(wid) = self.work_id[i] {
                        let wdx = SpatialGrid::wrapped_dx(self.x[i], self.work_x[i]);
                        let wdy = self.work_y[i] - self.y[i];
                        if wdx * wdx + wdy * wdy <= 2.0 * 2.0 {
                            self.enter_building(i, wid, 0, InteriorActivity::Working);
                            self.autonomy
                                .record(i, Outcome::Worked, autonomy_day, 1.0);
                        }
                    }
                }
            }

            #[cfg(all(test, feature = "perf-sections"))]
            lap_section!(1, section_at);
            // Real Physical Classroom Study at the Village Academy. A student
            // must be admitted, reach the building and sit through the day.
            // Curriculum, literacy, lessons and graduation all come from that
            // attendance; the school archive never grants a technology bit.
            self.studying_at_school[i] = false;
            let school_plan = self
                .school_building_id[i]
                .and_then(|bid| self.schools.record(bid))
                .map(|record| (record.curriculum, record.teacher_quality, record.books));
            if self.has_school_target[i] {
                let sdx = SpatialGrid::wrapped_dx(self.x[i], self.school_x[i]);
                let sdy = self.school_y[i] - self.y[i];
                if sdx * sdx + sdy * sdy <= 7.8 * 7.8 {
                    self.studying_at_school[i] = true;
                    self.autonomy
                        .practice_role(i, CitizenRole::Scholar, sim_dt.max(0.02));
                    if let Some((curriculum, quality, books)) = school_plan {
                        let was_graduated = self.school_graduated[i];
                        self.school_attendance_step(i, sim_dt, curriculum, quality, books);
                        reward += 0.01;
                        if !was_graduated && self.school_graduated[i] {
                            reward += 0.55;
                            self.add_bio(i, year, "Graduated from the Academy".to_string());
                        }
                    }
                    if self.emote[i] == ReactionEmote::None && self.rng.gen_bool(0.24) {
                        self.emote[i] = ReactionEmote::Study;
                        self.emote_timer[i] = 2.6;
                    }
                } else {
                    self.school_mark_absent(i, sim_dt.max(0.02));
                }
            }

            // Factory / clinic / farm work is a real located state. Occupancy
            // and deep-zoom interiors read `working` together with `work_id`.
            self.working[i] = false;
            if dec.going_to_work && self.work_id[i].is_some() {
                let wdx = SpatialGrid::wrapped_dx(self.x[i], self.work_x[i]);
                let wdy = self.work_y[i] - self.y[i];
                if wdx * wdx + wdy * wdy <= 4.2 * 4.2 {
                    self.working[i] = true;
                    let role = self.role[i];
                    self.autonomy
                        .practice_role(i, role, sim_dt.max(0.02));
                    reward += 0.005;
                }
            }

            if self.studying_at_school[i] || self.inside_building[i].is_some() {
                self.walk_phase[i] = settle_gait(self.walk_phase[i], sim_dt);
            } else if self.working[i] && dec.speed < 1.15 {
                // Planted weight shift between the two contact poses. A worker
                // who is still walking to the bench keeps the travel cycle;
                // snapping it here made the work sprite slide across the tiles.
                let swing = (self.ids[i] as f32 * 0.07 + self.age_days[i] * 0.35).sin();
                self.walk_phase[i] = if swing >= 0.0 { 0.05 } else { TAU * 0.51 };
            } else if dec.speed < 1.15 {
                self.walk_phase[i] = settle_gait(self.walk_phase[i], sim_dt);
            }

            // A worn or broken tool is repaired at home or at a workplace,
            // consuming one carried material. The repair can fail; either way
            // the material is spent. This is the only way a broken tool can
            // become useful again.
            if (self.inside_home[i] || self.working[i])
                && self.has_tool[i]
                && self.live_tools.durability_at(i)
                    < crate::sim::live_culture::MAX_DURABILITY * 0.55
                && self.carried_mats[i] >= 1.0
                && self.rng.gen_bool((0.10 * sim_dt as f64).min(0.50))
            {
                let roll = self.rng.gen::<f32>();
                if let Some(repair) = self.live_tool_repair(i, roll) {
                    if repair.success {
                        self.emote[i] = ReactionEmote::Harvest;
                        self.emote_timer[i] = 1.6;
                        if self.rng.gen_bool(0.05) {
                            self.add_bio(i, year, "Repaired a tool".to_string());
                        }
                    }
                }
            }

            #[cfg(all(test, feature = "perf-sections"))]
            lap_section!(2, section_at);
            self.age_days[i] += sim_dt;
            let brain_tax = self.brains[i].energy_tax();
            let sprint_tax = if dec.sprint { 2.2 } else { 0.0 };
            let home_discount = if self.inside_home[i] { 0.5 } else { 1.0 };
            self.energy[i] -= (2.6 + brain_tax + sprint_tax) * home_discount * sim_dt;
            // Smart Visual Reactions!
            if (dec.pred_spotted || dec.hazard_here > 0.25) && self.emote[i] == ReactionEmote::None
            {
                self.emote[i] = ReactionEmote::Alert;
                self.emote_timer[i] = 2.5;
            }

            // Neural Agency: Harvest raw materials OR Build structures!
            if self.inside_building[i].is_none()
                && dec.harvest_drive < -0.15
                && self.carried_mats[i] < 16.0
            {
                let pidx = planet.idx_at(self.x[i], self.y[i]);
                let b = planet.biome[pidx];
                let yield_mat = if matches!(b, Biome::Forest | Biome::Taiga) {
                    0.85
                } else if matches!(b, Biome::Mountain | Biome::SnowPeak) || planet.ore[pidx] > 0.3 {
                    1.05
                } else if !b.is_water() {
                    0.32
                } else {
                    0.0
                };
                if yield_mat > 0.0 {
                    // Gathering is a real task. It is attempted occasionally
                    // while harvesting; the draw decides success, a working
                    // tool raises the chance and the payoff, and every use
                    // wears the tool. There is no free bonus for owning a
                    // broken tool.
                    let task = if self.rng.gen_bool((0.10 * sim_dt as f64).min(0.50)) {
                        let roll = self.rng.gen::<f32>();
                        Some(self.live_tool_attempt(i, 0.40, roll))
                    } else {
                        None
                    };
                    let tool_m = match task {
                        Some(outcome) if outcome.success => {
                            if outcome.used_tool {
                                1.55
                            } else {
                                1.15
                            }
                        }
                        Some(_) => 0.75,
                        None => 1.0,
                    };
                    let amt = yield_mat * tool_m * sim_dt;
                    self.carried_mats[i] = (self.carried_mats[i] + amt).min(18.0);
                    if matches!(b, Biome::Forest | Biome::Taiga) {
                        self.wood_inv[i] = (self.wood_inv[i] + amt * 1.05).min(16.0);
                    } else if matches!(b, Biome::Mountain | Biome::SnowPeak)
                        || planet.ore[pidx] > 0.25
                    {
                        self.ore_inv[i] = (self.ore_inv[i] + amt * 1.15).min(16.0);
                    } else {
                        self.wood_inv[i] = (self.wood_inv[i] + amt * 0.4).min(16.0);
                    }
                    if self.emote[i] == ReactionEmote::None && self.rng.gen_bool(0.05) {
                        self.emote[i] = ReactionEmote::Harvest;
                        self.emote_timer[i] = 2.0;
                    }
                }
            } else if self.inside_building[i].is_none()
                && dec.harvest_drive > 0.32
                && self.carried_mats[i] >= 5.0
            {
                self.build_intent[i] = true;
            }
            // A learned Wealth/Status/Family plan can also commit materials to
            // construction even when the reflex brain did not vote for it.
            if autonomy_intents[i].action == AutonomyAction::Build
                && self.inside_building[i].is_none()
                && self.carried_mats[i] >= 5.0
            {
                self.build_intent[i] = true;
            }

            #[cfg(all(test, feature = "perf-sections"))]
            lap_section!(3, section_at);
            // Need-driven experimentation. An individual facing a real
            // problem (cold, hunger, injury, a predator, stubborn stone) tries
            // a related activity. Success and failure both teach, but failure
            // costs materials, can injure, and damps the next attempt. This is
            // the only source of organic (fire/tools/shelter/agriculture/
            // herbalism/masonry) skill. It can never produce writing,
            // mathematics, metallurgy, computing or rocketry: those remain
            // institutional DAG nodes.
            if self.energy[i] > self.max_energy[i] * 0.20 {
                let x = self.x[i];
                let y = self.y[i];

                // Watching a live demonstration is the only way to acquire a
                // skill that someone else discovered. No demonstration, no
                // spread: knowledge never teleports.
                let observed_skill =
                    self.innovation
                        .observe(x, y, autonomy_day as f32, self.discoveries[i], sim_dt);
                if let Some(bit) = observed_skill {
                    self.discoveries[i] |= bit as u16;
                    if let Some(d) = Discovery::ALL.iter().find(|d| **d as u16 == bit as u16) {
                        self.live_culture.note_discovery(
                            i,
                            *d,
                            crate::sim::live_culture::START_LEVEL,
                        );
                        if self.rng.gen_bool(0.25) {
                            self.add_bio(i, year, format!("Learned {} by watching", d.name()));
                        }
                    }
                    reward += 0.25;
                    self.emote[i] = ReactionEmote::Discovery;
                    self.emote_timer[i] = 3.0;
                    self.autonomy
                        .record(i, Outcome::Taught, autonomy_day, 0.8);
                }

                // A knowledgeable citizen who is motivated to teach performs
                // the skill so that neighbours can see it. The demonstration
                // is an event in the world, not a silent transfer of bits.
                if dec.invent_teach_drive > 0.15
                    && self.energy[i] > self.max_energy[i] * 0.45
                {
                    if let Some((k_idx, dist)) = dec.nearest_kin_idx {
                        if k_idx < n && k_idx != i && dist < 12.0 {
                            let missing = self.discoveries[i] & !self.discoveries[k_idx];
                            let teachable = Discovery::ALL.iter().find(|d| {
                                let bit = **d as u16;
                                d.is_organic()
                                    && (missing & bit) != 0
                                    && (self.discoveries[i] & d.prereq_mask())
                                        == d.prereq_mask()
                            });
                            if let Some(d) = teachable.copied() {
                                if self.innovation.publish_demo(
                                    x,
                                    y,
                                    d,
                                    autonomy_day as f32,
                                    crate::sim::innovation::DEMO_RADIUS,
                                ) {
                                    self.energy[i] = (self.energy[i] - 0.25)
                                        .max(0.0);
                                    reward += 0.10;
                                    self.emote[i] = ReactionEmote::Discovery;
                                    self.emote_timer[i] = 2.5;
                                    self.autonomy
                                        .record(i, Outcome::Taught, autonomy_day, 0.5);
                                    // Imitation fidelity: a close, much more
                                    // skilled model is copied far more
                                    // faithfully than a distant one.
                                    let rel = (1.0 - dist / 12.0).clamp(0.0, 1.0);
                                    let gap = (self.education_level[i]
                                        - self.education_level[k_idx])
                                        .clamp(-1.0, 1.0);
                                    self.autonomy.transmit_with(k_idx, i, 0.20, rel, gap);
                                    // The demonstration is visible, but a real
                                    // lesson also copies the *quality* of the
                                    // teacher's recipe/tool, not just the bit.
                                    let _ = self.live_culture_teach_between(i, k_idx);
                                }
                            }
                            // Everyday teaching: a parent, partner or nearby
                            // skilled neighbour gives a short lesson without a
                            // formal demonstration. Bounded per tick.
                            if dist < 10.0
                                && self.energy[i] > self.max_energy[i] * 0.35
                                && self.rng.gen_bool((0.05 * sim_dt as f64).min(0.5))
                            {
                                let _ = self.live_culture_teach_between(i, k_idx);
                            }
                        }
                    }
                }

                let biome_here = planet.biome[planet.idx_at(x, y)];
                let cold_biome = matches!(
                    biome_here,
                    Biome::Taiga | Biome::Tundra | Biome::SnowPeak
                );
                let need = if self.pain[i] > 0.28 || self.wounds[i] > 0.35 {
                    Need::Injury
                } else if dec.pred_spotted || dec.pred_near_d2 < 49.0 {
                    Need::Predator
                } else if cold_biome && !(0.25..0.80).contains(&day_phase) {
                    Need::Cold
                } else if self.energy[i] < self.max_energy[i] * 0.55
                    || self.food_inv[i] < 0.5
                {
                    Need::Hunger
                } else if self.ore_inv[i] > 1.5
                    || matches!(biome_here, Biome::Mountain | Biome::SnowPeak)
                {
                    Need::HardMaterial
                } else {
                    Need::FailedTask
                };
                let curiosity = match self.personality[i] {
                    Personality::Curious => 1.65,
                    Personality::Industrious => 1.15,
                    Personality::Brave => 1.10,
                    Personality::Social => 0.95,
                    Personality::Cautious => 0.75,
                };
                let materials = self.carried_mats[i]
                    + self.wood_inv[i] * 0.4
                    + self.ore_inv[i] * 0.4;
                let ctx = ExperimentContext {
                    knowledge: self.discoveries[i],
                    need,
                    energy_frac: (self.energy[i] / self.max_energy[i].max(0.001))
                        .clamp(0.0, 1.0),
                    materials,
                    curiosity,
                    brain_complexity: self.brains[i].complexity_score(),
                    dt_days: sim_dt,
                };
                let out = self.innovation.tick(i, &ctx);
                if let Some(exp) = out.experiment {
                    // Pay the physical cost of the trial: materials first,
                    // then energy. A failed trial wastes the same materials
                    // as a successful one; the difference is the outcome.
                    let mut spend = out.materials_spent;
                    let take = spend.min(self.carried_mats[i]);
                    self.carried_mats[i] -= take;
                    spend -= take;
                    if spend > 0.0 {
                        let take_w = (spend / 0.4).min(self.wood_inv[i]);
                        self.wood_inv[i] -= take_w;
                        spend -= take_w * 0.4;
                    }
                    if spend > 0.0 {
                        let take_o = (spend / 0.4).min(self.ore_inv[i]);
                        self.ore_inv[i] -= take_o;
                    }
                    self.energy[i] =
                        (self.energy[i] - out.energy_cost).max(0.0);

                    if out.injury_severity > 0.0 {
                        let (kind, location) = match exp.injury_type() {
                            0 => (InjuryType::Burn, BodyLocation::Torso),
                            1 => (InjuryType::Stab, BodyLocation::Torso),
                            2 => (InjuryType::Cut, BodyLocation::Arm),
                            _ => (InjuryType::Fracture, BodyLocation::Arm),
                        };
                        self.add_injury(i, kind, location, out.injury_severity);
                    }

                    if let Some(d) = out.discovery {
                        debug_assert!(d.is_organic(), "solo tech leaked {}", d.key());
                        self.discoveries[i] |= d as u16;
                        self.live_culture.note_discovery(
                            i,
                            d,
                            crate::sim::live_culture::START_LEVEL
                                + 0.20 * self.education_level[i].clamp(0.0, 1.0),
                        );
                        self.total_inventions += 1;
                        reward += 0.90;
                        self.autonomy
                            .record(i, Outcome::Discovery, autonomy_day, 1.5);
                        self.emote[i] = ReactionEmote::Discovery;
                        self.emote_timer[i] = 4.5;
                        // The inventor immediately shows the new skill; that
                        // demonstration is what lets others learn it.
                        self.innovation.publish_demo(
                            x,
                            y,
                            d,
                            autonomy_day as f32,
                            crate::sim::innovation::DEMO_RADIUS,
                        );
                        self.add_bio(i, year, format!("Invented {}!", d.name()));
                    } else if out.success && out.variant_up {
                        reward += 0.25;
                        self.add_bio(
                            i,
                            year,
                            format!("Mastered a better way of {}", exp.label()),
                        );
                    } else if out.success {
                        reward += 0.10;
                    }
                    // Successful practice is a real improvement of the skill,
                    // not a lab-only counter. Failed trials still teach
                    // competence in `ExperimentalMind`, but do not raise the
                    // transmitted quality of the recipe.
                    if out.success {
                        self.live_culture.practice(
                            i,
                            exp.target(),
                            0.08 + 0.30 * out.competence_gain.max(0.0),
                        );
                    }
                }
            }

            #[cfg(all(test, feature = "perf-sections"))]
            lap_section!(4, section_at);
            // Genuine Peer-to-Peer Economic Trade Deals!
            if let Some((k_idx, dist)) = dec.nearest_kin_idx {
                // A believed traitor is refused before any goods move, even
                // when the partner is standing here with a fair offer. The
                // belief may be false; that is the cost of misinformation.
                if k_idx < n
                    && dist < 10.5
                    && self.willing_to_trade(i, k_idx)
                    && self.rng.gen_bool((0.25 * sim_dt as f64).min(0.65))
                {
                    let partner_id = self.ids[k_idx];
                    // Civic trust also predicts an actual cheat. The victim
                    // cannot see intent and may accuse the wrong neighbour,
                    // which is exactly how a false trust belief is born.
                    let cheated = self.civic_trust[k_idx] < 0.30 && self.rng.gen_bool(0.12);
                    if cheated {
                        let stolen = if self.food_inv[i] >= 1.2 {
                            self.food_inv[i] -= 1.2;
                            1.2
                        } else if self.goods_inv[i] >= 1.2 {
                            self.goods_inv[i] -= 1.2;
                            1.2
                        } else if self.wood_inv[i] >= 1.2 {
                            self.wood_inv[i] -= 1.2;
                            1.2
                        } else {
                            0.0
                        };
                        if stolen > 0.0 {
                            self.goods_inv[k_idx] = (self.goods_inv[k_idx] + stolen).min(14.0);
                            let mut accused_idx = k_idx;
                            if n > 2 && self.rng.gen_bool(0.25) {
                                let mut pick = self.rng.gen_range(0..n);
                                for _ in 0..4 {
                                    if pick != i && pick != k_idx {
                                        break;
                                    }
                                    pick = (pick + 1) % n;
                                }
                                if pick != i && pick != k_idx {
                                    accused_idx = pick;
                                }
                            }
                            let accused_id = self.ids[accused_idx];
                            self.beliefs.observe_trust(
                                i,
                                accused_id,
                                false,
                                0.90,
                                autonomy_day,
                                &mut self.rng,
                            );
                            reward -= 0.45;
                            self.emote[i] = ReactionEmote::Alert;
                            self.emote_timer[i] = 2.6;
                            self.add_bio(
                                i,
                                year,
                                format!("Was cheated by {}", self.names[k_idx]),
                            );
                        }
                    } else {
                    let mut traded: Option<String> = None;
                    if self.goods_inv[i] >= 1.2 && self.food_inv[k_idx] >= 1.2 {
                        self.goods_inv[i] -= 1.2;
                        self.food_inv[k_idx] -= 1.2;
                        self.food_inv[i] = (self.food_inv[i] + 1.2).min(14.0);
                        self.goods_inv[k_idx] = (self.goods_inv[k_idx] + 1.2).min(14.0);
                        traded = Some(format!("Sold Goods for {}'s Food", self.names[k_idx]));
                    } else if self.food_inv[i] >= 1.4
                        && (self.ore_inv[k_idx] >= 1.2 || self.wood_inv[k_idx] >= 1.2)
                    {
                        self.food_inv[i] -= 1.4;
                        self.food_inv[k_idx] = (self.food_inv[k_idx] + 1.4).min(14.0);
                        if self.ore_inv[k_idx] >= 1.2 {
                            self.ore_inv[k_idx] -= 1.2;
                            self.ore_inv[i] = (self.ore_inv[i] + 1.2).min(16.0);
                            traded = Some(format!("Traded Food for {}'s Ore", self.names[k_idx]));
                        } else {
                            self.wood_inv[k_idx] -= 1.2;
                            self.wood_inv[i] = (self.wood_inv[i] + 1.2).min(16.0);
                            traded = Some(format!("Traded Food for {}'s Wood", self.names[k_idx]));
                        }
                    } else if self.wood_inv[i] >= 1.2 && self.ore_inv[k_idx] >= 1.2 {
                        self.wood_inv[i] -= 1.2;
                        self.ore_inv[k_idx] -= 1.2;
                        self.ore_inv[i] = (self.ore_inv[i] + 1.2).min(16.0);
                        self.wood_inv[k_idx] = (self.wood_inv[k_idx] + 1.2).min(16.0);
                        traded = Some(format!("Bartered Wood for {}'s Ore", self.names[k_idx]));
                    } else if self.food_inv[i] >= 1.6
                        && self.energy[k_idx] < self.max_energy[k_idx] * 0.62
                    {
                        self.food_inv[i] -= 1.2;
                        self.energy[k_idx] =
                            (self.energy[k_idx] + 22.0).min(self.max_energy[k_idx]);
                        traded = Some(format!("Sold ration to hungry {}", self.names[k_idx]));
                    }
                    if let Some(deal_note) = traded {
                        self.wealth[i] += 1.25;
                        self.wealth[k_idx] += 1.0;
                        self.total_p2p_trades += 1;
                        reward += 0.35;
                        self.autonomy
                            .record(i, Outcome::Traded, autonomy_day, 1.0);
                        self.autonomy
                            .record(k_idx, Outcome::Traded, autonomy_day, 0.8);
                        let rel = (1.0 - dist / 10.5).clamp(0.0, 1.0);
                        let gap = (self.education_level[i] - self.education_level[k_idx])
                            .clamp(-1.0, 1.0);
                        self.autonomy.transmit_with(i, k_idx, 0.12, rel, gap);
                        self.emote[i] = ReactionEmote::Trade;
                        self.emote_timer[i] = 2.8;
                        self.emote[k_idx] = ReactionEmote::Trade;
                        self.emote_timer[k_idx] = 2.8;
                        if self.rng.gen_bool(0.20) {
                            self.add_bio(i, year, deal_note);
                        }
                        if let Some(hw) = dec.heard_word {
                            self.lexicons[i].reinforce(hw as usize, CommContext::Gather, 0.10);
                        }
                        // A completed exchange is first-hand evidence that the
                        // partner is fair. Both sides update their own trust.
                        self.beliefs.observe_trust(
                            i,
                            partner_id,
                            true,
                            0.55,
                            autonomy_day,
                            &mut self.rng,
                        );
                        let my_id = self.ids[i];
                        self.beliefs.observe_trust(
                            k_idx,
                            my_id,
                            true,
                            0.45,
                            autonomy_day,
                            &mut self.rng,
                        );
                    }
                    }
                }
            }
            #[cfg(all(test, feature = "perf-sections"))]
            lap_section!(5, section_at);
            if dec.hazard_here > 0.05 {
                let home_shield = if self.inside_home[i] { 0.35 } else { 1.0 };
                let dmg = dec.hazard_here * 24.0 * home_shield * sim_dt;
                self.energy[i] -= dmg;
                self.health[i] = (self.health[i] - dmg * 0.010).clamp(0.0, 1.0);
                self.pain[i] = self.pain[i].max((dec.hazard_here * 0.55).min(1.0));
                if self.health[i] <= 0.0 && self.death_cause[i].is_none() {
                    self.death_cause[i] = Some(DeathCause::Disaster);
                }
                reward -= 0.50 * dec.hazard_here;
                if let Some(hw) = dec.heard_word {
                    self.lexicons[i].reinforce(hw as usize, CommContext::Disaster, 0.12);
                }
            }

            if let Some(strain_id) = self.infection_strain[i] {
                if !self.beliefs.knows_disease_cause(i) {
                    let nearby_sick = dec
                        .nearest_kin_idx
                        .map(|(k, _)| {
                            self.infection_strain
                                .get(k)
                                .copied()
                                .flatten()
                                .is_some() as usize
                        })
                        .unwrap_or(0);
                    self.attribute_own_sickness(i, nearby_sick, autonomy_day);
                }
                if self.emote[i] == ReactionEmote::None && self.rng.gen_bool(0.08) {
                    self.emote[i] = ReactionEmote::Sick;
                    self.emote_timer[i] = 2.5;
                }
                if let Some(strain) = hazards.strains.iter().find(|s| s.id == strain_id) {
                    let match_imm =
                        1.0 - (strain.antigen - self.genome[i].immunity_gene).abs() * 1.4;
                    let resist =
                        (match_imm * 0.60 + self.recovered_immunity[i] * 0.55).clamp(0.05, 0.99);
                    self.energy[i] -= strain.virulence * (1.0 - resist * 0.65) * 4.0 * sim_dt;
                    self.infection_days[i] -= sim_dt;
                    reward -= 0.10;
                    if let Some(hw) = dec.heard_word {
                        self.lexicons[i].reinforce(hw as usize, CommContext::Disease, 0.05);
                    }
                    if self.infection_days[i] <= 0.0 {
                        self.infection_strain[i] = None;
                        self.recovered_immunity[i] = (self.recovered_immunity[i] + 0.48).min(0.98);
                    }
                } else {
                    self.infection_strain[i] = None;
                }
            } else if let Some((k_idx, dist)) = dec.nearest_kin_idx {
                if dist < 5.0 {
                    if let Some(strain_id) = self.infection_strain[k_idx] {
                        if let Some(strain) = hazards.strains.iter_mut().find(|s| s.id == strain_id)
                        {
                            let match_imm =
                                1.0 - (strain.antigen - self.genome[i].immunity_gene).abs() * 1.4;
                            let resist = (match_imm * 0.60 + self.recovered_immunity[i] * 0.55)
                                .clamp(0.05, 0.99);
                            if resist < 0.78 {
                                let prob = (strain.infectivity * (1.0 - resist) * sim_dt * 1.1)
                                    .clamp(0.0, 0.35);
                                if self.rng.gen_bool(prob as f64) {
                                    self.infection_strain[i] = Some(strain_id);
                                    self.infection_days[i] = strain.duration_days;
                                    strain.total_cases += 1;
                                    hazards.total_infections += 1;
                                }
                            }
                        }
                    }
                }
            }
            // Eat carried food first. This is energy stored by earlier
            // grazing, hunting or trade, not free regeneration.
            if self.energy[i] < self.max_energy[i] * 0.88 && self.food_inv[i] > 0.30 {
                let bite = self.food_inv[i].min(0.55);
                self.food_inv[i] = (self.food_inv[i] - bite).max(0.0);
                self.energy[i] = (self.energy[i] + bite * 34.0).min(self.max_energy[i]);
            }
            // Grazing is an active choice (or an emergency), not a passive
            // faucet that runs while the citizen socialises by the fire.
            if dec.eat_hunt > 0.05 || self.energy[i] < self.max_energy[i] * 0.30 {
                if dec.eat_hunt > 0.35
                    && self.energy[i] < self.max_energy[i] * 0.82
                    && fauna.herbivore_count > 160
                {
                    if let Some(h_idx) = dec.prey_target {
                        if h_idx < fauna.len() && fauna.species[h_idx].is_herbivore_prey() {
                            // A hunt is a real task. The tool improves success
                            // and payoff and wears on every attempt; a broken
                            // tool is just dead weight.
                            let roll = self.rng.gen::<f32>();
                            let hunt = self.live_tool_attempt(i, 0.55, roll);
                            if hunt.success {
                                prey_killed.push(h_idx);
                                let tool_mult = if hunt.used_tool { 1.35 } else { 1.0 };
                                self.energy[i] = (self.energy[i] + 48.0 * tool_mult)
                                    .min(self.max_energy[i]);
                                self.food_inv[i] = (self.food_inv[i] + 2.4).min(14.0);
                                self.prey_hunted[i] += 1;
                                self.food_eaten[i] += 1.0;
                                self.mem_food_x[i] = self.x[i];
                                self.mem_food_y[i] = self.y[i];
                                self.mem_food_str[i] = 1.0;
                                self.beliefs.observe_food(
                                    i,
                                    self.x[i],
                                    self.y[i],
                                    true,
                                    0.85,
                                    autonomy_day,
                                    &mut self.rng,
                                );
                                if hunt.used_tool {
                                    self.beliefs.observe_efficacy(
                                        i,
                                        TOOL_EFFICACY,
                                        true,
                                        0.55,
                                        autonomy_day,
                                        &mut self.rng,
                                    );
                                }
                                reward += 0.85;
                                self.autonomy
                                    .record(i, Outcome::Ate, autonomy_day, 1.2);
                            }
                        }
                    }
                } else if self.energy[i] < self.max_energy[i] * 0.94 {
                    // Only real forage ground feeds: not a roof, a road or a
                    // packed hearth yard. The old 0.17 rate also let one tile
                    // out-produce the whole daily drain.
                    let gidx = planet.idx_at(self.x[i], self.y[i]);
                    let graze_ok = planet.building_id[gidx] == 0 && planet.road[gidx] < 20;
                    let eaten = if graze_ok {
                        planet.graze_at(self.x[i], self.y[i], 0.07 * sim_dt)
                    } else {
                        0.0
                    };
                    if eaten > 0.001 {
                        self.energy[i] = (self.energy[i] + eaten * 98.0).min(self.max_energy[i]);
                        self.food_inv[i] = (self.food_inv[i] + eaten * 3.5).min(14.0);
                        self.food_eaten[i] += eaten;
                        if eaten > 0.01 && dec.freshly_thought {
                            self.autonomy
                                .record(i, Outcome::Ate, autonomy_day, 0.5);
                        }
                        if planet.biomass[planet.idx_at(self.x[i], self.y[i])] > 0.35 {
                            self.mem_food_x[i] = self.x[i];
                            self.mem_food_y[i] = self.y[i];
                            self.mem_food_str[i] = (self.mem_food_str[i] + eaten * 2.5).min(1.0);
                            // A full stomach is first-hand evidence for this
                            // patch; it can overturn a false rumour.
                            self.beliefs.observe_food(
                                i,
                                self.x[i],
                                self.y[i],
                                true,
                                (0.35 + eaten * 1.6).clamp(0.35, 0.85),
                                autonomy_day,
                                &mut self.rng,
                            );
                        }
                        reward += (eaten * 4.5).min(0.6);
                        if let Some(hw) = dec.heard_word {
                            self.lexicons[i].reinforce(hw as usize, CommContext::Food, 0.08);
                        }
                    } else if self.mem_food_str[i] > 0.30 {
                        // Standing at a remembered food spot and finding
                        // nothing is first-hand contradiction of a claim that
                        // this patch is good. Over a few bad visits the false
                        // memory is corrected.
                        let dx = SpatialGrid::wrapped_dx(self.x[i], self.mem_food_x[i]);
                        let dy = self.mem_food_y[i] - self.y[i];
                        if dx * dx + dy * dy < 64.0
                            && self.beliefs.food_quality(i, self.x[i], self.y[i]) > 0.20
                        {
                            self.beliefs.observe_food(
                                i,
                                self.x[i],
                                self.y[i],
                                false,
                                0.30,
                                autonomy_day,
                                &mut self.rng,
                            );
                        }
                    }
                }
            }
            if !self.inside_home[i] && dec.pred_near_d2 < 5.5 {
                let (_, _, nearby_kin, _) = self.spatial.nearest_kin(
                    i,
                    self.x[i],
                    self.y[i],
                    14.0,
                    &self.x,
                    &self.y,
                    &self.speaking,
                    &self.spoken_word,
                    &self.infection_strain,
                );
                let group_shield = (1.0 / (1.0 + nearby_kin as f32 * 0.45)).max(0.28);
                let tool_def = 1.0 - 0.35 * self.tool_power_at(i);
                let bite = 24.0 * sim_dt * group_shield * tool_def;
                self.energy[i] -= bite;
                let trauma = (bite / 70.0).clamp(0.0, 0.45);
                let hash = self.ids[i]
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (self.x[i].to_bits() as u64).rotate_left(9);
                let (kind, location) =
                    Self::classify_damage(DeathCause::Predation, hash);
                self.add_injury(i, kind, location, (trauma * 1.35).min(1.0));
                // The survivor remembers the place, not the pathogen or the
                // predator's intent. Fear records danger at this patch.
                self.beliefs.observe_danger(
                    i,
                    self.x[i],
                    self.y[i],
                    trauma.max(0.35),
                    autonomy_day,
                    &mut self.rng,
                );
                if self.energy[i] <= 0.0 && self.death_cause[i].is_none() {
                    self.death_cause[i] = Some(DeathCause::Predation);
                }
                reward -= 0.75;
                if let Some(hw) = dec.heard_word {
                    self.lexicons[i].reinforce(hw as usize, CommContext::Predator, 0.14);
                }
            }

            #[cfg(all(test, feature = "perf-sections"))]
            lap_section!(6, section_at);
            // Detailed, bounded injury progression. The five injury types share
            // one normalized model: bleeding drains health, pain slows action
            // and pushes rest, shock can incapacitate, untreated wounds can
            // turn into systemic infection. Care is available at home.
            let resting = self.inside_home[i]
                || self.energy[i] < self.max_energy[i] * 0.35
                || self.shock[i] > 0.45;
            let care = self.inside_home[i] && self.energy[i] > self.max_energy[i] * 0.12;
            self.injuries[i].advance(sim_dt, resting, care);
            let bleed = self.injuries[i].bleeding();
            let wound = self.injuries[i].severity();
            let infection = self.injuries[i].systemic_infection();
            self.bleeding[i] = bleed;
            self.wounds[i] = wound;
            self.pain[i] = self.pain[i].max(self.injuries[i].pain()).min(1.0);

            if bleed > 0.001 {
                self.health[i] = (self.health[i] - bleed * 0.050 * sim_dt).clamp(0.0, 1.0);
                self.energy[i] -= bleed * 9.0 * sim_dt;
                if self.health[i] <= 0.0 && self.death_cause[i].is_none() {
                    self.death_cause[i] = Some(DeathCause::Bleeding);
                }
            }
            if infection > 0.01 {
                self.health[i] = (self.health[i] - infection * 0.010 * sim_dt).clamp(0.0, 1.0);
                self.energy[i] -= infection * 1.2 * sim_dt;
                if self.health[i] <= 0.0 && self.death_cause[i].is_none() {
                    self.death_cause[i] = Some(DeathCause::Infection);
                }
            }
            if bleed <= 0.001 && infection <= 0.05 {
                if self.health[i] < 1.0 {
                    self.health[i] = (self.health[i]
                        + (0.003 + if self.inside_home[i] { 0.007 } else { 0.0 }) * sim_dt)
                        .min(1.0);
                }
            }
            // Shock decays quickly, but very severe wounds keep a floor.
            let shock_decay = 0.14 + if self.inside_home[i] { 0.10 } else { 0.0 };
            self.shock[i] = (self.shock[i] - shock_decay * sim_dt).max(0.0);
            if wound > 0.65 {
                self.shock[i] = self.shock[i].max((wound - 0.65) * 0.45);
            }
            if self.shock[i] > 0.97 && self.health[i] < 0.12 && self.death_cause[i].is_none() {
                self.death_cause[i] = Some(DeathCause::Shock);
            }
            if wound < 0.001 {
                self.pain[i] = (self.pain[i] - 0.02 * sim_dt).max(0.0);
            }
            // Morale recovers slowly in normal life; distress and massacres
            // reset it downward through `process_distress_events`.
            self.morale[i] = (self.morale[i] + 0.004 * sim_dt).min(1.0);
            // Curiosity: reward for genuinely improving the being's own model
            // of the world. Small and capped, so it never outweighs survival.
            let intrinsic = self.brains[i].take_intrinsic();
            let applied_reward = reward + intrinsic;
            // Brain updates are independent per row. Collect the reward here
            // and apply all brains and trace rewards in parallel after the
            // sequential pass; this keeps exactly the same per-brain result
            // and tick order.
            rewarded[i] = applied_reward;
            #[cfg(all(test, feature = "perf-sections"))]
            lap_section!(7, section_at);
            let mut reproduction_reward = 0.0_f32;
            // A due birth must be handled even if the parent has lost its
            // partner, so take it before the conception gate.
            let due_birth = self.take_due_birth(i, autonomy_day);
            // Reproduction is a learned family decision, not a reflex timer.
            // The body enforces biological bounds; the mind decides whether
            // this person wants a child given Family goal, culture, belonging,
            // partner bond, resources and already-raised offspring.
            //
            // Conception and birth are now separate events:
            //   * conception needs a real partner, a home, food, health,
            //     safety, cultural pronatalism and population headroom;
            //   * the child only appears after a real gestation interval.
            //
            // Hoist the cheap body/shelter gates before the autonomy memory
            // lookups. `conception_candidate` repeats them; this only avoids
            // paying for a decision that is already known to be `None`.
            let body_ready = self.energy[i] >= self.max_energy[i] * 0.55
                && self.health[i] >= 0.50
                && self.food_inv[i] >= 1.0
                && self.morale[i] >= 0.25
                && self.shock[i] <= 0.30;
            let sheltered = self.home_id[i].is_some()
                || self.inside_home[i]
                || (self.tribe_id[i].is_some() && self.morale[i] > 0.45);
            // `conception_candidate` also accepts a strong remembered bond when
            // no formal partnership exists yet. Check that cheap prerequisite
            // before paying for the autonomy/family desire lookups.
            let has_bond_candidate = self.family.live_partner(self.ids[i]).is_some()
                || self
                    .autonomy
                    .mind(i)
                    .map(|mind| mind.memory.people.iter().any(|p| p.affinity >= 0.45))
                    .unwrap_or(false);
            if body_ready && sheltered && has_bond_candidate {
                let food_security = (self.food_inv[i] / 8.0).clamp(0.0, 1.0);
                let partner_bond = self.real_partner_bond(i);
                let living_children = self.family.living_children_count(self.ids[i]) as u32;
                let pronatalism = self.autonomy.pronatalism(i, self.culture[i]).unwrap_or(0.0);
                let family_desire = self
                    .autonomy
                    .family_desire_with_partner(
                        i,
                        (self.energy[i] / self.max_energy[i]).clamp(0.0, 1.0),
                        food_security,
                        partner_bond,
                        living_children,
                    )
                    .unwrap_or(0.0)
                    + pronatalism;
                let conception_candidate = self.conception_candidate_with_index(
                    i,
                    autonomy_day,
                    max_beings,
                    newborns.len(),
                    family_desire,
                    &idx_of,
                );
                if let Some(partner) = conception_candidate {
                // Culture and desire raise the chance, but there is no fixed
                // per-frame birth: conception is a low-probability event on a
                // real tick and still needs days of courtship before the due
                // date can complete. The roll is a deterministic hash of the
                // stable ids and tick, so replaying a world is exact and the
                // shared being RNG stream is not perturbed every tick.
                let chance = (family_desire * 1.20 * dt_days).clamp(0.0, 0.50);
                let birth_parent_id = self.ids[i];
                if self.roll_conception(birth_parent_id, partner, chance) {
                    if self.family.live_partner(birth_parent_id).is_none() {
                        // A strong mutual bond is enough to become a real
                        // partnership before the child is conceived.
                        if self.family.set_partner(birth_parent_id, partner, autonomy_day) {
                            let my_name = self.names[i].clone();
                            let other = self
                                .index_of_id(partner)
                                .map(|j| {
                                    let other_name = self.names[j].clone();
                                    let (jx, jy) = (self.x[j], self.y[j]);
                                    let (ix, iy) = (self.x[i], self.y[i]);
                                    self.autonomy.remember_person(
                                        i, partner, jx, jy, 0.90, autonomy_day,
                                    );
                                    self.autonomy.remember_person(
                                        j,
                                        birth_parent_id,
                                        ix,
                                        iy,
                                        0.90,
                                        autonomy_day,
                                    );
                                    other_name
                                })
                                .unwrap_or_else(|| format!("Citizen #{}", partner));
                            self.add_bio(i, year, format!("Became partners with {}", other));
                            if let Some(j) = self.index_of_id(partner) {
                                self.add_bio(j, year, format!("Became partners with {}", my_name));
                            }
                        }
                    }
                    if self.pregnancies.conceive(
                        birth_parent_id,
                        Some(partner),
                        autonomy_day,
                        self.x[i],
                        self.y[i],
                        self.home_id[i],
                        self.tribe_id[i],
                    ) {
                        courtship.begin_human_courtship(
                            birth_parent_id,
                            partner,
                            self.x[i],
                            self.y[i],
                        );
                        self.energy[i] *= 0.88;
                    }
                }
            } else if self.allow_single_parent_births
                && self.single_parent_candidate_with_index(
                    i,
                    autonomy_day,
                    family_desire,
                    &idx_of,
                )
            {
                // Explicit, rare exception: a healthy, housed, exceptionally
                // family-oriented adult with no possible partner. Never the
                // normal path and far less likely than a couple.
                let chance = (family_desire * 0.02 * dt_days).clamp(0.0, 0.04);
                let birth_parent_id = self.ids[i];
                if self.roll_conception(birth_parent_id, birth_parent_id, chance)
                    && self.pregnancies.conceive(
                        birth_parent_id,
                        None,
                        autonomy_day,
                        self.x[i],
                        self.y[i],
                        self.home_id[i],
                        self.tribe_id[i],
                    )
                {
                    courtship.begin_human_courtship(
                        birth_parent_id,
                        birth_parent_id,
                        self.x[i],
                        self.y[i],
                    );
                }
            }
            }

            // A child is only created when a real pregnancy reaches its due
            // day. Starvation, homelessness or collapse delays the birth
            // instead of producing a child out of nothing.
            if let Some(preg) = due_birth {
                self.energy[i] *= 0.62;
                self.offspring_count[i] += 1;
                // Reproduction is a real, costly outcome and closes the
                // brain's reward loop: the parent learns from the birth.
                reproduction_reward = 0.45;

                // The co-parent is the real partner recorded at conception.
                let co_parent_id = preg.parent_b;
                let co_parent_name = co_parent_id.and_then(|pid| {
                    self.index_of_id(pid)
                        .and_then(|j| self.names.get(j).cloned())
                });

                let (bx, by) = if self.inside_home[i] {
                    self.home_births += 1;
                    self.emote[i] = ReactionEmote::Love;
                    self.emote_timer[i] = 3.5;
                    (self.home_x[i], self.home_y[i])
                } else {
                    let ox = (self.x[i] + self.rng.gen_range(-2.0..2.0)).rem_euclid(GRID_W as f32);
                    let oy = (self.y[i] + self.rng.gen_range(-2.0..2.0))
                        .clamp(10.0, (GRID_H - 11) as f32);
                    if !planet.is_water_at(ox, oy) {
                        (ox, oy)
                    } else {
                        (self.x[i], self.y[i])
                    }
                };

                // The real birth emits its own flash; there is no fake
                // courtship at the moment of birth.
                courtship.birth_burst(bx, by, PairKind::Human);

                let child_name = FIRST_NAMES[self.rng.gen_range(0..FIRST_NAMES.len())].to_string();
                let child_pers = if self.rng.gen_bool(0.55) {
                    self.personality[i]
                } else {
                    Personality::random(&mut self.rng)
                };
                let child_genome = self.genome[i].mutate(&mut self.rng);
                // The child's own mutation gene sets how far its brain drifts,
                // so body evolvability and neural evolvability are one trait.
                let child_brain = self.brains[i]
                    .offspring_mutated_scaled(&mut self.rng, child_genome.mutation_scale());
                let child_lex = self.lexicons[i].inherit(&mut self.rng);
                let child_proto_lex = self.proto_lexicons[i].inherit(&mut self.rng);
                // Cultural inheritance of the live referential code. The seed
                // combines the parent and the next row id without consuming
                // the world RNG, so the existing world trajectory is unchanged.
                let child_live_signal = self.live_signal_codes[i].inherit_mutated(
                    self.ids[i]
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ (self.next_id as u64).wrapping_mul(0xD1B5_4A32_D192_ED03),
                );
                let child_rec_imm = (self.recovered_immunity[i] * 0.45).clamp(0.0, 0.5);
                // Birth transfers no skill bit. A child starts empty and must
                // be taught by a living parent/neighbour; if every carrier dies
                // first, the recipe is genuinely lost. Prior versions copied
                // three domestic bits for free, which hid that loss path.
                let child_disc = 0u16;
                let child_gen = self.generation[i] + 1;
                let birth_msg = if self.inside_home[i] {
                    format!(
                        "[Yr {:.1}] Born at Home #{} (Gen {})",
                        year,
                        self.home_id[i].unwrap_or(0),
                        child_gen
                    )
                } else {
                    format!("[Yr {:.1}] Born (Gen {})", year, child_gen)
                };
                self.recent_births.push_back(BirthRecord {
                    child_name: child_name.clone(),
                    parent_id: self.ids[i],
                    parent_name: self.names[i].clone(),
                    second_parent_id: co_parent_id,
                    second_parent_name: co_parent_name.clone(),
                    tribe_id: self.tribe_id[i],
                    home_id: self.home_id[i],
                    x: bx,
                    y: by,
                    year,
                    at_home: self.inside_home[i],
                });
                if self.recent_births.len() > 64 {
                    self.recent_births.pop_front();
                }
                if self.inside_home[i] && self.bios[i].len() < 8 {
                    self.bios[i]
                        .push_back(format!("[Yr {:.1}] Had child {} at home", year, child_name));
                }

                self.autonomy
                    .record(i, Outcome::ChildBorn, autonomy_day, 1.5);
                let parent_policy = self.social_policies[i].clone();
                let child_policy = parent_policy.mutated(&mut self.rng);
                let child_mind = self
                    .autonomy
                    .child_seed(i)
                    .unwrap_or(MindSeed {
                        goals: [1.0; crate::sim::autonomy::GOAL_COUNT],
                        role_affinity: [0.25; crate::sim::autonomy::ROLE_COUNT],
                        ambition: 0.1,
                        aspiration: crate::sim::autonomy::Aspiration::Steward,
                        culture_openness: 0.5,
                        conviction: 0.0,
                    });
                newborns.push((
                    child_name,
                    child_pers,
                    self.culture[i],
                    self.era[i],
                    bx,
                    by,
                    wrap_angle(self.angle[i] + std::f32::consts::PI),
                    self.max_energy[i] * 0.48,
                    self.max_energy[i],
                    child_gen,
                    child_genome,
                    child_brain,
                    child_lex,
                    child_proto_lex,
                    child_live_signal,
                    child_rec_imm,
                    child_disc,
                    self.tribe_id[i],
                    self.home_id[i],
                    birth_msg,
                    child_policy,
                    child_mind,
                    self.ids[i],
                    co_parent_id,
                    self.genome[i].lineage_id,
                ));
            }
            if reproduction_reward > 0.0 {
                rewarded[i] += reproduction_reward;
            }

            #[cfg(all(test, feature = "perf-sections"))]
            lap_section!(8, section_at);
            let old_age = self.age_days[i] > 280.0 * self.genome[i].longevity_gene;
            if self.health[i] <= 0.0 || self.energy[i] <= 0.0 || old_age {
                if self.death_cause[i].is_none() {
                    self.death_cause[i] = Some(if old_age {
                        DeathCause::OldAge
                    } else if self.infection_strain[i].is_some() {
                        DeathCause::Disease
                    } else if self.health[i] <= 0.0 {
                        DeathCause::Wound
                    } else if dec.hazard_here > 0.05 {
                        DeathCause::Disaster
                    } else {
                        DeathCause::Starvation
                    });
                }
                self.health[i] = self.health[i].max(0.0);
                dead[i] = true;
            }
            #[cfg(all(test, feature = "perf-sections"))]
            lap_section!(9, section_at);
        }

        // Dialogue log. This runs only after every listener has grounded (or
        // failed to ground) this tick's sounds, so the audience is real. A
        // reply is attached to the line that prompted it; if that line has
        // already left the bounded log, the answer is kept as its own line.
        for i in 0..n {
            let Some(sound) = tick_sounds[i] else {
                continue;
            };
            let listener_names: Vec<String> = decoded_names[i]
                .iter()
                .filter(|&&idx| idx != u32::MAX && (idx as usize) < n)
                .map(|&idx| self.names[idx as usize].clone())
                .collect();
            let listeners = decoded_counts[i];
            if let Some(emission) = reply_emissions[i] {
                let reply = SpokenReply {
                    listener_id: self.ids[i],
                    listener: self.names[i].clone(),
                    sound: emission.reply_sound.text(),
                    meaning: emission.reply_context.describe(),
                    year,
                    listeners,
                    listener_names: listener_names.clone(),
                };
                if !self.note_reply(
                    emission.parent_speaker_id,
                    emission.parent_sound,
                    reply,
                ) {
                    self.note_speech_with_listeners(
                        self.ids[i],
                        self.names[i].clone(),
                        emission.reply_sound.text(),
                        emission.reply_context.describe(),
                        year,
                        listeners,
                        listener_names,
                    );
                }
            } else {
                let sentence = tick_sentences[i].clone();
                let (sound_text, meaning) = match &sentence {
                    Some(sentence) => {
                        (sentence.sounds_text(), sentence.translation.clone())
                    }
                    None => (
                        sound.text(),
                        tick_sound_contexts[i]
                            .unwrap_or(ContextVec::ZERO)
                            .describe(),
                    ),
                };
                self.note_speech_with_listeners_and_sentence(
                    self.ids[i],
                    self.names[i].clone(),
                    sound_text,
                    meaning,
                    year,
                    listeners,
                    listener_names,
                    sentence,
                );
            }
        }

        // Sender reinforcement uses only the listeners' real success signals
        // collected above. A signal nobody grounded teaches the speaker
        // nothing, so silence cannot invent a convention on its own.
        for i in 0..n {
            if let (Some(symbol), Some(meaning)) = (tick_live_symbols[i], tick_live_contexts[i]) {
                let count = live_feedback_count[i];
                if count > 0 {
                    let reward = (live_feedback[i] / count as f32).clamp(0.0, 1.0);
                    self.live_signal_codes[i].learn_production(
                        meaning,
                        symbol,
                        reward,
                        LIVE_SIGNAL_LEARNING_RATE,
                    );
                }
            }
        }

        #[cfg(all(test, feature = "perf-sections"))]
        {
            for (idx, ms) in apply_sections.iter().enumerate() {
                crate::sim::perf_probe::add_ms(APPLY_SECTION_NAMES[idx], *ms);
            }
        }
        #[cfg(test)]
        crate::sim::perf_probe::lap("beings.apply", &mut phase);
        // Apply the collected rewards in parallel. Each row only touches its
        // own brain; the visible behaviour is bit-identical to the old
        // in-loop `apply_reward` calls.
        #[cfg(test)]
        let mut reward_phase = Instant::now();
        let reward_traces: &mut [BeingTrace] = &mut self.traces[..n];
        self.brains[..n]
            .par_iter_mut()
            .zip(rewarded.par_iter())
            .zip(reward_traces.par_iter_mut())
            .zip(decisions.par_iter())
            .for_each(|(((brain, &reward), trace), dec)| {
                brain.apply_reward(reward);
                if dec.freshly_thought {
                    trace.set_last_reward(reward);
                }
            });
        #[cfg(test)]
        crate::sim::perf_probe::lap("beings.reward", &mut reward_phase);
        // Personal space: resolve body overlaps left by movement and shared
        // destinations. Bounded per tick; never pushes into water/footprints.
        self.apply_personal_space(planet);
        #[cfg(test)]
        crate::sim::perf_probe::lap("beings.separation", &mut phase);

        if !prey_killed.is_empty() {
            prey_killed.sort_unstable();
            prey_killed.dedup();
            for h_idx in prey_killed.into_iter().rev() {
                if h_idx < fauna.len() && fauna.species[h_idx].is_herbivore_prey() {
                    fauna.remove_at(h_idx);
                }
            }
            fauna.recount();
        }

        for i in (0..n).rev() {
            if dead[i] && i < self.active_len() {
                let cause = self.death_cause[i].unwrap_or(DeathCause::Unknown);
                self.death_counts.add(cause);
                // Preserve where and for whom this death happened so the
                // aftermath layer can attribute the loss without the hot loop
                // knowing anything about chronicles. Bounded ring: under a
                // massive pulse the oldest reports are dropped, not queued
                // without limit.
                if self.death_pulses.len() >= MAX_DEATH_PULSES {
                    self.death_pulses.pop_front();
                }
                self.death_pulses.push_back(DeathPulse {
                    year,
                    x: self.x[i],
                    y: self.y[i],
                    tribe: self.tribe_id[i],
                    cause,
                });
                if self.recent_deaths.len() >= 64 {
                    self.recent_deaths.pop_front();
                }
                self.recent_deaths.push_back(DeathRecord {
                    year,
                    name: self.names[i].clone(),
                    cause,
                    age_days: self.age_days[i],
                });
                self.process_kin_death(i, year);
                // Preserve where the body fell before the row is swapped out.
                if self.pending_remnant_deaths.len() >= 256 {
                    self.pending_remnant_deaths.remove(0);
                }
                self.pending_remnant_deaths
                    .push((self.x[i], self.y[i], cause));
                self.remove_active_being(i);
            }
        }

        for (
            nm,
            pers,
            cult,
            er,
            px,
            py,
            ang,
            e,
            max_e,
            gen,
            g,
            b,
            lex,
            proto_lex,
            child_live_signal,
            rec_imm,
            disc,
            tid,
            hid,
            bmsg,
            policy,
            child_mind,
            parent_id,
            co_parent_id,
            lineage_id,
        ) in newborns
        {
            let child_id = self.push_being(
                nm,
                pers,
                cult,
                er,
                px,
                py,
                ang,
                e,
                max_e,
                gen,
                g,
                b,
                lex,
                proto_lex,
                child_live_signal,
                rec_imm,
                disc,
                tid,
                hid,
                bmsg,
                Some(child_mind),
            );
            let last = self.active_len() - 1;
            self.social_policies[last] = policy;
            self.total_births += 1;

            // Persist the real birth edge and let each side remember the other.
            self.family.record_birth(
                child_id,
                parent_id,
                co_parent_id,
                lineage_id,
                gen,
            );
            let child_x = self.x[last];
            let child_y = self.y[last];
            let child_name = self.names[last].clone();
            if let Some(pi) = self.index_of_id(parent_id) {
                self.autonomy.remember_person(
                    last,
                    parent_id,
                    self.x[pi],
                    self.y[pi],
                    0.95,
                    autonomy_day,
                );
                self.autonomy.remember_person(
                    pi,
                    child_id,
                    child_x,
                    child_y,
                    0.95,
                    autonomy_day,
                );
                self.add_bio(pi, year, format!("Child {} was born", child_name));
            }
            if let Some(cp) = co_parent_id {
                if let Some(ci) = self.index_of_id(cp) {
                    self.autonomy.remember_person(
                        last,
                        cp,
                        self.x[ci],
                        self.y[ci],
                        0.92,
                        autonomy_day,
                    );
                    self.autonomy.remember_person(
                        ci,
                        child_id,
                        child_x,
                        child_y,
                        0.92,
                        autonomy_day,
                    );
                    self.add_bio(ci, year, format!("Child {} was born", child_name));
                }
            }
        }

        // Couples under a recorded courtship walk together and their recorded
        // positions follow the real beings; block culling uses these ids.
        self.sync_courtship(courtship, planet);
        self.pregnancies.prune(autonomy_day);

        if self.ids.is_empty() && self.nursery_enabled {
            self.extinction_reboots += 1;
            self.spawn_proto_beings(planet, 160);
        }

        for strain in &mut hazards.strains {
            strain.active_cases = 0;
        }
        for inf in &self.infection_strain {
            if let Some(sid) = inf {
                if let Some(st) = hazards.strains.iter_mut().find(|s| s.id == *sid) {
                    st.active_cases += 1;
                }
            }
        }

        self.dictionary = self.language_tracker.decay_and_summarize();
        // Recompute what the living population + school archives can still
        // provide. Any fall caused by death is a real cultural loss.
        self.live_culture.refresh_available();
        // Sample a bounded window of real citizens into the live novelty
        // archive. This never mutates the world; it only observes movement,
        // food intake, real social links and discovered knowledge.
        self.sample_openended(autonomy_day);
        // These aggregates are presentation/save telemetry. Refreshing them a
        // few times per second is indistinguishable in the UI, while the brain
        // structure counters are the most expensive part of the tail pass.
        if tick % 4 == 0 {
            self.recompute_stats();
        }
        #[cfg(test)]
        crate::sim::perf_probe::lap("beings.tail", &mut phase);
        self.last_step_ms = t0.elapsed().as_secs_f32() * 1000.0;
    }

    /// Keep active outdoor citizens out of each other's bodies. Runs once per
    /// tick after movement, is bounded per citizen and never moves anybody into
    /// water or a building footprint. Citizens inside a building are handled by
    /// the interior layout instead.
    pub fn apply_personal_space(&mut self, planet: &Planet) -> usize {
        let n = self.active_len();
        if n < 2 {
            return 0;
        }
        let mut active = Vec::with_capacity(n);
        for i in 0..n {
            active.push(self.inside_building[i].is_none() && !self.inside_home[i]);
        }
        resolve_personal_space(
            &mut self.x[..n],
            &mut self.y[..n],
            &self.ids[..n],
            &active,
            |x, y| {
                planet.is_water_at(x, y) || planet.building_id[planet.idx_at(x, y)] != 0
            },
        )
    }

    /// Sample a bounded round-robin window of active citizens into the live
    /// novelty archive / niche grid. Descriptors come from real movement, real
    /// food eaten, real social links and real discoveries. Returns the number
    /// of citizens sampled this tick.
    pub fn sample_openended(&mut self, day: f64) -> usize {
        let n = self.active_len();
        self.openended.decay(day);
        let Some(start) = self.openended.take_sample_start(n) else {
            return 0;
        };
        let budget = self.openended.sample_budget().min(n);
        for offset in 0..budget {
            let i = (start + offset) % n;
            let id = self.ids[i];
            let obs = LiveObservation {
                id,
                lineage: self.genome[i].lineage_id,
                x: self.x[i],
                y: self.y[i],
                world_width: GRID_W as f32,
                food_eaten: self.food_eaten[i],
                relationships: self.family.relationships(id).len() as u32,
                discovery_bits: self.discoveries[i],
                health: self.health[i],
                food_inv: self.food_inv[i],
                offspring: self.offspring_count[i],
                day,
            };
            self.openended.observe(obs);
        }
        budget
    }

    /// Real live novelty / MAP-Elites readings for the research inspector.
    pub fn openended_report(&self) -> LiveOpenEndedMetrics {
        self.openended.metrics()
    }

    pub fn recompute_stats(&mut self) {
        let n = self.ids.len();
        if n == 0 {
            self.avg_hidden_neurons = 0.0;
            self.avg_connections = 0.0;
            self.avg_complexity = 0.0;
            self.max_complexity = 0.0;
            self.avg_immunity = 0.0;
            self.infected_count = 0;
            self.signaling_ratio = 0.0;
            self.avg_social_need = 0.0;
            self.avg_heard_trust = 0.0;
            self.avg_curiosity = 0.0;
            self.avg_competence = 0.0;
            self.avg_learning_progress = 0.0;
            self.exploration_pct = 0.0;
            return;
        }
        let mut sum_h = 0usize;
        let mut sum_c = 0usize;
        let mut sum_comp = 0.0f32;
        let mut max_comp = 0.0f32;
        let mut sum_imm = 0.0f32;
        let mut sum_social = 0.0f32;
        let mut sum_trust = 0.0f32;
        let mut sum_curiosity = 0.0f32;
        let mut sum_competence = 0.0f32;
        let mut sum_progress = 0.0f32;
        let mut exploring = 0usize;
        let mut sig_active = 0usize;
        let mut infected = 0usize;
        let mut max_gen = self.max_generation;

        for i in 0..n {
            sum_h += self.brains[i].hidden_count();
            sum_c += self.brains[i].active_connection_count();
            let comp = self.brains[i].complexity_score();
            sum_comp += comp;
            if comp > max_comp {
                max_comp = comp;
            }
            sum_imm += (self.genome[i].immunity_gene + self.recovered_immunity[i] * 0.5).min(1.0);
            sum_social += self.social_need[i];
            sum_trust += self.heard_trust[i];
            sum_curiosity += self.brains[i].curiosity();
            sum_competence += self.brains[i].competence.clamp(0.0, 1.0);
            sum_progress += self.brains[i].learning_progress();
            if self
                .autonomy
                .mind(i)
                .map(|m| m.current_goal == Goal::Explore)
                .unwrap_or(false)
            {
                exploring += 1;
            }
            if self.speaking[i] {
                sig_active += 1;
            }
            if self.infection_strain[i].is_some() {
                infected += 1;
            }
            if self.generation[i] > max_gen {
                max_gen = self.generation[i];
            }
        }

        let nf = n as f32;
        self.max_generation = max_gen;
        self.avg_hidden_neurons = sum_h as f32 / nf;
        self.avg_connections = sum_c as f32 / nf;
        self.avg_complexity = sum_comp / nf;
        self.max_complexity = max_comp;
        self.avg_immunity = sum_imm / nf;
        self.avg_social_need = sum_social / nf;
        self.avg_heard_trust = sum_trust / nf;
        self.avg_curiosity = sum_curiosity / nf;
        self.avg_competence = sum_competence / nf;
        self.avg_learning_progress = sum_progress / nf;
        self.exploration_pct = exploring as f32 / nf;
        let report = self.autonomy.report();
        self.goal_successes = report.successes;
        self.goal_failures = report.failures;
        self.total_explorations = report.explorations;
        self.infected_count = infected;
        self.signaling_ratio = sig_active as f32 / nf;
    }

    pub fn adopt_tribe_language(&mut self, idx: usize, lang: &crate::sim::social::TribeLanguage) {
        for term in 0..NUM_TERMS {
            if self.social_conf[idx][term] < 40 && self.rng.gen_bool(0.75) {
                self.social_words[idx][term] = lang.words[term];
                self.social_conf[idx][term] = 40;
            }
        }
    }

    pub fn speaker_word(&mut self, idx: usize, term: usize, fallback: u16) -> u16 {
        if self.social_conf[idx][term] > 0 {
            self.social_words[idx][term]
        } else {
            self.social_words[idx][term] = fallback;
            self.social_conf[idx][term] = 30;
            fallback
        }
    }

    pub fn comprehension_for(&self, idx: usize, u: &Utterance) -> f32 {
        let mut got = 0.0;
        let mut total = 0.0;
        let at = act_term(u.act);
        let ct = concept_term(u.topic);
        let ot = concept_term(u.object);
        total += 1.0;
        if self.social_conf[idx][at] > 10 && self.social_words[idx][at] == u.words[0] {
            got += 1.0;
        }
        total += 1.0;
        if self.social_conf[idx][ct] > 10 && self.social_words[idx][ct] == u.words[1] {
            got += 1.0;
        }
        if u.words[2] != u16::MAX {
            total += 1.0;
            if self.social_conf[idx][ot] > 10 && self.social_words[idx][ot] == u.words[2] {
                got += 1.0;
            }
        }
        got / total
    }

    pub fn learn_utterance(&mut self, idx: usize, u: &Utterance, confidence: u8) {
        for (term, word) in [
            (act_term(u.act), u.words[0]),
            (concept_term(u.topic), u.words[1]),
            (concept_term(u.object), u.words[2]),
        ] {
            if word != u16::MAX && confidence > self.social_conf[idx][term] {
                self.social_words[idx][term] = word;
                self.social_conf[idx][term] = confidence;
            }
        }
    }

    pub fn word_text_for(&self, idx: usize, term: usize) -> String {
        if self.social_conf[idx][term] > 0 {
            crate::sim::social::word_text(self.social_words[idx][term])
        } else {
            "—".to_string()
        }
    }

    pub fn find_closest_at(&self, px: f32, py: f32, max_dist: f32) -> Option<usize> {
        let mut best = None;
        let mut best_d2 = max_dist * max_dist;
        for i in 0..self.ids.len() {
            let dx = SpatialGrid::wrapped_dx(px, self.x[i]);
            let dy = self.y[i] - py;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best = Some(i);
            }
        }
        best
    }

    /// Index for an externally referenced citizen id (institutions, trade).
    pub fn index_of_id(&self, id: u64) -> Option<usize> {
        self.ids.iter().position(|&x| x == id)
    }

    /// Real, bounded kin view used by the inspector and dossier layer.
    pub fn family_relations(&self, idx: usize) -> Vec<FamilyRelation> {
        let Some(&id) = self.ids.get(idx) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for link in self.family.relationships(id) {
            let name = self
                .index_of_id(link.id)
                .and_then(|i| self.names.get(i).cloned())
                .unwrap_or_else(|| format!("Citizen #{}", link.id));
            out.push(FamilyRelation {
                id: link.id,
                kind: link.kind.name(),
                name,
            });
        }
        out
    }

    /// Reconcile the kinship table with the living rows after a load or a
    /// large cohort change. Links are keyed by id, so row order is irrelevant.
    pub fn ensure_family_sync(&mut self) {
        let rows: Vec<(u64, u32, u32)> = self
            .ids
            .iter()
            .enumerate()
            .map(|(i, id)| {
                (
                    *id,
                    self.genome.get(i).map(|g| g.lineage_id).unwrap_or(0),
                    self.generation.get(i).copied().unwrap_or(1),
                )
            })
            .collect();
        self.family.ensure_living(&rows);
    }

    #[inline]
    fn is_adult(&self, idx: usize) -> bool {
        let lifespan = (280.0 * self.genome[idx].longevity_gene).max(1.0);
        self.age_days[idx] >= 12.0 && self.age_days[idx] < lifespan * 0.90
    }

    /// Strength of this being's real bond with its living partner, read from
    /// remembered social interaction rather than from a counter.
    fn real_partner_bond(&self, idx: usize) -> f32 {
        let Some(partner) = self.family.live_partner(self.ids[idx]) else {
            return 0.0;
        };
        self.autonomy.bond_with(idx, partner).clamp(0.0, 1.0)
    }

    /// Find the real partner, or a mutually-bonded single adult nearby who can
    /// become the co-parent of this birth. Returns `None` rather than inventing
    /// a second parent.
    fn co_parent_for(&self, idx: usize) -> Option<u64> {
        let idx_of = self.id_index_map();
        self.co_parent_for_with_index(idx, &idx_of)
    }

    fn co_parent_for_with_index(
        &self,
        idx: usize,
        idx_of: &HashMap<u64, usize>,
    ) -> Option<u64> {
        let id = self.ids[idx];
        if let Some(partner) = self.family.live_partner(id) {
            return Some(partner);
        }
        let mind = self.autonomy.mind(idx)?;
        let mut best: Option<(u64, f32)> = None;
        for person in &mind.memory.people {
            if person.id == 0 || person.id == id || person.affinity < 0.45 {
                continue;
            }
            if self.family.live_partner(person.id).is_some() {
                continue;
            }
            let Some(&j) = idx_of.get(&person.id) else {
                continue;
            };
            if !self.is_adult(j) || j == idx {
                continue;
            }
            let dx = SpatialGrid::wrapped_dx(self.x[idx], self.x[j]);
            let dy = self.y[j] - self.y[idx];
            if dx * dx + dy * dy > 24.0 * 24.0 {
                continue;
            }
            // A bond must be mutual to become a real partnership.
            if self.autonomy.bond_with(j, id) < 0.25 {
                continue;
            }
            // Conservative open-ended pressure: an otherwise eligible mate
            // whose lineage explores an underfilled niche gets a small bonus.
            // Health/food/adult/bond gates above are unchanged.
            let openness = self
                .openended
                .lineage_bonus(self.genome[j].lineage_id);
            let score = person.affinity + 0.12 * openness;
            if best.map_or(true, |(_, a)| score > a) {
                best = Some((person.id, score));
            }
        }
        best.map(|(partner, _)| partner)
    }

    /// Deterministic conception roll. Uses stable ids and the tick counter (not
    /// the shared RNG), so replay is exact and unrelated subsystems keep their
    /// random stream.
    fn roll_conception(&self, a: u64, b: u64, chance: f32) -> bool {
        if chance <= 0.0 {
            return false;
        }
        let mut x = self.step_count.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ a.wrapping_mul(0xD6E8_FEB8_6659_FD93)
            ^ b.rotate_left(17);
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        ((x & 0xFFFF) as f32 / 65_535.0) < chance.clamp(0.0, 1.0)
    }

    /// Can this citizen conceive right now? Returns the real partner id when
    /// every condition holds: both adults, a real partner (or strong mutual
    /// bond), adequate food/energy/health, a home, calm/secure conditions,
    /// cultural family desire, population headroom and no active cooldown.
    ///
    /// This is deliberately a pure predicate so the rules can be tested without
    /// running the whole simulation.
    fn conception_candidate(
        &self,
        idx: usize,
        day: f64,
        max_beings: usize,
        pending_newborns: usize,
        family_desire: f32,
    ) -> Option<u64> {
        let idx_of = self.id_index_map();
        self.conception_candidate_with_index(
            idx,
            day,
            max_beings,
            pending_newborns,
            family_desire,
            &idx_of,
        )
    }

    fn conception_candidate_with_index(
        &self,
        idx: usize,
        day: f64,
        max_beings: usize,
        pending_newborns: usize,
        family_desire: f32,
        idx_of: &HashMap<u64, usize>,
    ) -> Option<u64> {
        if idx >= self.ids.len() || !self.is_adult(idx) {
            return None;
        }
        // The mind must actually want a family; culture makes this vary
        // between people who are otherwise identical. The gateway is low: the
        // culture mostly changes how often conception is attempted, not
        // whether family life is conceivable at all.
        if family_desire < 0.03 {
            return None;
        }
        // Body condition: a hungry, sick, exhausted or traumatised person does
        // not conceive. These are hard gateways, not probabilities. A well-fed
        // adult can be at ~70% reserve after a day's work, so 65% is the floor.
        if self.energy[idx] < self.max_energy[idx] * 0.55
            || self.health[idx] < 0.50
            || self.food_inv[idx] < 1.0
            || self.morale[idx] < 0.25
            || self.shock[idx] > 0.30
        {
            return None;
        }
        // Shelter: a real home when one exists, otherwise membership of a
        // settled tribe with stable morale (the pre-housing equivalent of a
        // home). Nomadic, unsheltered people do not conceive.
        let sheltered = self.home_id[idx].is_some()
            || self.inside_home[idx]
            || (self.tribe_id[idx].is_some() && self.morale[idx] > 0.45);
        if !sheltered {
            return None;
        }
        // Population pressure: conception stops before the hard cap, leaving
        // room for the children already gestating.
        let soft_cap = (max_beings as f32 * 0.92) as usize;
        if self.ids.len() + pending_newborns >= soft_cap.max(1) {
            return None;
        }

        let id = self.ids[idx];
        let partner = match self.family.live_partner(id) {
            Some(partner) => {
                if partner == 0 || partner == id || self.pregnancies.pregnancy_of(partner).is_some()
                {
                    return None;
                }
                partner
            }
            None => self.co_parent_for_with_index(idx, idx_of)?,
        };
        let j = *idx_of.get(&partner)?;
        if j == idx || !self.is_adult(j) {
            return None;
        }
        // Both partners must be in reasonable condition and close enough to
        // actually be a couple, not two people on opposite sides of the map.
        if self.energy[j] < self.max_energy[j] * 0.40
            || self.health[j] < 0.45
            || self.food_inv[j] < 0.5
        {
            return None;
        }
        let dx = SpatialGrid::wrapped_dx(self.x[idx], self.x[j]);
        let dy = self.y[j] - self.y[idx];
        // A couple must share a settlement; 30 tiles is the scale of a tribe's
        // daily range. This is not a same-tile requirement, but two people on
        // opposite sides of the map do not conceive.
        if dx * dx + dy * dy > 30.0 * 30.0 {
            return None;
        }
        // Real bond: a durable partnership is enough (remembered affinity
        // decays between meetings), while a not-yet-formal couple needs a
        // genuinely strong mutual bond that can become one.
        let bond = self.autonomy.bond_with(idx, partner).clamp(0.0, 1.0);
        let mutual = self.autonomy.bond_with(j, id).clamp(0.0, 1.0);
        if self.family.live_partner(id).is_some() {
            if bond < 0.10 || mutual < 0.05 {
                return None;
            }
        } else if bond < 0.35 || mutual < 0.20 {
            return None;
        }
        if !self.pregnancies.can_conceive(id, Some(partner), day) {
            return None;
        }
        Some(partner)
    }

    /// Explicit opt-in exception: a healthy, housed, highly family-oriented
    /// adult with no possible partner. Never used unless
    /// [`Self::allow_single_parent_births`] is enabled, and still far rarer
    /// than a couple's conception.
    fn single_parent_candidate(&self, idx: usize, day: f64, family_desire: f32) -> bool {
        let idx_of = self.id_index_map();
        self.single_parent_candidate_with_index(idx, day, family_desire, &idx_of)
    }

    fn single_parent_candidate_with_index(
        &self,
        idx: usize,
        day: f64,
        family_desire: f32,
        idx_of: &HashMap<u64, usize>,
    ) -> bool {
        if !self.allow_single_parent_births || idx >= self.ids.len() || !self.is_adult(idx) {
            return false;
        }
        if family_desire < 0.75
            || self.energy[idx] < self.max_energy[idx] * 0.90
            || self.health[idx] < 0.85
            || self.food_inv[idx] < 6.0
            || self.morale[idx] < 0.60
            || self.home_id[idx].is_none()
        {
            return false;
        }
        let id = self.ids[idx];
        if self.family.live_partner(id).is_some()
            || self.co_parent_for_with_index(idx, idx_of).is_some()
        {
            return false;
        }
        self.pregnancies.can_conceive(id, None, day)
    }

    /// Take a due pregnancy if the parent is still able to give birth. A
    /// starving or homeless parent keeps the pregnancy and is retried later;
    /// the child is never created out of nothing.
    fn take_due_birth(&mut self, idx: usize, day: f64) -> Option<Pregnancy> {
        if idx >= self.ids.len() {
            return None;
        }
        let id = self.ids[idx];
        let _due = self.pregnancies.due(id, day)?;
        let energy_ok = self.energy[idx] > self.max_energy[idx] * 0.30;
        let health_ok = self.health[idx] > 0.45;
        let sheltered = self.home_id[idx].is_some()
            || self.inside_home[idx]
            || (self.tribe_id[idx].is_some() && self.morale[idx] > 0.35);
        let calm = self.morale[idx] > 0.20 && self.shock[idx] < 0.60;
        if !(energy_ok && health_ok && sheltered && calm) {
            return None;
        }
        self.pregnancies.complete(id, day)
    }

    /// Keep recorded human courtships glued to the real couple and let them
    /// walk together. Runs once per tick after movement and personal space, so
    /// the pair is never drawn at a stale place and never teleports.
    fn sync_courtship(&mut self, courtship: &mut CourtshipSystem, planet: &Planet) {
        if courtship.is_empty() {
            return;
        }
        let pairs: Vec<(u64, u64)> = courtship
            .active()
            .iter()
            .filter(|p| p.kind.is_human())
            .map(|p| (p.a_id, p.b_id))
            .collect();
        // One id -> row map serves every pair, instead of two linear scans of
        // the whole population per couple.
        let idx_of = self.id_index_map();
        for (a, b) in pairs {
            let (Some(ia), Some(ib)) = (idx_of.get(&a).copied(), idx_of.get(&b).copied()) else {
                courtship.end_human(a, b);
                continue;
            };
            // The animation lives on the outdoor surface. If either partner is
            // inside a home or another building, the sprites are hidden by the
            // cutaway rules; drawing a ring between two hidden people produced
            // the "courtship with a ghost" frames. End the presentation (the
            // real pregnancy is unaffected).
            if self.inside_home[ia]
                || self.inside_home[ib]
                || self.inside_building_id(ia).is_some()
                || self.inside_building_id(ib).is_some()
            {
                courtship.end_human(a, b);
                continue;
            }
            // Walk the couple toward each other, bounded per tick and never
            // into water. Partners inside a home are already together.
            if ia != ib && !self.inside_home[ia] && !self.inside_home[ib] {
                let dx = SpatialGrid::wrapped_dx(self.x[ia], self.x[ib]);
                let dy = self.y[ib] - self.y[ia];
                let d = (dx * dx + dy * dy).sqrt();
                // A recorded courtship is a close embrace, not a map-wide
                // tether. If the pair is separated by terrain, water or a
                // building detour, stop animating rather than draw hearts over
                // the empty midpoint for several days.
                if d > 12.0 {
                    courtship.end_human(a, b);
                    continue;
                }
                if d > 1.0 && d < 28.0 {
                    let pull = ((d - 1.0) * 0.06).clamp(0.0, 0.10);
                    let ux = dx / d;
                    let uy = dy / d;
                    for (i, sign) in [(ia, 1.0_f32), (ib, -1.0_f32)] {
                        let nx = (self.x[i] + ux * pull * sign).rem_euclid(GRID_W as f32);
                        let ny = (self.y[i] + uy * pull * sign)
                            .clamp(10.0, (GRID_H - 11) as f32);
                        if !planet.is_water_at(nx, ny) {
                            self.x[i] = nx;
                            self.y[i] = ny;
                        }
                    }
                }
            }
            let (Some(ia), Some(ib)) = (self.index_of_id(a), self.index_of_id(b)) else {
                courtship.end_human(a, b);
                continue;
            };
            courtship.track_human(a, b, self.x[ia], self.y[ia], self.x[ib], self.y[ib]);
        }
    }

    /// Form real partnerships from mutual remembered bonds of nearby, single
    /// adults. This is deterministic and bounded; no random spouse is spawned.
    /// Stable id -> row index for the current population. Parked (cohort)
    /// citizens are included; callers that may only pair active rows check the
    /// index against `active_len()`.
    fn id_index_map(&self) -> HashMap<u64, usize> {
        let mut idx_of = HashMap::with_capacity(self.ids.len());
        for (i, &id) in self.ids.iter().enumerate() {
            idx_of.insert(id, i);
        }
        idx_of
    }

    fn update_partnerships(&mut self, year: f64, day: f64, idx_of: &HashMap<u64, usize>) {
        let n = self.active_len();
        if n < 2 {
            return;
        }
        let mut bonds: Vec<(u64, f32)> = Vec::with_capacity(crate::sim::autonomy::MAX_PEOPLE);
        for i in 0..n {
            let id = self.ids[i];
            if self.family.live_partner(id).is_some() || !self.is_adult(i) {
                continue;
            }
            bonds.clear();
            if let Some(m) = self.autonomy.mind(i) {
                bonds.extend(
                    m.memory
                        .people
                        .iter()
                        .filter(|p| p.affinity >= 0.40)
                        .map(|p| (p.id, p.affinity)),
                );
            }
            // Underfilled lineages get a small explicit bonus, but a real
            // mutual bond and every proximity/adult gate still decide whether
            // a partnership can form at all.
            for bond in &mut bonds {
                if let Some(&j) = idx_of.get(&bond.0) {
                    let openness = self.openended.lineage_bonus(self.genome[j].lineage_id);
                    bond.1 += 0.10 * openness;
                }
            }
            bonds.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(partner_id, _) in &bonds {
                let Some(&j) = idx_of.get(&partner_id) else {
                    continue;
                };
                // Parked rows cannot form a fully simulated partnership, and
                // each pair is considered once, from the lower row index.
                if j >= n
                    || j <= i
                    || !self.is_adult(j)
                    || self.family.live_partner(partner_id).is_some()
                {
                    continue;
                }
                let dx = SpatialGrid::wrapped_dx(self.x[i], self.x[j]);
                let dy = self.y[j] - self.y[i];
                if dx * dx + dy * dy > 24.0 * 24.0 {
                    continue;
                }
                if self.autonomy.bond_with(j, id) < 0.25 {
                    continue;
                }
                if !self.family.set_partner(id, partner_id, day) {
                    continue;
                }
                let a_name = self.names[i].clone();
                let b_name = self.names[j].clone();
                let (bx, by) = (self.x[j], self.y[j]);
                let (ax, ay) = (self.x[i], self.y[i]);
                self.autonomy.remember_person(i, partner_id, bx, by, 0.88, day);
                self.autonomy
                    .remember_person(j, id, ax, ay, 0.88, day);
                self.affection[i] = (self.affection[i] + 0.06).min(1.0);
                self.affection[j] = (self.affection[j] + 0.06).min(1.0);
                self.add_bio(i, year, format!("Became partners with {}", b_name));
                self.add_bio(j, year, format!("Became partners with {}", a_name));
                self.autonomy.record(i, Outcome::Socialized, day, 0.7);
                self.autonomy.record(j, Outcome::Socialized, day, 0.7);
                break;
            }
        }
    }

    /// One bounded pass over real partner/child/parent links for every active
    /// row. Dormant rows keep their registry links but are not scored until
    /// they wake up.
    fn real_kin_proximity(&self, idx_of: &HashMap<u64, usize>) -> Vec<KinProximity> {
        let n = self.active_len();
        // Each row reads only its own family record and the read-only position
        // arrays, so the pass can run in parallel with identical results.
        (0..n)
            .into_par_iter()
            .map(|i| {
                let mut prox = KinProximity::default();
                let max_d = self.genome[i].sensor_range.clamp(8.0, 60.0);
                let mut best_d2 = f32::INFINITY;
                let mut kin = [usize::MAX; 12];
                let mut k = 0usize;
                if let Some(rec) = self.family.record(self.ids[i]) {
                    if let Some(partner_id) = rec.partner {
                        if rec.partner_alive {
                            prox.has_partner = true;
                            prox.partner_bond = self
                                .autonomy
                                .bond_with(i, partner_id)
                                .clamp(0.0, 1.0);
                        }
                        if let Some(&j) = idx_of.get(&partner_id) {
                            if k < kin.len() {
                                kin[k] = j;
                                k += 1;
                            }
                        }
                    }
                    for child in &rec.children {
                        if let Some(&j) = idx_of.get(child) {
                            prox.living_children = prox.living_children.saturating_add(1);
                            if k < kin.len() {
                                kin[k] = j;
                                k += 1;
                            }
                        }
                    }
                    for parent in &rec.parents {
                        if let Some(&j) = idx_of.get(parent) {
                            if k < kin.len() {
                                kin[k] = j;
                                k += 1;
                            }
                        }
                    }
                }
                for &j in &kin[..k] {
                    if j == i {
                        continue;
                    }
                    let dx = SpatialGrid::wrapped_dx(self.x[i], self.x[j]);
                    let dy = self.y[j] - self.y[i];
                    let d2 = dx * dx + dy * dy;
                    if d2 <= 32.0 * 32.0 {
                        prox.nearby = prox.nearby.saturating_add(1);
                    }
                    if d2 < best_d2 && d2 <= max_d * max_d {
                        best_d2 = d2;
                        prox.nearest = Some((j, best_d2.sqrt()));
                    }
                }
                prox
            })
            .collect()
    }

    /// A home already occupied by this being's partner or parent. Used by the
    /// civilization home-assignment pass so families can co-reside.
    pub fn preferred_family_home(&self, idx: usize) -> Option<u32> {
        let Some(&id) = self.ids.get(idx) else {
            return None;
        };
        let mut candidates: Vec<u64> = Vec::with_capacity(12);
        if let Some(partner) = self.family.live_partner(id) {
            candidates.push(partner);
        }
        candidates.extend(self.family.parents_of(id).iter().copied());
        for child in self.family.children_of(id) {
            if self
                .index_of_id(*child)
                .is_some_and(|j| self.is_adult(j))
            {
                candidates.push(*child);
            }
        }
        for kin in candidates {
            if let Some(j) = self.index_of_id(kin) {
                if let Some(home) = self.home_id[j] {
                    return Some(home);
                }
            }
        }
        None
    }

    /// Apply real bereavement and inheritance before a dead row is removed.
    /// Only called for fully simulated (active) deaths. Off-screen cohort deaths
    /// unlink the registry without morale/inheritance effects.
    fn process_kin_death(&mut self, idx: usize, year: f64) {
        let id = self.ids[idx];
        let dead_name = self.names[idx].clone();
        let Some(rec) = self.family.record(id).cloned() else {
            return;
        };
        let day = year * 365.25;

        let mut mourners: Vec<(u64, f32, &'static str)> = Vec::with_capacity(12);
        if let Some(partner) = rec.partner {
            if rec.partner_alive && self.index_of_id(partner).is_some() {
                mourners.push((partner, 0.32, "partner"));
            }
        }
        for child in &rec.children {
            if self.index_of_id(*child).is_some() {
                mourners.push((*child, 0.20, "child"));
            }
        }
        for parent in &rec.parents {
            if self.index_of_id(*parent).is_some() {
                mourners.push((*parent, 0.14, "parent"));
            }
        }
        for (kin_id, loss, relation) in mourners {
            let Some(k) = self.index_of_id(kin_id) else {
                continue;
            };
            self.morale[k] = (self.morale[k] - loss).clamp(0.0, 1.0);
            self.add_bio(
                k,
                year,
                format!("Lost {} ({})", dead_name, relation),
            );
            self.autonomy.grieve(k, day, loss / 0.32);
        }

        // Real inheritance: children first, then a surviving partner. The dead
        // row keeps whatever is not passed on (funerary goods).
        let mut child_indices: Vec<usize> = rec
            .children
            .iter()
            .filter_map(|cid| self.index_of_id(*cid))
            .take(crate::sim::family::MAX_CHILDREN)
            .collect();
        child_indices.sort_unstable();
        child_indices.dedup();
        let partner_idx = rec
            .partner
            .filter(|_| rec.partner_alive)
            .and_then(|pid| self.index_of_id(pid));
        let total = self.wealth[idx].max(0.0);
        let mut paid = 0.0_f32;
        let child_share = if child_indices.is_empty() {
            0.0
        } else {
            total * 0.85 / child_indices.len() as f32
        };
        for child in &child_indices {
            if child_share > 0.0 {
                self.wealth[*child] = (self.wealth[*child] + child_share).max(0.0);
                paid += child_share;
            }
            let inherited_edu = (self.education_level[idx] * 0.65).clamp(0.0, 1.0);
            if inherited_edu > 0.0 {
                self.education_level[*child] =
                    (self.education_level[*child] * 0.55 + inherited_edu * 0.45).min(1.0);
            }
            self.autonomy.inherit_skills(idx, *child, 0.60);
        }
        if let Some(partner) = partner_idx {
            if !child_indices.contains(&partner) {
                let partner_share = if child_indices.is_empty() {
                    total * 0.85
                } else {
                    total * 0.15
                };
                self.wealth[partner] = (self.wealth[partner] + partner_share).max(0.0);
                paid += partner_share;
                self.autonomy.inherit_skills(idx, partner, 0.30);
            }
        }
        self.wealth[idx] = (self.wealth[idx] - paid).max(0.0);
    }

    /// Emergent political ambition: capable, brave/industrious citizens with
    /// private wealth are more willing to seek or seize power. This is read by
    /// the institutions layer for coups; it is not a scripted role.
    pub fn ambition_score(&self, idx: usize) -> f32 {
        if idx >= self.ids.len() {
            return 0.0;
        }
        let personality = match self.personality[idx] {
            Personality::Brave => 0.30,
            Personality::Industrious => 0.22,
            Personality::Social => 0.16,
            Personality::Curious => 0.10,
            Personality::Cautious => 0.02,
        };
        let brain = (self.brains[idx].complexity_score() / 45.0).clamp(0.0, 0.35);
        let wealth = (self.wealth[idx] / 40.0).clamp(0.0, 0.25);
        let age = if self.age_days[idx] > 20.0 { 0.08 } else { 0.0 };
        let learned = self.autonomy.ambition(idx) * 0.35;
        (personality + brain + wealth + age + learned).clamp(0.0, 1.0)
    }

    /// Learned aspiration used by the civilization layer for role hints,
    /// elections and public biographies.
    pub fn aspiration_of(&self, idx: usize) -> crate::sim::autonomy::Aspiration {
        self.autonomy.aspiration(idx)
    }

    pub fn goal_weight_of(&self, idx: usize, goal: crate::sim::autonomy::Goal) -> f32 {
        self.autonomy.goal_weight(idx, goal)
    }

    pub fn leadership_score_of(&self, idx: usize) -> f32 {
        self.autonomy.leadership_score(idx)
    }

    pub fn preferred_role_of(&self, idx: usize) -> Option<CitizenRole> {
        self.autonomy.preferred_role(idx)
    }

    /// Score of one occupation for this citizen: learned practice + goals +
    /// aspiration. The civilization layer adds opportunity and community need.
    pub fn role_score_of(&self, idx: usize, role: CitizenRole) -> f32 {
        self.autonomy.role_score(idx, role)
    }

    pub fn grievance_of(&self, idx: usize) -> f32 {
        self.autonomy.grievance(idx)
    }

    pub fn smartest_being_id(&self) -> Option<u64> {
        let mut best_idx = None;
        let mut best_score = -1.0_f32;
        for i in 0..self.ids.len() {
            let score = self.brains[i].complexity_score()
                + self.discoveries[i].count_ones() as f32 * 5.0
                + self.generation[i] as f32 * 0.6
                + self.offspring_count[i] as f32 * 4.5
                + self.prey_hunted[i] as f32 * 1.2
                + self.food_eaten[i] * 0.8;
            if score > best_score {
                best_score = score;
                best_idx = Some(i);
            }
        }
        best_idx.map(|i| self.ids[i])
    }

    pub fn snapshot_by_id(&self, id: u64) -> Option<BeingSnapshot> {
        let idx = self.ids.iter().position(|&x| x == id)?;
        let fitness = self.age_days[idx] * 0.1
            + self.food_eaten[idx] * 2.0
            + self.prey_hunted[idx] as f32 * 10.0
            + self.offspring_count[idx] as f32 * 15.0;
        Some(BeingSnapshot {
            id: self.ids[idx],
            name: self.names[idx].clone(),
            personality: self.personality[idx],
            culture: self.culture[idx],
            era: self.era[idx],
            generation: self.generation[idx],
            lineage_id: self.genome[idx].lineage_id,
            hue: self.genome[idx].hue,
            skin_tone: self.genome[idx].skin_tone,
            hair_color: self.genome[idx].hair_color,
            x: self.x[idx],
            y: self.y[idx],
            energy: self.energy[idx],
            max_energy: self.max_energy[idx],
            health: self.health_at(idx),
            wounds: self.wounds_at(idx),
            bleeding: self.bleeding_at(idx),
            pain: self.pain_at(idx),
            shock: self.shock_at(idx),
            morale: self.morale_at(idx),
            injuries: self
                .injuries
                .get(idx)
                .map(|set| set.iter().copied().collect())
                .unwrap_or_default(),
            age_days: self.age_days[idx],
            walk_frame: walk_frame_from_phase(self.walk_phase[idx]),
            sensor_range: self.genome[idx].sensor_range,
            speed_gene: self.genome[idx].speed_gene,
            immunity_gene: self.genome[idx].immunity_gene,
            mutation_rate: self.genome[idx].mutation_rate,
            recovered_immunity: self.recovered_immunity[idx],
            infected_strain: self.infection_strain[idx],
            speaking: self.speaking[idx],
            spoken_word: self.spoken_word[idx],
            spoken_ctx: self.spoken_ctx[idx],
            heard_word: self.heard_word[idx],
            heard_meaning: self.heard_meaning[idx],
            heard_trust: self.heard_trust[idx],
            social_need: self.social_need[idx],
            last_spoken: self.last_spoken[idx],
            heard_utterance: self.heard_utterance[idx],
            mem_food_str: self.mem_food_str[idx],
            food_eaten: self.food_eaten[idx],
            prey_hunted: self.prey_hunted[idx],
            offspring_count: self.offspring_count[idx],
            tribe_id: self.tribe_id[idx],
            home_id: self.home_id[idx],
            work_id: self.work_id[idx],
            inside_home: self.inside_home[idx],
            inside_building: self.inside_building[idx],
            interior_room: self.interior_room[idx],
            interior_activity: self.interior_activity[idx],
            school_building_id: self.school_building_id[idx],
            work_building_id: self.work_id[idx],
            working: self.working[idx],
            affection: self.affection[idx],
            civic_trust: self.civic_trust[idx],
            role: self.role[idx],
            has_tool: self.has_tool[idx],
            tool_durability: self.live_tools.durability_at(idx),
            tool_skill: self.live_tools.skill_at(idx),
            tool_uses: self.live_tools.uses_at(idx),
            culture_best: self.live_culture.best_for(idx),
            culture_mean: self.live_culture.mean_for(idx),
            carried_mats: self.carried_mats[idx],
            food_inv: self.food_inv[idx],
            wood_inv: self.wood_inv[idx],
            ore_inv: self.ore_inv[idx],
            goods_inv: self.goods_inv[idx],
            wealth: self.wealth[idx],
            education_level: self.education_level[idx],
            studying_at_school: self.studying_at_school[idx],
            discoveries: self.discoveries[idx],
            emote: self.emote[idx],
            fitness,
            bio: self.bios[idx].iter().cloned().collect(),
            brain: self.brains[idx].clone(),
            lexicon: self.lexicons[idx].clone(),
            proto_lexicon: self.proto_lexicons[idx].clone(),
            live_signal_code: self.live_signal_codes[idx].clone(),
            last_sound: self.last_sound[idx],
            last_sound_context: self.last_sound_context[idx],
            heard_sound: self.heard_sound[idx],
            heard_sound_context: self.heard_sound_context[idx],
            heard_sound_reward: self.heard_sound_reward[idx],
            last_outputs: self.last_outputs[idx],
        })
    }
}

/// How strongly a citizen's role and current plan point at work, study or
/// building. This is a real activity signal used to choose the work topic, not
/// a statement that the citizen already owns advanced tools.
fn work_focus(role: CitizenRole, action: AutonomyAction) -> f32 {
    let role_base: f32 = match role {
        CitizenRole::Forager => 0.18,
        CitizenRole::Builder => 0.55,
        CitizenRole::Scholar => 0.60,
        CitizenRole::Healer => 0.45,
    };
    let action_base: f32 = match action {
        AutonomyAction::Work => 0.55,
        AutonomyAction::Study => 0.50,
        AutonomyAction::Build => 0.55,
        AutonomyAction::Forage => 0.12,
        AutonomyAction::Explore => 0.08,
        AutonomyAction::Socialize => 0.0,
        AutonomyAction::Rest => 0.0,
        AutonomyAction::SeekStatus => 0.05,
    };
    (role_base + action_base).clamp(0.0, 1.0)
}

#[inline]
fn spawn_position_in_region(
    planet: &Planet,
    region: usize,
    rng: &mut StdRng,
) -> Option<(f32, f32)> {
    let cx = region % crate::sim::cohorts::COHORT_COLS;
    let cy = (region / crate::sim::cohorts::COHORT_COLS).min(crate::sim::cohorts::COHORT_ROWS - 1);
    let x0 = (cx * crate::sim::cohorts::REGION_TILE_W) as f32;
    let y0 = (cy * crate::sim::cohorts::REGION_TILE_H) as f32;
    let w = crate::sim::cohorts::REGION_TILE_W as f32;
    let h = crate::sim::cohorts::REGION_TILE_H as f32;
    for _ in 0..32 {
        let px = rng.gen_range(x0..(x0 + w)).rem_euclid(GRID_W as f32);
        let py = rng
            .gen_range(y0..(y0 + h))
            .clamp(10.0, (GRID_H - 11) as f32);
        let idx = planet.idx_at(px, py);
        if !planet.biome[idx].is_water() && planet.biomass[idx] > 0.04 {
            return Some((px, py));
        }
    }
    // Deterministic fallback: sweep by a coarse stride so a newborn still
    // lands on a valid tile even in a very sparse region.
    let mut y = y0 as usize;
    while y < (y0 as usize + crate::sim::cohorts::REGION_TILE_H).min(GRID_H) {
        let mut x = x0 as usize;
        while x < (x0 as usize + crate::sim::cohorts::REGION_TILE_W).min(GRID_W) {
            let idx = y * GRID_W + x;
            if !planet.biome[idx].is_water() {
                return Some((x as f32 + 0.5, y as f32 + 0.5));
            }
            x += 4;
        }
        y += 4;
    }
    None
}

fn wrap_angle(a: f32) -> f32 {
    (a + std::f32::consts::PI).rem_euclid(TAU) - std::f32::consts::PI
}

/// Blend the reflex heading toward a plan heading. `trust` is the learned
/// commitment to the current goal: 0 keeps the brain, 1 follows the plan.
fn follow_heading(brain: f32, goal: f32, trust: f32) -> f32 {
    let trust = if trust.is_finite() {
        trust.clamp(0.0, 1.0)
    } else {
        0.5
    };
    wrap_angle(brain + wrap_angle(goal - brain) * trust)
}

fn plan_trust(urgency: f32, flee: f32) -> f32 {
    let mut trust = if urgency.is_finite() {
        urgency.clamp(0.0, 1.0)
    } else {
        0.55
    };
    if flee > 0.25 {
        trust *= 0.2;
    }
    trust
}

/// Travel cycle. Below a slow walk the pose eases back to the planted contact
/// instead of freezing on a lifted knee.
fn advance_gait(phase: f32, speed: f32, dt: f32) -> f32 {
    if speed >= 1.15 {
        let phase = if phase.is_finite() { phase } else { 0.0 };
        (phase + speed * dt * 1.1).rem_euclid(TAU)
    } else {
        settle_gait(phase, dt)
    }
}

fn settle_gait(phase: f32, dt: f32) -> f32 {
    let p = if phase.is_finite() {
        phase.rem_euclid(TAU)
    } else {
        0.0
    };
    let signed = if p > TAU * 0.5 { p - TAU } else { p };
    let pull = (dt * 8.0).clamp(0.0, 1.0);
    (p - signed * pull).rem_euclid(TAU)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::openended::LiveBehaviour;

    pub(super) fn flat_world(beings: usize) -> BeingsWorld {
        let planet = Planet::flat_test();
        BeingsWorld::new(0x51AD_1234, &planet, beings)
    }

    #[test]
    fn recent_speech_log_is_bounded_and_deduplicated() {
        let mut world = flat_world(3);
        world.note_speech_with_listeners(
            1,
            "Aria".into(),
            "ka".into(),
            "hungry".into(),
            1.0,
            2,
            vec!["Boro".into()],
        );
        // Same speaker immediately repeating the same form is one line.
        world.note_speech_with_listeners(
            1,
            "Aria".into(),
            "ka".into(),
            "hungry".into(),
            1.0,
            2,
            vec!["Boro".into()],
        );
        assert_eq!(world.recent_speech.len(), 1);
        assert_eq!(world.recent_speech[0].sound, "ka");
        assert_eq!(world.recent_speech[0].meaning, "hungry");

        for i in 0..(MAX_RECENT_SPEECH + 10) {
            world.note_speech(
                1,
                "Aria".into(),
                format!("s{i}"),
                "food".into(),
                2.0,
                0,
            );
        }
        assert_eq!(world.recent_speech.len(), MAX_RECENT_SPEECH);
        let expected_last = format!("s{}", MAX_RECENT_SPEECH + 9);
        assert_eq!(
            world.recent_speech.back().map(|l| l.sound.as_str()),
            Some(expected_last.as_str())
        );
    }

    /// A tiny deterministic harness around the real `BeingsWorld::step` path.
    /// Citizens are kept next to each other so the hearing and turn-taking
    /// loops run, not just the log helper.
    struct DialogueRig {
        world: BeingsWorld,
        planet: Planet,
        fauna: FaunaWorld,
        hazards: HazardsSystem,
        cohorts: CohortSystem,
        courtship: CourtshipSystem,
        tick: u64,
    }

    impl DialogueRig {
        fn new(seed: u64, beings: usize) -> Self {
            let planet = Planet::flat_test();
            let mut world = BeingsWorld::new(seed, &planet, beings);
            world.cohort_lod_enabled = false;
            world.cognition_focus = (100.0, 100.0, 1_000_000.0);
            let fauna = FaunaWorld::new(seed, &planet, 0, 0);
            Self {
                world,
                planet,
                fauna,
                hazards: HazardsSystem::new(seed),
                cohorts: CohortSystem::new(),
                courtship: CourtshipSystem::new(seed),
                tick: 0,
            }
        }

        fn step(&mut self) {
            self.tick = self.tick.saturating_add(1);
            let n = self.world.active_len();
            for i in 0..n {
                // Keep the band together and socially motivated. The brain
                // still decides whether to speak; nothing here injects a
                // sound or a listener count.
                self.world.x[i] = 100.0 + i as f32 * 1.4;
                self.world.y[i] = 100.0;
                self.world.social_need[i] = 0.80;
                self.world.affection[i] = 0.60;
                self.world.genome[i].sensor_range = 48.0;
            }
            self.world.cohort_lod_enabled = false;
            self.world.cognition_focus = (100.0, 100.0, 1_000_000.0);
            let day = self.tick as f64 * 0.25;
            let max = self.world.len().max(4);
            self.world.step(
                &mut self.planet,
                &mut self.fauna,
                &mut self.hazards,
                0.25,
                day / 365.25,
                0.4,
                max,
                &mut self.cohorts,
                &mut self.courtship,
            );
        }

        /// Give one citizen a deterministic strong connection from the bias
        /// input to the SpeakGate output. This only forces the *decision* to
        /// speak; the sound, hearing and listener count still go through the
        /// real proto-language path.
        fn force_speech(&mut self, idx: usize) {
            let brain = &mut self.world.brains[idx];
            brain.recurrent = None;
            let speak_node = brain
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, node)| node.kind == crate::sim::brain::NodeKind::Output)
                .nth(7)
                .map(|(i, _)| i as u16)
                .expect("SpeakGate output node");
            brain.connections.push(crate::sim::brain::ConnectionGene {
                from: 0,
                to: speak_node,
                weight: 4.0,
                enabled: true,
            });
            brain.rebuild_eval_order();
        }
    }

    #[test]
    fn nearby_pair_produce_dialogue_with_real_listener_and_reply() {
        let mut rig = DialogueRig::new(0x51AD_1234, 2);
        let mut exchange = None;
        for _ in 0..160 {
            rig.step();
            if let Some(line) = rig
                .world
                .recent_speech
                .iter()
                .find(|line| line.listeners > 0 && line.reply.is_some())
            {
                exchange = Some(line.clone());
                break;
            }
        }
        let line = exchange.expect("two nearby citizens never produced a grounded dialogue entry");
        assert!(
            line.listeners >= 1,
            "a line with a reply must have at least one real decoder"
        );
        assert!(
            !line.listener_names.is_empty(),
            "a real listener must also be named on the line"
        );
        assert!(line.listener_names.len() <= MAX_LISTENER_NAMES);
        let reply = line.reply.as_ref().expect("reply disappeared");
        assert_ne!(
            reply.listener_id, line.speaker_id,
            "a citizen cannot reply to itself"
        );
        assert!(!reply.sound.is_empty());

        // The bounded log must never contain two adjacent identical
        // speaker+sound rows, even while a citizen repeats one word.
        let lines: Vec<_> = rig.world.recent_speech.iter().collect();
        for pair in lines.windows(2) {
            assert!(
                !(pair[0].speaker_id == pair[1].speaker_id && pair[0].sound == pair[1].sound),
                "consecutive duplicate line survived: {} {}",
                pair[0].sound,
                pair[1].sound
            );
        }
    }

    #[test]
    fn isolated_speaker_reports_zero_listeners_in_language_log() {
        let mut rig = DialogueRig::new(0x51AD_1235, 1);
        rig.force_speech(0);
        for _ in 0..24 {
            rig.step();
            if !rig.world.recent_speech.is_empty() {
                break;
            }
        }
        assert!(
            !rig.world.recent_speech.is_empty(),
            "lone citizen never spoke, so the zero-listener claim is untested"
        );
        for line in &rig.world.recent_speech {
            assert_eq!(line.listeners, 0, "isolated speaker gained listeners");
            assert!(line.listener_names.is_empty());
            assert!(line.reply.is_none(), "isolated speaker received a reply");
        }
    }

    #[test]
    fn dialogue_log_and_reply_queue_are_bounded() {
        let mut world = flat_world(2);
        let sound = SoundSeq::from_phones(&[5, 0, 1]).expect("valid test sound");
        for i in 0..(MAX_PENDING_REPLIES as u64 + 17) {
            world.enqueue_reply(10_000 + i, 20_000 + i, sound);
        }
        assert_eq!(world.pending_replies.len(), MAX_PENDING_REPLIES);
        assert_eq!(
            world.pending_replies.front().map(|p| p.speaker_id),
            Some(10_000)
        );
        // A full queue must reject new turns instead of growing.
        assert!(!world.enqueue_reply(99_999, 88_888, sound));

        for i in 0..(MAX_RECENT_SPEECH + 25) {
            world.note_speech(
                1,
                "Aria".into(),
                format!("w{i}"),
                "food".into(),
                3.0,
                0,
            );
        }
        assert_eq!(world.recent_speech.len(), MAX_RECENT_SPEECH);
    }

    #[test]
    fn dialogue_is_deterministic_for_same_seed() {
        fn run() -> (VecDeque<SpokenLine>, Vec<PendingReply>) {
            let mut rig = DialogueRig::new(0x51AD_2234, 2);
            for _ in 0..48 {
                rig.step();
            }
            (
                rig.world.recent_speech.clone(),
                rig.world.pending_replies.iter().cloned().collect(),
            )
        }
        let a = run();
        let b = run();
        assert_eq!(a.0, b.0, "same seed produced a different dialogue log");
        assert_eq!(a.1, b.1, "same seed produced a different reply queue");
    }

    #[test]
    fn spoken_line_can_carry_a_grammar_ordered_sentence() {
        let mut world = flat_world(2);
        let sentence = SpokenSentence {
            words: vec![
                crate::sim::sentence::SentenceWord {
                    role: SemRole::Action,
                    word: 0x60,
                    sound: SoundSeq::from_phones(&[6, 0]).expect("form"),
                    gloss: "predator nearby".into(),
                },
                crate::sim::sentence::SentenceWord {
                    role: SemRole::Object,
                    word: 0x70,
                    sound: SoundSeq::from_phones(&[7, 0]).expect("form"),
                    gloss: "full belly".into(),
                },
            ],
            order: crate::sim::language::RoleOrder::default(),
            translation: "action: predator nearby \u{00b7} object: full belly".into(),
            confidence: 0.7,
        };
        let sound = sentence.sounds_text();
        world.note_speech_with_sentence(
            1,
            "Aria".into(),
            sound.clone(),
            sentence.translation.clone(),
            1.0,
            2,
            Some(sentence.clone()),
        );
        let line = world.recent_speech.back().expect("line");
        assert_eq!(line.sound, sound);
        assert_eq!(line.sentence.as_ref(), Some(&sentence));
        assert_eq!(line.sentence.as_ref().map(|s| s.roles_text()), Some("action object".into()));

        // An immediate repeat of the same sentence is still one line.
        world.note_speech_with_sentence(
            1,
            "Aria".into(),
            sound,
            sentence.translation.clone(),
            1.0,
            2,
            Some(sentence),
        );
        assert_eq!(world.recent_speech.len(), 1);
    }

    fn trace_marker(tick: u64) -> TraceEntry {
        TraceEntry {
            tick,
            day: tick as f64,
            inputs: [0.0; NUM_INPUTS],
            outputs: [0.0; NUM_OUTPUTS],
            action: (tick % NUM_OUTPUTS as u64) as u8,
            reward: 0.0,
            energy: 50.0,
            recurrent: false,
        }
    }

    #[test]
    fn lod_never_goes_fully_dormant_on_empty_focus() {
        // A camera focused on empty ground must not freeze the whole species.
        // The LOD pass parks far rows but keeps an existing core active.
        let planet = Planet::flat_test();
        let mut w = BeingsWorld::new(0x10D0_0001, &planet, 64);
        let mut cohorts = CohortSystem::new();
        let focus = (0.0, 0.0, 1.0);
        for _ in 0..8 {
            w.sync_cohort_lod(&planet, &mut cohorts, focus, 512);
        }
        assert!(
            w.active_len() >= MIN_ACTIVE_FOCUS,
            "LOD left only {} active citizens with {} alive",
            w.active_len(),
            w.ids.len()
        );
        assert!(
            w.active_len() <= w.ids.len(),
            "LOD active set exceeded the population"
        );
    }

    #[test]
    fn trace_rows_stay_parallel_across_swap_and_remove() {
        let mut w = flat_world(8);
        let n = w.ids.len();
        assert_eq!(w.traces.len(), n);
        assert_eq!(w.active_count, n);

        for i in 0..n {
            w.traces[i].push(trace_marker(i as u64));
        }

        let a = 1usize;
        let b = n - 2;
        let marker_a = w.traces[a].last().unwrap().tick;
        let id_a = w.ids[a];
        w.swap_rows(a, b);
        assert_eq!(w.traces.len(), w.ids.len());
        assert_eq!(w.ids[b], id_a);
        assert_eq!(w.traces[b].last().unwrap().tick, marker_a);
        assert_eq!(w.traces[a].last().unwrap().tick, (b as u64));

        // Removing from the middle must move the popped row's trace with the
        // rest of its state and keep the rows parallel.
        let last_marker = w.traces[n - 1].last().unwrap().tick;
        w.remove_active_being(0);
        assert_eq!(w.traces.len(), w.ids.len());
        assert_eq!(w.traces.len(), n - 1);
        assert_eq!(w.traces[0].last().unwrap().tick, last_marker);

        // Dormant removal follows the same pop contract.
        let dormant = w.ids.len() - 1;
        w.active_count = dormant;
        w.remove_dormant_being(dormant);
        assert_eq!(w.traces.len(), w.ids.len());
    }

    #[test]
    fn live_signal_codes_stay_parallel_across_swap_and_remove() {
        let mut w = flat_world(8);
        let n = w.ids.len();
        assert_eq!(w.live_signal_codes.len(), n);
        let a = 1usize;
        let b = n - 2;
        let code_a = w.live_signal_codes[a].clone();
        let id_a = w.ids[a];
        w.swap_rows(a, b);
        assert_eq!(w.live_signal_codes.len(), w.ids.len());
        assert_eq!(w.ids[b], id_a);
        assert_eq!(w.live_signal_codes[b], code_a);
        let last_code = w.live_signal_codes[n - 1].clone();
        w.remove_active_being(0);
        assert_eq!(w.live_signal_codes.len(), w.ids.len());
        assert_eq!(w.live_signal_codes[0], last_code);
        assert!(w
            .live_signal_codes
            .iter()
            .all(|code| code.is_bounded()));
    }

    #[test]
    fn trace_records_real_reward_on_last_decision() {
        let mut w = flat_world(3);
        let initial = w.traces[0].len();
        let applied_reward = 0.42f32;
        w.traces[0].push(trace_marker(w.step_count));
        w.brains[0].apply_reward(applied_reward);
        w.traces[0].set_last_reward(applied_reward);
        let entry = w.traces[0].last().unwrap();
        assert_eq!(w.traces[0].len(), initial + 1);
        assert_eq!(entry.reward, applied_reward);
        assert_eq!(entry.tick, w.step_count);
        assert!(entry.reward.is_finite());
    }

    #[test]
    fn a_stopped_citizen_eases_out_of_a_mid_stride() {
        let mid = TAU * 0.3;
        let settled = settle_gait(mid, 0.45);
        assert!(settled < mid);
        assert!(settle_gait(0.02, 0.45) < 0.02);
        let walked = advance_gait(0.0, 4.0, 0.2);
        assert!(walked > 0.5);
        let brain = 0.0;
        let goal = std::f32::consts::FRAC_PI_2;
        let mixed = follow_heading(brain, goal, 0.5);
        assert!(mixed > 0.6 && mixed < 1.0);
        assert!((follow_heading(brain, goal, 1.0) - goal).abs() < 1e-4);
        assert!(plan_trust(0.8, 0.9) < plan_trust(0.8, 0.0));
    }

    #[test]
    fn partner_child_links_drive_grief_and_inheritance() {
        let mut w = flat_world(3);
        let ids: Vec<u64> = w.ids.clone();
        for i in 0..3 {
            w.age_days[i] = 20.0;
            w.morale[i] = 0.90;
        }
        w.wealth[0] = 90.0;
        w.education_level[0] = 0.80;
        w.home_id[0] = Some(42);

        assert!(w.family.set_partner(ids[0], ids[1], 10.0));
        w.family
            .record_birth(ids[2], ids[0], Some(ids[1]), 7, 2);
        assert_eq!(w.family.partner_of(ids[0]), Some(ids[1]));
        assert_eq!(w.family.parents_of(ids[2]), &[ids[0], ids[1]]);
        assert_eq!(w.preferred_family_home(1), Some(42));

        w.process_kin_death(0, 5.0);
        assert!(
            w.morale[1] < 0.90,
            "partner must grieve a real death"
        );
        assert!(
            w.morale[2] < 0.90,
            "child must grieve a real death"
        );
        assert!(
            w.wealth[2] > 0.0,
            "child must inherit part of the estate"
        );
        assert!(
            w.education_level[2] > 0.0,
            "child must inherit part of the parent's skill"
        );
        let rel = w.family_relations(2);
        assert!(rel.iter().any(|r| r.id == ids[0] && r.kind == "Parent"));
        assert!(rel.iter().any(|r| r.id == ids[1] && r.kind == "Parent"));

        w.family.remove(ids[0]);
        assert!(!w.family.partner_alive(ids[1]));
        assert_eq!(w.family.live_partner(ids[1]), None);
    }

    #[test]
    fn mutual_bonds_form_real_partnerships() {
        let mut w = flat_world(4);
        let ids: Vec<u64> = w.ids.clone();
        for i in 0..4 {
            w.age_days[i] = 20.0;
            w.x[i] = 100.0 + i as f32;
            w.y[i] = 100.0;
        }
        w.autonomy
            .remember_person(0, ids[1], w.x[1], w.y[1], 0.90, 365.0);
        w.autonomy
            .remember_person(1, ids[0], w.x[0], w.y[0], 0.80, 365.0);
        let idx_of = w.id_index_map();
        w.update_partnerships(1.0, 365.0, &idx_of);
        assert_eq!(w.family.partner_of(ids[0]), Some(ids[1]));
        assert_eq!(w.family.partner_of(ids[1]), Some(ids[0]));

        // One-sided affection is not a partnership.
        assert_eq!(w.family.partner_of(ids[2]), None);
    }

    #[test]
    fn lod_row_swaps_keep_kinship_by_id() {
        let mut w = flat_world(4);
        let ids: Vec<u64> = w.ids.clone();
        assert!(w.family.set_partner(ids[0], ids[1], 1.0));
        w.family
            .record_birth(ids[2], ids[0], Some(ids[1]), 3, 2);
        // Park the first row and repartition the row order.
        w.cohort_region[0] = 5;
        w.ensure_lod_layout();
        assert_eq!(w.family.partner_of(ids[0]), Some(ids[1]));
        assert_eq!(w.family.children_of(ids[0]), &[ids[2]]);
        assert_eq!(w.family.parents_of(ids[2]), &[ids[0], ids[1]]);
    }

    pub(super) fn couple_world() -> (BeingsWorld, Vec<u64>) {
        let mut w = flat_world(3);
        let ids: Vec<u64> = w.ids.clone();
        let pers = w.personality.clone();
        let cult = w.culture.clone();
        w.autonomy.ensure_synced(&ids, &pers, &cult, 0x51AD);
        for i in 0..3 {
            w.age_days[i] = 30.0;
            w.x[i] = 100.0 + i as f32;
            w.y[i] = 100.0;
            w.energy[i] = w.max_energy[i];
            w.health[i] = 1.0;
            w.food_inv[i] = 8.0;
            w.morale[i] = 0.90;
            w.shock[i] = 0.0;
            w.home_id[i] = Some(1);
        }
        // A real, mutual partnership with real remembered bonds.
        assert!(w.family.set_partner(ids[0], ids[1], 100.0));
        w.autonomy.remember_person(0, ids[1], w.x[1], w.y[1], 0.90, 100.0);
        w.autonomy.remember_person(1, ids[0], w.x[0], w.y[0], 0.90, 100.0);
        if let Some(m) = w.autonomy.mind_mut(0) {
            m.goals[crate::sim::autonomy::Goal::Family.index()] = 2.0;
            m.needs.belonging = 0.90;
        }
        (w, ids)
    }

    #[test]
    fn conception_needs_a_real_partner_resources_home_and_culture() {
        let (mut w, ids) = couple_world();
        let day = 365.0;
        let desire = w
            .autonomy
            .family_desire_with_partner(0, 1.0, 1.0, 0.9, 0)
            .unwrap()
            + w.autonomy.pronatalism(0, w.culture[0]).unwrap();
        assert!(desire > 0.22, "couple should want a family (desire {desire})");
        assert_eq!(
            w.conception_candidate(0, day, 10_000, 0, desire),
            Some(ids[1])
        );

        // No partner and no bond: the same healthy adult cannot conceive.
        let mut solo = flat_world(3);
        let sids: Vec<u64> = solo.ids.clone();
        let spers = solo.personality.clone();
        let scult = solo.culture.clone();
        solo.autonomy.ensure_synced(&sids, &spers, &scult, 0x51AD);
        for i in 0..3 {
            solo.age_days[i] = 30.0;
            solo.x[i] = 100.0 + i as f32;
            solo.y[i] = 100.0;
            solo.energy[i] = solo.max_energy[i];
            solo.health[i] = 1.0;
            solo.food_inv[i] = 8.0;
            solo.morale[i] = 0.90;
            solo.shock[i] = 0.0;
            solo.home_id[i] = Some(1);
        }
        assert_eq!(solo.conception_candidate(0, day, 10_000, 0, desire), None);

        // Starving or homeless couples do not conceive.
        w.energy[0] = w.max_energy[0] * 0.30;
        assert_eq!(w.conception_candidate(0, day, 10_000, 0, desire), None);
        w.energy[0] = w.max_energy[0];
        w.food_inv[0] = 0.5;
        assert_eq!(w.conception_candidate(0, day, 10_000, 0, desire), None);
        w.food_inv[0] = 8.0;
        w.home_id[0] = None;
        assert_eq!(w.conception_candidate(0, day, 10_000, 0, desire), None);
        w.home_id[0] = Some(1);

        // Population pressure stops conception even for a willing couple.
        assert_eq!(w.conception_candidate(0, day, 3, 0, desire), None);
    }

    #[test]
    fn culture_and_family_goal_change_whether_a_birth_is_possible() {
        let (mut w, _ids) = couple_world();
        let day = 365.0;
        if let Some(m) = w.autonomy.mind_mut(0) {
            m.goals[crate::sim::autonomy::Goal::Family.index()] = 0.35;
        }
        let low = w
            .autonomy
            .family_desire_with_partner(0, 1.0, 1.0, 0.9, 0)
            .unwrap()
            + w.autonomy.pronatalism(0, w.culture[0]).unwrap();
        if let Some(m) = w.autonomy.mind_mut(0) {
            m.goals[crate::sim::autonomy::Goal::Family.index()] = 2.0;
        }
        let high = w
            .autonomy
            .family_desire_with_partner(0, 1.0, 1.0, 0.9, 0)
            .unwrap()
            + w.autonomy.pronatalism(0, w.culture[0]).unwrap();
        assert!(high > low, "Family/culture raises desire ({low} -> {high})");
        // The same couple is refused when the learned/cultural desire is low
        // and accepted when it is high; no fixed timer decides this.
        assert!(w.conception_candidate(0, day, 10_000, 0, 0.02).is_none());
        assert!(w.conception_candidate(0, day, 10_000, 0, high).is_some());
    }

    #[test]
    fn birth_waits_for_gestation_and_is_blocked_by_starvation_then_cooldown() {
        use crate::sim::family::HUMAN_GESTATION_DAYS;
        let (mut w, ids) = couple_world();
        let conceived = 365.0;
        assert!(w.pregnancies.conceive(
            ids[0],
            Some(ids[1]),
            conceived,
            w.x[0],
            w.y[0],
            w.home_id[0],
            w.tribe_id[0],
        ));
        let due = conceived + HUMAN_GESTATION_DAYS as f64;
        assert!(w.take_due_birth(0, conceived + 0.1).is_none());
        assert!(w.take_due_birth(0, due - 0.1).is_none());

        // Starving at the due date delays the birth; it does not fabricate one.
        w.energy[0] = w.max_energy[0] * 0.10;
        assert!(w.take_due_birth(0, due).is_none());
        assert!(w.pregnancies.pregnancy_of(ids[0]).is_some());

        // Recovery lets the real gestation complete.
        w.energy[0] = w.max_energy[0];
        let born = w.take_due_birth(0, due).expect("due birth after recovery");
        assert_eq!(born.parent_b, Some(ids[1]));
        assert!(w.pregnancies.pregnancy_of(ids[0]).is_none());

        // The couple's spacing interval is enforced.
        assert!(!w.pregnancies.can_conceive(ids[0], Some(ids[1]), due));
        assert!(w
            .pregnancies
            .can_conceive(ids[0], Some(ids[1]), due + crate::sim::family::BIRTH_COOLDOWN_DAYS as f64));
    }

    #[test]
    fn single_parent_births_are_opt_in_and_rare() {
        let (mut w, ids) = couple_world();
        let day = 365.0;
        // Remove the partner edge: the default policy forbids a solo birth.
        w.family = crate::sim::family::FamilyRegistry::new();
        for id in &ids {
            w.family.register(*id, 1, 1);
        }
        // Forget the old bond too, so no mutual partner is available.
        w.autonomy = AutonomySystem::new();
        let pers = w.personality.clone();
        let cult = w.culture.clone();
        w.autonomy.ensure_synced(&ids, &pers, &cult, 1);
        let high = 0.95;
        assert!(!w.single_parent_candidate(0, day, high));
        w.allow_single_parent_births = true;
        assert!(
            w.single_parent_candidate(0, day, high),
            "explicit extreme conditions allow the rare exception"
        );
        assert!(
            !w.single_parent_candidate(0, day, 0.30),
            "ordinary desire never produces a single-parent birth"
        );
    }

    #[test]
    fn school_attendance_raises_literacy_and_skill_without_free_tech() {
        let mut w = flat_world(2);
        w.age_days[0] = 30.0 * 365.25;
        w.age_days[1] = 10.0 * 365.25;
        w.education_level[0] = 0.90;
        w.education_level[1] = 0.05;
        w.role[0] = CitizenRole::Scholar;
        w.live_culture.note_discovery(0, Discovery::Fire, 85.0);
        w.live_culture.refresh_available();
        w.school_building_id[1] = Some(7);
        w.school_teacher_id[1] = Some(w.ids[0]);
        w.school_teacher_quality[1] = 0.85;
        // The archive may contain institutional nodes; the classroom must not
        // copy them as free technology.
        w.school_archive_mask[1] = u16::MAX;
        let before_edu = w.education_level[1];
        let curriculum = crate::sim::schools::Curriculum::for_school(12, true, true, 0.85, 0.5);
        let before_tech = w.discoveries[1] & !(Discovery::Fire as u16);
        for _ in 0..600 {
            w.school_attendance_step(1, 0.5, curriculum, 0.85, 12);
        }
        assert!(w.education_level[1] > before_edu + 0.20, "real literacy gain");
        assert!(
            w.live_culture
                .level(1, crate::sim::live_culture::trait_index(Discovery::Fire).unwrap())
                > 0.0,
            "a real teacher must transfer real skill"
        );
        assert!(w.discoveries[1] & Discovery::Fire as u16 != 0);
        assert_eq!(
            w.discoveries[1] & !(Discovery::Fire as u16),
            before_tech & !(Discovery::Fire as u16),
            "no institutional technology bit may be granted by school"
        );
        assert!(w.school_graduated[1], "attendance eventually graduates");
        assert!(w.schools.total_graduates >= 1);
    }

    #[test]
    fn better_teacher_produces_more_literacy_and_skill() {
        let run = |quality: f32| {
            let mut w = flat_world(2);
            w.age_days[0] = 30.0 * 365.25;
            w.age_days[1] = 10.0 * 365.25;
            w.education_level[0] = quality;
            w.education_level[1] = 0.05;
            w.role[0] = CitizenRole::Scholar;
            w.live_culture.note_discovery(0, Discovery::Fire, 40.0 + quality * 50.0);
            w.live_culture.refresh_available();
            w.school_building_id[1] = Some(7);
            w.school_teacher_id[1] = Some(w.ids[0]);
            w.school_teacher_quality[1] = quality;
            let curriculum = crate::sim::schools::Curriculum::balanced();
            for _ in 0..400 {
                w.school_attendance_step(1, 0.5, curriculum, quality, 0);
            }
            (
                w.education_level[1],
                w.live_culture
                    .level(1, crate::sim::live_culture::trait_index(Discovery::Fire).unwrap()),
            )
        };
        let poor = run(0.20);
        let good = run(0.90);
        assert!(
            good.0 > poor.0,
            "teacher quality must change literacy: {good:?} vs {poor:?}"
        );
        assert!(
            good.1 > poor.1,
            "teacher quality must change transferred skill: {good:?} vs {poor:?}"
        );
    }

    #[test]
    fn absence_becomes_a_real_dropout_and_is_counted() {
        let mut w = flat_world(1);
        w.age_days[0] = 12.0 * 365.25;
        w.school_building_id[0] = Some(9);
        w.has_school_target[0] = true;
        let mut school = crate::sim::schools::SchoolRecord::new(9, 3, 10.0, 10.0);
        school.capacity = 8;
        school.enrolled = 1;
        w.schools.replace_tribe(3, vec![school], 0.1);
        let mut dropped = false;
        for _ in 0..40 {
            dropped |= w.school_mark_absent(0, 1.0);
        }
        assert!(dropped);
        assert!(w.school_dropped_out[0]);
        assert!(!w.has_school_target[0]);
        assert_eq!(w.schools.total_dropouts, 1);
        assert_eq!(
            w.schools.record(9).unwrap().dropouts,
            1,
            "the physical school reports its dropout"
        );
    }

    #[test]
    fn school_attendance_is_deterministic() {
        let run = || {
            let mut w = flat_world(2);
            w.age_days[0] = 30.0 * 365.25;
            w.age_days[1] = 9.0 * 365.25;
            w.education_level[0] = 0.70;
            w.role[0] = CitizenRole::Scholar;
            w.live_culture.note_discovery(0, Discovery::Agriculture, 70.0);
            w.live_culture.refresh_available();
            w.school_building_id[1] = Some(4);
            w.school_teacher_id[1] = Some(w.ids[0]);
            w.school_teacher_quality[1] = 0.65;
            let curriculum =
                crate::sim::schools::Curriculum::for_school(6, true, false, 0.65, 0.4);
            for _ in 0..200 {
                w.school_attendance_step(1, 0.5, curriculum, 0.65, 6);
            }
            (w.education_level[1], w.school_curriculum[1])
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn live_culture_teaching_and_tool_wear_are_wired_into_citizens() {
        let mut w = flat_world(3);
        // Put a real teacher and learner next to each other, with a real
        // parent/child edge instead of a lab pair.
        let ids: Vec<u64> = w.ids.clone();
        w.family.record_birth(ids[1], ids[0], None, 1, 2);
        w.x[0] = 100.0;
        w.y[0] = 100.0;
        w.x[1] = 101.0;
        w.y[1] = 100.0;
        w.education_level[0] = 0.80;
        w.education_level[1] = 0.10;
        w.live_culture.note_discovery(0, Discovery::Fire, 85.0);
        w.live_culture.refresh_available();

        let lesson = w
            .live_culture_teach_between(0, 1)
            .expect("parent teaches a real recipe");
        assert!(lesson.after > 0.0);
        assert!(lesson.fidelity > 0.5);
        assert!(w.discoveries[1] & Discovery::Fire as u16 != 0);
        assert!(w.snapshot_by_id(ids[1]).unwrap().culture_best > 0.0);

        // A crafted tool is a physical object with durability, not a free
        // bonus flag. A successful real task wears it and teaches tool skill.
        w.craft_tool(0);
        assert!(w.has_working_tool(0));
        let before = w.live_tools.durability_at(0);
        let attempt = w.live_tool_attempt(0, 0.40, 0.0);
        assert!(attempt.success && attempt.used_tool);
        assert!(w.live_tools.durability_at(0) < before);
        assert!(w.snapshot_by_id(ids[0]).unwrap().tool_durability < before);

        // Repair is a real action that consumes carried material.
        w.carried_mats[0] = 2.0;
        let worn = w.live_tools.durability_at(0);
        let repair = w.live_tool_repair(0, 0.0).expect("repair path is live");
        assert!(repair.success);
        assert!(w.live_tools.durability_at(0) > worn);
        assert!((w.carried_mats[0] - 1.0).abs() < 1e-5);

        // Break it through real use, then prove it stops helping.
        for _ in 0..300 {
            w.live_tool_attempt(0, 0.40, 0.99);
        }
        assert_eq!(w.live_tools.durability_at(0), 0.0);
        assert!(!w.has_working_tool(0));
        let broken = w.live_tool_attempt(0, 0.40, 0.0);
        assert!(!broken.used_tool);
    }
}

#[cfg(test)]
mod personal_space_tests {
    use super::*;
    use crate::sim::openended::LiveBehaviour;
    use crate::sim::beings::tests::{couple_world, flat_world};

    fn separate(stack: bool) -> (Vec<f32>, Vec<f32>) {
        let n = 48usize;
        let mut xs: Vec<f32> = (0..n)
            .map(|i| if stack { 100.0 } else { 100.0 + i as f32 * 0.01 })
            .collect();
        let mut ys = vec![100.0; n];
        let ids: Vec<u64> = (0..n as u64).map(|i| 7_000 + i * 17).collect();
        let active = vec![true; n];
        for _ in 0..60 {
            resolve_personal_space(&mut xs, &mut ys, &ids, &active, |_, _| false);
        }
        (xs, ys)
    }

    fn min_distance(xs: &[f32], ys: &[f32]) -> f32 {
        let mut min = f32::INFINITY;
        for i in 0..xs.len() {
            for j in (i + 1)..xs.len() {
                let dx = SpatialGrid::wrapped_dx(xs[i], xs[j]);
                let dy = ys[j] - ys[i];
                min = min.min(dx * dx + dy * dy);
            }
        }
        min.sqrt()
    }

    #[test]
    fn exactly_stacked_citizens_gain_real_personal_space() {
        let (xs, ys) = separate(true);
        let min = min_distance(&xs, &ys);
        assert!(
            min > CITIZEN_PERSONAL_SPACE * 0.65,
            "citizens still overlap: min distance {min} (want > {})",
            CITIZEN_PERSONAL_SPACE * 0.65
        );
        // Nobody was left exactly on the original point forever.
        assert!(xs.iter().zip(&ys).any(|(&x, &y)| x != 100.0 || y != 100.0));
    }

    #[test]
    fn separation_is_deterministic_and_respects_blocked_tiles() {
        let a = separate(true);
        let b = separate(true);
        assert_eq!(a.0, b.0, "x resolution must be deterministic");
        assert_eq!(a.1, b.1, "y resolution must be deterministic");

        let mut xs = vec![50.0; 8];
        let mut ys = vec![50.0; 8];
        let ids: Vec<u64> = (0..8u64).collect();
        let active = vec![true; 8];
        for _ in 0..30 {
            resolve_personal_space(&mut xs, &mut ys, &ids, &active, |x, y| {
                (x - 50.0).abs() < 0.05 && (y - 50.0).abs() < 0.05
            });
        }
        for i in 0..8 {
            assert!(
                (xs[i] - 50.0).abs() >= 0.05 || (ys[i] - 50.0).abs() >= 0.05,
                "blocked centre was entered at {i}: ({}, {})",
                xs[i],
                ys[i]
            );
        }
    }

    #[test]
    fn live_openended_samples_real_behaviour_within_bounds() {
        let mut w = flat_world(8);
        w.x[0] = 100.0;
        w.y[0] = 100.0;
        w.food_eaten[0] = 1.0;
        w.discoveries[0] = 0b101;
        w.health[0] = 1.0;
        w.food_inv[0] = 8.0;
        w.offspring_count[0] = 2;
        w.sample_openended(10.0);
        w.x[0] = 112.0;
        w.y[0] = 100.0;
        w.food_eaten[0] = 5.0;
        w.sample_openended(10.5);

        let m = w.openended_report();
        assert!(m.samples >= 2, "real citizens must be sampled");
        assert!(m.profiles >= 1);
        assert!(m.archive_size > 0);
        assert!(m.archive_size <= m.archive_capacity);
        assert!(m.filled > 0);
        assert!(m.filled <= m.capacity);
        assert!(m.coverage > 0.0 && m.coverage <= 1.0);
        assert!(m.qd_score >= 0.0);
        assert!(m.novelty_mean.is_finite());
        assert!(m.frontier <= m.capacity);
        assert!(m.lineages >= 1);
    }

    #[test]
    fn underfilled_lineage_is_preferred_without_bypassing_mate_gates() {
        let mut w = flat_world(3);
        let ids = w.ids.clone();
        for i in 0..3 {
            w.age_days[i] = 30.0;
            w.x[i] = 100.0 + i as f32;
            w.y[i] = 100.0;
            w.health[i] = 1.0;
            w.food_inv[i] = 8.0;
            w.energy[i] = w.max_energy[i];
            w.morale[i] = 0.9;
        }
        w.genome[1].lineage_id = 11;
        w.genome[2].lineage_id = 22;
        let target = w.openended.current_target().expect("empty frontier");
        w.openended
            .observe_behaviour(ids[1], 11, target, 0.8, 365.0);
        w.openended.observe_behaviour(
            ids[2],
            22,
            LiveBehaviour::new(
                1.0 - target.movement,
                1.0 - target.forage,
                1.0 - target.social,
                1.0 - target.tech,
            ),
            0.8,
            365.0,
        );
        for (a, b) in [(0, 1), (0, 2), (1, 0), (2, 0)] {
            w.autonomy
                .remember_person(a, ids[b], w.x[b], w.y[b], 0.60, 365.0);
        }
        assert_eq!(
            w.co_parent_for(0),
            Some(ids[1]),
            "the underfilled lineage should win an otherwise equal mate choice"
        );

        // Novelty cannot create a partner where no real bond exists.
        let mut solo = flat_world(2);
        solo.openended.observe_behaviour(
            solo.ids[1],
            1,
            LiveBehaviour::new(1.0, 1.0, 1.0, 1.0),
            1.0,
            365.0,
        );
        assert_eq!(solo.co_parent_for(0), None);
    }

    #[test]
    fn novelty_pressure_does_not_override_conception_conditions_or_caps() {
        let (mut w, ids) = couple_world();
        let day = 365.0;
        w.openended.observe_behaviour(
            ids[0],
            w.genome[0].lineage_id,
            LiveBehaviour::new(1.0, 1.0, 1.0, 1.0),
            1.0,
            day,
        );
        w.openended.observe_behaviour(
            ids[1],
            w.genome[1].lineage_id,
            LiveBehaviour::new(0.0, 0.0, 0.0, 0.0),
            1.0,
            day,
        );
        let desire = w
            .autonomy
            .family_desire_with_partner(0, 1.0, 1.0, 0.9, 0)
            .unwrap()
            + w.autonomy.pronatalism(0, w.culture[0]).unwrap();
        assert!(w.conception_candidate(0, day, 10_000, 0, desire).is_some());

        // A starving parent still cannot conceive, however novel its lineage.
        w.energy[0] = w.max_energy[0] * 0.25;
        assert!(w.conception_candidate(0, day, 10_000, 0, desire).is_none());
        w.energy[0] = w.max_energy[0];

        // Population pressure still wins, so novelty cannot explode the world.
        assert!(w.conception_candidate(0, day, 3, 0, desire).is_none());
    }

    fn social_intent(target: (f32, f32)) -> AutonomyIntent {
        AutonomyIntent {
            goal: Goal::Family,
            action: AutonomyAction::Socialize,
            target: Some(target),
            urgency: 0.7,
            aspiration: crate::sim::autonomy::Aspiration::Steward,
        }
    }

    fn social_test_world(count: usize) -> BeingsWorld {
        let mut w = flat_world(count);
        for i in 0..w.ids.len() {
            w.tribe_id[i] = Some(1);
            w.age_days[i] = 30.0 * 365.25;
            w.social_need[i] = ((i as f32 + 1.0) / count as f32).clamp(0.0, 1.0);
            // Three home clusters around the hearth.
            w.home_id[i] = Some(i as u32 + 1);
            w.home_x[i] = 100.0 + (i % 4) as f32 * 10.0;
            w.home_y[i] = 100.0 + (i / 4) as f32 * 2.0;
            w.x[i] = w.home_x[i];
            w.y[i] = w.home_y[i];
            if i % 2 == 0 {
                w.work_id[i] = Some(900 + i as u32);
                w.work_x[i] = 160.0;
                w.work_y[i] = 100.0;
                w.has_work_target[i] = true;
            }
        }
        w
    }

    #[test]
    fn routine_social_gathering_is_capped_deterministic_and_spread() {
        let mut w = social_test_world(40);
        let base: Vec<AutonomyIntent> = (0..w.ids.len())
            .map(|_| social_intent((115.0, 100.0)))
            .collect();

        let mut first = base.clone();
        w.shape_social_life(&mut first, 12.0, 0.50);
        let social: Vec<usize> = (0..first.len())
            .filter(|&i| first[i].action == AutonomyAction::Socialize)
            .collect();
        assert!(
            social.len() <= SOCIAL_GATHERING_CAP,
            "{} citizens tried to gather at once",
            social.len()
        );
        assert_eq!(social.len(), SOCIAL_GATHERING_CAP);

        // The selected citizens have distinct, explicit social targets.
        for (a, &i) in social.iter().enumerate() {
            let (xi, yi) = first[i].target.expect("attendee needs a slot");
            for &j in &social[a + 1..] {
                let (xj, yj) = first[j].target.expect("attendee needs a slot");
                let d2 = social_distance2(xi, yi, xj, yj);
                assert!(d2 > 0.30 * 0.30, "two attendees share one social slot");
            }
        }

        // Venues are spread across the hearth, the workplace/market and homes
        // rather than all being the same point.
        let xs: Vec<f32> = social
            .iter()
            .map(|&i| first[i].target.unwrap().0)
            .collect();
        let min_x = xs.iter().copied().fold(f32::INFINITY, f32::min);
        let max_x = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_x - min_x > 15.0,
            "all social venues collapsed onto one hearth point"
        );

        // Re-running the same tick must produce exactly the same choices.
        let mut second = base;
        w.shape_social_life(&mut second, 12.0, 0.50);
        assert_eq!(
            first.iter().map(|i| (i.action, i.target)).collect::<Vec<_>>(),
            second
                .iter()
                .map(|i| (i.action, i.target))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn routine_social_slots_form_a_loose_cluster_not_a_ring() {
        let venue = (120.0, 120.0);
        let mut radii = Vec::new();
        let mut angles = Vec::new();
        for rank in 0..10 {
            let (x, y) = social_slot_target(venue, 77, 9, 0xABCD_EF01, rank);
            let dx = x - venue.0;
            let dy = y - venue.1;
            let r = (dx * dx + dy * dy).sqrt();
            assert!(
                (SOCIAL_SLOT_MIN_RADIUS - 0.01..=SOCIAL_SLOT_MAX_RADIUS + 0.01).contains(&r),
                "slot radius {r} escaped the loose-cluster band"
            );
            radii.push(r);
            angles.push(dy.atan2(dx).rem_euclid(TAU));
        }
        let min_r = radii.iter().copied().fold(f32::INFINITY, f32::min);
        let max_r = radii.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_r - min_r > 0.6,
            "all social slots sit on one circle ({min_r}..{max_r})"
        );
        angles.sort_by(f32::total_cmp);
        let mut gaps: Vec<f32> = angles.windows(2).map(|w| w[1] - w[0]).collect();
        gaps.push(TAU - angles[angles.len() - 1] + angles[0]);
        let min_gap = gaps.iter().copied().fold(f32::INFINITY, f32::min);
        let max_gap = gaps.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_gap - min_gap > 0.20,
            "social slots are evenly spaced like a geometric ring"
        );
    }

    #[test]
    fn routine_children_gather_in_small_groups_near_school_or_home() {
        let mut w = flat_world(20);
        for i in 0..w.ids.len() {
            w.tribe_id[i] = Some(3);
            w.age_days[i] = 8.0 * 365.25;
            w.social_need[i] = 0.9;
            w.has_school_target[i] = true;
            w.school_building_id[i] = Some(7);
            w.school_x[i] = 200.0;
            w.school_y[i] = 100.0;
            w.home_id[i] = Some(i as u32 + 1);
            w.home_x[i] = 180.0 + i as f32;
            w.home_y[i] = 120.0;
        }
        let mut intents: Vec<AutonomyIntent> = (0..w.ids.len())
            .map(|_| social_intent((200.0, 100.0)))
            .collect();
        w.shape_social_life(&mut intents, 4.0, 0.50);
        let social: Vec<usize> = (0..intents.len())
            .filter(|&i| intents[i].action == AutonomyAction::Socialize)
            .collect();
        assert!(social.len() <= CHILD_SOCIAL_GATHERING_CAP);
        for &i in &social {
            let (x, y) = intents[i].target.expect("child social slot");
            let d = social_distance2(x, y, 200.0, 100.0).sqrt();
            assert!(d < 4.2, "child wandered away from school/home: {d}");
        }
    }

    #[test]
    fn routine_lone_citizen_keeps_its_social_plan() {
        let mut w = flat_world(1);
        w.tribe_id[0] = Some(1);
        w.age_days[0] = 30.0 * 365.25;
        let mut intents = vec![social_intent((42.0, 42.0))];
        w.shape_social_life(&mut intents, 2.0, 0.50);
        assert_eq!(intents[0].action, AutonomyAction::Socialize);
        assert_eq!(intents[0].target, Some((42.0, 42.0)));
    }

    #[test]
    fn routine_workers_are_at_work_during_the_work_window() {
        let planet = Planet::flat_test();
        let hazards = HazardsSystem::new(0x51AD_2222);
        let mut w = BeingsWorld::new(0x51AD_2222, &planet, 24);
        for i in 0..w.ids.len() {
            w.tribe_id[i] = Some(5);
            w.age_days[i] = 30.0 * 365.25;
            w.home_id[i] = Some(i as u32 + 1);
            w.home_x[i] = 110.0;
            w.home_y[i] = 110.0;
            w.work_id[i] = Some(77);
            w.work_x[i] = 160.0;
            w.work_y[i] = 100.0;
            w.has_work_target[i] = true;
            w.social_need[i] = 1.0;
            w.energy[i] = w.max_energy[i];
            w.x[i] = 110.0;
            w.y[i] = 110.0;
        }
        let kin = vec![KinProximity::default(); w.ids.len()];
        let intents = w.compute_autonomy_intents(&planet, &hazards, 0.10, 0.1, 30.0, &kin);
        assert_eq!(intents.len(), w.ids.len());
        for (i, intent) in intents.iter().enumerate() {
            assert_eq!(
                intent.action,
                AutonomyAction::Work,
                "worker {i} skipped the shift for {:?}",
                intent.action
            );
            assert_eq!(intent.target, Some((160.0, 100.0)));
        }
    }
}
