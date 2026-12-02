//! Long-horizon autonomy for individual beings.
//!
//! This module deliberately sits above the reflex brain. The neural network
//! still steers moment-to-moment movement, speech and foraging, but every
//! being also has a small, bounded mind of its own:
//!
//! * a hierarchy of learned goals (`Survive -> Learn -> Family -> Wealth ->
//!   Status -> Explore`), scored from needs, personality, relationships and
//!   remembered outcomes;
//! * a tiny plan (at most [`MAX_PLAN_STEPS`]) that can pre-empt lower goals
//!   when survival is threatened;
//! * decodable memory of places, people and events, all with hard caps and
//!   simulated-day decay so a fast-forwarded world cannot leak memory;
//! * ambition and an aspiration (scientist, explorer, leader, revolutionary)
//!   that emerge from conditions and can be transmitted culturally.
//!
//! The public surface is intentionally small: [`AutonomySystem`] owns one
//! [`BeingMind`] per being and is embedded in `BeingsWorld`.

use crate::sim::beings::Personality;
use crate::sim::civilization::{CitizenRole, CultureStyle};
use rayon::prelude::*;
use std::f32::consts::TAU;

pub const GOAL_COUNT: usize = 6;
pub const ROLE_COUNT: usize = 4;
/// A mind can only hold a handful of future intentions. This keeps planning
/// O(1) per being and makes the autonomy layer safe at maximum simulation
/// speed.
pub const MAX_PLAN_STEPS: usize = 6;
pub const MAX_PLACES: usize = 10;
pub const MAX_PEOPLE: usize = 8;
pub const MAX_EVENTS: usize = 12;
const GOAL_MIN: f32 = 0.35;
const GOAL_MAX: f32 = 2.60;
const EVENT_FLOOR: f32 = 0.015;
const PLACE_FLOOR: f32 = 0.04;
/// A planned goal is only abandoned when another goal clearly beats it. This
/// is a real switching cost: without it, near-equal scores would flicker every
/// tick and no intention could ever be committed to.
const SWITCH_MARGIN: f32 = 0.10;

/// The simulation packs local solar time into `day_phase`, where `0.0` is the
/// middle of the day and `0.5` is midnight (see the renderer's night factor).
/// Adults with a real workplace keep a daytime shift: late morning through
/// early afternoon. Outside this window they are free for family, study,
/// errands and rest.
pub const WORK_START_PHASE: f32 = 0.78;
pub const WORK_END_PHASE: f32 = 0.22;

/// Whether the settlement's ordinary work shift is open at `day_phase`.
/// Deterministic and bounded; no clock or RNG is consulted.
pub fn work_window_open(day_phase: f32) -> bool {
    if !day_phase.is_finite() {
        return false;
    }
    let p = day_phase.rem_euclid(1.0);
    p >= WORK_START_PHASE || p <= WORK_END_PHASE
}

/// Fraction of a simulated day left before the current work shift ends.
/// Zero when the shift is already closed. Used to make a work plan expire at
/// dusk instead of holding a citizen at the workshop all night.
pub fn work_window_remaining(day_phase: f32) -> f32 {
    if !day_phase.is_finite() {
        return 0.0;
    }
    let p = day_phase.rem_euclid(1.0);
    if p <= WORK_END_PHASE {
        (WORK_END_PHASE - p).max(0.0)
    } else if p >= WORK_START_PHASE {
        ((1.0 - p) + WORK_END_PHASE).max(0.0)
    } else {
        0.0
    }
}

/// The learned goal hierarchy. The order is also the default tie-break order:
/// survival first, exploration last.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(usize)]
pub enum Goal {
    Survive = 0,
    Learn = 1,
    Family = 2,
    Wealth = 3,
    Status = 4,
    Explore = 5,
}

impl Goal {
    pub const ALL: [Goal; GOAL_COUNT] = [
        Goal::Survive,
        Goal::Learn,
        Goal::Family,
        Goal::Wealth,
        Goal::Status,
        Goal::Explore,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Goal::Survive => "Survive",
            Goal::Learn => "Learn",
            Goal::Family => "Family",
            Goal::Wealth => "Wealth",
            Goal::Status => "Status",
            Goal::Explore => "Explore",
        }
    }
}

/// A long-run identity that emerges when conditions and learned goals agree.
/// It is not assigned by a script; it is re-evaluated whenever the being
/// replans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aspiration {
    Steward,
    Scientist,
    Explorer,
    Leader,
    Revolutionary,
}

impl Aspiration {
    pub fn name(self) -> &'static str {
        match self {
            Aspiration::Steward => "Steward",
            Aspiration::Scientist => "Scientist",
            Aspiration::Explorer => "Explorer",
            Aspiration::Leader => "Leader",
            Aspiration::Revolutionary => "Revolutionary",
        }
    }
}

/// What the autonomy layer wants the body to do this tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Rest,
    Study,
    Work,
    Forage,
    Build,
    Socialize,
    Explore,
    SeekStatus,
}

/// Learned occupation preference. The civilization layer may still need a
/// citizen to fill a real vacancy, but it never cycles roles by index: the
/// being's own practiced skills and goals score each role.
pub fn role_index(role: CitizenRole) -> usize {
    match role {
        CitizenRole::Forager => 0,
        CitizenRole::Builder => 1,
        CitizenRole::Scholar => 2,
        CitizenRole::Healer => 3,
    }
}

pub const ALL_ROLES: [CitizenRole; ROLE_COUNT] = [
    CitizenRole::Forager,
    CitizenRole::Builder,
    CitizenRole::Scholar,
    CitizenRole::Healer,
];

impl Action {
    pub fn name(self) -> &'static str {
        match self {
            Action::Rest => "Rest",
            Action::Study => "Study",
            Action::Work => "Work",
            Action::Forage => "Forage",
            Action::Build => "Build",
            Action::Socialize => "Socialize",
            Action::Explore => "Explore",
            Action::SeekStatus => "Seek status",
        }
    }
}

/// Outcome of a real simulated act. Outcomes update the goal weights and
/// ambition instead of relying on a hard-coded life script.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Ate,
    Rested,
    Worked,
    Studied,
    Taught,
    Traded,
    Built,
    Explored,
    Socialized,
    Discovery,
    ChildBorn,
    Promoted,
    Injured,
    Starved,
    Failed,
    Revolution,
}

impl Outcome {
    fn goal(self) -> Goal {
        match self {
            Outcome::Ate | Outcome::Rested | Outcome::Injured | Outcome::Starved => Goal::Survive,
            Outcome::Studied | Outcome::Taught | Outcome::Discovery => Goal::Learn,
            Outcome::ChildBorn | Outcome::Socialized => Goal::Family,
            Outcome::Worked | Outcome::Traded | Outcome::Built => Goal::Wealth,
            Outcome::Promoted | Outcome::Revolution => Goal::Status,
            Outcome::Explored => Goal::Explore,
            Outcome::Failed => Goal::Survive,
        }
    }

    /// Whether this real outcome counts as a success for the goal it served.
    /// Kept here so telemetry and goal learning classify events identically.
    fn is_success(self, strength: f32) -> bool {
        !matches!(
            self,
            Outcome::Failed | Outcome::Starved | Outcome::Injured
        ) && strength >= 0.0
    }
}

/// Bounded, cumulative telemetry derived only from real simulated outcomes.
/// Counters are monotonic for a run; they never feed back into decisions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AutonomyReport {
    pub outcomes: u64,
    pub successes: u64,
    pub failures: u64,
    pub explorations: u64,
    pub discoveries: u64,
    pub goal_switches: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaceKind {
    Home,
    School,
    Work,
    Food,
    Frontier,
    Meeting,
    Leader,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaceMemory {
    pub kind: PlaceKind,
    pub x: f32,
    pub y: f32,
    pub confidence: f32,
    pub last_seen: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PersonMemory {
    pub id: u64,
    pub x: f32,
    pub y: f32,
    pub affinity: f32,
    pub last_seen: f64,
    pub shared_goal: Option<Goal>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EventMemory {
    pub day: f64,
    pub outcome: Outcome,
    pub weight: f32,
}

/// Bounded episodic/landmark memory. Every collection has a hard capacity and
/// decays on the simulated clock, never on wall-clock time.
#[derive(Clone, Debug)]
pub struct Memory {
    pub places: Vec<PlaceMemory>,
    pub people: Vec<PersonMemory>,
    pub events: Vec<EventMemory>,
    last_decay_day: f64,
}

impl Default for Memory {
    fn default() -> Self {
        Self {
            places: Vec::with_capacity(MAX_PLACES),
            people: Vec::with_capacity(MAX_PEOPLE),
            events: Vec::with_capacity(MAX_EVENTS),
            last_decay_day: 0.0,
        }
    }
}

impl Memory {
    /// Rebuild a memory table from a save. Every collection is clamped to its
    /// existing hard capacity so a corrupt file cannot grow it without bound.
    pub(crate) fn from_parts(
        mut places: Vec<PlaceMemory>,
        mut people: Vec<PersonMemory>,
        mut events: Vec<EventMemory>,
        last_decay_day: f64,
    ) -> Self {
        places.truncate(MAX_PLACES);
        people.truncate(MAX_PEOPLE);
        events.truncate(MAX_EVENTS);
        Self {
            places,
            people,
            events,
            last_decay_day,
        }
    }

    pub(crate) fn last_decay_day(&self) -> f64 {
        self.last_decay_day
    }

    pub fn place(&self, kind: PlaceKind) -> Option<(f32, f32)> {
        self.places
            .iter()
            .filter(|p| p.kind == kind)
            .max_by(|a, b| a.confidence.total_cmp(&b.confidence))
            .map(|p| (p.x, p.y))
    }

    pub fn strongest_person(&self) -> Option<PersonMemory> {
        self.people
            .iter()
            .copied()
            .max_by(|a, b| a.affinity.total_cmp(&b.affinity))
    }

    pub fn remember_place(
        &mut self,
        kind: PlaceKind,
        x: f32,
        y: f32,
        confidence: f32,
        day: f64,
    ) {
        if let Some(p) = self.places.iter_mut().find(|p| p.kind == kind) {
            p.x = x;
            p.y = y;
            p.confidence = p.confidence.max(confidence.clamp(0.0, 1.0));
            p.last_seen = day;
            return;
        }
        if self.places.len() >= MAX_PLACES {
            if let Some((idx, _)) = self
                .places
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.confidence.total_cmp(&b.1.confidence))
            {
                self.places.swap_remove(idx);
            }
        }
        self.places.push(PlaceMemory {
            kind,
            x,
            y,
            confidence: confidence.clamp(0.0, 1.0),
            last_seen: day,
        });
    }

    pub fn remember_person(
        &mut self,
        id: u64,
        x: f32,
        y: f32,
        affinity: f32,
        day: f64,
        shared_goal: Option<Goal>,
    ) {
        let affinity = affinity.clamp(-1.0, 1.0);
        if let Some(p) = self.people.iter_mut().find(|p| p.id == id) {
            p.x = x;
            p.y = y;
            p.affinity = (p.affinity * 0.82 + affinity * 0.18).clamp(-1.0, 1.0);
            p.last_seen = day;
            if shared_goal.is_some() {
                p.shared_goal = shared_goal;
            }
            return;
        }
        if self.people.len() >= MAX_PEOPLE {
            if let Some((idx, _)) = self
                .people
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.affinity.total_cmp(&b.1.affinity))
            {
                self.people.swap_remove(idx);
            }
        }
        self.people.push(PersonMemory {
            id,
            x,
            y,
            affinity,
            last_seen: day,
            shared_goal,
        });
    }

    pub fn record_event(&mut self, day: f64, outcome: Outcome, weight: f32) {
        let weight = weight.clamp(0.02, 4.0);
        if self.events.len() >= MAX_EVENTS {
            if let Some((idx, _)) = self
                .events
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.weight.total_cmp(&b.1.weight))
            {
                self.events.swap_remove(idx);
            }
        }
        self.events.push(EventMemory {
            day,
            outcome,
            weight,
        });
    }

    /// Decay everything on the simulated clock. The day delta is capped, so a
    /// huge fast-forward step collapses old memories in one O(capacity) pass
    /// rather than iterating over the skipped time.
    pub fn decay(&mut self, day: f64) {
        let days = (day - self.last_decay_day).max(0.0);
        if days < 0.20 {
            return;
        }
        self.last_decay_day = day;
        let days = days.min(3650.0);
        let event_factor = (-days / 20.0).exp() as f32;
        let place_factor = (-days / 90.0).exp() as f32;
        let people_factor = (-days / 60.0).exp() as f32;
        for e in &mut self.events {
            e.weight *= event_factor;
        }
        self.events.retain(|e| e.weight >= EVENT_FLOOR);
        for p in &mut self.places {
            p.confidence *= place_factor;
        }
        self.places.retain(|p| p.confidence >= PLACE_FLOOR);
        for p in &mut self.people {
            p.affinity *= people_factor;
        }
        self.people.retain(|p| p.affinity.abs() >= 0.03);
    }

    pub fn total_event_weight(&self) -> f32 {
        self.events.iter().map(|e| e.weight).sum()
    }
}

/// Five slow needs plus a political grievance. Goals are scored from these,
/// not from a fixed priority list.
#[derive(Clone, Copy, Debug)]
pub struct NeedState {
    pub hunger: f32,
    pub safety: f32,
    pub belonging: f32,
    pub esteem: f32,
    pub curiosity: f32,
    pub grievance: f32,
}

impl Default for NeedState {
    fn default() -> Self {
        Self {
            hunger: 0.35,
            safety: 0.20,
            belonging: 0.35,
            esteem: 0.35,
            curiosity: 0.40,
            grievance: 0.00,
        }
    }
}

impl NeedState {
    fn update(&mut self, sit: &Situation, dt: f32) {
        let dt = dt.clamp(0.0, 4.0);
        if dt <= 0.0 {
            return;
        }
        let a = 1.0 - (-dt * 0.8).exp();
        let hunger_target =
            ((1.0 - sit.energy_frac) + (1.0 - sit.local_food).max(0.0) * 0.18).clamp(0.0, 1.0);
        let safety_target = (sit.danger * 0.85 + (1.0 - sit.health) * 0.35).clamp(0.0, 1.0);
        let belonging_target = sit.social_need.clamp(0.0, 1.0);
        let esteem_target = ((1.0 - sit.status) * 0.55 + sit.wealth.min(1.0) * 0.15)
            .clamp(0.0, 1.0);
        let curiosity_target = if sit.school_gap { 0.78 } else { 0.30 }
            + sit.culture_openness.clamp(0.0, 1.0) * 0.18;
        self.hunger += (hunger_target - self.hunger) * a;
        self.safety += (safety_target - self.safety) * a;
        self.belonging += (belonging_target - self.belonging) * a;
        self.esteem += (esteem_target - self.esteem) * a;
        self.curiosity += (curiosity_target.clamp(0.0, 1.0) - self.curiosity) * a;
        if sit.grievance > 0.0 {
            self.grievance += (sit.grievance - self.grievance) * a;
        } else {
            // Grievance is only observed by the civilization layer. Without a
            // fresh observation it fades very slowly instead of snapping to 0.
            self.grievance = (self.grievance - 0.004 * dt).max(0.0);
        }
    }
}

/// A compact snapshot of the world as seen by one being. Positional context
/// is copied in, so autonomy never needs a mutable borrow of the world.
#[derive(Clone, Copy, Debug)]
pub struct Situation {
    pub day: f64,
    pub x: f32,
    pub y: f32,
    pub world_w: f32,
    pub world_h: f32,
    pub energy_frac: f32,
    pub local_food: f32,
    pub danger: f32,
    pub health: f32,
    pub social_need: f32,
    pub wealth: f32,
    pub peer_wealth: f32,
    pub status: f32,
    pub age_frac: f32,
    pub offspring: u32,
    pub kin_nearby: u8,
    /// Real partner presence and the remembered bond strength toward them.
    pub has_partner: bool,
    pub partner_bond: f32,
    /// A living partner/child/parent to socialise with, when one is near.
    pub kin_target: Option<(f32, f32)>,
    pub home: Option<(f32, f32)>,
    pub school: Option<(f32, f32)>,
    pub work: Option<(f32, f32)>,
    /// True while the being's own work shift is open. The body layer fills
    /// this from `day_phase`; direct unit situations can leave it false so a
    /// learned plan still decides what happens outside a real settlement day.
    pub work_window: bool,
    pub leader: Option<(f32, f32)>,
    pub school_gap: bool,
    pub trade_available: bool,
    pub frontier: Option<(f32, f32)>,
    pub tribe_center: Option<(f32, f32)>,
    pub grievance: f32,
    pub culture_openness: f32,
    pub day_phase: f32,
}

impl Default for Situation {
    fn default() -> Self {
        Self {
            day: 0.0,
            x: 0.0,
            y: 0.0,
            world_w: 512.0,
            world_h: 256.0,
            energy_frac: 0.82,
            local_food: 0.55,
            danger: 0.0,
            health: 1.0,
            social_need: 0.32,
            wealth: 4.0,
            peer_wealth: 24.0,
            status: 0.30,
            age_frac: 0.20,
            offspring: 0,
            kin_nearby: 0,
            has_partner: false,
            partner_bond: 0.0,
            kin_target: None,
            home: None,
            school: None,
            work: None,
            work_window: false,
            leader: None,
            school_gap: false,
            trade_available: false,
            frontier: None,
            tribe_center: None,
            grievance: 0.0,
            culture_openness: 0.5,
            day_phase: 0.45,
        }
    }
}

impl Situation {
    pub fn with_home(mut self, x: f32, y: f32) -> Self {
        self.home = Some((x, y));
        self
    }

    pub fn with_school(mut self, x: f32, y: f32, gap: bool) -> Self {
        self.school = Some((x, y));
        self.school_gap = gap;
        self
    }

    pub fn with_work(mut self, x: f32, y: f32) -> Self {
        self.work = Some((x, y));
        self.trade_available = true;
        self
    }

    /// Explicitly mark the current situation as inside the settlement's work
    /// shift. The body layer derives this from `day_phase`; tests can set it
    /// without having to model a whole settlement clock.
    pub fn with_work_window(mut self, open: bool) -> Self {
        self.work_window = open;
        self
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PlanStep {
    pub goal: Goal,
    pub action: Action,
    pub target: Option<(f32, f32)>,
    pub expires: f64,
}

/// The body-level decision handed to `BeingsWorld::step`.
#[derive(Clone, Copy, Debug)]
pub struct Intent {
    pub goal: Goal,
    pub action: Action,
    pub target: Option<(f32, f32)>,
    pub urgency: f32,
    pub aspiration: Aspiration,
}

/// What a parent passes to a child. Bounded to a few scalars so inheritance is
/// cheap and cannot accidentally clone history.
#[derive(Clone, Copy, Debug)]
pub struct MindSeed {
    pub goals: [f32; GOAL_COUNT],
    /// Practiced occupation preferences, indexed by [`role_index`].
    pub role_affinity: [f32; ROLE_COUNT],
    pub ambition: f32,
    pub aspiration: Aspiration,
    pub culture_openness: f32,
    pub conviction: f32,
}

/// Serialized subset of a mind. Kept separate from `BeingMind` so the live
/// struct can keep private derived fields (`rng`, cached intent).
pub(crate) struct MindRestore {
    pub goals: [f32; GOAL_COUNT],
    pub role_affinity: [f32; ROLE_COUNT],
    pub current_goal: Goal,
    pub needs: NeedState,
    pub memory: Memory,
    pub plan: Vec<PlanStep>,
    pub plan_step: usize,
    pub replan_in: f32,
    pub ambition: f32,
    pub aspiration: Aspiration,
    pub culture_openness: f32,
    pub conviction: f32,
    pub last_day: f64,
    pub replans: u32,
    pub explore_target: Option<(f32, f32)>,
    pub last_outcome: Option<Outcome>,
    /// Last body-level decision. Optional so pre-v9 files simply replan.
    pub intent: Option<Intent>,
}

/// One person's autonomous mind.
#[derive(Clone, Debug)]
pub struct BeingMind {
    pub owner_id: u64,
    pub personality: Personality,
    pub culture: CultureStyle,
    /// Learned affinity for each goal. Starts near 1.0 and is moved by real
    /// outcomes, teaching and culture.
    pub goals: [f32; GOAL_COUNT],
    /// Learned affinity for each occupation from work actually practiced.
    pub role_affinity: [f32; ROLE_COUNT],
    pub current_goal: Goal,
    pub needs: NeedState,
    pub memory: Memory,
    pub plan: Vec<PlanStep>,
    pub plan_step: usize,
    pub replan_in: f32,
    pub ambition: f32,
    pub aspiration: Aspiration,
    pub culture_openness: f32,
    /// Commitment to a grievance / political project. Raised by oppression,
    /// lowered by satisfied needs.
    pub conviction: f32,
    pub last_day: f64,
    pub replans: u32,
    /// Real goal changes over this mind's lifetime. Telemetry only.
    pub goal_switches: u32,
    pub explore_target: Option<(f32, f32)>,
    pub last_outcome: Option<Outcome>,
    last_intent: Intent,
    rng: u64,
}

impl BeingMind {
    pub fn new(id: u64, personality: Personality, culture: CultureStyle, seed: u64) -> Self {
        let mut goals = [1.0; GOAL_COUNT];
        // Small innate dispositions; outcomes still decide which goal wins.
        match personality {
            Personality::Brave => {
                goals[Goal::Status.index()] += 0.12;
                goals[Goal::Explore.index()] += 0.10;
            }
            Personality::Curious => {
                goals[Goal::Learn.index()] += 0.14;
                goals[Goal::Explore.index()] += 0.08;
            }
            Personality::Industrious => {
                goals[Goal::Wealth.index()] += 0.15;
                goals[Goal::Family.index()] += 0.04;
            }
            Personality::Social => {
                goals[Goal::Family.index()] += 0.15;
                goals[Goal::Status.index()] += 0.04;
            }
            Personality::Cautious => {
                goals[Goal::Survive.index()] += 0.14;
                goals[Goal::Family.index()] += 0.06;
                goals[Goal::Explore.index()] -= 0.08;
            }
        }
        Self {
            owner_id: id,
            personality,
            culture,
            goals,
            role_affinity: Self::initial_role_affinity(personality),
            current_goal: Goal::Survive,
            needs: NeedState::default(),
            memory: Memory::default(),
            plan: Vec::with_capacity(MAX_PLAN_STEPS),
            plan_step: 0,
            replan_in: 0.0,
            ambition: 0.10,
            aspiration: Aspiration::Steward,
            culture_openness: 0.5,
            conviction: 0.0,
            last_day: 0.0,
            replans: 0,
            goal_switches: 0,
            explore_target: None,
            last_outcome: None,
            last_intent: Intent {
                goal: Goal::Survive,
                action: Action::Forage,
                target: None,
                urgency: 0.25,
                aspiration: Aspiration::Steward,
            },
            rng: (seed ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1,
        }
    }

    fn initial_role_affinity(personality: Personality) -> [f32; ROLE_COUNT] {
        // Small innate dispositions only; practice is what makes a role.
        let mut a = [0.25f32; ROLE_COUNT];
        match personality {
            Personality::Brave => {
                a[role_index(CitizenRole::Builder)] += 0.10;
                a[role_index(CitizenRole::Forager)] += 0.04;
            }
            Personality::Curious => {
                a[role_index(CitizenRole::Scholar)] += 0.14;
            }
            Personality::Industrious => {
                a[role_index(CitizenRole::Builder)] += 0.12;
                a[role_index(CitizenRole::Forager)] += 0.05;
            }
            Personality::Social => {
                a[role_index(CitizenRole::Healer)] += 0.12;
                a[role_index(CitizenRole::Forager)] += 0.03;
            }
            Personality::Cautious => {
                a[role_index(CitizenRole::Forager)] += 0.10;
                a[role_index(CitizenRole::Healer)] += 0.04;
            }
        }
        a
    }

    fn from_seed(
        id: u64,
        personality: Personality,
        culture: CultureStyle,
        seed: u64,
        mind_seed: MindSeed,
    ) -> Self {
        let mut mind = Self::new(id, personality, culture, seed);
        mind.goals = mind_seed.goals.map(|g| g.clamp(GOAL_MIN, GOAL_MAX));
        mind.role_affinity = mind_seed
            .role_affinity
            .map(|a| a.clamp(0.02, 1.80));
        mind.ambition = mind_seed.ambition.clamp(0.0, 1.0);
        mind.aspiration = mind_seed.aspiration;
        mind.culture_openness = mind_seed.culture_openness.clamp(0.05, 1.0);
        mind.conviction = mind_seed.conviction.clamp(0.0, 1.0);
        mind.current_goal = mind.strongest_goal();
        mind
    }

    pub fn strongest_goal(&self) -> Goal {
        Goal::ALL
            .into_iter()
            .max_by(|a, b| self.goals[a.index()].total_cmp(&self.goals[b.index()]))
            .unwrap_or(Goal::Survive)
    }

    /// Rebuild a mind from a save file. Serialized state is the learned,
    /// slow-changing part; fresh planning fields fall back to sensible values
    /// when the file is older or truncated.
    pub(crate) fn restore(
        owner_id: u64,
        personality: Personality,
        culture: CultureStyle,
        seed: u64,
        state: MindRestore,
    ) -> Self {
        Self {
            owner_id,
            personality,
            culture,
            goals: state.goals.map(|g| g.clamp(GOAL_MIN, GOAL_MAX)),
            role_affinity: state.role_affinity.map(|a| a.clamp(0.02, 1.80)),
            current_goal: state.current_goal,
            needs: state.needs,
            memory: state.memory,
            plan: state.plan.into_iter().take(MAX_PLAN_STEPS).collect(),
            plan_step: state.plan_step.min(MAX_PLAN_STEPS),
            replan_in: if state.replan_in.is_finite() {
                state.replan_in.clamp(0.0, 4.0)
            } else {
                0.0
            },
            ambition: if state.ambition.is_finite() {
                state.ambition.clamp(0.0, 1.0)
            } else {
                0.10
            },
            aspiration: state.aspiration,
            culture_openness: if state.culture_openness.is_finite() {
                state.culture_openness.clamp(0.05, 1.0)
            } else {
                0.5
            },
            conviction: if state.conviction.is_finite() {
                state.conviction.clamp(0.0, 1.0)
            } else {
                0.0
            },
            last_day: if state.last_day.is_finite() {
                state.last_day
            } else {
                0.0
            },
            replans: state.replans,
            goal_switches: 0,
            explore_target: state.explore_target,
            last_outcome: state.last_outcome,
            last_intent: state.intent.map_or(
                Intent {
                    goal: state.current_goal,
                    action: Action::Forage,
                    target: None,
                    urgency: 0.25,
                    aspiration: state.aspiration,
                },
                |intent| Intent {
                    goal: intent.goal,
                    action: intent.action,
                    target: intent.target.filter(|(x, y)| {
                        x.is_finite() && y.is_finite()
                    }),
                    urgency: if intent.urgency.is_finite() {
                        intent.urgency.clamp(0.0, 1.0)
                    } else {
                        0.25
                    },
                    aspiration: intent.aspiration,
                },
            ),
            rng: (seed ^ owner_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1,
        }
    }

    pub fn goal_weight(&self, goal: Goal) -> f32 {
        self.goals[goal.index()]
    }

    /// Last decision this mind produced. Checkpoints persist it (v9) so the
    /// first tick after a load continues the same intention instead of
    /// recomputing one from a blank cache.
    pub fn cached_intent(&self) -> Intent {
        self.last_intent
    }

    /// Produce an inherited seed with some variation. A child starts near the
    /// parent's disposition but not identical to it.
    pub fn child_seed(&self) -> MindSeed {
        let mut rng = self.rng ^ 0xD1B5_4A32_D192_ED03;
        let mut goals = self.goals;
        for g in &mut goals {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let noise = ((rng >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.12;
            *g = (*g * 0.72 + 0.28 + noise).clamp(GOAL_MIN, GOAL_MAX);
        }
        let mut role_affinity = self.role_affinity;
        for a in &mut role_affinity {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let noise = ((rng >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.10;
            *a = (*a * 0.70 + 0.25 + noise).clamp(0.02, 1.80);
        }
        MindSeed {
            goals,
            role_affinity,
            ambition: (self.ambition * 0.58 + 0.03).clamp(0.0, 0.85),
            aspiration: self.aspiration,
            culture_openness: (self.culture_openness * 0.8 + 0.1).clamp(0.05, 1.0),
            conviction: (self.conviction * 0.45).clamp(0.0, 0.8),
        }
    }

    pub fn remembered_place(&self, kind: PlaceKind) -> Option<(f32, f32)> {
        self.memory.place(kind)
    }

    /// Score every goal from needs, personality, context and learned weights.
    /// Survival is a hard hierarchy gate, not a competing preference.
    pub fn goal_scores(&self, sit: &Situation) -> [f32; GOAL_COUNT] {
        let hunger = self
            .needs
            .hunger
            .max((1.0 - sit.energy_frac).clamp(0.0, 1.0));
        let danger = sit.danger.max(self.needs.safety * 0.6).clamp(0.0, 1.0);
        let food_need = (1.0 - sit.local_food).clamp(0.0, 1.0);
        let wealth_gap = ((sit.peer_wealth - sit.wealth).max(0.0)
            / sit.peer_wealth.max(1.0))
        .clamp(0.0, 1.0);
        let (p_brave, p_curious, p_industrious, p_social) = match self.personality {
            Personality::Brave => (0.60, 0.10, 0.10, 0.05),
            Personality::Curious => (0.10, 0.60, 0.10, 0.05),
            Personality::Industrious => (0.10, 0.10, 0.60, 0.10),
            Personality::Social => (0.05, 0.10, 0.10, 0.60),
            Personality::Cautious => (0.00, 0.10, 0.15, 0.15),
        };
        let mut s = [0.0f32; GOAL_COUNT];
        s[Goal::Survive.index()] = 0.18
            + hunger * 2.25
            + danger * 1.75
            + food_need * 0.45
            + (1.0 - sit.health).clamp(0.0, 1.0) * 0.75;
        s[Goal::Learn.index()] = 0.28
            + if sit.school.is_some() { 0.55 } else { 0.0 }
            + if sit.school_gap { 0.75 } else { 0.0 }
            + self.needs.curiosity * 0.95
            + p_curious * 0.55;
        s[Goal::Family.index()] = 0.22
            + self.needs.belonging * 1.05
            + sit.social_need * 0.55
            + if sit.home.is_some() { 0.25 } else { 0.0 }
            + (sit.offspring as f32 * 0.045).min(0.30)
            + sit.partner_bond * 0.60
            + if sit.has_partner { 0.12 } else { 0.0 }
            + (sit.kin_nearby as f32 * 0.025).min(0.20)
            + p_social * 0.40;
        s[Goal::Wealth.index()] = 0.20
            + wealth_gap * 1.25
            + if sit.work.is_some() { 0.25 } else { 0.0 }
            + if sit.trade_available { 0.22 } else { 0.0 }
            // During the shift, a real workplace is a duty, not one option
            // among equals. This raises the chance the plan itself is a work
            // plan; the action layer below still guarantees the shift.
            + if sit.work.is_some() && sit.work_window {
                0.55
            } else {
                0.0
            }
            + p_industrious * 0.55;
        s[Goal::Status.index()] = 0.12
            + self.ambition * 1.45
            + (1.0 - sit.status).clamp(0.0, 1.0) * 0.38
            + p_brave * 0.32
            + self.needs.grievance * 0.55;
        s[Goal::Explore.index()] = 0.12
            + self.needs.curiosity * 0.55
            + p_brave * 0.42
            + p_curious * 0.32
            + if sit.frontier.is_some() { 0.30 } else { 0.0 }
            + if sit.home.is_none() { 0.20 } else { 0.0 }
            + (1.0 - sit.age_frac).clamp(0.0, 1.0) * 0.18
            - self.needs.belonging * 0.28;

        for g in Goal::ALL {
            let i = g.index();
            s[i] = (s[i].max(0.0) * self.goals[i]).max(0.0);
        }

        // Hierarchical pre-emption: survival always wins near death, and
        // urgent hunger suppresses every higher (later) goal.
        if sit.energy_frac < 0.19 || sit.danger > 0.58 || sit.health < 0.30 {
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        }
        if sit.energy_frac < 0.36 || self.needs.hunger > 0.72 {
            for g in [
                Goal::Learn,
                Goal::Family,
                Goal::Wealth,
                Goal::Status,
                Goal::Explore,
            ] {
                s[g.index()] *= 0.55;
            }
            s[Goal::Survive.index()] += 0.75;
        }
        if self.needs.belonging > 0.55 {
            // Continuous pull, not a step function: loneliness makes family
            // time more attractive in proportion to how lonely the person is.
            s[Goal::Family.index()] += (self.needs.belonging - 0.55) * 0.90;
        }
        // Political ambition converts grievance into status-seeking in
        // proportion to both, rather than crossing a fixed scripted gate.
        s[Goal::Status.index()] += self.needs.grievance * self.ambition * 0.85;
        // Commitment keeps a plan from flickering between equal options.
        if !self.plan.is_empty() {
            s[self.current_goal.index()] += 0.06;
        }
        s
    }

    pub fn choose_goal(&self, sit: &Situation) -> Goal {
        if sit.energy_frac < 0.19 || sit.danger > 0.58 || sit.health < 0.30 {
            return Goal::Survive;
        }
        let scores = self.goal_scores(sit);
        let mut best = Goal::Survive;
        let mut best_score = f32::NEG_INFINITY;
        for g in Goal::ALL {
            let v = scores[g.index()];
            if v > best_score + 1e-5 {
                best = g;
                best_score = v;
            }
        }
        // Commitment: while a plan is active, a challenger must beat the
        // current goal by more than the switching cost. The cost grows with
        // the learned weight of the current goal, so goals that have actually
        // paid off are harder to abandon than untested ones.
        if !self.plan.is_empty() && best != self.current_goal {
            let affinity = ((self.goals[self.current_goal.index()] - GOAL_MIN)
                / (GOAL_MAX - GOAL_MIN))
                .clamp(0.0, 1.0);
            let margin = SWITCH_MARGIN + 0.10 * affinity;
            if best_score < scores[self.current_goal.index()] + margin {
                best = self.current_goal;
            }
        }
        best
    }

    /// One autonomy tick. `dt_days` is clamped: the mind never iterates over
    /// skipped time, so a 1000-day catch-up behaves exactly like one bounded
    /// planning update.
    pub fn tick(&mut self, sit: &Situation, dt_days: f32, day: f64) -> Intent {
        let dt = dt_days.clamp(0.0, 4.0);
        self.memory.decay(day);
        self.last_day = day;
        self.observe_places(sit, day);
        self.needs.update(sit, dt);
        self.update_ambition_from_conditions(sit, dt);

        let emergency = sit.energy_frac < 0.17 || sit.danger > 0.62 || sit.health < 0.25;
        self.replan_in -= dt;
        let situation_goal = self.choose_goal(sit);
        // A more urgent need may pre-empt a plan before its timer expires.
        // This is the hierarchy in action: survival and family outrank study.
        let preempt = situation_goal != self.current_goal && situation_goal < self.current_goal;
        let needs_new_plan = self.plan.is_empty()
            || self.plan_step >= self.plan.len()
            || self.replan_in <= 0.0
            || preempt
            || (emergency && self.current_goal != Goal::Survive);
        if needs_new_plan {
            let goal = if emergency {
                Goal::Survive
            } else {
                situation_goal
            };
            if goal != self.current_goal {
                self.goal_switches = self.goal_switches.saturating_add(1);
            }
            self.current_goal = goal;
            self.build_plan(goal, sit, day);
            self.replan_in = (2.4 - self.ambition * 0.8
                + if self.personality == Personality::Cautious {
                    0.6
                } else {
                    0.0
                })
            .clamp(0.7, 4.0);
            self.replans = self.replans.saturating_add(1);
            self.update_aspiration();
        }

        // Expired steps roll forward; an exhausted plan is rebuilt next tick.
        while self.plan_step < self.plan.len() && self.plan[self.plan_step].expires < day {
            self.plan_step += 1;
        }
        if self.plan_step >= self.plan.len() {
            self.plan.clear();
            self.replan_in = 0.0;
        }

        let step = self.plan.get(self.plan_step).copied().unwrap_or(PlanStep {
            goal: self.current_goal,
            action: self.fallback_action(self.current_goal, sit),
            target: None,
            expires: day + 1.0,
        });
        let planned = self.arbitrate(step.action, sit);
        // The work shift is a duty, not a preference. It beats studying,
        // socialising and errands while the workplace is open, but never
        // overrides an emergency rest or an active construction plan.
        let action = if sit.work.is_some()
            && sit.work_window
            && sit.energy_frac > 0.22
            && sit.danger < 0.60
            && !matches!(planned, Action::Work | Action::Build)
        {
            Action::Work
        } else {
            planned
        };
        let target = self.target_for(action, step.target, sit);
        let intent = Intent {
            goal: self.current_goal,
            action,
            target,
            urgency: if emergency {
                1.0
            } else {
                // Commitment is the learned goal weight. A goal that has paid
                // off is followed closely; a barely reinforced one leaves most
                // of the turn to the reflex brain.
                let learned = self.goals[self.current_goal.index()].clamp(GOAL_MIN, GOAL_MAX);
                let affinity = (learned - GOAL_MIN) / (GOAL_MAX - GOAL_MIN);
                (0.55 + affinity * 0.40).clamp(0.55, 0.95)
            },
            aspiration: self.aspiration,
        };
        self.last_intent = intent;
        intent
    }

    fn observe_places(&mut self, sit: &Situation, day: f64) {
        if let Some((x, y)) = sit.home {
            self.memory
                .remember_place(PlaceKind::Home, x, y, 0.95, day);
        }
        if let Some((x, y)) = sit.school {
            self.memory
                .remember_place(PlaceKind::School, x, y, 0.90, day);
        }
        if let Some((x, y)) = sit.work {
            self.memory
                .remember_place(PlaceKind::Work, x, y, 0.90, day);
        }
        if let Some((x, y)) = sit.leader {
            self.memory
                .remember_place(PlaceKind::Leader, x, y, 0.70, day);
        }
        if let Some((x, y)) = sit.frontier {
            self.memory
                .remember_place(PlaceKind::Frontier, x, y, 0.55, day);
        }
        if sit.local_food > 0.28 {
            self.memory
                .remember_place(PlaceKind::Food, sit.x, sit.y, 0.70, day);
        }
    }

    fn update_ambition_from_conditions(&mut self, sit: &Situation, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        let target = (0.08
            + sit.status * 0.30
            + (sit.wealth / 80.0).clamp(0.0, 0.24)
            + if sit.offspring > 0 { 0.04 } else { 0.0 }
            + if sit.school.is_some() { 0.03 } else { 0.0 }
            + self.needs.grievance * 0.12)
            .clamp(0.0, 0.88);
        let a = (1.0 - (-dt * 0.02).exp()).clamp(0.0, 1.0);
        self.ambition += (target - self.ambition) * a;
        self.ambition = self.ambition.clamp(0.0, 1.0);
        self.conviction = (self.conviction
            + (self.needs.grievance - 0.45) * dt * 0.012)
            .clamp(0.0, 1.0);
    }

    pub fn update_aspiration(&mut self) {
        let status_goal = self.goals[Goal::Status.index()];
        let learn_goal = self.goals[Goal::Learn.index()];
        let explore_goal = self.goals[Goal::Explore.index()];
        let political = self.needs.grievance > 0.58
            && self.ambition > 0.48
            && status_goal > 1.02;
        let leadership = self.ambition > 0.44
            && status_goal >= 1.0
            && self.needs.esteem < 0.72;
        let science = learn_goal > 1.12 && self.needs.curiosity > 0.50;
        let exploration = explore_goal > 1.12;
        self.aspiration = if political {
            Aspiration::Revolutionary
        } else if leadership {
            Aspiration::Leader
        } else if science {
            Aspiration::Scientist
        } else if exploration {
            Aspiration::Explorer
        } else {
            Aspiration::Steward
        };
    }

    /// Role preference learned from actual practice plus the being's current
    /// goals and aspiration. Opportunity is added by the civilization layer;
    /// this function only answers "who has this person become?".
    pub fn role_score(&self, role: CitizenRole) -> f32 {
        let mut s = self.role_affinity[role_index(role)];
        s += match (self.aspiration, role) {
            (Aspiration::Scientist, CitizenRole::Scholar) => 0.30,
            (Aspiration::Explorer, CitizenRole::Forager) => 0.14,
            (Aspiration::Steward, CitizenRole::Forager) => 0.08,
            (Aspiration::Revolutionary, CitizenRole::Builder) => 0.16,
            (Aspiration::Leader, CitizenRole::Forager) => 0.10,
            _ => 0.0,
        };
        s += match role {
            CitizenRole::Scholar => self.goals[Goal::Learn.index()] * 0.18,
            CitizenRole::Forager => {
                self.goals[Goal::Wealth.index()] * 0.10 + self.goals[Goal::Survive.index()] * 0.08
            }
            CitizenRole::Builder => {
                self.goals[Goal::Wealth.index()] * 0.12 + self.goals[Goal::Status.index()] * 0.06
            }
            CitizenRole::Healer => {
                self.goals[Goal::Family.index()] * 0.10
                    + self.goals[Goal::Survive.index()] * 0.10
            }
        };
        s
    }

    /// Record time actually spent in an occupation. Repeated practice is what
    /// turns an innate disposition into a learned role.
    pub fn practice_role(&mut self, role: CitizenRole, amount: f32) {
        let i = role_index(role);
        let amount = amount.clamp(0.0, 2.0);
        self.role_affinity[i] = (self.role_affinity[i] + amount * 0.030).clamp(0.02, 1.80);
        // Skills compete: time spent elsewhere fades unused affinities a
        // little, so a career switch is possible but slow.
        for (j, a) in self.role_affinity.iter_mut().enumerate() {
            if j != i {
                *a = (*a * (1.0 - amount * 0.004)).max(0.02);
            }
        }
    }

    /// Role hint for the civilization layer. It does not overwrite survival
    /// work (building/healing) but lets a learned scientist become a scholar
    /// even if a scripted heuristic would not pick one.
    pub fn preferred_role(&self) -> CitizenRole {
        let mut best = CitizenRole::Forager;
        let mut best_score = f32::NEG_INFINITY;
        for role in ALL_ROLES {
            let s = self.role_score(role);
            if s > best_score + 1e-5 {
                best = role;
                best_score = s;
            }
        }
        best
    }

    /// How much this person wants a child right now. This is a learned,
    /// state-driven desire: Family goal, belonging, partner bond, resources
    /// and the cost of existing offspring. Hard biological bounds stay in the
    /// body layer.
    pub fn family_desire(
        &self,
        energy_frac: f32,
        food_security: f32,
        partner_bond: f32,
        offspring: u32,
    ) -> f32 {
        let family = self.goals[Goal::Family.index()];
        let room = (1.0 - offspring as f32 * 0.16).clamp(0.12, 1.0);
        let desire = (family - 1.0) * 0.85
            + self.needs.belonging * 0.55
            + partner_bond.clamp(0.0, 1.0) * 0.75
            + self.needs.safety * 0.15
            + (energy_frac.clamp(0.0, 1.0) - 0.55) * 0.35
            + (food_security.clamp(0.0, 1.0) - 0.40) * 0.45;
        (desire * room).clamp(-0.6, 1.4)
    }

    pub fn strongest_bond(&self) -> f32 {
        self.memory
            .strongest_person()
            .map(|p| p.affinity)
            .unwrap_or(0.0)
    }

    /// Cultural pronatalism: the part of the desire to have a child that comes
    /// from learned values rather than from the body. The Family goal, the
    /// person's aspiration and their culture all contribute, so two equally
    /// fed couples can make different choices. Bounded so it can nudge a
    /// decision but never override starvation or homelessness.
    pub fn pronatalism(&self, culture: CultureStyle) -> f32 {
        let family = (self.goals[Goal::Family.index()] - 1.0).clamp(-0.65, 1.6);
        let aspiration = match self.aspiration {
            Aspiration::Steward => 0.10,
            Aspiration::Leader => 0.06,
            Aspiration::Revolutionary => 0.02,
            Aspiration::Scientist => -0.05,
            Aspiration::Explorer => -0.08,
        };
        let style = match culture {
            CultureStyle::Verdant => 0.07,
            CultureStyle::Highland => 0.04,
            CultureStyle::Timberland => 0.03,
            CultureStyle::Sunstone => 0.01,
        };
        (family * 0.30 + aspiration + style + (self.culture_openness - 0.50) * 0.08)
            .clamp(-0.40, 0.60)
    }

    pub fn leadership_score(&self) -> f32 {
        (self.ambition * 0.55
            + self.goals[Goal::Status.index()] * 0.16
            + self.goals[Goal::Family.index()] * 0.08
            + self.conviction * 0.12)
            .clamp(0.0, 1.6)
    }

    fn fallback_action(&self, goal: Goal, sit: &Situation) -> Action {
        match goal {
            Goal::Survive => {
                if sit.energy_frac < 0.30 && sit.home.is_some() {
                    Action::Rest
                } else {
                    Action::Forage
                }
            }
            Goal::Learn => {
                if sit.school.is_some() {
                    Action::Study
                } else {
                    Action::Work
                }
            }
            Goal::Family => {
                if sit.home.is_some() {
                    Action::Rest
                } else {
                    Action::Socialize
                }
            }
            Goal::Wealth => {
                if sit.work.is_some() {
                    Action::Work
                } else {
                    Action::Forage
                }
            }
            Goal::Status => Action::SeekStatus,
            Goal::Explore => Action::Explore,
        }
    }

    fn arbitrate(&self, planned: Action, sit: &Situation) -> Action {
        if sit.energy_frac < 0.14 {
            return if sit.home.is_some() {
                Action::Rest
            } else {
                Action::Forage
            };
        }
        if sit.danger > 0.72 {
            return if sit.home.is_some() {
                Action::Rest
            } else {
                Action::Explore
            };
        }
        planned
    }

    fn target_for(
        &self,
        action: Action,
        step_target: Option<(f32, f32)>,
        sit: &Situation,
    ) -> Option<(f32, f32)> {
        match action {
            Action::Rest => sit
                .home
                .or_else(|| self.memory.place(PlaceKind::Home))
                .or(step_target),
            Action::Study => sit
                .school
                .or_else(|| self.memory.place(PlaceKind::School))
                .or(step_target),
            Action::Work => sit
                .work
                .or_else(|| self.memory.place(PlaceKind::Work))
                .or(step_target),
            Action::Explore => self
                .explore_target
                .or(step_target)
                .or(sit.frontier)
                .or_else(|| self.memory.place(PlaceKind::Frontier)),
            // An explicit social target is the settlement coordinator's slot.
            // Falling back to kin keeps a lone citizen's old behaviour intact.
            Action::Socialize => step_target
                .or(sit.kin_target)
                .or_else(|| self.memory.strongest_person().map(|p| (p.x, p.y)))
                .or(sit.leader),
            Action::SeekStatus => sit
                .kin_target
                .or_else(|| self.memory.strongest_person().map(|p| (p.x, p.y)))
                .or(sit.leader)
                .or(step_target),
            Action::Forage => self.memory.place(PlaceKind::Food).or(step_target),
            Action::Build => sit.tribe_center.or(step_target),
        }
    }

    fn build_plan(&mut self, goal: Goal, sit: &Situation, day: f64) {
        self.plan.clear();
        self.plan_step = 0;
        let mut add = |plan: &mut Vec<PlanStep>,
                       action: Action,
                       target: Option<(f32, f32)>,
                       days: f64| {
            if plan.len() < MAX_PLAN_STEPS {
                plan.push(PlanStep {
                    goal,
                    action,
                    target,
                    expires: day + days.max(0.15),
                });
            }
        };
        // A real job during a real shift is the first duty of the day. The
        // step expires at dusk, so the rest of the plan becomes family time,
        // errands or rest instead of holding the citizen at a workbench.
        let work_first = sit.work.is_some()
            && sit.work_window
            && sit.energy_frac > 0.24
            && sit.danger < 0.50;
        if work_first {
            let left = work_window_remaining(sit.day_phase) as f64;
            add(&mut self.plan, Action::Work, sit.work, left);
        }
        // Social life is for free time or for a genuinely lonely person after
        // duties. The settlement layer still caps and places the gathering.
        let social_allowed = !work_first || sit.social_need > 0.72;

        match goal {
            Goal::Survive => {
                if sit.danger > 0.30 && sit.home.is_some() {
                    add(&mut self.plan, Action::Rest, sit.home, 2.5);
                }
                add(&mut self.plan, Action::Forage, None, 2.0);
                if sit.work.is_some() && !work_first {
                    add(&mut self.plan, Action::Work, sit.work, 1.5);
                }
                if sit.home.is_some() {
                    add(&mut self.plan, Action::Rest, sit.home, 3.0);
                }
            }
            Goal::Learn => {
                // A being that values learning and has a real school nearby
                // attends even when it has already read the archive; lessons
                // still raise education. No day-window forces this: the plan
                // is chosen from the learned goal.
                if let Some(school) = sit.school {
                    let days = if sit.school_gap { 5.0 } else { 3.5 };
                    add(&mut self.plan, Action::Study, Some(school), days);
                }
                if social_allowed {
                    add(&mut self.plan, Action::Socialize, None, 1.5);
                }
                add(&mut self.plan, Action::Forage, None, 2.5);
            }
            Goal::Family => {
                if sit.home.is_some() {
                    add(&mut self.plan, Action::Rest, sit.home, 4.0);
                }
                // Prefer a real partner/child/parent over an abstract crowd.
                if social_allowed {
                    add(&mut self.plan, Action::Socialize, sit.kin_target, 3.0);
                }
                if sit.work.is_some() && !work_first {
                    add(&mut self.plan, Action::Work, sit.work, 2.0);
                }
            }
            Goal::Wealth => {
                if sit.work.is_some() && !work_first {
                    add(&mut self.plan, Action::Work, sit.work, 4.5);
                }
                add(&mut self.plan, Action::Forage, None, 2.5);
                add(&mut self.plan, Action::Build, sit.tribe_center, 2.0);
            }
            Goal::Status => {
                add(&mut self.plan, Action::SeekStatus, sit.leader, 2.0);
                if sit.work.is_some() && !work_first {
                    add(&mut self.plan, Action::Work, sit.work, 2.5);
                }
                if social_allowed {
                    add(&mut self.plan, Action::Socialize, None, 2.0);
                }
                add(&mut self.plan, Action::Forage, None, 2.0);
            }
            Goal::Explore => {
                let target = self.exploration_target(sit);
                add(&mut self.plan, Action::Explore, target, 9.0);
                add(&mut self.plan, Action::Forage, None, 2.0);
                if sit.home.is_some() {
                    add(&mut self.plan, Action::Rest, sit.home, 3.0);
                }
            }
        }
        if self.plan.is_empty() {
            let action = self.fallback_action(goal, sit);
            add(&mut self.plan, action, None, 1.5);
        }
    }

    fn exploration_target(&mut self, sit: &Situation) -> Option<(f32, f32)> {
        if let Some((x, y)) = self.explore_target {
            let dx = x - sit.x;
            let dy = y - sit.y;
            if dx * dx + dy * dy > 10.0 * 10.0 {
                return Some((x, y));
            }
        }
        if let Some((x, y)) = sit.frontier {
            self.explore_target = Some((x, y));
            return Some((x, y));
        }
        let a = self.next_unit() * TAU;
        let dist = 80.0 + self.next_unit() * 130.0;
        let x = (sit.x + a.cos() * dist).rem_euclid(sit.world_w.max(1.0));
        let y = (sit.y + a.sin() * dist).clamp(8.0, (sit.world_h - 8.0).max(9.0));
        self.explore_target = Some((x, y));
        Some((x, y))
    }

    fn next_unit(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        ((self.rng >> 40) as f32) / (1u32 << 24) as f32
    }

    /// Learn from a real outcome. Repeated success in one domain makes that
    /// goal more likely; failure weakens the current plan and strengthens
    /// survival.
    pub fn record_outcome(&mut self, outcome: Outcome, day: f64, strength: f32) {
        let magnitude = strength.abs().clamp(0.0, 4.0);
        let sign = if strength < 0.0 { -1.0 } else { 1.0 };
        self.last_outcome = Some(outcome);
        self.memory
            .record_event(day, outcome, 0.35 + magnitude * 0.40);
        let g = outcome.goal();
        let delta = match outcome {
            Outcome::Ate => 0.030,
            Outcome::Rested => 0.022,
            Outcome::Worked => 0.035,
            Outcome::Studied => 0.085,
            Outcome::Taught => 0.065,
            Outcome::Traded => 0.050,
            Outcome::Built => 0.060,
            Outcome::Explored => 0.070,
            Outcome::Socialized => 0.045,
            Outcome::Discovery => 0.150,
            Outcome::ChildBorn => 0.120,
            Outcome::Promoted => 0.140,
            Outcome::Injured => 0.090,
            Outcome::Starved => 0.120,
            Outcome::Failed => -0.070,
            Outcome::Revolution => 0.110,
        } * magnitude;
        if outcome == Outcome::Failed {
            self.goals[self.current_goal.index()] =
                (self.goals[self.current_goal.index()] + delta).clamp(GOAL_MIN, GOAL_MAX);
            self.goals[Goal::Survive.index()] =
                (self.goals[Goal::Survive.index()] + 0.05).clamp(GOAL_MIN, GOAL_MAX);
        } else if outcome == Outcome::Revolution && strength < 0.0 {
            self.goals[g.index()] = (self.goals[g.index()] - 0.04).clamp(GOAL_MIN, GOAL_MAX);
            self.ambition = (self.ambition - 0.03).max(0.0);
            self.conviction = (self.conviction + 0.04).min(1.0);
        } else {
            self.goals[g.index()] = (self.goals[g.index()] + delta).clamp(GOAL_MIN, GOAL_MAX);
        }
        // Outcomes also feed ambition, which makes leaders and revolutionaries
        // emerge from success rather than from a fixed office.
        let ambition_delta = match outcome {
            Outcome::Discovery => 0.075,
            Outcome::Promoted => 0.160,
            Outcome::ChildBorn => 0.020,
            Outcome::Traded => 0.018,
            Outcome::Built => 0.035,
            Outcome::Explored => 0.020,
            Outcome::Revolution => 0.100,
            Outcome::Failed => -0.025,
            Outcome::Starved | Outcome::Injured => -0.015,
            _ => 0.006,
        } * sign
            * magnitude.min(2.0);
        self.ambition = (self.ambition + ambition_delta).clamp(0.0, 1.0);
        match outcome {
            Outcome::Injured | Outcome::Starved => {
                self.needs.safety = (self.needs.safety + 0.08 * magnitude).min(1.0);
            }
            Outcome::Discovery | Outcome::Studied => {
                self.needs.curiosity = (self.needs.curiosity + 0.05 * magnitude).min(1.0);
            }
            Outcome::Socialized | Outcome::ChildBorn => {
                self.needs.belonging = (self.needs.belonging - 0.06 * magnitude).max(0.0);
            }
            _ => {}
        }
        // Practice makes an occupation: real study and construction change
        // which role this person is good at and wants to keep doing.
        match outcome {
            Outcome::Studied | Outcome::Taught | Outcome::Discovery => {
                self.practice_role(CitizenRole::Scholar, magnitude.min(1.5));
            }
            Outcome::Built => {
                self.practice_role(CitizenRole::Builder, magnitude.min(1.5));
            }
            _ => {}
        }
        self.update_aspiration();
    }

    /// Cultural transmission of goals. Learners absorb part of a teacher's
    /// learned priorities and ambition, scaled by shared culture and openness.
    fn absorb(&mut self, teacher: &BeingMind, strength: f32) {
        let s = strength.clamp(0.0, 1.0);
        if s <= 0.0 {
            return;
        }
        let same_culture = self.culture == teacher.culture;
        let cultural = if same_culture {
            1.0
        } else {
            0.45 + self.culture_openness * 0.35
        };
        // Transmission is not a clean copy: attention noise makes two learners
        // of the same teacher diverge slightly instead of cloning goals.
        let jitter = 1.0 + (self.next_unit() - 0.5) * 0.12;
        let w = (s * cultural * (0.35 + self.culture_openness * 0.65) * jitter).clamp(0.0, 0.6);
        for g in Goal::ALL {
            let i = g.index();
            self.goals[i] =
                (self.goals[i] * (1.0 - w) + teacher.goals[i] * w).clamp(GOAL_MIN, GOAL_MAX);
        }
        self.ambition += (teacher.ambition - self.ambition) * w * 0.45;
        self.ambition = self.ambition.clamp(0.0, 1.0);
        self.conviction += (teacher.conviction - self.conviction) * w * 0.30;
        self.conviction = self.conviction.clamp(0.0, 1.0);
        if w > 0.22
            && self.aspiration == Aspiration::Steward
            && teacher.aspiration != Aspiration::Steward
        {
            self.aspiration = teacher.aspiration;
        }
    }

    /// Political observation from the civilization layer. Grievance rises when
    /// a tribe is hungry/sick/repressive; repeated grievance plus ambition can
    /// turn a steward into a revolutionary.
    pub fn observe_society(
        &mut self,
        approval: f32,
        hunger_ratio: f32,
        sick_ratio: f32,
        dt_days: f32,
    ) {
        let dt = dt_days.clamp(0.0, 4.0);
        if dt <= 0.0 {
            return;
        }
        let target = ((1.0 - approval.clamp(0.0, 1.0)) * 0.65
            + hunger_ratio.clamp(0.0, 1.0) * 0.55
            + sick_ratio.clamp(0.0, 1.0) * 0.35)
            .clamp(0.0, 1.0);
        let a = (1.0 - (-dt * 0.10).exp()).clamp(0.0, 1.0);
        self.needs.grievance += (target - self.needs.grievance) * a;
        self.conviction = (self.conviction
            + (self.needs.grievance - 0.52) * dt * 0.020)
            .clamp(0.0, 1.0);
        if self.needs.grievance > 0.60 {
            self.goals[Goal::Status.index()] =
                (self.goals[Goal::Status.index()] + 0.012 * dt).clamp(GOAL_MIN, GOAL_MAX);
        }
        self.update_aspiration();
    }

    pub fn inject_goal_bias(&mut self, goal: Goal, delta: f32) {
        let i = goal.index();
        self.goals[i] = (self.goals[i] + delta).clamp(GOAL_MIN, GOAL_MAX);
    }
}

/// Owns one mind per living being. The ugly part (parallel vectors and
/// swap-removal in `BeingsWorld`) is hidden here so the autonomy layer can be
/// tested and reasoned about independently.
#[derive(Clone, Debug, Default)]
pub struct AutonomySystem {
    ids: Vec<u64>,
    minds: Vec<BeingMind>,
    counter: AutonomyReport,
}

impl AutonomySystem {
    pub fn new() -> Self {
        Self {
            ids: Vec::new(),
            minds: Vec::new(),
            counter: AutonomyReport::default(),
        }
    }

    pub fn len(&self) -> usize {
        self.minds.len()
    }

    pub fn is_empty(&self) -> bool {
        self.minds.is_empty()
    }

    pub fn mind(&self, idx: usize) -> Option<&BeingMind> {
        self.minds.get(idx)
    }

    pub fn mind_mut(&mut self, idx: usize) -> Option<&mut BeingMind> {
        self.minds.get_mut(idx)
    }

    pub fn ids(&self) -> &[u64] {
        &self.ids
    }

    pub fn push_being(
        &mut self,
        id: u64,
        personality: Personality,
        culture: CultureStyle,
        seed: u64,
        inherited: Option<MindSeed>,
    ) {
        let mind = match inherited {
            Some(s) => BeingMind::from_seed(id, personality, culture, seed, s),
            None => BeingMind::new(id, personality, culture, seed),
        };
        self.ids.push(id);
        self.minds.push(mind);
    }

    /// Install a mind loaded from a save. Rows are reconciled with the living
    /// being list by `ensure_synced` immediately afterwards.
    pub(crate) fn push_restored(&mut self, mind: BeingMind) {
        self.ids.push(mind.owner_id);
        self.minds.push(mind);
    }

    pub(crate) fn clear(&mut self) {
        self.ids.clear();
        self.minds.clear();
    }

    pub fn remove(&mut self, idx: usize) {
        if idx < self.ids.len() {
            self.ids.swap_remove(idx);
            self.minds.swap_remove(idx);
        }
    }

    /// Swap two mind rows so the autonomy table follows the being rows during
    /// LOD compaction and death removal.
    pub fn swap(&mut self, a: usize, b: usize) {
        if a < self.ids.len() && b < self.ids.len() {
            self.ids.swap(a, b);
            self.minds.swap(a, b);
        }
    }

    /// Drop the last mind row to mirror `being_rows_pop!`.
    pub fn pop(&mut self) {
        self.ids.pop();
        self.minds.pop();
    }

    /// Keep the mind vector aligned after a world load, where `BeingsWorld`
    /// vectors are replaced without going through `push_being`.
    pub fn ensure_synced(
        &mut self,
        ids: &[u64],
        personalities: &[Personality],
        cultures: &[CultureStyle],
        seed: u64,
    ) {
        if self.ids.len() == ids.len() && self.ids.iter().eq(ids.iter()) {
            return;
        }
        let old_ids = std::mem::take(&mut self.ids);
        let old_minds = std::mem::take(&mut self.minds);
        self.ids.reserve(ids.len());
        self.minds.reserve(ids.len());
        for (i, id) in ids.iter().copied().enumerate() {
            let personality = personalities.get(i).copied().unwrap_or(Personality::Cautious);
            let culture = cultures
                .get(i)
                .copied()
                .unwrap_or(CultureStyle::Timberland);
            let mind = old_ids
                .iter()
                .position(|old| *old == id)
                .and_then(|old_idx| old_minds.get(old_idx).cloned())
                .unwrap_or_else(|| {
                    BeingMind::new(id, personality, culture, seed ^ id.wrapping_mul(0x2545_F491))
                });
            self.ids.push(id);
            self.minds.push(mind);
        }
    }

    pub fn tick(
        &mut self,
        idx: usize,
        sit: &Situation,
        dt_days: f32,
        day: f64,
    ) -> Intent {
        match self.minds.get_mut(idx) {
            Some(mind) => mind.tick(sit, dt_days, day),
            None => Intent {
                goal: Goal::Survive,
                action: Action::Forage,
                target: None,
                urgency: 1.0,
                aspiration: Aspiration::Steward,
            },
        }
    }

    /// Last plan, used by cognition LOD so distant beings keep acting while
    /// their mind refreshes less often.
    pub fn cached_intent(&self, idx: usize) -> Option<Intent> {
        self.minds.get(idx).map(|m| m.last_intent)
    }

    /// Replace the cached intention with the settlement-level decision. This
    /// keeps LOD reuse, save files and inspector views consistent with what
    /// the body will actually do; no new saved field is introduced.
    pub fn set_cached_intent(&mut self, idx: usize, intent: Intent) {
        if let Some(mind) = self.minds.get_mut(idx) {
            mind.last_intent = intent;
        }
    }

    /// Plan every due mind in parallel.
    ///
    /// Each [`BeingMind`] owns its bounded memory and its own private RNG
    /// stream, so `tick` touches no shared state. Applying those ticks in
    /// parallel is therefore bit-identical to the sequential loop; `None`
    /// rows keep their cached plan, exactly like `cached_intent`.
    pub fn plan_minds(
        &mut self,
        situations: &[Option<Situation>],
        dt_days: f32,
        day: f64,
    ) -> Vec<Intent> {
        let n = situations.len().min(self.minds.len());
        let mut out: Vec<Intent> = Vec::with_capacity(situations.len());
        out.par_extend(
            self.minds[..n]
                .par_iter_mut()
                .zip(situations[..n].par_iter())
                .map(|(mind, situation)| match situation {
                    Some(situation) => mind.tick(situation, dt_days, day),
                    None => mind.last_intent,
                }),
        );
        // Rows without a synced mind are unreachable in normal play (the
        // caller runs `ensure_synced` first); keep the old fallback anyway.
        for _ in n..situations.len() {
            out.push(Intent {
                goal: Goal::Survive,
                action: Action::Forage,
                target: None,
                urgency: 0.25,
                aspiration: Aspiration::Steward,
            });
        }
        out
    }

    pub fn record(&mut self, idx: usize, outcome: Outcome, day: f64, strength: f32) {
        self.counter.outcomes = self.counter.outcomes.saturating_add(1);
        if outcome.is_success(strength) {
            self.counter.successes = self.counter.successes.saturating_add(1);
        } else {
            self.counter.failures = self.counter.failures.saturating_add(1);
        }
        if outcome == Outcome::Explored {
            self.counter.explorations = self.counter.explorations.saturating_add(1);
        }
        if outcome == Outcome::Discovery {
            self.counter.discoveries = self.counter.discoveries.saturating_add(1);
        }
        if let Some(mind) = self.minds.get_mut(idx) {
            mind.record_outcome(outcome, day, strength);
        }
    }

    /// Cumulative real-outcome telemetry. `goal_switches` is summed from the
    /// minds because switches happen inside the per-mind plan update.
    pub fn report(&self) -> AutonomyReport {
        let mut report = self.counter;
        report.goal_switches = self
            .minds
            .iter()
            .map(|m| m.goal_switches as u64)
            .sum();
        report
    }

    /// Remembered affinity toward one specific citizen, 0 when never met.
    pub fn bond_with(&self, idx: usize, person_id: u64) -> f32 {
        self.minds
            .get(idx)
            .and_then(|m| {
                m.memory
                    .people
                    .iter()
                    .find(|p| p.id == person_id)
                    .map(|p| p.affinity)
            })
            .unwrap_or(0.0)
    }

    /// Bereavement: raising belonging need and family salience is a real state
    /// change, not a scripted mood token. Morale itself lives in the body layer.
    pub fn grieve(&mut self, idx: usize, day: f64, intensity: f32) {
        let Some(mind) = self.minds.get_mut(idx) else {
            return;
        };
        let i = intensity.clamp(0.0, 1.0);
        mind.needs.belonging = (mind.needs.belonging + 0.30 * i).min(1.0);
        mind.needs.esteem = (mind.needs.esteem - 0.10 * i).max(0.0);
        mind.needs.safety = (mind.needs.safety + 0.06 * i).min(1.0);
        mind.goals[Goal::Family.index()] =
            (mind.goals[Goal::Family.index()] + 0.06 * i).clamp(GOAL_MIN, GOAL_MAX);
        mind.last_day = mind.last_day.max(day);
        mind.update_aspiration();
    }

    /// Pass practiced skills to a child or surviving partner. Only role
    /// affinities are blended, so inheritance cannot clone history or memory.
    pub fn inherit_skills(&mut self, from: usize, to: usize, strength: f32) {
        if from == to || from >= self.minds.len() || to >= self.minds.len() {
            return;
        }
        let w = strength.clamp(0.0, 1.0) * 0.55;
        if w <= 0.0 {
            return;
        }
        let (lo, hi) = if from < to { (from, to) } else { (to, from) };
        let (left, right) = self.minds.split_at_mut(hi);
        let (source, heir) = if from < to {
            (&left[lo], &mut right[0])
        } else {
            (&right[0], &mut left[lo])
        };
        for (dst, src) in heir.role_affinity.iter_mut().zip(source.role_affinity.iter()) {
            *dst = (*dst * (1.0 - w) + *src * w).clamp(0.02, 1.80);
        }
        heir.ambition += (source.ambition - heir.ambition) * w * 0.25;
        heir.ambition = heir.ambition.clamp(0.0, 1.0);
        heir.update_aspiration();
    }

    pub fn remember_person(
        &mut self,
        idx: usize,
        person_id: u64,
        x: f32,
        y: f32,
        affinity: f32,
        day: f64,
    ) {
        if let Some(mind) = self.minds.get_mut(idx) {
            mind.memory
                .remember_person(person_id, x, y, affinity, day, Some(mind.current_goal));
        }
    }

    /// Transmit goals from teacher/role model `from` to learner `to`.
    pub fn transmit(&mut self, from: usize, to: usize, strength: f32) {
        if from == to || from >= self.minds.len() || to >= self.minds.len() {
            return;
        }
        let (lo, hi) = if from < to { (from, to) } else { (to, from) };
        let (left, right) = self.minds.split_at_mut(hi);
        let (teacher, learner) = if from < to {
            (&left[lo], &mut right[0])
        } else {
            (&right[0], &mut left[lo])
        };
        learner.absorb(teacher, strength);
    }

    /// Imitation with variable fidelity. `relationship` is 0..1 closeness and
    /// `skill_gap` is the model's advantage (positive when the teacher is much
    /// better). A close, admired, more-skilled model is copied faithfully; a
    /// distant or marginal one barely moves the learner.
    pub fn transmit_with(
        &mut self,
        from: usize,
        to: usize,
        strength: f32,
        relationship: f32,
        skill_gap: f32,
    ) {
        if from == to || from >= self.minds.len() || to >= self.minds.len() {
            return;
        }
        let attention = relationship.clamp(0.0, 1.0);
        let gap = skill_gap.clamp(-1.0, 1.0).max(0.0);
        let fidelity = (0.18 + 0.52 * attention + 0.22 * gap).clamp(0.05, 1.0);
        self.transmit(from, to, strength * fidelity);
    }

    pub fn observe_society(
        &mut self,
        idx: usize,
        approval: f32,
        hunger_ratio: f32,
        sick_ratio: f32,
        dt_days: f32,
    ) {
        if let Some(mind) = self.minds.get_mut(idx) {
            mind.observe_society(approval, hunger_ratio, sick_ratio, dt_days);
        }
    }

    pub fn aspiration(&self, idx: usize) -> Aspiration {
        self.minds
            .get(idx)
            .map(|m| m.aspiration)
            .unwrap_or(Aspiration::Steward)
    }

    pub fn goal_weight(&self, idx: usize, goal: Goal) -> f32 {
        self.minds
            .get(idx)
            .map(|m| m.goals[goal.index()])
            .unwrap_or(1.0)
    }

    pub fn ambition(&self, idx: usize) -> f32 {
        self.minds.get(idx).map(|m| m.ambition).unwrap_or(0.0)
    }

    pub fn leadership_score(&self, idx: usize) -> f32 {
        self.minds
            .get(idx)
            .map(|m| m.leadership_score())
            .unwrap_or(0.0)
    }

    pub fn preferred_role(&self, idx: usize) -> Option<CitizenRole> {
        self.minds.get(idx).map(|m| m.preferred_role())
    }

    pub fn role_score(&self, idx: usize, role: CitizenRole) -> f32 {
        self.minds
            .get(idx)
            .map(|m| m.role_score(role))
            .unwrap_or(0.0)
    }

    pub fn practice_role(&mut self, idx: usize, role: CitizenRole, amount: f32) {
        if let Some(mind) = self.minds.get_mut(idx) {
            mind.practice_role(role, amount);
        }
    }

    pub fn family_desire(
        &self,
        idx: usize,
        energy_frac: f32,
        food_security: f32,
        offspring: u32,
    ) -> Option<f32> {
        self.minds.get(idx).map(|m| {
            m.family_desire(
                energy_frac,
                food_security,
                m.strongest_bond(),
                offspring,
            )
        })
    }

    /// Same decision, but bonded to a real partner instead of the strongest
    /// remembered person. Used by birth logic that has a live partner.
    pub fn family_desire_with_partner(
        &self,
        idx: usize,
        energy_frac: f32,
        food_security: f32,
        partner_bond: f32,
        offspring: u32,
    ) -> Option<f32> {
        self.minds
            .get(idx)
            .map(|m| m.family_desire(energy_frac, food_security, partner_bond, offspring))
    }

    /// Cultural/aspiration contribution to the decision to have a child.
    pub fn pronatalism(&self, idx: usize, culture: CultureStyle) -> Option<f32> {
        self.minds.get(idx).map(|m| m.pronatalism(culture))
    }

    pub fn strongest_bond(&self, idx: usize) -> f32 {
        self.minds.get(idx).map(|m| m.strongest_bond()).unwrap_or(0.0)
    }

    pub fn grievance(&self, idx: usize) -> f32 {
        self.minds
            .get(idx)
            .map(|m| m.needs.grievance)
            .unwrap_or(0.0)
    }

    pub fn child_seed(&self, idx: usize) -> Option<MindSeed> {
        self.minds.get(idx).map(|m| m.child_seed())
    }

    pub fn plan_len(&self, idx: usize) -> usize {
        self.minds.get(idx).map(|m| m.plan.len()).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mind(personality: Personality) -> BeingMind {
        BeingMind::new(7, personality, CultureStyle::Timberland, 42)
    }

    fn stable_situation() -> Situation {
        Situation {
            energy_frac: 0.86,
            local_food: 0.70,
            danger: 0.0,
            health: 1.0,
            social_need: 0.20,
            wealth: 20.0,
            peer_wealth: 24.0,
            status: 0.55,
            age_frac: 0.18,
            ..Situation::default()
        }
    }

    #[test]
    fn survival_need_preempts_every_other_goal() {
        let mut m = mind(Personality::Curious);
        m.ambition = 0.9;
        m.goals = [1.0; GOAL_COUNT];
        m.goals[Goal::Explore.index()] = 2.4;
        let mut sit = stable_situation().with_home(10.0, 10.0);
        sit.frontier = Some((90.0, 90.0));
        assert_eq!(m.choose_goal(&sit), Goal::Explore);

        let starving = Situation {
            energy_frac: 0.08,
            danger: 0.0,
            ..sit
        };
        assert_eq!(m.choose_goal(&starving), Goal::Survive);
        let intent = m.tick(&starving, 0.5, 1.0);
        assert_eq!(intent.goal, Goal::Survive);
        assert!(matches!(intent.action, Action::Rest | Action::Forage));
    }

    #[test]
    fn goal_choice_changes_when_needs_change() {
        let mut m = mind(Personality::Social);
        let mut sit = stable_situation().with_school(64.0, 40.0, true);
        sit.social_need = 0.15;
        let before = m.tick(&sit, 0.5, 1.0).goal;
        assert_eq!(before, Goal::Learn);

        // A hungry, isolated agent should stop studying and look after itself
        // or its kin. The exact winner depends on needs, but it must change.
        let mut urgent = sit;
        urgent.energy_frac = 0.30;
        urgent.local_food = 0.05;
        urgent.social_need = 0.95;
        let after = m.tick(&urgent, 0.5, 1.1).goal;
        assert_ne!(before, after);
        assert!(matches!(after, Goal::Survive | Goal::Family));
    }

    #[test]
    fn ambition_makes_status_and_leadership_emerge() {
        let sit = Situation {
            status: 0.12,
            energy_frac: 0.90,
            local_food: 0.70,
            social_need: 0.10,
            ..Situation::default()
        };
        let mut low = mind(Personality::Brave);
        low.ambition = 0.05;
        low.goals = [1.0; GOAL_COUNT];
        let low_goal = low.choose_goal(&sit);

        let mut high = mind(Personality::Brave);
        high.ambition = 0.92;
        high.goals = [1.0; GOAL_COUNT];
        let high_goal = high.choose_goal(&sit);
        assert_eq!(high_goal, Goal::Status);
        assert_ne!(low_goal, Goal::Status);

        high.update_aspiration();
        assert!(matches!(
            high.aspiration,
            Aspiration::Leader | Aspiration::Revolutionary
        ));
        assert!(high.leadership_score() > low.leadership_score());
    }

    #[test]
    fn goal_weights_are_learned_from_outcomes() {
        let mut m = mind(Personality::Social);
        m.goals[Goal::Learn.index()] = 0.9;
        let learn_before = m.goals[Goal::Learn.index()];
        for day in 0..12 {
            m.record_outcome(Outcome::Studied, day as f64 * 2.0, 1.0);
        }
        assert!(m.goals[Goal::Learn.index()] > learn_before + 0.3);
        assert!(m.memory.events.len() <= MAX_EVENTS);

        // A learned scientist should prefer a school over idling at home.
        let sit = Situation {
            energy_frac: 0.86,
            social_need: 0.10,
            ..Situation::default()
        }
        .with_home(12.0, 12.0)
        .with_school(70.0, 50.0, false);
        assert_eq!(m.choose_goal(&sit), Goal::Learn);
        assert_eq!(m.preferred_role(), CitizenRole::Scholar);
    }

    #[test]
    fn goals_switch_on_real_outcomes() {
        let mut m = mind(Personality::Social);
        m.goals[Goal::Learn.index()] = 1.55;
        m.goals[Goal::Explore.index()] = 0.45;
        let studying = stable_situation()
            .with_home(12.0, 12.0)
            .with_school(70.0, 50.0, false);
        assert_eq!(m.tick(&studying, 0.5, 1.0).goal, Goal::Learn);

        // Many real explorations make the Explore goal pay off. Nothing here
        // is scripted: the weights move only because the outcomes happened.
        for day in 0..40 {
            m.record_outcome(Outcome::Explored, day as f64, 1.0);
        }
        assert!(m.goals[Goal::Explore.index()] > m.goals[Goal::Learn.index()]);

        let mut frontier = stable_situation().with_home(12.0, 12.0);
        frontier.school = None;
        frontier.frontier = Some((95.0, 95.0));
        let after = m.tick(&frontier, 4.0, 120.0).goal;
        assert_eq!(after, Goal::Explore, "learned exploration must win");
        assert!(m.goal_switches >= 1);
    }

    #[test]
    fn commitment_costs_stop_goal_flicker() {
        let mut m = mind(Personality::Curious);
        m.current_goal = Goal::Learn;
        m.goals = [GOAL_MIN; GOAL_COUNT];
        m.goals[Goal::Learn.index()] = 1.0;
        m.goals[Goal::Explore.index()] = 1.0;
        let mut sit = stable_situation().with_home(12.0, 12.0);
        sit.frontier = Some((95.0, 95.0));
        let base = m.goal_scores(&sit);
        assert!(base[Goal::Learn.index()] > 0.0 && base[Goal::Explore.index()] > 0.0);
        // Make Explore only just better than Learn.
        m.goals[Goal::Explore.index()] =
            (base[Goal::Learn.index()] + 0.05) / base[Goal::Explore.index()];
        assert_eq!(m.choose_goal(&sit), Goal::Explore);

        // An active plan adds a real switching cost: the barely-better
        // challenger no longer unseats the committed goal.
        m.plan.push(PlanStep {
            goal: Goal::Learn,
            action: Action::Study,
            target: None,
            expires: 99.0,
        });
        assert_eq!(m.choose_goal(&sit), Goal::Learn);
    }

    #[test]
    fn outcome_report_counts_only_real_events() {
        let mut system = AutonomySystem::new();
        system.push_being(
            1,
            Personality::Curious,
            CultureStyle::Timberland,
            42,
            None,
        );
        system.record(0, Outcome::Explored, 1.0, 1.0);
        system.record(0, Outcome::Discovery, 1.1, 1.0);
        system.record(0, Outcome::Failed, 1.2, -1.0);
        let report = system.report();
        assert_eq!(report.outcomes, 3);
        assert_eq!(report.successes, 2);
        assert_eq!(report.failures, 1);
        assert_eq!(report.explorations, 1);
        assert_eq!(report.discoveries, 1);
        assert_eq!(report.goal_switches, 0);
    }

    #[test]
    fn memory_decays_and_stays_bounded() {
        let mut m = mind(Personality::Curious);
        for day in 0..200 {
            m.memory
                .remember_place(PlaceKind::Food, day as f32, day as f32, 0.9, day as f64);
            m.memory
                .remember_person(day as u64, 1.0, 2.0, 0.9, day as f64, Some(Goal::Family));
            m.memory
                .record_event(day as f64, Outcome::Ate, 1.0);
        }
        assert!(m.memory.places.len() <= MAX_PLACES);
        assert!(m.memory.people.len() <= MAX_PEOPLE);
        assert!(m.memory.events.len() <= MAX_EVENTS);
        let before = m.memory.total_event_weight();
        m.memory.decay(200.0 + 30.0);
        assert!(m.memory.total_event_weight() < before);
        m.memory.decay(10_000.0);
        assert!(m.memory.events.is_empty());
        assert!(m.memory.places.is_empty());
        assert!(m.memory.people.is_empty());
    }

    #[test]
    fn high_speed_tick_is_bounded_and_does_not_diverge() {
        let mut m = mind(Personality::Brave);
        let sit = stable_situation()
            .with_home(15.0, 15.0)
            .with_school(40.0, 20.0, true)
            .with_work(30.0, 30.0);
        for i in 0..500 {
            // Deliberately absurd simulated dt and day jumps.
            m.memory.record_event(i as f64 * 50.0, Outcome::Explored, 1.0);
            m.memory
                .remember_person(i as u64, i as f32, i as f32, 0.5, i as f64 * 50.0, None);
            let intent = m.tick(&sit, 10_000.0, i as f64 * 50.0);
            assert!(intent.urgency.is_finite());
            assert!(m.plan.len() <= MAX_PLAN_STEPS);
            assert!(m.plan_step <= m.plan.len());
            assert!(m.goals.iter().all(|g| g.is_finite()));
            assert!(m.ambition.is_finite() && m.ambition <= 1.0);
            assert!(m.memory.places.len() <= MAX_PLACES);
            assert!(m.memory.people.len() <= MAX_PEOPLE);
            assert!(m.memory.events.len() <= MAX_EVENTS);
        }
        assert!(m.replans <= 500);
    }

    #[test]
    fn goals_and_ambition_spread_socially() {
        let mut teacher = mind(Personality::Industrious);
        teacher.goals[Goal::Status.index()] = 2.3;
        teacher.ambition = 0.85;
        teacher.aspiration = Aspiration::Leader;
        let mut learner = mind(Personality::Cautious);
        learner.goals[Goal::Status.index()] = 0.7;
        learner.ambition = 0.10;
        let status_before = learner.goals[Goal::Status.index()];
        let ambition_before = learner.ambition;
        learner.absorb(&teacher, 0.45);
        assert!(learner.goals[Goal::Status.index()] > status_before);
        assert!(learner.ambition > ambition_before);
        assert_eq!(learner.aspiration, Aspiration::Leader);
    }

    #[test]
    fn imitation_fidelity_scales_with_relationship_and_skill_gap() {
        let mut system = AutonomySystem::new();
        for id in 0..3u64 {
            system.push_being(
                id,
                Personality::Industrious,
                CultureStyle::Timberland,
                42 + id,
                None,
            );
        }
        {
            let teacher = system.mind_mut(0).unwrap();
            teacher.goals[Goal::Status.index()] = 2.4;
            teacher.ambition = 0.9;
        }
        for learner in 1..3 {
            let m = system.mind_mut(learner).unwrap();
            m.goals[Goal::Status.index()] = 0.6;
            m.ambition = 0.1;
        }
        // Distant, unimpressive model vs close, much more skilled model.
        system.transmit_with(0, 1, 0.6, 0.05, 0.0);
        system.transmit_with(0, 2, 0.6, 0.95, 0.9);
        let distant = system.goal_weight(1, Goal::Status);
        let close = system.goal_weight(2, Goal::Status);
        assert!(
            close > distant + 0.25,
            "close/high-skill imitation must be stronger: {distant} vs {close}"
        );
        assert!(system.ambition(2) > system.ambition(1));
    }

    #[test]
    fn oppression_can_turn_ambition_into_revolution() {
        let mut m = mind(Personality::Brave);
        m.ambition = 0.72;
        m.goals[Goal::Status.index()] = 1.35;
        for _ in 0..80 {
            m.observe_society(0.12, 0.70, 0.35, 0.5);
        }
        assert!(m.needs.grievance > 0.55);
        assert_eq!(m.aspiration, Aspiration::Revolutionary);

        let mut calm = mind(Personality::Cautious);
        calm.observe_society(0.95, 0.02, 0.02, 0.5);
        calm.update_aspiration();
        assert_ne!(calm.aspiration, Aspiration::Revolutionary);
    }

    #[test]
    fn child_seed_is_bounded_and_varied() {
        let mut parent = mind(Personality::Curious);
        parent.ambition = 0.8;
        parent.goals[Goal::Learn.index()] = 2.2;
        let seed = parent.child_seed();
        assert!(seed.goals.iter().all(|g| g.is_finite()));
        assert!(seed.ambition < parent.ambition);
        assert!(seed.ambition >= 0.0);
        let sibling = parent.child_seed();
        assert!(seed
            .goals
            .iter()
            .zip(sibling.goals.iter())
            .all(|(a, b)| a.is_finite() && b.is_finite()));
    }

    #[test]
    fn occupation_emerges_from_practice_not_a_fixed_cycle() {
        // Same personality and starting state: only real practice differs.
        let mut scholar = mind(Personality::Cautious);
        let mut builder = mind(Personality::Cautious);
        for _ in 0..40 {
            scholar.practice_role(CitizenRole::Scholar, 1.0);
        }
        for _ in 0..40 {
            builder.practice_role(CitizenRole::Builder, 1.0);
        }
        assert_eq!(scholar.preferred_role(), CitizenRole::Scholar);
        assert_eq!(builder.preferred_role(), CitizenRole::Builder);
        assert!(
            scholar.role_score(CitizenRole::Scholar)
                > scholar.role_score(CitizenRole::Builder)
        );
        assert!(
            builder.role_score(CitizenRole::Builder)
                > builder.role_score(CitizenRole::Scholar)
        );

        // A child inherits a disposition, not a locked caste.
        let seed = scholar.child_seed();
        let child = BeingMind::from_seed(
            99,
            Personality::Cautious,
            CultureStyle::Timberland,
            7,
            seed,
        );
        assert!(child.role_affinity.iter().all(|a| a.is_finite()));
        assert!(
            child.role_score(CitizenRole::Scholar)
                > child.role_score(CitizenRole::Builder)
        );
    }

    #[test]
    fn study_and_work_follow_learned_goal_weights() {
        let sit = stable_situation()
            .with_home(15.0, 15.0)
            .with_school(40.0, 20.0, true)
            .with_work(30.0, 30.0);

        let mut learner = mind(Personality::Curious);
        learner.goals = [1.0; GOAL_COUNT];
        learner.goals[Goal::Learn.index()] = 2.30;
        learner.goals[Goal::Wealth.index()] = 0.40;
        let intent = learner.tick(&sit, 0.5, 1.0);
        assert_eq!(intent.goal, Goal::Learn);
        assert_eq!(intent.action, Action::Study);

        let mut worker = mind(Personality::Industrious);
        worker.goals = [1.0; GOAL_COUNT];
        worker.goals[Goal::Wealth.index()] = 2.30;
        worker.goals[Goal::Learn.index()] = 0.40;
        let intent = worker.tick(&sit, 0.5, 1.0);
        assert_eq!(intent.goal, Goal::Wealth);
        assert_eq!(intent.action, Action::Work);
    }

    #[test]
    fn daily_routine_work_shift_beats_socialize() {
        assert!(work_window_open(0.0));
        assert!(work_window_open(0.90));
        assert!(!work_window_open(0.50));
        assert!(!work_window_open(f32::NAN));
        assert!((work_window_remaining(0.90) - 0.32).abs() < 1e-5);
        assert_eq!(work_window_remaining(0.50), 0.0);

        let mut m = mind(Personality::Social);
        m.goals = [1.0; GOAL_COUNT];
        m.goals[Goal::Family.index()] = 2.4;
        m.needs.belonging = 0.95;
        let sit = Situation {
            social_need: 0.95,
            day_phase: 0.10,
            ..stable_situation()
        }
        .with_home(15.0, 15.0)
        .with_work(40.0, 20.0)
        .with_work_window(true);
        let intent = m.tick(&sit, 0.5, 1.0);
        assert_eq!(
            intent.action,
            Action::Work,
            "a real shift must outrank an urgent wish to socialise"
        );
        assert_eq!(intent.target, Some((40.0, 20.0)));
    }

    #[test]
    fn daily_routine_free_time_can_still_socialize() {
        let mut m = mind(Personality::Social);
        m.goals = [0.35; GOAL_COUNT];
        m.goals[Goal::Learn.index()] = 2.6;
        let mut sit = Situation {
            social_need: 0.95,
            day_phase: 0.50,
            ..stable_situation()
        };
        sit.kin_target = Some((15.0, 15.0));
        let intent = m.tick(&sit, 0.5, 1.0);
        assert_eq!(
            intent.action,
            Action::Socialize,
            "free time must remain available for social life"
        );
        assert_eq!(intent.target, Some((15.0, 15.0)));
    }

    #[test]
    fn family_goal_uses_real_partner_and_living_children() {
        let mut m = mind(Personality::Social);
        m.goals = [1.0; GOAL_COUNT];
        let base = stable_situation();
        let base_score = m.goal_scores(&base)[Goal::Family.index()];

        let mut bonded = base;
        bonded.has_partner = true;
        bonded.partner_bond = 0.90;
        bonded.offspring = 2;
        bonded.kin_nearby = 2;
        let bonded_score = m.goal_scores(&bonded)[Goal::Family.index()];
        assert!(
            bonded_score > base_score,
            "real partner/children must raise the Family goal ({base_score} -> {bonded_score})"
        );

        // The desire function consumes the real remembered partner bond.
        let high = m.family_desire(0.9, 0.9, 0.9, 0);
        let low = m.family_desire(0.9, 0.9, 0.0, 0);
        assert!(high > low);
    }

    #[test]
    fn culture_and_family_goal_raise_pronatalism() {
        let mut m = mind(Personality::Social);
        m.goals = [1.0; GOAL_COUNT];
        m.aspiration = Aspiration::Scientist;
        let low = m.pronatalism(CultureStyle::Sunstone);

        m.goals[Goal::Family.index()] = 2.0;
        let high_goal = m.pronatalism(CultureStyle::Sunstone);
        assert!(
            high_goal > low,
            "Family goal must raise cultural pronatalism ({low} -> {high_goal})"
        );

        m.aspiration = Aspiration::Steward;
        let steward = m.pronatalism(CultureStyle::Verdant);
        assert!(
            steward > high_goal,
            "child-friendly aspiration/culture must raise it further ({high_goal} -> {steward})"
        );

        // Bounded: culture can nudge, never guarantee, a birth.
        assert!((-0.40..=0.60).contains(&steward));
    }

    #[test]
    fn grief_and_skill_inheritance_are_real_and_bounded() {
        let mut sys = AutonomySystem::new();
        sys.push_being(1, Personality::Industrious, CultureStyle::Timberland, 1, None);
        sys.push_being(2, Personality::Curious, CultureStyle::Timberland, 2, None);
        {
            let parent = sys.mind_mut(0).unwrap();
            parent.role_affinity = [1.60; ROLE_COUNT];
            parent.ambition = 0.80;
        }
        let before = sys
            .mind(1)
            .unwrap()
            .role_affinity
            .iter()
            .copied()
            .sum::<f32>();
        let belonging_before = sys.mind(1).unwrap().needs.belonging;
        let family_before = sys.mind(1).unwrap().goals[Goal::Family.index()];

        sys.inherit_skills(0, 1, 1.0);
        let after = sys
            .mind(1)
            .unwrap()
            .role_affinity
            .iter()
            .copied()
            .sum::<f32>();
        assert!(after > before, "child should learn practiced roles");
        assert!(
            sys.mind(1)
                .unwrap()
                .role_affinity
                .iter()
                .all(|a| *a <= 1.80),
            "inheritance must respect the skill cap"
        );

        sys.grieve(1, 10.0, 1.0);
        let child = sys.mind(1).unwrap();
        assert!(child.needs.belonging > belonging_before);
        assert!(child.goals[Goal::Family.index()] > family_before);
    }
}
