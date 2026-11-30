//! Need-driven experimentation and emergent organic invention.
//!
//! This module is deliberately *not* a technology tree. It models what an
//! individual does when a real problem presses on them: try something, observe
//! whether it worked, and remember the outcome. A fire that will not light, a
//! hunger that gathering cannot satisfy, a cut that will not stop bleeding —
//! each raises the chance that the individual experiments with a related
//! activity.
//!
//! Only the six *organic* skills can ever be produced here. Writing,
//! mathematics, metallurgy, computing and rocketry are institutional
//! technologies: they only exist when the tribe's [`crate::sim::tech::TechState`]
//! completes the corresponding DAG node with its schools, laboratories,
//! workshops, literacy and industrial base. `Experiment::target` therefore
//! returns an organic [`Discovery`] for every variant, and the tech layer is
//! never touched by this module.
//!
//! Everything is bounded: one trial per being per tick, a small fixed set of
//! preferred experiments per need, a bounded demonstration buffer, and a
//! per-mind RNG seeded from the citizen id, so a replay with the same seed
//! yields the same inventors.

use crate::sim::brain::Discovery;
use std::collections::HashMap;

/// How many distinct physical activities can be practised.
pub const N_ACTIVITIES: usize = 7;

/// A bounded trial buffer for observed demonstrations. Teachers publish a
/// demonstration; learners within range can copy the skill, and only then.
pub const MAX_DEMOS: usize = 48;
pub const DEMO_RADIUS: f32 = 11.0;
pub const DEMO_DAYS: f32 = 3.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Experiment {
    /// Strike sparks / tend an ember. Leads to controlled Fire.
    Kindling = 0,
    /// Shape flakes from stone. Leads to Flint Tools.
    Knapping = 1,
    /// Raise a windbreak or hut. Leads to Shelter Craft (needs tools).
    Shelter = 2,
    /// Seed, tend and store plants. Leads to Agriculture (needs fire+tools).
    Cultivation = 3,
    /// Search out edible plants and small game. Practice, not a new node.
    Foraging = 4,
    /// Identify and prepare healing plants. Leads to Herbalism (needs fire).
    Herbalism = 5,
    /// Cut and fit stone. Leads to Masonry (needs agriculture).
    Stonework = 6,
}

impl Experiment {
    pub const ALL: [Experiment; N_ACTIVITIES] = [
        Experiment::Kindling,
        Experiment::Knapping,
        Experiment::Shelter,
        Experiment::Cultivation,
        Experiment::Foraging,
        Experiment::Herbalism,
        Experiment::Stonework,
    ];

    pub const fn index(self) -> usize {
        self as usize
    }

    /// The organic discovery this activity can eventually yield. Only organic
    /// bits are reachable; institutional nodes are never returned here.
    pub fn target(self) -> Discovery {
        match self {
            Experiment::Kindling => Discovery::Fire,
            Experiment::Knapping => Discovery::FlintTools,
            Experiment::Shelter => Discovery::ShelterCraft,
            Experiment::Cultivation => Discovery::Agriculture,
            Experiment::Foraging => Discovery::Agriculture,
            Experiment::Herbalism => Discovery::Herbalism,
            Experiment::Stonework => Discovery::Masonry,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Experiment::Kindling => "fire-making",
            Experiment::Knapping => "stone knapping",
            Experiment::Shelter => "shelter building",
            Experiment::Cultivation => "plant cultivation",
            Experiment::Foraging => "foraging",
            Experiment::Herbalism => "herb trial",
            Experiment::Stonework => "stone fitting",
        }
    }

    /// Materials consumed by one trial. A failed trial wastes them; success
    /// also consumes them. Foraging and kindling are nearly free.
    pub fn material_cost(self) -> f32 {
        match self {
            Experiment::Kindling => 0.10,
            Experiment::Knapping => 0.40,
            Experiment::Shelter => 0.60,
            Experiment::Cultivation => 0.20,
            Experiment::Foraging => 0.00,
            Experiment::Herbalism => 0.10,
            Experiment::Stonework => 0.80,
        }
    }

    /// Probability that a failed trial hurts the experimenter.
    pub fn injury_risk(self) -> f32 {
        match self {
            Experiment::Kindling => 0.10,
            Experiment::Knapping => 0.05,
            Experiment::Shelter => 0.04,
            Experiment::Cultivation => 0.02,
            Experiment::Foraging => 0.03,
            Experiment::Herbalism => 0.035,
            Experiment::Stonework => 0.08,
        }
    }

    /// Injury kind produced by a mishap, for the caller's injury layer.
    pub fn injury_type(self) -> u8 {
        match self {
            Experiment::Kindling => 0,
            Experiment::Herbalism => 1,
            Experiment::Cultivation | Experiment::Foraging | Experiment::Knapping => 2,
            Experiment::Stonework | Experiment::Shelter => 3,
        }
    }
}

/// The problem an individual is currently facing. It biases which activities
/// are tried; it is never a timer or a scripted unlock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Need {
    Hunger,
    Cold,
    Injury,
    Predator,
    HardMaterial,
    FailedTask,
}

const HUNGER_PREFS: &[Experiment] = &[Experiment::Foraging, Experiment::Cultivation];
const COLD_PREFS: &[Experiment] = &[Experiment::Kindling, Experiment::Shelter];
const INJURY_PREFS: &[Experiment] = &[Experiment::Herbalism, Experiment::Foraging];
const PREDATOR_PREFS: &[Experiment] = &[Experiment::Kindling, Experiment::Knapping];
const HARD_MAT_PREFS: &[Experiment] = &[Experiment::Knapping, Experiment::Stonework];
const FAILED_PREFS: &[Experiment] = &[
    Experiment::Knapping,
    Experiment::Shelter,
    Experiment::Stonework,
];

impl Need {
    pub fn preferences(self) -> &'static [Experiment] {
        match self {
            Need::Hunger => HUNGER_PREFS,
            Need::Cold => COLD_PREFS,
            Need::Injury => INJURY_PREFS,
            Need::Predator => PREDATOR_PREFS,
            Need::HardMaterial => HARD_MAT_PREFS,
            Need::FailedTask => FAILED_PREFS,
        }
    }

    pub fn urgency(self) -> f32 {
        match self {
            Need::Hunger => 1.50,
            Need::Cold => 1.40,
            Need::Injury => 1.35,
            Need::Predator => 1.60,
            Need::HardMaterial => 1.15,
            Need::FailedTask => 0.80,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Need::Hunger => "hunger",
            Need::Cold => "cold",
            Need::Injury => "injury",
            Need::Predator => "predator",
            Need::HardMaterial => "hard material",
            Need::FailedTask => "a failed task",
        }
    }
}

/// Read-only situation handed to the experimentation model. Everything is
/// copied so the model never borrows the world.
#[derive(Clone, Copy, Debug)]
pub struct ExperimentContext {
    pub knowledge: u16,
    pub need: Need,
    /// 0..1, scales trial probability slightly.
    pub energy_frac: f32,
    /// Materials physically available to spend on a trial.
    pub materials: f32,
    /// Personality-derived curiosity multiplier (roughly 0.6..1.8).
    pub curiosity: f32,
    /// Neural complexity: a richer brain can generalise an experiment.
    pub brain_complexity: f32,
    pub dt_days: f32,
}

/// What one trial produced. The caller applies the physical consequences.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExperimentOutcome {
    pub experiment: Option<Experiment>,
    pub success: bool,
    pub discovery: Option<Discovery>,
    pub materials_spent: f32,
    pub energy_cost: f32,
    pub injury_severity: f32,
    pub competence_gain: f32,
    pub variant_up: bool,
}

impl ExperimentOutcome {
    pub fn attempted(&self) -> bool {
        self.experiment.is_some()
    }
}

#[inline]
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn unit(state: &mut u64) -> f32 {
    let v = splitmix(state) >> 40;
    v as f32 / (1u64 << 24) as f32
}

/// Clamp an untrusted restored float into `0.0..=max`, substituting `fallback`
/// for NaN/inf so a corrupt checkpoint cannot poison learning.
#[inline]
fn clamp_unit(v: f32, max: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, max)
    } else {
        fallback
    }
}

/// Serialized subset of one experimental mind (v9). The live struct keeps a
/// private RNG that is re-derived on restore.
pub(crate) struct InnovationRestore {
    pub propensity: [f32; N_ACTIVITIES],
    pub competence: [f32; N_ACTIVITIES],
    pub futility: [f32; N_ACTIVITIES],
    pub variant: [u8; N_ACTIVITIES],
    pub cooldown_days: f32,
    pub attempts: u32,
    pub failures: u32,
    pub discoveries: u32,
}

fn discovery_from_bit(bit: u16) -> Option<Discovery> {
    Discovery::ALL
        .iter()
        .copied()
        .find(|d| (*d as u16) == bit)
}

/// One citizen's learned relationship with each activity.
#[derive(Clone, Debug)]
pub struct ExperimentalMind {
    /// How strongly this individual is drawn to repeat an activity.
    pub propensity: [f32; N_ACTIVITIES],
    /// Repeated successful practice. Raises success and breakthrough odds and
    /// unlocks better variants of the same activity.
    pub competence: [f32; N_ACTIVITIES],
    /// Accumulated failure pressure. Damps trial probability, so the same
    /// broken idea is not retried forever.
    pub futility: [f32; N_ACTIVITIES],
    /// 0, 1 or 2: a mastered "better variant" of the activity.
    pub variant: [u8; N_ACTIVITIES],
    pub cooldown_days: f32,
    pub attempts: u32,
    pub failures: u32,
    pub discoveries: u32,
    rng: u64,
}

impl ExperimentalMind {
    pub fn new(id: u64, seed: u64) -> Self {
        let mut rng = id
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ seed
            ^ 0xC2B2_AE3D_27D4_EB4F;
        // Warm every activity with a little intrinsic curiosity so the first
        // trial is not stuck at exactly zero.
        let mut propensity = [0.0; N_ACTIVITIES];
        for p in &mut propensity {
            *p = unit(&mut rng) * 0.25;
        }
        Self {
            propensity,
            competence: [0.0; N_ACTIVITIES],
            futility: [0.0; N_ACTIVITIES],
            variant: [0; N_ACTIVITIES],
            cooldown_days: 0.0,
            attempts: 0,
            failures: 0,
            discoveries: 0,
            rng,
        }
    }

    /// Rebuild a mind from checkpointed learning. Only the slow-changing,
    /// learned state is restored; the trial RNG is re-derived from the stable
    /// citizen id and world seed so a load cannot desynchronise simulation
    /// randomness.
    pub(crate) fn restore(id: u64, seed: u64, state: InnovationRestore) -> Self {
        let mut mind = Self::new(id, seed);
        for i in 0..N_ACTIVITIES {
            mind.propensity[i] = clamp_unit(state.propensity[i], 2.0, 0.0);
            mind.competence[i] = clamp_unit(state.competence[i], 1.0, 0.0);
            mind.futility[i] = clamp_unit(state.futility[i], 8.0, 0.0);
            mind.variant[i] = state.variant[i].min(2);
        }
        mind.cooldown_days = clamp_unit(state.cooldown_days, 30.0, 0.0);
        mind.attempts = state.attempts;
        mind.failures = state.failures;
        mind.discoveries = state.discoveries;
        mind
    }

    /// Probability that this mind attempts `exp` this tick. Exposed so tests
    /// and telemetry can observe diminishing returns directly.
    pub fn trial_chance(&self, exp: Experiment, need: Need, curiosity: f32, dt_days: f32) -> f32 {
        if self.cooldown_days > 0.0 {
            return 0.0;
        }
        let e = exp.index();
        let pref = need
            .preferences()
            .iter()
            .any(|p| *p == exp);
        if !pref {
            return 0.0;
        }
        let base = 0.013
            * need.urgency()
            * curiosity.clamp(0.4, 2.2)
            * (0.60 + 0.80 * self.propensity[e])
            * dt_days.max(0.05);
        let damp = 1.0 / (1.0 + self.futility[e] * 0.90);
        (base * damp).clamp(0.0, 0.20)
    }

    /// Register the result of one trial. Failures raise futility and impose a
    /// cooldown; successes raise competence, unlock variants and restore
    /// propensity. Both paths advance competence a little: failure teaches.
    pub fn record_outcome(&mut self, exp: Experiment, success: bool) {
        let e = exp.index();
        self.attempts = self.attempts.saturating_add(1);
        let risk = exp.injury_risk();
        if success {
            let c = self.competence[e];
            self.competence[e] = (c + 0.022 + 0.012 * (1.0 - c)).min(1.0);
            self.futility[e] = (self.futility[e] - 0.50).max(0.0);
            self.propensity[e] = (self.propensity[e] + 0.08).min(2.0);
            self.cooldown_days = self.cooldown_days.max(0.05 + risk * 0.15);
            let c = self.competence[e];
            if c >= 0.65 {
                self.variant[e] = 2;
            } else if c >= 0.30 {
                self.variant[e] = self.variant[e].max(1);
            }
        } else {
            self.failures = self.failures.saturating_add(1);
            self.competence[e] = (self.competence[e] + 0.004).min(0.50);
            self.futility[e] = (self.futility[e] + 0.50 + risk).min(8.0);
            self.propensity[e] = (self.propensity[e] - 0.02).max(0.0);
            self.cooldown_days = self.cooldown_days.max(0.30 + risk * 1.20);
        }
    }

    /// Time passes: failure pressure and cooldowns cool down. This is why a
    /// bad idea can be revisited much later, but not hammered every tick.
    pub fn decay(&mut self, days: f32) {
        if days <= 0.0 || !days.is_finite() {
            return;
        }
        self.cooldown_days = (self.cooldown_days - days).max(0.0);
        for f in &mut self.futility {
            *f = (*f - 0.03 * days).max(0.0);
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Demo {
    x: f32,
    y: f32,
    bit: u16,
    expires: f32,
}

/// Demo cells are much larger than `DEMO_RADIUS`, so a 3x3 neighborhood always
/// covers every visible demonstration.
const DEMO_CELL: f32 = 16.0;

#[inline]
fn demo_cell(x: f32, y: f32) -> (i32, i32) {
    ((x / DEMO_CELL).floor() as i32, (y / DEMO_CELL).floor() as i32)
}

/// Owns one [`ExperimentalMind`] per living being plus the bounded buffer of
/// demonstrations currently visible in the world.
#[derive(Clone, Debug)]
pub struct InnovationSystem {
    ids: Vec<u64>,
    minds: Vec<ExperimentalMind>,
    demos: Vec<Demo>,
    /// Coarse per-tick index of demos so `observe` does not scan all
    /// `MAX_DEMOS` records for every citizen.
    demo_grid: HashMap<(i32, i32), Vec<u16>>,
    rng: u64,
    seed: u64,
    pub total_attempts: u64,
    pub total_failures: u64,
    pub total_discoveries: u64,
    pub total_demonstrations: u64,
    /// Successes on a target whose prerequisites were already known. A zero
    /// value over a long run means citizens are practising skills whose
    /// prerequisites have not emerged yet.
    pub total_reachable_successes: u64,
}

impl InnovationSystem {
    pub fn new(seed: u64) -> Self {
        Self {
            ids: Vec::new(),
            minds: Vec::new(),
            demos: Vec::new(),
            demo_grid: HashMap::new(),
            rng: seed ^ 0xD1B5_4A32_D192_ED03,
            seed,
            total_attempts: 0,
            total_failures: 0,
            total_discoveries: 0,
            total_demonstrations: 0,
            total_reachable_successes: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.minds.len()
    }

    /// Stable citizen ids for each mind row, in row order.
    pub fn ids(&self) -> &[u64] {
        &self.ids
    }

    pub fn is_empty(&self) -> bool {
        self.minds.is_empty()
    }

    pub fn mind(&self, idx: usize) -> Option<&ExperimentalMind> {
        self.minds.get(idx)
    }

    pub fn mind_mut(&mut self, idx: usize) -> Option<&mut ExperimentalMind> {
        self.minds.get_mut(idx)
    }

    pub fn push_being(&mut self, id: u64) {
        self.ids.push(id);
        self.minds.push(ExperimentalMind::new(id, self.seed));
    }

    /// Install a mind loaded from a checkpoint. Rows are reconciled with the
    /// living being list by `ensure_synced` immediately afterwards.
    pub(crate) fn push_restored(&mut self, id: u64, state: InnovationRestore) {
        self.ids.push(id);
        self.minds.push(ExperimentalMind::restore(id, self.seed, state));
    }

    pub(crate) fn clear(&mut self) {
        self.ids.clear();
        self.minds.clear();
    }

    pub fn swap(&mut self, a: usize, b: usize) {
        if a < self.minds.len() && b < self.minds.len() {
            self.ids.swap(a, b);
            self.minds.swap(a, b);
        }
    }

    pub fn pop(&mut self) {
        self.ids.pop();
        self.minds.pop();
    }

    /// Keep minds aligned by stable citizen id after a world load, where the
    /// being rows are replaced wholesale without calling `push_being`.
    pub fn ensure_synced(&mut self, ids: &[u64]) {
        if self.ids.len() == ids.len() && self.ids.iter().eq(ids.iter()) {
            return;
        }
        let old_ids = std::mem::take(&mut self.ids);
        let old_minds = std::mem::take(&mut self.minds);
        self.ids.reserve(ids.len());
        self.minds.reserve(ids.len());
        for id in ids.iter().copied() {
            let mind = old_ids
                .iter()
                .position(|old| *old == id)
                .and_then(|old_idx| old_minds.get(old_idx).cloned())
                .unwrap_or_else(|| ExperimentalMind::new(id, self.seed));
            self.ids.push(id);
            self.minds.push(mind);
        }
    }

    /// Run at most one need-driven trial for `idx`. Returns the physical
    /// consequences for the caller to apply; the model itself never mutates
    /// discoveries, inventories or health.
    pub fn tick(&mut self, idx: usize, ctx: &ExperimentContext) -> ExperimentOutcome {
        let mut out = ExperimentOutcome::default();
        let Some(mind) = self.minds.get_mut(idx) else {
            return out;
        };
        let dt = if ctx.dt_days.is_finite() {
            ctx.dt_days.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if dt <= 0.0 {
            return out;
        }
        mind.decay(dt);

        let prefs = ctx.need.preferences();
        if prefs.is_empty() {
            return out;
        }
        // Weighted choice among the need's preferred activities: practised
        // activities attract more practice, but the need always has a say.
        let pick = {
            let mut weights = [0.0f32; 2];
            let n = prefs.len().min(2);
            let mut total = 0.0;
            for (k, exp) in prefs.iter().take(n).enumerate() {
                weights[k] = 1.0 + mind.propensity[exp.index()];
                total += weights[k];
            }
            let mut roll = unit(&mut mind.rng) * total.max(0.001);
            let mut chosen = prefs[0];
            for (k, exp) in prefs.iter().take(n).enumerate() {
                if roll <= weights[k] {
                    chosen = *exp;
                    break;
                }
                roll -= weights[k];
            }
            debug_assert!((chosen as usize) < N_ACTIVITIES);
            chosen
        };

        let chance = mind.trial_chance(pick, ctx.need, ctx.curiosity, dt);
        if chance <= 0.0 || unit(&mut mind.rng) >= chance {
            return out;
        }

        let exp = pick;
        let e = exp.index();
        let target = exp.target();
        let knowledge = ctx.knowledge;
        let prereqs_met = (knowledge & target.prereq_mask()) == target.prereq_mask();
        let unknown = (knowledge & (target as u16)) == 0;
        let can_breakthrough = unknown && prereqs_met;

        let mat_cost = exp.material_cost();
        let materials_spent = ctx.materials.max(0.0).min(mat_cost);
        let short_on_material = materials_spent + 1e-4 < mat_cost;

        let competence = mind.competence[e];
        let variant = mind.variant[e] as f32;
        let energy = ctx.energy_frac.clamp(0.0, 1.0);
        let brain = (0.85 + 0.15 * ctx.brain_complexity.clamp(0.0, 3.0)).min(1.30);
        let mut success_p = (0.20 + 0.50 * competence + 0.08 * variant)
            * (0.55 + 0.45 * energy)
            * brain;
        if short_on_material {
            success_p *= 0.55;
        }
        let success = unit(&mut mind.rng) < success_p.clamp(0.0, 0.95);

        let variant_before = mind.variant[e];
        mind.record_outcome(exp, success);
        let variant_up = mind.variant[e] > variant_before;

        let mut discovery = None;
        if success && can_breakthrough {
            self.total_reachable_successes = self.total_reachable_successes.saturating_add(1);
            // Practice raises the odds, but a first lucky success can also be
            // the breakthrough. There is no guaranteed progress: the roll is
            // small and most trials still teach nothing new.
            let breakthrough = (0.015 + 0.45 * competence).clamp(0.0, 0.55);
            if unit(&mut mind.rng) < breakthrough {
                discovery = Some(target);
                mind.discoveries = mind.discoveries.saturating_add(1);
                self.total_discoveries = self.total_discoveries.saturating_add(1);
            }
        }

        let injury_severity = if !success {
            let mitig = 1.0 - competence * 0.60;
            if unit(&mut mind.rng) < exp.injury_risk() * mitig {
                0.05 + unit(&mut mind.rng) * 0.22
            } else {
                0.0
            }
        } else {
            0.0
        };

        self.total_attempts = self.total_attempts.saturating_add(1);
        if !success {
            self.total_failures = self.total_failures.saturating_add(1);
        }

        out.experiment = Some(exp);
        out.success = success;
        out.discovery = discovery;
        out.materials_spent = materials_spent;
        out.energy_cost = 0.35 + exp.injury_risk() * 3.0;
        out.injury_severity = injury_severity;
        out.competence_gain = if success {
            0.022 + 0.012 * (1.0 - competence)
        } else {
            0.004
        };
        out.variant_up = variant_up;
        out
    }

    /// Publish a demonstration of `discovery` at a world position. Repeated
    /// publications of the same skill in the same place are folded together,
    /// and the buffer is hard-capped so high-speed simulation stays bounded.
    /// Returns `true` when a new demonstration was actually recorded.
    pub fn publish_demo(
        &mut self,
        x: f32,
        y: f32,
        discovery: Discovery,
        day: f32,
        radius: f32,
    ) -> bool {
        let bit = discovery as u16;
        let r2 = (radius.max(1.0) * 0.5).powi(2);
        if self
            .demos
            .iter()
            .any(|d| d.bit == bit && (d.x - x).powi(2) + (d.y - y).powi(2) <= r2)
        {
            return false;
        }
        let evicted = self.demos.len() >= MAX_DEMOS;
        if evicted {
            self.demos.remove(0);
        }
        let index = self.demos.len() as u16;
        self.demos.push(Demo {
            x,
            y,
            bit,
            expires: day + DEMO_DAYS,
        });
        if evicted {
            // Removing the oldest row shifts every index.
            self.rebuild_demo_grid();
        } else {
            self.demo_grid
                .entry(demo_cell(x, y))
                .or_default()
                .push(index);
        }
        self.total_demonstrations = self.total_demonstrations.saturating_add(1);
        true
    }

    fn rebuild_demo_grid(&mut self) {
        self.demo_grid.clear();
        for (index, demo) in self.demos.iter().enumerate() {
            self.demo_grid
                .entry(demo_cell(demo.x, demo.y))
                .or_default()
                .push(index as u16);
        }
    }

    /// An observer at `(x, y)` may copy a demonstrated skill. Nothing spreads
    /// without a live demonstration: absent a demo in range, this returns
    /// `None` no matter how much the observer wants to learn. Prerequisites
    /// are still enforced, so a demo of masonry cannot skip agriculture.
    pub fn observe(
        &mut self,
        x: f32,
        y: f32,
        day: f32,
        knowledge: u16,
        dt_days: f32,
    ) -> Option<Discovery> {
        if self.demos.is_empty() {
            return None;
        }
        let dt = dt_days.clamp(0.0, 1.0);
        if dt <= 0.0 {
            return None;
        }
        let r2 = DEMO_RADIUS * DEMO_RADIUS;
        let mut candidate: Option<(f32, Discovery)> = None;
        let (cx, cy) = demo_cell(x, y);
        for oy in -1..=1 {
            for ox in -1..=1 {
                let Some(bucket) = self.demo_grid.get(&(cx + ox, cy + oy)) else {
                    continue;
                };
                for &index in bucket {
                    let Some(demo) = self.demos.get(index as usize) else {
                        continue;
                    };
                    // `expire_demos` rebuilds the grid once per tick. A demo
                    // can still expire inside a long tick, so keep the cheap
                    // guard here instead of retaining the whole buffer for
                    // every observer.
                    if demo.expires <= day || (knowledge & demo.bit) != 0 {
                        continue;
                    }
                    let Some(disc) = discovery_from_bit(demo.bit) else {
                        continue;
                    };
                    if (knowledge & disc.prereq_mask()) != disc.prereq_mask() {
                        continue;
                    }
                    let dx = demo.x - x;
                    let dy = demo.y - y;
                    let d2 = dx * dx + dy * dy;
                    if d2 > r2 {
                        continue;
                    }
                    if candidate.map(|(best, _)| d2 < best).unwrap_or(true) {
                        candidate = Some((d2, disc));
                    }
                }
            }
        }
        let (d2, disc) = candidate?;
        let proximity = 1.0 - (d2.sqrt() / DEMO_RADIUS).clamp(0.0, 1.0);
        let chance = (0.45 * dt * (0.30 + 0.70 * proximity)).clamp(0.0, 0.30);
        if unit(&mut self.rng) < chance {
            Some(disc)
        } else {
            None
        }
    }

    /// Expire demonstrations that are older than their lifetime. Called once
    /// per step so the buffer cannot grow during a pause.
    pub fn expire_demos(&mut self, day: f32) {
        self.demos.retain(|d| d.expires > day);
        self.rebuild_demo_grid();
    }

    pub fn active_demos(&self) -> usize {
        self.demos.len()
    }

    #[cfg(test)]
    fn decay_all(&mut self, days: f32) {
        for mind in &mut self.minds {
            mind.decay(days);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::tech::{TechContext, TechId, TechState};

    fn ctx(need: Need, knowledge: u16, materials: f32, curiosity: f32) -> ExperimentContext {
        ExperimentContext {
            knowledge,
            need,
            energy_frac: 1.0,
            materials,
            curiosity,
            brain_complexity: 1.0,
            dt_days: 0.45,
        }
    }

    fn organic_mask() -> u16 {
        Discovery::ALL
            .iter()
            .filter(|d| d.is_organic())
            .fold(0u16, |mask, d| mask | (*d as u16))
    }

    #[test]
    fn need_driven_experimentation_yields_first_organic_discovery() {
        let mut sys = InnovationSystem::new(7);
        sys.push_being(42);
        let c = ctx(Need::Cold, 0, 5.0, 1.6);
        let mut found = None;
        for _ in 0..200_000 {
            let out = sys.tick(0, &c);
            if let Some(d) = out.discovery {
                found = Some(d);
                break;
            }
        }
        let d = found.expect("a cold, curious individual should eventually make fire");
        assert!(d.is_organic(), "solo invention produced non-organic {:?}", d);
        assert_eq!(d, Discovery::Fire);
        assert!(sys.total_attempts > 0);
    }

    #[test]
    fn repeated_failures_diminish_further_attempts() {
        let mut sys = InnovationSystem::new(11);
        sys.push_being(7);
        let before = sys
            .mind(0)
            .unwrap()
            .trial_chance(Experiment::Kindling, Need::Cold, 1.5, 0.45);
        assert!(before > 0.0);
        for _ in 0..8 {
            sys.mind_mut(0)
                .unwrap()
                .record_outcome(Experiment::Kindling, false);
        }
        let after = sys
            .mind(0)
            .unwrap()
            .trial_chance(Experiment::Kindling, Need::Cold, 1.5, 0.45);
        assert!(
            after < before * 0.5,
            "failures must damp further attempts: before={before}, after={after}"
        );
        assert!(sys.mind(0).unwrap().cooldown_days > 0.0);
        sys.decay_all(30.0);
        let recovered = sys
            .mind(0)
            .unwrap()
            .trial_chance(Experiment::Kindling, Need::Cold, 1.5, 0.45);
        assert!(recovered > after, "failure pressure should cool over time");
        assert!(recovered <= before);
    }

    #[test]
    fn solo_experimentation_cannot_invent_institutional_tech() {
        let needs = [
            Need::Hunger,
            Need::Cold,
            Need::Injury,
            Need::Predator,
            Need::HardMaterial,
            Need::FailedTask,
        ];
        let organic = organic_mask();
        let mut learned = 0u16;
        let mut sys = InnovationSystem::new(99);
        for id in 0..24 {
            sys.push_being(id);
        }
        let mut c = ctx(Need::Hunger, 0, 50.0, 1.8);
        for step in 0..120_000 {
            let idx = step % 24;
            c.need = needs[(step / 24) % needs.len()];
            c.knowledge = learned;
            if let Some(d) = sys.tick(idx, &c).discovery {
                assert!(d.is_organic(), "solo invention produced institutional {:?}", d);
                learned |= d as u16;
            }
            // Also let the population observe its own demonstrations.
            if let Some(d) = sys.observe(idx as f32, 0.0, 1.0, learned, 0.45) {
                assert!(d.is_organic());
                learned |= d as u16;
            }
        }
        assert_eq!(learned & !organic, 0, "non-organic bits leaked from trial and error");

        // Even with every organic skill known, institutional nodes still need
        // their full DAG and institutions.
        let bare = TechContext {
            population: 50,
            materials: 500.0,
            ..TechContext::default()
        };
        let mut tech = TechState::new();
        for id in TechId::ALL {
            if id.index() <= TechId::Masonry.index() {
                tech.add_research(id, 1_000_000.0, &bare);
            }
        }
        assert!(tech.is_complete(TechId::Fire));
        assert!(tech.is_complete(TechId::Tools));
        assert!(tech.is_complete(TechId::Shelter));
        assert!(tech.is_complete(TechId::Agriculture));
        assert!(tech.is_complete(TechId::Herbalism));
        // Masonry additionally needs literacy, which in the living world only
        // comes from schooling: organic practice alone cannot finish it.
        assert!(!tech.is_complete(TechId::Masonry));
        for advanced in [
            TechId::Writing,
            TechId::Metallurgy,
            TechId::Computing,
            TechId::Rocketry,
            TechId::Aerospace,
        ] {
            assert!(
                !tech.is_complete(advanced),
                "{} must never be reachable from organic knowledge alone",
                advanced.name()
            );
        }
        assert!(!tech.permits_launch(&bare));
    }

    #[test]
    fn discovery_spreads_only_through_observed_demonstration() {
        let mut sys = InnovationSystem::new(3);
        // No demonstration at all: nothing spreads, however many observations.
        let mut learned = false;
        for _ in 0..5_000 {
            if sys.observe(50.0, 50.0, 1.0, 0, 0.45).is_some() {
                learned = true;
                break;
            }
        }
        assert!(!learned, "knowledge spread without any demonstration");

        // A demonstration far away cannot be observed.
        assert!(sys.publish_demo(200.0, 200.0, Discovery::Fire, 1.0, DEMO_RADIUS));
        for _ in 0..5_000 {
            if sys.observe(50.0, 50.0, 1.0, 0, 0.45).is_some() {
                learned = true;
                break;
            }
        }
        assert!(!learned, "a distant demonstration must not teach");

        // A demonstration in range is gradually learned by observation.
        assert!(sys.publish_demo(50.0, 50.0, Discovery::Fire, 1.0, DEMO_RADIUS));
        let mut observed = None;
        for _ in 0..5_000 {
            if let Some(d) = sys.observe(50.0, 50.0, 1.0, 0, 0.45) {
                observed = Some(d);
                break;
            }
        }
        assert_eq!(observed, Some(Discovery::Fire));

        // Shelter requires tools: an observer who has not learned knapping
        // cannot copy it even while watching a demonstration.
        let mut sys = InnovationSystem::new(4);
        assert!(sys.publish_demo(10.0, 10.0, Discovery::ShelterCraft, 1.0, DEMO_RADIUS));
        for _ in 0..5_000 {
            assert!(
                sys.observe(10.0, 10.0, 1.0, 0, 0.45).is_none(),
                "demonstration skipped the prerequisite chain"
            );
        }
    }

    #[test]
    fn failed_experiments_cost_materials_and_can_injure() {
        let mut sys = InnovationSystem::new(5);
        sys.push_being(13);
        let c = ctx(Need::HardMaterial, 0, 10_000.0, 1.9);
        let mut spent = 0.0;
        let mut injuries = 0.0;
        let mut attempts = 0u32;
        let mut failures = 0u32;
        for _ in 0..80_000 {
            let out = sys.tick(0, &c);
            if out.attempted() {
                attempts += 1;
                spent += out.materials_spent;
                injuries += out.injury_severity;
                if !out.success {
                    failures += 1;
                }
            }
        }
        assert!(attempts > 20, "expected real trials, got {attempts}");
        assert!(failures > 0, "expected some failures");
        assert!(spent > 0.0, "trials must consume materials");
        assert!(injuries > 0.0, "failed stone work should sometimes injure");
    }

    #[test]
    fn demonstrations_expire() {
        let mut sys = InnovationSystem::new(6);
        assert!(sys.publish_demo(0.0, 0.0, Discovery::Fire, 1.0, DEMO_RADIUS));
        sys.expire_demos(1.0 + DEMO_DAYS + 0.1);
        assert_eq!(sys.active_demos(), 0);
        assert!(sys.observe(0.0, 0.0, 1.0, 0, 0.45).is_none());
    }
}
