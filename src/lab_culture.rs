//! Cumulative culture (the "ratchet") for the research lab.
//!
//! Culture here is a small, bounded set of traits - recipes, tools and words -
//! each with a quality level. Agents learn traits from three sources:
//!
//! * **vertical teaching** from a parent at generational turnover,
//! * **peer teaching** during a generation, and
//! * **books** in a shared library, which preserve a trait after every living
//!   carrier has died.
//!
//! Generations are non-overlapping cohorts, so nothing is inherited for free:
//! a child starts empty and only keeps what was actually transmitted. A trait
//! level can therefore be lost when its last knowledgeable agent dies without
//! teaching anyone. Losses are counted, but they never reset the historical
//! peak or the cumulative-improvement counter.
//!
//! # Ratchet
//!
//! Each trait keeps two numbers:
//!
//! * `level` - the best variant currently available (living agents or a book);
//! * `peak` - the best variant ever reached, monotonically non-decreasing.
//!
//! Innovation only ever raises a carrier's level. Teaching copies toward the
//! teacher's level with fidelity below one and adds imitation noise; a learner
//! is never downgraded by a single lesson. The population can lose ground at
//! turnover, but `peak` and [`CultureReport::cumulative_improvement`] never
//! decrease, so culture accumulates across generations instead of restarting.
//!
//! # Fidelity
//!
//! Teaching fidelity is a function of the teacher's skill, the teacher-learner
//! skill gap and their relationship:
//!
//! ```text
//! fidelity = clamp(0.55 + 0.30 * relationship + 0.15 * teacher_skill
//!                  - 0.25 * |teacher_skill - learner_skill|, 0.05, 0.98)
//! ```
//!
//! A close relationship and a skilled teacher help; a large gap makes advanced
//! knowledge harder to copy. Imitation noise is applied on top, as a fraction
//! of the copied distance, so identical lessons still produce variation.
//!
//! # Bounds and determinism
//!
//! Every collection is capped ([`MAX_AGENTS`], [`MAX_TRAITS`],
//! [`MAX_GENERATIONS`], [`MAX_TEACHING_PAIRS`]) and every level lives in
//! `0..=MAX_LEVEL`. All randomness comes from a local SplitMix64 stream seeded
//! by [`CultureConfig::seed`]; there are no external dependencies.

use std::fmt;

/// Hard cap on the live population.
pub const MAX_AGENTS: usize = 4_096;
/// Hard cap on the number of cultural traits.
pub const MAX_TRAITS: usize = 24;
/// Hard cap on the number of generations in one run.
pub const MAX_GENERATIONS: u32 = 10_000;
/// Hard cap on peer-teaching attempts per generation.
pub const MAX_TEACHING_PAIRS: usize = 20_000;
/// Upper bound of a trait level and every learned quantity.
pub const MAX_LEVEL: f32 = 100.0;
/// Level of the traits known at generation zero.
pub const INITIAL_LEVEL: f32 = 1.0;
/// Base innovation step before skill and random multipliers.
pub const INNOVATION_STEP: f32 = 0.35;
/// Imitation noise as a fraction of the copied skill distance.
pub const NOISE_SCALE: f32 = 0.5;
/// Fraction of a book's level a reader recovers.
pub const BOOK_FIDELITY: f32 = 0.8;
/// Lower clamp of a teaching-fidelity estimate.
pub const MIN_FIDELITY: f32 = 0.05;
/// Upper clamp of a teaching-fidelity estimate.
pub const MAX_FIDELITY: f32 = 0.98;
/// Heritable mutation applied to skill and sociability per generation.
pub const TRAIT_MUTATION: f32 = 0.05;

/// Fidelity weight of the teacher-learner relationship.
const FIDELITY_RELATIONSHIP: f32 = 0.30;
/// Fidelity weight of the teacher's own skill.
const FIDELITY_SKILL: f32 = 0.15;
/// Fidelity penalty per unit of teacher-learner skill gap.
const FIDELITY_GAP: f32 = 0.25;
/// Fidelity baseline before bonuses and penalties.
const FIDELITY_BASE: f32 = 0.55;
/// Tolerance for level comparisons.
const EPS: f32 = 1e-6;
/// Salt for the deterministic agent-pair relationship hash.
const RELATIONSHIP_SALT: u64 = 0xc0_11_ec_71_00_00_00_01;
/// Salt for the simulation RNG stream.
const RNG_SALT: u64 = 0x1ab0_c01d_c0ffee01;

/// The three kinds of cultural trait tracked by the lab.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TraitKind {
    /// Food preparation, materials and other recipes.
    Recipe,
    /// Implements, machines and techniques.
    Tool,
    /// Words, symbols and shared labels.
    Word,
}

impl TraitKind {
    /// Every kind, in the order trait slots are assigned.
    pub const ALL: [Self; 3] = [Self::Recipe, Self::Tool, Self::Word];

    /// Stable label used by reports and tests.
    pub fn label(self) -> &'static str {
        match self {
            Self::Recipe => "recipe",
            Self::Tool => "tool",
            Self::Word => "word",
        }
    }

    /// Position in [`Self::ALL`].
    pub fn index(self) -> usize {
        match self {
            Self::Recipe => 0,
            Self::Tool => 1,
            Self::Word => 2,
        }
    }
}

impl fmt::Display for TraitKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// One cultural trait and the ratchet state attached to it.
#[derive(Clone, Debug, PartialEq)]
pub struct CulturalTrait {
    /// Recipe, tool or word.
    pub kind: TraitKind,
    /// Slot number within the kind (bounded by [`MAX_TRAITS`]).
    pub id: u16,
    /// Best variant currently available from living agents or the library.
    pub level: f32,
    /// Best variant ever reached. Never decreases.
    pub peak: f32,
    /// Number of independent discoveries of this trait.
    pub inventions: u32,
    /// Number of frontier improvements (new peaks).
    pub improvements: u32,
    /// Generation of the most recent level change.
    pub last_change_generation: u32,
}

impl CulturalTrait {
    /// True while some agent or book still carries the trait.
    pub fn is_known(&self) -> bool {
        self.level > 0.0
    }
}

/// A member of one generation.
///
/// `knowledge[t]` is the agent's level for trait `t`; zero means unknown. The
/// vector always has the simulation's trait count, so agents cannot smuggle in
/// extra traits.
#[derive(Clone, Debug, PartialEq)]
pub struct Agent {
    /// Generation-scoped identity, used for deterministic relationships.
    pub id: u32,
    /// Teaching/crafting skill in `0..=1`.
    pub skill: f32,
    /// Sociability in `0..=1`; blended with the partner for relationships.
    pub sociability: f32,
    /// Per-trait knowledge levels in `0..=MAX_LEVEL`.
    pub knowledge: Vec<f32>,
}

impl Agent {
    /// Builds an empty agent with bounded traits and a zeroed knowledge vector.
    pub fn new(id: u32, skill: f32, sociability: f32, traits: usize) -> Self {
        Self {
            id,
            skill: unit(skill),
            sociability: unit(sociability),
            knowledge: vec![0.0; traits.min(MAX_TRAITS)],
        }
    }

    /// Knowledge level for a trait, or zero when out of range / unknown.
    pub fn level(&self, trait_index: usize) -> f32 {
        self.knowledge.get(trait_index).copied().unwrap_or(0.0)
    }

    /// True when the agent knows the trait at a positive level.
    pub fn knows(&self, trait_index: usize) -> bool {
        self.level(trait_index) > 0.0
    }
}

/// A book recording one trait variant in the shared library.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Book {
    /// Trait slot this book describes.
    pub trait_index: usize,
    /// Variant quality at the time of writing.
    pub level: f32,
    /// Generation in which the book was written.
    pub generation: u32,
}

/// Bounded library with at most one book per trait slot.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Library {
    /// `books[t]` is the shelf copy for trait `t`.
    pub books: Vec<Option<Book>>,
}

impl Library {
    fn with_traits(traits: usize) -> Self {
        Self {
            books: vec![None; traits.min(MAX_TRAITS)],
        }
    }

    /// Level preserved by the book for `trait_index` (zero if absent).
    pub fn shelf(&self, trait_index: usize) -> f32 {
        self.books
            .get(trait_index)
            .and_then(|book| *book)
            .map_or(0.0, |book| book.level)
    }

    fn write(&mut self, trait_index: usize, level: f32, generation: u32) {
        if let Some(slot) = self.books.get_mut(trait_index) {
            *slot = Some(Book {
                trait_index,
                level: level.clamp(0.0, MAX_LEVEL),
                generation,
            });
        }
    }
}

/// Everything that defines one cumulative-culture run.
///
/// Use [`CultureConfig::bounded`] (also called by [`CultureSim::new`]) to clamp
/// hostile or accidental values into the documented ranges.
#[derive(Clone, Debug, PartialEq)]
pub struct CultureConfig {
    /// RNG seed; identical configs produce identical reports.
    pub seed: u64,
    /// Population per generation (1..=`MAX_AGENTS`).
    pub agents: usize,
    /// Number of generations (1..=`MAX_GENERATIONS`).
    pub generations: u32,
    /// Trait slots (1..=`MAX_TRAITS`).
    pub traits: usize,
    /// Slots known by the founders (`<= traits`).
    pub initial_traits: usize,
    /// Peer-teaching attempts per generation (0..=`MAX_TEACHING_PAIRS`).
    pub teaching_pairs: usize,
    /// Fraction of agents attempting one innovation per generation.
    pub innovation_rate: f32,
    /// Per-unknown-trait chance of a discovery each generation.
    pub discovery_rate: f32,
    /// Per-known-trait chance a parent teaches a child at turnover.
    pub vertical: f32,
    /// Per-trait chance the best living variant is written to the library.
    pub book_rate: f32,
    /// Per-trait chance a new agent consults the library.
    pub book_use: f32,
    /// Imitation-noise amplitude in `0..=1`.
    pub noise: f32,
}

impl Default for CultureConfig {
    fn default() -> Self {
        Self {
            seed: 0xC0_11_EC_71_0E_00_00_01,
            agents: 64,
            generations: 64,
            traits: 9,
            initial_traits: 3,
            teaching_pairs: 64,
            innovation_rate: 0.08,
            discovery_rate: 0.02,
            vertical: 0.6,
            book_rate: 0.25,
            book_use: 0.5,
            noise: 0.10,
        }
    }
}

impl CultureConfig {
    /// Returns a copy with every field clamped into its documented bounds.
    ///
    /// NaN rates and noise collapse to zero; infinities clamp to their finite
    /// bound. `initial_traits` can never exceed `traits`.
    pub fn bounded(mut self) -> Self {
        self.agents = self.agents.clamp(1, MAX_AGENTS);
        self.generations = self.generations.clamp(1, MAX_GENERATIONS);
        self.traits = self.traits.clamp(1, MAX_TRAITS);
        self.initial_traits = self.initial_traits.min(self.traits);
        self.teaching_pairs = self.teaching_pairs.min(MAX_TEACHING_PAIRS);
        self.innovation_rate = unit(self.innovation_rate);
        self.discovery_rate = unit(self.discovery_rate);
        self.vertical = unit(self.vertical);
        self.book_rate = unit(self.book_rate);
        self.book_use = unit(self.book_use);
        self.noise = unit(self.noise);
        self
    }
}

/// Result of one successful teaching event.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TeachOutcome {
    /// Trait that was taught.
    pub trait_index: usize,
    /// Learner level before the lesson.
    pub before: f32,
    /// Learner level after the lesson.
    pub after: f32,
    /// Fidelity used for this lesson.
    pub fidelity: f32,
    /// `after - before`, always non-negative.
    pub gain: f32,
}

/// One row of the per-generation level curve.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CultureSample {
    /// Generation number, starting at one.
    pub generation: u32,
    /// Best currently available trait level.
    pub best_level: f32,
    /// Mean currently available level across all trait slots.
    pub mean_level: f32,
    /// Best historical level across all traits (the ratchet).
    pub peak_level: f32,
    /// Mean fidelity of successful transmissions in this generation.
    pub mean_fidelity: f32,
    /// Successful transmissions (peer, vertical and book reads).
    pub transmissions: u32,
    /// Traits whose available level fell at this turnover.
    pub loss_events: u32,
    /// Frontier improvements in this generation.
    pub improvements: u32,
    /// Trait slots currently known.
    pub known_traits: u32,
    /// Live population (always the configured cohort size).
    pub population: u32,
}

/// Final measurements for a cumulative-culture run.
#[derive(Clone, Debug, PartialEq)]
pub struct CultureReport {
    /// Seed used for the run.
    pub seed: u64,
    /// Generations completed.
    pub generations: u32,
    /// Live agents at the end.
    pub agents: usize,
    /// Trait slots tracked.
    pub traits: usize,
    /// One sample per completed generation.
    pub samples: Vec<CultureSample>,
    /// Best currently available level at the end.
    pub best_level: f32,
    /// Mean currently available level at the end.
    pub mean_level: f32,
    /// Best historical level (never decreases).
    pub peak_level: f32,
    /// Mean fidelity over every successful transmission.
    pub transmission_fidelity: f32,
    /// Total transmissions over the run.
    pub transmissions: u64,
    /// Total frontier improvements (new historical peaks).
    pub improvements: u64,
    /// Total independent discoveries.
    pub inventions: u64,
    /// Total loss events over every turnover.
    pub loss_events: u64,
    /// Sum of every positive peak advance across the run.
    pub cumulative_improvement: f32,
    /// Trait slots currently known at the end.
    pub known_traits: u32,
}

impl CultureReport {
    /// Best-level curve, one value per generation.
    pub fn best_curve(&self) -> Vec<f32> {
        self.samples
            .iter()
            .map(|sample| sample.best_level)
            .collect()
    }

    /// Peak-level curve, one value per generation.
    pub fn peak_curve(&self) -> Vec<f32> {
        self.samples
            .iter()
            .map(|sample| sample.peak_level)
            .collect()
    }
}

/// Deterministic cumulative-culture simulation.
///
/// The cohort is replaced every generation; see the module docs for the full
/// mechanism and the ratchet invariants.
#[derive(Clone, Debug)]
pub struct CultureSim {
    config: CultureConfig,
    rng: Rng,
    generation: u32,
    agents: Vec<Agent>,
    traits: Vec<CulturalTrait>,
    library: Library,
    samples: Vec<CultureSample>,
    total_transmissions: u64,
    fidelity_sum: f64,
    total_improvements: u64,
    total_inventions: u64,
    total_loss_events: u64,
    cumulative_improvement: f64,
    gen_transmissions: u64,
    gen_fidelity_sum: f64,
    gen_improvements: u64,
    gen_loss_events: u64,
}

impl CultureSim {
    /// Builds founders with the first `initial_traits` slots known at
    /// [`INITIAL_LEVEL`] and an otherwise empty library.
    pub fn new(config: CultureConfig) -> Self {
        let config = config.bounded();
        let mut rng = Rng::new(config.seed ^ RNG_SALT);

        let mut traits = Vec::with_capacity(config.traits);
        for index in 0..config.traits {
            let known = index < config.initial_traits;
            traits.push(CulturalTrait {
                kind: TraitKind::ALL[index % TraitKind::ALL.len()],
                id: (index / TraitKind::ALL.len()) as u16,
                level: if known { INITIAL_LEVEL } else { 0.0 },
                peak: if known { INITIAL_LEVEL } else { 0.0 },
                inventions: u32::from(known),
                improvements: 0,
                last_change_generation: 0,
            });
        }

        let agents = (0..config.agents)
            .map(|index| {
                let skill = 0.25 + 0.65 * rng.unit();
                let sociability = 0.20 + 0.80 * rng.unit();
                let mut agent = Agent::new(index as u32, skill, sociability, traits.len());
                for level in agent.knowledge.iter_mut().take(config.initial_traits) {
                    *level = INITIAL_LEVEL;
                }
                agent
            })
            .collect();

        Self {
            library: Library::with_traits(traits.len()),
            config,
            rng,
            generation: 0,
            agents,
            traits,
            samples: Vec::new(),
            total_transmissions: 0,
            fidelity_sum: 0.0,
            total_improvements: 0,
            total_inventions: 0,
            total_loss_events: 0,
            cumulative_improvement: 0.0,
            gen_transmissions: 0,
            gen_fidelity_sum: 0.0,
            gen_improvements: 0,
            gen_loss_events: 0,
        }
    }

    /// Bounded configuration actually in use.
    pub fn config(&self) -> &CultureConfig {
        &self.config
    }

    /// Generations completed so far.
    pub fn generation(&self) -> u32 {
        self.generation
    }

    /// Current live cohort.
    pub fn agents(&self) -> &[Agent] {
        &self.agents
    }

    /// Current trait state.
    pub fn traits(&self) -> &[CulturalTrait] {
        &self.traits
    }

    /// Shared library.
    pub fn library(&self) -> &Library {
        &self.library
    }

    /// Samples collected by completed generations.
    pub fn samples(&self) -> &[CultureSample] {
        &self.samples
    }

    /// Advances exactly one generation and returns its sample.
    ///
    /// Steps beyond [`MAX_GENERATIONS`] are ignored (they still return a
    /// bounded sample identical to the final state).
    pub fn step(&mut self) -> CultureSample {
        if self.generation >= MAX_GENERATIONS {
            return self.current_sample();
        }
        self.generation += 1;
        let generation = self.generation;
        self.gen_transmissions = 0;
        self.gen_fidelity_sum = 0.0;
        self.gen_improvements = 0;
        self.gen_loss_events = 0;

        let trait_count = self.traits.len();
        let agent_count = self.agents.len();

        // 1. Innovation: a carrier of a known trait improves its variant.
        let attempts = (agent_count as f32 * self.config.innovation_rate).round() as usize;
        for _ in 0..attempts.min(agent_count) {
            let agent = self.rng.index(agent_count);
            let Some(trait_index) = self.random_known_trait(agent) else {
                continue;
            };
            let skill = self.agents[agent].skill;
            let delta = INNOVATION_STEP * (0.5 + 0.5 * skill) * self.rng.range(0.5, 1.5);
            let improved = (self.agents[agent].knowledge[trait_index] + delta).min(MAX_LEVEL);
            if improved > self.agents[agent].knowledge[trait_index] + EPS {
                self.agents[agent].knowledge[trait_index] = improved;
                self.note_level(trait_index, improved, generation);
            }
        }

        // 2. Discovery: unknown (or currently lost) slots can be invented.
        for trait_index in 0..trait_count {
            if self.traits[trait_index].level > 0.0 || !self.rng.chance(self.config.discovery_rate)
            {
                continue;
            }
            let agent = self.rng.index(agent_count);
            let skill = self.agents[agent].skill;
            let level = (INITIAL_LEVEL * (0.5 + 0.5 * skill)).min(MAX_LEVEL);
            self.traits[trait_index].inventions += 1;
            self.total_inventions += 1;
            self.agents[agent].knowledge[trait_index] = level;
            self.note_level(trait_index, level, generation);
        }

        // 3. Peer teaching inside the cohort.
        for _ in 0..self.config.teaching_pairs {
            if agent_count < 2 {
                break;
            }
            let teacher = self.rng.index(agent_count);
            let learner = self.rng.index(agent_count);
            if teacher == learner {
                continue;
            }
            let Some(trait_index) = self.random_known_trait(teacher) else {
                continue;
            };
            if self.agents[teacher].knowledge[trait_index]
                > self.agents[learner].knowledge[trait_index] + EPS
            {
                let _ = self.teach(teacher, learner, trait_index);
            }
        }

        // 4. Books record the best living variant; they never decay.
        for trait_index in 0..trait_count {
            let live = self.best_live_level(trait_index);
            if live > self.library.shelf(trait_index) + EPS
                && self.rng.chance(self.config.book_rate)
            {
                self.library.write(trait_index, live, generation);
            }
        }

        // 5. Generational turnover: every founder dies and is replaced by one
        //    child. Knowledge survives only through vertical teaching or books.
        let parents = std::mem::take(&mut self.agents);
        let mut next = Vec::with_capacity(agent_count);
        for index in 0..agent_count {
            let parent = &parents[self.rng.index(parents.len())];
            let child_id = generation
                .wrapping_mul(MAX_AGENTS as u32)
                .wrapping_add(index as u32);
            let skill =
                (parent.skill + self.rng.range(-TRAIT_MUTATION, TRAIT_MUTATION)).clamp(0.0, 1.0);
            let sociability = (parent.sociability
                + self.rng.range(-TRAIT_MUTATION, TRAIT_MUTATION))
            .clamp(0.0, 1.0);
            let mut child = Agent::new(child_id, skill, sociability, trait_count);

            for trait_index in 0..trait_count {
                let teacher_level = parent.knowledge[trait_index];
                if teacher_level > 0.0 && self.rng.chance(self.config.vertical) {
                    let relationship = relationship_of(
                        self.config.seed,
                        parent.id,
                        parent.sociability,
                        child.id,
                        child.sociability,
                    );
                    let fidelity = teaching_fidelity(parent.skill, child.skill, relationship);
                    let jitter =
                        self.rng.signed() * self.config.noise * teacher_level * NOISE_SCALE;
                    let level = imitate(0.0, teacher_level, fidelity, jitter);
                    if level > child.knowledge[trait_index] + EPS {
                        child.knowledge[trait_index] = level;
                        self.record_transmission(fidelity);
                    }
                }
            }

            // Books can be consulted even when no parent teaches.
            for trait_index in 0..trait_count {
                let shelf = self.library.shelf(trait_index);
                if shelf > 0.0 && self.rng.chance(self.config.book_use) {
                    let level = imitate(0.0, shelf, BOOK_FIDELITY, 0.0);
                    if level > child.knowledge[trait_index] + EPS {
                        child.knowledge[trait_index] = level;
                        self.record_transmission(BOOK_FIDELITY);
                    }
                }
            }
            next.push(child);
        }
        self.agents = next;

        // 6. Recompute the available level and count genuine losses. The peak
        //    and cumulative improvement are deliberately left untouched.
        for trait_index in 0..trait_count {
            let live = self.best_live_level(trait_index);
            let available = live.max(self.library.shelf(trait_index)).min(MAX_LEVEL);
            if available + EPS < self.traits[trait_index].level {
                self.gen_loss_events += 1;
                self.total_loss_events += 1;
            }
            self.traits[trait_index].level = available;
        }

        let sample = self.current_sample();
        self.samples.push(sample);
        sample
    }

    /// Runs until the configured generation count and returns the report.
    pub fn run(&mut self) -> CultureReport {
        while self.generation < self.config.generations {
            self.step();
        }
        self.report()
    }

    /// Builds a report from the state collected so far.
    pub fn report(&self) -> CultureReport {
        let best_level = self
            .traits
            .iter()
            .map(|trait_| trait_.level)
            .fold(0.0, f32::max);
        let mean_level = if self.traits.is_empty() {
            0.0
        } else {
            self.traits.iter().map(|trait_| trait_.level).sum::<f32>() / self.traits.len() as f32
        };
        let peak_level = self
            .traits
            .iter()
            .map(|trait_| trait_.peak)
            .fold(0.0, f32::max);
        let transmission_fidelity = if self.total_transmissions == 0 {
            0.0
        } else {
            (self.fidelity_sum / self.total_transmissions as f64) as f32
        };
        CultureReport {
            seed: self.config.seed,
            generations: self.generation,
            agents: self.agents.len(),
            traits: self.traits.len(),
            samples: self.samples.clone(),
            best_level,
            mean_level,
            peak_level,
            transmission_fidelity,
            transmissions: self.total_transmissions,
            improvements: self.total_improvements,
            inventions: self.total_inventions,
            loss_events: self.total_loss_events,
            cumulative_improvement: self.cumulative_improvement as f32,
            known_traits: self
                .traits
                .iter()
                .filter(|trait_| trait_.is_known())
                .count() as u32,
        }
    }

    /// Teaches one trait from `teacher` to `learner`.
    ///
    /// Returns `None` for out-of-range indices, when the teacher knows no more
    /// than the learner, or when the transmission is a no-op. A successful
    /// lesson raises the learner's level (noise can overshoot the teacher but
    /// never lowers the learner) and updates the trait's ratchet state.
    pub fn teach(
        &mut self,
        teacher_index: usize,
        learner_index: usize,
        trait_index: usize,
    ) -> Option<TeachOutcome> {
        if teacher_index == learner_index || trait_index >= self.traits.len() {
            return None;
        }
        let (
            teacher_skill,
            teacher_sociability,
            teacher_level,
            teacher_id,
            learner_skill,
            learner_sociability,
            learner_id,
            before,
        ) = {
            let teacher = self.agents.get(teacher_index)?;
            let learner = self.agents.get(learner_index)?;
            (
                teacher.skill,
                teacher.sociability,
                teacher.knowledge.get(trait_index).copied()?,
                teacher.id,
                learner.skill,
                learner.sociability,
                learner.id,
                learner.knowledge.get(trait_index).copied()?,
            )
        };
        if teacher_level <= before + EPS {
            return None;
        }

        let relationship = relationship_of(
            self.config.seed,
            teacher_id,
            teacher_sociability,
            learner_id,
            learner_sociability,
        );
        let fidelity = teaching_fidelity(teacher_skill, learner_skill, relationship);
        let jitter = self.rng.signed() * self.config.noise * (teacher_level - before) * NOISE_SCALE;
        let after = imitate(before, teacher_level, fidelity, jitter);
        if after <= before + EPS {
            return None;
        }

        self.agents[learner_index].knowledge[trait_index] = after;
        self.record_transmission(fidelity);
        self.note_level(trait_index, after, self.generation);
        Some(TeachOutcome {
            trait_index,
            before,
            after,
            fidelity,
            gain: after - before,
        })
    }

    /// Deterministic relationship in `0..=1` for two live agents.
    ///
    /// Equal to the mean of the two sociabilities, nudged by a stable hash so
    /// the pair has its own history-like bond. Symmetric in the pair.
    pub fn relationship(&self, a: u32, b: u32) -> f32 {
        let sociability = |id: u32| {
            self.agents
                .iter()
                .find(|agent| agent.id == id)
                .map_or(0.5, |agent| agent.sociability)
        };
        relationship_of(self.config.seed, a, sociability(a), b, sociability(b))
    }

    /// Sum of every positive historical-peak advance so far.
    pub fn cumulative_improvement(&self) -> f32 {
        self.cumulative_improvement as f32
    }

    fn random_known_trait(&mut self, agent: usize) -> Option<usize> {
        let known = self
            .agents
            .get(agent)?
            .knowledge
            .iter()
            .filter(|&&l| l > 0.0)
            .count();
        if known == 0 {
            return None;
        }
        let mut pick = self.rng.index(known);
        for (index, &level) in self.agents[agent].knowledge.iter().enumerate() {
            if level > 0.0 {
                if pick == 0 {
                    return Some(index);
                }
                pick -= 1;
            }
        }
        None
    }

    fn best_live_level(&self, trait_index: usize) -> f32 {
        self.agents
            .iter()
            .map(|agent| agent.level(trait_index))
            .fold(0.0, f32::max)
    }

    fn note_level(&mut self, trait_index: usize, level: f32, generation: u32) -> bool {
        let level = if level.is_nan() {
            0.0
        } else {
            level.clamp(0.0, MAX_LEVEL)
        };
        let Some(trait_) = self.traits.get_mut(trait_index) else {
            return false;
        };
        if level <= trait_.level {
            return false;
        }
        trait_.level = level;
        trait_.last_change_generation = generation;
        if level > trait_.peak + EPS {
            let gain = level - trait_.peak;
            trait_.peak = level;
            trait_.improvements += 1;
            self.cumulative_improvement += f64::from(gain);
            self.total_improvements += 1;
            self.gen_improvements += 1;
            return true;
        }
        false
    }

    fn record_transmission(&mut self, fidelity: f32) {
        let fidelity = unit(fidelity);
        self.total_transmissions += 1;
        self.fidelity_sum += f64::from(fidelity);
        self.gen_transmissions += 1;
        self.gen_fidelity_sum += f64::from(fidelity);
    }

    fn current_sample(&self) -> CultureSample {
        let best_level = self
            .traits
            .iter()
            .map(|trait_| trait_.level)
            .fold(0.0, f32::max);
        let mean_level = if self.traits.is_empty() {
            0.0
        } else {
            self.traits.iter().map(|trait_| trait_.level).sum::<f32>() / self.traits.len() as f32
        };
        let peak_level = self
            .traits
            .iter()
            .map(|trait_| trait_.peak)
            .fold(0.0, f32::max);
        let mean_fidelity = if self.gen_transmissions == 0 {
            0.0
        } else {
            (self.gen_fidelity_sum / self.gen_transmissions as f64) as f32
        };
        CultureSample {
            generation: self.generation,
            best_level,
            mean_level,
            peak_level,
            mean_fidelity,
            transmissions: self.gen_transmissions.min(u64::from(u32::MAX)) as u32,
            loss_events: self.gen_loss_events.min(u64::from(u32::MAX)) as u32,
            improvements: self.gen_improvements.min(u64::from(u32::MAX)) as u32,
            known_traits: self
                .traits
                .iter()
                .filter(|trait_| trait_.is_known())
                .count() as u32,
            population: self.agents.len().min(u32::MAX as usize) as u32,
        }
    }
}

/// Teaching fidelity from teacher skill, learner skill and relationship.
///
/// See the module docs for the exact weights. Inputs are sanitized, so NaN and
/// out-of-range values cannot escape the documented bounds.
pub fn teaching_fidelity(teacher_skill: f32, learner_skill: f32, relationship: f32) -> f32 {
    let teacher = unit(teacher_skill);
    let learner = unit(learner_skill);
    let relationship = unit(relationship);
    let gap = (teacher - learner).abs();
    (FIDELITY_BASE + FIDELITY_RELATIONSHIP * relationship + FIDELITY_SKILL * teacher
        - FIDELITY_GAP * gap)
        .clamp(MIN_FIDELITY, MAX_FIDELITY)
}

/// Deterministic pair bond from the two identities and sociabilities.
///
/// The hash makes the relationship stable for a pair while the mean
/// sociability ties it to the individuals; the result is symmetric and in
/// `0..=1`.
fn relationship_of(seed: u64, a_id: u32, a_sociability: f32, b_id: u32, b_sociability: f32) -> f32 {
    let (low, high) = if a_id <= b_id {
        (a_id, b_id)
    } else {
        (b_id, a_id)
    };
    let mixed = splitmix64(seed ^ RELATIONSHIP_SALT ^ ((low as u64) << 32) ^ (high as u64));
    let hash_unit = (mixed >> 40) as f32 / (1u32 << 24) as f32;
    let social = unit(a_sociability) + unit(b_sociability);
    unit(0.5 * social + 0.5 * hash_unit)
}

/// Copies `teacher_level` toward a learner without ever lowering the learner.
///
/// `fidelity` in `0..=1` controls how much of the distance is closed and
/// `jitter` is an additive imitation error. The result is bounded by
/// `0..=MAX_LEVEL`.
pub fn imitate(learner_level: f32, teacher_level: f32, fidelity: f32, jitter: f32) -> f32 {
    let before = if learner_level.is_nan() {
        0.0
    } else {
        learner_level.clamp(0.0, MAX_LEVEL)
    };
    let teacher = if teacher_level.is_nan() {
        0.0
    } else {
        teacher_level.clamp(0.0, MAX_LEVEL)
    };
    if teacher <= before + EPS {
        return before;
    }
    let jitter = if jitter.is_nan() { 0.0 } else { jitter };
    (before + (teacher - before) * unit(fidelity) + jitter).clamp(before, MAX_LEVEL)
}

fn unit(value: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, 1.0)
    }
}

fn splitmix64(mut state: u64) -> u64 {
    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    state = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    state = (state ^ (state >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    state ^ (state >> 31)
}

/// Small deterministic SplitMix64 stream; enough for the lab and dependency
/// free by design.
#[derive(Clone, Debug)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = splitmix64(self.state);
        self.state
    }

    /// Uniform `[0, 1)` with 24 bits of resolution.
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }

    fn range(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.unit()
    }

    fn signed(&mut self) -> f32 {
        2.0 * self.unit() - 1.0
    }

    fn chance(&mut self, probability: f32) -> bool {
        let probability = unit(probability);
        if probability <= 0.0 {
            return false;
        }
        if probability >= 1.0 {
            return true;
        }
        self.unit() < probability
    }

    fn index(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        (self.next_u64() % bound as u64) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(seed: u64) -> CultureConfig {
        CultureConfig {
            seed,
            agents: 16,
            generations: 4,
            traits: 3,
            initial_traits: 3,
            teaching_pairs: 0,
            innovation_rate: 0.0,
            discovery_rate: 0.0,
            vertical: 0.0,
            book_rate: 0.0,
            book_use: 0.0,
            noise: 0.0,
        }
    }

    #[test]
    fn teaching_raises_learner_level() {
        let mut sim = CultureSim::new(config(7));
        sim.agents[0].skill = 0.9;
        sim.agents[1].skill = 0.2;
        sim.agents[0].knowledge[0] = 6.0;
        sim.agents[1].knowledge[0] = 1.0;
        sim.traits[0].level = 6.0;
        sim.traits[0].peak = 6.0;

        let outcome = sim
            .teach(0, 1, 0)
            .expect("a better teacher should transmit");
        assert!(
            outcome.after > outcome.before,
            "learner did not improve: {outcome:?}"
        );
        assert!(outcome.gain > 0.0);
        assert!(outcome.after <= 6.0 + EPS);
        assert!((sim.agents[1].knowledge[0] - outcome.after).abs() < EPS);
        assert!((MIN_FIDELITY..=MAX_FIDELITY).contains(&outcome.fidelity));
        assert_eq!(sim.traits[0].level, 6.0);
    }

    #[test]
    fn no_transmission_loses_traits_but_peak_stays() {
        let mut sim = CultureSim::new(config(11));
        // Founders know every initial trait before the first turnover.
        assert!(sim
            .traits()
            .iter()
            .all(|trait_| trait_.level == INITIAL_LEVEL));

        let report = sim.run();

        // The sample is taken after each turnover, so generation one already
        // shows the loss: no parent taught and no book preserved the traits.
        assert_eq!(report.samples[0].best_level, 0.0);
        assert_eq!(report.samples[0].loss_events, report.traits as u32);
        assert!(
            report.loss_events >= report.traits as u64,
            "each trait should be lost once: {report:?}"
        );
        assert_eq!(report.best_level, 0.0);
        assert_eq!(report.known_traits, 0);
        assert!(
            report.peak_level >= INITIAL_LEVEL,
            "the historical ratchet must not reset"
        );
        assert_eq!(report.cumulative_improvement, 0.0);

        let peaks = report.peak_curve();
        assert!(peaks.windows(2).all(|pair| pair[1] + EPS >= pair[0]));
    }

    #[test]
    fn ratchet_improves_across_generations() {
        let mut sim = CultureSim::new(CultureConfig {
            seed: 21,
            agents: 32,
            generations: 30,
            traits: 3,
            initial_traits: 3,
            teaching_pairs: 96,
            innovation_rate: 0.5,
            discovery_rate: 0.0,
            vertical: 1.0,
            book_rate: 1.0,
            book_use: 1.0,
            noise: 0.02,
        });
        let report = sim.run();

        assert!(report.best_level > INITIAL_LEVEL);
        assert!(report.peak_level > report.samples[0].peak_level);
        assert!(report.cumulative_improvement > 0.0);
        assert_eq!(report.loss_events, 0);

        let best = report.best_curve();
        assert!(
            best.windows(2).all(|pair| pair[1] + 1e-5 >= pair[0]),
            "best level regressed: {best:?}"
        );
        let peaks = report.peak_curve();
        assert!(
            peaks.windows(2).all(|pair| pair[1] + EPS >= pair[0]),
            "peak regressed: {peaks:?}"
        );
        assert!(peaks.last().copied().unwrap_or(0.0) > peaks[0]);
    }

    #[test]
    fn imitation_noise_produces_variation() {
        let mut quiet = CultureSim::new(CultureConfig {
            seed: 33,
            noise: 0.0,
            ..config(33)
        });
        let mut noisy = CultureSim::new(CultureConfig {
            seed: 33,
            noise: 0.20,
            ..config(33)
        });
        for sim in [&mut quiet, &mut noisy] {
            sim.agents[0].skill = 0.6;
            sim.agents[1].skill = 0.6;
            sim.agents[0].knowledge[0] = 5.0;
            sim.traits[0].level = 5.0;
            sim.traits[0].peak = 5.0;
        }

        let mut quiet_gains = Vec::new();
        let mut noisy_gains = Vec::new();
        for _ in 0..24 {
            for (sim, gains) in [
                (&mut quiet, &mut quiet_gains),
                (&mut noisy, &mut noisy_gains),
            ] {
                sim.agents[1].knowledge[0] = 1.0;
                let outcome = sim.teach(0, 1, 0).expect("teacher is ahead");
                gains.push(outcome.gain);
            }
        }

        let spread = |values: &[f32]| {
            let min = values.iter().copied().fold(f32::INFINITY, f32::min);
            let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            max - min
        };
        assert!(spread(&quiet_gains) < 1e-6, "noiseless copies should match");
        assert!(
            spread(&noisy_gains) > 1e-4,
            "imitation noise should create variation: {noisy_gains:?}"
        );
        assert!(noisy_gains.iter().all(|&gain| gain >= 0.0));
    }

    #[test]
    fn books_preserve_traits_without_teachers() {
        let mut sim = CultureSim::new(CultureConfig {
            seed: 44,
            agents: 8,
            generations: 3,
            traits: 3,
            initial_traits: 3,
            teaching_pairs: 0,
            innovation_rate: 0.0,
            discovery_rate: 0.0,
            vertical: 0.0,
            book_rate: 1.0,
            book_use: 1.0,
            noise: 0.0,
        });
        let report = sim.run();

        assert_eq!(report.loss_events, 0);
        assert_eq!(report.known_traits, 3);
        assert!((report.best_level - INITIAL_LEVEL).abs() < EPS);
        assert!(report.transmissions > 0, "readers should consult books");
    }

    #[test]
    fn bounded_under_extreme_configuration() {
        let mut sim = CultureSim::new(CultureConfig {
            seed: 55,
            agents: usize::MAX,
            generations: u32::MAX,
            traits: usize::MAX,
            initial_traits: usize::MAX,
            teaching_pairs: usize::MAX,
            innovation_rate: f32::INFINITY,
            discovery_rate: f32::NAN,
            vertical: 2.0,
            book_rate: -1.0,
            book_use: f32::INFINITY,
            noise: f32::INFINITY,
        });

        assert_eq!(sim.agents().len(), MAX_AGENTS);
        assert_eq!(sim.traits().len(), MAX_TRAITS);
        assert_eq!(sim.config().generations, MAX_GENERATIONS);
        assert_eq!(sim.config().teaching_pairs, MAX_TEACHING_PAIRS);
        assert_eq!(sim.config().discovery_rate, 0.0);
        assert_eq!(sim.config().book_rate, 0.0);
        assert_eq!(sim.config().noise, 1.0);

        let sample = sim.step();
        assert_eq!(sample.population as usize, MAX_AGENTS);
        assert!(sample.best_level.is_finite());
        assert!(sample.mean_level.is_finite());
        assert!(sample.peak_level.is_finite());
        assert!((0.0..=MAX_LEVEL).contains(&sample.best_level));
        assert!((0.0..=MAX_LEVEL).contains(&sample.mean_level));
        assert!(sample.known_traits <= MAX_TRAITS as u32);
        assert_eq!(sim.samples().len(), 1);
        assert!(sim
            .traits()
            .iter()
            .all(|trait_| (0.0..=MAX_LEVEL).contains(&trait_.level)
                && (0.0..=MAX_LEVEL).contains(&trait_.peak)));
    }

    #[test]
    fn same_seed_reproduces_the_same_run() {
        let make = || CultureConfig {
            seed: 77,
            agents: 24,
            generations: 8,
            traits: 6,
            initial_traits: 2,
            teaching_pairs: 40,
            innovation_rate: 0.2,
            discovery_rate: 0.05,
            vertical: 0.7,
            book_rate: 0.4,
            book_use: 0.5,
            noise: 0.1,
        };
        let mut first = CultureSim::new(make());
        let mut second = CultureSim::new(make());
        let a = first.run();
        let b = second.run();

        assert_eq!(a, b);
        assert_eq!(first.traits(), second.traits());
        assert_eq!(first.agents(), second.agents());
        assert_eq!(first.library(), second.library());
    }

    /// Smoke run requested by the lab mission. Ignored by default; run with
    /// `cargo test --release lab_culture -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn smoke_100_agents_100_generations_prints_level_curve() {
        let mut sim = CultureSim::new(CultureConfig {
            seed: 0xC0_11_EC_71_0E_00_00_64,
            agents: 100,
            generations: 100,
            traits: 9,
            initial_traits: 3,
            teaching_pairs: 400,
            innovation_rate: 0.15,
            discovery_rate: 0.04,
            vertical: 0.9,
            book_rate: 0.7,
            book_use: 0.8,
            noise: 0.08,
        });
        let report = sim.run();
        println!("gen  best   mean   peak   known  fidelity  losses  improvements");
        for sample in report
            .samples
            .iter()
            .filter(|sample| sample.generation == 1 || sample.generation % 10 == 0)
        {
            println!(
                "{:>3}  {:>5.2}  {:>5.2}  {:>5.2}  {:>5}  {:>7.3}  {:>6}  {:>12}",
                sample.generation,
                sample.best_level,
                sample.mean_level,
                sample.peak_level,
                sample.known_traits,
                sample.mean_fidelity,
                sample.loss_events,
                sample.improvements
            );
        }
        println!(
            "final: best={:.2} mean={:.2} peak={:.2} fidelity={:.3} losses={} improvements={} cumulative={:.2}",
            report.best_level,
            report.mean_level,
            report.peak_level,
            report.transmission_fidelity,
            report.loss_events,
            report.improvements,
            report.cumulative_improvement
        );
        assert!(report.peak_level > INITIAL_LEVEL);
        assert!(report.cumulative_improvement > 0.0);
    }
}
