//! Open-ended exploration for the lab: novelty search + MAP-Elites + curriculum.
//!
//! This module is the "what next" layer above [`crate::lab_selection`] and
//! [`crate::lab_genome`]. It asks a population to produce behaviour that has
//! not been seen before, while still preferring genomes that perform well and
//! while filling the behaviour grid evenly.
//!
//! ```text
//! genome ──► behaviour descriptor ──► novelty archive ──► novelty score
//!    │                                     │
//!    └──► fitness ──► combined score ◄─────┘
//!                          │
//!                          ▼
//!                    selection ──► niche grid (MAP-Elites)
//!                          │             │
//!                          └──► curriculum frontier (empty cells)
//! ```
//!
//! # Novelty search
//!
//! [`NoveltyArchive`] keeps a bounded set of behaviour descriptors. The
//! novelty of a descriptor is the mean distance to its `k` nearest archived
//! entries, normalised into `[0, 1]`; an empty archive reports the maximum
//! novelty `1.0`. Genomes whose novelty crosses the configured threshold are
//! archived, so the archive grows only with genuinely new behaviour.
//!
//! # MAP-Elites and curriculum
//!
//! Every evaluated genome is inserted into a [`NicheGrid`], which keeps the
//! best genome per cell and reports coverage and QD (quality-diversity) score.
//! [`Curriculum`] refreshes a frontier of empty cells after every generation.
//! Reproduction is biased toward that frontier: a fraction of children pick
//! the parent nearest an empty niche and are steered toward the niche centre,
//! which grows coverage instead of letting the population pile up in a few
//! well-performing cells.
//!
//! # Deterministic and bounded
//!
//! There is no dependency on `rand`: every draw comes from
//! [`gene_key`](crate::gpu_evolution::gene_key), and genome variation uses the
//! deterministic CPU path of [`GpuEvolver`]. The novelty archive is capped at
//! [`MAX_NOVELTY_ARCHIVE`], populations at [`MAX_POPULATION`], and the niche
//! grid at [`crate::lab_selection::MAX_GRID_RESOLUTION`] squared.

use crate::gpu_evolution::{gene_key, GpuEvolver};
use crate::lab_genome::{LabArch, LabGenome, LabTraits};
use crate::lab_selection::{
    genetic_diversity, BehaviourDescriptor, NicheGrid, MAX_FITNESS, MAX_GRID_RESOLUTION,
};

/// Hard cap on archived behaviour descriptors (roughly 32 KiB per axis pair).
pub const MAX_NOVELTY_ARCHIVE: usize = 4096;
/// Default novelty archive capacity.
pub const DEFAULT_NOVELTY_ARCHIVE: usize = MAX_NOVELTY_ARCHIVE;
/// Default number of nearest neighbours that define novelty.
pub const DEFAULT_NOVELTY_K: usize = 15;
/// Upper bound on `k` so a novelty query stays cheap.
pub const MAX_NOVELTY_K: usize = 64;
/// Hard cap on the evolving population.
pub const MAX_POPULATION: usize = 4096;
/// Default population size.
pub const DEFAULT_POPULATION: usize = 128;
/// Descriptors closer than this are treated as duplicates and not archived.
const DUPLICATE_EPS: f32 = 1.0e-5;
const EPS: f32 = 1.0e-9;
const UNIT_SCALE: f32 = 1.0 / 16_777_216.0;

/// Domain tags keep the hash streams of independent decisions uncorrelated.
const DOMAIN_FOUNDER: u32 = 41;
const DOMAIN_SELECT: u32 = 42;
const DOMAIN_CURRICULUM: u32 = 43;
const DOMAIN_CHILD: u32 = 44;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Tuning for [`OpenEndedEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpenEndedConfig {
    /// Number of genomes in the population.
    pub population: usize,
    /// MAP-Elites bins per behaviour axis.
    pub resolution: usize,
    /// Neighbours averaged into a novelty score.
    pub novelty_k: usize,
    /// Weight of novelty in the combined selection score.
    pub novelty_weight: f32,
    /// Weight of normalised fitness in the combined selection score.
    pub fitness_weight: f32,
    /// Minimum novelty required to enter the archive.
    pub novelty_threshold: f32,
    /// Hard cap on archived descriptors.
    pub archive_capacity: usize,
    /// Probability that a child is aimed at a frontier niche.
    pub curriculum_bias: f32,
    /// How strongly a targeted child's behaviour is pulled to the niche centre.
    pub curriculum_steer: f32,
    /// Per-gene mutation probability for offspring.
    pub mutation_rate: f32,
    /// Fraction of the population copied unchanged from the top scores.
    pub elite_fraction: f32,
    /// Candidates sampled by one tournament draw.
    pub tournament_size: usize,
}

impl Default for OpenEndedConfig {
    fn default() -> Self {
        Self {
            population: DEFAULT_POPULATION,
            resolution: 8,
            novelty_k: DEFAULT_NOVELTY_K,
            novelty_weight: 0.5,
            fitness_weight: 1.0,
            novelty_threshold: 0.02,
            archive_capacity: DEFAULT_NOVELTY_ARCHIVE,
            curriculum_bias: 0.35,
            curriculum_steer: 0.5,
            mutation_rate: 0.08,
            elite_fraction: 0.1,
            tournament_size: 3,
        }
    }
}

impl OpenEndedConfig {
    /// Finite, in-range copy. Malformed weights fall back to the defaults.
    pub fn sanitized(self) -> Self {
        let defaults = Self::default();
        let population = self.population.clamp(2, MAX_POPULATION);
        let resolution = self.resolution.clamp(1, MAX_GRID_RESOLUTION);
        Self {
            population,
            resolution,
            novelty_k: self.novelty_k.clamp(1, MAX_NOVELTY_K),
            novelty_weight: weight(self.novelty_weight, defaults.novelty_weight),
            fitness_weight: weight(self.fitness_weight, defaults.fitness_weight),
            novelty_threshold: unit(self.novelty_threshold, defaults.novelty_threshold),
            archive_capacity: self.archive_capacity.clamp(1, MAX_NOVELTY_ARCHIVE),
            curriculum_bias: unit(self.curriculum_bias, defaults.curriculum_bias),
            curriculum_steer: unit(self.curriculum_steer, defaults.curriculum_steer),
            mutation_rate: unit(self.mutation_rate, defaults.mutation_rate),
            elite_fraction: unit(self.elite_fraction, defaults.elite_fraction).min(0.5),
            tournament_size: self.tournament_size.clamp(1, population),
        }
    }
}

fn weight(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0e6)
    } else {
        fallback
    }
}

fn unit(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        fallback
    }
}

// ---------------------------------------------------------------------------
// Novelty archive
// ---------------------------------------------------------------------------

/// Mean Euclidean distance between two descriptors, normalised into `[0, 1]`.
pub fn descriptor_distance(a: BehaviourDescriptor, b: BehaviourDescriptor) -> f32 {
    let a = a.clamped();
    let b = b.clamped();
    let da = a.aggression - b.aggression;
    let dc = a.curiosity - b.curiosity;
    // The diagonal of the unit square is sqrt(2); divide it out so the
    // largest possible distance is exactly 1.0.
    ((da * da + dc * dc) * 0.5).sqrt()
}

/// Bounded archive of behaviour descriptors used by novelty search.
///
/// Duplicate descriptors (within [`DUPLICATE_EPS`]) are ignored, so archive
/// growth tracks genuinely new behaviour. When the capacity is reached the
/// archive becomes a ring buffer and overwrites its oldest entry, keeping both
/// memory and query cost bounded.
#[derive(Clone, Debug)]
pub struct NoveltyArchive {
    capacity: usize,
    entries: Vec<BehaviourDescriptor>,
    next_slot: usize,
    insertions: u64,
    replacements: u64,
}

impl NoveltyArchive {
    /// Archive with `capacity` clamped into `1..=MAX_NOVELTY_ARCHIVE`.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.clamp(1, MAX_NOVELTY_ARCHIVE),
            entries: Vec::new(),
            next_slot: 0,
            insertions: 0,
            replacements: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn is_full(&self) -> bool {
        self.entries.len() >= self.capacity
    }

    /// Archived descriptors in insertion order (oldest first).
    pub fn entries(&self) -> &[BehaviourDescriptor] {
        &self.entries
    }

    /// Number of accepted (non-duplicate) insertions, including replacements.
    pub fn insertions(&self) -> u64 {
        self.insertions
    }

    /// Number of inserts that overwrote the oldest entry because the archive
    /// was already full.
    pub fn replacements(&self) -> u64 {
        self.replacements
    }

    /// Add a descriptor. Returns true when it was new and accepted.
    pub fn insert(&mut self, descriptor: BehaviourDescriptor) -> bool {
        let descriptor = descriptor.clamped();
        if self
            .entries
            .iter()
            .any(|entry| descriptor_distance(*entry, descriptor) <= DUPLICATE_EPS)
        {
            return false;
        }
        if self.entries.len() < self.capacity {
            self.entries.push(descriptor);
        } else {
            self.entries[self.next_slot] = descriptor;
            self.next_slot = (self.next_slot + 1) % self.capacity;
            self.replacements = self.replacements.saturating_add(1);
        }
        self.insertions = self.insertions.saturating_add(1);
        true
    }

    /// Mean distance to the `k` nearest archived descriptors.
    ///
    /// An empty archive has maximum novelty `1.0`. `k` is clamped to
    /// `1..=entries.len()`, so a tiny archive still yields a defined score.
    pub fn novelty(&self, descriptor: BehaviourDescriptor, k: usize) -> f32 {
        if self.entries.is_empty() {
            return 1.0;
        }
        let descriptor = descriptor.clamped();
        let mut distances: Vec<f32> = self
            .entries
            .iter()
            .map(|entry| descriptor_distance(*entry, descriptor))
            .collect();
        let k = k.clamp(1, distances.len());
        if k < distances.len() {
            // Partially sort: everything before index `k - 1` is <= the pivot,
            // which is all we need for the k-nearest mean.
            distances.select_nth_unstable_by(k - 1, |a, b| a.total_cmp(b));
        }
        let sum: f32 = distances[..k].iter().sum();
        (sum / k as f32).clamp(0.0, 1.0)
    }
}

// ---------------------------------------------------------------------------
// Curriculum
// ---------------------------------------------------------------------------

/// Round-robin frontier of empty MAP-Elites cells.
///
/// The engine refreshes the frontier from its grid once per generation. Every
/// [`next_target`](Self::next_target) moves the cursor, so consecutive children
/// aim at different empty niches instead of all drifting to the first gap.
#[derive(Clone, Debug)]
pub struct Curriculum {
    resolution: usize,
    frontier: Vec<usize>,
    cursor: usize,
    refreshes: u64,
    targets_issued: u64,
}

impl Curriculum {
    pub fn new(resolution: usize) -> Self {
        Self {
            resolution: resolution.clamp(1, MAX_GRID_RESOLUTION),
            frontier: Vec::new(),
            cursor: 0,
            refreshes: 0,
            targets_issued: 0,
        }
    }

    pub fn resolution(&self) -> usize {
        self.resolution
    }

    /// Flat indices (row-major) of the cells still empty in `grid`.
    pub fn frontier(&self) -> &[usize] {
        &self.frontier
    }

    pub fn frontier_len(&self) -> usize {
        self.frontier.len()
    }

    pub fn is_complete(&self) -> bool {
        self.frontier.is_empty()
    }

    pub fn refreshes(&self) -> u64 {
        self.refreshes
    }

    pub fn targets_issued(&self) -> u64 {
        self.targets_issued
    }

    /// Rebuild the frontier from the grid. Returns the number of empty cells.
    pub fn refresh(&mut self, grid: &NicheGrid) -> usize {
        self.resolution = grid.resolution();
        self.frontier.clear();
        for (index, cell) in grid.cells().iter().enumerate() {
            if cell.is_none() {
                self.frontier.push(index);
            }
        }
        if !self.frontier.is_empty() {
            self.cursor %= self.frontier.len();
        } else {
            self.cursor = 0;
        }
        self.refreshes = self.refreshes.saturating_add(1);
        self.frontier.len()
    }

    /// Descriptor at the centre of the next empty cell, advancing the cursor.
    pub fn next_target(&mut self) -> Option<BehaviourDescriptor> {
        if self.frontier.is_empty() {
            return None;
        }
        let index = self.frontier[self.cursor];
        self.cursor = (self.cursor + 1) % self.frontier.len();
        self.targets_issued = self.targets_issued.saturating_add(1);
        let resolution = self.resolution;
        let x = index % resolution;
        let y = index / resolution;
        Some(BehaviourDescriptor::new(
            (x as f32 + 0.5) / resolution as f32,
            (y as f32 + 0.5) / resolution as f32,
        ))
    }
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

/// Snapshot of one generation's open-ended search state.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OpenEndedMetrics {
    pub generation: u64,
    pub population: usize,
    /// Mean novelty of the current population in `[0, 1]`.
    pub novelty_mean: f32,
    pub novelty_max: f32,
    /// Current number of archived descriptors.
    pub archive_size: usize,
    /// Cumulative accepted archive insertions (discoveries, not size).
    pub archive_growth: u64,
    /// Inserts that overwrote the oldest archive entry.
    pub archive_replacements: u64,
    /// Fraction of MAP-Elites cells that hold an elite.
    pub coverage: f32,
    pub filled: usize,
    pub capacity: usize,
    /// Sum of elite fitness over filled cells.
    pub qd_score: f32,
    /// Best fitness seen in any generation.
    pub best_fitness: f32,
    pub mean_fitness: f32,
    /// Mean pairwise genetic distance, sampled and bounded by `lab_selection`.
    pub genetic_diversity: f32,
    /// Empty cells currently on the curriculum frontier.
    pub frontier: usize,
    pub curriculum_targets: u64,
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/// Default fitness used by [`OpenEndedEngine::step`].
///
/// It rewards a viable life history (speed, sensing, fertility, plasticity and
/// low metabolism) plus exploration, all read from the heritable traits. The
/// value lies in `[0, 1]`, so replacing it with an experiment-specific
/// evaluator via [`OpenEndedEngine::step_with`] needs no rescaling.
pub fn default_fitness(genome: &LabGenome) -> f32 {
    let traits = genome.traits;
    let survival = (traits.speed
        + traits.sensor_range
        + traits.fertility
        + traits.learning_rate
        + (1.0 - traits.metabolism))
        / 5.0;
    let exploration =
        0.5 * traits.curiosity + 0.25 * traits.aggression + 0.25 * traits.sensor_range;
    (0.7 * survival + 0.3 * exploration).clamp(0.0, 1.0)
}

fn sanitize_fitness(value: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0).min(MAX_FITNESS)
    } else {
        0.0
    }
}

fn founder_seed(seed: u64, index: u64) -> u64 {
    let lo = gene_key(seed, index, DOMAIN_FOUNDER, 0, 0) as u64;
    let hi = gene_key(seed, index, DOMAIN_FOUNDER, 1, 0) as u64;
    ((hi << 32) | lo).max(1)
}

fn steer_traits(traits: &mut LabTraits, target: BehaviourDescriptor, strength: f32) {
    let strength = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let target = target.clamped();
    traits.aggression += (target.aggression - traits.aggression) * strength;
    traits.curiosity += (target.curiosity - traits.curiosity) * strength;
    traits.clamp();
}

/// Novelty search + MAP-Elites + curriculum over [`LabGenome`].
///
/// Construct with [`Self::new`], then call [`Self::step`] or [`Self::run`].
/// Every decision is derived from `seed`, so two engines with the same seed and
/// configuration follow exactly the same trajectory.
pub struct OpenEndedEngine {
    seed: u64,
    arch: LabArch,
    config: OpenEndedConfig,
    population: Vec<LabGenome>,
    fitness: Vec<f32>,
    novelty: Vec<f32>,
    combined: Vec<f32>,
    archive: NoveltyArchive,
    grid: NicheGrid,
    curriculum: Curriculum,
    evolver: GpuEvolver,
    stream: u64,
    generation: u64,
    best_fitness: f32,
    best_genome: Option<LabGenome>,
}

impl OpenEndedEngine {
    /// Build an engine and evaluate its deterministic founder population.
    pub fn new(seed: u64, arch: LabArch, config: OpenEndedConfig) -> Self {
        let config = config.sanitized();
        let arch = if arch.is_valid() {
            arch
        } else {
            LabArch::default()
        };
        let mut population = Vec::with_capacity(config.population);
        for index in 0..config.population {
            population.push(LabGenome::random(founder_seed(seed, index as u64), arch));
        }
        let mut engine = Self {
            seed,
            arch,
            config,
            population,
            fitness: Vec::new(),
            novelty: Vec::new(),
            combined: Vec::new(),
            archive: NoveltyArchive::new(config.archive_capacity),
            grid: NicheGrid::new(config.resolution),
            curriculum: Curriculum::new(config.resolution),
            evolver: GpuEvolver::new(),
            stream: 0,
            generation: 0,
            best_fitness: 0.0,
            best_genome: None,
        };
        engine.evaluate(default_fitness);
        engine
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn arch(&self) -> LabArch {
        self.arch
    }

    pub fn config(&self) -> OpenEndedConfig {
        self.config
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn population(&self) -> &[LabGenome] {
        &self.population
    }

    pub fn archive(&self) -> &NoveltyArchive {
        &self.archive
    }

    pub fn grid(&self) -> &NicheGrid {
        &self.grid
    }

    pub fn curriculum(&self) -> &Curriculum {
        &self.curriculum
    }

    /// Best genome found so far and its fitness.
    pub fn best(&self) -> Option<(&LabGenome, f32)> {
        self.best_genome
            .as_ref()
            .map(|genome| (genome, self.best_fitness))
    }

    /// Current novelty/fitness/archive/coverage summary.
    pub fn metrics(&self) -> OpenEndedMetrics {
        let count = self.fitness.len();
        let mut fitness_sum = 0.0f32;
        let mut novelty_sum = 0.0f32;
        let mut novelty_max = 0.0f32;
        for index in 0..count {
            fitness_sum += self.fitness[index];
            novelty_sum += self.novelty[index];
            novelty_max = novelty_max.max(self.novelty[index]);
        }
        let population = self.population.len();
        let novelty_mean = if count == 0 {
            0.0
        } else {
            novelty_sum / count as f32
        };
        let mean_fitness = if count == 0 {
            0.0
        } else {
            fitness_sum / count as f32
        };
        OpenEndedMetrics {
            generation: self.generation,
            population,
            novelty_mean,
            novelty_max,
            archive_size: self.archive.len(),
            archive_growth: self.archive.insertions(),
            archive_replacements: self.archive.replacements(),
            coverage: self.grid.coverage(),
            filled: self.grid.filled(),
            capacity: self.grid.capacity(),
            qd_score: self.grid.qd_score(),
            best_fitness: self.best_fitness,
            mean_fitness,
            genetic_diversity: genetic_diversity(&self.population),
            frontier: self.curriculum.frontier_len(),
            curriculum_targets: self.curriculum.targets_issued(),
        }
    }

    /// Advance one generation and return the new metrics.
    pub fn step(&mut self) -> OpenEndedMetrics {
        self.step_with(default_fitness)
    }

    /// Advance one generation with a caller-supplied fitness function.
    ///
    /// The function is called once per genome of the *new* generation.
    pub fn step_with<F>(&mut self, fitness_fn: F) -> OpenEndedMetrics
    where
        F: FnMut(&LabGenome) -> f32,
    {
        self.population = self.breed_next();
        self.generation = self.generation.saturating_add(1);
        self.evaluate(fitness_fn);
        self.metrics()
    }

    /// Advance `generations` generations and return the final metrics.
    pub fn run(&mut self, generations: usize) -> OpenEndedMetrics {
        for _ in 0..generations {
            self.step();
        }
        self.metrics()
    }

    /// Score the current population against the archive from the previous
    /// generation, then grow the archive, the MAP-Elites grid and the global
    /// best. Novelty is always measured before insertion so a genome is not
    /// compared with itself.
    fn evaluate<F>(&mut self, mut fitness_fn: F)
    where
        F: FnMut(&LabGenome) -> f32,
    {
        let count = self.population.len();
        self.fitness.clear();
        self.novelty.clear();
        self.combined.clear();
        self.fitness.reserve(count);
        self.novelty.reserve(count);
        self.combined.reserve(count);

        let mut max_fitness = 0.0f32;
        for genome in &self.population {
            let value = sanitize_fitness(fitness_fn(genome));
            let descriptor = BehaviourDescriptor::from_genome(genome);
            let novelty = self.archive.novelty(descriptor, self.config.novelty_k);
            max_fitness = max_fitness.max(value);
            self.fitness.push(value);
            self.novelty.push(novelty);
        }
        for index in 0..count {
            let normalised = if max_fitness > EPS {
                (self.fitness[index] / max_fitness).clamp(0.0, 1.0)
            } else {
                0.0
            };
            self.combined.push(
                self.config.fitness_weight * normalised
                    + self.config.novelty_weight * self.novelty[index],
            );
        }

        for index in 0..count {
            if self.novelty[index] >= self.config.novelty_threshold {
                self.archive
                    .insert(BehaviourDescriptor::from_genome(&self.population[index]));
            }
            let value = self.fitness[index];
            self.grid.insert(&self.population[index], value);
            if value > self.best_fitness {
                self.best_fitness = value;
                self.best_genome = Some(self.population[index].clone());
            }
        }
    }

    fn breed_next(&mut self) -> Vec<LabGenome> {
        let count = self.population.len();
        let mut next = Vec::with_capacity(count);
        if count == 0 {
            return next;
        }

        // The frontier is refreshed after the grid has absorbed the current
        // generation, so children aim at niches that are still empty.
        self.curriculum.refresh(&self.grid);

        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by(|&a, &b| {
            self.combined[b]
                .total_cmp(&self.combined[a])
                .then_with(|| self.population[a].id.cmp(&self.population[b].id))
        });
        let elite_count =
            ((count as f32 * self.config.elite_fraction).ceil() as usize).clamp(1, count);
        for &index in &order[..elite_count] {
            next.push(self.population[index].clone());
        }

        // Always keep the fittest genome, even if novelty pressure would have
        // pushed it out of the combined-score elite set.
        let mut best_index = 0usize;
        for index in 1..count {
            if self.fitness[index] > self.fitness[best_index] {
                best_index = index;
            }
        }
        if next.len() < count
            && !next
                .iter()
                .any(|genome| genome.id == self.population[best_index].id)
        {
            next.push(self.population[best_index].clone());
        }

        while next.len() < count {
            let target = if self.config.curriculum_bias > 0.0
                && self.next_unit() < self.config.curriculum_bias
            {
                self.curriculum.next_target()
            } else {
                None
            };
            let first = match target {
                Some(target) => self.nearest_to(target),
                None => self.tournament(),
            };
            let second = self.tournament();
            let child_seed = self.next_child_seed();
            let mut child = LabGenome::crossover(
                &self.population[first],
                &self.population[second],
                &mut self.evolver,
                child_seed,
            );
            child.mutate(
                &mut self.evolver,
                self.config.mutation_rate,
                child_seed ^ 0x9e37_79b9_7f4a_7c15,
            );
            if let Some(target) = target {
                steer_traits(&mut child.traits, target, self.config.curriculum_steer);
            }
            next.push(child);
        }
        next.truncate(count);
        next
    }

    fn tournament(&mut self) -> usize {
        let count = self.population.len();
        debug_assert!(count > 0);
        let draws = self.config.tournament_size.clamp(1, count);
        let mut best = self.next_index(count);
        for _ in 1..draws {
            let index = self.next_index(count);
            if self.combined[index] > self.combined[best] {
                best = index;
            }
        }
        best
    }

    fn nearest_to(&self, target: BehaviourDescriptor) -> usize {
        let mut best = 0usize;
        let mut best_distance = f32::INFINITY;
        for (index, genome) in self.population.iter().enumerate() {
            let distance = descriptor_distance(BehaviourDescriptor::from_genome(genome), target);
            if distance < best_distance {
                best_distance = distance;
                best = index;
            }
        }
        best
    }

    fn next_key(&mut self, domain: u32) -> u32 {
        let key = gene_key(self.seed, self.stream, domain, 0, 0);
        self.stream = self.stream.wrapping_add(1);
        key
    }

    fn next_unit(&mut self) -> f32 {
        (self.next_key(DOMAIN_CURRICULUM) >> 8) as f32 * UNIT_SCALE
    }

    fn next_index(&mut self, len: usize) -> usize {
        debug_assert!(len > 0);
        (self.next_key(DOMAIN_SELECT) as usize) % len
    }

    fn next_child_seed(&mut self) -> u64 {
        let lo = self.next_key(DOMAIN_CHILD) as u64;
        let hi = self.next_key(DOMAIN_CHILD) as u64;
        ((hi << 32) | lo).max(1)
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn shaped(seed: u64, aggression: f32, curiosity: f32) -> LabGenome {
        let mut genome = LabGenome::random(seed, LabArch::default());
        genome.traits.aggression = aggression;
        genome.traits.curiosity = curiosity;
        genome
    }

    #[test]
    fn novelty_falls_as_archive_fills() {
        let mut archive = NoveltyArchive::new(128);
        let probe = BehaviourDescriptor::new(0.5, 0.5);
        assert_eq!(archive.novelty(probe, 5), 1.0);

        let mut novelties = Vec::new();
        // Four rings around the probe, each closer than the previous one. The
        // k-nearest mean must fall as denser rings enter the archive.
        for batch in 0..4u32 {
            let radius = 0.4 - 0.1 * batch as f32;
            for index in 0..8u32 {
                let angle = index as f32 * std::f32::consts::TAU / 8.0;
                let descriptor = BehaviourDescriptor::new(
                    (0.5 + radius * angle.cos()).clamp(0.0, 1.0),
                    (0.5 + radius * angle.sin()).clamp(0.0, 1.0),
                );
                assert!(archive.insert(descriptor));
            }
            novelties.push(archive.novelty(probe, 5));
        }

        assert_eq!(novelties.len(), 4);
        for pair in novelties.windows(2) {
            assert!(
                pair[1] < pair[0],
                "novelty must fall as the archive densifies: {novelties:?}"
            );
        }
        assert!(novelties[3] < 1.0);
        assert_eq!(archive.len(), 32);
    }

    #[test]
    fn curriculum_targets_empty_niches() {
        let mut grid = NicheGrid::new(2);
        let genome = shaped(7, 0.25, 0.25);
        assert!(grid.insert(&genome, 1.0));
        assert_eq!(grid.filled(), 1);

        let mut curriculum = Curriculum::new(2);
        assert_eq!(curriculum.refresh(&grid), 3);
        assert_eq!(curriculum.frontier_len(), 3);

        let mut cells = Vec::new();
        for step in 0..3 {
            let target = curriculum.next_target().expect("one empty niche remains");
            let (x, y) = grid.cell_index(target);
            let flat = y * grid.resolution() + x;
            assert!(
                grid.cells()[flat].is_none(),
                "curriculum must target empty cells, got ({x}, {y})"
            );
            cells.push(flat);

            let mut elite = shaped(100 + step as u64, target.aggression, target.curiosity);
            elite.traits.aggression = target.aggression;
            elite.traits.curiosity = target.curiosity;
            assert!(grid.insert(&elite, 2.0 + step as f32));
        }
        cells.sort_unstable();
        cells.dedup();
        assert_eq!(cells.len(), 3, "targets should be distinct niches");

        assert_eq!(curriculum.refresh(&grid), 0);
        assert!(curriculum.is_complete());
        assert_eq!(curriculum.next_target(), None);
        assert!((grid.coverage() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn coverage_grows_with_curriculum() {
        let config = OpenEndedConfig {
            population: 16,
            resolution: 6,
            curriculum_bias: 1.0,
            curriculum_steer: 1.0,
            ..OpenEndedConfig::default()
        };
        let mut engine = OpenEndedEngine::new(11, LabArch::default(), config);
        let start = engine.metrics();
        assert!(
            start.coverage < 1.0,
            "founders should leave empty niches, coverage={}",
            start.coverage
        );

        let end = engine.run(12);
        assert!(
            end.filled > start.filled,
            "curriculum should fill niches: {} -> {}",
            start.filled,
            end.filled
        );
        assert!(end.coverage > start.coverage);
        assert!(end.qd_score > 0.0);
        assert!(end.filled <= end.capacity);
        assert!(end.curriculum_targets > 0);
    }

    #[test]
    fn bounded_and_deterministic() {
        let mut archive = NoveltyArchive::new(usize::MAX);
        assert_eq!(archive.capacity(), MAX_NOVELTY_ARCHIVE);
        for index in 0..MAX_NOVELTY_ARCHIVE + 500 {
            let aggression = (index % 67) as f32 / 66.0;
            let curiosity = ((index / 67) % 67) as f32 / 66.0;
            archive.insert(BehaviourDescriptor::new(aggression, curiosity));
        }
        assert_eq!(archive.len(), MAX_NOVELTY_ARCHIVE);
        assert!(archive.len() <= archive.capacity());
        assert!(archive.replacements() > 0);
        assert!(archive.insertions() > MAX_NOVELTY_ARCHIVE as u64);

        let config = OpenEndedConfig {
            population: 24,
            resolution: 5,
            archive_capacity: 32,
            ..OpenEndedConfig::default()
        };
        let run = |seed: u64| {
            let mut engine = OpenEndedEngine::new(seed, LabArch::default(), config);
            for _ in 0..8 {
                engine.step();
            }
            (
                engine.population().iter().map(|g| g.id).collect::<Vec<_>>(),
                engine.metrics(),
            )
        };
        let first = run(9);
        let second = run(9);
        assert_eq!(first.0, second.0, "same seed must replay exactly");
        assert_eq!(first.1, second.1);
        assert_ne!(first.0, run(10).0, "different seeds should diverge");
        assert!(first.1.archive_size <= 32);
        assert!(first.1.filled <= first.1.capacity);
    }

    #[test]
    #[ignore = "manual smoke run: 500 genomes for 100 generations"]
    fn smoke_500_genomes_100_generations() {
        let config = OpenEndedConfig {
            population: 500,
            resolution: 16,
            ..OpenEndedConfig::default()
        };
        let mut engine = OpenEndedEngine::new(0x5eed_0f0e, LabArch::default(), config);
        let start = engine.metrics();
        let end = engine.run(100);
        println!(
            "lab_openended smoke: pop={} generations={} coverage {:.3} -> {:.3} ({}/{}), \
             qd {:.1} -> {:.1}, novelty {:.4}, archive {}/{} (growth {}, replacements {}), \
             best {:.4}, diversity {:.4}, frontier {}",
            end.population,
            end.generation,
            start.coverage,
            end.coverage,
            end.filled,
            end.capacity,
            start.qd_score,
            end.qd_score,
            end.novelty_mean,
            end.archive_size,
            MAX_NOVELTY_ARCHIVE,
            end.archive_growth,
            end.archive_replacements,
            end.best_fitness,
            end.genetic_diversity,
            end.frontier,
        );
        assert!(end.coverage > 0.0);
        assert!(end.best_fitness > 0.0);
        assert!(end.archive_size <= MAX_NOVELTY_ARCHIVE);
        assert!(end.filled <= end.capacity);
    }
}
