//! Real selection, niches and diversity for the research core.
//!
//! This module is the "who reproduces next" layer of the lab. It is standalone:
//! no renderer, no simulation tick and no global RNG. Every random draw comes
//! from the stateless [`gene_key`] hash, so a run is reproducible from its seed
//! on every machine.
//!
//! ```text
//! OrganismStats ──fitness──▶ Candidate ──Selector──▶ SelectionPlan
//!                                  │
//!                                  ├── NicheGrid  (MAP-Elites over behaviour)
//!                                  └── Ecosystem  (extinction/immigration)
//!
//! population ──genetic_distance / trait_variance──▶ DiversityReport
//! ```
//!
//! # Fitness
//!
//! [`fitness`] combines three observable life-history outcomes:
//!
//! * survival  - ticks survived,
//! * energy    - energy gained while alive,
//! * offspring - successful births.
//!
//! Weights are configurable and sanitised to non-negative finite values, and
//! the result is clamped into `[0, MAX_FITNESS]`. A malformed stat (negative or
//! non-finite) contributes zero rather than poisoning the ranking.
//!
//! # Selection
//!
//! * [`Selector::tournament`] samples `k` candidates and keeps the fittest.
//! * [`Selector::roulette`] samples proportionally to fitness.
//! * [`plan_generation`] always keeps the top `elite_count` candidates
//!   (elitism) and then draws `parent_count` parents.
//!
//! # Niches
//!
//! [`NicheGrid`] is a small MAP-Elites archive over two behavioural
//! descriptors, aggression and curiosity. Each cell stores the best genome seen
//! for that behaviour; [`NicheGrid::coverage`] and [`NicheGrid::qd_score`]
//! report how much of the behaviour space is filled and how good the elites
//! are.
//!
//! # Bounded and deterministic
//!
//! * Grid capacity is at most `MAX_GRID_RESOLUTION^2` cells.
//! * Parent plans are capped at [`MAX_SELECTION_COUNT`].
//! * Diversity pair sampling inspects at most [`MAX_DIVERSITY_SAMPLES`]
//!   genomes, so it stays cheap for large populations.
//! * Ecosystem populations are capped at [`MAX_ECOSYSTEM_POPULATION`].

use crate::gpu_evolution::{gene_key, GENE_LIMIT};
use crate::lab_genome::{LabArch, LabGenome, N_TRAITS, TRAIT_MAX, TRAIT_MIN};

/// Largest fitness value accepted, so archive sums stay finite.
pub const MAX_FITNESS: f32 = 1.0e12;
/// Largest weight accepted by [`FitnessWeights`].
pub const MAX_FITNESS_WEIGHT: f32 = 1.0e6;
/// Largest energy contribution accepted by [`OrganismStats`].
pub const MAX_ENERGY: f32 = 1.0e6;
/// Largest MAP-Elites resolution (at most 4096 cells).
pub const MAX_GRID_RESOLUTION: usize = 64;
/// Default MAP-Elites resolution (64 cells).
pub const DEFAULT_GRID_RESOLUTION: usize = 8;
/// Upper bound on the number of parents produced by [`plan_generation`].
pub const MAX_SELECTION_COUNT: usize = 4096;
/// Genomes inspected by [`genetic_diversity`] (pairwise work stays bounded).
pub const MAX_DIVERSITY_SAMPLES: usize = 64;
/// Upper bound on an ecosystem population.
pub const MAX_ECOSYSTEM_POPULATION: usize = 100_000;

const EPS: f32 = 1.0e-9;
/// Domain tag for selection draws.
const DOMAIN_SELECT: u32 = 11;
/// Domain tag for immigrant founder seeds.
const DOMAIN_IMMIGRANT: u32 = 12;
const UNIT_SCALE: f32 = 1.0 / 16_777_216.0;

// ---------------------------------------------------------------------------
// Fitness
// ---------------------------------------------------------------------------

/// Observable outcome of one organism's life.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OrganismStats {
    /// Ticks survived.
    pub ticks_survived: u32,
    /// Total energy gained while alive.
    pub energy: f32,
    /// Number of successful offspring.
    pub offspring: u32,
}

impl OrganismStats {
    pub const fn new(ticks_survived: u32, energy: f32, offspring: u32) -> Self {
        Self {
            ticks_survived,
            energy,
            offspring,
        }
    }

    /// Finite, non-negative view of the stats.
    fn sanitized(self) -> Self {
        Self {
            ticks_survived: self.ticks_survived,
            energy: finite_non_negative(self.energy, MAX_ENERGY),
            offspring: self.offspring,
        }
    }
}

/// Relative importance of survival, energy and offspring.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitnessWeights {
    pub survival: f32,
    pub energy: f32,
    pub offspring: f32,
}

impl Default for FitnessWeights {
    fn default() -> Self {
        // Offspring dominate, but survival and energy still break ties.
        Self {
            survival: 1.0,
            energy: 0.5,
            offspring: 8.0,
        }
    }
}

impl FitnessWeights {
    pub const fn new(survival: f32, energy: f32, offspring: f32) -> Self {
        Self {
            survival,
            energy,
            offspring,
        }
    }

    /// Non-negative finite copy with NaN/infinity replaced by defaults.
    pub fn sanitized(self) -> Self {
        let defaults = Self::default();
        Self {
            survival: finite_weight(self.survival, defaults.survival),
            energy: finite_weight(self.energy, defaults.energy),
            offspring: finite_weight(self.offspring, defaults.offspring),
        }
    }

    /// Fitness of one life history under these weights.
    pub fn score(self, stats: OrganismStats) -> f32 {
        fitness(stats, self)
    }
}

/// Fitness from survival, energy and offspring.
pub fn fitness(stats: OrganismStats, weights: FitnessWeights) -> f32 {
    let stats = stats.sanitized();
    let weights = weights.sanitized();
    let raw = weights.survival * stats.ticks_survived as f32
        + weights.energy * stats.energy
        + weights.offspring * stats.offspring as f32;
    finite_non_negative(raw, MAX_FITNESS)
}

/// A genome together with the life history it produced.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub genome: LabGenome,
    pub stats: OrganismStats,
}

impl Candidate {
    pub fn new(genome: LabGenome, stats: OrganismStats) -> Self {
        Self { genome, stats }
    }

    pub fn fitness(&self, weights: FitnessWeights) -> f32 {
        fitness(self.stats, weights)
    }
}

/// Fitness clamped into `[0, MAX_FITNESS]`; malformed values become zero.
fn finite_non_negative(value: f32, max: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0).min(max)
    } else {
        0.0
    }
}

fn finite_weight(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, MAX_FITNESS_WEIGHT)
    } else {
        fallback
    }
}

// ---------------------------------------------------------------------------
// Selection
// ---------------------------------------------------------------------------

/// How parents are drawn from a population.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SelectionMethod {
    /// Sample `k` candidates, keep the fittest.
    #[default]
    Tournament,
    /// Sample proportionally to fitness.
    Roulette,
}

/// Shape of one generation's selection plan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelectionParams {
    pub method: SelectionMethod,
    /// Best candidates copied unchanged into the next generation.
    pub elite_count: usize,
    /// Parent indices to draw for breeding.
    pub parent_count: usize,
    /// Tournament size (clamped to the population length).
    pub tournament_size: usize,
}

impl Default for SelectionParams {
    fn default() -> Self {
        Self {
            method: SelectionMethod::Tournament,
            elite_count: 2,
            parent_count: 32,
            tournament_size: 3,
        }
    }
}

impl SelectionParams {
    pub const fn new(
        method: SelectionMethod,
        elite_count: usize,
        parent_count: usize,
        tournament_size: usize,
    ) -> Self {
        Self {
            method,
            elite_count,
            parent_count,
            tournament_size,
        }
    }
}

/// Result of [`plan_generation`] as population indices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectionPlan {
    pub method: SelectionMethod,
    /// Indices of the preserved elites, best first.
    pub elites: Vec<usize>,
    /// Indices drawn as breeding parents (may repeat).
    pub parents: Vec<usize>,
}

impl SelectionPlan {
    /// Index of the single best candidate, when one exists.
    pub fn best_elite(&self) -> Option<usize> {
        self.elites.first().copied()
    }

    pub fn is_empty(&self) -> bool {
        self.elites.is_empty() && self.parents.is_empty()
    }
}

/// Deterministic fitness-proportionate / tournament selector.
///
/// The selector owns a counter-based stream. Two selectors created with the
/// same seed make the same sequence of draws, regardless of the population
/// contents, which makes selection replayable from the seed alone.
#[derive(Clone, Debug)]
pub struct Selector {
    weights: FitnessWeights,
    seed: u64,
    stream: u64,
}

impl Selector {
    pub fn new(seed: u64, weights: FitnessWeights) -> Self {
        Self {
            weights: weights.sanitized(),
            seed,
            stream: 0,
        }
    }

    pub fn with_defaults(seed: u64) -> Self {
        Self::new(seed, FitnessWeights::default())
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn weights(&self) -> FitnessWeights {
        self.weights
    }

    pub fn set_weights(&mut self, weights: FitnessWeights) {
        self.weights = weights.sanitized();
    }

    fn next_key(&mut self) -> u32 {
        let key = gene_key(self.seed, self.stream, DOMAIN_SELECT, 0, 0);
        self.stream = self.stream.wrapping_add(1);
        key
    }

    fn next_unit(&mut self) -> f32 {
        (self.next_key() >> 8) as f32 * UNIT_SCALE
    }

    fn next_index(&mut self, len: usize) -> usize {
        debug_assert!(len > 0);
        (self.next_key() as usize) % len
    }

    /// Tournament selection: sample `size` candidates, return the fittest.
    ///
    /// `size` is clamped into `1..=population.len()`. Empty input returns
    /// `None` without consuming a draw.
    pub fn tournament(&mut self, population: &[Candidate], size: usize) -> Option<usize> {
        if population.is_empty() {
            return None;
        }
        let draws = size.clamp(1, population.len());
        let mut best = self.next_index(population.len());
        let mut best_fitness = population[best].fitness(self.weights);
        for _ in 1..draws {
            let index = self.next_index(population.len());
            let score = population[index].fitness(self.weights);
            if score > best_fitness {
                best = index;
                best_fitness = score;
            }
        }
        Some(best)
    }

    /// Roulette-wheel selection proportional to fitness.
    ///
    /// A population with no positive fitness (or a non-finite total) falls back
    /// to a uniform draw, so selection never panics or gets stuck.
    pub fn roulette(&mut self, population: &[Candidate]) -> Option<usize> {
        if population.is_empty() {
            return None;
        }
        let total: f32 = population
            .iter()
            .map(|candidate| candidate.fitness(self.weights).max(0.0))
            .sum();
        if !total.is_finite() || total <= EPS {
            return Some(self.next_index(population.len()));
        }
        let target = self.next_unit() * total;
        let mut cumulative = 0.0;
        for (index, candidate) in population.iter().enumerate() {
            cumulative += candidate.fitness(self.weights).max(0.0);
            if cumulative >= target {
                return Some(index);
            }
        }
        Some(population.len() - 1)
    }

    /// Draw one parent with the requested method.
    pub fn select(
        &mut self,
        population: &[Candidate],
        method: SelectionMethod,
        tournament_size: usize,
    ) -> Option<usize> {
        match method {
            SelectionMethod::Tournament => self.tournament(population, tournament_size),
            SelectionMethod::Roulette => self.roulette(population),
        }
    }

    /// Draw `count` parents, bounded by [`MAX_SELECTION_COUNT`].
    pub fn select_many(
        &mut self,
        population: &[Candidate],
        method: SelectionMethod,
        tournament_size: usize,
        count: usize,
    ) -> Vec<usize> {
        let count = count.min(MAX_SELECTION_COUNT);
        let mut parents = Vec::with_capacity(count);
        if population.is_empty() {
            return parents;
        }
        for _ in 0..count {
            if let Some(index) = self.select(population, method, tournament_size) {
                parents.push(index);
            }
        }
        parents
    }
}

/// Candidate indices sorted by fitness, best first.
///
/// Ties are broken by genome id (ascending) so ranking is stable and
/// deterministic even for identical scores.
pub fn ranking(population: &[Candidate], weights: FitnessWeights) -> Vec<usize> {
    let weights = weights.sanitized();
    let mut order: Vec<usize> = (0..population.len()).collect();
    order.sort_by(|&a, &b| {
        let fa = population[a].fitness(weights);
        let fb = population[b].fitness(weights);
        fb.total_cmp(&fa)
            .then_with(|| population[a].genome.id.cmp(&population[b].genome.id))
    });
    order
}

/// Top `count` candidates as clones, best first.
pub fn elites(population: &[Candidate], weights: FitnessWeights, count: usize) -> Vec<Candidate> {
    ranking(population, weights)
        .into_iter()
        .take(count.min(population.len()))
        .map(|index| population[index].clone())
        .collect()
}

/// Build a generation plan: elites preserved, parents drawn.
///
/// Elitism is applied before any stochastic draw, so the best candidate is
/// always in `plan.elites` (assuming a non-empty population and
/// `elite_count > 0`).
pub fn plan_generation(
    selector: &mut Selector,
    population: &[Candidate],
    params: SelectionParams,
) -> SelectionPlan {
    let order = ranking(population, selector.weights);
    let elite_count = params.elite_count.min(population.len());
    let elites = order[..elite_count].to_vec();
    let parent_count = params.parent_count.min(MAX_SELECTION_COUNT);
    let parents = selector.select_many(
        population,
        params.method,
        params.tournament_size,
        parent_count,
    );
    SelectionPlan {
        method: params.method,
        elites,
        parents,
    }
}

// ---------------------------------------------------------------------------
// MAP-Elites niches
// ---------------------------------------------------------------------------

fn clamp_trait(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(TRAIT_MIN, TRAIT_MAX)
    } else {
        TRAIT_MIN
    }
}

/// Two behavioural axes used by the niche archive.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BehaviourDescriptor {
    pub aggression: f32,
    pub curiosity: f32,
}

impl BehaviourDescriptor {
    pub const fn new(aggression: f32, curiosity: f32) -> Self {
        Self {
            aggression,
            curiosity,
        }
    }

    /// Read the descriptor from a genome's heritable traits.
    pub fn from_genome(genome: &LabGenome) -> Self {
        Self {
            aggression: genome.traits.aggression,
            curiosity: genome.traits.curiosity,
        }
    }

    /// Both axes clamped into the trait range.
    pub fn clamped(self) -> Self {
        Self {
            aggression: clamp_trait(self.aggression),
            curiosity: clamp_trait(self.curiosity),
        }
    }
}

/// Best genome found for one behaviour cell.
#[derive(Clone, Debug, PartialEq)]
pub struct NicheElite {
    pub genome: LabGenome,
    pub fitness: f32,
    pub descriptor: BehaviourDescriptor,
}

/// Aggregate coverage/quality of a [`NicheGrid`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NicheStats {
    pub filled: usize,
    pub capacity: usize,
    /// `filled / capacity` in `[0, 1]`.
    pub coverage: f32,
    /// Sum of the best fitness in every filled cell.
    pub qd_score: f32,
}

/// MAP-Elites archive over [`BehaviourDescriptor`].
///
/// Memory is exactly `resolution^2` cells. Inserting a genome only replaces a
/// cell when its fitness is strictly better, which keeps ties deterministic
/// (first writer wins).
#[derive(Clone, Debug)]
pub struct NicheGrid {
    resolution: usize,
    cells: Vec<Option<NicheElite>>,
    filled: usize,
}

impl NicheGrid {
    /// Grid with `resolution` bins per axis, clamped to
    /// `1..=MAX_GRID_RESOLUTION`.
    pub fn new(resolution: usize) -> Self {
        let resolution = resolution.clamp(1, MAX_GRID_RESOLUTION);
        Self {
            resolution,
            cells: vec![None; resolution * resolution],
            filled: 0,
        }
    }

    pub fn with_default_resolution() -> Self {
        Self::new(DEFAULT_GRID_RESOLUTION)
    }

    pub fn resolution(&self) -> usize {
        self.resolution
    }

    pub fn capacity(&self) -> usize {
        self.cells.len()
    }

    pub fn filled(&self) -> usize {
        self.filled
    }

    /// Fraction of cells that hold an elite.
    pub fn coverage(&self) -> f32 {
        self.filled as f32 / self.cells.len() as f32
    }

    /// Quality-diversity score: summed fitness of all cell elites.
    pub fn qd_score(&self) -> f32 {
        let total: f64 = self
            .cells
            .iter()
            .flatten()
            .map(|elite| f64::from(elite.fitness))
            .sum();
        total.min(f64::from(f32::MAX)) as f32
    }

    pub fn stats(&self) -> NicheStats {
        NicheStats {
            filled: self.filled,
            capacity: self.capacity(),
            coverage: self.coverage(),
            qd_score: self.qd_score(),
        }
    }

    /// Cell `(x, y)` for a descriptor. Out-of-range values are clamped.
    pub fn cell_index(&self, descriptor: BehaviourDescriptor) -> (usize, usize) {
        let descriptor = descriptor.clamped();
        let last = self.resolution - 1;
        let scale = self.resolution as f32;
        let x = ((descriptor.aggression * scale) as usize).min(last);
        let y = ((descriptor.curiosity * scale) as usize).min(last);
        (x, y)
    }

    fn flat_index(&self, descriptor: BehaviourDescriptor) -> usize {
        let (x, y) = self.cell_index(descriptor);
        y * self.resolution + x
    }

    /// Insert a genome using its own traits as the descriptor.
    pub fn insert(&mut self, genome: &LabGenome, fitness: f32) -> bool {
        self.insert_at(genome, fitness, BehaviourDescriptor::from_genome(genome))
    }

    /// Insert a genome into an explicit descriptor cell.
    ///
    /// Returns true when the cell was empty or the new fitness is better.
    pub fn insert_at(
        &mut self,
        genome: &LabGenome,
        fitness: f32,
        descriptor: BehaviourDescriptor,
    ) -> bool {
        let descriptor = descriptor.clamped();
        let fitness = finite_non_negative(fitness, MAX_FITNESS);
        let index = self.flat_index(descriptor);
        let replace = match &self.cells[index] {
            Some(existing) => fitness > existing.fitness,
            None => true,
        };
        if replace {
            if self.cells[index].is_none() {
                self.filled += 1;
            }
            self.cells[index] = Some(NicheElite {
                genome: genome.clone(),
                fitness,
                descriptor,
            });
        }
        replace
    }

    /// Insert every candidate with its current fitness. Returns the number of
    /// archives that improved a cell.
    pub fn insert_population(
        &mut self,
        population: &[Candidate],
        weights: FitnessWeights,
    ) -> usize {
        population
            .iter()
            .filter(|candidate| self.insert(&candidate.genome, candidate.fitness(weights)))
            .count()
    }

    /// Highest-fitness elite anywhere in the grid (ties favour lower genome id).
    pub fn best(&self) -> Option<&NicheElite> {
        self.cells.iter().flatten().max_by(|a, b| {
            a.fitness
                .total_cmp(&b.fitness)
                .then_with(|| b.genome.id.cmp(&a.genome.id))
        })
    }

    /// All filled cells, in row-major order.
    pub fn iter(&self) -> impl Iterator<Item = &NicheElite> {
        self.cells.iter().flatten()
    }

    pub fn cells(&self) -> &[Option<NicheElite>] {
        &self.cells
    }
}

// ---------------------------------------------------------------------------
// Diversity
// ---------------------------------------------------------------------------

/// Normalised genetic distance in `[0, 1]`.
///
/// Half the score is the mean absolute weight difference divided by the full
/// `[-GENE_LIMIT, GENE_LIMIT]` range, half is the mean absolute trait
/// difference. Only the shared weight prefix is compared, so mixed
/// architectures never panic. Identical genomes score exactly `0.0`.
pub fn genetic_distance(a: &LabGenome, b: &LabGenome) -> f32 {
    let shared = a.weights.len().min(b.weights.len());
    let weight_distance = if shared == 0 {
        0.0
    } else {
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for index in 0..shared {
            let x = a.weights[index];
            let y = b.weights[index];
            if x.is_finite() && y.is_finite() {
                sum += f64::from((x - y).abs());
                count += 1;
            }
        }
        if count == 0 {
            0.0
        } else {
            (sum / count as f64 / f64::from(2.0 * GENE_LIMIT)) as f32
        }
    };
    let ta = a.traits.as_array();
    let tb = b.traits.as_array();
    let mut trait_sum = 0.0;
    for index in 0..N_TRAITS {
        trait_sum += (ta[index] - tb[index]).abs();
    }
    let trait_distance = trait_sum / N_TRAITS as f32;
    (0.5 * weight_distance + 0.5 * trait_distance).clamp(0.0, 1.0)
}

/// Mean pairwise genetic distance, sampled evenly to stay bounded.
///
/// At most [`MAX_DIVERSITY_SAMPLES`] genomes are compared, so this is
/// `O(MAX_DIVERSITY_SAMPLES^2)` regardless of population size.
pub fn genetic_diversity(population: &[LabGenome]) -> f32 {
    if population.len() < 2 {
        return 0.0;
    }
    let stride = population.len().div_ceil(MAX_DIVERSITY_SAMPLES).max(1);
    let sampled: Vec<usize> = (0..population.len())
        .step_by(stride)
        .take(MAX_DIVERSITY_SAMPLES)
        .collect();
    if sampled.len() < 2 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut pairs = 0usize;
    for i in 0..sampled.len() {
        for j in (i + 1)..sampled.len() {
            sum += f64::from(genetic_distance(
                &population[sampled[i]],
                &population[sampled[j]],
            ));
            pairs += 1;
        }
    }
    if pairs == 0 {
        0.0
    } else {
        (sum / pairs as f64) as f32
    }
}

/// Population variance of every trait gene.
///
/// Uses the population (biased) variance `sum((x - mean)^2) / n`; an empty
/// population yields zeros.
pub fn trait_variance(population: &[LabGenome]) -> [f32; N_TRAITS] {
    let mut variance = [0.0f32; N_TRAITS];
    if population.is_empty() {
        return variance;
    }
    let mut means = [0.0f32; N_TRAITS];
    for genome in population {
        let traits = genome.traits.as_array();
        for index in 0..N_TRAITS {
            means[index] += traits[index];
        }
    }
    let n = population.len() as f32;
    for mean in means.iter_mut() {
        *mean /= n;
    }
    for genome in population {
        let traits = genome.traits.as_array();
        for index in 0..N_TRAITS {
            let delta = traits[index] - means[index];
            variance[index] += delta * delta;
        }
    }
    for value in variance.iter_mut() {
        *value /= n;
    }
    variance
}

/// Diversity summary for a population.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiversityReport {
    pub population: usize,
    /// Mean pairwise [`genetic_distance`] in `[0, 1]`.
    pub genetic_distance: f32,
    /// Per-trait population variance.
    pub trait_variance: [f32; N_TRAITS],
    /// Mean of [`Self::trait_variance`].
    pub mean_trait_variance: f32,
}

impl DiversityReport {
    pub fn measure(population: &[LabGenome]) -> Self {
        let variance = trait_variance(population);
        let mean = variance.iter().sum::<f32>() / N_TRAITS as f32;
        Self {
            population: population.len(),
            genetic_distance: genetic_diversity(population),
            trait_variance: variance,
            mean_trait_variance: mean,
        }
    }

    /// True when every measured genome is effectively identical.
    pub fn is_monomorphic(&self) -> bool {
        self.genetic_distance <= EPS && self.mean_trait_variance <= EPS
    }
}

/// Shortcut for [`DiversityReport::measure`].
pub fn population_diversity(population: &[LabGenome]) -> DiversityReport {
    DiversityReport::measure(population)
}

// ---------------------------------------------------------------------------
// Extinction / immigration
// ---------------------------------------------------------------------------

/// Ecosystem maintenance policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EcosystemConfig {
    /// Population restored after extinction.
    pub min_population: usize,
    /// At or below this size the population is treated as extinct.
    pub extinction_threshold: usize,
    /// Fraction of a healthy population replaced by immigrants each step.
    pub immigration_rate: f32,
    /// Hard population cap.
    pub max_population: usize,
}

impl Default for EcosystemConfig {
    fn default() -> Self {
        Self {
            min_population: 8,
            extinction_threshold: 2,
            immigration_rate: 0.05,
            max_population: 1024,
        }
    }
}

impl EcosystemConfig {
    pub const fn new(
        min_population: usize,
        extinction_threshold: usize,
        immigration_rate: f32,
        max_population: usize,
    ) -> Self {
        Self {
            min_population,
            extinction_threshold,
            immigration_rate,
            max_population,
        }
    }

    /// Consistency-clamped copy: `1 <= min <= max`, threshold below `min`,
    /// immigration rate in `[0, 1]`.
    pub fn clamped(self) -> Self {
        let max_population = self.max_population.clamp(1, MAX_ECOSYSTEM_POPULATION);
        let min_population = self.min_population.clamp(1, max_population);
        let extinction_threshold = self.extinction_threshold.min(min_population - 1);
        let immigration_rate = if self.immigration_rate.is_finite() {
            self.immigration_rate.clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self {
            min_population,
            extinction_threshold,
            immigration_rate,
            max_population,
        }
    }
}

/// What [`Ecosystem::maintain`] did to a population.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MaintainReport {
    /// Population size after maintenance.
    pub population: usize,
    /// True when the population was refilled from founders.
    pub extinct: bool,
    /// Founders appended after extinction.
    pub refilled: usize,
    /// Fresh immigrants that replaced existing members.
    pub immigrants: usize,
}

/// Extinction/immigration manager with deterministic founder seeds.
#[derive(Clone, Debug)]
pub struct Ecosystem {
    seed: u64,
    arch: LabArch,
    config: EcosystemConfig,
    stream: u64,
    extinctions: u32,
    immigrants: u64,
}

impl Ecosystem {
    pub fn new(seed: u64, arch: LabArch, config: EcosystemConfig) -> Self {
        Self {
            seed,
            arch,
            config: config.clamped(),
            stream: 0,
            extinctions: 0,
            immigrants: 0,
        }
    }

    pub fn with_defaults(seed: u64, arch: LabArch) -> Self {
        Self::new(seed, arch, EcosystemConfig::default())
    }

    pub fn config(&self) -> EcosystemConfig {
        self.config
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Number of extinction events handled so far.
    pub fn extinctions(&self) -> u32 {
        self.extinctions
    }

    /// Total number of immigrants introduced.
    pub fn immigrants(&self) -> u64 {
        self.immigrants
    }

    fn next_seed(&mut self) -> u64 {
        let lo = gene_key(self.seed, self.stream, DOMAIN_IMMIGRANT, 0, 0) as u64;
        let hi = gene_key(self.seed, self.stream, DOMAIN_IMMIGRANT, 1, 0) as u64;
        self.stream = self.stream.wrapping_add(1);
        ((hi << 32) | lo).max(1)
    }

    fn founder(&mut self) -> LabGenome {
        LabGenome::random(self.next_seed(), self.arch)
    }

    /// Append up to `count` fresh founders without exceeding the cap.
    /// Returns how many were added.
    pub fn refill(&mut self, population: &mut Vec<LabGenome>, count: usize) -> usize {
        let room = self.config.max_population.saturating_sub(population.len());
        let added = count.min(room);
        for _ in 0..added {
            let founder = self.founder();
            population.push(founder);
        }
        added
    }

    /// Enforce the ecosystem policy.
    ///
    /// * At or below `extinction_threshold`: count an extinction, clear the
    ///   population and refill it with `min_population` founders.
    /// * Otherwise: replace `ceil(len * immigration_rate)` deterministic slots
    ///   with fresh founders.
    /// * Always truncate to `max_population`.
    pub fn maintain(&mut self, population: &mut Vec<LabGenome>) -> MaintainReport {
        let config = self.config;
        if population.len() <= config.extinction_threshold {
            self.extinctions = self.extinctions.saturating_add(1);
            population.clear();
            let refilled = self.refill(population, config.min_population);
            return MaintainReport {
                population: population.len(),
                extinct: true,
                refilled,
                immigrants: 0,
            };
        }

        if population.len() > config.max_population {
            population.truncate(config.max_population);
        }

        let mut immigrants = 0usize;
        if config.immigration_rate > 0.0 && !population.is_empty() {
            let requested =
                ((population.len() as f32 * config.immigration_rate).ceil() as usize).max(1);
            let replacements = requested.min(population.len());
            for _ in 0..replacements {
                let index = (gene_key(self.seed, self.stream, DOMAIN_IMMIGRANT, 2, 0) as usize)
                    % population.len();
                self.stream = self.stream.wrapping_add(1);
                let founder = self.founder();
                population[index] = founder;
                immigrants += 1;
            }
            self.immigrants = self.immigrants.saturating_add(immigrants as u64);
        }

        MaintainReport {
            population: population.len(),
            extinct: false,
            refilled: 0,
            immigrants,
        }
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn genome(seed: u64) -> LabGenome {
        LabGenome::random(seed, LabArch::default())
    }

    fn candidate(seed: u64, offspring: u32) -> Candidate {
        Candidate::new(genome(seed), OrganismStats::new(100, 10.0, offspring))
    }

    fn shaped(seed: u64, aggression: f32, curiosity: f32) -> LabGenome {
        let mut genome = genome(seed);
        genome.traits.aggression = aggression;
        genome.traits.curiosity = curiosity;
        genome
    }

    /// Offspring-only weights make fitness exactly the offspring count, so the
    /// expected selection probabilities are easy to reason about.
    fn offspring_weights() -> FitnessWeights {
        FitnessWeights::new(0.0, 0.0, 1.0)
    }

    #[test]
    fn fitter_genome_selected_more_often() {
        let population: Vec<Candidate> = (0..4)
            .map(|index| candidate(10 + index, (index + 1) as u32))
            .collect();
        let weights = offspring_weights();
        assert_eq!(population[3].fitness(weights), 4.0);

        for method in [SelectionMethod::Tournament, SelectionMethod::Roulette] {
            let mut selector = Selector::new(77, weights);
            let mut counts = [0usize; 4];
            for _ in 0..4000 {
                let index = selector
                    .select(&population, method, 3)
                    .expect("non-empty population");
                counts[index] += 1;
            }
            assert!(
                counts[3] > counts[0] && counts[3] > counts[1] && counts[3] > counts[2],
                "{method:?} counts were {counts:?}"
            );
            assert_eq!(counts.iter().sum::<usize>(), 4000);
        }
    }

    #[test]
    fn elitism_preserves_best_genomes() {
        let population: Vec<Candidate> = (0..6)
            .map(|index| candidate(100 + index, index as u32))
            .collect();
        let mut selector = Selector::new(4242, offspring_weights());
        let params = SelectionParams::new(SelectionMethod::Roulette, 3, 40, 3);
        let plan = plan_generation(&mut selector, &population, params);

        assert_eq!(plan.elites, vec![5, 4, 3]);
        assert_eq!(plan.best_elite(), Some(5));
        assert_eq!(plan.parents.len(), 40);
        assert!(plan.parents.iter().all(|&index| index < population.len()));

        // The preserved elite is the actual best genome, not a copy of an
        // average one.
        let preserved = &population[plan.elites[0]];
        assert_eq!(preserved.genome, population[5].genome);
        assert_eq!(
            preserved.stats.offspring, 5,
            "elitism must keep the fittest life history"
        );

        // Replaying with a fresh selector and the same seed gives the same plan.
        let mut replay = Selector::new(4242, offspring_weights());
        let again = plan_generation(&mut replay, &population, params);
        assert_eq!(plan, again);
    }

    #[test]
    fn niche_coverage_grows_with_varied_genomes() {
        let mut grid = NicheGrid::new(4);
        assert_eq!(grid.capacity(), 16);

        let identical = genome(5);
        assert!(grid.insert(&identical, 1.0));
        for _ in 0..9 {
            assert!(
                !grid.insert(&identical, 1.0),
                "ties must not replace elites"
            );
        }
        assert_eq!(grid.filled(), 1);
        let initial_coverage = grid.coverage();
        let initial_qd = grid.qd_score();
        assert!((initial_coverage - 1.0 / 16.0).abs() < 1e-6);

        for index in 0..8 {
            let t = index as f32 / 7.0;
            let genome = shaped(50 + index, t, 1.0 - t);
            grid.insert(&genome, 2.0 + index as f32);
        }

        assert!(
            grid.filled() > 1,
            "varied behaviours must fill more cells, filled={}",
            grid.filled()
        );
        assert!(grid.coverage() > initial_coverage);
        assert!(grid.qd_score() > initial_qd);
        assert_eq!(grid.stats().capacity, 16);
        assert!(grid.best().is_some());
    }

    #[test]
    fn extinction_refills_population() {
        let config = EcosystemConfig::new(8, 2, 0.0, 32);
        let mut ecosystem = Ecosystem::new(9, LabArch::default(), config);

        let mut population = Vec::new();
        let report = ecosystem.maintain(&mut population);
        assert!(report.extinct);
        assert_eq!(report.refilled, 8);
        assert_eq!(report.immigrants, 0);
        assert_eq!(population.len(), 8);
        assert!(population.iter().all(LabGenome::is_valid));
        assert_eq!(ecosystem.extinctions(), 1);

        // At or below the threshold counts as extinct too.
        let mut population: Vec<LabGenome> = (200..202).map(genome).collect();
        let report = ecosystem.maintain(&mut population);
        assert!(report.extinct);
        assert_eq!(report.refilled, 8);
        assert_eq!(population.len(), 8);
        assert_eq!(ecosystem.extinctions(), 2);

        // A small but viable population is not refilled and, with a zero
        // immigration rate, is left untouched.
        let mut population: Vec<LabGenome> = (300..304).map(genome).collect();
        let before: Vec<u64> = population.iter().map(|g| g.id).collect();
        let report = ecosystem.maintain(&mut population);
        assert!(!report.extinct);
        assert_eq!(report.refilled, 0);
        assert_eq!(report.immigrants, 0);
        assert_eq!(population.len(), 4);
        assert_eq!(population.iter().map(|g| g.id).collect::<Vec<_>>(), before);
    }

    #[test]
    fn immigration_and_bounds() {
        let config = EcosystemConfig::new(8, 2, 1.0, 10);
        let mut ecosystem = Ecosystem::new(31, LabArch::default(), config);
        let mut population = vec![genome(1); 8];
        let report = ecosystem.maintain(&mut population);
        assert!(!report.extinct);
        assert_eq!(report.immigrants, 8);
        assert_eq!(population.len(), 8);
        assert_eq!(ecosystem.immigrants(), 8);
        assert!(population.iter().all(LabGenome::is_valid));
        assert!(
            population.iter().all(|g| g.id != 1),
            "every slot should have been replaced"
        );

        // Refill never exceeds the cap.
        let mut small = Ecosystem::new(32, LabArch::default(), EcosystemConfig::new(8, 2, 0.0, 4));
        let mut population = Vec::new();
        let report = small.maintain(&mut population);
        assert_eq!(report.refilled, 4);
        assert_eq!(population.len(), 4);
    }

    #[test]
    fn deterministic_per_seed() {
        fn run(seed: u64) -> (Vec<u64>, Vec<usize>, f32, f32, u64) {
            let population: Vec<Candidate> = (0..12)
                .map(|index| {
                    Candidate::new(
                        genome(seed.wrapping_mul(97) + index),
                        OrganismStats::new(
                            50 + index as u32 * 5,
                            12.0 * index as f32,
                            index as u32,
                        ),
                    )
                })
                .collect();
            let mut selector = Selector::new(seed, FitnessWeights::default());
            let params = SelectionParams::new(SelectionMethod::Tournament, 2, 24, 3);
            let plan = plan_generation(&mut selector, &population, params);

            let mut grid = NicheGrid::new(6);
            for candidate in &population {
                grid.insert(&candidate.genome, candidate.fitness(selector.weights()));
            }

            let mut ecosystem = Ecosystem::with_defaults(seed, LabArch::default());
            let mut genomes: Vec<LabGenome> = population.iter().map(|c| c.genome.clone()).collect();
            ecosystem.maintain(&mut genomes);

            (
                genomes.iter().map(|g| g.id).collect(),
                plan.parents,
                grid.coverage(),
                grid.qd_score(),
                ecosystem.immigrants(),
            )
        }

        let first = run(5);
        let second = run(5);
        assert_eq!(first, second, "same seed must replay exactly");
        assert_ne!(first.0, run(6).0, "different seeds should diverge");
    }

    #[test]
    fn diversity_metrics_react_to_variation() {
        let identical: Vec<LabGenome> = (0..5).map(|_| genome(3)).collect();
        let clonal = population_diversity(&identical);
        assert_eq!(clonal.genetic_distance, 0.0);
        assert!(clonal.mean_trait_variance < 1e-6);
        assert!(clonal.is_monomorphic());

        let varied: Vec<LabGenome> = (0..16)
            .map(|index| {
                let t = index as f32 / 15.0;
                shaped(400 + index, t, 1.0 - t)
            })
            .collect();
        let report = population_diversity(&varied);
        assert!(report.genetic_distance > 0.0);
        assert!(report.mean_trait_variance > 0.0);
        assert!(!report.is_monomorphic());
        assert!((0.0..=1.0).contains(&report.genetic_distance));
        assert_eq!(report.trait_variance.len(), N_TRAITS);

        let distance = genetic_distance(&varied[0], &varied[15]);
        assert!((0.0..=1.0).contains(&distance));
        assert_eq!(genetic_distance(&varied[0], &varied[0]), 0.0);
    }

    #[test]
    fn empty_and_malformed_inputs_are_safe() {
        let mut selector = Selector::with_defaults(1);
        let empty: Vec<Candidate> = Vec::new();
        assert_eq!(selector.tournament(&empty, 3), None);
        assert_eq!(selector.roulette(&empty), None);
        assert!(selector
            .select_many(&empty, SelectionMethod::Roulette, 3, 10)
            .is_empty());
        assert!(plan_generation(&mut selector, &empty, SelectionParams::default()).is_empty());

        let poor = Candidate::new(genome(8), OrganismStats::new(0, f32::NAN, 0));
        assert_eq!(poor.fitness(FitnessWeights::default()), 0.0);
        assert!(fitness(
            OrganismStats::new(0, f32::INFINITY, 0),
            FitnessWeights::new(f32::NAN, -3.0, f32::INFINITY)
        )
        .is_finite());

        let mut grid = NicheGrid::new(0);
        assert_eq!(grid.resolution(), 1);
        assert!(grid.insert(&genome(9), f32::NAN));
        assert!(grid.qd_score().is_finite());

        let report = population_diversity(&[]);
        assert_eq!(report.population, 0);
        assert_eq!(report.genetic_distance, 0.0);
        assert_eq!(report.mean_trait_variance, 0.0);
    }
}
