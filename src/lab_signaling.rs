//! Emergent signaling in the lab: a referential game with no predefined
//! vocabulary.
//!
//! Two agents play a repeated referential game. A sender observes a referent
//! (a `category` such as food/danger/kin/place plus a `variant`) and emits one
//! discrete symbol in `0..N`. A receiver maps that symbol back to a referent.
//! Correct guesses reward the sender; the receiver learns the true referent
//! from the outcome. Neither the symbol meanings nor the digit-to-feature
//! assignment are written down in advance: every agent starts from uniform
//! tables and has to discover a convention from played games.
//!
//! # Channel and compositionality
//!
//! The alphabet is a packed pair of sub-symbols, `symbol = high * V + low`,
//! with `high` ranging over the four categories and `low` over the `V`
//! variants. This is the "limited channel" pressure: `N = 4 * V` symbols is
//! exactly enough for every referent, so a code cannot avoid referential
//! ambiguity by inventing extra symbols. Senders learn a high-slot preference
//! per category and a low-slot preference per variant; receivers learn the
//! reverse tables. Because the two slots are learned independently, a
//! convention can factor into a category part and a variant part - the
//! measurable compositionality of the language.
//!
//! # Iterated learning
//!
//! After a generation is trained, children are born from sampled parents. A
//! child observes only [`SignalingConfig::bottleneck`] referents produced by
//! its parent and bootstraps both its production and interpretation tables
//! from those examples. This transmission bottleneck is the iterated-learning
//! pressure: small bottlenecks make the language drift from generation to
//! generation, while a full bottleneck faithfully copies it.
//!
//! # Measurements
//!
//! [`SignalingReport`] records, for every generation:
//!
//! * accuracy of receiver guesses;
//! * mutual information `I(symbol; referent)` in bits, with a shifted-label
//!   null baseline (`chance_mi_bits`) preserving the same marginals;
//! * compositionality: normalized `I(high; category)` and
//!   `I(low; variant)`, averaged;
//! * stability: agreement of the population's consensus symbol per referent
//!   with the previous generation;
//! * transmission fidelity: how often a newborn child reproduces its
//!   parent's symbol before any training.
//!
//! Everything is bounded ([`MAX_AGENTS`], [`MAX_GENERATIONS`],
//! [`MAX_EPISODES_PER_AGENT`], [`MAX_SYMBOLS`]) and deterministic: a fixed
//! seed always produces the same report, using a local SplitMix64 generator
//! and no external dependencies.

use std::fmt;

/// Number of referent categories (food, danger, kin, place).
pub const N_CATEGORIES: usize = 4;
/// Default number of variants per category.
pub const N_VARIANTS: usize = 4;
/// Default number of referents (categories x variants).
pub const N_REFERENTS: usize = N_CATEGORIES * N_VARIANTS;
/// Default number of symbols in the channel.
pub const N_SYMBOLS: usize = N_REFERENTS;
/// Largest accepted number of variants.
pub const MAX_VARIANTS: usize = 8;
/// Largest accepted alphabet (four categories x eight variants).
pub const MAX_SYMBOLS: usize = N_CATEGORIES * MAX_VARIANTS;
/// Largest accepted population.
pub const MAX_AGENTS: usize = 256;
/// Largest accepted generation count.
pub const MAX_GENERATIONS: usize = 1_000;
/// Largest accepted number of games per agent per generation.
pub const MAX_EPISODES_PER_AGENT: usize = 500;
/// Largest accepted evaluation sample.
pub const MAX_EVAL_EPISODES: usize = 8_192;
/// Largest accepted transmission bottleneck.
pub const MAX_BOTTLENECK: usize = MAX_SYMBOLS;

/// Strength added to a table entry when a child copies a parent example.
const TRANSMISSION_STRENGTH: f32 = 8.0;
/// Lower bound applied to the sender learning rate.
const MIN_LEARNING_RATE: f32 = 0.01;
/// Lower bound applied to evaluation samples.
const MIN_EVAL_EPISODES: usize = 8;
/// Numerical guard for table row sums and probabilities.
const EPS: f32 = 1.0e-9;
/// Domain separator for the module RNG.
const DOMAIN_SIGNALING: u64 = 0x51A9_1E11_0000_0001;

/// One of the four referent categories.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Category {
    Food = 0,
    Danger = 1,
    Kin = 2,
    Place = 3,
}

impl Category {
    /// All categories in canonical index order.
    pub const ALL: [Category; N_CATEGORIES] = [
        Category::Food,
        Category::Danger,
        Category::Kin,
        Category::Place,
    ];

    /// Stable index in `0..N_CATEGORIES`.
    pub fn index(self) -> usize {
        self as usize
    }

    /// Inverse of [`Category::index`].
    pub fn from_index(index: usize) -> Category {
        match index % N_CATEGORIES {
            0 => Category::Food,
            1 => Category::Danger,
            2 => Category::Kin,
            _ => Category::Place,
        }
    }

    /// Human-readable label.
    pub fn label(self) -> &'static str {
        match self {
            Category::Food => "food",
            Category::Danger => "danger",
            Category::Kin => "kin",
            Category::Place => "place",
        }
    }
}

/// A feature-pair referent: a category plus a variant number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Referent {
    pub category: Category,
    pub variant: usize,
}

impl Referent {
    /// Canonical index for a given variant count.
    pub fn index(self, variants: usize) -> usize {
        self.category.index() * variants + self.variant % variants.max(1)
    }

    /// Inverse of [`Referent::index`].
    pub fn from_index(index: usize, variants: usize) -> Referent {
        let variants = variants.max(1);
        Referent {
            category: Category::from_index(index / variants),
            variant: index % variants,
        }
    }
}

/// Bounded, deterministic configuration for a signaling run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignalingConfig {
    /// Seed for agent initialisation, pairing and exploration.
    pub seed: u64,
    /// Number of variants per category (clamped to `2..=MAX_VARIANTS`).
    pub variants: usize,
    /// Population size (clamped to `2..=MAX_AGENTS`).
    pub agents: usize,
    /// Number of generations (clamped to `1..=MAX_GENERATIONS`).
    pub generations: usize,
    /// Games per agent per generation (clamped to `1..=MAX_EPISODES_PER_AGENT`).
    pub episodes_per_agent: usize,
    /// Held-out games used to measure a generation (clamped to
    /// `MIN_EVAL_EPISODES..=MAX_EVAL_EPISODES`).
    pub eval_episodes: usize,
    /// Referents a child observes from its parent. `0` transmits nothing;
    /// the maximum is the number of referents.
    pub bottleneck: usize,
    /// Learning rate for sender reinforcement and receiver tables.
    pub learning_rate: f32,
    /// Sender exploration rate in training games.
    pub exploration: f32,
    /// Small table dither applied at birth so children are not exact clones.
    pub noise: f32,
}

impl Default for SignalingConfig {
    fn default() -> Self {
        Self {
            seed: 0x5EED_51A9_1E11_0001,
            variants: N_VARIANTS,
            agents: 16,
            generations: 40,
            episodes_per_agent: 40,
            eval_episodes: 512,
            bottleneck: N_REFERENTS,
            learning_rate: 0.25,
            exploration: 0.12,
            noise: 0.02,
        }
    }
}

impl SignalingConfig {
    /// Number of referents implied by `variants`, after clamping.
    pub fn referents(&self) -> usize {
        N_CATEGORIES * self.sanitized().variants
    }

    /// Clamp every field into its supported range and sanitise floats.
    ///
    /// A malformed configuration never panics and never causes unbounded
    /// work; it collapses to the closest valid setting.
    pub fn sanitized(&self) -> SignalingConfig {
        let variants = self.variants.clamp(2, MAX_VARIANTS);
        let referents = N_CATEGORIES * variants;
        SignalingConfig {
            seed: self.seed,
            variants,
            agents: self.agents.clamp(2, MAX_AGENTS),
            generations: self.generations.clamp(1, MAX_GENERATIONS),
            episodes_per_agent: self.episodes_per_agent.clamp(1, MAX_EPISODES_PER_AGENT),
            eval_episodes: self
                .eval_episodes
                .clamp(MIN_EVAL_EPISODES, MAX_EVAL_EPISODES),
            bottleneck: self.bottleneck.min(referents),
            learning_rate: finite_or(self.learning_rate, 0.25).clamp(MIN_LEARNING_RATE, 1.0),
            exploration: finite_or(self.exploration, 0.12).clamp(0.0, 0.5),
            noise: finite_or(self.noise, 0.02).clamp(0.0, 0.5),
        }
    }
}

fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        fallback
    }
}

/// Measurements for one generation (or the pre-training baseline).
#[derive(Clone, Debug, PartialEq)]
pub struct GenerationMetrics {
    /// Generation number. The baseline uses `0` without training.
    pub generation: usize,
    /// Fraction of held-out games with an exactly correct guess.
    pub accuracy: f32,
    /// Plug-in estimate of `I(symbol; referent)` in bits.
    pub mi_bits: f32,
    /// Shifted-label null estimate of the same mutual information.
    pub chance_mi_bits: f32,
    /// Normalized `I(high; category)`, in `0..=1`.
    pub category_info: f32,
    /// Normalized `I(low; variant)`, in `0..=1`.
    pub variant_info: f32,
    /// Mean of [`Self::category_info`] and [`Self::variant_info`].
    pub compositionality: f32,
    /// Agreement with the previous generation's consensus code.
    pub stability: f32,
    /// Fraction of newborn children that reproduce their parent's symbol for
    /// a referent before training. `1.0` for the first generation.
    pub transmission_fidelity: f32,
    /// Number of distinct symbols observed in evaluation.
    pub distinct_symbols: usize,
    /// Modal symbol per referent in evaluation, in canonical referent order.
    pub consensus: Vec<usize>,
}

/// Full result of an iterated-learning run.
#[derive(Clone, Debug, PartialEq)]
pub struct SignalingReport {
    /// Sanitised configuration that was actually run.
    pub config: SignalingConfig,
    /// Measurement before any training (uniform tables).
    pub baseline: GenerationMetrics,
    /// One entry per trained generation.
    pub history: Vec<GenerationMetrics>,
}

impl SignalingReport {
    /// Metrics of the last trained generation (or the baseline if empty).
    pub fn final_metrics(&self) -> &GenerationMetrics {
        self.history.last().unwrap_or(&self.baseline)
    }

    /// Consensus code of the last generation: one symbol per referent.
    pub fn final_language(&self) -> &[usize] {
        &self.final_metrics().consensus
    }

    /// Mean transmission fidelity over generations that had a parent.
    pub fn mean_transmission_fidelity(&self) -> f32 {
        mean_metric(&self.history, |m| m.transmission_fidelity)
    }

    /// Mean consensus stability over generations that had a predecessor.
    pub fn mean_stability(&self) -> f32 {
        mean_metric(&self.history, |m| m.stability)
    }

    /// Accuracy gained from the baseline to the final generation.
    pub fn accuracy_gain(&self) -> f32 {
        self.final_metrics().accuracy - self.baseline.accuracy
    }

    /// `I(symbol; referent)` above the shifted-label chance estimate.
    pub fn mi_above_chance(&self) -> f32 {
        (self.final_metrics().mi_bits - self.final_metrics().chance_mi_bits).max(0.0)
    }
}

impl fmt::Display for SignalingReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let final_metrics = self.final_metrics();
        write!(
            f,
            "lab_signaling: {} agents x {} gens, alphabet {}, bottleneck {} | accuracy {:.3} (baseline {:.3}), MI {:.3} bits (chance {:.3}), compositionality {:.3} (cat {:.3}/var {:.3}), stability {:.3}, fidelity {:.3}",
            self.config.agents,
            self.config.generations,
            self.config.referents(),
            self.config.bottleneck,
            final_metrics.accuracy,
            self.baseline.accuracy,
            final_metrics.mi_bits,
            final_metrics.chance_mi_bits,
            final_metrics.compositionality,
            final_metrics.category_info,
            final_metrics.variant_info,
            self.mean_stability(),
            self.mean_transmission_fidelity(),
        )
    }
}

fn mean_metric(history: &[GenerationMetrics], pick: impl Fn(&GenerationMetrics) -> f32) -> f32 {
    // Generation 0 has no parent/predecessor; its defaults of 1.0 would
    // inflate the means, so start at the first transmitted generation.
    let values: Vec<f32> = history
        .iter()
        .skip(1)
        .map(pick)
        .filter(|v| v.is_finite())
        .collect();
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f32>() / values.len() as f32
    }
}

/// One learner: factorized production and interpretation tables.
///
/// The sender has one preference row per category over high digits and one
/// per variant over low digits. The receiver has the transposed tables. Rows
/// are probability distributions, so every update stays bounded.
#[derive(Clone, Debug, PartialEq)]
pub struct SignalingAgent {
    variants: usize,
    /// `N_CATEGORIES x N_CATEGORIES`, category -> high digit.
    prod_high: Vec<f32>,
    /// `variants x variants`, variant -> low digit.
    prod_low: Vec<f32>,
    /// `N_CATEGORIES x N_CATEGORIES`, high digit -> category.
    recv_high: Vec<f32>,
    /// `variants x variants`, low digit -> variant.
    recv_low: Vec<f32>,
}

impl SignalingAgent {
    /// A newborn agent with uniform tables and a small deterministic dither.
    pub fn newborn(variants: usize, noise: f32, rng: &mut Rng) -> Self {
        let variants = variants.clamp(2, MAX_VARIANTS);
        let categories = N_CATEGORIES;
        let mut agent = Self {
            variants,
            prod_high: vec![1.0 / categories as f32; categories * categories],
            prod_low: vec![1.0 / variants as f32; variants * variants],
            recv_high: vec![1.0 / categories as f32; categories * categories],
            recv_low: vec![1.0 / variants as f32; variants * variants],
        };
        agent.dither(noise, rng);
        agent
    }

    /// Emit a packed symbol for `referent`. A random high or low digit is
    /// drawn with probability `exploration`; ties are broken randomly.
    pub fn produce(&self, referent: Referent, exploration: f32, rng: &mut Rng) -> usize {
        let categories = N_CATEGORIES;
        let high_row = &self.prod_high
            [referent.category.index() * categories..(referent.category.index() + 1) * categories];
        let low_row = &self.prod_low[referent.variant.min(self.variants - 1) * self.variants
            ..(referent.variant.min(self.variants - 1) + 1) * self.variants];
        let high = if rng.unit() < exploration {
            rng.below(categories)
        } else {
            argmax_rng(high_row, rng)
        };
        let low = if rng.unit() < exploration {
            rng.below(self.variants)
        } else {
            argmax_rng(low_row, rng)
        };
        high * self.variants + low
    }

    /// Decode a packed symbol into the most likely referent.
    pub fn interpret(&self, symbol: usize) -> Referent {
        let symbol = symbol.min(self.variants * N_CATEGORIES - 1);
        let high = symbol / self.variants;
        let low = symbol % self.variants;
        let category = argmax_det(&self.recv_high[high * N_CATEGORIES..(high + 1) * N_CATEGORIES]);
        let variant = argmax_det(&self.recv_low[low * self.variants..(low + 1) * self.variants]);
        Referent {
            category: Category::from_index(category),
            variant,
        }
    }

    /// Sender learns from the scalar outcome only. Success reinforces the
    /// chosen digits; failure makes them less likely so exploration can try
    /// another convention.
    pub fn learn_sender(&mut self, referent: Referent, symbol: usize, reward: f32, lr: f32) {
        let high = symbol / self.variants;
        let low = symbol % self.variants;
        let categories = N_CATEGORIES;
        let cat = referent.category.index();
        reinforce(
            &mut self.prod_high[cat * categories..(cat + 1) * categories],
            high.min(categories - 1),
            reward,
            lr,
        );
        let var = referent.variant.min(self.variants - 1);
        reinforce(
            &mut self.prod_low[var * self.variants..(var + 1) * self.variants],
            low.min(self.variants - 1),
            reward,
            lr,
        );
    }

    /// Receiver learns the true referent after each game (ostensive
    /// feedback), independently for the high and low slots.
    pub fn learn_receiver(&mut self, referent: Referent, symbol: usize, lr: f32) {
        let high = symbol / self.variants;
        let low = symbol % self.variants;
        let categories = N_CATEGORIES;
        let cat = referent.category.index();
        let high_row = &mut self.recv_high[high * categories..(high + 1) * categories];
        for (index, weight) in high_row.iter_mut().enumerate() {
            let target = if index == cat { 1.0 } else { 0.0 };
            *weight = (1.0 - lr) * *weight + lr * target;
        }
        normalize_row(high_row);
        let var = referent.variant.min(self.variants - 1);
        let low_row = &mut self.recv_low[low * self.variants..(low + 1) * self.variants];
        for (index, weight) in low_row.iter_mut().enumerate() {
            let target = if index == var { 1.0 } else { 0.0 };
            *weight = (1.0 - lr) * *weight + lr * target;
        }
        normalize_row(low_row);
    }

    /// Add one observed parent example to both production and interpretation.
    fn observe(&mut self, referent: Referent, symbol: usize, strength: f32) {
        let high = symbol / self.variants;
        let low = symbol % self.variants;
        let categories = N_CATEGORIES;
        let cat = referent.category.index();
        self.prod_high[cat * categories + high] += strength;
        self.prod_low[referent.variant * self.variants + low] += strength;
        self.recv_high[high * categories + cat] += strength;
        self.recv_low[low * self.variants + referent.variant] += strength;
    }

    fn dither(&mut self, noise: f32, rng: &mut Rng) {
        if noise <= 0.0 {
            return;
        }
        let categories = N_CATEGORIES;
        for row in self.prod_high.chunks_mut(categories) {
            add_noise(row, noise, rng);
        }
        for row in self.recv_high.chunks_mut(categories) {
            add_noise(row, noise, rng);
        }
        for row in self.prod_low.chunks_mut(self.variants) {
            add_noise(row, noise, rng);
        }
        for row in self.recv_low.chunks_mut(self.variants) {
            add_noise(row, noise, rng);
        }
    }

    fn normalize(&mut self) {
        let categories = N_CATEGORIES;
        for row in self.prod_high.chunks_mut(categories) {
            normalize_row(row);
        }
        for row in self.recv_high.chunks_mut(categories) {
            normalize_row(row);
        }
        for row in self.prod_low.chunks_mut(self.variants) {
            normalize_row(row);
        }
        for row in self.recv_low.chunks_mut(self.variants) {
            normalize_row(row);
        }
    }
}

fn add_noise(row: &mut [f32], noise: f32, rng: &mut Rng) {
    for value in row.iter_mut() {
        *value = (*value + noise * (rng.unit() - 0.5)).max(EPS);
    }
    normalize_row(row);
}

fn reinforce(row: &mut [f32], chosen: usize, reward: f32, lr: f32) {
    if row.is_empty() {
        return;
    }
    let chosen = chosen.min(row.len() - 1);
    if reward > 0.5 {
        row[chosen] += lr * (1.0 - row[chosen]);
    } else {
        row[chosen] *= 1.0 - lr;
    }
    normalize_row(row);
}

fn normalize_row(row: &mut [f32]) {
    let sum: f32 = row
        .iter()
        .filter(|v| v.is_finite() && **v > 0.0)
        .copied()
        .sum();
    if sum <= EPS {
        let uniform = 1.0 / row.len().max(1) as f32;
        row.fill(uniform);
        return;
    }
    for value in row.iter_mut() {
        if !value.is_finite() || *value < 0.0 {
            *value = 0.0;
        }
        *value /= sum;
    }
}

fn argmax_det(row: &[f32]) -> usize {
    let mut best = 0;
    let mut best_value = f32::NEG_INFINITY;
    for (index, &value) in row.iter().enumerate() {
        let value = if value.is_finite() {
            value
        } else {
            f32::NEG_INFINITY
        };
        if value > best_value {
            best = index;
            best_value = value;
        }
    }
    best
}

fn argmax_rng(row: &[f32], rng: &mut Rng) -> usize {
    let mut best = 0;
    let mut best_value = f32::NEG_INFINITY;
    let mut ties = 1u64;
    for (index, &value) in row.iter().enumerate() {
        let value = if value.is_finite() {
            value
        } else {
            f32::NEG_INFINITY
        };
        if value > best_value {
            best = index;
            best_value = value;
            ties = 1;
        } else if value == best_value {
            // Reservoir-style tie break, so the draw is uniform.
            ties += 1;
            if rng.below(ties as usize) == 0 {
                best = index;
            }
        }
    }
    best
}

/// Deterministic SplitMix64 generator, local to the module.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0, 1)` with 24 bits of precision.
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / 16_777_216.0)
    }

    /// Uniform index in `0..n`; `n` must be non-zero.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }
}

/// Run the full iterated referential game.
pub fn run_signaling(config: &SignalingConfig) -> SignalingReport {
    let config = config.sanitized();
    let variants = config.variants;
    let referents = N_CATEGORIES * variants;
    let mut rng = Rng::new(config.seed ^ DOMAIN_SIGNALING);

    let mut population: Vec<SignalingAgent> = (0..config.agents)
        .map(|_| SignalingAgent::newborn(variants, config.noise, &mut rng))
        .collect();
    let baseline = assess(&population, &config, &mut rng);

    let mut history = Vec::with_capacity(config.generations);
    let mut previous_consensus: Option<Vec<usize>> = None;

    for generation in 0..config.generations {
        let mut transmission_fidelity = 1.0;
        if generation > 0 {
            let (next, fidelity) = transmit_generation(&population, &config, referents, &mut rng);
            population = next;
            transmission_fidelity = fidelity;
        }

        train_generation(&mut population, &config, referents, &mut rng);
        let mut metrics = assess(&population, &config, &mut rng);
        metrics.generation = generation;
        metrics.transmission_fidelity = transmission_fidelity;
        metrics.stability = previous_consensus.as_ref().map_or(1.0, |previous| {
            consensus_agreement(previous, &metrics.consensus)
        });
        previous_consensus = Some(metrics.consensus.clone());
        history.push(metrics);
    }

    SignalingReport {
        config,
        baseline,
        history,
    }
}

fn train_generation(
    population: &mut [SignalingAgent],
    config: &SignalingConfig,
    referents: usize,
    rng: &mut Rng,
) {
    let agents = population.len();
    if agents < 2 {
        return;
    }
    let total_games = config.episodes_per_agent.saturating_mul(agents);
    for _ in 0..total_games {
        let sender = rng.below(agents);
        let mut receiver = rng.below(agents - 1);
        if receiver >= sender {
            receiver += 1;
        }
        let referent = Referent::from_index(rng.below(referents), config.variants);
        let symbol = population[sender].produce(referent, config.exploration, rng);
        let guess = population[receiver].interpret(symbol);
        let reward = if guess == referent { 1.0 } else { 0.0 };
        population[sender].learn_sender(referent, symbol, reward, config.learning_rate);
        population[receiver].learn_receiver(referent, symbol, config.learning_rate);
    }
}

fn transmit_generation(
    parents: &[SignalingAgent],
    config: &SignalingConfig,
    referents: usize,
    rng: &mut Rng,
) -> (Vec<SignalingAgent>, f32) {
    let variants = config.variants;
    let mut next = Vec::with_capacity(parents.len());
    let mut agreements = 0u64;
    let mut comparisons = 0u64;
    let mut order: Vec<usize> = (0..referents).collect();

    for _ in 0..parents.len() {
        let parent = &parents[rng.below(parents.len())];
        let mut child = SignalingAgent::newborn(variants, config.noise, rng);

        // Sample a distinct set of referents for the transmission bottleneck.
        for index in (1..order.len()).rev() {
            let swap = rng.below(index + 1);
            order.swap(index, swap);
        }
        for &index in order.iter().take(config.bottleneck) {
            let referent = Referent::from_index(index, variants);
            let symbol = parent.produce(referent, 0.0, rng);
            child.observe(referent, symbol, TRANSMISSION_STRENGTH);
        }
        child.normalize();
        child.dither(config.noise, rng);

        // Transmission fidelity: compare the child's inherited preferences
        // with the parent's code across the whole referent space.
        for index in 0..referents {
            let referent = Referent::from_index(index, variants);
            let expected = parent.produce(referent, 0.0, rng);
            let actual = child.produce(referent, 0.0, rng);
            comparisons += 1;
            if expected == actual {
                agreements += 1;
            }
        }
        next.push(child);
    }

    let fidelity = if comparisons == 0 {
        0.0
    } else {
        agreements as f32 / comparisons as f32
    };
    (next, fidelity)
}

#[derive(Clone, Debug, Default)]
struct SampleTable {
    games: u32,
    correct: u32,
    /// Joint counts `referent * symbols + symbol`.
    joint: Vec<u32>,
    /// High digit x category counts.
    high_cat: Vec<u32>,
    /// Low digit x variant counts.
    low_variant: Vec<u32>,
}

fn assess(
    population: &[SignalingAgent],
    config: &SignalingConfig,
    rng: &mut Rng,
) -> GenerationMetrics {
    let variants = config.variants;
    let referents = N_CATEGORIES * variants;
    let symbols = referents;
    let agents = population.len();
    let mut table = SampleTable {
        joint: vec![0; referents * symbols],
        high_cat: vec![0; N_CATEGORIES * N_CATEGORIES],
        low_variant: vec![0; variants * variants],
        ..SampleTable::default()
    };
    let mut symbol_order = Vec::with_capacity(config.eval_episodes);
    let mut referent_order = Vec::with_capacity(config.eval_episodes);

    for _ in 0..config.eval_episodes {
        if agents < 2 {
            break;
        }
        let sender = rng.below(agents);
        let mut receiver = rng.below(agents - 1);
        if receiver >= sender {
            receiver += 1;
        }
        let referent_index = rng.below(referents);
        let referent = Referent::from_index(referent_index, variants);
        let symbol = population[sender].produce(referent, 0.0, rng);
        let guess = population[receiver].interpret(symbol);
        table.games += 1;
        if guess == referent {
            table.correct += 1;
        }
        table.joint[referent_index * symbols + symbol] += 1;
        table.high_cat[(symbol / variants) * N_CATEGORIES + referent.category.index()] += 1;
        table.low_variant[(symbol % variants) * variants + referent.variant] += 1;
        symbol_order.push(symbol);
        referent_order.push(referent_index);
    }

    let games = table.games.max(1) as f32;
    let mi_bits = mutual_information_bits(&table.joint, referents, symbols) as f32;
    let chance_mi_bits =
        shifted_mi(referents, symbols, &symbol_order, &referent_order).unwrap_or(0.0) as f32;
    let category_info = normalized_mi(&table.high_cat, N_CATEGORIES, N_CATEGORIES);
    let variant_info = normalized_mi(&table.low_variant, variants, variants);
    let compositionality = 0.5 * (category_info + variant_info);
    let consensus = consensus_code(&table.joint, referents, symbols);
    let distinct_symbols = (0..symbols)
        .filter(|&symbol| {
            table
                .joint
                .iter()
                .skip(symbol)
                .step_by(symbols)
                .any(|&count| count > 0)
        })
        .count();

    GenerationMetrics {
        generation: 0,
        accuracy: (table.correct as f32 / games).clamp(0.0, 1.0),
        mi_bits: mi_bits.max(0.0),
        chance_mi_bits: chance_mi_bits.max(0.0),
        category_info,
        variant_info,
        compositionality,
        stability: 1.0,
        transmission_fidelity: 1.0,
        distinct_symbols,
        consensus,
    }
}

fn consensus_code(joint: &[u32], referents: usize, symbols: usize) -> Vec<usize> {
    let mut code = Vec::with_capacity(referents);
    for referent in 0..referents {
        let row = &joint[referent * symbols..(referent + 1) * symbols];
        code.push(argmax_det_u32(row));
    }
    code
}

fn argmax_det_u32(row: &[u32]) -> usize {
    let mut best = 0;
    let mut best_value = 0;
    for (index, &value) in row.iter().enumerate() {
        if value > best_value {
            best = index;
            best_value = value;
        }
    }
    best
}

fn consensus_agreement(previous: &[usize], current: &[usize]) -> f32 {
    if previous.is_empty() || current.is_empty() {
        return 0.0;
    }
    let matches = previous.iter().zip(current).filter(|(a, b)| a == b).count();
    matches as f32 / previous.len().min(current.len()) as f32
}

fn shifted_mi(rows: usize, cols: usize, symbols: &[usize], referents: &[usize]) -> Option<f64> {
    let n = symbols.len();
    if n < 2 {
        return None;
    }
    let shifts = n.min(4);
    let mut total = 0.0;
    for shift in 1..=shifts {
        let mut shifted = vec![0u32; rows * cols];
        for index in 0..n {
            let referent = referents[(index + shift) % n];
            shifted[referent * cols + symbols[index]] += 1;
        }
        total += mutual_information_bits(&shifted, rows, cols);
    }
    Some(total / shifts as f64)
}

fn mutual_information_bits(joint: &[u32], rows: usize, cols: usize) -> f64 {
    let total: u32 = joint.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let n = total as f64;
    let mut row_sums = vec![0u32; rows];
    let mut col_sums = vec![0u32; cols];
    for row in 0..rows {
        for col in 0..cols {
            let count = joint[row * cols + col];
            row_sums[row] += count;
            col_sums[col] += count;
        }
    }
    let mut mi = 0.0;
    for row in 0..rows {
        for col in 0..cols {
            let count = joint[row * cols + col];
            if count == 0 {
                continue;
            }
            let p = count as f64 / n;
            let pr = row_sums[row] as f64 / n;
            let pc = col_sums[col] as f64 / n;
            if pr > 0.0 && pc > 0.0 {
                mi += p * (p / (pr * pc)).log2();
            }
        }
    }
    mi.max(0.0)
}

fn normalized_mi(joint: &[u32], rows: usize, cols: usize) -> f32 {
    let mi = mutual_information_bits(joint, rows, cols);
    let total: u32 = joint.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let n = total as f64;
    let mut col_sums = vec![0u32; cols];
    for col in 0..cols {
        for row in 0..rows {
            col_sums[col] += joint[row * cols + col];
        }
    }
    let entropy: f64 = col_sums
        .iter()
        .filter(|&&count| count > 0)
        .map(|&count| {
            let p = count as f64 / n;
            -p * p.log2()
        })
        .sum();
    if entropy <= 1.0e-12 {
        0.0
    } else {
        (mi / entropy).clamp(0.0, 1.0) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_config() -> SignalingConfig {
        SignalingConfig {
            seed: 0x51A9_0000_0000_0007,
            variants: 4,
            agents: 16,
            generations: 60,
            episodes_per_agent: 50,
            eval_episodes: 1_024,
            bottleneck: 16,
            learning_rate: 0.25,
            exploration: 0.12,
            noise: 0.02,
        }
    }

    #[test]
    fn mi_above_chance_after_training() {
        let report = run_signaling(&small_config());
        let final_metrics = report.final_metrics();
        assert!(
            final_metrics.mi_bits > final_metrics.chance_mi_bits + 0.5,
            "MI {:.3} bits should beat chance {:.3} bits",
            final_metrics.mi_bits,
            final_metrics.chance_mi_bits
        );
        assert!(
            report.mi_above_chance() > 0.35,
            "trained MI should be clearly above the shifted-label null"
        );
    }

    #[test]
    fn accuracy_improves_with_training() {
        let report = run_signaling(&small_config());
        let final_metrics = report.final_metrics();
        assert!(
            report.baseline.accuracy < 0.2,
            "uniform tables should start near chance, got {:.3}",
            report.baseline.accuracy
        );
        assert!(
            final_metrics.accuracy > 0.55,
            "accuracy should improve, got {:.3}",
            final_metrics.accuracy
        );
        assert!(
            report.accuracy_gain() > 0.35,
            "training should add at least 0.35 accuracy, got {:.3}",
            report.accuracy_gain()
        );
    }

    #[test]
    fn bottleneck_causes_transmission_drift() {
        let mut narrow = small_config();
        narrow.bottleneck = 1;
        let mut full = small_config();
        full.bottleneck = 16;

        let narrow_report = run_signaling(&narrow);
        let full_report = run_signaling(&full);
        let narrow_fidelity = narrow_report.mean_transmission_fidelity();
        let full_fidelity = full_report.mean_transmission_fidelity();

        assert!(
            narrow_fidelity + 0.25 < full_fidelity,
            "small bottleneck should lose the code: narrow {:.3}, full {:.3}",
            narrow_fidelity,
            full_fidelity
        );
        assert!(
            full_fidelity > 0.75,
            "full bottleneck should transmit faithfully, got {:.3}",
            full_fidelity
        );
        assert!(
            narrow_report.mean_stability() + 0.2 < full_report.mean_stability(),
            "small bottleneck should make the consensus drift: narrow {:.3}, full {:.3}",
            narrow_report.mean_stability(),
            full_report.mean_stability()
        );
    }

    #[test]
    fn compositionality_emerges_from_feature_pairs() {
        let report = run_signaling(&small_config());
        let final_metrics = report.final_metrics();
        assert!(
            final_metrics.compositionality > 0.55,
            "compositionality should emerge from paired features, got {:.3}",
            final_metrics.compositionality
        );
        assert!(
            final_metrics.category_info > 0.55 && final_metrics.variant_info > 0.55,
            "both feature slots should be informative: category {:.3}, variant {:.3}",
            final_metrics.category_info,
            final_metrics.variant_info
        );
        assert!(
            final_metrics.compositionality > report.baseline.compositionality + 0.25,
            "compositionality should grow over the uniform baseline"
        );
        assert!(
            final_metrics.accuracy > 0.55,
            "a compositional code should also communicate, got {:.3}",
            final_metrics.accuracy
        );
    }

    #[test]
    fn bounded_and_deterministic() {
        let extreme = SignalingConfig {
            seed: 99,
            variants: usize::MAX,
            agents: usize::MAX,
            generations: 3,
            episodes_per_agent: usize::MAX,
            eval_episodes: 0,
            bottleneck: usize::MAX,
            learning_rate: f32::NAN,
            exploration: 99.0,
            noise: -4.0,
        };
        let report = run_signaling(&extreme);
        assert_eq!(report.config.variants, MAX_VARIANTS);
        assert_eq!(report.config.agents, MAX_AGENTS);
        assert_eq!(report.config.generations, 3);
        assert_eq!(report.config.episodes_per_agent, MAX_EPISODES_PER_AGENT);
        assert_eq!(report.config.eval_episodes, MIN_EVAL_EPISODES);
        assert_eq!(report.config.bottleneck, MAX_SYMBOLS);
        assert!(report.config.learning_rate.is_finite());
        assert!(report.config.exploration.is_finite());
        assert!(report.config.noise.is_finite());
        assert_eq!(report.history.len(), 3);

        let mut checked = vec![&report.baseline];
        checked.extend(report.history.iter());
        for metrics in checked {
            assert!(metrics.accuracy.is_finite());
            assert!(metrics.mi_bits.is_finite() && metrics.mi_bits >= 0.0);
            assert!(metrics.chance_mi_bits.is_finite());
            assert!(metrics.compositionality.is_finite());
            assert!((0.0..=1.0).contains(&metrics.accuracy));
            assert!((0.0..=1.0).contains(&metrics.compositionality));
            assert!(metrics.distinct_symbols <= report.config.referents());
            assert_eq!(metrics.consensus.len(), report.config.referents());
        }

        let first = run_signaling(&small_config());
        let second = run_signaling(&small_config());
        assert_eq!(first, second, "same seed must reproduce the whole report");
    }

    #[test]
    #[ignore = "long-running smoke: 50 agents x 200 generations"]
    fn smoke_50_agents_200_generations() {
        let config = SignalingConfig {
            seed: 0x5EED_51A9_1E11_00AA,
            variants: 4,
            agents: 50,
            generations: 200,
            episodes_per_agent: 80,
            eval_episodes: 2_048,
            bottleneck: 8,
            ..SignalingConfig::default()
        };
        let report = run_signaling(&config);
        let final_metrics = report.final_metrics();
        println!(
            "{} | final accuracy {:.3}, MI {:.3} bits (chance {:.3}), compositionality {:.3}",
            report,
            final_metrics.accuracy,
            final_metrics.mi_bits,
            final_metrics.chance_mi_bits,
            final_metrics.compositionality
        );
        assert!(final_metrics.accuracy > 0.55);
        assert!(report.mi_above_chance() > 0.4);
        assert!(final_metrics.compositionality > 0.55);
    }
}
