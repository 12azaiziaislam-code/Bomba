//! Evolvable genome for the research lab.
//!
//! [`LabGenome`] wraps the same flat parameter layout used by
//! [`crate::mind`] (`w1, b1, w2, b2`, row-major) together with a small set of
//! heritable behavioural genes. It exists so a lab experiment can evolve
//! controllers *and* life-history traits with the real
//! [`crate::gpu_evolution::GpuEvolver`] operators instead of the ad-hoc
//! mutation in [`crate::lab_runner`].
//!
//! ```text
//! LabGenome
//!   ├─ weights : Vec<f32>   mind::params_len(input, hidden, output, false)
//!   └─ traits  : LabTraits  speed, sensor_range, metabolism, fertility,
//!                           aggression, curiosity, learning_rate
//! ```
//!
//! # Determinism
//!
//! Nothing here uses `rand`. Founders, trait draws and trait mutations all use
//! the stateless [`gene_key`] hash from `gpu_evolution`, and the weight
//! operators are delegated to `GpuEvolver`, whose CPU and GPU kernels are
//! bit-identical for finite inputs. Two calls with the same seed therefore
//! produce the same genome on every machine.
//!
//! Each genome gets its own RNG stream derived from `id`, `generation` and
//! `lineage`, so a population built from one seed does not mutate every member
//! the same way. [`LabGenome::mutate_all`] instead derives streams from batch
//! position (that is what lets one dispatch cover the whole population) and is
//! deterministic for a given order.
//!
//! # Bounds
//!
//! * Weights stay inside `[-GENE_LIMIT, GENE_LIMIT]` (the shader and CPU
//!   kernel enforce this; `GENE_LIMIT == mind::WEIGHT_LIMIT`).
//! * Every trait stays inside `[TRAIT_MIN, TRAIT_MAX] = [0.0, 1.0]`.
//! * Mutation is bounded per gene: the weight step is ±`MUTATION_STEP` and the
//!   trait step uses the same quantised ±0.15 draw.
//!
//! # Lineage
//!
//! * `id` is a per-genome identifier derived from the seed (founders) or from
//!   both parents plus the seed (offspring).
//! * `generation` is the depth: founders are `0`, every mutation or crossover
//!   adds one.
//! * `lineage` is the founder id that the line descends from. Mutation
//!   preserves it; crossover inherits the first parent's lineage.

use crate::gpu_evolution::{
    gene_key, mix32, mutation_threshold, sanitize_gene, CrossoverMode, GpuEvolver, DOMAIN_CROSSOVER,
    PROB_UNITS, STEP_QUANTUM, STEP_STEPS,
};
use crate::mind::{self, MindArtifact, MindResult, MAX_DIM};

/// Number of heritable behavioural traits.
pub const N_TRAITS: usize = 7;

/// Lower bound of every trait gene.
pub const TRAIT_MIN: f32 = 0.0;
/// Upper bound of every trait gene.
pub const TRAIT_MAX: f32 = 1.0;
/// Neutral value assigned by [`LabTraits::default`].
pub const TRAIT_NEUTRAL: f32 = (TRAIT_MIN + TRAIT_MAX) / 2.0;

/// Domain tag for founder weight/trait draws (kept distinct from mutation and
/// crossover so the hash streams never correlate).
const DOMAIN_INIT: u32 = 2;
/// Domain tag for trait mutation draws.
const DOMAIN_TRAIT: u32 = 3;

/// Largest magnitude of a founder weight.
const FOUNDER_WEIGHT_SCALE: f32 = 0.6;
/// Spread of a founder trait around [`TRAIT_NEUTRAL`].
const FOUNDER_TRAIT_SPREAD: f32 = 0.2;

/// Shape of a lab genome.
///
/// The layout is the non-recurrent MLP understood by [`crate::mind`], so a
/// genome can be handed to a [`MindRuntime`](crate::mind::MindRuntime) without
/// conversion beyond [`LabGenome::weights_for_mind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LabArch {
    pub input: usize,
    pub hidden: usize,
    pub output: usize,
}

impl LabArch {
    pub const fn new(input: usize, hidden: usize, output: usize) -> Self {
        Self {
            input,
            hidden,
            output,
        }
    }

    /// Dimensions clamped into the range accepted by `mind`.
    fn clamped(self) -> (usize, usize, usize) {
        (
            self.input.clamp(1, MAX_DIM),
            self.hidden.clamp(1, MAX_DIM),
            self.output.clamp(1, MAX_DIM),
        )
    }

    /// True when every layer is non-empty and within `mind::MAX_DIM`.
    pub fn is_valid(self) -> bool {
        self.input > 0
            && self.hidden > 0
            && self.output > 0
            && self.input <= MAX_DIM
            && self.hidden <= MAX_DIM
            && self.output <= MAX_DIM
    }

    /// Number of `f32` weights in the mind layout (`w1, b1, w2, b2`).
    pub fn params_len(self) -> usize {
        let (input, hidden, output) = self.clamped();
        input * hidden + hidden + output * hidden + output
    }
}

impl Default for LabArch {
    fn default() -> Self {
        // Matches the classic lab controller: 8 sensors, 16 hidden, 5 actions.
        Self::new(8, 16, 5)
    }
}

/// Bounded behavioural genes.
///
/// Every field lives in `[0.0, 1.0]`; `0.5` is neutral. Consumers are free to
/// map a gene to whatever scale their world needs (for example
/// `speed = 0.5 + 2.0 * traits.speed`), which keeps the genome independent of
/// any one experiment's units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LabTraits {
    /// Movement speed multiplier.
    pub speed: f32,
    /// Radius over which sensors can perceive the world.
    pub sensor_range: f32,
    /// Energy burned per tick.
    pub metabolism: f32,
    /// Chance / capacity to reproduce.
    pub fertility: f32,
    /// Propensity to attack conspecifics.
    pub aggression: f32,
    /// Propensity to explore or inspect novel stimuli.
    pub curiosity: f32,
    /// Plasticity of the controller (0 = fixed, 1 = maximally plastic).
    pub learning_rate: f32,
}

impl Default for LabTraits {
    fn default() -> Self {
        Self::from_array([TRAIT_NEUTRAL; N_TRAITS])
    }
}

impl LabTraits {
    /// Traits in a stable order: speed, sensor_range, metabolism, fertility,
    /// aggression, curiosity, learning_rate.
    pub fn as_array(&self) -> [f32; N_TRAITS] {
        [
            self.speed,
            self.sensor_range,
            self.metabolism,
            self.fertility,
            self.aggression,
            self.curiosity,
            self.learning_rate,
        ]
    }

    /// Build from [`Self::as_array`] order, clamping into the trait bounds.
    pub fn from_array(values: [f32; N_TRAITS]) -> Self {
        let bounded = |v: f32| {
            if v.is_finite() {
                v.clamp(TRAIT_MIN, TRAIT_MAX)
            } else {
                TRAIT_NEUTRAL
            }
        };
        Self {
            speed: bounded(values[0]),
            sensor_range: bounded(values[1]),
            metabolism: bounded(values[2]),
            fertility: bounded(values[3]),
            aggression: bounded(values[4]),
            curiosity: bounded(values[5]),
            learning_rate: bounded(values[6]),
        }
    }

    /// Clamp every field into the bounds, normalising non-finite values to
    /// neutral.
    pub fn clamp(&mut self) {
        *self = Self::from_array(self.as_array());
    }

    /// True when every field is finite and inside `[TRAIT_MIN, TRAIT_MAX]`.
    pub fn is_bounded(&self) -> bool {
        self.as_array()
            .iter()
            .all(|v| v.is_finite() && (TRAIT_MIN..=TRAIT_MAX).contains(v))
    }

    /// Deterministic founder traits: neutral plus a small bounded spread.
    fn random(seed: u64) -> Self {
        let mut values = [TRAIT_NEUTRAL; N_TRAITS];
        for (i, value) in values.iter_mut().enumerate() {
            let key = gene_key(seed, 0, DOMAIN_INIT, 1, i as u32);
            let unit = unit_from_key(key);
            *value = TRAIT_NEUTRAL + (unit - 0.5) * 2.0 * FOUNDER_TRAIT_SPREAD;
        }
        Self::from_array(values)
    }

    /// Bounded mutation with the same probability and step granularity as the
    /// weight kernel.
    fn mutate(&mut self, rate: f32, seed: u64, stream: u64) {
        let threshold = mutation_threshold(rate);
        let mut values = self.as_array();
        for (i, value) in values.iter_mut().enumerate() {
            let key = gene_key(seed, stream, DOMAIN_TRAIT, 0, i as u32);
            if key % PROB_UNITS < threshold {
                *value = (*value + bounded_step(key)).clamp(TRAIT_MIN, TRAIT_MAX);
            }
        }
        *self = Self::from_array(values);
    }

    /// Uniform gene-wise crossover: every child trait is copied verbatim from
    /// one of the two parents.
    fn crossover(a: &LabTraits, b: &LabTraits, seed: u64, stream: u64) -> Self {
        let a = a.as_array();
        let b = b.as_array();
        let mut values = [TRAIT_NEUTRAL; N_TRAITS];
        for (i, value) in values.iter_mut().enumerate() {
            let key = gene_key(seed, stream, DOMAIN_CROSSOVER, 0, i as u32);
            *value = if key & 1 == 0 { a[i] } else { b[i] };
        }
        Self::from_array(values)
    }
}

/// One evolvable lab organism.
#[derive(Clone, Debug, PartialEq)]
pub struct LabGenome {
    /// Unique identifier, derived from the seed and parents.
    pub id: u64,
    /// Depth in the lineage tree; founders are generation 0.
    pub generation: u32,
    /// Founder id this line descends from.
    pub lineage: u64,
    pub input: usize,
    pub hidden: usize,
    pub output: usize,
    /// Flat mind-layout parameters, always inside `[-GENE_LIMIT, GENE_LIMIT]`.
    pub weights: Vec<f32>,
    /// Heritable behavioural genes, always inside `[TRAIT_MIN, TRAIT_MAX]`.
    pub traits: LabTraits,
}

impl LabGenome {
    /// Deterministic founder genome. `seed` fully determines the weights, the
    /// traits, the id and the lineage root.
    pub fn random(seed: u64, arch: LabArch) -> Self {
        let (input, hidden, output) = arch.clamped();
        let params = LabArch::new(input, hidden, output).params_len();
        let mut weights = vec![0.0f32; params];
        let written = Self::write_random_weights(seed, arch, &mut weights);
        debug_assert_eq!(written, params);
        Self {
            id: seed,
            generation: 0,
            lineage: seed,
            input,
            hidden,
            output,
            weights,
            traits: LabTraits::random(seed),
        }
    }

    /// Write a deterministic founder genome's weights into `out`.
    ///
    /// This is the allocation-free construction path used by large lab
    /// populations: the caller owns one flat `Vec<f32>` and fills each agent's
    /// slice in place, so no per-agent weight `Vec` is created. Returns how
    /// many weights were written (`min(out.len(), arch.params_len())`).
    pub fn write_random_weights(seed: u64, arch: LabArch, out: &mut [f32]) -> usize {
        let (input, hidden, output) = arch.clamped();
        let params = LabArch::new(input, hidden, output).params_len();
        let n = params.min(out.len());
        for (i, slot) in out[..n].iter_mut().enumerate() {
            let key = gene_key(seed, 0, DOMAIN_INIT, 0, i as u32);
            let unit = unit_from_key(key);
            *slot = (unit * 2.0 - 1.0) * FOUNDER_WEIGHT_SCALE;
        }
        n
    }

    /// Shape of this genome.
    pub fn arch(&self) -> LabArch {
        LabArch::new(self.input, self.hidden, self.output)
    }

    /// Number of weight genes in the mind layout.
    pub fn param_count(&self) -> usize {
        self.weights.len()
    }

    /// Weights shaped for [`mind::MindArtifact::from_genome`], sanitised so a
    /// hand-edited genome can never poison a runtime.
    pub fn weights_for_mind(&self) -> Vec<f32> {
        self.weights
            .iter()
            .copied()
            .map(sanitize_gene)
            .collect()
    }

    /// Express this genome as a validated, serialisable mind artifact.
    ///
    /// The artifact carries the genome generation and every trait as metrics so
    /// an experiment log can reconstruct the selected lineage.
    pub fn to_mind(&self) -> MindResult<MindArtifact> {
        let mut artifact = MindArtifact::from_genome(
            self.input,
            self.hidden,
            self.output,
            false,
            self.weights_for_mind(),
        )?;
        artifact.lineage = self.lineage;
        artifact.metrics.clear();
        artifact
            .metrics
            .push(("generation".to_string(), self.generation as f32));
        for (name, value) in [
            ("speed", self.traits.speed),
            ("sensor_range", self.traits.sensor_range),
            ("metabolism", self.traits.metabolism),
            ("fertility", self.traits.fertility),
            ("aggression", self.traits.aggression),
            ("curiosity", self.traits.curiosity),
            ("learning_rate", self.traits.learning_rate),
        ] {
            artifact.metrics.push((format!("trait.{name}"), value));
        }
        artifact.validate()?;
        Ok(artifact)
    }

    /// Mutate this genome in place, turning it into an offspring.
    ///
    /// Weight mutation uses the real [`GpuEvolver`] (GPU when enabled and the
    /// batch is large enough, deterministic CPU otherwise). Traits use the same
    /// hash stream family, so the whole genome stays reproducible from
    /// `(seed, id, generation, lineage)`.
    pub fn mutate(&mut self, evolver: &mut GpuEvolver, rate: f32, seed: u64) {
        let stream = self.stream();
        let genes = self.weights.len().max(1);
        evolver.mutate_genomes_stream(&mut self.weights, genes, rate, seed, stream);
        self.traits.mutate(rate, seed, stream ^ 0xa5a5_5a5a_a5a5_5a5a);
        self.finish_offspring(seed);
    }

    /// Batched mutation for a population of identical shape.
    ///
    /// The weights of the whole population are mutated in one
    /// [`GpuEvolver::mutate_genomes`] call, which is the path that reaches the
    /// GPU dispatch. Mixed-shape populations fall back to per-genome
    /// [`Self::mutate`]. Trait draws remain per genome.
    pub fn mutate_all(genomes: &mut [LabGenome], evolver: &mut GpuEvolver, rate: f32, seed: u64) {
        let Some(first) = genomes.first() else {
            return;
        };
        let (input, hidden, output, genes) = (
            first.input,
            first.hidden,
            first.output,
            first.weights.len(),
        );
        let uniform = genomes.iter().all(|g| {
            g.input == input
                && g.hidden == hidden
                && g.output == output
                && g.weights.len() == genes
        });
        if !uniform || genes == 0 {
            for genome in genomes.iter_mut() {
                genome.mutate(evolver, rate, seed);
            }
            return;
        }

        let mut flat = Vec::with_capacity(genomes.len() * genes);
        for genome in genomes.iter() {
            flat.extend_from_slice(&genome.weights);
        }
        evolver.mutate_genomes(&mut flat, genes, rate, seed);

        for (index, genome) in genomes.iter_mut().enumerate() {
            let start = index * genes;
            genome
                .weights
                .copy_from_slice(&flat[start..start + genes]);
            let stream = genome.stream() ^ (index as u64).wrapping_mul(0x9e37_79b9);
            genome
                .traits
                .mutate(rate, seed, stream ^ 0xa5a5_5a5a_a5a5_5a5a);
            genome.finish_offspring(seed);
        }
    }

    /// Uniform crossover of two parents.
    ///
    /// Every child weight and trait is copied verbatim from parent `a` or `b`;
    /// the operator never invents a gene. If the shapes differ, the child takes
    /// `a`'s shape and any surplus `a` weights; callers should normally pass
    /// genomes with the same [`LabArch`].
    pub fn crossover(
        a: &LabGenome,
        b: &LabGenome,
        evolver: &mut GpuEvolver,
        seed: u64,
    ) -> LabGenome {
        let stream = child_id(a.id, b.id, seed);
        let n = a.weights.len().min(b.weights.len());
        let mut weights = if n == 0 {
            a.weights.clone()
        } else {
            evolver.crossover_batch_stream(
                &a.weights[..n],
                &b.weights[..n],
                n,
                CrossoverMode::Uniform,
                seed,
                stream,
            )
        };
        if weights.len() < a.weights.len() {
            weights.extend_from_slice(&a.weights[weights.len()..]);
        }

        LabGenome {
            id: child_id(a.id, b.id, seed),
            generation: a.generation.max(b.generation).saturating_add(1),
            lineage: a.lineage,
            input: a.input,
            hidden: a.hidden,
            output: a.output,
            weights,
            traits: LabTraits::crossover(&a.traits, &b.traits, seed, stream),
        }
    }

    /// True when the genome satisfies both the weight and trait bounds and
    /// matches its own architecture.
    pub fn is_valid(&self) -> bool {
        let expected = self.arch().params_len();
        self.weights.len() == expected
            && self.weights.iter().all(|w| w.is_finite())
            && self.weights.iter().all(|w| w.abs() <= mind::WEIGHT_LIMIT)
            && self.traits.is_bounded()
    }

    /// Per-genome RNG stream, stable for a given `(id, generation, lineage)`.
    fn stream(&self) -> u64 {
        self.id
            ^ (self.generation as u64).rotate_left(17)
            ^ self.lineage.rotate_left(41)
    }

    /// Advance identity after an offspring has been produced.
    fn finish_offspring(&mut self, seed: u64) {
        self.id = child_id(self.id, self.generation as u64, seed);
        self.generation = self.generation.saturating_add(1);
    }
}

/// Uniform `[0, 1)` from the top 24 bits of a hash key.
fn unit_from_key(key: u32) -> f32 {
    (key >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// Quantised mutation step in `[-0.15, 0.15]`, identical to the weight kernel.
fn bounded_step(key: u32) -> f32 {
    let k2 = mix32(key ^ 0x68bc_21eb);
    ((k2 % (2 * STEP_STEPS + 1)) as i32 - STEP_STEPS as i32) as f32 * STEP_QUANTUM
}

/// Stable offspring identifier from two parent ids and a seed.
fn child_id(a: u64, b: u64, seed: u64) -> u64 {
    let lo = mix32(a as u32 ^ b as u32 ^ seed as u32) as u64;
    let hi = mix32((a >> 32) as u32 ^ (b >> 32) as u32 ^ (seed >> 32) as u32) as u64;
    ((hi << 32) | lo).max(1)
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_evolution::{EvolveRoute, GENE_LIMIT};
    use crate::mind::{LabObservation, MindRuntime};
    use std::time::Instant;

    fn arch() -> LabArch {
        LabArch::new(8, 16, 5)
    }

    #[test]
    fn random_is_deterministic_for_the_same_seed() {
        let a = LabGenome::random(77, arch());
        let b = LabGenome::random(77, arch());
        assert_eq!(a, b, "same seed must reproduce the founder exactly");
        assert_eq!(a.weights.len(), arch().params_len());
        assert_eq!(a.generation, 0);
        assert_eq!(a.lineage, 77);
        assert!(a.is_valid());

        let c = LabGenome::random(78, arch());
        assert_ne!(a.weights, c.weights, "different seeds must differ");
        assert_ne!(a.lineage, c.lineage);
    }

    #[test]
    fn mutation_is_deterministic_and_bounded() {
        let base = LabGenome::random(5, arch());
        let mut left = base.clone();
        let mut right = base.clone();
        let mut evolver_a = GpuEvolver::new();
        let mut evolver_b = GpuEvolver::new();

        left.mutate(&mut evolver_a, 0.5, 999);
        right.mutate(&mut evolver_b, 0.5, 999);
        assert_eq!(left.weights, right.weights);
        assert_eq!(left.traits, right.traits);
        assert_eq!(left.generation, base.generation + 1);
        assert_eq!(left.lineage, base.lineage, "mutation keeps the line");
        assert!(left.is_valid());
        assert!(
            left.weights
                .iter()
                .zip(base.weights.iter())
                .any(|(a, b)| a != b),
            "rate 0.5 must change at least one weight"
        );

        for w in &left.weights {
            assert!(w.is_finite() && w.abs() <= GENE_LIMIT, "weight {w} escaped");
        }
        assert!(left.traits.is_bounded());

        // Extreme and non-finite rates stay inside the bounds.
        for rate in [0.0f32, 1.0, 1e9, f32::INFINITY, f32::NAN] {
            let mut genome = LabGenome::random(9, arch());
            genome.mutate(&mut evolver_a, rate, 3);
            assert!(genome.is_valid(), "rate {rate} produced an invalid genome");
        }

        // Rate zero only advances identity.
        let mut untouched = base.clone();
        untouched.mutate(&mut evolver_a, 0.0, 12);
        assert_eq!(untouched.weights, base.weights);
        assert_eq!(untouched.traits, base.traits);
        assert_eq!(untouched.generation, base.generation + 1);
    }

    #[test]
    fn traits_stay_bounded_across_long_lineages() {
        let mut evolver = GpuEvolver::new();
        let mut genome = LabGenome::random(21, arch());
        let mut seen_off_neutral = false;
        for step in 0..600u64 {
            genome.mutate(&mut evolver, 0.9, step);
            assert!(genome.traits.is_bounded(), "traits escaped at step {step}");
            assert!(genome.is_valid());
            seen_off_neutral |= genome.traits.as_array().iter().any(|v| *v != TRAIT_NEUTRAL);
        }
        assert!(seen_off_neutral, "traits never moved away from neutral");
        assert_eq!(genome.generation, 600);
        assert_eq!(genome.lineage, 21);

        // Defaults are the neutral value in every gene.
        let neutral = LabTraits::default();
        assert_eq!(neutral.as_array(), [TRAIT_NEUTRAL; N_TRAITS]);
        assert!(neutral.is_bounded());

        // Non-finite input is normalised, not propagated.
        let repaired = LabTraits::from_array([
            f32::NAN,
            f32::INFINITY,
            -1.0,
            2.0,
            0.25,
            -0.0,
            f32::NEG_INFINITY,
        ]);
        assert!(repaired.is_bounded());
        assert_eq!(repaired.speed, TRAIT_NEUTRAL);
        assert_eq!(repaired.sensor_range, TRAIT_NEUTRAL);
        assert_eq!(repaired.metabolism, TRAIT_MIN);
        assert_eq!(repaired.fertility, TRAIT_MAX);
        assert_eq!(repaired.aggression, 0.25);
        assert_eq!(repaired.curiosity, 0.0);
    }

    #[test]
    fn crossover_uses_only_parent_genes() {
        let a = LabGenome::random(11, arch());
        let b = LabGenome::random(22, arch());
        let a_before = a.clone();
        let b_before = b.clone();
        let mut evolver = GpuEvolver::new();

        let child = LabGenome::crossover(&a, &b, &mut evolver, 33);
        assert_eq!(a, a_before, "crossover must not mutate parent a");
        assert_eq!(b, b_before, "crossover must not mutate parent b");
        assert_eq!(child.weights.len(), a.weights.len());
        for (i, gene) in child.weights.iter().enumerate() {
            assert!(
                *gene == a.weights[i] || *gene == b.weights[i],
                "child weight {i} = {gene} came from neither parent"
            );
        }

        let from_a = child.traits.as_array();
        let ta = a.traits.as_array();
        let tb = b.traits.as_array();
        for (i, gene) in from_a.iter().enumerate() {
            assert!(
                *gene == ta[i] || *gene == tb[i],
                "child trait {i} = {gene} came from neither parent"
            );
        }

        let again = LabGenome::crossover(&a, &b, &mut evolver, 33);
        assert_eq!(child, again, "crossover must be deterministic");
        assert!(child.is_valid());
    }

    #[test]
    fn offspring_lineage_and_generation_advance() {
        let a = LabGenome::random(101, arch());
        let b = LabGenome::random(202, arch());
        let mut evolver = GpuEvolver::new();

        let child = LabGenome::crossover(&a, &b, &mut evolver, 7);
        assert_eq!(child.generation, a.generation.max(b.generation) + 1);
        assert_eq!(child.lineage, a.lineage);
        assert_ne!(child.id, a.id);
        assert_ne!(child.id, b.id);

        // A second generation keeps the root and increments depth.
        let grandchild = LabGenome::crossover(&child, &b, &mut evolver, 8);
        assert_eq!(grandchild.generation, child.generation + 1);
        assert_eq!(grandchild.lineage, a.lineage);

        // Mutation advances depth without changing the line.
        let mut mutated = child.clone();
        let id_before = mutated.id;
        mutated.mutate(&mut evolver, 0.2, 9);
        assert_eq!(mutated.generation, child.generation + 1);
        assert_eq!(mutated.lineage, a.lineage);
        assert_ne!(mutated.id, id_before);
    }

    #[test]
    fn weights_for_mind_matches_the_mind_layout() {
        let genome = LabGenome::random(44, arch());
        let weights = genome.weights_for_mind();
        let expected =
            mind::params_len(genome.input, genome.hidden, genome.output, false).unwrap();
        assert_eq!(weights.len(), expected);

        let artifact = genome.to_mind().unwrap();
        assert_eq!(artifact.weights, weights);
        assert_eq!(artifact.genome, weights);
        assert_eq!(artifact.input, genome.input);
        assert_eq!(artifact.hidden, genome.hidden);
        assert_eq!(artifact.output, genome.output);
        assert_eq!(artifact.lineage, genome.lineage);
        artifact.validate().unwrap();

        let mut runtime = MindRuntime::new(artifact.clone()).unwrap();
        let action = runtime.observe(&LabObservation::new(vec![0.5; genome.input]));
        assert!((action.index as usize) < genome.output);
        assert_eq!(
            runtime.artifact().interface_hash,
            artifact.interface_hash
        );
    }

    #[test]
    fn batch_mutation_is_deterministic_and_bounded() {
        let mut left: Vec<LabGenome> =
            (0..8u64).map(|i| LabGenome::random(i, arch())).collect();
        let before = left.clone();
        let mut right = left.clone();
        let mut evolver_a = GpuEvolver::new();
        let mut evolver_b = GpuEvolver::new();

        LabGenome::mutate_all(&mut left, &mut evolver_a, 0.4, 123);
        LabGenome::mutate_all(&mut right, &mut evolver_b, 0.4, 123);
        assert_eq!(left, right, "batch mutation must be reproducible");
        for genome in &left {
            assert_eq!(genome.generation, 1);
            assert!(genome.is_valid());
        }
        assert!(
            left.iter()
                .zip(before.iter())
                .any(|(a, b)| a.weights != b.weights),
            "batch mutation must change at least one weight"
        );
    }

    #[test]
    fn evolver_operator_path_compiles() {
        // Exercises the same call shape used by the GPU kernels. Without an
        // explicit `enable()` the evolver must stay on the deterministic CPU
        // route, which is also the fallback the GPU path degrades to.
        let mut evolver = GpuEvolver::new();
        let mut genome = LabGenome::random(3, arch());
        genome.mutate(&mut evolver, 0.3, 4);
        assert_eq!(evolver.last_route, EvolveRoute::Cpu);

        let mate = LabGenome::random(5, arch());
        let child = LabGenome::crossover(&genome, &mate, &mut evolver, 6);
        assert_eq!(evolver.last_route, EvolveRoute::Cpu);
        assert!(child.is_valid());
    }

    #[test]
    #[ignore = "benchmark: mutate 10,000 genomes"]
    fn bench_mutate_10k_genomes() {
        let arch = LabArch::new(8, 16, 5);
        let mut genomes: Vec<LabGenome> = (0..10_000u64)
            .map(|i| LabGenome::random(i, arch))
            .collect();
        let mut evolver = GpuEvolver::new();
        let info = evolver.enable();

        let started = Instant::now();
        LabGenome::mutate_all(&mut genomes, &mut evolver, 0.1, 0x5eed);
        let elapsed = started.elapsed();

        println!(
            "10k genome mutation: {:?} total, route={:?}, gpu={} ({}), genes/genome={}",
            elapsed,
            evolver.last_route,
            info.available,
            info.adapter.as_deref().unwrap_or("cpu"),
            arch.params_len()
        );
        for genome in &genomes {
            assert!(genome.is_valid());
            assert_eq!(genome.generation, 1);
        }
    }
}
