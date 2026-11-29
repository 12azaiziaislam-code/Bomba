//! A faithful Rust port of Vivarium's recurrent genome brain.
//!
//! Vivarium (Kromtec/Vivarium, MIT) encodes a 256-neuron recurrent network as
//! 512 fixed-width genes. Each gene is 32 bits:
//!
//! ```text
//! bits  0..7   source neuron id (decoded through a source map)
//! bits  8..15  sink neuron id   (decoded through a sink map)
//! bits 16..31  signed weight, fixed point with 8192 steps per unit
//! ```
//!
//! The neuron layout is `[inputs | outputs | hidden]`. Every tick the output
//! neurons are cleared, hidden neurons decay by a configurable factor (this is
//! the recurrent memory), sensors are written, every gene adds
//! `activation[source] * weight` into its sink, and output/hidden neurons are
//! squashed with `tanh`.
//!
//! We keep the architecture and the bit-level genome, but add two things the
//! original does not have:
//!
//! * reward-modulated eligibility traces, so a citizen can learn during its
//!   lifetime instead of waiting for a mutation;
//! * an export/import state that persists the learned phenotype.
//!
//! The port is intentionally independent from [`crate::sim::brain`] so it can
//! be benchmarked against the NEAT brain. The integration point is
//! `NeuralBrain::new_recurrent`.

use crate::sim::brain::{NUM_INPUTS, NUM_OUTPUTS};
use rand::Rng;

/// Total neurons in the network. Fixed at 256 so a gene's source and sink fit
/// in one byte, exactly like the original.
pub const NEURONS: usize = 256;
/// Sensor neurons occupy `0..INPUTS`.
pub const INPUTS: usize = NUM_INPUTS;
/// Action neurons occupy `INPUTS..INPUTS+OUTPUTS`.
pub const OUTPUTS: usize = NUM_OUTPUTS;
/// Recurrent neurons occupy the rest of the array.
pub const HIDDEN: usize = NEURONS - INPUTS - OUTPUTS;
/// Public alias used by the integration layer.
pub const RNN_HIDDEN: usize = HIDDEN;
/// First action/output neuron.
pub const ACTIONS_START: usize = INPUTS;
/// First hidden neuron.
pub const HIDDEN_START: usize = INPUTS + OUTPUTS;
/// Number of genes in a genome.
pub const GENOME_LEN: usize = 512;
/// Public alias used by the integration layer.
pub const RNN_GENOME: usize = GENOME_LEN;
/// Number of genes reserved for the seven body traits.
pub const TRAIT_GENES: usize = 14;
/// Number of traits encoded in the genome.
pub const TRAITS: usize = 7;
/// Fixed-point scale for gene weights.
pub const WEIGHT_SCALE: f32 = 8192.0;
/// Hard synapse bound.
pub const MAX_WEIGHT: f32 = 4.0;

/// Source ids that would land in the action range are shifted past it. This is
/// the same remapping Vivarium performs in `BrainConfig`.
#[inline]
pub fn source_index(raw: u8) -> usize {
    let valid = INPUTS + HIDDEN;
    let r = (raw as usize) % valid;
    if r < INPUTS {
        r
    } else {
        r + OUTPUTS
    }
}

/// Sink ids never land on sensor neurons.
#[inline]
pub fn sink_index(raw: u8) -> usize {
    let valid = OUTPUTS + HIDDEN;
    ((raw as usize) % valid) + ACTIONS_START
}

/// One 32-bit gene.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RnnGene(pub u32);

impl RnnGene {
    #[inline]
    pub fn source_raw(self) -> u8 {
        (self.0 & 0xFF) as u8
    }

    #[inline]
    pub fn sink_raw(self) -> u8 {
        ((self.0 >> 8) & 0xFF) as u8
    }

    #[inline]
    pub fn raw_weight(self) -> i16 {
        (self.0 >> 16) as u16 as i16
    }

    /// Decoded source neuron index.
    #[inline]
    pub fn source(self) -> usize {
        source_index(self.source_raw())
    }

    /// Decoded sink neuron index.
    #[inline]
    pub fn sink(self) -> usize {
        sink_index(self.sink_raw())
    }

    #[inline]
    pub fn weight(self) -> f32 {
        self.raw_weight() as f32 / WEIGHT_SCALE
    }

    /// Build a gene, clamping the weight to the representable range.
    pub fn create(source: u8, sink: u8, weight: f32) -> Self {
        let q = (weight.clamp(-MAX_WEIGHT, MAX_WEIGHT) * WEIGHT_SCALE).round() as i32 as i16;
        Self(((q as u16 as u32) << 16) | ((sink as u32) << 8) | source as u32)
    }
}

/// A fixed-length genome. Every constructor normalises to [`GENOME_LEN`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RnnGenome {
    genes: Vec<u32>,
}

impl RnnGenome {
    /// Pure Vivarium genome: uniformly random raw source/sink and weight.
    pub fn random<R: Rng>(rng: &mut R) -> Self {
        let mut genes = Vec::with_capacity(GENOME_LEN);
        for _ in 0..GENOME_LEN {
            let source = rng.gen_range(0u32..NEURONS as u32) as u8;
            let sink = rng.gen_range(0u32..NEURONS as u32) as u8;
            let weight = rng.gen_range(-MAX_WEIGHT..MAX_WEIGHT);
            genes.push(RnnGene::create(source, sink, weight).0);
        }
        Self { genes }
    }

    /// A developmental prior rather than a scripted behaviour: the same random
    /// topology, but with enough sensor -> hidden -> output edges that a
    /// newborn can influence its body before selection has tuned it. Every
    /// weight is still random and every edge can be mutated away.
    pub fn random_structured<R: Rng>(rng: &mut R) -> Self {
        let mut genes = Vec::with_capacity(GENOME_LEN);
        // 160 sensor -> hidden edges.
        for _ in 0..160 {
            let src = rng.gen_range(0..INPUTS) as u8;
            let dst = rng.gen_range(HIDDEN_START..NEURONS) as u8;
            let w = rng.gen_range(-1.6f32..1.6);
            genes.push(RnnGene::create(src, dst, w).0);
        }
        // 96 hidden -> hidden (recurrence).
        for _ in 0..96 {
            let src = rng.gen_range(HIDDEN_START..NEURONS) as u8;
            let dst = rng.gen_range(HIDDEN_START..NEURONS) as u8;
            let w = rng.gen_range(-1.2f32..1.2);
            genes.push(RnnGene::create(src, dst, w).0);
        }
        // 96 hidden -> output.
        for _ in 0..96 {
            let src = rng.gen_range(HIDDEN_START..NEURONS) as u8;
            let dst = rng.gen_range(ACTIONS_START..ACTIONS_START + OUTPUTS) as u8;
            let w = rng.gen_range(-1.4f32..1.4);
            genes.push(RnnGene::create(src, dst, w).0);
        }
        // 96 sensor -> output.
        for _ in 0..96 {
            let src = rng.gen_range(0..INPUTS) as u8;
            let dst = rng.gen_range(ACTIONS_START..ACTIONS_START + OUTPUTS) as u8;
            let w = rng.gen_range(-1.2f32..1.2);
            genes.push(RnnGene::create(src, dst, w).0);
        }
        // 64 fully random edges keep topology open-ended.
        while genes.len() < GENOME_LEN {
            let source = rng.gen_range(0u32..NEURONS as u32) as u8;
            let sink = rng.gen_range(0u32..NEURONS as u32) as u8;
            let weight = rng.gen_range(-MAX_WEIGHT..MAX_WEIGHT);
            genes.push(RnnGene::create(source, sink, weight).0);
        }
        Self { genes }
    }

    /// Build from raw genes, padding or truncating to the fixed length. This is
    /// deliberately forgiving so a damaged save can never panic.
    pub fn from_genes(mut genes: Vec<u32>) -> Self {
        genes.resize(GENOME_LEN, 0);
        Self { genes }
    }

    pub fn genes(&self) -> &[u32] {
        &self.genes
    }

    pub fn gene(&self, index: usize) -> RnnGene {
        RnnGene(self.genes[index.min(GENOME_LEN - 1)])
    }

    /// Vivarium's trait extraction: the last [`TRAIT_GENES`] genes are seven
    /// weight pairs. Trait 0 is the last pair, trait 6 the first pair.
    pub fn traits(&self) -> [f32; TRAITS] {
        let pairs = TRAIT_GENES / 2;
        let start = GENOME_LEN - TRAIT_GENES;
        let mut out = [0.0f32; TRAITS];
        for (trait_index, slot) in out.iter_mut().enumerate() {
            let base = start + (pairs - 1 - trait_index) * 2;
            let a = RnnGene(self.genes[base]).weight();
            let b = RnnGene(self.genes[base + 1]).weight();
            *slot = ((a + b) * 0.5 / MAX_WEIGHT).clamp(-1.0, 1.0);
        }
        out
    }

    /// Vivarium's mutation: for every gene, flip one random bit with
    /// probability `rate`. This mutates topology and weight together.
    pub fn mutate<R: Rng>(&mut self, rng: &mut R, rate: f32) {
        let rate = rate.clamp(0.0, 0.25);
        for gene in &mut self.genes {
            if rng.gen::<f32>() < rate {
                let bit = rng.gen_range(0u32..32);
                *gene ^= 1u32 << bit;
            }
        }
    }

    /// Uniform crossover. Vivarium clones; this is an additive option for
    /// sexual reproduction and for experiments.
    pub fn crossover<R: Rng>(a: &Self, b: &Self, rng: &mut R) -> Self {
        let genes = a
            .genes
            .iter()
            .zip(&b.genes)
            .map(|(ga, gb)| if rng.gen::<bool>() { *ga } else { *gb })
            .collect();
        Self { genes }
    }

    /// Fraction of identical genes in `[0, 1]`.
    pub fn similarity(&self, other: &Self) -> f32 {
        let matches = self
            .genes
            .iter()
            .zip(&other.genes)
            .filter(|(a, b)| a == b)
            .count();
        matches as f32 / GENOME_LEN as f32
    }

    /// FNV-1a over the raw genes, matching Vivarium's hash.
    pub fn hash(&self) -> u64 {
        let mut hash = 14_695_981_039_346_656_037u64;
        for gene in &self.genes {
            for shift in [0u32, 8, 16, 24] {
                hash ^= ((gene >> shift) & 0xFF) as u64;
                hash = hash.wrapping_mul(1_099_511_628_211);
            }
        }
        hash
    }
}

/// One decoded edge. Kept separate from the genome because lifetime learning
/// changes the phenotype without rewriting heredity.
#[derive(Clone, Copy, Debug)]
struct RnnEdge {
    source: u8,
    sink: u8,
    weight: f32,
}

/// The learned phenotype of one recurrent brain.
#[derive(Clone, Debug)]
pub struct RnnMind {
    genome: RnnGenome,
    edges: Vec<RnnEdge>,
    neurons: [f32; NEURONS],
    eligibility: Vec<f32>,
    /// Decay applied to hidden activations at the start of every tick.
    pub hidden_decay: f32,
    /// Eligibility decay.
    pub trace_decay: f32,
    /// Lifetime reward-modulated learning rate.
    pub plasticity: f32,
    pub lifetime_updates: u32,
    rng_state: u64,
}

/// A complete, portable snapshot of a recurrent mind.
#[derive(Clone, Debug, PartialEq)]
pub struct RnnExport {
    pub genes: Vec<u32>,
    pub weights: Vec<f32>,
    pub neurons: Vec<f32>,
    pub plasticity: f32,
    pub hidden_decay: f32,
    pub trace_decay: f32,
    pub lifetime_updates: u32,
    pub rng_state: u64,
}

impl RnnMind {
    pub fn random<R: Rng>(rng: &mut R) -> Self {
        Self::from_genome(RnnGenome::random(rng), rng)
    }

    pub fn random_structured<R: Rng>(rng: &mut R) -> Self {
        Self::from_genome(RnnGenome::random_structured(rng), rng)
    }

    pub fn from_genome<R: Rng>(genome: RnnGenome, rng: &mut R) -> Self {
        let edges = genome
            .genes()
            .iter()
            .map(|raw| {
                let gene = RnnGene(*raw);
                RnnEdge {
                    source: gene.source() as u8,
                    sink: gene.sink() as u8,
                    weight: gene.weight(),
                }
            })
            .collect();
        let eligibility = vec![0.0; GENOME_LEN];
        let mut neurons = [0.0f32; NEURONS];
        // Deterministic dither keeps every neuron off the exact zero plane so
        // tanh can move it on the first tick.
        for (i, n) in neurons.iter_mut().enumerate().skip(ACTIONS_START) {
            *n = ((i as u32).wrapping_mul(2_654_435_761) % 1000) as f32 / 100_000.0;
        }
        Self {
            genome,
            edges,
            neurons,
            eligibility,
            hidden_decay: 0.5,
            trace_decay: 0.86,
            plasticity: 0.025,
            lifetime_updates: 0,
            rng_state: (rng.gen::<u64>() | 1) ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    pub fn genome(&self) -> &RnnGenome {
        &self.genome
    }

    pub fn hidden(&self) -> usize {
        HIDDEN
    }

    pub fn genes(&self) -> usize {
        GENOME_LEN
    }

    #[inline]
    pub fn activation(&self, index: usize) -> f32 {
        self.neurons[index.min(NEURONS - 1)]
    }

    /// One forward pass. Returns the 16 action activations in `[-1, 1]`.
    pub fn forward(&mut self, inputs: &[f32; INPUTS]) -> [f32; OUTPUTS] {
        // A) Clear only the output section. Hidden neurons retain their state.
        self.neurons[ACTIONS_START..ACTIONS_START + OUTPUTS].fill(0.0);

        // B) Recurrent memory: decay hidden activations.
        for n in self.neurons[HIDDEN_START..].iter_mut() {
            *n *= self.hidden_decay;
        }

        // C) Sensors are written directly, exactly like the original.
        for (slot, value) in self.neurons[..INPUTS].iter_mut().zip(inputs) {
            *slot = if value.is_finite() {
                value.clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }

        // D) Decode and accumulate every gene. Order is the genome order, so
        // the result is bit-for-bit deterministic.
        for edge in &self.edges {
            let src = edge.source as usize;
            let dst = edge.sink as usize;
            self.neurons[dst] += self.neurons[src] * edge.weight;
        }

        // E) Squash every action and hidden neuron.
        for n in self.neurons[ACTIONS_START..].iter_mut() {
            *n = fast_tanh(*n);
        }

        // F) Eligibility traces for lifetime learning.
        for (i, edge) in self.edges.iter().enumerate() {
            let trace = self.eligibility[i] * self.trace_decay
                + self.neurons[edge.source as usize] * self.neurons[edge.sink as usize];
            self.eligibility[i] = trace.clamp(-4.0, 4.0);
        }

        let mut out = [0.0f32; OUTPUTS];
        out.copy_from_slice(&self.neurons[ACTIONS_START..ACTIONS_START + OUTPUTS]);
        out
    }

    /// Reward-modulated Hebbian update. `error` is the prediction error
    /// computed by the caller (reward minus expectation), `rate` the effective
    /// learning rate.
    pub fn learn(&mut self, error: f32, rate: f32) {
        if !error.is_finite() || !rate.is_finite() || rate <= 0.0 {
            return;
        }
        self.lifetime_updates = self.lifetime_updates.saturating_add(1);
        let error = error.clamp(-2.0, 2.0);
        let rate = rate.clamp(0.0, 0.5);
        for (i, edge) in self.edges.iter_mut().enumerate() {
            let delta = error * rate * self.eligibility[i] * 0.35;
            let next = (edge.weight * 0.9995 + delta).clamp(-MAX_WEIGHT, MAX_WEIGHT);
            edge.weight = if next.is_finite() { next } else { 0.0 };
        }
        for trace in &mut self.eligibility {
            *trace *= 0.5;
        }
        if self.lifetime_updates % 64 == 0 {
            for edge in &mut self.edges {
                edge.weight = if edge.weight.is_finite() {
                    edge.weight.clamp(-MAX_WEIGHT, MAX_WEIGHT)
                } else {
                    0.0
                };
            }
        }
    }

    /// A child keeps the evolved genome, resets the phenotype and mutates the
    /// genes. Learned weights are not inherited: evolution stays Darwinian.
    pub fn mutated<R: Rng>(&self, rng: &mut R, rate: f32) -> Self {
        let mut genome = self.genome.clone();
        genome.mutate(rng, rate);
        let mut child = Self::from_genome(genome, rng);
        child.plasticity = (self.plasticity + rng.gen_range(-0.004f32..0.004)).clamp(0.005, 0.12);
        child.hidden_decay = (self.hidden_decay + rng.gen_range(-0.02f32..0.02)).clamp(0.20, 0.85);
        child
    }

    /// Uniform crossover followed by mutation.
    pub fn child_with<R: Rng>(&self, other: &Self, rng: &mut R, rate: f32) -> Self {
        let genome = RnnGenome::crossover(&self.genome, &other.genome, rng);
        let mut child = Self::from_genome(genome, rng);
        child.genome.mutate(rng, rate);
        child
    }

    pub fn export(&self) -> RnnExport {
        RnnExport {
            genes: self.genome.genes().to_vec(),
            weights: self.edges.iter().map(|e| e.weight).collect(),
            neurons: self.neurons.to_vec(),
            plasticity: self.plasticity,
            hidden_decay: self.hidden_decay,
            trace_decay: self.trace_decay,
            lifetime_updates: self.lifetime_updates,
            rng_state: self.rng_state,
        }
    }

    /// Restore a snapshot. Wrong lengths are rejected; non-finite weights are
    /// zeroed rather than propagated into the simulation.
    pub fn import(export: RnnExport) -> Result<Self, String> {
        if export.genes.len() != GENOME_LEN {
            return Err(format!(
                "recurrent genome has {} genes, expected {GENOME_LEN}",
                export.genes.len()
            ));
        }
        if export.weights.len() != GENOME_LEN {
            return Err(format!(
                "recurrent weights have {} entries, expected {GENOME_LEN}",
                export.weights.len()
            ));
        }
        if export.neurons.len() != NEURONS {
            return Err(format!(
                "recurrent state has {} neurons, expected {NEURONS}",
                export.neurons.len()
            ));
        }
        let genome = RnnGenome::from_genes(export.genes);
        let mut mind = Self::from_genome(genome, &mut rand::thread_rng());
        for (edge, weight) in mind.edges.iter_mut().zip(export.weights) {
            edge.weight = if weight.is_finite() {
                weight.clamp(-MAX_WEIGHT, MAX_WEIGHT)
            } else {
                0.0
            };
        }
        for (slot, value) in mind.neurons.iter_mut().zip(export.neurons) {
            *slot = if value.is_finite() {
                value.clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }
        mind.plasticity = if export.plasticity.is_finite() {
            export.plasticity.clamp(0.0, 0.2)
        } else {
            0.025
        };
        mind.hidden_decay = if export.hidden_decay.is_finite() {
            export.hidden_decay.clamp(0.0, 1.0)
        } else {
            0.5
        };
        mind.trace_decay = if export.trace_decay.is_finite() {
            export.trace_decay.clamp(0.0, 1.0)
        } else {
            0.86
        };
        mind.lifetime_updates = export.lifetime_updates;
        mind.rng_state = if export.rng_state == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            export.rng_state
        };
        Ok(mind)
    }
}

/// Fast tanh with a [3/3] Padé approximation. Max error is below `1e-4` on
/// `[-4, 4]`; outside that range the neuron saturates, which is what a squashed
/// activation should do anyway.
#[inline]
pub fn fast_tanh(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    if x > 4.0 {
        return 1.0;
    }
    if x < -4.0 {
        return -1.0;
    }
    let x2 = x * x;
    let num = 135_135.0 + x2 * (17_325.0 + x2 * (378.0 + x2));
    let den = 135_135.0 + x2 * (62_370.0 + x2 * (3_150.0 + x2 * 28.0));
    x * num / den
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn inputs(seed: u64) -> [f32; INPUTS] {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut v = [0.0f32; INPUTS];
        for slot in &mut v {
            *slot = rng.gen_range(-1.0f32..1.0);
        }
        v
    }

    #[test]
    fn gene_round_trip_and_maps_are_safe() {
        for raw in 0u32..=255 {
            let gene = RnnGene::create(raw as u8, (255 - raw) as u8, 1.2345);
            assert!(!(ACTIONS_START..HIDDEN_START).contains(&gene.source()));
            assert!(!(0..ACTIONS_START).contains(&gene.sink()));
            assert!(gene.source() < NEURONS);
            assert!(gene.sink() < NEURONS);
            assert!((gene.weight() - 1.2345).abs() < 1.0 / WEIGHT_SCALE);
        }
        let g = RnnGene::create(3, 250, -7.0);
        assert_eq!(g.weight(), -MAX_WEIGHT);
    }

    #[test]
    fn traits_are_bounded_and_deterministic() {
        let mut rng = StdRng::seed_from_u64(7);
        let genome = RnnGenome::random(&mut rng);
        let traits = genome.traits();
        for t in traits {
            assert!(t.is_finite() && (-1.0..=1.0).contains(&t));
        }
        assert_eq!(traits, genome.traits());
    }

    #[test]
    fn forward_is_bounded_and_reproducible() {
        let mut rng = StdRng::seed_from_u64(11);
        let mind = RnnMind::random(&mut rng);
        let mut a = mind.clone();
        let mut b = mind.clone();
        let step = inputs(5);
        for _ in 0..32 {
            let oa = a.forward(&step);
            let ob = b.forward(&step);
            assert_eq!(oa, ob);
            for v in oa {
                assert!(v.is_finite() && (-1.0..=1.0).contains(&v));
            }
        }
    }

    #[test]
    fn recurrence_remembers_a_past_pulse() {
        let mut rng = StdRng::seed_from_u64(19);
        let mind = RnnMind::random_structured(&mut rng);
        let mut fresh = mind.clone();
        let mut pulsed = mind.clone();
        let pulse = [1.0f32; INPUTS];
        let quiet = [0.0f32; INPUTS];
        let _ = pulsed.forward(&pulse);
        let _ = pulsed.forward(&quiet);
        let a = pulsed.forward(&quiet);
        let b = fresh.forward(&quiet);
        assert!(
            a.iter().zip(b).any(|(x, y)| (x - y).abs() > 1e-6),
            "hidden state must carry information across ticks"
        );
    }

    #[test]
    fn mutation_changes_the_genome_and_stays_valid() {
        let mut rng = StdRng::seed_from_u64(23);
        let parent = RnnGenome::random(&mut rng);
        let mut child = parent.clone();
        child.mutate(&mut rng, 0.05);
        assert_ne!(parent, child);
        assert_eq!(child.genes().len(), GENOME_LEN);
        assert_ne!(child.hash(), parent.hash());
        assert!((0.0..=1.0).contains(&parent.similarity(&child)));
    }

    #[test]
    fn crossover_and_similarity_are_consistent() {
        let mut rng = StdRng::seed_from_u64(29);
        let a = RnnGenome::random(&mut rng);
        let b = RnnGenome::random(&mut rng);
        let child = RnnGenome::crossover(&a, &b, &mut rng);
        assert_eq!(child.genes().len(), GENOME_LEN);
        assert_eq!(a.similarity(&a), 1.0);
        assert!(a.similarity(&b) < 0.1);
    }

    #[test]
    fn export_import_preserves_the_next_output() {
        let mut rng = StdRng::seed_from_u64(31);
        let mut mind = RnnMind::random_structured(&mut rng);
        let mut step = inputs(3);
        for _ in 0..7 {
            let _ = mind.forward(&step);
        }
        // Export the state *before* the next tick, then replay that tick on the
        // restored mind. Exporting after would compare tick N against N+1.
        let before = mind.clone();
        let expected = mind.forward(&step);
        let mut restored = RnnMind::import(before.export()).expect("valid export");
        let got = restored.forward(&step);
        assert_eq!(expected, got);
        assert_eq!(mind.genome().hash(), restored.genome().hash());
    }

    #[test]
    fn learning_moves_weights_and_decays_eligibility() {
        let mut rng = StdRng::seed_from_u64(37);
        let mut mind = RnnMind::random_structured(&mut rng);
        let step = inputs(9);
        for _ in 0..4 {
            let _ = mind.forward(&step);
        }
        let before: Vec<f32> = mind.edges.iter().map(|e| e.weight).collect();
        mind.learn(1.0, 0.1);
        let changed = mind
            .edges
            .iter()
            .zip(&before)
            .filter(|(e, w)| (e.weight - *w).abs() > 1e-7)
            .count();
        assert!(changed > 0, "at least one eligible edge must update");
        assert!(mind.lifetime_updates >= 1);
        for edge in &mind.edges {
            assert!(edge.weight.is_finite() && edge.weight.abs() <= MAX_WEIGHT + 1e-5);
        }
    }

    #[test]
    fn fast_tanh_matches_libm() {
        for i in -400..=400 {
            let x = i as f32 / 100.0;
            let got = fast_tanh(x);
            let want = x.tanh();
            assert!(
                (got - want).abs() < 1.5e-4,
                "tanh({x}) = {got}, expected {want}"
            );
        }
        assert_eq!(fast_tanh(f32::NAN), 0.0);
        assert_eq!(fast_tanh(100.0), 1.0);
    }

    #[test]
    #[ignore = "microbenchmark; run explicitly"]
    fn forward_cost_per_brain() {
        use crate::sim::brain::NeuralBrain;
        use std::hint::black_box;
        use std::time::Instant;

        let mut rng = StdRng::seed_from_u64(2718);
        let inputs = inputs(99);
        let mut rnn = RnnMind::random_structured(&mut rng);
        let mut neat = NeuralBrain::new_minimal(&mut rng);
        // Warm up both code paths.
        for _ in 0..1_000 {
            black_box(rnn.forward(&inputs));
            black_box(neat.forward(&inputs));
        }
        let n = 50_000;
        let t0 = Instant::now();
        for _ in 0..n {
            black_box(rnn.forward(black_box(&inputs)));
        }
        let rnn_ns = t0.elapsed().as_nanos() as f64 / n as f64;
        let t1 = Instant::now();
        for _ in 0..n {
            black_box(neat.forward(black_box(&inputs)));
        }
        let neat_ns = t1.elapsed().as_nanos() as f64 / n as f64;
        println!("recurrent forward: {rnn_ns:.1} ns  |  NEAT forward: {neat_ns:.1} ns");
        assert!(rnn_ns.is_finite() && rnn_ns > 0.0);
    }

    #[test]
    fn extreme_inputs_never_produce_non_finite_state() {
        let mut rng = StdRng::seed_from_u64(41);
        let mut mind = RnnMind::random(&mut rng);
        for value in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1e30,
            -1e30,
        ] {
            let step = [value; INPUTS];
            let out = mind.forward(&step);
            assert!(out.iter().all(|v| v.is_finite()));
        }
        for i in 0..NEURONS {
            assert!(mind.activation(i).is_finite());
        }
    }
}
