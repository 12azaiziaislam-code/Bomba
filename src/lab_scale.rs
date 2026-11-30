//! Scale-out cohorts and memory budgets for the research lab.
//!
//! The integrated core ([`crate::lab_core`]) evolves one homogeneous
//! population. At 10k-100k agents that is wasteful: most agents sit still
//! between useful decisions, and uploading every genome and observation at
//! once would need hundreds of megabytes. This module adds the two missing
//! pieces without touching the core:
//!
//! * **Cohorts / LOD.** [`CohortLayout`] splits the population into an
//!   *active* cohort inferred on every pass and a *dormant* cohort that keeps
//!   its last action until its turn comes. Active agents are picked by a
//!   deterministic stride (`0, stride, 2 * stride, ..`), so no RNG state is
//!   needed to resume an experiment and the same seed always chooses the same
//!   agents. The stride is `ceil(agents / max_active)`, which bounds the active
//!   cohort by [`ScaleConfig::max_active`] and leaves at least half of that
//!   budget in use even for the largest populations.
//! * **Budgeted, chunked inference.** Weights are the only array that scales
//!   with the whole population; observations are sized for one bounded batch
//!   (default [`DEFAULT_BATCH`] = 4096 agents) and positions for all agents.
//!   [`LabScale::new`] shrinks the effective population until the weights and
//!   positions fit their budgets, and shrinks the batch until observations fit
//!   theirs. Every pass processes `batch` agents at a time, so peak observation
//!   memory never depends on the population size.
//!
//! # GPU thresholds
//!
//! No device is probed here. The batch planner reuses
//! [`crate::lab_gpu::DEFAULT_GPU_THRESHOLD`] to report how many chunks of a
//! pass are large enough for the batched mind route; smaller tails stay on the
//! CPU reference, exactly as [`crate::lab_gpu::LabGpu`] would route them. The
//! local forward pass is the portable reference used by the tests and the
//! benchmark, so this module is fully deterministic on machines without a GPU.
//!
//! # Determinism
//!
//! Founders use [`LabGenome::random`] (hash-based, no RNG state), positions and
//! non-spatial sensors use [`gene_key`] streams, and action selection breaks
//! ties on the lowest action index. Two [`LabScale`] instances built from the
//! same [`ScaleConfig`] therefore produce the same actions and the same
//! [`ScaleReport`] counts on every machine.

#![allow(dead_code)]

use crate::gpu_evolution::gene_key;
use crate::lab_genome::{LabArch, LabGenome};
use crate::lab_gpu::DEFAULT_GPU_THRESHOLD;
use std::fmt;
use std::time::Instant;

/// Default number of agents inferred per batch.
///
/// 4096 is well above the lab GPU threshold and keeps one observation buffer
/// at `4096 * sensors * 4` bytes, regardless of the population size.
pub const DEFAULT_BATCH: usize = 4_096;

/// Default ceiling for the active (level-of-detail) cohort.
pub const DEFAULT_MAX_ACTIVE: usize = 8_192;

/// Hard population ceiling accepted by [`ScaleConfig`].
pub const MAX_AGENTS: usize = 100_000;

/// Largest batch accepted by the planner. Matches the batched mind request
/// ceiling; requests above one GPU chunk are split into chunked dispatches.
pub const MAX_BATCH: usize = crate::gpu_mind::MAX_BATCH_AGENTS;

/// Default sensor width (matches the integrated core's controller).
pub const DEFAULT_SENSORS: usize = 8;
/// Default hidden width.
pub const DEFAULT_HIDDEN: usize = 16;
/// Default action count (matches `lab_metrics::N_ACTIONS`).
pub const DEFAULT_ACTIONS: usize = 5;

/// Default budget for all genomes' weights.
pub const DEFAULT_WEIGHT_BUDGET: usize = 128 * 1024 * 1024;
/// Default budget for one batch's observations.
pub const DEFAULT_OBSERVATION_BUDGET: usize = 16 * 1024 * 1024;
/// Default budget for all agents' positions.
pub const DEFAULT_POSITION_BUDGET: usize = 16 * 1024 * 1024;

/// World extent used for normalised sensors before a caller overrides it.
pub const DEFAULT_WORLD: [f32; 2] = crate::lab_gpu::DEFAULT_WORLD;

/// Largest accepted layer width; keeps one genome bounded even for a
/// deliberately hostile config (the weight budget still caps the population).
const MAX_LAYER: usize = 256;

/// Domain tag for deterministic agent positions.
const POSITION_DOMAIN: u32 = 0x5ca1_e001;
/// Domain tag for non-spatial sensor values.
const SENSOR_DOMAIN: u32 = 0x5e45_0002;

/// Scale settings for one lab population.
///
/// `agents` is clamped to [`MAX_AGENTS`], then further reduced until the
/// weights and positions fit their byte budgets. The observation budget caps
/// the batch size instead of the population, because only one chunk is alive
/// at a time. All budgets are inclusive (`bytes <= budget`).
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleConfig {
    pub seed: u64,
    /// Requested population size, `0..=MAX_AGENTS` after clamping.
    pub agents: usize,
    /// Requested agents per inference chunk.
    pub batch: usize,
    /// Ceiling for the active cohort; the rest is dormant.
    pub max_active: usize,
    pub sensors: usize,
    pub hidden: usize,
    pub actions: usize,
    /// World extent used to normalise positions into sensors.
    pub world: [f32; 2],
    pub weight_budget_bytes: usize,
    pub observation_budget_bytes: usize,
    pub position_budget_bytes: usize,
}

impl Default for ScaleConfig {
    fn default() -> Self {
        Self {
            seed: 7,
            agents: 10_000,
            batch: DEFAULT_BATCH,
            max_active: DEFAULT_MAX_ACTIVE,
            sensors: DEFAULT_SENSORS,
            hidden: DEFAULT_HIDDEN,
            actions: DEFAULT_ACTIONS,
            world: DEFAULT_WORLD,
            weight_budget_bytes: DEFAULT_WEIGHT_BUDGET,
            observation_budget_bytes: DEFAULT_OBSERVATION_BUDGET,
            position_budget_bytes: DEFAULT_POSITION_BUDGET,
        }
    }
}

impl ScaleConfig {
    /// Controller shape after clamping every layer into `1..=MAX_LAYER`.
    pub fn arch(&self) -> LabArch {
        LabArch::new(
            self.sensors.clamp(1, MAX_LAYER),
            self.hidden.clamp(1, MAX_LAYER),
            self.actions.clamp(1, MAX_LAYER),
        )
    }

    /// Combined byte budget of the three tracked arrays.
    pub fn total_budget_bytes(&self) -> usize {
        self.weight_budget_bytes
            .saturating_add(self.observation_budget_bytes)
            .saturating_add(self.position_budget_bytes)
    }
}

/// Deterministic active/dormant split of a population.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CohortLayout {
    /// Distance between active agents (`1` means every agent is active).
    pub stride: usize,
    /// Number of agents inferred on a pass.
    pub active: usize,
    /// Number of agents that keep their previous action.
    pub dormant: usize,
}

impl CohortLayout {
    /// Plan a split with at most `max_active` active agents.
    ///
    /// The active indices are exactly `0, stride, 2 * stride, ..` below
    /// `agents`. With `stride = ceil(agents / max_active)`, the active count is
    /// `ceil(agents / stride) <= max_active`.
    pub fn new(agents: usize, max_active: usize) -> Self {
        let max_active = max_active.max(1);
        let stride = if agents <= max_active {
            1
        } else {
            agents.div_ceil(max_active)
        };
        let active = agents.div_ceil(stride);
        Self {
            stride,
            active,
            dormant: agents.saturating_sub(active),
        }
    }

    /// True when `index` belongs to the active cohort.
    pub fn is_active(&self, index: usize) -> bool {
        index % self.stride.max(1) == 0
    }

    /// Agent index of active-cohort slot `rank`.
    pub fn active_index(&self, rank: usize) -> usize {
        rank.saturating_mul(self.stride.max(1))
    }
}

/// Byte usage of the three budgeted arrays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScaleMemory {
    /// All agents' genome weights (`f32`).
    pub weights: usize,
    /// One full batch of observations (`f32`).
    pub observations: usize,
    /// All agents' positions, two `f32` each.
    pub positions: usize,
    /// Sum of the three categories.
    pub total: usize,
    /// Sum of the configured category budgets.
    pub cap: usize,
}

impl ScaleMemory {
    /// True when the planned usage stays inside the combined budget. The
    /// category budgets are enforced while planning, so this is also true for
    /// each category individually.
    pub fn within_caps(&self) -> bool {
        self.total <= self.cap
    }
}

/// Result of one scale pass.
///
/// `ms` is wall-clock time for the inference pass only; construction and
/// genome allocation are reported separately by [`benchmark`]. `bytes` is
/// [`ScaleMemory::total`] for the arrays held by the instance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaleReport {
    /// Effective population after budget clamping.
    pub agents: usize,
    /// Agents inferred in the pass.
    pub active: usize,
    /// Agents that kept their previous action.
    pub dormant: usize,
    /// Inference chunks in the pass, `ceil(active / batch)`.
    pub batches: usize,
    /// Wall-clock milliseconds of the pass.
    pub ms: f64,
    /// Budgeted bytes held by the instance.
    pub bytes: usize,
}

impl ScaleReport {
    /// Bytes per agent for the tracked population-sized arrays (weights and
    /// positions). Returns `0` for an empty population.
    pub fn bytes_per_agent(&self) -> usize {
        if self.agents == 0 {
            0
        } else {
            self.bytes / self.agents
        }
    }
}

impl fmt::Display for ScaleReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "agents={} active={} dormant={} batches={} ms={:.3} bytes={}",
            self.agents, self.active, self.dormant, self.batches, self.ms, self.bytes
        )
    }
}

/// `ceil(active / batch)` with a zero-safe fallback.
pub const fn batch_count(active: usize, batch: usize) -> usize {
    if active == 0 || batch == 0 {
        0
    } else {
        active.div_ceil(batch)
    }
}

/// Number of full chunks in a pass that are large enough for the lab GPU route.
///
/// Mirrors [`crate::lab_gpu::LabGpu`]: a chunk smaller than
/// [`DEFAULT_GPU_THRESHOLD`] always stays on the CPU, so it is not counted.
pub fn gpu_eligible_batch_count(active: usize, batch: usize) -> usize {
    if active == 0 || batch == 0 || batch < DEFAULT_GPU_THRESHOLD {
        return 0;
    }
    let full = active / batch;
    let remainder = active % batch;
    full + usize::from(remainder >= DEFAULT_GPU_THRESHOLD)
}

/// A deterministic, budgeted population ready for chunked inference.
///
/// The struct owns every genome's flat weights (dormant agents need them when
/// their turn comes), all positions, and a single observation buffer sized for
/// the largest batch. Inference never allocates in the steady state.
pub struct LabScale {
    config: ScaleConfig,
    arch: LabArch,
    params: usize,
    cohorts: CohortLayout,
    world: [f32; 2],
    batch: usize,
    weights: Vec<f32>,
    positions: Vec<f32>,
    observations: Vec<f32>,
    hidden: Vec<f32>,
    scores: Vec<f32>,
    actions: Vec<u16>,
    memory: ScaleMemory,
    tick: u64,
}

impl LabScale {
    /// Build the population, applying the memory budgets.
    ///
    /// 1. `agents` is clamped to [`MAX_AGENTS`].
    /// 2. It is reduced until `agents * params * 4` fits
    ///    `weight_budget_bytes` and `agents * 8` fits
    ///    `position_budget_bytes`.
    /// 3. The batch is reduced until `batch * sensors * 4` fits
    ///    `observation_budget_bytes`.
    ///
    /// The effective numbers are all visible through the accessors and the
    /// resulting [`ScaleReport`].
    pub fn new(config: ScaleConfig) -> Self {
        let arch = config.arch();
        let params = arch.params_len();
        let requested = config.agents.min(MAX_AGENTS);

        let weights_per_agent = params.saturating_mul(4);
        let positions_per_agent = 2 * 4;
        let max_by_weights = if weights_per_agent == 0 {
            0
        } else {
            config.weight_budget_bytes / weights_per_agent
        };
        let max_by_positions = config.position_budget_bytes / positions_per_agent;
        let agents = requested.min(max_by_weights).min(max_by_positions);

        let world = if config.world[0].is_finite()
            && config.world[1].is_finite()
            && config.world[0] > 0.0
            && config.world[1] > 0.0
        {
            config.world
        } else {
            DEFAULT_WORLD
        };

        let cohorts = CohortLayout::new(agents, config.max_active);
        let observation_row = arch.input.saturating_mul(4);
        let max_batch_by_budget = if observation_row == 0 {
            0
        } else {
            config.observation_budget_bytes / observation_row
        };
        let desired_batch = config.batch.max(1).min(MAX_BATCH);
        let batch = if cohorts.active == 0 {
            0
        } else {
            desired_batch.min(max_batch_by_budget).min(cohorts.active)
        };

        let mut weights = Vec::with_capacity(agents.saturating_mul(params));
        for index in 0..agents {
            let founder = config
                .seed
                .wrapping_add((index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                .max(1);
            let genome = LabGenome::random(founder, arch);
            debug_assert_eq!(genome.weights.len(), params);
            weights.extend_from_slice(&genome.weights);
        }

        let mut positions = Vec::with_capacity(agents * 2);
        for index in 0..agents {
            let key_x = gene_key(config.seed, 0, POSITION_DOMAIN, index as u32, 0);
            let key_y = gene_key(config.seed, 0, POSITION_DOMAIN, index as u32, 1);
            positions.push(unit_from_key(key_x) * world[0]);
            positions.push(unit_from_key(key_y) * world[1]);
        }

        let memory = ScaleMemory {
            weights: weights.len() * 4,
            observations: batch.saturating_mul(arch.input).saturating_mul(4),
            positions: positions.len() * 4,
            total: 0,
            cap: config.total_budget_bytes(),
        };
        let memory = ScaleMemory {
            total: memory
                .weights
                .saturating_add(memory.observations)
                .saturating_add(memory.positions),
            ..memory
        };

        Self {
            config,
            arch,
            params,
            cohorts,
            world,
            batch,
            weights,
            positions,
            observations: vec![0.0; batch.saturating_mul(arch.input)],
            hidden: vec![0.0; arch.hidden],
            scores: vec![0.0; arch.output],
            actions: vec![0; agents],
            memory,
            tick: 0,
        }
    }

    pub fn config(&self) -> &ScaleConfig {
        &self.config
    }

    pub fn arch(&self) -> LabArch {
        self.arch
    }

    /// Effective population after budget clamping.
    pub fn agents(&self) -> usize {
        self.actions.len()
    }

    pub fn active(&self) -> usize {
        self.cohorts.active
    }

    pub fn dormant(&self) -> usize {
        self.cohorts.dormant
    }

    /// Deterministic stride between active agents.
    pub fn stride(&self) -> usize {
        self.cohorts.stride
    }

    pub fn cohorts(&self) -> CohortLayout {
        self.cohorts
    }

    /// Effective agents per chunk (bounded by the observation budget).
    pub fn batch_size(&self) -> usize {
        self.batch
    }

    /// Chunks in one pass, `ceil(active / batch)`.
    pub fn batches(&self) -> usize {
        batch_count(self.active(), self.batch)
    }

    pub fn memory(&self) -> ScaleMemory {
        self.memory
    }

    /// Planned chunks that meet the lab GPU threshold.
    pub fn gpu_eligible_batches(&self) -> usize {
        gpu_eligible_batch_count(self.active(), self.batch)
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Last action per agent. Dormant agents keep their previous value.
    pub fn actions(&self) -> &[u16] {
        &self.actions
    }

    /// Agent positions as `[x0, y0, x1, y1, ..]`.
    pub fn positions(&self) -> &[f32] {
        &self.positions
    }

    /// Cohort of `index`, or `None` when outside the population.
    pub fn cohort(&self, index: usize) -> Option<Cohort> {
        if index >= self.agents() {
            return None;
        }
        Some(if self.cohorts.is_active(index) {
            Cohort::Active
        } else {
            Cohort::Dormant
        })
    }

    /// Active agent indices in inference order.
    pub fn active_indices(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.cohorts.active).map(move |rank| self.cohorts.active_index(rank))
    }

    /// Stable checksum of the deterministic state (actions and positions).
    pub fn checksum(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for action in &self.actions {
            hash ^= u64::from(*action);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for position in &self.positions {
            hash ^= u64::from(position.to_bits());
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash
    }

    /// Run one chunked pass over the active cohort.
    ///
    /// Observations and actions are produced batch by batch; the full
    /// population's weights are never copied. Dormant agents are not visited,
    /// so their last action survives until their slot becomes active on a later
    /// tick (a real LOD scheduler rotates `max_active` slots over time).
    pub fn run(&mut self) -> ScaleReport {
        let started = Instant::now();
        self.tick = self.tick.saturating_add(1);

        let active = self.cohorts.active;
        let batch = self.batch;
        let mut start = 0usize;
        while batch > 0 && start < active {
            let count = batch.min(active - start);
            self.fill_observations(start, count);
            self.infer_batch(start, count);
            start += count;
        }

        ScaleReport {
            agents: self.agents(),
            active,
            dormant: self.cohorts.dormant,
            batches: batch_count(active, batch),
            ms: started.elapsed().as_secs_f64() * 1000.0,
            bytes: self.memory.total,
        }
    }

    /// Fill the observation scratch for active ranks `start..start + count`.
    fn fill_observations(&mut self, start: usize, count: usize) {
        let input = self.arch.input;
        let stride = self.cohorts.stride;
        let seed = self.config.seed;
        let world = self.world;
        for slot in 0..count {
            let agent = (start + slot) * stride;
            let x = self.positions[agent * 2];
            let y = self.positions[agent * 2 + 1];
            let row_start = slot * input;
            for sensor in 0..input {
                self.observations[row_start + sensor] =
                    sensor_value(seed, world, agent, x, y, sensor);
            }
        }
    }

    /// Portable flat-MLP forward pass for one chunk, in mind layout:
    /// `w1 (hidden * input), b1, w2 (output * hidden), b2`.
    fn infer_batch(&mut self, start: usize, count: usize) {
        let arch = self.arch;
        let params = self.params;
        let stride = self.cohorts.stride;
        let w1_len = arch.hidden * arch.input;
        let b1_off = w1_len;
        let w2_off = w1_len + arch.hidden;
        let b2_off = w2_off + arch.output * arch.hidden;

        let weights = &self.weights;
        let observations = &self.observations;
        let hidden = &mut self.hidden;
        let scores = &mut self.scores;
        let actions = &mut self.actions;

        for slot in 0..count {
            let agent = (start + slot) * stride;
            let row = &weights[agent * params..(agent + 1) * params];
            let sensors = &observations[slot * arch.input..(slot + 1) * arch.input];

            for h in 0..arch.hidden {
                let base = h * arch.input;
                let mut acc = row[b1_off + h];
                for j in 0..arch.input {
                    acc += row[base + j] * sensors[j];
                }
                hidden[h] = acc.tanh();
            }

            let mut best = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for o in 0..arch.output {
                let base = w2_off + o * arch.hidden;
                let mut acc = row[b2_off + o];
                for h in 0..arch.hidden {
                    acc += row[base + h] * hidden[h];
                }
                scores[o] = acc;
                if acc > best_score {
                    best_score = acc;
                    best = o;
                }
            }
            actions[agent] = best as u16;
        }
    }
}

/// Which cohort an agent belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cohort {
    /// Inferred on every pass.
    Active,
    /// Keeps its previous action until its slot rotates in.
    Dormant,
}

impl Cohort {
    pub fn is_active(self) -> bool {
        matches!(self, Cohort::Active)
    }
}

/// Build a population, run one pass and print the measured numbers.
///
/// Construction time is printed separately because genome allocation dominates
/// the first pass at 100k agents. The returned report's `ms` covers inference
/// only, so batch and memory costs stay comparable across populations.
pub fn benchmark(config: ScaleConfig) -> ScaleReport {
    let build_started = Instant::now();
    let mut scale = LabScale::new(config);
    let build_ms = build_started.elapsed().as_secs_f64() * 1000.0;
    let report = scale.run();
    println!("[lab_scale] build_ms={build_ms:.3} | {}", report);
    report
}

/// Uniform `[0, 1)` from a hash key (same convention as `lab_genome`).
fn unit_from_key(key: u32) -> f32 {
    (key >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// Deterministic sensor value in `[-1, 1]`.
///
/// The first two sensors are normalised world coordinates; the rest mix the
/// position with a stateless hash stream, so no RNG or transcendental function
/// is involved and the value is stable across machines.
fn sensor_value(seed: u64, world: [f32; 2], agent: usize, x: f32, y: f32, sensor: usize) -> f32 {
    let nx = (x / world[0]).clamp(0.0, 1.0);
    let ny = (y / world[1]).clamp(0.0, 1.0);
    match sensor {
        0 => nx * 2.0 - 1.0,
        1 => ny * 2.0 - 1.0,
        _ => {
            let key = gene_key(
                seed,
                agent as u64,
                SENSOR_DOMAIN,
                agent as u32,
                sensor as u32,
            );
            let unit = unit_from_key(key);
            let blend = nx * sensor as f32 + ny * (sensor as f32 + 1.0) + unit;
            let fraction = blend - blend.floor();
            fraction * 2.0 - 1.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(agents: usize) -> ScaleConfig {
        ScaleConfig {
            agents,
            ..ScaleConfig::default()
        }
    }

    #[test]
    fn ten_k_config_within_caps() {
        let mut scale = LabScale::new(config(10_000));
        let memory = scale.memory();
        assert_eq!(scale.agents(), 10_000);
        assert_eq!(scale.active() + scale.dormant(), 10_000);
        assert_eq!(scale.stride(), 2);
        assert_eq!(scale.active(), 5_000);
        assert_eq!(scale.dormant(), 5_000);
        assert!(memory.within_caps());
        assert!(memory.weights <= scale.config().weight_budget_bytes);
        assert!(memory.observations <= scale.config().observation_budget_bytes);
        assert!(memory.positions <= scale.config().position_budget_bytes);
        assert!(memory.total <= scale.config().total_budget_bytes());

        let report = scale.run();
        assert_eq!(report.agents, 10_000);
        assert_eq!(report.active, 5_000);
        assert_eq!(report.dormant, 5_000);
        assert_eq!(report.batches, 2);
        assert_eq!(report.bytes, memory.total);
        assert!(report.ms.is_finite() && report.ms >= 0.0);
    }

    #[test]
    fn fifty_k_config_within_caps() {
        let mut scale = LabScale::new(config(50_000));
        let memory = scale.memory();
        assert_eq!(scale.agents(), 50_000);
        assert_eq!(scale.stride(), 7);
        assert_eq!(scale.active(), 7_143);
        assert_eq!(scale.dormant(), 42_857);
        assert!(memory.within_caps());
        assert!(memory.weights <= scale.config().weight_budget_bytes);
        assert!(memory.observations <= scale.config().observation_budget_bytes);
        assert!(memory.positions <= scale.config().position_budget_bytes);

        let report = scale.run();
        assert_eq!(report.agents, 50_000);
        assert_eq!(report.batches, 2);
        assert_eq!(report.bytes, memory.total);
    }

    #[test]
    fn hundred_k_config_within_gpu_bounds() {
        let config = ScaleConfig {
            agents: 100_000,
            batch: 100_000,
            max_active: 100_000,
            ..ScaleConfig::default()
        };
        assert_eq!(MAX_AGENTS, 100_000);
        assert!(MAX_BATCH >= MAX_AGENTS);
        let mut scale = LabScale::new(config.clone());

        assert_eq!(scale.agents(), 100_000);
        assert_eq!(scale.arch().params_len(), 229);
        assert_eq!(scale.active(), 100_000);
        assert_eq!(scale.dormant(), 0);
        assert_eq!(scale.batch_size(), 100_000);
        assert_eq!(scale.batches(), 1);
        assert_eq!(scale.gpu_eligible_batches(), 1);

        let memory = scale.memory();
        assert!(memory.within_caps());
        assert!(memory.weights <= config.weight_budget_bytes);
        assert!(memory.weights <= DEFAULT_WEIGHT_BUDGET);
        assert!(memory.observations <= config.observation_budget_bytes);
        assert!(memory.positions <= config.position_budget_bytes);
        // 100k * 229 genes * 4 B fits the default 128 MiB weight budget.
        assert_eq!(memory.weights, 100_000 * 229 * 4);
        assert!(memory.weights <= 128 * 1024 * 1024);

        // One LabScale batch is one full-population request, but the GPU mind
        // kernel still splits it into bounded storage-buffer chunks.
        let cap = crate::gpu_mind::batch_capacity(8, 16, 5, MAX_AGENTS);
        assert!(cap < MAX_AGENTS, "GPU chunk cap={cap}");
        assert_eq!(
            crate::gpu_mind::chunk_count(MAX_AGENTS, cap),
            MAX_AGENTS.div_ceil(cap)
        );

        let report = scale.run();
        assert_eq!(report.agents, 100_000);
        assert_eq!(report.active, 100_000);
        assert_eq!(report.batches, 1);
        assert_eq!(report.bytes, memory.total);
        assert!(report.ms.is_finite() && report.ms >= 0.0);

        // Same config, same actions: no hidden state depends on the batch plan.
        let mut twin = LabScale::new(config);
        twin.run();
        assert_eq!(scale.checksum(), twin.checksum());
    }

    #[test]
    fn dormant_counts_are_bounded() {
        let layout = CohortLayout::new(100_000, DEFAULT_MAX_ACTIVE);
        assert_eq!(layout.stride, 13);
        assert_eq!(layout.active, 7_693);
        assert_eq!(layout.dormant, 92_307);
        assert!(layout.active <= DEFAULT_MAX_ACTIVE);
        assert_eq!(layout.active + layout.dormant, 100_000);
        // At least half of the LOD budget is actually used, and the dormant
        // cohort can never exceed the leftover population.
        assert!(layout.active >= DEFAULT_MAX_ACTIVE / 2);
        assert!(layout.dormant <= 100_000 - layout.active);
        assert!(layout.dormant <= 100_000 - DEFAULT_MAX_ACTIVE / 2);
        assert!(layout.is_active(0));
        assert!(!layout.is_active(1));
        assert!(layout.is_active(layout.stride));
        assert_eq!(layout.active_index(0), 0);
        assert_eq!(layout.active_index(2), 2 * layout.stride);

        // A population inside the budget has no dormant agents.
        let flat = CohortLayout::new(1_000, DEFAULT_MAX_ACTIVE);
        assert_eq!((flat.stride, flat.active, flat.dormant), (1, 1_000, 0));
    }

    #[test]
    fn deterministic_actions_and_counts() {
        let config = config(10_000);
        let mut a = LabScale::new(config.clone());
        let mut b = LabScale::new(config);
        let report_a = a.run();
        let report_b = b.run();

        assert_eq!(a.checksum(), b.checksum());
        assert_eq!(a.actions(), b.actions());
        assert_eq!(a.positions(), b.positions());
        assert_eq!(
            (
                report_a.agents,
                report_a.active,
                report_a.dormant,
                report_a.batches,
                report_a.bytes
            ),
            (
                report_b.agents,
                report_b.active,
                report_b.dormant,
                report_b.batches,
                report_b.bytes
            )
        );

        // Re-running the same instance is also stable (no hidden RNG state).
        let checksum = a.checksum();
        let again = a.run();
        assert_eq!(a.checksum(), checksum);
        assert_eq!(again.batches, report_a.batches);
    }

    #[test]
    fn batch_count_math() {
        assert_eq!(batch_count(0, DEFAULT_BATCH), 0);
        assert_eq!(batch_count(10_000, 0), 0);
        assert_eq!(batch_count(1, DEFAULT_BATCH), 1);
        assert_eq!(batch_count(DEFAULT_BATCH, DEFAULT_BATCH), 1);
        assert_eq!(batch_count(DEFAULT_BATCH + 1, DEFAULT_BATCH), 2);
        assert_eq!(batch_count(10_000, DEFAULT_BATCH), 3);
        assert_eq!(batch_count(50_000, DEFAULT_BATCH), 13);

        // Full batches above the GPU floor, a tail below it stays CPU-only.
        assert!(DEFAULT_BATCH >= DEFAULT_GPU_THRESHOLD);
        assert_eq!(gpu_eligible_batch_count(10_000, DEFAULT_BATCH), 3);
        assert_eq!(gpu_eligible_batch_count(DEFAULT_BATCH, DEFAULT_BATCH), 1);
        assert_eq!(
            gpu_eligible_batch_count(DEFAULT_BATCH + DEFAULT_GPU_THRESHOLD - 1, DEFAULT_BATCH),
            1
        );
        assert_eq!(
            gpu_eligible_batch_count(10_000, DEFAULT_GPU_THRESHOLD - 1),
            0
        );
    }

    #[test]
    fn observation_budget_caps_the_batch() {
        let scale = LabScale::new(ScaleConfig {
            agents: 1_000,
            observation_budget_bytes: DEFAULT_SENSORS * 4 * 10,
            ..ScaleConfig::default()
        });
        assert_eq!(scale.agents(), 1_000);
        assert_eq!(scale.batch_size(), 10);
        assert_eq!(scale.batches(), 100);
        assert!(scale.memory().observations <= DEFAULT_SENSORS * 4 * 10);
        assert!(scale.memory().within_caps());
    }

    #[test]
    fn weight_budget_caps_the_population() {
        let config = ScaleConfig {
            agents: 100_000,
            weight_budget_bytes: 4 * 1024 * 1024,
            ..ScaleConfig::default()
        };
        let per_agent = config.arch().params_len() * 4;
        let expected = (4 * 1024 * 1024) / per_agent;
        let scale = LabScale::new(config);
        assert_eq!(scale.agents(), expected);
        assert!(scale.agents() < 100_000);
        assert!(scale.memory().weights <= 4 * 1024 * 1024);
        assert!(scale.memory().within_caps());
        assert_eq!(scale.active() + scale.dormant(), expected);
    }

    #[test]
    #[ignore = "10k-agent benchmark; run with --ignored --test-threads=1"]
    fn bench_10k_agents() {
        let report = benchmark(config(10_000));
        assert_eq!(report.agents, 10_000);
        assert_eq!(report.active + report.dormant, report.agents);
        assert!(report.batches > 0);
        assert!(report.bytes > 0);
        assert!(report.ms.is_finite());
        assert_eq!(report.batches, batch_count(report.active, DEFAULT_BATCH));
    }

    #[test]
    #[ignore = "100k-agent benchmark; slow, run with --ignored --test-threads=1"]
    fn bench_100k_agents() {
        let report = benchmark(config(100_000));
        assert_eq!(report.agents, 100_000);
        assert_eq!(report.active + report.dormant, report.agents);
        assert!(report.active <= DEFAULT_MAX_ACTIVE);
        assert!(report.dormant > 0);
        assert!(report.batches > 0);
        assert!(report.bytes > 0);
        assert!(report.ms.is_finite());
        assert_eq!(report.batches, batch_count(report.active, DEFAULT_BATCH));
    }
}
