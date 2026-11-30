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
//! * **Hard resident ceiling.** [`ScaleConfig::memory_budget_bytes`] bounds the
//!   sum of every resident array (genome weights, observations, positions,
//!   actions and inference scratch). [`LabScale::try_new`] rejects a request
//!   above it instead of overcommitting; [`LabScale::new`] shrinks the
//!   population until it fits. The default ceiling is
//!   [`DEFAULT_MEMORY_BUDGET`] (512 MiB), which leaves a 100k-agent population
//!   with the default 8-16-5 controller far below the cap.
//! * **Allocation audit.** Genomes are generated directly into one flat
//!   weight buffer (no per-agent `Vec`), observations/actions/scratch are
//!   allocated once, and [`LabScale::run`] reuses them. [`MemoryAudit`] reports
//!   the resident breakdown plus the tracked build and pass peaks, and the
//!   tests measure real allocator counts and high-water bytes.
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

/// Default hard ceiling for every resident lab array (512 MiB).
///
/// [`LabScale::try_new`] rejects a configuration whose requested arrays exceed
/// this ceiling; [`LabScale::new`] shrinks the population until it fits. `0`
/// disables the hard ceiling and leaves only the per-category budgets.
pub const DEFAULT_MEMORY_BUDGET: usize = 512 * 1024 * 1024;
/// Default budget for all genomes' weights.
pub const DEFAULT_WEIGHT_BUDGET: usize = 384 * 1024 * 1024;
/// Default budget for one batch's observations.
pub const DEFAULT_OBSERVATION_BUDGET: usize = 64 * 1024 * 1024;
/// Default budget for all agents' positions.
pub const DEFAULT_POSITION_BUDGET: usize = 64 * 1024 * 1024;

/// World extent used for normalised sensors before a caller overrides it.
pub const DEFAULT_WORLD: [f32; 2] = crate::lab_gpu::DEFAULT_WORLD;

/// Bytes per agent for the two `f32` position coordinates.
const POSITION_BYTES_PER_AGENT: usize = 2 * 4;
/// Bytes per agent for the last action (`u16`).
const ACTION_BYTES_PER_AGENT: usize = 2;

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
    /// Hard ceiling for every resident array. `try_new` rejects a request above
    /// it; `new` shrinks the population. `0` disables the hard ceiling.
    pub memory_budget_bytes: usize,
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
            memory_budget_bytes: DEFAULT_MEMORY_BUDGET,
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

    /// Combined byte budget of the three category arrays.
    pub fn total_budget_bytes(&self) -> usize {
        self.weight_budget_bytes
            .saturating_add(self.observation_budget_bytes)
            .saturating_add(self.position_budget_bytes)
    }

    /// Hard resident ceiling; `usize::MAX` when the hard cap is disabled.
    pub fn hard_budget_bytes(&self) -> usize {
        if self.memory_budget_bytes == 0 {
            usize::MAX
        } else {
            self.memory_budget_bytes
        }
    }

    /// Effective cap: the smaller of the category sum and the hard ceiling.
    pub fn effective_budget_bytes(&self) -> usize {
        self.total_budget_bytes().min(self.hard_budget_bytes())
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

/// Byte usage of every resident lab array.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScaleMemory {
    /// All agents' genome weights (`f32`), stored as one flat buffer.
    ///
    /// This is the genome payload: there is no per-agent `LabGenome` or
    /// per-agent weight `Vec`, so no separate genome-header allocation exists.
    pub weights: usize,
    /// One full batch of observations (`f32`).
    pub observations: usize,
    /// All agents' positions, two `f32` each.
    pub positions: usize,
    /// Last action per agent (`u16`), including dormant agents.
    pub actions: usize,
    /// Reused inference scratch: hidden activations plus action scores.
    pub scratch: usize,
    /// Sum of every resident category.
    pub total: usize,
    /// Effective cap (category sum or hard ceiling, whichever is smaller).
    pub cap: usize,
}

impl ScaleMemory {
    /// Genome payload bytes (weights only; no per-agent Vec overhead).
    pub fn genome_bytes(&self) -> usize {
        self.weights
    }

    /// True when the planned usage stays inside the combined budget. The
    /// category budgets are enforced while planning, so this is also true for
    /// each category individually.
    pub fn within_caps(&self) -> bool {
        self.total <= self.cap
    }

    /// Bytes left below the cap (`0` when over it).
    pub fn headroom_bytes(&self) -> usize {
        self.cap.saturating_sub(self.total)
    }
}

impl fmt::Display for ScaleMemory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "genomes/weights={} observations={} positions={} actions={} scratch={} total={} cap={}",
            self.weights,
            self.observations,
            self.positions,
            self.actions,
            self.scratch,
            self.total,
            self.cap
        )
    }
}

/// Resident bytes plus the high-water marks for construction and a pass.
///
/// The peaks are sums of simultaneously-live tracked arrays. Construction
/// allocates each final array exactly once and never holds a second
/// population-sized buffer, so `build_peak_bytes == resident.total`. A pass
/// only overwrites the observation/scratch buffers, so `pass_peak_bytes` never
/// grows either; the allocation tests corroborate this with a real tracking
/// allocator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryAudit {
    pub resident: ScaleMemory,
    /// Highest simultaneously-live tracked bytes while building.
    pub build_peak_bytes: usize,
    /// Highest simultaneously-live tracked bytes while running one pass.
    pub pass_peak_bytes: usize,
}

impl MemoryAudit {
    pub fn headroom_bytes(&self) -> usize {
        self.resident.headroom_bytes()
    }

    pub fn within_caps(&self) -> bool {
        self.build_peak_bytes <= self.resident.cap && self.pass_peak_bytes <= self.resident.cap
    }
}

/// A request that does not fit the hard memory ceiling.
///
/// Returned by [`LabScale::try_new`]; nothing is allocated before the request
/// is rejected, so a caller can fall back to a smaller population safely.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScaleBudgetError {
    pub requested_agents: usize,
    pub requested_batch: usize,
    pub requested_bytes: usize,
    pub cap_bytes: usize,
}

impl ScaleBudgetError {
    /// Bytes the request exceeds the cap by.
    pub fn over_by_bytes(&self) -> usize {
        self.requested_bytes.saturating_sub(self.cap_bytes)
    }
}

impl fmt::Display for ScaleBudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "lab request needs {} bytes ({} agents x {} batch) but the cap is {} bytes (over by {})",
            self.requested_bytes,
            self.requested_agents,
            self.requested_batch,
            self.cap_bytes,
            self.over_by_bytes()
        )
    }
}

impl std::error::Error for ScaleBudgetError {}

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

/// Scratch bytes reused by every forward pass (`hidden` + `scores`).
fn scratch_bytes(arch: LabArch) -> usize {
    arch.hidden
        .saturating_add(arch.output)
        .saturating_mul(std::mem::size_of::<f32>())
}

/// Exact resident bytes for `agents` and `batch` under `config`.
fn memory_usage(config: &ScaleConfig, arch: LabArch, agents: usize, batch: usize) -> ScaleMemory {
    let params = arch.params_len();
    let weights = agents.saturating_mul(params).saturating_mul(4);
    let observations = batch.saturating_mul(arch.input).saturating_mul(4);
    let positions = agents.saturating_mul(POSITION_BYTES_PER_AGENT);
    let actions = agents.saturating_mul(ACTION_BYTES_PER_AGENT);
    let scratch = scratch_bytes(arch);
    ScaleMemory {
        weights,
        observations,
        positions,
        actions,
        scratch,
        total: weights
            .saturating_add(observations)
            .saturating_add(positions)
            .saturating_add(actions)
            .saturating_add(scratch),
        cap: config.effective_budget_bytes(),
    }
}

/// Population and batch after every category and hard cap is applied.
///
/// The hard cap is monotonic in the population, so the largest fitting
/// population is found by binary search instead of trial allocations.
fn plan_population(config: &ScaleConfig, arch: LabArch) -> (usize, usize, CohortLayout) {
    let params = arch.params_len();
    let requested = config.agents.min(MAX_AGENTS);

    let weights_per_agent = params.saturating_mul(4);
    let max_by_weights = if weights_per_agent == 0 {
        0
    } else {
        config.weight_budget_bytes / weights_per_agent
    };
    let max_by_positions = config.position_budget_bytes / POSITION_BYTES_PER_AGENT;

    let observation_row = arch.input.saturating_mul(4);
    let max_batch_by_budget = if observation_row == 0 {
        0
    } else {
        config.observation_budget_bytes / observation_row
    };
    let desired_batch = config.batch.max(1).min(MAX_BATCH);
    let batch_cap = desired_batch.min(max_batch_by_budget);

    let mut agents = requested.min(max_by_weights).min(max_by_positions);
    let cap = config.effective_budget_bytes();
    let per_agent = weights_per_agent
        .saturating_add(POSITION_BYTES_PER_AGENT)
        .saturating_add(ACTION_BYTES_PER_AGENT);
    let fixed = scratch_bytes(arch);
    let memory_at = |population: usize| {
        let layout = CohortLayout::new(population, config.max_active);
        let batch = if layout.active == 0 {
            0
        } else {
            batch_cap.min(layout.active)
        };
        population
            .saturating_mul(per_agent)
            .saturating_add(fixed)
            .saturating_add(batch.saturating_mul(observation_row))
    };

    if memory_at(0) > cap {
        agents = 0;
    } else {
        let mut low = 0usize;
        let mut high = agents;
        while low < high {
            let mid = low + (high - low + 1) / 2;
            if memory_at(mid) <= cap {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        agents = low;
    }

    let cohorts = CohortLayout::new(agents, config.max_active);
    let batch = if cohorts.active == 0 {
        0
    } else {
        batch_cap.min(cohorts.active)
    };
    (agents, batch, cohorts)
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
    build_peak_bytes: usize,
    pass_peak_bytes: usize,
    tick: u64,
}

impl LabScale {
    /// Build the population, shrinking it until every budget fits.
    ///
    /// 1. `agents` is clamped to [`MAX_AGENTS`].
    /// 2. It is reduced until `agents * params * 4` fits
    ///    `weight_budget_bytes` and `agents * 8` fits
    ///    `position_budget_bytes`.
    /// 3. The batch is reduced until `batch * sensors * 4` fits
    ///    `observation_budget_bytes`.
    /// 4. The population is reduced further until the total of every resident
    ///    array fits [`ScaleConfig::memory_budget_bytes`].
    ///
    /// The effective numbers are all visible through the accessors and the
    /// resulting [`ScaleReport`]. Use [`Self::try_new`] when an over-cap
    /// request must be rejected instead of shrunk.
    pub fn new(config: ScaleConfig) -> Self {
        let arch = config.arch();
        let params = arch.params_len();
        let (agents, batch, cohorts) = plan_population(&config, arch);

        let world = if config.world[0].is_finite()
            && config.world[1].is_finite()
            && config.world[0] > 0.0
            && config.world[1] > 0.0
        {
            config.world
        } else {
            DEFAULT_WORLD
        };

        // One flat allocation for every genome. Founders are written straight
        // into the buffer; no per-agent LabGenome/Vec is created. The GPU path
        // still needs the observation-budget batch and cohort layout.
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
        let mut weights = vec![0.0f32; agents.saturating_mul(params)];
        for (index, chunk) in weights.chunks_mut(params).enumerate() {
            let founder = config
                .seed
                .wrapping_add((index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                .max(1);
            let written = LabGenome::write_random_weights(founder, arch, chunk);
            debug_assert_eq!(written, params);
        }

        let mut positions = Vec::with_capacity(agents.saturating_mul(2));
        for index in 0..agents {
            let key_x = gene_key(config.seed, 0, POSITION_DOMAIN, index as u32, 0);
            let key_y = gene_key(config.seed, 0, POSITION_DOMAIN, index as u32, 1);
            positions.push(unit_from_key(key_x) * world[0]);
            positions.push(unit_from_key(key_y) * world[1]);
        }

        let memory = memory_usage(&config, arch, agents, batch);
        // Every array is allocated once at its final size and no temporary
        // population-sized buffer exists, so the build high-water mark is the
        // resident total.
        let build_peak_bytes = memory.total;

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
            build_peak_bytes,
            pass_peak_bytes: memory.total,
            tick: 0,
        }
    }

    /// Build only when the requested arrays fit the hard memory ceiling.
    ///
    /// Unlike [`Self::new`], this never silently shrinks an over-cap request:
    /// it returns [`ScaleBudgetError`] before allocating anything. Category
    /// budgets (`weight_budget_bytes`, ...) remain soft planning caps and may
    /// still reduce the effective population after the hard check passes.
    pub fn try_new(config: ScaleConfig) -> Result<Self, ScaleBudgetError> {
        let arch = config.arch();
        let requested_agents = config.agents.min(MAX_AGENTS);
        let requested_layout = CohortLayout::new(requested_agents, config.max_active);
        let requested_batch = config
            .batch
            .max(1)
            .min(MAX_BATCH)
            .min(requested_layout.active);
        let requested = memory_usage(&config, arch, requested_agents, requested_batch);
        let cap = config.hard_budget_bytes();
        if requested.total > cap {
            return Err(ScaleBudgetError {
                requested_agents,
                requested_batch,
                requested_bytes: requested.total,
                cap_bytes: cap,
            });
        }
        Ok(Self::new(config))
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

    /// Resident bytes and the build/pass high-water marks.
    pub fn audit(&self) -> MemoryAudit {
        MemoryAudit {
            resident: self.memory,
            build_peak_bytes: self.build_peak_bytes,
            pass_peak_bytes: self.pass_peak_bytes,
        }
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

        // A pass only overwrites the existing observation/scratch buffers.
        self.pass_peak_bytes = self.pass_peak_bytes.max(self.memory.total);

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

/// Result of the memory benchmark: one pass plus the resident/peak audit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaleMemoryBenchmark {
    pub report: ScaleReport,
    pub audit: MemoryAudit,
    pub build_ms: f64,
}

/// Build through [`LabScale::try_new`], run one pass and print the full audit.
///
/// Over-cap requests are rejected with [`ScaleBudgetError`] before any
/// population array is allocated.
pub fn benchmark_memory(config: ScaleConfig) -> Result<ScaleMemoryBenchmark, ScaleBudgetError> {
    let build_started = Instant::now();
    let mut scale = LabScale::try_new(config)?;
    let build_ms = build_started.elapsed().as_secs_f64() * 1000.0;
    let report = scale.run();
    let audit = scale.audit();
    println!("[lab_scale] build_ms={build_ms:.3} | {report}");
    println!("[lab_scale] {}", audit.resident);
    println!(
        "[lab_scale] build_peak={} pass_peak={} headroom={}",
        audit.build_peak_bytes,
        audit.pass_peak_bytes,
        audit.headroom_bytes()
    );
    Ok(ScaleMemoryBenchmark {
        report,
        audit,
        build_ms,
    })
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
    let audit = scale.audit();
    println!("[lab_scale] build_ms={build_ms:.3} | {report}");
    println!("[lab_scale] {}", audit.resident);
    println!(
        "[lab_scale] build_peak={} pass_peak={} headroom={}",
        audit.build_peak_bytes,
        audit.pass_peak_bytes,
        audit.headroom_bytes()
    );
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

    fn resident_pointers(scale: &LabScale) -> [usize; 6] {
        [
            scale.weights.as_ptr() as usize,
            scale.positions.as_ptr() as usize,
            scale.observations.as_ptr() as usize,
            scale.hidden.as_ptr() as usize,
            scale.scores.as_ptr() as usize,
            scale.actions.as_ptr() as usize,
        ]
    }

    fn resident_capacities(scale: &LabScale) -> [usize; 6] {
        [
            scale.weights.capacity(),
            scale.positions.capacity(),
            scale.observations.capacity(),
            scale.hidden.capacity(),
            scale.scores.capacity(),
            scale.actions.capacity(),
        ]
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
        assert_eq!(
            memory.total,
            memory.weights
                + memory.observations
                + memory.positions
                + memory.actions
                + memory.scratch
        );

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
    fn hundred_k_memory_within_server_budget() {
        let mut scale =
            LabScale::try_new(config(100_000)).expect("100k fits the default 512 MiB cap");
        let memory = scale.memory();

        assert_eq!(scale.agents(), 100_000);
        assert_eq!(scale.active() + scale.dormant(), 100_000);
        assert_eq!(scale.active(), 7_693);
        assert_eq!(scale.dormant(), 92_307);
        assert_eq!(scale.batch_size(), DEFAULT_BATCH);
        assert_eq!(scale.batches(), 2);
        assert_eq!(memory.cap, DEFAULT_MEMORY_BUDGET);
        assert!(memory.within_caps());
        assert!(memory.total <= DEFAULT_MEMORY_BUDGET);
        assert_eq!(memory.genome_bytes(), memory.weights);
        assert_eq!(
            memory.total,
            memory.weights
                + memory.observations
                + memory.positions
                + memory.actions
                + memory.scratch
        );
        // Every category is the real allocation size, not an estimate.
        assert_eq!(
            memory.weights,
            100_000 * scale.config().arch().params_len() * 4
        );
        assert_eq!(memory.positions, 100_000 * 2 * 4);
        assert_eq!(memory.actions, 100_000 * 2);
        assert_eq!(memory.observations, DEFAULT_BATCH * DEFAULT_SENSORS * 4);
        assert_eq!(memory.scratch, (DEFAULT_HIDDEN + DEFAULT_ACTIONS) * 4);

        let audit = scale.audit();
        assert_eq!(audit.resident, memory);
        assert_eq!(audit.build_peak_bytes, memory.total);
        assert!(audit.pass_peak_bytes >= memory.total);
        assert!(audit.within_caps());
        assert_eq!(audit.headroom_bytes(), DEFAULT_MEMORY_BUDGET - memory.total);

        let report = scale.run();
        assert_eq!(report.agents, 100_000);
        assert_eq!(report.active, 7_693);
        assert_eq!(report.dormant, 92_307);
        assert_eq!(report.batches, 2);
        assert_eq!(report.bytes, memory.total);
        assert!(report.ms.is_finite() && report.ms >= 0.0);
        assert_eq!(scale.audit().pass_peak_bytes, memory.total);
    }

    #[test]
    fn hundred_k_memory_over_cap_is_rejected_before_allocating() {
        // The default 8-16-5 controller needs ~92.7 MB for 100k agents, so a
        // 64 MiB server budget must reject it instead of overcommitting.
        let config = ScaleConfig {
            agents: 100_000,
            memory_budget_bytes: 64 * 1024 * 1024,
            ..ScaleConfig::default()
        };
        let before = crate::test_memory::snapshot();
        crate::test_memory::reset_peak();
        let error = match LabScale::try_new(config.clone()) {
            Ok(_) => panic!("64 MiB must not accept a ~92.7 MB request"),
            Err(error) => error,
        };
        let after = crate::test_memory::snapshot();

        assert_eq!(error.cap_bytes, 64 * 1024 * 1024);
        assert!(error.requested_bytes > error.cap_bytes);
        assert_eq!(
            error.over_by_bytes(),
            error.requested_bytes - error.cap_bytes
        );
        assert!(error.to_string().contains("cap"));
        // Rejection happens from arithmetic alone, before any array is built.
        assert_eq!(after.allocations, before.allocations);
        assert_eq!(after.current, before.current);

        // `new` is the graceful fallback: it shrinks instead of rejecting.
        let scale = LabScale::new(config);
        assert!(scale.agents() < 100_000);
        assert!(scale.memory().within_caps());
        assert!(scale.memory().total <= 64 * 1024 * 1024);
        assert_eq!(scale.agents(), scale.active() + scale.dormant());
    }

    #[test]
    fn hundred_k_memory_is_deterministic() {
        let config = config(100_000);
        let mut left = LabScale::try_new(config.clone()).expect("left");
        let mut right = LabScale::try_new(config).expect("right");
        let left_report = left.run();
        let right_report = right.run();

        assert_eq!(left.checksum(), right.checksum());
        assert_eq!(left.actions(), right.actions());
        assert_eq!(left.positions(), right.positions());
        assert_eq!(left.memory(), right.memory());
        assert_eq!(left.audit(), right.audit());
        assert_eq!(
            (
                left_report.agents,
                left_report.active,
                left_report.dormant,
                left_report.batches,
                left_report.bytes
            ),
            (
                right_report.agents,
                right_report.active,
                right_report.dormant,
                right_report.batches,
                right_report.bytes
            )
        );
    }

    #[test]
    #[ignore = "global allocator counters; run isolated with --ignored"]
    fn memory_buffers_are_reused_without_allocations() {
        let mut scale = LabScale::try_new(config(100_000)).expect("100k fits");
        let resident = resident_pointers(&scale);
        let resident_caps = resident_capacities(&scale);

        let before = crate::test_memory::snapshot();
        crate::test_memory::reset_peak();
        let first = scale.run();
        let after = crate::test_memory::snapshot();

        assert_eq!(
            after.allocations, before.allocations,
            "a steady-state pass must not allocate"
        );
        assert_eq!(after.current, before.current);
        assert_eq!(
            after.peak, before.current,
            "a steady-state pass must not raise the allocation high-water mark"
        );
        assert_eq!(resident_pointers(&scale), resident);
        assert_eq!(resident_capacities(&scale), resident_caps);
        assert_eq!(first.bytes, scale.memory().total);

        let checksum = scale.checksum();
        let second = scale.run();
        assert_eq!(scale.checksum(), checksum);
        assert_eq!(second.batches, first.batches);
        assert_eq!(
            crate::test_memory::snapshot().allocations,
            before.allocations
        );
    }

    #[test]
    #[ignore = "global allocator counters; run isolated with --ignored"]
    fn hundred_k_memory_build_uses_a_handful_of_flat_buffers() {
        let config = config(100_000);
        let before = crate::test_memory::snapshot();
        crate::test_memory::reset_peak();
        let scale = LabScale::try_new(config).expect("100k fits");
        let after = crate::test_memory::snapshot();
        let memory = scale.memory();

        let allocations = after.allocations - before.allocations;
        let peak_delta = after.peak.saturating_sub(before.current);
        assert!(
            allocations <= 16,
            "build made {allocations} allocations; it must use one flat buffer per array, not one per agent"
        );
        assert!(allocations >= 5, "expected the six resident arrays");
        assert_eq!(
            after.current - before.current,
            memory.total,
            "resident allocator bytes must match the reported breakdown"
        );
        assert!(
            peak_delta >= memory.total && peak_delta <= memory.total + 4096,
            "build peak {peak_delta} must be the resident total {} (plus no population-sized temporary)",
            memory.total
        );
        assert_eq!(scale.audit().build_peak_bytes, memory.total);
    }

    #[test]
    fn memory_tiny_budget_never_panics() {
        let mut scale = LabScale::new(ScaleConfig {
            agents: 100_000,
            memory_budget_bytes: 1,
            ..ScaleConfig::default()
        });
        // Scratch cannot be shrunk below its fixed size, so the planner
        // collapses the population to zero instead of over-allocating.
        assert_eq!(scale.agents(), 0);
        assert_eq!(scale.active(), 0);
        assert_eq!(scale.batch_size(), 0);
        let report = scale.run();
        assert_eq!(report.agents, 0);
        assert_eq!(report.batches, 0);
        assert!(report.ms.is_finite());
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

    #[test]
    #[ignore = "100k memory benchmark; run with --ignored --test-threads=1"]
    fn bench_100k_memory() {
        let build_before = crate::test_memory::snapshot();
        crate::test_memory::reset_peak();
        let build_started = Instant::now();
        let mut scale = match LabScale::try_new(config(100_000)) {
            Ok(scale) => scale,
            Err(error) => panic!("100k must fit the 512 MiB budget: {error}"),
        };
        let build_ms = build_started.elapsed().as_secs_f64() * 1000.0;
        let build_after = crate::test_memory::snapshot();
        let memory = scale.memory();
        let audit = scale.audit();

        let run_before = crate::test_memory::snapshot();
        crate::test_memory::reset_peak();
        let report = scale.run();
        let run_after = crate::test_memory::snapshot();

        let build_peak = build_after.peak.saturating_sub(build_before.current);
        let build_allocations = build_after.allocations - build_before.allocations;
        let run_peak = run_after.peak.saturating_sub(run_before.current);
        let run_allocations = run_after.allocations - run_before.allocations;

        println!(
            "[memory-100k] genomes/weights={} observations={} positions={} actions={} scratch={} total={} cap={} headroom={}",
            memory.weights,
            memory.observations,
            memory.positions,
            memory.actions,
            memory.scratch,
            memory.total,
            memory.cap,
            memory.headroom_bytes()
        );
        println!(
            "[memory-100k] build: ms={build_ms:.3} peak={build_peak} allocations={build_allocations} audit_peak={}",
            audit.build_peak_bytes
        );
        println!(
            "[memory-100k] pass: ms={:.3} peak={run_peak} allocations={run_allocations} agents={} active={} dormant={} batches={} gpu_batches={}",
            report.ms,
            report.agents,
            report.active,
            report.dormant,
            report.batches,
            scale.gpu_eligible_batches()
        );

        assert_eq!(report.agents, 100_000);
        assert_eq!(report.active + report.dormant, 100_000);
        assert!(memory.within_caps());
        assert!(memory.total <= DEFAULT_MEMORY_BUDGET);
        assert!(build_peak >= memory.total);
        assert_eq!(build_peak, memory.total);
        assert_eq!(run_peak, 0);
        assert_eq!(run_allocations, 0);
        assert_eq!(build_allocations, 6);
    }
}
