//! Integrated research core: an evolving population on the lab modules.
//!
//! [`LabCore`] wires the pieces built in earlier batches into one runnable
//! experiment:
//!
//! ```text
//! LabWorld  -> sensors -> LabGenome (MLP + traits) -> action
//!    ^                                                 |
//!    +-- food regrowth <-- eat/move/metabolism <-------+
//!                              |
//!                              +-- death (starvation/age)
//!                              +-- reproduction (mutation/crossover)
//! ```
//!
//! Each tick every agent senses its cell (8 values from
//! [`LabWorld::sense`]), runs its genome through the controller and applies the
//! resulting action. Inference is batched: when `use_gpu` is set the
//! population's weights and observations are handed to [`LabGpu`], which routes
//! the batch to the GPU when an adapter exists and the batch is large enough,
//! and otherwise serves the identical computation from its CPU reference. When
//! `use_gpu` is false the core uses a local CPU kernel and never probes a
//! driver.
//!
//! # Rules
//!
//! * **Energy only comes from food.** [`LabWorld::eat`] is the only operation
//!   that removes food, and the eaten amount (times [`EAT_EFFICIENCY`]) is the
//!   only energy gain. Movement and metabolism are pure losses.
//! * **Bounded.** Population is capped at `min(4 * agents, MAX_POPULATION)`,
//!   energy at [`ENERGY_CAP`], world food at the grid capacity, and every
//!   output in a [`Sample`] is finite. There is no rendering and no UI
//!   dependency.
//! * **Deterministic per seed.** Initial state, mate choice, reproduction gate
//!   and child placement all derive from a `StdRng` seeded from `seed`;
//!   genome operators are deterministic and the GPU/CPU kernels are
//!   bit-identical, so the same seed produces the same [`RunReport`] on every
//!   route.
//!
//! # Actions
//!
//! `0..=3` move one step north/south/east/west (distance scales with the
//! heritable `speed` trait), `4` eats at the current cell. The action names
//! match [`crate::lab_metrics::ACTION_LABELS`].

use crate::gpu_evolution::GpuEvolver;
use crate::lab_genome::{LabArch, LabGenome};
use crate::lab_gpu::{LabGpu, LabRoute};
use crate::lab_metrics::{RunReport, Sample, N_ACTIONS};
use crate::lab_world::LabWorld;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::HashSet;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// Sensor width produced by [`LabWorld::sense`] and consumed by the genome.
pub const SENSORS: usize = 8;
/// Hard upper bound on the live population, independent of `agents`.
pub const MAX_POPULATION: usize = 40_000;
/// Energy an agent can store.
pub const ENERGY_CAP: f32 = 3.0;
/// Energy at birth (both founders and offspring).
pub const START_ENERGY: f32 = 1.0;
/// Energy burned per tick just by being alive (before the metabolism gene).
pub const BASE_METABOLISM: f32 = 0.015;
/// Extra metabolism contributed by a maximal `metabolism` gene.
pub const METABOLISM_SPREAD: f32 = 0.015;
/// Extra energy burned by a movement action.
pub const MOVE_COST: f32 = 0.010;
/// Fraction of eaten food converted to energy (the rest is lost).
pub const EAT_EFFICIENCY: f32 = 0.9;
/// Energy needed before an agent can split.
pub const REPRO_THRESHOLD: f32 = 1.5;
/// Energy the parent pays to reproduce (always `>= CHILD_ENERGY`).
pub const REPRO_COST: f32 = 0.8;
/// Energy granted to a child (never more than the parent paid).
pub const CHILD_ENERGY: f32 = 0.5;
/// Lower bound of the per-tick reproduction gate.
pub const REPRO_BASE_GATE: f32 = 0.05;
/// Additional gate probability contributed by a maximal `fertility` gene.
pub const REPRO_GATE_SPREAD: f32 = 0.20;
/// Fraction of a tick's food gap the world regrows each step.
pub const REGROW_DT: f32 = 1.0;
/// Minimal maximum age.
pub const MAX_AGE_MIN: u32 = 400;
/// Spread added to [`MAX_AGE_MIN`].
pub const MAX_AGE_SPREAD: u32 = 200;
/// Founders start at an age drawn from `0..INITIAL_AGE_SPREAD`.
pub const INITIAL_AGE_SPREAD: u32 = 40;
/// Most agents sampled when estimating lineage diversity.
pub const MAX_DIVERSITY_SAMPLES: usize = 4_096;

/// Salt mixed into the caller's seed for the environment.
const WORLD_SALT: u64 = 0x51ee_d0c0_ffee_0001;
/// Salt mixed into the caller's seed for agent placement and RNG.
const AGENT_SALT: u64 = 0xa11c_e5ee_d000_0001;
/// Probability (percent) that an eligible parent crosses over instead of
/// cloning. Derived from a hash, not the RNG, so mate choice is stable.
const CROSSOVER_PERCENT: u64 = 50;

/// Everything that defines one research run.
///
/// All randomness derives from `seed`; two runs with the same config produce
/// identical reports. `agents` is clamped to [`MAX_POPULATION`].
#[derive(Clone, Debug, PartialEq)]
pub struct CoreConfig {
    pub seed: u64,
    pub agents: usize,
    pub ticks: u32,
    pub world_w: usize,
    pub world_h: usize,
    pub food_density: f32,
    pub mutation: f32,
    pub hidden: usize,
    /// Route batched inference through [`LabGpu`] (with automatic CPU fallback)
    /// instead of the local CPU kernel.
    pub use_gpu: bool,
    pub report_every: u32,
}

impl Default for CoreConfig {
    fn default() -> Self {
        Self {
            seed: 7,
            agents: 256,
            ticks: 500,
            world_w: 96,
            world_h: 96,
            food_density: 0.35,
            mutation: 0.08,
            hidden: 16,
            use_gpu: true,
            report_every: 10,
        }
    }
}

/// Result of [`run`]: the samples plus the GPU route that served the run.
#[derive(Clone, Debug, PartialEq)]
pub struct CoreRun {
    pub report: RunReport,
    /// Route of the most recent batched inference (`Cpu` for CPU-only runs).
    pub route: LabRoute,
    /// True when the mind kernel had a live GPU path for this machine.
    pub gpu_available: bool,
}

impl CoreRun {
    /// The sampled report.
    pub fn report(&self) -> &RunReport {
        &self.report
    }
}

/// Upper bound on the number of agents returned by [`LabCore::write_agent_views`].
///
/// The live UI never needs more markers than this, and the cap keeps a single
/// snapshot bounded even for a 40k population.
pub const MAX_AGENT_VIEWS: usize = 4_096;

/// Lightweight, renderer-friendly snapshot of one evolved organism.
///
/// This is a copy of the simulation state (position, energy and the heritable
/// traits), so the UI can draw a frame without borrowing the core.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AgentView {
    pub id: u64,
    /// Founder lineage, used for stable tinting.
    pub lineage: u64,
    /// World cell coordinates.
    pub x: f32,
    pub y: f32,
    pub energy: f32,
    pub speed: f32,
    pub sensor_range: f32,
    pub metabolism: f32,
    pub fertility: f32,
    pub aggression: f32,
    pub curiosity: f32,
}

impl AgentView {
    /// Energy as a `0.0..=1.0` fraction of [`ENERGY_CAP`].
    pub fn energy_fraction(&self) -> f32 {
        if self.energy.is_finite() {
            (self.energy / ENERGY_CAP).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// One evolved organism.
#[derive(Clone, Debug)]
struct Agent {
    genome: LabGenome,
    x: i32,
    y: i32,
    heading: f32,
    energy: f32,
    age: u32,
    max_age: u32,
}

impl Agent {
    #[inline]
    fn sense_radius(&self) -> f32 {
        1.0 + 4.0 * self.genome.traits.sensor_range
    }

    #[inline]
    fn speed(&self) -> f32 {
        // 1..=2 cells per movement action.
        1.0 + self.genome.traits.speed
    }

    #[inline]
    fn metabolism(&self) -> f32 {
        BASE_METABOLISM + METABOLISM_SPREAD * self.genome.traits.metabolism
    }

    fn weight_norm(&self) -> f32 {
        let sum: f32 = self.genome.weights.iter().map(|w| w * w).sum();
        sum.sqrt()
    }
}

/// A full evolving population plus its environment.
pub struct LabCore {
    config: CoreConfig,
    arch: LabArch,
    params: usize,
    world: LabWorld,
    agents: Vec<Agent>,
    rng: StdRng,
    evolver: GpuEvolver,
    gpu: Option<LabGpu>,
    tick: u32,
    last_route: LabRoute,
    gpu_available: bool,
    /// Set whenever the population order or weights changed; forces re-upload.
    weights_dirty: bool,
    /// Number of agent weight blocks currently resident in the GPU batch.
    gpu_uploaded: usize,
    births: u32,
    deaths: u32,
    histogram: [u32; N_ACTIONS],
    // Reused scratch buffers: a tick allocates nothing in the steady state.
    dead: Vec<bool>,
    obs: Vec<f32>,
    flat_weights: Vec<f32>,
}

impl LabCore {
    /// Build a deterministic population in a fresh world.
    ///
    /// `config.agents` is clamped to [`MAX_POPULATION`]; world dimensions are
    /// clamped to at least `4` and at most `lab_world::MAX_DIM`.
    pub fn new(config: CoreConfig) -> Self {
        let mut config = config;
        config.agents = config.agents.min(MAX_POPULATION);
        config.world_w = config.world_w.clamp(4, crate::lab_world::MAX_DIM);
        config.world_h = config.world_h.clamp(4, crate::lab_world::MAX_DIM);
        config.hidden = config.hidden.clamp(1, crate::mind::MAX_DIM);

        let arch = LabArch::new(SENSORS, config.hidden, N_ACTIONS);
        let params = arch.params_len();
        let mut rng = StdRng::seed_from_u64(config.seed ^ AGENT_SALT);
        let world = LabWorld::new(
            config.seed ^ WORLD_SALT,
            config.world_w,
            config.world_h,
            config.food_density,
        );

        let mut agents = Vec::with_capacity(config.agents);
        for index in 0..config.agents {
            let founder = mix64(
                config
                    .seed
                    .wrapping_add((index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
            )
            .max(1);
            agents.push(Agent {
                genome: LabGenome::random(founder, arch),
                x: rng.gen_range(0..config.world_w) as i32,
                y: rng.gen_range(0..config.world_h) as i32,
                heading: rng.gen_range(0.0..TAU),
                energy: START_ENERGY,
                age: rng.gen_range(0..INITIAL_AGE_SPREAD),
                max_age: MAX_AGE_MIN + rng.gen_range(0..MAX_AGE_SPREAD),
            });
        }

        let mut evolver = GpuEvolver::new();
        let gpu = if config.use_gpu {
            let mut bridge =
                LabGpu::with_arch(SENSORS, arch.hidden, N_ACTIONS, max_population_for(&config));
            bridge.set_world(config.world_w as f32, config.world_h as f32);
            let _ = bridge.enable();
            let _ = evolver.enable();
            Some(bridge)
        } else {
            None
        };

        Self {
            config,
            arch,
            params,
            world,
            agents,
            rng,
            evolver,
            gpu,
            tick: 0,
            last_route: LabRoute::Cpu,
            gpu_available: false,
            weights_dirty: true,
            gpu_uploaded: 0,
            births: 0,
            deaths: 0,
            histogram: [0; N_ACTIONS],
            dead: Vec::new(),
            obs: Vec::new(),
            flat_weights: Vec::new(),
        }
    }

    pub fn config(&self) -> &CoreConfig {
        &self.config
    }

    pub fn tick(&self) -> u32 {
        self.tick
    }

    pub fn population(&self) -> usize {
        self.agents.len()
    }

    /// Configured population ceiling, `min(4 * agents, MAX_POPULATION)`.
    pub fn max_population(&self) -> usize {
        max_population_for(&self.config)
    }

    /// Read-only access to the environment (food, hazards, capacity).
    pub fn world(&self) -> &LabWorld {
        &self.world
    }

    /// Writes a bounded, deterministically sampled snapshot of the population
    /// into `out` and returns how many views were written.
    ///
    /// At most `limit.min(MAX_AGENT_VIEWS)` agents are copied. When the
    /// population is larger than the cap, every `population / cap`-th agent is
    /// sampled, so the sample spans the whole world instead of only the
    /// founders. Iteration order is stable, so the same core state always
    /// produces the same views.
    pub fn write_agent_views(&self, out: &mut Vec<AgentView>, limit: usize) -> usize {
        out.clear();
        let cap = limit.min(MAX_AGENT_VIEWS).min(self.agents.len());
        if cap == 0 {
            return 0;
        }
        let stride = (self.agents.len() / cap).max(1);
        out.reserve(cap);
        for agent in self.agents.iter().step_by(stride).take(cap) {
            let traits = &agent.genome.traits;
            out.push(AgentView {
                id: agent.genome.id,
                lineage: agent.genome.lineage,
                x: agent.x as f32,
                y: agent.y as f32,
                energy: agent.energy,
                speed: traits.speed,
                sensor_range: traits.sensor_range,
                metabolism: traits.metabolism,
                fertility: traits.fertility,
                aggression: traits.aggression,
                curiosity: traits.curiosity,
            });
        }
        out.len()
    }

    /// Convenience allocation wrapper around [`Self::write_agent_views`].
    pub fn agent_views(&self, limit: usize) -> Vec<AgentView> {
        let mut views = Vec::new();
        self.write_agent_views(&mut views, limit);
        views
    }

    /// Express the highest-energy live organism as a portable mind artifact.
    ///
    /// Ties break towards the lower genome id, so repeated calls on an
    /// unchanged population return the same artifact. Returns `None` when the
    /// population is extinct or the selected genome cannot be expressed.
    pub fn best_mind(&self) -> Option<crate::mind::MindArtifact> {
        self.agents
            .iter()
            .max_by(|a, b| {
                a.energy
                    .total_cmp(&b.energy)
                    .then_with(|| b.genome.id.cmp(&a.genome.id))
            })
            .and_then(|agent| agent.genome.to_mind().ok())
    }

    /// Route used by the most recent batched inference.
    pub fn route(&self) -> LabRoute {
        self.last_route
    }

    /// True when the batched mind kernel has a live GPU path.
    pub fn gpu_available(&self) -> bool {
        self.gpu_available
    }

    /// Advance the simulation by one tick:
    /// regrow food -> infer actions -> move/eat -> metabolism -> death ->
    /// reproduction.
    pub fn step(&mut self) {
        self.tick = self.tick.saturating_add(1);
        self.world.tick(REGROW_DT);

        let n = self.agents.len();
        if n == 0 {
            return;
        }

        let actions = self.infer_actions();

        // Phase A: move and pay the cost of living. Eating is deferred so the
        // helper can borrow the world mutably without fighting the loop.
        {
            let world = &self.world;
            for (i, action) in actions.iter().enumerate().take(n) {
                let action = (*action as usize).min(N_ACTIONS - 1);
                self.histogram[action] += 1;
                let agent = &mut self.agents[i];
                let mut energy = agent.energy - agent.metabolism();
                match action {
                    0 => {
                        agent.heading = -FRAC_PI_2;
                        energy -= MOVE_COST;
                        let (nx, ny) =
                            world.step_agent_move(agent.x, agent.y, agent.heading, agent.speed());
                        agent.x = nx;
                        agent.y = ny;
                    }
                    1 => {
                        agent.heading = FRAC_PI_2;
                        energy -= MOVE_COST;
                        let (nx, ny) =
                            world.step_agent_move(agent.x, agent.y, agent.heading, agent.speed());
                        agent.x = nx;
                        agent.y = ny;
                    }
                    2 => {
                        agent.heading = 0.0;
                        energy -= MOVE_COST;
                        let (nx, ny) =
                            world.step_agent_move(agent.x, agent.y, agent.heading, agent.speed());
                        agent.x = nx;
                        agent.y = ny;
                    }
                    3 => {
                        agent.heading = PI;
                        energy -= MOVE_COST;
                        let (nx, ny) =
                            world.step_agent_move(agent.x, agent.y, agent.heading, agent.speed());
                        agent.x = nx;
                        agent.y = ny;
                    }
                    _ => {}
                }
                agent.energy = if energy.is_finite() {
                    energy.min(ENERGY_CAP)
                } else {
                    0.0
                };
                agent.age = agent.age.saturating_add(1);
            }
        }

        // Phase B: eat. `LabWorld::eat` is the only food sink; the returned
        // amount is the only energy source.
        for (i, action) in actions.iter().enumerate().take(n) {
            if *action as usize == N_ACTIONS - 1 {
                self.eat_here(i);
            }
        }

        // Phase C: death.
        let mut deaths = 0usize;
        self.dead.clear();
        self.dead.resize(n, false);
        for i in 0..n {
            let agent = &self.agents[i];
            let died = !agent.energy.is_finite()
                || agent.energy <= 0.0
                || agent.age >= agent.max_age;
            if died {
                self.dead[i] = true;
                deaths += 1;
            }
        }
        self.deaths = self.deaths.saturating_add(deaths as u32);

        // Phase D: reproduction from survivors that are well fed.
        self.reproduce(n, n.saturating_sub(deaths));

        // Remove the dead. Newborns sit beyond `dead.len()` and are kept.
        if deaths > 0 {
            let dead = std::mem::take(&mut self.dead);
            let mut index = 0usize;
            self.agents.retain(|_| {
                let keep = !dead.get(index).copied().unwrap_or(true);
                index += 1;
                keep
            });
            self.dead = dead;
            self.weights_dirty = true;
            self.gpu_uploaded = self.gpu_uploaded.min(self.agents.len());
        }
    }

    /// Metrics for the window ending now. Resets the window counters.
    pub fn sample(&mut self) -> Sample {
        let pop = self.agents.len();
        let inv = if pop > 0 { 1.0 / pop as f32 } else { 0.0 };
        let mut energy = 0.0f64;
        let mut age = 0u64;
        let mut norm = 0.0f64;
        for agent in &self.agents {
            energy += agent.energy.max(0.0) as f64;
            age += u64::from(agent.age);
            norm += agent.weight_norm() as f64;
        }
        Sample {
            tick: self.tick,
            population: pop as u32,
            mean_energy: (energy * inv as f64) as f32,
            food: self.world.total_food() as f32,
            births: std::mem::take(&mut self.births),
            deaths: std::mem::take(&mut self.deaths),
            mean_age: age as f32 * inv,
            action_histogram: std::mem::take(&mut self.histogram),
            mean_weight_norm: (norm * inv as f64) as f32,
            diversity: self.diversity(),
            extinct: pop == 0,
        }
    }

    /// Eat at agent `i`'s cell and return the food actually removed. The only
    /// path by which energy can increase.
    fn eat_here(&mut self, i: usize) -> f32 {
        let (x, y) = (self.agents[i].x, self.agents[i].y);
        let eaten = self.world.eat(x, y);
        if eaten > 0.0 {
            let agent = &mut self.agents[i];
            let gained = eaten * EAT_EFFICIENCY;
            agent.energy = (agent.energy + gained).min(ENERGY_CAP);
        }
        eaten
    }

    /// Batched action selection for the whole population.
    fn infer_actions(&mut self) -> Vec<u16> {
        let n = self.agents.len();
        self.obs.clear();
        self.obs.reserve(n * SENSORS);
        for agent in &self.agents {
            let sensors = self
                .world
                .sense(agent.x, agent.y, agent.heading, agent.sense_radius());
            self.obs.extend_from_slice(&sensors);
        }
        if n == 0 {
            self.last_route = LabRoute::Cpu;
            return Vec::new();
        }

        if self.gpu.is_some() && (self.weights_dirty || self.gpu_uploaded != n) {
            self.flat_weights.clear();
            self.flat_weights.reserve(n * self.params);
            for agent in &self.agents {
                self.flat_weights.extend_from_slice(&agent.genome.weights);
            }
            let flat = std::mem::take(&mut self.flat_weights);
            let uploaded = match self.gpu.as_mut() {
                Some(gpu) => gpu.upload_genomes(&flat),
                None => 0,
            };
            self.flat_weights = flat;
            if uploaded >= n {
                self.weights_dirty = false;
                self.gpu_uploaded = n;
            } else {
                self.gpu_uploaded = 0;
            }
        }

        if self.gpu_uploaded >= n {
            let obs = std::mem::take(&mut self.obs);
            let (actions, route, available) = match self.gpu.as_mut() {
                Some(gpu) => {
                    let actions = gpu.infer_genomes(&obs, n);
                    (actions, gpu.last_mind_route(), gpu.mind_available())
                }
                None => (Vec::new(), LabRoute::Cpu, false),
            };
            self.obs = obs;
            self.last_route = route;
            self.gpu_available = available;
            if actions.len() >= n {
                return actions;
            }
        }

        // CPU reference (also the fallback when a GPU batch was truncated).
        self.last_route = LabRoute::Cpu;
        self.infer_cpu(n)
    }

    /// Portable CPU forward pass for the whole population.
    fn infer_cpu(&self, n: usize) -> Vec<u16> {
        let mut hidden = vec![0.0f32; self.arch.hidden];
        let mut scores = vec![0.0f32; N_ACTIONS];
        let mut actions = Vec::with_capacity(n);
        for i in 0..n {
            let sensors = &self.obs[i * SENSORS..(i + 1) * SENSORS];
            actions.push(forward_into(
                &self.agents[i].genome.weights,
                SENSORS,
                self.arch.hidden,
                N_ACTIONS,
                sensors,
                &mut hidden,
                &mut scores,
            ));
        }
        actions
    }

    /// Deterministic mate search over a bounded number of probes.
    fn pick_mate(&self, i: usize, n: usize) -> Option<usize> {
        if n < 2 {
            return None;
        }
        let key = mix64(self.agents[i].genome.id ^ (self.tick as u64).rotate_left(29));
        if key % 100 >= CROSSOVER_PERCENT {
            return None;
        }
        for attempt in 0..4u32 {
            let offset = ((key >> (attempt * 9)) % (n as u64 - 1)) as usize;
            let j = (i + 1 + offset) % n;
            if j != i
                && !self.dead.get(j).copied().unwrap_or(false)
                && self.agents[j].energy >= REPRO_THRESHOLD * 0.5
            {
                return Some(j);
            }
        }
        None
    }

    /// Reproduction for survivors among the first `n` agents.
    fn reproduce(&mut self, n: usize, alive: usize) {
        let max_pop = self.max_population();
        let mut child_genomes: Vec<LabGenome> = Vec::new();
        let mut child_positions: Vec<(i32, i32)> = Vec::new();

        for i in 0..n {
            if self.dead.get(i).copied().unwrap_or(true) {
                continue;
            }
            if self.agents[i].energy < REPRO_THRESHOLD {
                continue;
            }
            if alive + child_genomes.len() >= max_pop {
                break;
            }
            let gate = (REPRO_BASE_GATE + REPRO_GATE_SPREAD * self.agents[i].genome.traits.fertility)
                .clamp(0.0, 1.0);
            if self.rng.gen::<f32>() >= gate {
                continue;
            }

            let seed = mix64(
                self.config.seed
                    ^ self.agents[i].genome.id
                    ^ (self.tick as u64).rotate_left(23),
            );
            let genome = match self.pick_mate(i, n) {
                Some(j) => LabGenome::crossover(
                    &self.agents[i].genome,
                    &self.agents[j].genome,
                    &mut self.evolver,
                    seed,
                ),
                None => self.agents[i].genome.clone(),
            };

            self.agents[i].energy = (self.agents[i].energy - REPRO_COST).max(0.0);
            let (x, y) = self.child_position(i);
            child_genomes.push(genome);
            child_positions.push((x, y));
        }

        if child_genomes.is_empty() {
            return;
        }

        // One batched mutation dispatch for the whole offspring cohort.
        LabGenome::mutate_all(
            &mut child_genomes,
            &mut self.evolver,
            self.config.mutation,
            mix64(self.config.seed ^ (self.tick as u64)),
        );

        self.births = self.births.saturating_add(child_genomes.len() as u32);
        for (genome, (x, y)) in child_genomes.into_iter().zip(child_positions) {
            self.agents.push(Agent {
                genome,
                x,
                y,
                heading: self.rng.gen_range(0.0..TAU),
                energy: CHILD_ENERGY,
                age: 0,
                max_age: MAX_AGE_MIN + self.rng.gen_range(0..MAX_AGE_SPREAD),
            });
        }
        self.weights_dirty = true;
    }

    /// Place a child in a cell adjacent to its parent, wrapping toroidally.
    fn child_position(&mut self, parent: usize) -> (i32, i32) {
        let (x, y) = (self.agents[parent].x, self.agents[parent].y);
        let (w, h) = (self.world.width() as i32, self.world.height() as i32);
        match self.rng.gen_range(0..4u8) {
            0 => (x, (y - 1).rem_euclid(h)),
            1 => (x, (y + 1).rem_euclid(h)),
            2 => ((x + 1).rem_euclid(w), y),
            _ => ((x - 1).rem_euclid(w), y),
        }
    }

    /// Fraction of sampled agents belonging to distinct founder lineages.
    fn diversity(&self) -> f32 {
        let pop = self.agents.len();
        if pop == 0 {
            return 0.0;
        }
        let stride = (pop / MAX_DIVERSITY_SAMPLES).max(1);
        let mut lineages: HashSet<u64> = HashSet::with_capacity(pop / stride + 1);
        let mut sampled = 0usize;
        for agent in self.agents.iter().step_by(stride) {
            lineages.insert(agent.genome.lineage);
            sampled += 1;
        }
        if sampled == 0 {
            0.0
        } else {
            lineages.len() as f32 / sampled as f32
        }
    }
}

/// Run `config` to completion, sampling every `report_every` ticks.
pub fn run(config: CoreConfig) -> CoreRun {
    let every = config.report_every.max(1);
    let total = config.ticks;
    let mut core = LabCore::new(config.clone());

    let capacity = (total / every) as usize + 2;
    let mut samples = Vec::with_capacity(capacity);
    samples.push(core.sample());
    for _ in 0..total {
        core.step();
        if core.tick() % every == 0 || core.tick() == total {
            samples.push(core.sample());
        }
    }

    CoreRun {
        report: RunReport::new("lab_core", config.seed, samples),
        route: core.route(),
        gpu_available: core.gpu_available(),
    }
}

/// Population ceiling implied by a config.
fn max_population_for(config: &CoreConfig) -> usize {
    config
        .agents
        .max(1)
        .saturating_mul(4)
        .clamp(8, MAX_POPULATION)
}

/// `hidden(input) -> output` tanh MLP into caller-owned scratch buffers.
///
/// The layout and summation order match [`crate::mind::MindRuntime::observe`]
/// and [`crate::gpu_mind`]'s CPU reference exactly, so the local kernel and the
/// GPU bridge agree on every action.
fn forward_into(
    weights: &[f32],
    input: usize,
    hidden: usize,
    output: usize,
    sensors: &[f32],
    hidden_buf: &mut [f32],
    scores: &mut [f32],
) -> u16 {
    let w1_len = hidden * input;
    let b1_off = w1_len;
    let w2_off = b1_off + hidden;
    let b2_off = w2_off + output * hidden;
    if weights.len() < b2_off + output {
        return 0;
    }

    for h in 0..hidden {
        let row = &weights[h * input..h * input + input];
        let mut sum = weights[b1_off + h];
        for (w, x) in row.iter().zip(sensors.iter()) {
            sum += w * sanitize(*x);
        }
        hidden_buf[h] = sum.tanh();
    }

    let mut best = 0usize;
    for o in 0..output {
        let row = &weights[w2_off + o * hidden..w2_off + (o + 1) * hidden];
        let mut sum = weights[b2_off + o];
        for (w, h) in row.iter().zip(hidden_buf.iter()) {
            sum += w * h;
        }
        scores[o] = sum;
        if o > 0 && sum > scores[best] {
            best = o;
        }
    }
    best as u16
}

#[inline]
fn sanitize(x: f32) -> f32 {
    if x.is_finite() {
        x.clamp(-crate::mind::INPUT_CLAMP, crate::mind::INPUT_CLAMP)
    } else {
        0.0
    }
}

#[inline]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn small(seed: u64) -> CoreConfig {
        CoreConfig {
            seed,
            agents: 32,
            ticks: 60,
            world_w: 24,
            world_h: 24,
            food_density: 0.45,
            mutation: 0.12,
            hidden: 6,
            use_gpu: false,
            report_every: 10,
        }
    }

    #[test]
    fn same_seed_produces_identical_reports() {
        let config = small(11);
        let first = run(config.clone());
        let second = run(config.clone());
        assert_eq!(
            first.report, second.report,
            "same seed must replay the same run"
        );
        assert_eq!(first.route, LabRoute::Cpu, "use_gpu=false stays on the CPU");
        assert!(!first.gpu_available);

        let mut other = config;
        other.seed = 12;
        let different = run(other);
        assert_ne!(
            first.report.samples, different.report.samples,
            "a different seed must produce a different trajectory"
        );
        assert_eq!(first.report.samples.len(), different.report.samples.len());
    }

    #[test]
    fn population_food_and_metrics_stay_finite_and_bounded() {
        let mut core = LabCore::new(small(99));
        let capacity = core.world().total_capacity() as f32;
        let ceiling = core.max_population();
        let mut saw_life = false;

        for _ in 0..400 {
            core.step();
            let sample = core.sample();
            assert!(
                sample.population as usize <= ceiling,
                "population {} exceeded the ceiling {ceiling}",
                sample.population
            );
            assert!(sample.food.is_finite() && sample.food >= 0.0);
            assert!(
                sample.food <= capacity + 1e-2,
                "food {} exceeded world capacity {capacity}",
                sample.food
            );
            assert!(sample.mean_energy.is_finite() && sample.mean_energy >= 0.0);
            assert!(sample.mean_energy <= ENERGY_CAP + 1e-5);
            assert!(sample.mean_age.is_finite() && sample.mean_age >= 0.0);
            assert!(sample.mean_weight_norm.is_finite() && sample.mean_weight_norm >= 0.0);
            assert!((0.0..=1.0).contains(&sample.diversity));
            saw_life |= sample.population > 0;
        }
        assert!(saw_life, "the population should survive on a fed world");
        assert_eq!(core.population(), core.agents.len());
    }

    #[test]
    fn eating_is_the_only_energy_source() {
        let mut core = LabCore::new(CoreConfig {
            seed: 3,
            agents: 1,
            ticks: 0,
            world_w: 16,
            world_h: 16,
            food_density: 1.0,
            mutation: 0.0,
            hidden: 4,
            use_gpu: false,
            report_every: 1,
        });

        let mut target = None;
        'scan: for y in 0..16 {
            for x in 0..16 {
                if core.world.food_at(x, y) > 0.05 {
                    target = Some((x, y));
                    break 'scan;
                }
            }
        }
        let (x, y) = target.expect("density 1.0 leaves at least one fed cell");
        core.agents[0].x = x;
        core.agents[0].y = y;
        core.agents[0].energy = START_ENERGY;

        let food_before = core.world.food_at(x, y);
        let energy_before = core.agents[0].energy;
        let eaten = core.eat_here(0);

        assert!(eaten > 0.0 && eaten <= crate::lab_world::BITE + 1e-6);
        let food_after = core.world.food_at(x, y);
        assert!(
            (food_before - food_after - eaten).abs() < 1e-6,
            "food removed ({}) must equal the amount eaten ({eaten})",
            food_before - food_after
        );
        let gained = core.agents[0].energy - energy_before;
        assert!(
            (gained - eaten * EAT_EFFICIENCY).abs() < 1e-6,
            "energy gain {gained} must be eaten * efficiency"
        );
        assert!(core.agents[0].energy <= ENERGY_CAP);

        // An empty cell transfers nothing.
        core.world.eat(x, y);
        core.world.eat(x, y);
        core.world.eat(x, y);
        core.world.eat(x, y);
        let before = core.agents[0].energy;
        let again = core.eat_here(0);
        assert_eq!(again, 0.0);
        assert_eq!(core.agents[0].energy, before);
    }

    #[test]
    fn starvation_can_extinct_the_population() {
        let config = CoreConfig {
            seed: 9,
            agents: 128,
            ticks: 0,
            world_w: 8,
            world_h: 8,
            food_density: 0.0,
            mutation: 0.1,
            hidden: 4,
            use_gpu: false,
            report_every: 25,
        };
        let mut core = LabCore::new(config);
        let first = core.sample();
        assert!(first.population > 0);

        // Deterministic barren world: every cell is water/barren, so food can
        // never regrow. This is the pure starvation condition, independent of
        // how much food the generated terrain would otherwise hold.
        let barren = (0..10_000u64)
            .map(|seed| LabWorld::new(seed, 1, 1, 0.0))
            .find(|world| world.total_capacity() == 0.0)
            .expect("a 1x1 world with no fertile cell exists");
        core.world = barren;

        for _ in 0..200 {
            core.step();
        }
        let last = core.sample();
        assert!(
            last.is_extinct(),
            "a food-starved world must extinguish the population: {last:?}"
        );
    }

    #[test]
    fn gpu_route_is_reported_when_available() {
        let config = CoreConfig {
            seed: 5,
            agents: 800,
            ticks: 4,
            world_w: 64,
            world_h: 64,
            food_density: 0.45,
            mutation: 0.08,
            hidden: 8,
            use_gpu: true,
            report_every: 1,
        };
        // 800 agents clears the default 512-element GPU threshold, so a live
        // adapter must be reported as the route.
        let mut core = LabCore::new(config);
        core.step();
        assert!(core.population() >= 512, "batch must stay GPU-eligible");
        if core.gpu_available() {
            assert_eq!(
                core.route(),
                LabRoute::Gpu,
                "an available GPU must be reported as the route"
            );
        } else {
            assert_eq!(
                core.route(),
                LabRoute::Cpu,
                "without an adapter the CPU fallback is reported"
            );
            eprintln!("[lab_core] no GPU adapter; CPU fallback reported gracefully");
        }
        let sample = core.sample();
        assert!(sample.mean_energy.is_finite() && sample.food.is_finite());
        assert_eq!(sample.population as usize, core.population());
    }

    #[test]
    #[ignore = "smoke: 2000 agents x 2000 ticks"]
    fn lab_core_smoke_2k() {
        let config = CoreConfig {
            seed: 42,
            agents: 2_000,
            ticks: 2_000,
            world_w: 96,
            world_h: 96,
            food_density: 0.35,
            mutation: 0.08,
            hidden: 16,
            use_gpu: true,
            report_every: 100,
        };
        let started = std::time::Instant::now();
        let outcome = run(config);
        let last = outcome.report.last().expect("final sample");
        println!(
            "lab_core smoke: {:?} route={} gpu_available={} samples={}",
            started.elapsed(),
            outcome.route,
            outcome.gpu_available,
            outcome.report.samples.len()
        );
        println!("lab_core last sample: {last:?}");
        assert!(last.population as usize <= MAX_POPULATION);
        assert!(last.mean_energy.is_finite() && last.food.is_finite());
    }
}
