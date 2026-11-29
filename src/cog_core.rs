//! Cognitive population loop: language, culture and tools in one world.
//!
//! A standalone, headless research loop that joins four lab primitives:
//!
//! * [`lab_genome`] supplies evolvable minds and heritable behavioural genes.
//! * [`lab_world`] supplies a toroidal food/hazard grid and eight sensors.
//! * [`lab_signaling`] supplies referential sender/receiver codes.
//! * [`lab_culture`] supplies teaching fidelity, imitation and a skill ratchet.
//! * [`lab_tools`] supplies tools, task success chances and wear.
//!
//! Every tick an agent senses the world, infers one of four actions through a
//! batched [`lab_gpu`] mind, moves and eats, talks with a stable partner about
//! nearby food or danger, learns the partner's code, teaches a cultural trait,
//! attempts a tool task, and may reproduce. Everything is driven by local
//! deterministic RNG streams, so a seed reproduces the run exactly.
//!
//! The loop is intentionally standalone: it does not touch the renderer, the
//! UI, or [`crate::lab_core`].

use crate::gpu_evolution::GpuEvolver;
use crate::lab_culture::{self, Agent as CultureAgent};
use crate::lab_genome::{LabArch, LabGenome};
use crate::lab_gpu::{LabGpu, LAB_ACTIONS, LAB_HIDDEN, LAB_SENSORS};
use crate::lab_signaling::{self, Category, Referent, Rng as SignalRng, SignalingAgent};
use crate::lab_tools::{LabRng, Task, Tool, ToolAgent, ToolKind, BASE_WEAR, MAX_TOOLS_PER_AGENT};
use crate::lab_world::LabWorld;

// ---------------------------------------------------------------------------
// Bounds
// ---------------------------------------------------------------------------

/// Hard cap on the live population. Also sizes the batched mind.
pub const MAX_POP: usize = 64;
/// Cultural trait slots: recipe, tool and word.
pub const N_CULTURE: usize = 3;
/// Index of the tool-making trait inside the culture vector.
pub const CULTURE_TOOL: usize = 1;

/// Hard cap on one agent's energy.
pub const ENERGY_MAX: f32 = 160.0;
/// Agents eat only below this fraction of [`ENERGY_MAX`].
pub const SATIETY: f32 = 0.82;
/// Energy stored per unit of grid food.
pub const FOOD_ENERGY: f32 = 12.0;
/// Reproduction threshold and costs.
pub const REPRO_ENERGY: f32 = 126.0;
pub const REPRO_COST: f32 = 45.0;
pub const CHILD_ENERGY: f32 = 42.0;
/// Oldest age an agent can reach before dying.
pub const MAX_AGE: u32 = 900;
/// Largest tick count accepted by [`CogConfig::bounded`].
pub const MAX_TICKS: u32 = 20_000;
/// Ticks per metric window.
pub const METRIC_WINDOW: u32 = 100;

/// Toroidal distance below which two agents can talk.
pub const SIGNAL_RADIUS: f32 = 16.0;
/// Toroidal distance below which an agent can teach another.
pub const TEACH_RADIUS: f32 = 8.0;
/// Receiver learning rate for each heard utterance.
const RECEIVER_LR: f32 = 0.25;
/// Sender reinforcement rate after successful communication.
const SENDER_LR: f32 = 0.04;
/// Random exploration in production.
const SIGNAL_EXPLORATION: f32 = 0.03;

/// Ticks between population-level innovations.
const INNOVATION_PERIOD: u32 = 4;
/// Mutation rate applied to a newborn genome.
const GENOME_MUTATION: f32 = 0.035;
/// Energy spent making a replacement tool.
const CRAFT_COST: f32 = 15.0;
/// Energy gained by a successful task.
const TASK_REWARD: f32 = 0.25;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for one cognitive population run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CogConfig {
    /// Seed for every RNG stream.
    pub seed: u64,
    /// Initial population (clamped to `1..=MAX_POP`).
    pub agents: usize,
    /// Number of ticks to run.
    pub ticks: u32,
    /// Grid width in cells.
    pub width: usize,
    /// Grid height in cells.
    pub height: usize,
    /// Initial food density in `0..=1`.
    pub food_density: f32,
    /// Whether agents teach cultural traits to nearby neighbours.
    pub teaching: bool,
}

impl Default for CogConfig {
    fn default() -> Self {
        Self {
            seed: 0x0c06_2026_1a2b_3c4d,
            agents: 32,
            ticks: 400,
            width: 48,
            height: 48,
            food_density: 0.6,
            teaching: true,
        }
    }
}

impl CogConfig {
    /// Clamp every field into a runnable, bounded range.
    pub fn bounded(self) -> Self {
        Self {
            seed: self.seed,
            agents: self.agents.clamp(1, MAX_POP),
            ticks: self.ticks.min(MAX_TICKS),
            width: self.width.clamp(8, 256),
            height: self.height.clamp(8, 256),
            food_density: if self.food_density.is_finite() {
                self.food_density.clamp(0.0, 1.0)
            } else {
                0.0
            },
            teaching: self.teaching,
        }
    }
}

// ---------------------------------------------------------------------------
// Agents
// ---------------------------------------------------------------------------

/// One member of the cognitive population.
#[derive(Clone, Debug)]
pub struct CogAgent {
    /// Stable identity (also used by the culture relationship hash).
    pub id: u64,
    /// Evolvable mind plus heritable traits.
    pub genome: LabGenome,
    /// Position on the toroidal grid.
    pub x: i32,
    /// Position on the toroidal grid.
    pub y: i32,
    /// Facing direction in radians.
    pub heading: f32,
    /// Energy in `0..=ENERGY_MAX`.
    pub energy: f32,
    /// Ticks lived.
    pub age: u32,
    /// Referential sender and receiver tables (inherited vertically).
    pub signal: SignalingAgent,
    /// Learned cultural knowledge, one slot per [`N_CULTURE`] trait.
    pub culture: CultureAgent,
    /// Carried tools and task competence.
    pub tools: ToolAgent,
    /// Action selected by the mind this tick.
    pub last_action: usize,
    /// Food location heard last tick, if any.
    pub heard_food: Option<(i32, i32)>,
    /// Danger location heard last tick, if any.
    pub heard_danger: Option<(i32, i32)>,
    /// Talking partner, persisted while both are alive and close.
    pub partner: Option<u64>,
    /// Total food eaten over the lifetime.
    pub food_eaten: f32,
}

impl CogAgent {
    /// Mean cultural level held by this agent.
    pub fn mean_culture(&self) -> f32 {
        if self.culture.knowledge.is_empty() {
            return 0.0;
        }
        self.culture.knowledge.iter().sum::<f32>() / self.culture.knowledge.len() as f32
    }

    /// Best tool power currently carried, in `0..=1`.
    pub fn best_tool_power(&self) -> f32 {
        self.tools
            .tools
            .iter()
            .filter(|tool| tool.is_usable())
            .map(|tool| tool.effective_power())
            .fold(0.0f32, f32::max)
    }
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

/// One metric window (see [`METRIC_WINDOW`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CogSample {
    /// Tick at the end of the window.
    pub tick: u32,
    /// Plug-in `I(referent category; decoded category)` in bits.
    pub mi_bits: f32,
    /// MI divided by `H(referent category)`, in `0..=1`.
    pub mi_normalized: f32,
    /// Fraction of heard signals decoded to the signaller's category.
    pub accuracy: f32,
    /// Communication events in the window.
    pub signal_events: u32,
    /// Best cultural level anywhere in the population.
    pub best_culture: f32,
    /// Mean cultural level over agents and trait slots.
    pub mean_culture: f32,
    /// Cumulative success rate of every tool task.
    pub tool_success: f32,
    /// Live population at the window boundary.
    pub population: usize,
    /// Mean energy at the window boundary.
    pub mean_energy: f32,
}

/// End-of-run summary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CogMetrics {
    /// Tick at the measurement.
    pub tick: u32,
    /// Recent-window mutual information in bits.
    pub mi_bits: f32,
    /// Recent-window normalised mutual information.
    pub mi_normalized: f32,
    /// Recent-window decoding accuracy.
    pub accuracy: f32,
    /// Recent-window signal count.
    pub signal_events: u32,
    /// Best cultural level in the population.
    pub best_culture: f32,
    /// Mean cultural level over agents and traits.
    pub mean_culture: f32,
    /// Fraction of task attempts that carried a matching usable tool.
    pub tool_use_rate: f32,
    /// Overall task success rate.
    pub tool_success: f32,
    /// Task success rate when a tool was used.
    pub success_with_tools: f32,
    /// Task success rate with bare hands.
    pub success_without_tools: f32,
    /// Live population.
    pub population: usize,
    /// Mean energy.
    pub mean_energy: f32,
    /// Highest energy observed in the final population.
    pub max_energy: f32,
}

/// Full deterministic report of a run.
#[derive(Clone, Debug, PartialEq)]
pub struct CogReport {
    /// Sanitised configuration that was run.
    pub config: CogConfig,
    /// Ticks completed.
    pub ticks: u32,
    /// Live population at the end.
    pub population: usize,
    /// Births over the run.
    pub births: u64,
    /// Deaths over the run.
    pub deaths: u64,
    /// Successful teaching transfers.
    pub teaching_events: u64,
    /// Population-level innovations.
    pub innovations: u64,
    /// Communication events.
    pub signal_events: u64,
    /// Task attempts.
    pub tasks_total: u64,
    /// Task attempts that used a matching tool.
    pub tasks_with_tool: u64,
    /// Task attempts with bare hands.
    pub tasks_without_tool: u64,
    /// Successful tool uses.
    pub successes_with_tool: u64,
    /// Successful bare-handed attempts.
    pub successes_without_tool: u64,
    /// Per-window history.
    pub history: Vec<CogSample>,
    /// Summary from the most recent informative window.
    pub final_metrics: CogMetrics,
    /// Stable digest of the final population state.
    pub checksum: u64,
}

// ---------------------------------------------------------------------------
// Simulation
// ---------------------------------------------------------------------------

/// The standalone cognitive population.
pub struct CognitiveSim {
    config: CogConfig,
    world: LabWorld,
    agents: Vec<CogAgent>,
    gpu: LabGpu,
    evolver: GpuEvolver,
    rng: LabRng,
    sig_rng: SignalRng,
    tick: u32,
    next_id: u64,
    births: u64,
    deaths: u64,
    teaching_events: u64,
    innovations: u64,
    signal_events: u64,
    window_counts: [[u32; 3]; 2],
    window_signal_events: u32,
    tasks_total: u64,
    tasks_with_tool: u64,
    tasks_without_tool: u64,
    successes_with_tool: u64,
    successes_without_tool: u64,
    history: Vec<CogSample>,
}

impl CognitiveSim {
    /// Build a bounded simulation and its founder population.
    pub fn new(config: CogConfig) -> Self {
        let config = config.bounded();
        let world = LabWorld::new(
            config.seed,
            config.width,
            config.height,
            config.food_density,
        );
        let mut rng = LabRng::new(config.seed ^ 0x51a7_1e55_0000_0001);
        let mut sig_rng = SignalRng::new(config.seed ^ 0x51a7_1e55_0000_0002);
        let arch = LabArch::new(LAB_SENSORS, LAB_HIDDEN, LAB_ACTIONS);
        let mut agents = Vec::with_capacity(config.agents);
        let mut next_id = config.seed.rotate_left(17) | 1;

        for index in 0..config.agents {
            let founder_seed = config
                .seed
                .wrapping_add((index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let genome = LabGenome::random(founder_seed, arch);
            let (x, y) = spawn_cell(&world, &mut rng);
            let skill = 0.25 + 0.75 * genome.traits.learning_rate;
            let sociability = 0.2 + 0.8 * genome.traits.fertility;
            let mut culture = CultureAgent::new(
                (next_id & 0xffff_ffff) as u32,
                skill,
                sociability,
                N_CULTURE,
            );
            for level in culture.knowledge.iter_mut() {
                *level = lab_culture::INITIAL_LEVEL;
            }
            let signal = SignalingAgent::newborn(lab_signaling::N_VARIANTS, 0.05, &mut sig_rng);
            let tools = ToolAgent::new(next_id, 0.2 + 0.35 * skill);
            agents.push(CogAgent {
                id: next_id,
                genome,
                x,
                y,
                heading: rng.unit() * std::f32::consts::TAU,
                energy: 62.0,
                age: 0,
                signal,
                culture,
                tools,
                last_action: 0,
                heard_food: None,
                heard_danger: None,
                partner: None,
                food_eaten: 0.0,
            });
            next_id = next_id.wrapping_add(1);
        }

        Self {
            world,
            gpu: LabGpu::with_arch(LAB_SENSORS, LAB_HIDDEN, LAB_ACTIONS, MAX_POP),
            evolver: GpuEvolver::new(),
            config,
            agents,
            rng,
            sig_rng,
            tick: 0,
            next_id,
            births: 0,
            deaths: 0,
            teaching_events: 0,
            innovations: 0,
            signal_events: 0,
            window_counts: [[0; 3]; 2],
            window_signal_events: 0,
            tasks_total: 0,
            tasks_with_tool: 0,
            tasks_without_tool: 0,
            successes_with_tool: 0,
            successes_without_tool: 0,
            history: Vec::new(),
        }
    }

    /// Sanitised configuration.
    pub fn config(&self) -> &CogConfig {
        &self.config
    }

    /// Current tick.
    pub fn tick(&self) -> u32 {
        self.tick
    }

    /// Current population.
    pub fn agents(&self) -> &[CogAgent] {
        &self.agents
    }

    /// World grid.
    pub fn world(&self) -> &LabWorld {
        &self.world
    }

    /// Metric history so far.
    pub fn history(&self) -> &[CogSample] {
        &self.history
    }

    /// Run until `config.ticks`, returning the report.
    pub fn run(&mut self) -> CogReport {
        while self.tick < self.config.ticks {
            self.step();
        }
        if self
            .history
            .last()
            .map_or(true, |sample| sample.tick != self.tick)
        {
            self.push_sample();
        }
        self.report()
    }

    /// Advance the population by one tick.
    pub fn step(&mut self) {
        let n = self.agents.len();
        if n == 0 {
            self.world.tick(1.0);
            self.tick = self.tick.saturating_add(1);
            self.maybe_sample();
            return;
        }

        // 1. Sense the world into a 16-wide observation per agent.
        let mut observations = Vec::with_capacity(n * LAB_SENSORS);
        let mut senses = Vec::with_capacity(n);
        for agent in self.agents.iter() {
            let sense = self.world.sense(
                agent.x,
                agent.y,
                agent.heading,
                2.0 + 6.0 * agent.genome.traits.sensor_range,
            );
            senses.push(sense);
            let partner_distance = self
                .partner_of(agent)
                .map(|other| torus_distance(&self.world, agent, other) / SIGNAL_RADIUS)
                .unwrap_or(1.0)
                .clamp(0.0, 1.0);
            observations.extend_from_slice(&[
                sense[0],
                sense[1],
                sense[2],
                sense[3],
                sense[4],
                sense[5],
                sense[6],
                sense[7],
                (agent.energy / ENERGY_MAX).clamp(0.0, 1.0),
                agent.heading.sin(),
                agent.heading.cos(),
                if agent.heard_food.is_some() { 1.0 } else { 0.0 },
                if agent.heard_danger.is_some() {
                    1.0
                } else {
                    0.0
                },
                partner_distance,
                (agent.mean_culture() / 10.0).clamp(0.0, 1.0),
                agent.best_tool_power().clamp(0.0, 1.0),
            ]);
        }

        // 2. One batched mind inference for the whole population.
        let mut flat = Vec::with_capacity(n * self.agents[0].genome.param_count());
        for agent in self.agents.iter() {
            flat.extend_from_slice(&agent.genome.weights_for_mind());
        }
        let uploaded = self.gpu.upload_genomes(&flat);
        let actions = if uploaded == n {
            self.gpu.infer_genomes(&observations, n)
        } else {
            self.gpu.infer(&observations, n)
        };

        // 3. Act, move and eat.
        for index in 0..n {
            let action = actions.get(index).copied().unwrap_or(0) as usize % LAB_ACTIONS;
            self.agents[index].last_action = action;
            let sense = senses[index];
            let (mut nx, mut ny) = (self.agents[index].x, self.agents[index].y);
            let speed = 0.6 + 2.2 * self.agents[index].genome.traits.speed;
            let mut moved = 0.0f32;

            match action {
                0 => {
                    // Forage: follow the strongest positive food gradient.
                    let mut best = 0.02;
                    let mut dir: Option<(i32, i32)> = None;
                    for (value, step) in [
                        (sense[2], (0i32, -1i32)),
                        (sense[3], (0, 1)),
                        (sense[4], (1, 0)),
                        (sense[5], (-1, 0)),
                    ] {
                        if value > best {
                            best = value;
                            dir = Some(step);
                        }
                    }
                    if let Some((dx, dy)) = dir {
                        let target = (nx + dx * 3, ny + dy * 3);
                        let (ax, ay) =
                            self.world
                                .step_toward(nx, ny, target.0, target.1, speed * 1.4);
                        moved = torus_step(&mut nx, &mut ny, ax, ay);
                        self.agents[index].heading = (dy as f32).atan2(dx as f32);
                    } else {
                        self.agents[index].heading += self.rng.signed() * 0.25;
                        let (ax, ay) =
                            self.world
                                .step_agent_move(nx, ny, self.agents[index].heading, speed);
                        moved = torus_step(&mut nx, &mut ny, ax, ay);
                    }
                }
                1 => {
                    // Explore: turn with curiosity and walk forward.
                    let curiosity = self.agents[index].genome.traits.curiosity;
                    self.agents[index].heading += (curiosity - 0.5) * 1.2 + self.rng.signed() * 0.4;
                    let (ax, ay) =
                        self.world
                            .step_agent_move(nx, ny, self.agents[index].heading, speed * 1.2);
                    moved = torus_step(&mut nx, &mut ny, ax, ay);
                }
                2 => {
                    // Act on the last signal: approach food, avoid danger.
                    if let Some((fx, fy)) = self.agents[index].heard_food {
                        let (ax, ay) = self.world.step_toward(nx, ny, fx, fy, speed * 1.6);
                        moved = torus_step(&mut nx, &mut ny, ax, ay);
                    } else if let Some((dx, dy)) = self.agents[index].heard_danger {
                        let away = (nx + (nx - dx), ny + (ny - dy));
                        let (ax, ay) = self.world.step_toward(nx, ny, away.0, away.1, speed * 1.6);
                        moved = torus_step(&mut nx, &mut ny, ax, ay);
                    } else {
                        self.agents[index].heading += self.rng.signed() * 0.5;
                        let (ax, ay) =
                            self.world
                                .step_agent_move(nx, ny, self.agents[index].heading, speed);
                        moved = torus_step(&mut nx, &mut ny, ax, ay);
                    }
                }
                _ => {
                    // Work / rest in place.
                }
            }

            if self.world.is_water(nx, ny) {
                nx = self.agents[index].x;
                ny = self.agents[index].y;
                moved = 0.0;
            }
            self.agents[index].x = nx;
            self.agents[index].y = ny;

            let hazard = self.world.hazard_at(nx, ny);
            let mut cost = 0.05
                + 0.10 * self.agents[index].genome.traits.metabolism
                + 0.015 * moved
                + 0.22 * hazard;
            if action == 3 {
                cost *= 0.85;
            }
            let mut gain = 0.0;
            if self.agents[index].energy < ENERGY_MAX * SATIETY {
                let here = self.world.food_at(nx, ny);
                if here > 0.02 {
                    let taken = self.world.eat(nx, ny);
                    gain = taken * FOOD_ENERGY;
                    self.agents[index].food_eaten += taken;
                }
            }
            self.agents[index].energy =
                (self.agents[index].energy - cost + gain).clamp(0.0, ENERGY_MAX);
            self.agents[index].age = self.agents[index].age.saturating_add(1);
        }

        // 4. Signal: send one utterance to a stable partner, receive and learn.
        for agent in self.agents.iter_mut() {
            agent.heard_food = None;
            agent.heard_danger = None;
        }
        self.ensure_partners();
        self.signaling_round();

        // 5. Teach the highest nearby cultural trait.
        if self.config.teaching {
            self.teaching_round();
        }

        // 6. Cumulative innovation at the population frontier.
        self.innovation_round();

        // 7. Tool task shared by the population this tick.
        self.tool_round();

        // 8. Reproduction and death.
        self.reproduction_round();
        self.death_round();

        // 9. World regrowth and metrics.
        self.world.tick(1.0);
        self.tick = self.tick.saturating_add(1);
        self.maybe_sample();
    }

    // -----------------------------------------------------------------------
    // Communication
    // -----------------------------------------------------------------------

    fn partner_of(&self, agent: &CogAgent) -> Option<&CogAgent> {
        let id = agent.partner?;
        self.agents.iter().find(|other| other.id == id)
    }

    fn ensure_partners(&mut self) {
        let n = self.agents.len();
        for i in 0..n {
            let valid = {
                let agent = &self.agents[i];
                match self.partner_of(agent) {
                    Some(other) => torus_distance(&self.world, agent, other) <= SIGNAL_RADIUS,
                    None => false,
                }
            };
            if valid {
                continue;
            }
            let mut best: Option<(f32, u64, usize)> = None;
            for j in 0..n {
                if i == j {
                    continue;
                }
                let distance = torus_distance(&self.world, &self.agents[i], &self.agents[j]);
                if distance > SIGNAL_RADIUS {
                    continue;
                }
                let free = match self.agents[j].partner {
                    None => true,
                    Some(id) => !self.agents.iter().any(|a| a.id == id),
                };
                if !free {
                    continue;
                }
                let key = (distance, self.agents[j].id, j);
                if best.map_or(true, |(d, id, _)| {
                    distance < d || (distance == d && id < self.agents[j].id)
                }) {
                    best = Some(key);
                }
            }
            if let Some((_, _, j)) = best {
                let a_id = self.agents[i].id;
                let b_id = self.agents[j].id;
                self.agents[i].partner = Some(b_id);
                self.agents[j].partner = Some(a_id);
            } else {
                self.agents[i].partner = None;
            }
        }
    }

    fn signaling_round(&mut self) {
        let n = self.agents.len();
        for i in 0..n {
            // Building the referent needs only the sender's local world state.
            let (sender_x, sender_y, energy, hazard, water, food) = {
                let agent = &self.agents[i];
                (
                    agent.x,
                    agent.y,
                    agent.energy,
                    self.world.hazard_at(agent.x, agent.y),
                    self.world.is_water(agent.x, agent.y),
                    self.world.food_at(agent.x, agent.y),
                )
            };
            let referent = if hazard > 0.02 || water {
                let variant = (hazard * 3.0).round().clamp(0.0, 3.0) as usize;
                Referent {
                    category: Category::Danger,
                    variant,
                }
            } else if food > 0.02 {
                Referent {
                    category: Category::Food,
                    variant: (food * 3.99).clamp(0.0, 3.0) as usize,
                }
            } else if energy < ENERGY_MAX * 0.35 {
                Referent {
                    category: Category::Danger,
                    variant: 3,
                }
            } else {
                continue;
            };

            let Some(partner_index) = self.agents[i]
                .partner
                .and_then(|id| self.agents.iter().position(|a| a.id == id))
            else {
                continue;
            };
            if partner_index == i {
                continue;
            }

            let symbol =
                self.agents[i]
                    .signal
                    .produce(referent, SIGNAL_EXPLORATION, &mut self.sig_rng);
            let decoded = self.agents[partner_index].signal.interpret(symbol);
            let correct = decoded.category == referent.category;

            let true_bucket = category_bucket(referent.category);
            let decoded_bucket = category_bucket(decoded.category);
            self.window_counts[true_bucket][decoded_bucket] =
                self.window_counts[true_bucket][decoded_bucket].saturating_add(1);
            self.window_signal_events = self.window_signal_events.saturating_add(1);
            self.signal_events = self.signal_events.saturating_add(1);

            // Listeners update their interpretation from ostensive feedback.
            self.agents[partner_index]
                .signal
                .learn_receiver(referent, symbol, RECEIVER_LR);
            // Successful senders slowly reinforce the convention they used.
            if correct {
                self.agents[i]
                    .signal
                    .learn_sender(referent, symbol, 1.0, SENDER_LR);
            }

            if decoded.category == Category::Food {
                self.agents[partner_index].heard_food = Some((sender_x, sender_y));
            } else if decoded.category == Category::Danger {
                self.agents[partner_index].heard_danger = Some((sender_x, sender_y));
            }
        }
    }

    // -----------------------------------------------------------------------
    // Culture
    // -----------------------------------------------------------------------

    fn teaching_round(&mut self) {
        let n = self.agents.len();
        for learner in 0..n {
            let mut best: Option<(usize, usize, f32)> = None;
            for teacher in 0..n {
                if learner == teacher {
                    continue;
                }
                if torus_distance(&self.world, &self.agents[learner], &self.agents[teacher])
                    > TEACH_RADIUS
                {
                    continue;
                }
                for trait_index in 0..N_CULTURE {
                    let gap = self.agents[teacher].culture.level(trait_index)
                        - self.agents[learner].culture.level(trait_index);
                    if gap > 1.0e-4 && best.map_or(true, |(_, _, best_gap)| gap > best_gap) {
                        best = Some((teacher, trait_index, gap));
                    }
                }
            }
            let Some((teacher, trait_index, gap)) = best else {
                continue;
            };
            let (teacher_skill, teacher_level) = {
                let teacher = &self.agents[teacher];
                (teacher.culture.skill, teacher.culture.level(trait_index))
            };
            let (learner_skill, learner_sociability, before) = {
                let learner = &self.agents[learner];
                (
                    learner.culture.skill,
                    learner.culture.sociability,
                    learner.culture.level(trait_index),
                )
            };
            let relationship =
                (self.agents[teacher].culture.sociability + learner_sociability) * 0.5;
            let fidelity =
                lab_culture::teaching_fidelity(teacher_skill, learner_skill, relationship);
            let jitter = self.rng.signed() * 0.02 * gap;
            let after = lab_culture::imitate(before, teacher_level, fidelity, jitter);
            if after > before + 1.0e-4 {
                self.agents[learner].culture.knowledge[trait_index] = after;
                self.teaching_events = self.teaching_events.saturating_add(1);
            }
        }
    }

    fn innovation_round(&mut self) {
        if self.tick % INNOVATION_PERIOD != 0 || self.agents.is_empty() {
            return;
        }
        let n = self.agents.len();
        let index = (hash64(self.config.seed, self.tick as u64) as usize) % n;
        let trait_index =
            (hash64(self.config.seed ^ 0x9e37, self.tick as u64) as usize) % N_CULTURE;
        let mut frontier = lab_culture::INITIAL_LEVEL;
        for agent in self.agents.iter() {
            frontier = frontier.max(agent.culture.level(trait_index));
        }
        let skill = self.agents[index].culture.skill;
        let step = lab_culture::INNOVATION_STEP * (0.5 + 0.9 * skill);
        let after = (frontier + step).min(lab_culture::MAX_LEVEL);
        self.agents[index].culture.knowledge[trait_index] = after;
        self.innovations = self.innovations.saturating_add(1);
    }

    // -----------------------------------------------------------------------
    // Tools and tasks
    // -----------------------------------------------------------------------

    fn tool_round(&mut self) {
        let kind = ToolKind::ALL[self.tick as usize % ToolKind::ALL.len()];
        let difficulty =
            0.2 + 0.6 * unit_from_hash(hash64(self.config.seed ^ 0x7001, self.tick as u64));

        for index in 0..self.agents.len() {
            // Craft a replacement tool when the belt has no usable tools.
            if self.agents[index].tools.working_tool_count() == 0
                && self.agents[index].energy > CRAFT_COST + 25.0
            {
                let culture_level = self.agents[index].culture.level(CULTURE_TOOL);
                let skill = self.agents[index].culture.skill;
                let quality = (0.35 + 0.40 * (culture_level / 10.0).clamp(0.0, 1.0) + 0.25 * skill)
                    .clamp(0.2, 1.0);
                if self.agents[index].tools.tools.len() >= MAX_TOOLS_PER_AGENT {
                    self.agents[index].tools.drop_worst(kind);
                }
                let id = self.next_id;
                if self.agents[index]
                    .tools
                    .try_acquire(Tool::new(id, kind, quality))
                    .is_ok()
                {
                    self.next_id = self.next_id.wrapping_add(1);
                    self.agents[index].energy -= CRAFT_COST;
                }
            }

            let task = Task::new(kind, difficulty);
            let competence = self.agents[index].tools.competence.tool(kind);
            let chance = match self.agents[index].tools.best_tool(kind) {
                Some(tool) => task.success_chance(competence, Some(tool)),
                None => task.bare_chance(competence),
            };
            let success = self.rng.unit() < chance;
            let has_tool = self.agents[index].tools.best_tool_index(kind).is_some();

            if has_tool {
                self.tasks_with_tool = self.tasks_with_tool.saturating_add(1);
                self.agents[index].tools.tool_uses =
                    self.agents[index].tools.tool_uses.saturating_add(1);
                if let Some(tool_index) = self.agents[index].tools.best_tool_index(kind) {
                    let amount = BASE_WEAR * (0.5 + difficulty) / 1.5;
                    let tool = &mut self.agents[index].tools.tools[tool_index];
                    let was_broken = tool.is_broken();
                    tool.wear(amount);
                    let _just_broke = tool.is_broken() && !was_broken;
                }
            } else {
                self.tasks_without_tool = self.tasks_without_tool.saturating_add(1);
            }
            self.tasks_total = self.tasks_total.saturating_add(1);
            self.agents[index].tools.tasks_attempted =
                self.agents[index].tools.tasks_attempted.saturating_add(1);
            if success {
                self.agents[index].tools.tasks_succeeded =
                    self.agents[index].tools.tasks_succeeded.saturating_add(1);
                self.agents[index]
                    .tools
                    .competence
                    .reward_tool(kind, difficulty);
                self.agents[index].energy =
                    (self.agents[index].energy + TASK_REWARD).clamp(0.0, ENERGY_MAX);
                if has_tool {
                    self.successes_with_tool = self.successes_with_tool.saturating_add(1);
                } else {
                    self.successes_without_tool = self.successes_without_tool.saturating_add(1);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Reproduction and death
    // -----------------------------------------------------------------------

    fn reproduction_round(&mut self) {
        let n = self.agents.len();
        if n >= MAX_POP {
            return;
        }
        let mut births: Vec<(usize, usize)> = Vec::new();
        for i in 0..n {
            if self.agents[i].energy < REPRO_ENERGY || self.agents[i].age < 25 {
                continue;
            }
            let fertility = self.agents[i].genome.traits.fertility;
            if self.rng.unit() >= 0.06 + 0.18 * fertility {
                continue;
            }
            let mate = (0..n)
                .filter(|j| *j != i)
                .filter(|j| torus_distance(&self.world, &self.agents[i], &self.agents[*j]) <= 6.0)
                .min_by(|a, b| {
                    let da = torus_distance(&self.world, &self.agents[i], &self.agents[*a]);
                    let db = torus_distance(&self.world, &self.agents[i], &self.agents[*b]);
                    da.total_cmp(&db)
                        .then_with(|| self.agents[*a].id.cmp(&self.agents[*b].id))
                })
                .unwrap_or(i);
            births.push((i, mate));
            if n + births.len() >= MAX_POP {
                break;
            }
        }

        for (parent, mate) in births {
            if self.agents.len() >= MAX_POP {
                break;
            }
            let child = self.make_child(parent, mate);
            self.agents[parent].energy -= REPRO_COST;
            self.agents.push(child);
            self.births = self.births.saturating_add(1);
        }
    }

    fn make_child(&mut self, parent: usize, mate: usize) -> CogAgent {
        let seed = self.config.seed ^ (self.tick as u64).rotate_left(23);
        let mut genome = LabGenome::crossover(
            &self.agents[parent].genome,
            &self.agents[mate].genome,
            &mut self.evolver,
            seed,
        );
        genome.mutate(&mut self.evolver, GENOME_MUTATION, seed);
        let id = self.next_id;
        genome.id = id;
        genome.lineage = self.agents[parent].genome.lineage;
        self.next_id = self.next_id.wrapping_add(1);

        let skill = (0.5 * (self.agents[parent].culture.skill + self.agents[mate].culture.skill)
            + self.rng.signed() * 0.03)
            .clamp(0.0, 1.0);
        let sociability = (0.5
            * (self.agents[parent].culture.sociability + self.agents[mate].culture.sociability)
            + self.rng.signed() * 0.03)
            .clamp(0.0, 1.0);
        let mut culture =
            CultureAgent::new((id & 0xffff_ffff) as u32, skill, sociability, N_CULTURE);
        for trait_index in 0..N_CULTURE {
            let base = 0.5
                * (self.agents[parent].culture.level(trait_index)
                    + self.agents[mate].culture.level(trait_index));
            let jitter = self.rng.signed() * 0.02 * base;
            culture.knowledge[trait_index] = (base + jitter).clamp(0.0, lab_culture::MAX_LEVEL);
        }

        let signal = self.agents[parent].signal.clone();
        let tools = ToolAgent::new(id, 0.15 + 0.45 * skill);
        let (x, y) = spawn_cell(&self.world, &mut self.rng);
        CogAgent {
            id,
            genome,
            x,
            y,
            heading: self.rng.unit() * std::f32::consts::TAU,
            energy: CHILD_ENERGY,
            age: 0,
            signal,
            culture,
            tools,
            last_action: 0,
            heard_food: None,
            heard_danger: None,
            partner: None,
            food_eaten: 0.0,
        }
    }

    fn death_round(&mut self) {
        let before = self.agents.len();
        self.agents
            .retain(|agent| agent.energy > 0.0 && agent.age < MAX_AGE);
        let lost = before.saturating_sub(self.agents.len()) as u64;
        self.deaths = self.deaths.saturating_add(lost);
    }

    // -----------------------------------------------------------------------
    // Reporting
    // -----------------------------------------------------------------------

    fn maybe_sample(&mut self) {
        if self.tick > 0 && self.tick % METRIC_WINDOW == 0 {
            self.push_sample();
        }
    }

    fn push_sample(&mut self) {
        let population = self.agents.len();
        let mean_energy = if population == 0 {
            0.0
        } else {
            self.agents.iter().map(|a| a.energy).sum::<f32>() / population as f32
        };
        let best_culture = self
            .agents
            .iter()
            .flat_map(|a| a.culture.knowledge.iter().copied())
            .fold(lab_culture::INITIAL_LEVEL, f32::max);
        let mean_culture = if population == 0 {
            0.0
        } else {
            self.agents.iter().map(CogAgent::mean_culture).sum::<f32>() / population as f32
        };
        let total = self.tasks_total.max(1);
        let sample = CogSample {
            tick: self.tick,
            mi_bits: mutual_information(&self.window_counts),
            mi_normalized: normalized_mutual_information(&self.window_counts),
            accuracy: decoding_accuracy(&self.window_counts),
            signal_events: self.window_signal_events,
            best_culture,
            mean_culture,
            tool_success: self.successes() as f32 / total as f32,
            population,
            mean_energy,
        };
        self.history.push(sample);
        self.window_counts = [[0; 3]; 2];
        self.window_signal_events = 0;
    }

    fn successes(&self) -> u64 {
        self.successes_with_tool
            .saturating_add(self.successes_without_tool)
    }

    /// Build a deterministic report from the current state.
    pub fn report(&self) -> CogReport {
        let last = self
            .history
            .iter()
            .rev()
            .find(|sample| sample.signal_events >= 10)
            .or_else(|| self.history.last())
            .copied()
            .unwrap_or(CogSample {
                tick: self.tick,
                mi_bits: mutual_information(&self.window_counts),
                mi_normalized: normalized_mutual_information(&self.window_counts),
                accuracy: decoding_accuracy(&self.window_counts),
                signal_events: self.window_signal_events,
                best_culture: lab_culture::INITIAL_LEVEL,
                mean_culture: lab_culture::INITIAL_LEVEL,
                tool_success: 0.0,
                population: self.agents.len(),
                mean_energy: 0.0,
            });
        let population = self.agents.len();
        let mean_energy = if population == 0 {
            0.0
        } else {
            self.agents.iter().map(|a| a.energy).sum::<f32>() / population as f32
        };
        let max_energy = self.agents.iter().map(|a| a.energy).fold(0.0f32, f32::max);
        let total = self.tasks_total.max(1);
        let with_tool = self.tasks_with_tool.max(1);
        let without_tool = self.tasks_without_tool.max(1);
        let metrics = CogMetrics {
            tick: self.tick,
            mi_bits: last.mi_bits,
            mi_normalized: last.mi_normalized,
            accuracy: last.accuracy,
            signal_events: last.signal_events,
            best_culture: last.best_culture,
            mean_culture: last.mean_culture,
            tool_use_rate: self.tasks_with_tool as f32 / total as f32,
            tool_success: self.successes() as f32 / total as f32,
            success_with_tools: self.successes_with_tool as f32 / with_tool as f32,
            success_without_tools: self.successes_without_tool as f32 / without_tool as f32,
            population,
            mean_energy,
            max_energy,
        };
        CogReport {
            config: self.config,
            ticks: self.tick,
            population,
            births: self.births,
            deaths: self.deaths,
            teaching_events: self.teaching_events,
            innovations: self.innovations,
            signal_events: self.signal_events,
            tasks_total: self.tasks_total,
            tasks_with_tool: self.tasks_with_tool,
            tasks_without_tool: self.tasks_without_tool,
            successes_with_tool: self.successes_with_tool,
            successes_without_tool: self.successes_without_tool,
            history: self.history.clone(),
            final_metrics: metrics,
            checksum: self.checksum(),
        }
    }

    fn checksum(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |value: u64| {
            hash ^= value;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(self.tick as u64);
        mix(self.agents.len() as u64);
        for agent in self.agents.iter() {
            mix(agent.id);
            mix(agent.x as u32 as u64);
            mix(agent.y as u32 as u64);
            mix(agent.energy.to_bits() as u64);
            mix(agent.genome.generation as u64);
            for level in agent.culture.knowledge.iter() {
                mix(level.to_bits() as u64);
            }
            mix(agent.tools.tasks_attempted as u64);
            mix(agent.tools.tasks_succeeded as u64);
        }
        hash
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn spawn_cell(world: &LabWorld, rng: &mut LabRng) -> (i32, i32) {
    for _ in 0..512 {
        let x = rng.index(world.width()) as i32;
        let y = rng.index(world.height()) as i32;
        if !world.is_water(x, y) && world.capacity_at(x, y) > 0.05 {
            return (x, y);
        }
    }
    (0, 0)
}

fn torus_delta(a: i32, b: i32, size: usize) -> f32 {
    let mut delta = (a - b) as f32;
    let size = size as f32;
    if delta > size * 0.5 {
        delta -= size;
    } else if delta < -size * 0.5 {
        delta += size;
    }
    delta
}

fn torus_distance(world: &LabWorld, a: &CogAgent, b: &CogAgent) -> f32 {
    let dx = torus_delta(a.x, b.x, world.width());
    let dy = torus_delta(a.y, b.y, world.height());
    (dx * dx + dy * dy).sqrt()
}

fn torus_step(nx: &mut i32, ny: &mut i32, ax: i32, ay: i32) -> f32 {
    let dx = (ax - *nx) as f32;
    let dy = (ay - *ny) as f32;
    *nx = ax;
    *ny = ay;
    (dx * dx + dy * dy).sqrt()
}

fn category_bucket(category: Category) -> usize {
    match category {
        Category::Food => 0,
        Category::Danger => 1,
        _ => 2,
    }
}

fn mutual_information(counts: &[[u32; 3]; 2]) -> f32 {
    let total: u32 = counts.iter().flatten().sum();
    if total == 0 {
        return 0.0;
    }
    let total = total as f64;
    let mut row = [0.0f64; 2];
    let mut col = [0.0f64; 3];
    for (r, values) in counts.iter().enumerate() {
        for (c, &value) in values.iter().enumerate() {
            row[r] += value as f64;
            col[c] += value as f64;
        }
    }
    let mut mi = 0.0f64;
    for (r, values) in counts.iter().enumerate() {
        for (c, &value) in values.iter().enumerate() {
            let n = value as f64;
            if n <= 0.0 {
                continue;
            }
            let p = n / total;
            let expected = (row[r] / total) * (col[c] / total);
            if expected > 0.0 {
                mi += p * (p / expected).log2();
            }
        }
    }
    mi.max(0.0) as f32
}

fn category_entropy(counts: &[[u32; 3]; 2]) -> f32 {
    let total: u32 = counts.iter().flatten().sum();
    if total == 0 {
        return 0.0;
    }
    let total = total as f64;
    let mut entropy = 0.0f64;
    for values in counts.iter() {
        let n: u32 = values.iter().sum();
        if n == 0 {
            continue;
        }
        let p = n as f64 / total;
        entropy -= p * p.log2();
    }
    entropy as f32
}

fn normalized_mutual_information(counts: &[[u32; 3]; 2]) -> f32 {
    let entropy = category_entropy(counts);
    if entropy <= 1.0e-6 {
        return 0.0;
    }
    (mutual_information(counts) / entropy).clamp(0.0, 1.0)
}

fn decoding_accuracy(counts: &[[u32; 3]; 2]) -> f32 {
    let total: u32 = counts.iter().flatten().sum();
    if total == 0 {
        return 0.0;
    }
    let correct = counts[0][0].saturating_add(counts[1][1]);
    correct as f32 / total as f32
}

fn hash64(seed: u64, value: u64) -> u64 {
    let mut x = seed ^ value.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn unit_from_hash(hash: u64) -> f32 {
    ((hash >> 40) as f32) / ((1u32 << 24) as f32)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lab_tools::MAX_DURABILITY;

    fn config(ticks: u32, teaching: bool) -> CogConfig {
        CogConfig {
            seed: 0x0c06_2026_1a2b_3c4d,
            agents: 32,
            ticks,
            width: 48,
            height: 48,
            food_density: 0.6,
            teaching,
        }
    }

    #[test]
    fn language_mi_improves() {
        let mut sim = CognitiveSim::new(config(500, true));
        let report = sim.run();
        assert!(
            report.history.len() >= 4,
            "need several windows, got {}",
            report.history.len()
        );
        let first = report
            .history
            .iter()
            .find(|sample| sample.signal_events >= 20)
            .expect("early informative window");
        let last = report
            .history
            .iter()
            .rev()
            .find(|sample| sample.signal_events >= 20)
            .expect("late informative window");
        println!(
            "MI first={:.3} bits acc={:.3} -> last={:.3} bits acc={:.3} (n={} / {})",
            first.mi_bits,
            first.accuracy,
            last.mi_bits,
            last.accuracy,
            first.signal_events,
            last.signal_events
        );
        assert!(
            last.mi_bits > first.mi_bits + 0.10,
            "MI should improve: {:.3} -> {:.3}",
            first.mi_bits,
            last.mi_bits
        );
        assert!(
            last.mi_normalized > first.mi_normalized + 0.15,
            "normalised MI should improve: {:.3} -> {:.3}",
            first.mi_normalized,
            last.mi_normalized
        );
        assert!(
            last.accuracy > first.accuracy,
            "accuracy should improve: {:.3} -> {:.3}",
            first.accuracy,
            last.accuracy
        );
        assert!(report.signal_events > 100);
    }

    #[test]
    fn culture_level_rises_with_teaching() {
        let mut taught = CognitiveSim::new(config(400, true));
        let taught_report = taught.run();
        let mut alone = CognitiveSim::new(config(400, false));
        let alone_report = alone.run();
        println!(
            "culture teaching: mean={:.3} best={:.3} events={} | alone: mean={:.3} best={:.3}",
            taught_report.final_metrics.mean_culture,
            taught_report.final_metrics.best_culture,
            taught_report.teaching_events,
            alone_report.final_metrics.mean_culture,
            alone_report.final_metrics.best_culture
        );
        assert!(
            taught_report.teaching_events > 100,
            "teaching should fire repeatedly, got {}",
            taught_report.teaching_events
        );
        assert!(
            taught_report.final_metrics.best_culture > lab_culture::INITIAL_LEVEL,
            "cumulative innovation should lift the best level"
        );
        assert!(
            taught_report.final_metrics.mean_culture
                > alone_report.final_metrics.mean_culture + 0.15,
            "teaching should spread culture: {:.3} vs {:.3}",
            taught_report.final_metrics.mean_culture,
            alone_report.final_metrics.mean_culture
        );
        assert!(
            taught_report.final_metrics.mean_culture > lab_culture::INITIAL_LEVEL,
            "mean culture should rise above the initial level"
        );
    }

    #[test]
    fn tools_improve_task_success() {
        let mut sim = CognitiveSim::new(config(300, true));
        let report = sim.run();
        println!(
            "tools: uses={} total={} success {:.3} (tool {:.3} vs bare {:.3})",
            report.tasks_with_tool,
            report.tasks_total,
            report.final_metrics.tool_success,
            report.final_metrics.success_with_tools,
            report.final_metrics.success_without_tools
        );
        assert!(
            report.tasks_with_tool > 100,
            "agents should make and use tools"
        );
        assert!(
            report.tasks_without_tool > 100,
            "bare attempts are the control"
        );
        assert!(
            report.final_metrics.success_with_tools
                > report.final_metrics.success_without_tools + 0.10,
            "tools should raise success: {:.3} vs {:.3}",
            report.final_metrics.success_with_tools,
            report.final_metrics.success_without_tools
        );
        assert!(report.final_metrics.tool_success > 0.0);
    }

    #[test]
    fn deterministic_seed() {
        let mut a = CognitiveSim::new(config(140, true));
        let mut b = CognitiveSim::new(config(140, true));
        let report_a = a.run();
        let report_b = b.run();
        assert_eq!(report_a, report_b);
        assert_eq!(report_a.checksum, report_b.checksum);
        assert!(report_a.population > 0);
    }

    #[test]
    fn metrics_and_state_are_bounded() {
        let mut sim = CognitiveSim::new(config(160, true));
        let report = sim.run();
        assert!(report.population <= MAX_POP);
        assert!(report.population > 0);
        assert!(report.config.agents <= MAX_POP);
        for sample in report.history.iter() {
            assert!(sample.mi_bits.is_finite() && (0.0..=2.0).contains(&sample.mi_bits));
            assert!(
                sample.mi_normalized.is_finite() && (0.0..=1.0).contains(&sample.mi_normalized)
            );
            assert!(sample.accuracy.is_finite() && (0.0..=1.0).contains(&sample.accuracy));
            assert!(
                sample.best_culture.is_finite()
                    && (0.0..=lab_culture::MAX_LEVEL).contains(&sample.best_culture)
            );
            assert!(
                sample.mean_culture.is_finite()
                    && (0.0..=lab_culture::MAX_LEVEL).contains(&sample.mean_culture)
            );
            assert!(sample.tool_success.is_finite() && (0.0..=1.0).contains(&sample.tool_success));
            assert!(sample.population <= MAX_POP);
            assert!(sample.mean_energy.is_finite() && sample.mean_energy <= ENERGY_MAX);
        }
        for agent in sim.agents() {
            assert!(agent.x >= 0 && agent.x < sim.world().width() as i32);
            assert!(agent.y >= 0 && agent.y < sim.world().height() as i32);
            assert!(agent.energy.is_finite() && (0.0..=ENERGY_MAX).contains(&agent.energy));
            assert!(agent.mean_culture() <= lab_culture::MAX_LEVEL);
            assert!(agent.genome.is_valid());
            assert!(agent.tools.tools.len() <= MAX_TOOLS_PER_AGENT);
            for tool in agent.tools.tools.iter() {
                assert!(tool.durability.is_finite() && tool.durability <= MAX_DURABILITY);
                assert!(
                    tool.effectiveness.is_finite() && (0.0..=1.0).contains(&tool.effectiveness)
                );
            }
        }
        assert!(report.final_metrics.tool_use_rate <= 1.0);
        assert!(report.final_metrics.success_with_tools <= 1.0);
        assert!(report.final_metrics.success_without_tools <= 1.0);
    }
}
