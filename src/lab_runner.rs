//! Phase 0 headless evolution lab.
//!
//! A deliberately tiny, dependency-free (beyond `rand`) world used to answer
//! research questions *before* touching the game simulation:
//!
//! * a toroidal `width x height` grid of regenerating food;
//! * agents that sense their four neighbours and their own state through a
//!   small MLP (`8 sensors -> hidden -> 5 actions`);
//! * actions `north / south / east / west / eat`, sampled from a softmax over
//!   the MLP logits;
//! * energy/age mortality, reproduction when an agent is well fed, and
//!   mutation of the child's weights;
//! * periodic samples written as CSV so experiments are comparable.
//!
//! Nothing here is wired into [`crate::sim`] or the UI. It exists so evolution
//! dynamics can be studied in isolation and at speed.
//!
//! Selection rule: agents gain energy only by eating; energy pays metabolism
//! and movement. An agent that reaches `REPRO_THRESHOLD` splits off a mutated
//! copy and pays `REPRO_COST`. Starvation (`energy <= 0`) and old age end an
//! agent. Population is capped at `4 * config.agents` to keep runs bounded.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Number of actions the network chooses between.
pub const N_ACTIONS: usize = 5;
/// Human-readable action names, in logit order.
pub const ACTION_LABELS: [&str; N_ACTIONS] = ["north", "south", "east", "west", "eat"];

/// Sensor vector width fed to the MLP.
const N_SENSORS: usize = 8;
/// Food stored per grid cell.
const FOOD_CAP: f32 = 1.0;
/// Energy an agent can hold.
const ENERGY_CAP: f32 = 3.0;
/// Energy at birth.
const START_ENERGY: f32 = 1.0;
/// Energy burned per tick just by being alive.
const METABOLISM: f32 = 0.015;
/// Extra energy cost of a movement action.
const MOVE_COST: f32 = 0.010;
/// Food removed from a cell by one eat action.
const BITE: f32 = 0.12;
/// Fraction of eaten food converted to energy (the rest is lost).
const EAT_EFFICIENCY: f32 = 0.9;
/// Energy needed before splitting.
const REPRO_THRESHOLD: f32 = 2.0;
/// Energy paid by the parent when splitting.
const REPRO_COST: f32 = 1.0;
/// Energy granted to the child.
const CHILD_ENERGY: f32 = 1.0;
/// Chance a given cell regrows a little food each tick.
const REGROW_PROB: f32 = 0.05;
/// Food added when a cell regrows.
const REGROW_AMOUNT: f32 = 0.04;
/// Softmax temperature; lower is greedier.
const ACTION_TEMPERATURE: f32 = 0.5;
/// Weights are clamped to this magnitude to keep the MLP well behaved.
const MAX_WEIGHT: f32 = 4.0;
/// Fraction of weights touched by a mutation.
const MUTATION_RATE: f32 = 0.25;

/// Fully describes a lab run. All randomness derives from `seed`, so two runs
/// with the same config produce identical reports.
#[derive(Clone, Debug, PartialEq)]
pub struct LabConfig {
    pub seed: u64,
    pub width: u32,
    pub height: u32,
    pub agents: u32,
    pub ticks: u32,
    pub food_density: f32,
    pub mutation: f32,
    pub hidden: u32,
    pub report_every: u32,
    /// Lifetime learning rate for the reward-modulated output-layer update.
    /// `0.0` (the default) disables learning and preserves the original
    /// evolution-only dynamics exactly.
    pub learning: f32,
    /// When `false`, agents never reproduce, isolating lifetime learning from
    /// evolution. Defaults to `true`.
    pub evolution: bool,
}

impl Default for LabConfig {
    fn default() -> Self {
        Self {
            seed: 7,
            width: 64,
            height: 64,
            agents: 200,
            ticks: 500,
            food_density: 0.30,
            mutation: 0.08,
            hidden: 8,
            report_every: 10,
            learning: 0.0,
            evolution: true,
        }
    }
}

/// One row of the metrics CSV.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub tick: u32,
    pub population: u32,
    pub mean_energy: f32,
    pub food: f32,
    pub births: u32,
    pub deaths: u32,
    pub mean_age: f32,
    /// Action counts observed during the window ending at `tick`.
    pub action_histogram: [u32; N_ACTIONS],
    pub mean_weight_norm: f32,
}

/// Result of a run, ready to be written to disk or inspected in tests.
#[derive(Clone, Debug, PartialEq)]
pub struct LabReport {
    pub config: LabConfig,
    pub samples: Vec<Sample>,
}

impl LabReport {
    /// Most recent sample, if the run produced any.
    pub fn last(&self) -> Option<&Sample> {
        self.samples.last()
    }

    /// Renders the report as CSV text (header + one line per sample).
    pub fn to_csv(&self) -> String {
        let mut out = String::with_capacity(128 + self.samples.len() * 96);
        out.push_str(
            "tick,population,mean_energy,food,births,deaths,mean_age,\
             act_north,act_south,act_east,act_west,act_eat,mean_weight_norm\n",
        );
        for s in &self.samples {
            let _ = writeln!(
                out,
                "{},{},{:.5},{:.5},{},{},{:.3},{},{},{},{},{},{:.5}",
                s.tick,
                s.population,
                s.mean_energy,
                s.food,
                s.births,
                s.deaths,
                s.mean_age,
                s.action_histogram[0],
                s.action_histogram[1],
                s.action_histogram[2],
                s.action_histogram[3],
                s.action_histogram[4],
                s.mean_weight_norm,
            );
        }
        out
    }

    /// Writes `dir/run_<seed>.csv` and returns the file path.
    pub fn write_csv(&self, dir: impl AsRef<Path>) -> io::Result<PathBuf> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;
        let path = dir.join(format!("run_{}.csv", self.config.seed));
        fs::write(&path, self.to_csv())?;
        Ok(path)
    }
}

/// Small feed-forward network: `n_in -> hidden (tanh) -> n_out (linear)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Mlp {
    n_in: usize,
    hidden: usize,
    n_out: usize,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
}

impl Mlp {
    /// Random initial weights, scaled by fan-in so logits start near zero.
    pub fn random(n_in: usize, hidden: usize, n_out: usize, rng: &mut StdRng) -> Self {
        let n_in = n_in.max(1);
        let hidden = hidden.max(1);
        let n_out = n_out.max(1);
        let in_scale = 1.5 / (n_in as f32).sqrt();
        let hid_scale = 1.5 / (hidden as f32).sqrt();
        let mut fill = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|_| rng.gen_range(-scale..scale)).collect()
        };
        Self {
            n_in,
            hidden,
            n_out,
            w1: fill(hidden * n_in, in_scale),
            b1: fill(hidden, 0.1),
            w2: fill(n_out * hidden, hid_scale),
            b2: fill(n_out, 0.1),
        }
    }

    pub fn n_in(&self) -> usize {
        self.n_in
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn n_out(&self) -> usize {
        self.n_out
    }

    /// Forward pass. Hidden layer uses `tanh`; outputs are raw logits.
    pub fn logits(&self, sensors: &[f32]) -> Vec<f32> {
        self.forward(sensors).0
    }

    /// Forward pass returning both the output logits and the hidden
    /// activations, so a reward-modulated update can credit the chosen action.
    fn forward(&self, sensors: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut hidden = Vec::with_capacity(self.hidden);
        for j in 0..self.hidden {
            let row = &self.w1[j * self.n_in..(j + 1) * self.n_in];
            let mut sum = self.b1[j];
            for i in 0..self.n_in {
                sum += row[i] * sensors.get(i).copied().unwrap_or(0.0);
            }
            hidden.push(sum.tanh());
        }
        let mut out = Vec::with_capacity(self.n_out);
        for k in 0..self.n_out {
            let row = &self.w2[k * self.hidden..(k + 1) * self.hidden];
            let mut sum = self.b2[k];
            for (j, h) in hidden.iter().enumerate() {
                sum += row[j] * h;
            }
            out.push(sum);
        }
        (out, hidden)
    }

    /// Reward-modulated Hebbian update of the output layer. Reinforces the
    /// hidden features that led to the chosen action when `reward` is positive
    /// and weakens them when it is negative.
    fn reinforce(&mut self, hidden: &[f32], action: usize, reward: f32, rate: f32) {
        if action >= self.n_out || !(reward.is_finite() && rate.is_finite()) || rate <= 0.0 {
            return;
        }
        let step = rate * reward;
        for (j, h) in hidden.iter().enumerate().take(self.hidden) {
            let idx = action * self.hidden + j;
            self.w2[idx] = (self.w2[idx] + step * h).clamp(-MAX_WEIGHT, MAX_WEIGHT);
        }
        self.b2[action] = (self.b2[action] + step * 0.1).clamp(-MAX_WEIGHT, MAX_WEIGHT);
    }

    /// L2 norm of the weight matrices (biases excluded).
    pub fn weight_norm(&self) -> f32 {
        let sum: f32 = self
            .w1
            .iter()
            .chain(self.w2.iter())
            .map(|w| w * w)
            .sum();
        sum.sqrt()
    }

    /// Perturbs a random subset of weights with Gaussian noise.
    pub fn mutate(&mut self, sigma: f32, rng: &mut StdRng) {
        let sigma = sigma.max(0.0);
        for w in self.w1.iter_mut().chain(self.w2.iter_mut()) {
            if rng.gen::<f32>() < MUTATION_RATE {
                *w = (*w + gaussian(rng) * sigma).clamp(-MAX_WEIGHT, MAX_WEIGHT);
            }
        }
    }
}

/// Box-Muller sample from a standard normal distribution.
fn gaussian(rng: &mut StdRng) -> f32 {
    let u1 = rng.gen::<f32>().max(f32::MIN_POSITIVE);
    let u2 = rng.gen::<f32>();
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

/// Samples an action index from softmax(logits / temperature).
fn sample_action(logits: &[f32], rng: &mut StdRng) -> usize {
    if logits.is_empty() {
        return N_ACTIONS - 1;
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs = [0.0f32; N_ACTIONS];
    let mut total = 0.0f32;
    for (i, p) in probs.iter_mut().enumerate() {
        let logit = logits.get(i).copied().unwrap_or(0.0);
        let v = ((logit - max) / ACTION_TEMPERATURE).exp();
        *p = v;
        total += v;
    }
    if !(total.is_finite() && total > 0.0) {
        return rng.gen_range(0..N_ACTIONS);
    }
    let mut roll = rng.gen::<f32>() * total;
    for (i, p) in probs.iter().enumerate() {
        roll -= *p;
        if roll <= 0.0 {
            return i;
        }
    }
    N_ACTIONS - 1
}

/// A single evolved agent.
#[derive(Clone, Debug)]
struct Agent {
    x: u32,
    y: u32,
    energy: f32,
    age: u32,
    max_age: u32,
    genome: Mlp,
}

/// Mutable state of one lab run.
pub struct LabWorld {
    config: LabConfig,
    rng: StdRng,
    w: u32,
    h: u32,
    food: Vec<f32>,
    agents: Vec<Agent>,
    tick: u32,
    max_pop: usize,
    births: u32,
    deaths: u32,
    histogram: [u32; N_ACTIONS],
}

impl LabWorld {
    /// Builds a deterministic world from `config`.
    pub fn new(config: LabConfig) -> Self {
        let w = config.width.max(4);
        let h = config.height.max(4);
        let hidden = config.hidden.max(1) as usize;
        let density = config.food_density.clamp(0.0, 1.0);
        let mut rng = StdRng::seed_from_u64(config.seed);

        let mut food = vec![0.0f32; (w as usize) * (h as usize)];
        for cell in food.iter_mut() {
            if rng.gen::<f32>() < density {
                *cell = 0.4 + 0.6 * rng.gen::<f32>();
            }
        }

        let max_pop = (config.agents as usize).saturating_mul(4).max(8);
        let mut agents = Vec::with_capacity(config.agents as usize);
        for _ in 0..config.agents {
            agents.push(Agent {
                x: rng.gen_range(0..w),
                y: rng.gen_range(0..h),
                energy: START_ENERGY,
                age: rng.gen_range(0..40),
                max_age: 300 + rng.gen_range(0..120),
                genome: Mlp::random(N_SENSORS, hidden, N_ACTIONS, &mut rng),
            });
        }

        Self {
            config,
            rng,
            w,
            h,
            food,
            agents,
            tick: 0,
            max_pop,
            births: 0,
            deaths: 0,
            histogram: [0; N_ACTIONS],
        }
    }

    pub fn config(&self) -> &LabConfig {
        &self.config
    }

    pub fn tick(&self) -> u32 {
        self.tick
    }

    pub fn population(&self) -> usize {
        self.agents.len()
    }

    pub fn max_population(&self) -> usize {
        self.max_pop
    }

    /// Food currently stored in one cell (0.0 outside the grid).
    pub fn food_at(&self, x: u32, y: u32) -> f32 {
        if x >= self.w || y >= self.h {
            return 0.0;
        }
        self.food[self.cell(x, y)]
    }

    /// Total food across the grid.
    pub fn total_food(&self) -> f32 {
        self.food.iter().sum()
    }

    /// Advances the world by one tick.
    pub fn step(&mut self) {
        self.tick += 1;
        self.regrow_food();

        let mut newborns: Vec<Agent> = Vec::new();
        for idx in 0..self.agents.len() {
            let sensors = self.sensors(idx);
            let (logits, hidden) = self.agents[idx].genome.forward(&sensors);
            let action = sample_action(&logits, &mut self.rng);
            self.histogram[action] += 1;

            let (px, py) = (self.agents[idx].x, self.agents[idx].y);
            let (mut x, mut y) = (px, py);
            let old_energy = self.agents[idx].energy;
            let mut energy = old_energy - METABOLISM;
            match action {
                0 => {
                    y = (py + self.h - 1) % self.h;
                    energy -= MOVE_COST;
                }
                1 => {
                    y = (py + 1) % self.h;
                    energy -= MOVE_COST;
                }
                2 => {
                    x = (px + 1) % self.w;
                    energy -= MOVE_COST;
                }
                3 => {
                    x = (px + self.w - 1) % self.w;
                    energy -= MOVE_COST;
                }
                _ => {
                    let eaten = self.take_food(px, py);
                    energy += eaten * EAT_EFFICIENCY;
                }
            }

            {
                let agent = &mut self.agents[idx];
                agent.x = x;
                agent.y = y;
                agent.energy = energy.min(ENERGY_CAP);
                agent.age += 1;
            }

            if self.config.learning > 0.0 {
                let reward = (self.agents[idx].energy - old_energy).clamp(-1.0, 1.0);
                self.agents[idx]
                    .genome
                    .reinforce(&hidden, action, reward, self.config.learning);
            }

            let died = {
                let agent = &self.agents[idx];
                agent.energy <= 0.0 || agent.age >= agent.max_age
            };
            if died {
                self.agents[idx].energy = -1.0;
                self.deaths += 1;
                continue;
            }

            let can_split = self.agents.len() + newborns.len() < self.max_pop;
            if can_split
                && self.config.evolution
                && self.agents[idx].energy >= REPRO_THRESHOLD
            {
                self.agents[idx].energy -= REPRO_COST;
                let mut genome = self.agents[idx].genome.clone();
                genome.mutate(self.config.mutation, &mut self.rng);
                let (cx, cy) = self.random_adjacent(x, y);
                let max_age = 300 + self.rng.gen_range(0..120);
                newborns.push(Agent {
                    x: cx,
                    y: cy,
                    energy: CHILD_ENERGY,
                    age: 0,
                    max_age,
                    genome,
                });
                self.births += 1;
            }
        }

        self.agents.retain(|a| a.energy > 0.0);
        for child in newborns {
            if self.agents.len() >= self.max_pop {
                break;
            }
            self.agents.push(child);
        }
    }

    /// Metrics for the window ending now. Resets the window counters.
    pub fn snapshot(&mut self) -> Sample {
        let pop = self.agents.len() as u32;
        let inv = if pop > 0 { 1.0 / pop as f32 } else { 0.0 };
        let mut energy = 0.0;
        let mut age = 0u64;
        let mut norm = 0.0;
        for a in &self.agents {
            energy += a.energy.max(0.0);
            age += a.age as u64;
            norm += a.genome.weight_norm();
        }
        let sample = Sample {
            tick: self.tick,
            population: pop,
            mean_energy: energy * inv,
            food: self.total_food(),
            births: self.births,
            deaths: self.deaths,
            mean_age: age as f32 * inv,
            action_histogram: self.histogram,
            mean_weight_norm: norm * inv,
        };
        self.births = 0;
        self.deaths = 0;
        self.histogram = [0; N_ACTIONS];
        sample
    }

    fn regrow_food(&mut self) {
        for cell in self.food.iter_mut() {
            if *cell < FOOD_CAP && self.rng.gen::<f32>() < REGROW_PROB {
                *cell = (*cell + REGROW_AMOUNT).min(FOOD_CAP);
            }
        }
    }

    /// Consumes up to `BITE` food and returns the amount removed.
    fn take_food(&mut self, x: u32, y: u32) -> f32 {
        let idx = self.cell(x, y);
        let available = self.food[idx];
        let eaten = available.min(BITE);
        self.food[idx] = available - eaten;
        eaten
    }

    /// 8 inputs: bias, food here, north/south and east/west food gradients,
    /// normalised energy, normalised age, an internal phase, local food mean.
    fn sensors(&self, idx: usize) -> [f32; N_SENSORS] {
        let agent = &self.agents[idx];
        let (x, y) = (agent.x, agent.y);
        let here = self.food[self.cell(x, y)];
        let north = self.food[self.cell(x, y + self.h - 1)];
        let south = self.food[self.cell(x, (y + 1) % self.h)];
        let east = self.food[self.cell((x + 1) % self.w, y)];
        let west = self.food[self.cell(x + self.w - 1, y)];
        let phase = (self.tick as f32 * 0.08 + idx as f32 * 0.37).sin();
        [
            1.0,
            here,
            (north - south).clamp(-1.0, 1.0),
            (east - west).clamp(-1.0, 1.0),
            (agent.energy / ENERGY_CAP).clamp(0.0, 1.0),
            (agent.age as f32 / agent.max_age.max(1) as f32).clamp(0.0, 1.0),
            phase,
            (north + south + east + west) * 0.25,
        ]
    }

    fn cell(&self, x: u32, y: u32) -> usize {
        (y % self.h) as usize * self.w as usize + (x % self.w) as usize
    }

    fn random_adjacent(&mut self, x: u32, y: u32) -> (u32, u32) {
        match self.rng.gen_range(0..4) {
            0 => (x, (y + self.h - 1) % self.h),
            1 => (x, (y + 1) % self.h),
            2 => ((x + 1) % self.w, y),
            _ => ((x + self.w - 1) % self.w, y),
        }
    }
}

/// Runs a full experiment and returns the sampled metrics.
pub fn run(config: LabConfig) -> LabReport {
    let every = config.report_every.max(1);
    let total = config.ticks;
    let mut world = LabWorld::new(config.clone());
    let mut samples = Vec::with_capacity((total / every) as usize + 2);
    samples.push(world.snapshot());
    for _ in 0..total {
        world.step();
        if world.tick() % every == 0 || world.tick() == total {
            samples.push(world.snapshot());
        }
    }
    LabReport { config, samples }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlp_is_deterministic_and_mutation_changes_weights() {
        let mut a_rng = StdRng::seed_from_u64(11);
        let mut b_rng = StdRng::seed_from_u64(11);
        let a = Mlp::random(N_SENSORS, 6, N_ACTIONS, &mut a_rng);
        let b = Mlp::random(N_SENSORS, 6, N_ACTIONS, &mut b_rng);
        assert_eq!(a, b, "same seed must build the same network");

        let sensors = [0.5, 1.0, -0.25, 0.75, 0.4, 0.1, -0.9, 0.3];
        let logits = a.logits(&sensors);
        assert_eq!(logits.len(), N_ACTIONS);
        assert!(logits.iter().all(|v| v.is_finite()));
        assert_eq!(logits, b.logits(&sensors));
        assert!(a.weight_norm().is_finite() && a.weight_norm() > 0.0);

        let mut mutated = a.clone();
        mutated.mutate(0.5, &mut a_rng);
        assert_ne!(mutated, a, "mutation must alter at least one weight");
        assert!(mutated.logits(&sensors).iter().all(|v| v.is_finite()));
    }

    #[test]
    fn softmax_sampling_stays_in_range() {
        let mut rng = StdRng::seed_from_u64(3);
        // Heavy bias towards "eat" should dominate, but never leave the range.
        let mut hits = [0u32; N_ACTIONS];
        for _ in 0..500 {
            let a = sample_action(&[0.0, 0.0, 0.0, 0.0, 20.0], &mut rng);
            assert!(a < N_ACTIONS);
            hits[a] += 1;
        }
        assert!(hits[4] > 450, "eat should dominate strong eat logits: {hits:?}");
        assert_eq!(sample_action(&[], &mut rng), N_ACTIONS - 1);
    }

    #[test]
    fn food_and_agents_stay_bounded() {
        let config = LabConfig {
            seed: 99,
            width: 16,
            height: 16,
            agents: 24,
            ticks: 120,
            food_density: 0.6,
            mutation: 0.2,
            hidden: 5,
            report_every: 10,
            ..Default::default()
        };
        let mut world = LabWorld::new(config);
        for _ in 0..120 {
            world.step();
        }
        assert!(world.population() <= world.max_population());
        assert!(world.total_food() >= 0.0);
        for y in 0..16 {
            for x in 0..16 {
                let f = world.food_at(x, y);
                assert!((0.0..=FOOD_CAP + 1e-6).contains(&f), "food {f} at {x},{y}");
            }
        }
    }

    #[test]
    fn eating_moves_food_into_energy() {
        let config = LabConfig {
            seed: 5,
            width: 8,
            height: 8,
            agents: 1,
            ticks: 0,
            ..Default::default()
        };
        let mut world = LabWorld::new(config);
        // Seed a known cell and consume it directly.
        let seeded = world.cell(3, 3);
        world.food[seeded] = FOOD_CAP;
        let eaten = world.take_food(3, 3);
        assert!((eaten - BITE).abs() < 1e-6, "eaten {eaten}");
        assert!((world.food_at(3, 3) - (FOOD_CAP - BITE)).abs() < 1e-6);
        // Empty cell yields nothing and stays clamped at zero.
        let empty = world.take_food(0, 0);
        assert!(empty >= 0.0 && world.food_at(0, 0) >= 0.0);
    }

    #[test]
    fn learning_and_evolution_toggles_change_dynamics() {
        let base = LabConfig {
            seed: 3,
            width: 12,
            height: 12,
            agents: 6,
            ticks: 40,
            mutation: 0.1,
            hidden: 4,
            report_every: 10,
            ..Default::default()
        };
        let evolution_only = run(base.clone());

        let mut learning = base.clone();
        learning.learning = 0.05;
        let learned = run(learning);
        assert_ne!(
            evolution_only, learned,
            "lifetime learning must change the trajectory"
        );

        let mut frozen = base;
        frozen.evolution = false;
        let no_evolution = run(frozen);
        let births: u32 = no_evolution.samples.iter().map(|s| s.births).sum();
        assert_eq!(births, 0, "evolution=false must not create offspring");
    }

    #[test]
    #[ignore = "long-running Phase 0 smoke experiment; run with --ignored"]
    fn lab_run_smoke() {
        let config = LabConfig {
            seed: 42,
            agents: 200,
            ticks: 500,
            ..Default::default()
        };
        let started = std::time::Instant::now();
        let first = run(config.clone());
        let second = run(config.clone());
        assert_eq!(first, second, "lab run must be deterministic for a seed");

        let last = first.last().expect("at least one sample").clone();
        println!(
            "lab_run_smoke: {:?} ({} samples, {:.2}s)",
            last,
            first.samples.len(),
            started.elapsed().as_secs_f32()
        );

        assert!(last.population > 0, "population died out: {last:?}");
        assert!(
            last.population as usize <= config.agents as usize * 4,
            "population exceeded its bound: {last:?}"
        );
        assert!(last.mean_energy.is_finite() && last.mean_energy >= 0.0);
        assert!(last.food.is_finite() && last.food >= 0.0);
        assert!(last.mean_age.is_finite() && last.mean_weight_norm.is_finite());
        assert!(first.samples.len() >= 2);

        let dir = std::env::temp_dir().join(format!("genesis_lab_smoke_{}", std::process::id()));
        let path = first.write_csv(&dir).expect("write lab csv");
        let text = fs::read_to_string(&path).expect("read lab csv");
        assert_eq!(
            text.lines().count(),
            first.samples.len() + 1,
            "csv must have a header plus one row per sample"
        );
        println!("lab_run_smoke: csv = {}", path.display());
    }
}
