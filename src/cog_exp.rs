//! Cognitive A/B experiments: does language, culture or tool use help?
//!
//! There is no integrated `cog_core` on this branch, so this module composes
//! the three mechanism labs directly in one shared "village" simulation:
//!
//! * **Language** uses [`crate::lab_signaling::SignalingAgent`] pairs. Each
//!   generation every agent receives one signal about a task category from a
//!   random partner. A correctly decoded signal raises the agent's effective
//!   skill for that generation. Sender and receiver both update their tables
//!   from the outcome, and children inherit their parent's table, so a shared
//!   code can ratchet up over generations. Reported accuracy and mutual
//!   information are measured from those actual signals.
//! * **Culture** uses [`crate::lab_culture::teaching_fidelity`] and
//!   [`crate::lab_culture::imitate`]. Teachers are picked by a small skill
//!   tournament; learners move toward the teacher by the lab's fidelity.
//!   Children inherit a larger fraction of parental skill when culture is on.
//! * **Tools** uses [`crate::lab_tools::Task`] and [`crate::lab_tools::Tool`].
//!   Each agent attempts one tool-kind task and one bare control task per
//!   generation with the same skill and difficulty, so the tool advantage is
//!   measured within the same agent.
//!
//! Energy, reproduction and starvation are shared by every arm. Arms differ
//! only in which switches are enabled, and all arms use the same seed with
//! stream-separated RNGs, so A/B comparisons are paired by seed.
//!
//! # Honest scope
//!
//! This is a *model*: the coupling coefficients (a decoded signal is worth
//! `+0.10` skill for one generation, teaching uses the lab's fidelity, a tool
//! adds the lab's task bonus) are design choices. The experiment measures
//! whether the implemented mechanisms move population, energy, skill and their
//! own task metrics, not a universal claim about language or culture. Numbers
//! written to `lab_out/cog/` come from the runs below; nothing is hard-coded.

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

use crate::lab_culture::{imitate, teaching_fidelity};
use crate::lab_metrics::{self, Metric, RunReport, Sample, Stats};
use crate::lab_signaling::{self, Category, Referent, SignalingAgent};
use crate::lab_stats;
use crate::lab_tools::{LabRng, Task, Tool, ToolKind};

// ---------------------------------------------------------------------------
// Variants
// ---------------------------------------------------------------------------

/// One experimental arm. Every arm runs the same village; only the mechanism
/// switches differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CogVariant {
    /// Individual learning only.
    Baseline,
    /// Baseline plus referential signaling.
    Language,
    /// Baseline plus teaching / vertical transmission.
    Culture,
    /// Baseline plus tool-assisted foraging.
    Tools,
    /// All three mechanisms enabled.
    All,
}

impl CogVariant {
    /// Every arm, baseline first.
    pub const ALL: [CogVariant; 5] = [
        CogVariant::Baseline,
        CogVariant::Language,
        CogVariant::Culture,
        CogVariant::Tools,
        CogVariant::All,
    ];

    /// Stable label used in file paths and JSON.
    pub const fn label(self) -> &'static str {
        match self {
            CogVariant::Baseline => "baseline",
            CogVariant::Language => "language",
            CogVariant::Culture => "culture",
            CogVariant::Tools => "tools",
            CogVariant::All => "all",
        }
    }

    /// Mechanism switches for this arm.
    pub const fn features(self) -> Features {
        match self {
            CogVariant::Baseline => Features {
                language: false,
                culture: false,
                tools: false,
            },
            CogVariant::Language => Features {
                language: true,
                culture: false,
                tools: false,
            },
            CogVariant::Culture => Features {
                language: false,
                culture: true,
                tools: false,
            },
            CogVariant::Tools => Features {
                language: false,
                culture: false,
                tools: true,
            },
            CogVariant::All => Features {
                language: true,
                culture: true,
                tools: true,
            },
        }
    }

    /// Inverse of [`Self::label`].
    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|v| v.label() == label)
    }
}

/// Which cognitive mechanisms an arm enables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Features {
    pub language: bool,
    pub culture: bool,
    pub tools: bool,
}

impl Features {
    pub const fn any(self) -> bool {
        self.language || self.culture || self.tools
    }

    pub const fn all(self) -> bool {
        self.language && self.culture && self.tools
    }
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Simulation and sweep parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct CogConfig {
    /// Human-readable preset name; output always lands in `lab_out/cog`.
    pub name: String,
    /// Seeds. Every arm runs every seed.
    pub seeds: Vec<u64>,
    /// Generations per run.
    pub generations: u32,
    /// Founding population.
    pub agents: usize,
    /// Hard population cap.
    pub cap: usize,
}

impl Default for CogConfig {
    fn default() -> Self {
        Self {
            name: "tiny".to_string(),
            seeds: vec![1, 2, 3],
            generations: 24,
            agents: 32,
            cap: 192,
        }
    }
}

impl CogConfig {
    /// A config with the given seeds and otherwise default sizes.
    pub fn new(name: impl Into<String>, seeds: Vec<u64>) -> Self {
        Self {
            name: name.into(),
            seeds,
            ..Self::default()
        }
    }

    /// Clamp hostile values into a bounded, deterministic range.
    pub fn sanitized(&self) -> Self {
        let mut seeds = self.seeds.clone();
        seeds.sort_unstable();
        seeds.dedup();
        if seeds.is_empty() {
            seeds.push(1);
        }
        let cap = self.cap.clamp(8, 512);
        let agents = self.agents.clamp(2, cap);
        Self {
            name: if self.name.trim().is_empty() {
                "cog".to_string()
            } else {
                self.name.clone()
            },
            seeds,
            generations: self.generations.clamp(1, 200),
            agents,
            cap,
        }
    }
}

/// Named presets for `scripts/cog_experiment.ps1`.
pub fn preset(name: &str) -> Option<CogConfig> {
    let seeds: Vec<u64> = match name {
        "micro" => vec![1, 2],
        "tiny" => vec![1, 2, 3],
        "baseline" => (1..=6).collect(),
        _ => return None,
    };
    let mut config = CogConfig::new(name, seeds);
    match name {
        "micro" => {
            config.generations = 14;
            config.agents = 20;
            config.cap = 120;
        }
        "tiny" => {
            config.generations = 24;
            config.agents = 32;
            config.cap = 192;
        }
        "baseline" => {
            config.generations = 32;
            config.agents = 48;
            config.cap = 256;
        }
        _ => unreachable!("preset name matched above"),
    }
    Some(config)
}

/// Preset names accepted by [`preset`].
pub const PRESETS: [&str; 3] = ["micro", "tiny", "baseline"];

/// Parses `--config NAME` or a bare positional name.
pub fn config_name_from_args<I>(args: I) -> Option<String>
where
    I: IntoIterator<Item = String>,
{
    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        if arg == "--config" {
            return it.next();
        }
        if !arg.starts_with('-') {
            return Some(arg);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Village mechanics
// ---------------------------------------------------------------------------

const START_ENERGY: f32 = 0.9;
const MAX_ENERGY: f32 = 2.5;
const METABOLISM: f32 = 0.10;
const FORAGE_YIELD: f32 = 0.55;
const CROWDING: f32 = 0.90;
const TASK_DIFFICULTY: f32 = 0.35;
const REPRO_THRESHOLD: f32 = 1.25;
const REPRO_COST: f32 = 0.60;
const CHILD_ENERGY: f32 = 0.50;
const SKILL_SUCCESS_GAIN: f32 = 0.030;
const SKILL_FAILURE_GAIN: f32 = 0.005;
const MAX_SKILL: f32 = 1.0;

const TEACH_RELATIONSHIP: f32 = 0.55;
const TEACH_JITTER: f32 = 0.005;

const LANGUAGE_REFERENTS: usize = 8;
const LANGUAGE_VARIANTS: usize = 2;
const LANGUAGE_RATE: f32 = 0.25;
const LANGUAGE_EXPLORATION: f32 = 0.12;
const LANGUAGE_BONUS: f32 = 0.10;

const TOOL_WEAR: f32 = 5.0;
const TOOL_REPAIR: f32 = 12.0;
const TOOL_REPAIR_COST: f32 = 0.03;

const STREAM_INIT: u64 = 0xC06_0001;
const STREAM_FORAGE: u64 = 0xC06_0002;
const STREAM_CULTURE: u64 = 0xC06_0003;
const STREAM_SIGNAL: u64 = 0xC06_0004;
const STREAM_ORDER: u64 = 0xC06_0005;
const STREAM_INHERIT: u64 = 0xC06_0006;
const SIGNAL_SEED_SALT: u64 = 0x5EED_C06;

struct Villager {
    id: u64,
    energy: f32,
    age: u32,
    max_age: u32,
    skill: f32,
    tool: Option<Tool>,
    signal: Option<SignalingAgent>,
}

#[derive(Default)]
struct LanguageTally {
    signals: u64,
    correct: u64,
    counts: [[u32; LANGUAGE_REFERENTS]; LANGUAGE_REFERENTS],
}

impl LanguageTally {
    fn observe(&mut self, referent: Referent, guess: Referent, correct: bool) {
        let x = referent.index(LANGUAGE_VARIANTS).min(LANGUAGE_REFERENTS - 1);
        let y = guess.index(LANGUAGE_VARIANTS).min(LANGUAGE_REFERENTS - 1);
        self.counts[x][y] = self.counts[x][y].saturating_add(1);
        self.signals += 1;
        if correct {
            self.correct += 1;
        }
    }

    fn accuracy(&self) -> f32 {
        if self.signals == 0 {
            0.0
        } else {
            self.correct as f32 / self.signals as f32
        }
    }

    /// Plug-in mutual information `I(referent; guess)` in bits.
    fn mutual_information(&self) -> f32 {
        let total: f64 = self
            .counts
            .iter()
            .flat_map(|row| row.iter())
            .map(|&c| f64::from(c))
            .sum();
        if total <= 0.0 {
            return 0.0;
        }
        let mut row_totals = [0.0f64; LANGUAGE_REFERENTS];
        let mut col_totals = [0.0f64; LANGUAGE_REFERENTS];
        for x in 0..LANGUAGE_REFERENTS {
            for y in 0..LANGUAGE_REFERENTS {
                let c = f64::from(self.counts[x][y]);
                row_totals[x] += c;
                col_totals[y] += c;
            }
        }
        let mut mi = 0.0f64;
        for x in 0..LANGUAGE_REFERENTS {
            for y in 0..LANGUAGE_REFERENTS {
                let c = f64::from(self.counts[x][y]);
                if c <= 0.0 {
                    continue;
                }
                let pxy = c / total;
                let px = row_totals[x] / total;
                let py = col_totals[y] / total;
                mi += pxy * (pxy / (px * py)).log2();
            }
        }
        (mi.max(0.0)) as f32
    }
}

#[derive(Default)]
struct CultureTally {
    transmissions: u64,
    fidelity_sum: f64,
    gain_sum: f64,
}

impl CultureTally {
    fn mean_fidelity(&self) -> f32 {
        if self.transmissions == 0 {
            0.0
        } else {
            (self.fidelity_sum / self.transmissions as f64) as f32
        }
    }
}

/// Metrics for one (variant, seed) cell.
#[derive(Clone, Debug, PartialEq)]
pub struct CogMetrics {
    pub seed: u64,
    pub variant: String,
    pub final_population: u32,
    pub peak_population: u32,
    pub final_mean_energy: f32,
    pub births: u64,
    pub deaths: u64,
    pub extinct: bool,
    pub mean_skill: f32,
    pub best_skill: f32,
    pub skill_gain: f32,
    pub learning_delta: f32,
    pub language_accuracy: f32,
    pub language_mi_bits: f32,
    pub language_signals: u64,
    pub culture_level: f32,
    pub culture_transmissions: u64,
    pub culture_fidelity: f32,
    pub culture_gain: f32,
    pub tool_success_rate: f32,
    pub bare_success_rate: f32,
    pub tool_advantage: f32,
    pub tool_uses: u64,
}

/// A cell's metrics plus the per-generation sample series used by
/// [`crate::lab_metrics`] and [`crate::lab_stats`].
#[derive(Clone, Debug, PartialEq)]
pub struct CogRun {
    pub metrics: CogMetrics,
    pub report: RunReport,
}

/// Runs one (variant, seed) cell without writing files.
pub fn run_cell(config: &CogConfig, variant: CogVariant, seed: u64) -> CogRun {
    let config = config.sanitized();
    let features = variant.features();
    let generations = config.generations;
    let cap = config.cap;

    let mut init_rng = LabRng::with_stream(seed, STREAM_INIT);
    let mut forage_rng = LabRng::with_stream(seed, STREAM_FORAGE);
    let mut culture_rng = LabRng::with_stream(seed, STREAM_CULTURE);
    let mut order_rng = LabRng::with_stream(seed, STREAM_ORDER);
    let mut inherit_rng = LabRng::with_stream(seed, STREAM_INHERIT);
    let mut signal_rng = lab_signaling::Rng::new(seed ^ SIGNAL_SEED_SALT);
    let mut language = if features.language {
        Some(LanguageTally::default())
    } else {
        None
    };
    let mut culture = CultureTally::default();

    let mut villagers: Vec<Villager> = (0..config.agents)
        .map(|i| {
            let id = i as u64;
            Villager {
                id,
                energy: START_ENERGY,
                age: init_rng.index(3) as u32,
                max_age: 16 + init_rng.index(9) as u32,
                skill: 0.12 + 0.10 * init_rng.unit(),
                tool: if features.tools {
                    let kind = ToolKind::ALL[i % ToolKind::ALL.len()];
                    Some(Tool::new(id, kind, 0.5 + 0.4 * init_rng.unit()))
                } else {
                    None
                },
                signal: if features.language {
                    Some(SignalingAgent::newborn(
                        LANGUAGE_VARIANTS,
                        0.05,
                        &mut signal_rng,
                    ))
                } else {
                    None
                },
            }
        })
        .collect();
    let initial_skill = mean(villagers.iter().map(|v| v.skill));
    let mut next_id = villagers.len() as u64;

    let mut samples = Vec::with_capacity(generations as usize);
    let mut births = 0u64;
    let mut deaths = 0u64;
    let mut tool_attempts = 0u64;
    let mut tool_successes = 0u64;
    let mut bare_attempts = 0u64;
    let mut bare_successes = 0u64;
    let mut tool_uses = 0u64;

    for generation in 0..generations {
        if villagers.is_empty() {
            break;
        }
        let pop = villagers.len();
        let order = shuffled(pop, &mut order_rng);
        let mut informed = vec![false; pop];

        // Language: one decoded signal per agent, learned by both partners.
        let mut generation_correct = 0u64;
        if let (true, Some(tally)) = (features.language, language.as_mut()) {
            for &i in &order {
                let mut sender = signal_rng.below(pop - 1);
                if sender >= i {
                    sender += 1;
                }
                let category = Category::from_index((villagers[i].id as usize) % 4);
                let referent = Referent {
                    category,
                    variant: 0,
                };
                let symbol = match villagers[sender].signal.as_ref() {
                    Some(agent) => agent.produce(referent, LANGUAGE_EXPLORATION, &mut signal_rng),
                    None => continue,
                };
                let guess = match villagers[i].signal.as_ref() {
                    Some(agent) => agent.interpret(symbol),
                    None => continue,
                };
                let correct = guess == referent;
                let reward = if correct { 1.0 } else { 0.0 };
                if let Some(agent) = villagers[sender].signal.as_mut() {
                    agent.learn_sender(referent, symbol, reward, LANGUAGE_RATE);
                }
                if let Some(agent) = villagers[i].signal.as_mut() {
                    agent.learn_receiver(referent, symbol, LANGUAGE_RATE);
                }
                tally.observe(referent, guess, correct);
                informed[i] = correct;
                if correct {
                    generation_correct += 1;
                }
            }
        }

        let mut newborns = Vec::new();
        let mut generation_tool_uses = 0u64;
        let mut generation_successes = 0u64;
        let mut generation_attempts = 0u64;
        let births_before = births;
        let deaths_before = deaths;

        for &i in &order {
            if villagers[i].energy <= 0.0 {
                continue;
            }
            let attempt_skill = if features.language && informed[i] {
                (villagers[i].skill + LANGUAGE_BONUS).min(MAX_SKILL)
            } else {
                villagers[i].skill
            };

            villagers[i].energy = (villagers[i].energy - METABOLISM).clamp(0.0, MAX_ENERGY);

            // Repair a broken tool when there is spare energy.
            let can_repair = villagers[i].energy > 0.9;
            let mut repaired = false;
            if features.tools {
                if let Some(tool) = villagers[i].tool.as_mut() {
                    if tool.is_broken() && can_repair {
                        tool.repair(TOOL_REPAIR);
                        repaired = true;
                    }
                }
            }
            if repaired {
                villagers[i].energy = (villagers[i].energy - TOOL_REPAIR_COST).max(0.0);
            }

            let id = villagers[i].id;
            let tool_kind = ToolKind::ALL[(id as usize) % ToolKind::ALL.len()];
            let bare_kind = ToolKind::ALL[((id as usize) + 1) % ToolKind::ALL.len()];
            let tool_task = Task::new(tool_kind, TASK_DIFFICULTY);
            let bare_task = Task::new(bare_kind, TASK_DIFFICULTY);

            let mut tool_chance = tool_task.bare_chance(attempt_skill);
            if features.tools {
                if let Some(tool) = villagers[i].tool.as_mut() {
                    if tool.kind == tool_kind && tool.is_usable() {
                        tool_chance = tool_task.success_chance(attempt_skill, Some(tool));
                        tool.wear(TOOL_WEAR);
                        tool_uses += 1;
                        generation_tool_uses += 1;
                    }
                }
            }
            let tool_success = forage_rng.unit() < tool_chance;
            tool_attempts += 1;
            if tool_success {
                tool_successes += 1;
            }

            let bare_chance = bare_task.bare_chance(attempt_skill);
            let bare_success = forage_rng.unit() < bare_chance;
            bare_attempts += 1;
            if bare_success {
                bare_successes += 1;
            }

            let successes = u32::from(tool_success) + u32::from(bare_success);
            generation_attempts += 2;
            generation_successes += u64::from(successes);
            let crowd = (pop as f32 / cap as f32).clamp(0.0, 1.0);
            let yield_per_success = FORAGE_YIELD * (1.0 - CROWDING * crowd);
            villagers[i].energy =
                (villagers[i].energy + yield_per_success * successes as f32).min(MAX_ENERGY);

            let gain = if successes > 0 {
                SKILL_SUCCESS_GAIN
            } else {
                SKILL_FAILURE_GAIN
            };
            villagers[i].skill =
                (villagers[i].skill + gain * (1.0 - villagers[i].skill)).min(MAX_SKILL);

            // Reproduction: one child per parent per generation at most.
            let room = pop + newborns.len() < cap;
            if villagers[i].energy > REPRO_THRESHOLD && room {
                villagers[i].energy -= REPRO_COST;
                let child = make_child(&villagers[i], &mut inherit_rng, features, next_id);
                next_id += 1;
                newborns.push(child);
                births += 1;
            }
        }

        // Culture: peer teaching from a skill tournament.
        let mut generation_teachings = 0u64;
        if features.culture {
            for &i in &order {
                if pop < 2 {
                    break;
                }
                let mut teacher = culture_rng.index(pop - 1);
                if teacher >= i {
                    teacher += 1;
                }
                for _ in 0..2 {
                    let mut candidate = culture_rng.index(pop - 1);
                    if candidate >= i {
                        candidate += 1;
                    }
                    if villagers[candidate].skill > villagers[teacher].skill {
                        teacher = candidate;
                    }
                }
                let teacher_skill = villagers[teacher].skill;
                let learner_skill = villagers[i].skill;
                if teacher_skill <= learner_skill + 1e-4 {
                    continue;
                }
                let fidelity = teaching_fidelity(teacher_skill, learner_skill, TEACH_RELATIONSHIP);
                let after = imitate(learner_skill, teacher_skill, fidelity, TEACH_JITTER);
                if after > learner_skill + 1e-5 {
                    villagers[i].skill = after.min(MAX_SKILL);
                    culture.transmissions += 1;
                    culture.fidelity_sum += f64::from(fidelity);
                    culture.gain_sum += f64::from(after - learner_skill);
                    generation_teachings += 1;
                }
            }
        }

        // Ageing, starvation and deaths.
        for villager in villagers.iter_mut() {
            villager.age = villager.age.saturating_add(1);
        }
        let before_deaths = villagers.len();
        villagers.retain(|v| v.energy > 0.0 && v.age < v.max_age);
        deaths += (before_deaths - villagers.len()) as u64;
        villagers.extend(newborns);

        let population = villagers.len();
        let mean_energy = mean(villagers.iter().map(|v| v.energy));
        let mean_skill = mean(villagers.iter().map(|v| v.skill));
        let best_skill = villagers
            .iter()
            .map(|v| v.skill)
            .fold(0.0f32, f32::max);
        let mean_age = mean(villagers.iter().map(|v| v.age as f32));
        let mean_tool_condition = mean(
            villagers
                .iter()
                .filter_map(|v| v.tool.as_ref())
                .map(Tool::condition),
        );
        let skill_std = std_dev(villagers.iter().map(|v| v.skill), mean_skill);
        let sample = Sample {
            tick: generation + 1,
            population: population as u32,
            mean_energy,
            food: mean_skill,
            births: (births - births_before).min(u64::from(u32::MAX)) as u32,
            deaths: (deaths - deaths_before).min(u64::from(u32::MAX)) as u32,
            mean_age,
            action_histogram: [
                generation_successes.min(u64::from(u32::MAX)) as u32,
                generation_attempts
                    .saturating_sub(generation_successes)
                    .min(u64::from(u32::MAX)) as u32,
                generation_teachings.min(u64::from(u32::MAX)) as u32,
                generation_tool_uses.min(u64::from(u32::MAX)) as u32,
                generation_correct.min(u64::from(u32::MAX)) as u32,
            ],
            mean_weight_norm: mean_tool_condition,
            diversity: skill_std.clamp(0.0, 1.0),
            extinct: population == 0,
        };
        samples.push(sample);
        if population == 0 {
            break;
        }
    }

    let report = RunReport::new(variant.label(), seed, samples);
    let final_population = report.final_population();
    let final_mean_energy = report.final_mean_energy();
    let learning_delta = report.learning_delta();
    let peak_population = report
        .samples
        .iter()
        .map(|s| s.population)
        .max()
        .unwrap_or(0);
    let final_skill = mean(villagers.iter().map(|v| v.skill));
    let best_skill = villagers
        .iter()
        .map(|v| v.skill)
        .fold(0.0f32, f32::max);
    let language_accuracy = language.as_ref().map_or(0.0, LanguageTally::accuracy);
    let language_mi_bits = language.as_ref().map_or(0.0, LanguageTally::mutual_information);
    let language_signals = language.as_ref().map_or(0, |t| t.signals);

    let metrics = CogMetrics {
        seed,
        variant: variant.label().to_string(),
        final_population,
        peak_population,
        final_mean_energy,
        births,
        deaths,
        extinct: report.is_extinct(),
        mean_skill: final_skill,
        best_skill,
        skill_gain: final_skill - initial_skill,
        learning_delta,
        language_accuracy,
        language_mi_bits,
        language_signals,
        culture_level: best_skill,
        culture_transmissions: culture.transmissions,
        culture_fidelity: culture.mean_fidelity(),
        culture_gain: culture.gain_sum as f32,
        tool_success_rate: rate(tool_successes, tool_attempts),
        bare_success_rate: rate(bare_successes, bare_attempts),
        tool_advantage: rate(tool_successes, tool_attempts) - rate(bare_successes, bare_attempts),
        tool_uses,
    };

    CogRun { metrics, report }
}

fn make_child(parent: &Villager, rng: &mut LabRng, features: Features, id: u64) -> Villager {
    let carry = if features.culture { 0.90 } else { 0.72 };
    let skill = (parent.skill * carry + 0.01 * rng.signed()).clamp(0.0, MAX_SKILL);
    Villager {
        id,
        energy: CHILD_ENERGY,
        age: 0,
        max_age: 16 + rng.index(9) as u32,
        skill,
        tool: if features.tools {
            parent
                .tool
                .map(|tool| Tool::new(id, tool.kind, (tool.effectiveness * 0.92).min(1.0)))
        } else {
            None
        },
        signal: if features.language {
            parent.signal.clone()
        } else {
            None
        },
    }
}

fn shuffled(len: usize, rng: &mut LabRng) -> Vec<usize> {
    let mut order: Vec<usize> = (0..len).collect();
    for i in (1..len).rev() {
        let j = rng.index(i + 1);
        order.swap(i, j);
    }
    order
}

fn mean(values: impl Iterator<Item = f32>) -> f32 {
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for v in values {
        if v.is_finite() {
            sum += f64::from(v);
            n += 1;
        }
    }
    if n == 0 {
        0.0
    } else {
        (sum / n as f64) as f32
    }
}

fn std_dev(values: impl Iterator<Item = f32>, mean: f32) -> f32 {
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for v in values {
        if v.is_finite() {
            let d = f64::from(v - mean);
            sum += d * d;
            n += 1;
        }
    }
    if n == 0 {
        0.0
    } else {
        (sum / n as f64).sqrt() as f32
    }
}

fn rate(num: u64, den: u64) -> f32 {
    if den == 0 {
        0.0
    } else {
        num as f32 / den as f32
    }
}

// ---------------------------------------------------------------------------
// Aggregation
// ---------------------------------------------------------------------------

/// Cross-seed aggregate for one arm.
#[derive(Clone, Debug, PartialEq)]
pub struct CogAggregate {
    pub variant: String,
    pub runs: usize,
    /// Population/energy aggregation produced by [`crate::lab_metrics::summarize`].
    pub metrics: lab_metrics::Summary,
    pub final_population: Stats,
    pub final_mean_energy: Stats,
    pub learning_delta: Stats,
    pub mean_skill: Stats,
    pub culture_level: Stats,
    pub language_accuracy: Stats,
    pub language_mi: Stats,
    pub culture_transmissions: Stats,
    pub tool_success: Stats,
    pub tool_advantage: Stats,
    pub extinctions: usize,
}

impl CogAggregate {
    fn from_runs(variant: CogVariant, runs: &[CogRun]) -> Self {
        let f = |pick: fn(&CogMetrics) -> f32| -> Vec<f32> {
            runs.iter().map(|r| pick(&r.metrics)).collect()
        };
        // Use the shared metrics module for population/energy/extinction, then
        // layer the cognitive scalars on top.
        let reports: Vec<RunReport> = runs.iter().map(|r| r.report.clone()).collect();
        let metrics = lab_metrics::summarize(&reports);
        let mut learning_delta = Stats::from_values(f(|m| m.learning_delta));
        learning_delta.mean = metrics.learning_delta;
        Self {
            variant: variant.label().to_string(),
            runs: runs.len(),
            final_population: metrics.final_population,
            final_mean_energy: Stats::from_values(f(|m| m.final_mean_energy)),
            learning_delta,
            mean_skill: Stats::from_values(f(|m| m.mean_skill)),
            culture_level: Stats::from_values(f(|m| m.culture_level)),
            language_accuracy: Stats::from_values(f(|m| m.language_accuracy)),
            language_mi: Stats::from_values(f(|m| m.language_mi_bits)),
            culture_transmissions: Stats::from_values(f(|m| m.culture_transmissions as f32)),
            tool_success: Stats::from_values(f(|m| m.tool_success_rate)),
            tool_advantage: Stats::from_values(f(|m| m.tool_advantage)),
            extinctions: runs.iter().filter(|r| r.metrics.extinct).count(),
            metrics,
        }
    }
}

/// One paired A/B row: variant B minus baseline A.
#[derive(Clone, Debug, PartialEq)]
pub struct AbRow {
    pub variant: String,
    pub metric: String,
    pub a_mean: f32,
    pub b_mean: f32,
    pub delta: f32,
    pub ci_lo: f32,
    pub ci_hi: f32,
    pub effect: f32,
    pub significant: bool,
}

impl AbRow {
    pub fn describe(&self) -> String {
        format!(
            "{} on {}: {:+.4} [95% CI {:+.4}, {:+.4}], d={:+.2}{}",
            self.variant,
            self.metric,
            self.delta,
            self.ci_lo,
            self.ci_hi,
            self.effect,
            if self.significant { " *" } else { "" }
        )
    }
}

fn core_ab(a: &[RunReport], b: &[RunReport], metric: Metric, variant: &str) -> AbRow {
    let cmp = lab_stats::paired_compare(a, b, metric);
    AbRow {
        variant: variant.to_string(),
        metric: cmp.metric.to_string(),
        a_mean: cmp.a_mean,
        b_mean: cmp.b_mean,
        delta: cmp.delta,
        ci_lo: cmp.ci.0,
        ci_hi: cmp.ci.1,
        effect: cmp.effect,
        significant: cmp.significant,
    }
}

#[allow(clippy::too_many_arguments)]
fn custom_ab(
    variant: &str,
    metric: &str,
    a_values: &[f32],
    b_values: &[f32],
) -> AbRow {
    let n = a_values.len().min(b_values.len());
    let diffs: Vec<f32> = (0..n).map(|i| b_values[i] - a_values[i]).collect();
    let (delta, ci_lo, ci_hi) = lab_stats::bootstrap_ci(
        &diffs,
        lab_stats::DEFAULT_RESAMPLES,
        lab_stats::DEFAULT_SEED,
    );
    let a_mean = mean(a_values.iter().copied());
    let b_mean = mean(b_values.iter().copied());
    AbRow {
        variant: variant.to_string(),
        metric: metric.to_string(),
        a_mean,
        b_mean,
        delta,
        ci_lo,
        ci_hi,
        effect: lab_stats::effect_size(a_values, b_values),
        significant: n >= 2 && (ci_lo > 0.0 || ci_hi < 0.0),
    }
}

fn build_ab(baseline: &[CogRun], other: &[CogRun], variant: &str) -> Vec<AbRow> {
    let a_reports: Vec<RunReport> = baseline.iter().map(|r| r.report.clone()).collect();
    let b_reports: Vec<RunReport> = other.iter().map(|r| r.report.clone()).collect();
    let pick = |runs: &[CogRun], pick: fn(&CogMetrics) -> f32| -> Vec<f32> {
        runs.iter().map(|r| pick(&r.metrics)).collect()
    };
    let mut rows = vec![
        core_ab(
            &a_reports,
            &b_reports,
            Metric::FinalPopulation,
            variant,
        ),
        core_ab(&a_reports, &b_reports, Metric::MeanEnergy, variant),
        core_ab(&a_reports, &b_reports, Metric::LearningDelta, variant),
    ];
    rows.push(custom_ab(
        variant,
        "mean_skill",
        &pick(baseline, |m| m.mean_skill),
        &pick(other, |m| m.mean_skill),
    ));
    rows.push(custom_ab(
        variant,
        "culture_level",
        &pick(baseline, |m| m.culture_level),
        &pick(other, |m| m.culture_level),
    ));
    rows.push(custom_ab(
        variant,
        "language_accuracy",
        &pick(baseline, |m| m.language_accuracy),
        &pick(other, |m| m.language_accuracy),
    ));
    rows.push(custom_ab(
        variant,
        "language_mi_bits",
        &pick(baseline, |m| m.language_mi_bits),
        &pick(other, |m| m.language_mi_bits),
    ));
    rows.push(custom_ab(
        variant,
        "culture_transmissions",
        &pick(baseline, |m| m.culture_transmissions as f32),
        &pick(other, |m| m.culture_transmissions as f32),
    ));
    rows.push(custom_ab(
        variant,
        "tool_success_rate",
        &pick(baseline, |m| m.tool_success_rate),
        &pick(other, |m| m.tool_success_rate),
    ));
    rows.push(custom_ab(
        variant,
        "tool_advantage",
        &pick(baseline, |m| m.tool_advantage),
        &pick(other, |m| m.tool_advantage),
    ));
    rows
}

// ---------------------------------------------------------------------------
// Experiment driver and reports
// ---------------------------------------------------------------------------

/// Full sweep output.
#[derive(Clone, Debug, PartialEq)]
pub struct CogReport {
    pub name: String,
    pub output: String,
    pub summary_path: String,
    pub report_path: String,
    pub seeds: Vec<u64>,
    pub generations: u32,
    pub agents: usize,
    pub variants: Vec<CogAggregate>,
    pub ab: Vec<AbRow>,
}

impl CogReport {
    /// Markdown report with the measured numbers and an explicit scope note.
    pub fn to_markdown(&self) -> String {
        let mut out = String::with_capacity(8_192);
        let _ = writeln!(out, "# Cognitive A/B experiments");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "Preset `{}`: {} seeds x {} arms, {} generations, {} founders.",
            self.name,
            self.seeds.len(),
            self.variants.len(),
            self.generations,
            self.agents
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "> `cog_core` is not present on this branch. This sweep composes \
             `lab_signaling`, `lab_culture` and `lab_tools` directly in one \
             shared energy/reproduction village; see `src/cog_exp.rs` for the \
             coupling and its limits."
        );
        let _ = writeln!(out);

        let _ = writeln!(out, "## Variant totals (mean across seeds)");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Variant | Pop | Energy | Skill | Lang acc | MI (bits) | Culture lvl | Teach | Tool succ | Tool adv | Learn delta | Extinct |"
        );
        let _ = writeln!(
            out,
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        );
        for v in &self.variants {
            let _ = writeln!(
                out,
                "| {} | {:.1} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.1} | {:.3} | {:+.3} | {:+.4} | {}/{} |",
                v.variant,
                v.final_population.mean,
                v.final_mean_energy.mean,
                v.mean_skill.mean,
                v.language_accuracy.mean,
                v.language_mi.mean,
                v.culture_level.mean,
                v.culture_transmissions.mean,
                v.tool_success.mean,
                v.tool_advantage.mean,
                v.learning_delta.mean,
                v.extinctions,
                v.runs
            );
        }
        let _ = writeln!(out);

        let _ = writeln!(out, "## Paired A/B versus baseline");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "Delta is B minus baseline; CIs are 95% bootstrap intervals over \
             seed-matched differences. `*` marks a CI that excludes zero."
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Variant | Metric | Baseline | Variant | Delta | 95% CI | Cohen d | Sig |"
        );
        let _ = writeln!(
            out,
            "|---|---|---:|---:|---:|---|---:|---|"
        );
        for row in &self.ab {
            let _ = writeln!(
                out,
                "| {} | {} | {:.3} | {:.3} | {:+.4} | [{:+.4}, {:+.4}] | {:+.2} | {} |",
                row.variant,
                row.metric,
                row.a_mean,
                row.b_mean,
                row.delta,
                row.ci_lo,
                row.ci_hi,
                row.effect,
                if row.significant { "yes" } else { "no" }
            );
        }
        let _ = writeln!(out);

        let _ = writeln!(out, "## What the numbers mean");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "- Population and energy come from the shared village; every arm \
             has the same founders, food curve and reproduction rule."
        );
        let _ = writeln!(
            out,
            "- Language accuracy/MI use only real emitted signals. A decoded \
             signal adds a temporary `+{LANGUAGE_BONUS:.2}` skill for that \
             generation."
        );
        let _ = writeln!(
            out,
            "- Culture teaches with `lab_culture::teaching_fidelity` and \
             `imitate`; culture-on children inherit 90% of parental skill \
             versus 72% otherwise."
        );
        let _ = writeln!(
            out,
            "- Tools compare a task attempted with the agent's matching tool \
             against a second, equally difficult bare task in the same \
             generation. Tool wear and repairs are active."
        );
        let _ = writeln!(
            out,
            "- These are model-dependent results, not a proof that language or \
             culture helps in general. With few seeds the CIs can be wide; \
             increase `baseline` for tighter estimates."
        );
        out
    }
}

/// Runs a preset by name into `lab_out/cog/`.
pub fn run_named(name: &str) -> io::Result<CogReport> {
    let config = preset(name).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("unknown preset '{name}' (expected one of {PRESETS:?})"),
        )
    })?;
    run_experiment(&config)
}

/// Runs the sweep into `lab_out/cog/`.
pub fn run_experiment(config: &CogConfig) -> io::Result<CogReport> {
    run_experiment_in(config, "lab_out")
}

/// Runs the sweep under `root/cog/`, which keeps tests out of the repository.
pub fn run_experiment_in(config: &CogConfig, root: impl AsRef<Path>) -> io::Result<CogReport> {
    let config = config.sanitized();
    let output = root.as_ref().join("cog");
    fs::create_dir_all(&output)?;

    let mut all_runs: Vec<(CogVariant, Vec<CogRun>)> = Vec::with_capacity(CogVariant::ALL.len());
    let mut variants = Vec::with_capacity(CogVariant::ALL.len());

    for &variant in &CogVariant::ALL {
        let variant_dir = output.join(variant.label());
        fs::create_dir_all(&variant_dir)?;
        let mut runs = Vec::with_capacity(config.seeds.len());
        for &seed in &config.seeds {
            let run = run_cell(&config, variant, seed);
            let sample_csv = variant_dir.join(format!("seed_{seed}_samples.csv"));
            fs::write(&sample_csv, run.report.to_csv())?;
            runs.push(run);
        }
        fs::write(variant_dir.join("runs.csv"), runs_csv(&runs))?;
        let aggregate = CogAggregate::from_runs(variant, &runs);
        fs::write(
            variant_dir.join("summary.json"),
            variant_json(&config, &aggregate, &runs),
        )?;
        variants.push(aggregate);
        all_runs.push((variant, runs));
    }

    let baseline = all_runs
        .iter()
        .find(|(v, _)| *v == CogVariant::Baseline)
        .map(|(_, runs)| runs.as_slice())
        .unwrap_or(&[]);
    let mut ab = Vec::new();
    for (variant, runs) in &all_runs {
        if *variant == CogVariant::Baseline {
            continue;
        }
        ab.extend(build_ab(baseline, runs, variant.label()));
    }

    let summary_path = output.join("summary.json");
    let report_path = output.join("report.md");
    let report = CogReport {
        name: config.name.clone(),
        output: output.display().to_string(),
        summary_path: summary_path.display().to_string(),
        report_path: report_path.display().to_string(),
        seeds: config.seeds.clone(),
        generations: config.generations,
        agents: config.agents,
        variants,
        ab,
    };

    fs::write(&summary_path, experiment_json(&report))?;
    fs::write(&report_path, report.to_markdown())?;
    Ok(report)
}

fn runs_csv(runs: &[CogRun]) -> String {
    let mut out = String::from(
        "seed,variant,final_population,peak_population,final_mean_energy,births,deaths,extinct,\
         mean_skill,best_skill,skill_gain,learning_delta,language_accuracy,language_mi_bits,\
         language_signals,culture_level,culture_transmissions,culture_fidelity,culture_gain,\
         tool_success_rate,bare_success_rate,tool_advantage,tool_uses\n",
    );
    for run in runs {
        let m = &run.metrics;
        let _ = writeln!(
            out,
            "{},{},{},{},{:.6},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{:.6},{},{:.6},{:.6},{:.6},{:.6},{:.6},{}",
            m.seed,
            m.variant,
            m.final_population,
            m.peak_population,
            m.final_mean_energy,
            m.births,
            m.deaths,
            if m.extinct { 1 } else { 0 },
            m.mean_skill,
            m.best_skill,
            m.skill_gain,
            m.learning_delta,
            m.language_accuracy,
            m.language_mi_bits,
            m.language_signals,
            m.culture_level,
            m.culture_transmissions,
            m.culture_fidelity,
            m.culture_gain,
            m.tool_success_rate,
            m.bare_success_rate,
            m.tool_advantage,
            m.tool_uses,
        );
    }
    out
}

fn variant_json(config: &CogConfig, aggregate: &CogAggregate, runs: &[CogRun]) -> String {
    let mut out = String::with_capacity(4_096);
    out.push_str("{\"variant\":");
    out.push_str(&json_string(&aggregate.variant));
    let _ = write!(
        out,
        ",\"runs\":{},\"seeds\":{},\"generations\":{},\"agents\":{},\"cap\":{}",
        aggregate.runs, config.seeds.len(), config.generations, config.agents, config.cap
    );
    let _ = write!(
        out,
        ",\"aggregate\":{{\"final_population\":{},\"final_mean_energy\":{},\
         \"learning_delta\":{},\"mean_skill\":{},\"culture_level\":{},\
         \"language_accuracy\":{},\"language_mi_bits\":{},\"culture_transmissions\":{},\
         \"tool_success_rate\":{},\"tool_advantage\":{},\"extinctions\":{}}}",
        stats_json(&aggregate.final_population),
        stats_json(&aggregate.final_mean_energy),
        stats_json(&aggregate.learning_delta),
        stats_json(&aggregate.mean_skill),
        stats_json(&aggregate.culture_level),
        stats_json(&aggregate.language_accuracy),
        stats_json(&aggregate.language_mi),
        stats_json(&aggregate.culture_transmissions),
        stats_json(&aggregate.tool_success),
        stats_json(&aggregate.tool_advantage),
        aggregate.extinctions
    );
    out.push_str(",\"per_seed\":[");
    for (i, run) in runs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let m = &run.metrics;
        let _ = write!(
            out,
            "{{\"seed\":{},\"final_population\":{},\"peak_population\":{},\
             \"final_mean_energy\":{:.6},\"births\":{},\"deaths\":{},\"extinct\":{},\
             \"mean_skill\":{:.6},\"best_skill\":{:.6},\"skill_gain\":{:.6},\
             \"learning_delta\":{:.6},\"language_accuracy\":{:.6},\"language_mi_bits\":{:.6},\
             \"language_signals\":{},\"culture_level\":{:.6},\"culture_transmissions\":{},\
             \"culture_fidelity\":{:.6},\"culture_gain\":{:.6},\"tool_success_rate\":{:.6},\
             \"bare_success_rate\":{:.6},\"tool_advantage\":{:.6},\"tool_uses\":{}}}",
            m.seed,
            m.final_population,
            m.peak_population,
            m.final_mean_energy,
            m.births,
            m.deaths,
            m.extinct,
            m.mean_skill,
            m.best_skill,
            m.skill_gain,
            m.learning_delta,
            m.language_accuracy,
            m.language_mi_bits,
            m.language_signals,
            m.culture_level,
            m.culture_transmissions,
            m.culture_fidelity,
            m.culture_gain,
            m.tool_success_rate,
            m.bare_success_rate,
            m.tool_advantage,
            m.tool_uses
        );
    }
    out.push_str("]}");
    out
}

fn experiment_json(report: &CogReport) -> String {
    let mut out = String::with_capacity(8_192);
    out.push_str("{\"experiment\":\"cog\",\"preset\":");
    out.push_str(&json_string(&report.name));
    let _ = write!(
        out,
        ",\"seeds\":[{}],\"generations\":{},\"agents\":{},\"arms\":{}",
        report
            .seeds
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(","),
        report.generations,
        report.agents,
        report.variants.len()
    );
    out.push_str(",\"variants\":[");
    for (i, v) in report.variants.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"variant\":\"{}\",\"runs\":{},\"final_population\":{},\
             \"final_mean_energy\":{},\"learning_delta\":{},\"mean_skill\":{},\
             \"culture_level\":{},\"language_accuracy\":{},\"language_mi_bits\":{},\
             \"culture_transmissions\":{},\"tool_success_rate\":{},\"tool_advantage\":{},\
             \"extinctions\":{}}}",
            v.variant,
            v.runs,
            stats_json(&v.final_population),
            stats_json(&v.final_mean_energy),
            stats_json(&v.learning_delta),
            stats_json(&v.mean_skill),
            stats_json(&v.culture_level),
            stats_json(&v.language_accuracy),
            stats_json(&v.language_mi),
            stats_json(&v.culture_transmissions),
            stats_json(&v.tool_success),
            stats_json(&v.tool_advantage),
            v.extinctions
        );
    }
    out.push_str("],\"ab\":[");
    for (i, row) in report.ab.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"variant\":\"{}\",\"metric\":\"{}\",\"a_mean\":{:.6},\"b_mean\":{:.6},\
             \"delta\":{:.6},\"ci\":[{:.6},{:.6}],\"effect\":{:.6},\"significant\":{}}}",
            row.variant,
            row.metric,
            row.a_mean,
            row.b_mean,
            row.delta,
            row.ci_lo,
            row.ci_hi,
            row.effect,
            row.significant
        );
    }
    out.push_str("]}");
    out
}

fn stats_json(stats: &Stats) -> String {
    format!(
        "{{\"n\":{},\"mean\":{:.6},\"std\":{:.6},\"min\":{:.6},\"max\":{:.6}}}",
        stats.n,
        json_num(stats.mean),
        json_num(stats.std),
        json_num(stats.min),
        json_num(stats.max)
    )
}

fn json_num(value: f32) -> f64 {
    if value.is_finite() {
        f64::from(value)
    } else {
        0.0
    }
}

fn json_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn test_config(name: &str) -> CogConfig {
        CogConfig {
            name: name.to_string(),
            seeds: vec![11, 12],
            generations: 14,
            agents: 20,
            cap: 120,
        }
    }

    #[test]
    fn variant_set_has_five_distinct_arms() {
        assert_eq!(CogVariant::ALL.len(), 5);
        let labels: HashSet<&str> = CogVariant::ALL.iter().map(|v| v.label()).collect();
        assert_eq!(labels.len(), 5);
        assert_eq!(CogVariant::Baseline.features(), Features {
            language: false,
            culture: false,
            tools: false
        });
        assert_eq!(CogVariant::Language.features(), Features {
            language: true,
            culture: false,
            tools: false
        });
        assert_eq!(CogVariant::Culture.features(), Features {
            language: false,
            culture: true,
            tools: false
        });
        assert_eq!(CogVariant::Tools.features(), Features {
            language: false,
            culture: false,
            tools: true
        });
        assert!(CogVariant::All.features().all());
        assert!(!CogVariant::Baseline.features().any());
        for variant in CogVariant::ALL {
            assert_eq!(CogVariant::from_label(variant.label()), Some(variant));
        }
    }

    #[test]
    fn deterministic_seeds_reproduce_runs() {
        let config = test_config("deterministic");
        for variant in [CogVariant::Baseline, CogVariant::All] {
            let first = run_cell(&config, variant, 11);
            let second = run_cell(&config, variant, 11);
            assert_eq!(first.metrics, second.metrics);
            assert_eq!(first.report.samples, second.report.samples);
            assert_eq!(first.report.to_csv(), second.report.to_csv());
        }
        let a = run_cell(&config, CogVariant::All, 11);
        let b = run_cell(&config, CogVariant::All, 12);
        assert_ne!(a.report.samples, b.report.samples);
    }

    #[test]
    fn report_files_are_written() {
        let config = test_config("report");
        let dir = std::env::temp_dir().join(format!(
            "genesis_cog_report_{}_{}",
            std::process::id(),
            config.seeds.len()
        ));
        let _ = fs::remove_dir_all(&dir);
        let report = run_experiment_in(&config, &dir).expect("experiment");
        assert!(Path::new(&report.report_path).exists());
        assert!(Path::new(&report.summary_path).exists());
        assert_eq!(report.variants.len(), 5);
        assert!(!report.ab.is_empty());
        for variant in CogVariant::ALL {
            let dir = dir.join("cog").join(variant.label());
            assert!(dir.join("runs.csv").exists());
            assert!(dir.join("summary.json").exists());
            assert!(dir.join("seed_11_samples.csv").exists());
        }
        let markdown = fs::read_to_string(&report.report_path).expect("report text");
        assert!(markdown.contains("Cognitive A/B"));
        assert!(markdown.contains("baseline"));
        assert!(markdown.contains("tools"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mechanisms_improve_their_own_metrics() {
        let config = CogConfig {
            name: "ab".to_string(),
            seeds: vec![11, 12],
            generations: 16,
            agents: 24,
            cap: 144,
        };
        let runs: Vec<(CogVariant, Vec<CogRun>)> = CogVariant::ALL
            .iter()
            .map(|&variant| {
                let cells = config
                    .seeds
                    .iter()
                    .map(|&seed| run_cell(&config, variant, seed))
                    .collect();
                (variant, cells)
            })
            .collect();
        let baseline = &runs[0].1;
        let find = |variant: CogVariant| {
            runs.iter()
                .find(|(v, _)| *v == variant)
                .map(|(_, cells)| cells)
                .expect("variant present")
        };
        let language = find(CogVariant::Language);
        let culture = find(CogVariant::Culture);
        let tools = find(CogVariant::Tools);

        let lang_acc = mean(language.iter().map(|r| r.metrics.language_accuracy));
        let base_acc = mean(baseline.iter().map(|r| r.metrics.language_accuracy));
        assert!(lang_acc > base_acc, "language accuracy {lang_acc} !> {base_acc}");
        assert!(
            language.iter().any(|r| r.metrics.language_mi_bits > 0.0),
            "language arm emitted no mutual information"
        );

        let cult_skill = mean(culture.iter().map(|r| r.metrics.mean_skill));
        let base_skill = mean(baseline.iter().map(|r| r.metrics.mean_skill));
        assert!(cult_skill > base_skill, "culture skill {cult_skill} !> {base_skill}");
        assert!(culture.iter().all(|r| r.metrics.culture_transmissions > 0));

        let tool_succ = mean(tools.iter().map(|r| r.metrics.tool_success_rate));
        let base_tool = mean(baseline.iter().map(|r| r.metrics.tool_success_rate));
        assert!(tool_succ > base_tool + 0.05, "tools {tool_succ} vs {base_tool}");
        assert!(
            tools.iter().any(|r| r.metrics.tool_advantage > 0.0),
            "tool advantage was not positive"
        );

        let report = run_experiment_in(&config, std::env::temp_dir().join("genesis_cog_ab"))
            .expect("experiment");
        assert!(report
            .ab
            .iter()
            .any(|row| row.variant == "tools" && row.metric == "tool_success_rate" && row.delta > 0.0));
        assert!(report
            .ab
            .iter()
            .any(|row| row.variant == "language" && row.metric == "language_accuracy" && row.delta > 0.0));
        let _ = fs::remove_dir_all(std::env::temp_dir().join("genesis_cog_ab"));
    }

    #[test]
    #[ignore = "writes lab_out/cog; run via scripts/cog_experiment.ps1"]
    fn run_preset() {
        let name = std::env::var("GENESIS_COG_PRESET").unwrap_or_else(|_| "tiny".to_string());
        match run_named(&name) {
            Ok(report) => {
                println!(
                    "cog experiment '{}': {} arms x {} seeds -> {}",
                    report.name,
                    report.variants.len(),
                    report.seeds.len(),
                    report.output
                );
                for row in &report.ab {
                    println!("  {}", row.describe());
                }
            }
            Err(err) => panic!("cog experiment failed: {err}"),
        }
    }
}
