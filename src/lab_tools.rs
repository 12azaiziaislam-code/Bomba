//! Tool use and proto-mathematics for the research lab.
//!
//! This module models the first layer of material culture and measurement,
//! without any scripted "knowledge" table. Agents only learn from outcomes:
//! a successful task raises their competence for that task kind, an exact
//! count raises counting competence, and a fair trade raises trading
//! competence.
//!
//! ```text
//!   Tool { kind, durability, effectiveness }
//!      │
//!      ├── acquire ──▶ ToolAgent.tools ──▶ perform_task ──▶ success / wear
//!      └── repair  ◀── worn/broken tool
//!
//!   tally / discriminate / estimate_distance / estimate_area
//!   Basket::value + judge_trade
//! ```
//!
//! # Tools
//!
//! * [`ToolKind`] is one of dig, strike, cut, carry.
//! * [`Tool`] has a bounded durability and effectiveness. A tool is usable
//!   while `durability > 0`; its contribution fades as it wears and drops to
//!   zero when it breaks.
//! * [`ToolAgent`] owns at most [`MAX_TOOLS_PER_AGENT`] tools and selects the
//!   most effective working one for a task.
//! * A task succeeds with a probability built from competence and tool power.
//!   Every use wears the tool; a success raises competence.
//!
//! # Proto-mathematics
//!
//! * [`tally`] counts up to [`MAX_TALLY`] with approximate-number-system style
//!   error: relative noise grows with the counted magnitude.
//! * [`discriminate`] judges which of two piles is larger. Accuracy rises with
//!   the true ratio and with competence.
//! * [`Basket`] values goods with fixed relative values; [`judge_trade`]
//!   compares a received and a given basket using noisy perception.
//! * [`estimate_distance`], [`estimate_area`] and [`estimate_construction`]
//!   model noisy measurement for construction decisions.
//!
//! # Determinism and bounds
//!
//! All randomness comes from [`LabRng`], a stateless `gene_key` stream keyed by
//! the lab seed, so a seed replays exactly. Durability, effectiveness, basket
//! values, estimates and competences are clamped; tool belts, ground tools and
//! agents are capped; count sums use `f64` accumulators and saturating counters.
//! The module has no dependencies outside the crate's existing `gene_key`.

use crate::gpu_evolution::gene_key;

/// Durability of a fresh tool.
pub const MAX_DURABILITY: f32 = 100.0;
/// Base durability removed by one task use.
pub const BASE_WEAR: f32 = 1.2;
/// Success-probability bonus of a perfect, fresh tool.
pub const TOOL_BONUS: f32 = 0.42;
/// Lowest success probability a task can have.
pub const MIN_SUCCESS_CHANCE: f32 = 0.01;
/// Highest success probability a task can have.
pub const MAX_SUCCESS_CHANCE: f32 = 0.99;
/// Maximum number of tools one agent can carry.
pub const MAX_TOOLS_PER_AGENT: usize = 4;
/// Maximum number of tools lying on the ground of a [`ToolLab`].
pub const MAX_GROUND_TOOLS: usize = 4096;
/// Maximum number of agents a [`ToolLab`] will spawn.
pub const MAX_AGENTS: usize = 4096;
/// Largest count accepted by [`tally`].
pub const MAX_TALLY: u32 = 10_000;
/// Largest per-good count accepted by [`Basket`].
pub const MAX_BASKET_GOODS: u32 = 10_000;
/// Largest distance or dimension accepted by the estimators.
pub const MAX_ESTIMATE: f32 = 1.0e6;
/// Largest area accepted by the estimators.
pub const MAX_AREA: f32 = 1.0e12;
/// Ratio used when the given basket has no value but the received has some.
pub const MAX_TRADE_RATIO: f32 = 1.0e3;
/// Smallest positive trade ratio.
pub const MIN_TRADE_RATIO: f32 = 1.0e-3;
/// Upper bound on one trade's relative ratio error.
pub const MAX_RATIO_ERROR: f32 = 1.0e4;
/// An agent accepts a trade at or above this perceived received/given ratio.
pub const ACCEPT_RATIO: f32 = 0.85;
/// Objective fairness tolerance around a ratio of one.
pub const FAIR_TOLERANCE: f32 = 0.20;
/// Number of counting-magnitude buckets in [`CountStats`].
pub const COUNT_BUCKETS: usize = 6;
/// Human-readable labels for the counting buckets.
pub const COUNT_BUCKET_LABELS: [&str; COUNT_BUCKETS] =
    ["0-4", "5-9", "10-19", "20-49", "50-99", "100+"];

/// Relative value of one unit of food.
pub const FOOD_VALUE: f32 = 1.0;
/// Relative value of one hide.
pub const HIDE_VALUE: f32 = 2.5;
/// Relative value of one stone.
pub const STONE_VALUE: f32 = 1.75;
/// Relative value of one tool.
pub const TOOL_VALUE: f32 = 8.0;

const EPS: f32 = 1.0e-6;
const UNIT_SCALE: f32 = 1.0 / 16_777_216.0;
const DOMAIN_DRAW: u32 = 41;
const DOMAIN_TASK: u32 = 42;
const DOMAIN_COUNT: u32 = 43;
const DOMAIN_TRADE: u32 = 44;
const DOMAIN_ESTIMATE: u32 = 45;
const DOMAIN_DISCRIMINATE: u32 = 46;

// ---------------------------------------------------------------------------
// Deterministic RNG
// ---------------------------------------------------------------------------

/// Counter-based deterministic random stream.
///
/// Two streams with the same seed and position produce the same values on
/// every machine. `normal` is the sum of three uniforms, bounded to `[-3, 3]`
/// with unit variance, which keeps every derived error finite.
#[derive(Clone, Debug)]
pub struct LabRng {
    seed: u64,
    stream: u64,
}

impl LabRng {
    pub fn new(seed: u64) -> Self {
        Self { seed, stream: 0 }
    }

    pub fn with_stream(seed: u64, stream: u64) -> Self {
        Self { seed, stream }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn position(&self) -> u64 {
        self.stream
    }

    fn next_key(&mut self, domain: u32) -> u32 {
        let key = gene_key(self.seed, self.stream, domain, 0, 0);
        self.stream = self.stream.wrapping_add(1);
        key
    }

    /// Uniform value in `[0, 1)`.
    pub fn unit(&mut self) -> f32 {
        (self.next_key(DOMAIN_DRAW) >> 8) as f32 * UNIT_SCALE
    }

    /// Uniform value in `[-1, 1)`.
    pub fn signed(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }

    /// Approximately normal noise in `[-3, 3]` with unit variance.
    pub fn normal(&mut self) -> f32 {
        (self.unit() + self.unit() + self.unit() - 1.5) * 2.0
    }

    /// Uniform index in `0..len`; zero for an empty range.
    pub fn index(&mut self, len: usize) -> usize {
        if len == 0 {
            0
        } else {
            (self.next_key(DOMAIN_DRAW) as usize) % len
        }
    }
}

// ---------------------------------------------------------------------------
// Sanitising helpers
// ---------------------------------------------------------------------------

fn finite_unit(value: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, 1.0)
    }
}

fn finite_non_negative(value: f32, max: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, max)
    }
}

fn rate(numerator: u64, denominator: u64) -> f32 {
    if denominator == 0 {
        0.0
    } else {
        (numerator as f64 / denominator as f64).min(1.0) as f32
    }
}

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------

/// The four tool kinds the lab knows how to make and use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ToolKind {
    Dig,
    Strike,
    Cut,
    Carry,
}

/// Number of [`ToolKind`] variants.
pub const TOOL_KIND_COUNT: usize = 4;

impl ToolKind {
    pub const ALL: [ToolKind; TOOL_KIND_COUNT] = [
        ToolKind::Dig,
        ToolKind::Strike,
        ToolKind::Cut,
        ToolKind::Carry,
    ];

    pub const fn index(self) -> usize {
        match self {
            ToolKind::Dig => 0,
            ToolKind::Strike => 1,
            ToolKind::Cut => 2,
            ToolKind::Carry => 3,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            ToolKind::Dig => "dig",
            ToolKind::Strike => "strike",
            ToolKind::Cut => "cut",
            ToolKind::Carry => "carry",
        }
    }
}

/// A physical tool with bounded durability and effectiveness.
///
/// `effectiveness` is the quality of a fresh tool in `[0, 1]`;
/// `durability` is remaining use in `[0, MAX_DURABILITY]`. A tool at zero
/// durability is broken and contributes nothing until repaired.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tool {
    pub id: u64,
    pub kind: ToolKind,
    pub durability: f32,
    pub effectiveness: f32,
}

impl Tool {
    /// Fresh tool at full durability.
    pub fn new(id: u64, kind: ToolKind, effectiveness: f32) -> Self {
        Self::with_durability(id, kind, effectiveness, MAX_DURABILITY)
    }

    /// Tool with an explicit starting durability; all fields are sanitised.
    pub fn with_durability(id: u64, kind: ToolKind, effectiveness: f32, durability: f32) -> Self {
        Self {
            id,
            kind,
            effectiveness: finite_unit(effectiveness),
            durability: finite_non_negative(durability, MAX_DURABILITY),
        }
    }

    pub fn is_broken(&self) -> bool {
        self.durability <= 0.0
    }

    pub fn is_usable(&self) -> bool {
        !self.is_broken() && self.effectiveness > 0.0
    }

    /// Remaining durability in `[0, 1]`.
    pub fn durability_fraction(&self) -> f32 {
        (self.durability / MAX_DURABILITY).clamp(0.0, 1.0)
    }

    /// Power multiplier in `[0, 1]`: zero when broken, fading as it wears.
    pub fn condition(&self) -> f32 {
        if self.is_broken() {
            0.0
        } else {
            0.35 + 0.65 * self.durability_fraction()
        }
    }

    /// Effective power used for tool selection and task bonuses.
    pub fn effective_power(&self) -> f32 {
        if self.is_usable() {
            self.effectiveness * self.condition()
        } else {
            0.0
        }
    }

    /// Remove up to `amount` durability. Returns the amount actually removed.
    pub fn wear(&mut self, amount: f32) -> f32 {
        let amount = finite_non_negative(amount, MAX_DURABILITY);
        let before = self.durability;
        self.durability = (self.durability - amount).max(0.0);
        before - self.durability
    }

    /// Restore up to `amount` durability. Returns the amount restored.
    pub fn repair(&mut self, amount: f32) -> f32 {
        let amount = finite_non_negative(amount, MAX_DURABILITY);
        let before = self.durability;
        self.durability = (self.durability + amount).min(MAX_DURABILITY);
        self.durability - before
    }
}

/// A task requiring one tool kind at a difficulty in `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Task {
    pub kind: ToolKind,
    pub difficulty: f32,
}

impl Task {
    pub fn new(kind: ToolKind, difficulty: f32) -> Self {
        Self {
            kind,
            difficulty: finite_unit(difficulty),
        }
    }

    /// Success chance with bare hands.
    pub fn bare_chance(&self, competence: f32) -> f32 {
        let competence = finite_unit(competence);
        (0.05 + competence * (1.0 - 0.65 * self.difficulty))
            .clamp(MIN_SUCCESS_CHANCE, MAX_SUCCESS_CHANCE)
    }

    /// Success chance with an optional matching tool.
    pub fn success_chance(&self, competence: f32, tool: Option<&Tool>) -> f32 {
        let bonus = tool
            .filter(|tool| tool.kind == self.kind && tool.is_usable())
            .map_or(0.0, |tool| TOOL_BONUS * tool.effective_power());
        (self.bare_chance(competence) + bonus).clamp(MIN_SUCCESS_CHANCE, MAX_SUCCESS_CHANCE)
    }
}

/// Outcome of one task attempt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TaskOutcome {
    pub success: bool,
    /// Success probability used for this attempt.
    pub chance: f32,
    /// Tool actually used, if any.
    pub used_tool: Option<u64>,
    /// Durability removed by this use.
    pub wear: f32,
    /// True when this use broke the tool.
    pub broke: bool,
}

// ---------------------------------------------------------------------------
// Competence and agents
// ---------------------------------------------------------------------------

/// Learned competence per task and measurement domain, all in `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Competence {
    pub tools: [f32; TOOL_KIND_COUNT],
    pub counting: f32,
    pub estimation: f32,
    pub trading: f32,
}

impl Default for Competence {
    fn default() -> Self {
        Self::uniform(0.25)
    }
}

impl Competence {
    /// Every domain at the same starting level.
    pub fn uniform(level: f32) -> Self {
        let level = finite_unit(level);
        Self {
            tools: [level; TOOL_KIND_COUNT],
            counting: level,
            estimation: level,
            trading: level,
        }
    }

    pub fn tool(&self, kind: ToolKind) -> f32 {
        self.tools[kind.index()]
    }

    pub fn sanitized(self) -> Self {
        let mut tools = [0.0; TOOL_KIND_COUNT];
        for (slot, value) in tools.iter_mut().zip(self.tools.iter()) {
            *slot = finite_unit(*value);
        }
        Self {
            tools,
            counting: finite_unit(self.counting),
            estimation: finite_unit(self.estimation),
            trading: finite_unit(self.trading),
        }
    }

    fn gain(slot: &mut f32, amount: f32) {
        let amount = finite_unit(amount);
        *slot = (*slot + (1.0 - *slot) * amount).clamp(0.0, 1.0);
    }

    /// Learning gain after a successful task; harder tasks teach more.
    pub fn reward_tool(&mut self, kind: ToolKind, difficulty: f32) {
        let difficulty = finite_unit(difficulty);
        Self::gain(&mut self.tools[kind.index()], 0.02 + 0.06 * difficulty);
    }

    /// Learning gain after an exact count.
    pub fn reward_counting(&mut self) {
        Self::gain(&mut self.counting, 0.05);
    }

    /// Learning gain after a measurement that matched the outcome.
    pub fn reward_estimation(&mut self) {
        Self::gain(&mut self.estimation, 0.05);
    }

    /// Learning gain after a fair trade.
    pub fn reward_trading(&mut self) {
        Self::gain(&mut self.trading, 0.05);
    }
}

/// An agent that carries tools and learns from task outcomes.
#[derive(Clone, Debug)]
pub struct ToolAgent {
    pub id: u64,
    pub competence: Competence,
    pub tools: Vec<Tool>,
    pub tasks_attempted: u32,
    pub tasks_succeeded: u32,
    pub tool_uses: u32,
    pub tool_repairs: u32,
    pub counts_made: u32,
    pub trades_made: u32,
}

impl ToolAgent {
    pub fn new(id: u64, initial_competence: f32) -> Self {
        Self::with_competence(id, Competence::uniform(initial_competence))
    }

    pub fn with_competence(id: u64, competence: Competence) -> Self {
        Self {
            id,
            competence: competence.sanitized(),
            tools: Vec::new(),
            tasks_attempted: 0,
            tasks_succeeded: 0,
            tool_uses: 0,
            tool_repairs: 0,
            counts_made: 0,
            trades_made: 0,
        }
    }

    /// Index of the most effective usable tool of `kind`.
    ///
    /// Ties keep the earlier tool in the belt, so selection is deterministic.
    pub fn best_tool_index(&self, kind: ToolKind) -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;
        for (index, tool) in self.tools.iter().enumerate() {
            if tool.kind != kind || !tool.is_usable() {
                continue;
            }
            let power = tool.effective_power();
            if best.map_or(true, |(_, best_power)| power > best_power) {
                best = Some((index, power));
            }
        }
        best.map(|(index, _)| index)
    }

    pub fn best_tool(&self, kind: ToolKind) -> Option<&Tool> {
        self.best_tool_index(kind).map(|index| &self.tools[index])
    }

    pub fn working_tool_count(&self) -> usize {
        self.tools.iter().filter(|tool| tool.is_usable()).count()
    }

    /// Store a tool unless the belt is full. Returns the tool back on failure.
    pub fn try_acquire(&mut self, tool: Tool) -> Result<(), Tool> {
        if self.tools.len() >= MAX_TOOLS_PER_AGENT {
            Err(tool)
        } else {
            self.tools.push(tool);
            Ok(())
        }
    }

    /// Remove and return the least effective tool of `kind`.
    pub fn drop_worst(&mut self, kind: ToolKind) -> Option<Tool> {
        let index = self
            .tools
            .iter()
            .enumerate()
            .filter(|(_, tool)| tool.kind == kind)
            .min_by(|(_, a), (_, b)| {
                a.effective_power()
                    .total_cmp(&b.effective_power())
                    .then_with(|| b.id.cmp(&a.id))
            })
            .map(|(index, _)| index)?;
        Some(self.tools.swap_remove(index))
    }

    /// Repair the most damaged tool of `kind`.
    ///
    /// Returns the tool id and the restored durability. Full tools are left
    /// untouched and yield `None`.
    pub fn repair(&mut self, kind: ToolKind) -> Option<(u64, f32)> {
        let index = self
            .tools
            .iter()
            .enumerate()
            .filter(|(_, tool)| tool.kind == kind && tool.durability < MAX_DURABILITY)
            .min_by(|(_, a), (_, b)| a.durability.total_cmp(&b.durability))
            .map(|(index, _)| index)?;
        let amount = MAX_DURABILITY * (0.08 + 0.17 * self.competence.tool(kind));
        let tool = &mut self.tools[index];
        let restored = tool.repair(amount);
        if restored > 0.0 {
            self.tool_repairs = self.tool_repairs.saturating_add(1);
            Some((tool.id, restored))
        } else {
            None
        }
    }

    pub fn success_rate(&self) -> f32 {
        rate(self.tasks_succeeded as u64, self.tasks_attempted as u64)
    }
}

// ---------------------------------------------------------------------------
// Tool statistics
// ---------------------------------------------------------------------------

/// Aggregate tool-use and task outcomes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ToolStats {
    pub tasks_total: u64,
    pub tasks_with_tool: u64,
    pub tasks_without_tool: u64,
    pub successes_with_tool: u64,
    pub successes_without_tool: u64,
    pub tool_uses: u64,
    pub tools_broken: u64,
    pub tool_acquisitions: u64,
    pub tool_drops: u64,
    pub repairs: u64,
    /// Summed durability removed by every use.
    pub total_wear: f64,
    pub construction_plans: u64,
    pub construction_correct: u64,
}

impl ToolStats {
    pub fn tool_use_rate(&self) -> f32 {
        rate(self.tasks_with_tool, self.tasks_total)
    }

    pub fn success_rate_with_tools(&self) -> f32 {
        rate(self.successes_with_tool, self.tasks_with_tool)
    }

    pub fn success_rate_without_tools(&self) -> f32 {
        rate(self.successes_without_tool, self.tasks_without_tool)
    }

    /// Difference in success rate, tools minus bare hands.
    pub fn tool_advantage(&self) -> f32 {
        self.success_rate_with_tools() - self.success_rate_without_tools()
    }

    pub fn construction_accuracy(&self) -> f32 {
        rate(self.construction_correct, self.construction_plans)
    }
}

// ---------------------------------------------------------------------------
// Counting
// ---------------------------------------------------------------------------

/// Result of one tally attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tally {
    /// True count after clamping to [`MAX_TALLY`].
    pub true_count: u32,
    pub estimate: u32,
    pub exact: bool,
}

impl Tally {
    pub fn abs_error(self) -> u32 {
        self.true_count.abs_diff(self.estimate)
    }

    pub fn relative_error(self) -> f32 {
        if self.true_count == 0 {
            0.0
        } else {
            self.abs_error() as f32 / self.true_count as f32
        }
    }
}

/// Count `true_count` with competence-dependent error.
///
/// The relative noise is a Weber-like fraction that grows with the magnitude
/// (through `ln(1 + n)`), so accuracy falls as the pile gets larger. Counts are
/// clamped to [`MAX_TALLY`] and estimates to at most twice that.
pub fn tally(true_count: u32, competence: f32, rng: &mut LabRng) -> Tally {
    let n = true_count.min(MAX_TALLY);
    if n == 0 {
        return Tally {
            true_count: 0,
            estimate: 0,
            exact: true,
        };
    }
    let precision = finite_unit(competence);
    let relative_sd = (0.02 + 0.30 * (1.0 - precision)) * (0.30 + 0.10 * ((n as f32) + 1.0).ln());
    let raw = n as f32 + rng.normal() * n as f32 * relative_sd;
    let estimate = raw.round().clamp(0.0, (MAX_TALLY.saturating_mul(2)) as f32) as u32;
    Tally {
        true_count: n,
        estimate,
        exact: estimate == n,
    }
}

/// Magnitude bucket used by [`CountStats`].
pub fn count_bucket(count: u32) -> usize {
    match count {
        0..=4 => 0,
        5..=9 => 1,
        10..=19 => 2,
        20..=49 => 3,
        50..=99 => 4,
        _ => 5,
    }
}

/// Counting outcomes for one magnitude bucket.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CountBucketStat {
    pub trials: u64,
    pub exact: u64,
    pub abs_error_sum: f64,
    pub rel_error_sum: f64,
}

impl CountBucketStat {
    pub fn observe(&mut self, tally: Tally) {
        self.trials = self.trials.saturating_add(1);
        if tally.exact {
            self.exact = self.exact.saturating_add(1);
        }
        self.abs_error_sum += f64::from(tally.abs_error());
        self.rel_error_sum += f64::from(tally.relative_error());
    }

    pub fn exact_rate(&self) -> f32 {
        rate(self.exact, self.trials)
    }

    pub fn mean_abs_error(&self) -> f32 {
        if self.trials == 0 {
            0.0
        } else {
            (self.abs_error_sum / self.trials as f64) as f32
        }
    }

    pub fn mean_relative_error(&self) -> f32 {
        if self.trials == 0 {
            0.0
        } else {
            (self.rel_error_sum / self.trials as f64) as f32
        }
    }
}

/// Counting accuracy by magnitude.
#[derive(Clone, Debug, PartialEq)]
pub struct CountStats {
    pub buckets: [CountBucketStat; COUNT_BUCKETS],
}

impl Default for CountStats {
    fn default() -> Self {
        Self {
            buckets: [CountBucketStat::default(); COUNT_BUCKETS],
        }
    }
}

impl CountStats {
    pub fn observe(&mut self, tally: Tally) {
        self.buckets[count_bucket(tally.true_count)].observe(tally);
    }

    pub fn trials(&self) -> u64 {
        self.buckets.iter().map(|bucket| bucket.trials).sum()
    }

    pub fn exact_rate(&self) -> f32 {
        let exact: u64 = self.buckets.iter().map(|bucket| bucket.exact).sum();
        rate(exact, self.trials())
    }

    pub fn mean_relative_error(&self) -> f32 {
        let trials = self.trials();
        if trials == 0 {
            0.0
        } else {
            let sum: f64 = self.buckets.iter().map(|bucket| bucket.rel_error_sum).sum();
            (sum / trials as f64) as f32
        }
    }

    pub fn exact_accuracy(&self) -> [f32; COUNT_BUCKETS] {
        let mut out = [0.0; COUNT_BUCKETS];
        for (slot, bucket) in out.iter_mut().zip(self.buckets.iter()) {
            *slot = bucket.exact_rate();
        }
        out
    }

    pub fn relative_error_by_bucket(&self) -> [f32; COUNT_BUCKETS] {
        let mut out = [0.0; COUNT_BUCKETS];
        for (slot, bucket) in out.iter_mut().zip(self.buckets.iter()) {
            *slot = bucket.mean_relative_error();
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Quantity discrimination
// ---------------------------------------------------------------------------

/// Which pile an agent judged larger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PileChoice {
    Left,
    Right,
    Tie,
}

/// One quantity comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Discrimination {
    pub choice: PileChoice,
    pub correct: bool,
    pub confidence: f32,
}

/// Judge which of two piles is larger under noisy perception.
///
/// Accuracy rises with the true ratio and with competence. Exactly equal
/// non-empty piles yield a correct [`PileChoice::Tie`]; a zero pile is
/// trivially discriminated.
pub fn discriminate(left: u32, right: u32, competence: f32, rng: &mut LabRng) -> Discrimination {
    if left == right {
        return Discrimination {
            choice: PileChoice::Tie,
            correct: true,
            confidence: 1.0,
        };
    }
    if left == 0 {
        return Discrimination {
            choice: PileChoice::Right,
            correct: true,
            confidence: 1.0,
        };
    }
    if right == 0 {
        return Discrimination {
            choice: PileChoice::Left,
            correct: true,
            confidence: 1.0,
        };
    }

    let precision = finite_unit(competence);
    let log_ratio = (right as f32).ln() - (left as f32).ln();
    let noise = (0.10 + 0.55 * (1.0 - precision)) * rng.normal();
    let perceived = log_ratio + noise;
    let tie_zone = 0.06 + 0.10 * (1.0 - precision);
    let choice = if perceived.abs() < tie_zone {
        PileChoice::Tie
    } else if perceived > 0.0 {
        PileChoice::Right
    } else {
        PileChoice::Left
    };
    let larger = if left > right {
        PileChoice::Left
    } else {
        PileChoice::Right
    };
    let correct = choice == larger;
    let confidence = (perceived.abs() / (perceived.abs() + tie_zone + 0.1)).clamp(0.0, 1.0);
    Discrimination {
        choice,
        correct,
        confidence,
    }
}

// ---------------------------------------------------------------------------
// Measurement and construction
// ---------------------------------------------------------------------------

/// One distance estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceEstimate {
    pub true_distance: f32,
    pub estimate: f32,
    pub relative_error: f32,
}

/// One area estimate built from two noisy dimensions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AreaEstimate {
    pub true_area: f32,
    pub estimate: f32,
    pub relative_error: f32,
}

/// A construction plan: estimated dimensions, area and budget decision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstructionEstimate {
    pub width: DistanceEstimate,
    pub height: DistanceEstimate,
    pub true_area: f32,
    pub area_estimate: f32,
    pub budget: f32,
    /// Decision made from the estimated area.
    pub fits_budget: bool,
    /// Whether the decision matches the true area.
    pub correct_fit: bool,
}

impl ConstructionEstimate {
    pub fn area_relative_error(&self) -> f32 {
        if self.true_area <= EPS {
            0.0
        } else {
            ((self.area_estimate - self.true_area).abs() / self.true_area).min(MAX_RATIO_ERROR)
        }
    }
}

fn estimate_dimension(true_value: f32, precision: f32, rng: &mut LabRng) -> DistanceEstimate {
    let truth = finite_non_negative(true_value, MAX_ESTIMATE);
    if truth <= EPS {
        return DistanceEstimate {
            true_distance: 0.0,
            estimate: 0.0,
            relative_error: 0.0,
        };
    }
    let volatility = 0.03 + 0.40 * (1.0 - precision);
    let estimate = (truth * (1.0 + rng.normal() * volatility)).clamp(0.0, MAX_ESTIMATE);
    DistanceEstimate {
        true_distance: truth,
        estimate,
        relative_error: ((estimate - truth).abs() / truth).min(MAX_RATIO_ERROR),
    }
}

/// Estimate a distance with competence-dependent relative error.
pub fn estimate_distance(
    true_distance: f32,
    competence: f32,
    rng: &mut LabRng,
) -> DistanceEstimate {
    estimate_dimension(true_distance, finite_unit(competence), rng)
}

/// Estimate an area from independently perceived width and height.
pub fn estimate_area(width: f32, height: f32, competence: f32, rng: &mut LabRng) -> AreaEstimate {
    let precision = finite_unit(competence);
    let w = estimate_dimension(width, precision, rng);
    let h = estimate_dimension(height, precision, rng);
    let true_area = (w.true_distance * h.true_distance).min(MAX_AREA);
    let estimate = (w.estimate * h.estimate).min(MAX_AREA);
    let relative_error = if true_area <= EPS {
        0.0
    } else {
        ((estimate - true_area).abs() / true_area).min(MAX_RATIO_ERROR)
    };
    AreaEstimate {
        true_area,
        estimate,
        relative_error,
    }
}

/// Decide whether a construction site fits an area budget from noisy estimates.
///
/// The agent compares its *estimated* area with the budget. `correct_fit`
/// records whether that decision matched the true area, which is the feedback
/// used for learning.
pub fn estimate_construction(
    width: f32,
    height: f32,
    area_budget: f32,
    competence: f32,
    rng: &mut LabRng,
) -> ConstructionEstimate {
    let precision = finite_unit(competence);
    let w = estimate_dimension(width, precision, rng);
    let h = estimate_dimension(height, precision, rng);
    let budget = finite_non_negative(area_budget, MAX_AREA);
    let true_area = (w.true_distance * h.true_distance).min(MAX_AREA);
    let area_estimate = (w.estimate * h.estimate).min(MAX_AREA);
    let fits_budget = area_estimate <= budget;
    let correct_fit = fits_budget == (true_area <= budget);
    ConstructionEstimate {
        width: w,
        height: h,
        true_area,
        area_estimate,
        budget,
        fits_budget,
        correct_fit,
    }
}

// ---------------------------------------------------------------------------
// Trade and value comparison
// ---------------------------------------------------------------------------

/// A bundle of goods with relative values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Basket {
    pub food: u32,
    pub hide: u32,
    pub stone: u32,
    pub tools: u32,
}

impl Basket {
    pub const fn new(food: u32, hide: u32, stone: u32, tools: u32) -> Self {
        Self {
            food,
            hide,
            stone,
            tools,
        }
    }

    pub const fn of_food(units: u32) -> Self {
        Self::new(units, 0, 0, 0)
    }

    pub const fn of_hide(units: u32) -> Self {
        Self::new(0, units, 0, 0)
    }

    pub fn total_units(&self) -> u64 {
        u64::from(self.food.min(MAX_BASKET_GOODS))
            + u64::from(self.hide.min(MAX_BASKET_GOODS))
            + u64::from(self.stone.min(MAX_BASKET_GOODS))
            + u64::from(self.tools.min(MAX_BASKET_GOODS))
    }

    /// Relative value with every good's count capped.
    pub fn value(&self) -> f32 {
        let food = self.food.min(MAX_BASKET_GOODS) as f64 * f64::from(FOOD_VALUE);
        let hide = self.hide.min(MAX_BASKET_GOODS) as f64 * f64::from(HIDE_VALUE);
        let stone = self.stone.min(MAX_BASKET_GOODS) as f64 * f64::from(STONE_VALUE);
        let tools = self.tools.min(MAX_BASKET_GOODS) as f64 * f64::from(TOOL_VALUE);
        (food + hide + stone + tools).min(f64::from(f32::MAX)) as f32
    }
}

/// One trade evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TradeJudgement {
    pub given_value: f32,
    pub received_value: f32,
    /// Objective received/given value ratio.
    pub true_ratio: f32,
    /// Ratio as perceived by the agent.
    pub perceived_ratio: f32,
    pub accepted: bool,
    /// Objective fairness: `|true_ratio - 1| <= FAIR_TOLERANCE`.
    pub fair: bool,
    /// Relative error of the perceived ratio, bounded by [`MAX_RATIO_ERROR`].
    pub ratio_error: f32,
}

fn trade_ratio(received: f32, given: f32) -> f32 {
    if given <= EPS {
        if received <= EPS {
            1.0
        } else {
            MAX_TRADE_RATIO
        }
    } else {
        (received / given).clamp(MIN_TRADE_RATIO, MAX_TRADE_RATIO)
    }
}

/// Compare two baskets with noisy value perception.
///
/// Each basket value is perceived with a Weber-like relative error that falls
/// with trading competence. The agent accepts when the perceived received
/// value is at least [`ACCEPT_RATIO`] of the perceived given value. Fairness is
/// measured objectively on the true ratio, so it is independent of perception.
pub fn judge_trade(
    given: Basket,
    received: Basket,
    competence: f32,
    rng: &mut LabRng,
) -> TradeJudgement {
    let given_value = given.value();
    let received_value = received.value();
    let precision = finite_unit(competence);
    let volatility = 0.03 + 0.42 * (1.0 - precision);
    let perceived_given = (given_value * (1.0 + rng.normal() * volatility)).max(0.0);
    let perceived_received = (received_value * (1.0 + rng.normal() * volatility)).max(0.0);
    let true_ratio = trade_ratio(received_value, given_value);
    let perceived_ratio = trade_ratio(perceived_received, perceived_given);
    let ratio_error = if true_ratio <= EPS {
        0.0
    } else {
        ((perceived_ratio - true_ratio).abs() / true_ratio).min(MAX_RATIO_ERROR)
    };
    TradeJudgement {
        given_value,
        received_value,
        true_ratio,
        perceived_ratio,
        accepted: perceived_ratio >= ACCEPT_RATIO,
        fair: (true_ratio - 1.0).abs() <= FAIR_TOLERANCE,
        ratio_error,
    }
}

/// Aggregate trade fairness and ratio accuracy.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TradeStats {
    pub trades: u64,
    pub accepted: u64,
    pub fair: u64,
    pub ratio_error_sum: f64,
}

impl TradeStats {
    pub fn observe(&mut self, judgement: TradeJudgement) {
        self.trades = self.trades.saturating_add(1);
        if judgement.accepted {
            self.accepted = self.accepted.saturating_add(1);
        }
        if judgement.fair {
            self.fair = self.fair.saturating_add(1);
        }
        self.ratio_error_sum += f64::from(judgement.ratio_error);
    }

    pub fn acceptance_rate(&self) -> f32 {
        rate(self.accepted, self.trades)
    }

    pub fn fairness_rate(&self) -> f32 {
        rate(self.fair, self.trades)
    }

    pub fn mean_ratio_error(&self) -> f32 {
        if self.trades == 0 {
            0.0
        } else {
            (self.ratio_error_sum / self.trades as f64) as f32
        }
    }
}

// ---------------------------------------------------------------------------
// Lab
// ---------------------------------------------------------------------------

fn wear_amount(task: Task, effectiveness: f32) -> f32 {
    BASE_WEAR * (0.5 + task.difficulty) / (0.5 + finite_unit(effectiveness.max(0.0)))
}

/// Deterministic arena for tool-use and proto-mathematics experiments.
#[derive(Clone, Debug)]
pub struct ToolLab {
    pub agents: Vec<ToolAgent>,
    pub ground: Vec<Tool>,
    pub stats: ToolStats,
    pub counting: CountStats,
    pub trades: TradeStats,
    seed: u64,
    rng: LabRng,
    next_tool_id: u64,
    next_agent_id: u64,
}

impl ToolLab {
    pub fn new(seed: u64) -> Self {
        Self {
            agents: Vec::new(),
            ground: Vec::new(),
            stats: ToolStats::default(),
            counting: CountStats::default(),
            trades: TradeStats::default(),
            seed,
            rng: LabRng::new(seed),
            next_tool_id: 1,
            next_agent_id: 1,
        }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn rng(&mut self) -> &mut LabRng {
        &mut self.rng
    }

    pub fn next_tool_id(&self) -> u64 {
        self.next_tool_id
    }

    /// Spawn an agent with every competence domain at `initial_competence`.
    pub fn spawn_agent(&mut self, initial_competence: f32) -> Option<usize> {
        self.spawn_with_competence(Competence::uniform(initial_competence))
    }

    pub fn spawn_with_competence(&mut self, competence: Competence) -> Option<usize> {
        if self.agents.len() >= MAX_AGENTS {
            return None;
        }
        let id = self.next_agent_id;
        self.next_agent_id = self.next_agent_id.saturating_add(1);
        self.agents.push(ToolAgent::with_competence(id, competence));
        Some(self.agents.len() - 1)
    }

    /// Create a fresh tool with a new id.
    pub fn make_tool(&mut self, kind: ToolKind, effectiveness: f32) -> Tool {
        let id = self.next_tool_id;
        self.next_tool_id = self.next_tool_id.saturating_add(1);
        Tool::new(id, kind, effectiveness)
    }

    /// Give a fresh tool to an agent, if the belt has room.
    pub fn give_tool(
        &mut self,
        agent_index: usize,
        kind: ToolKind,
        effectiveness: f32,
    ) -> Option<u64> {
        let tool = self.make_tool(kind, effectiveness);
        let id = tool.id;
        let agent = self.agents.get_mut(agent_index)?;
        agent.try_acquire(tool).ok()?;
        self.stats.tool_acquisitions = self.stats.tool_acquisitions.saturating_add(1);
        Some(id)
    }

    /// Put a tool on the ground.
    pub fn scatter_tool(&mut self, tool: Tool) -> bool {
        if self.ground.len() >= MAX_GROUND_TOOLS {
            return false;
        }
        self.ground.push(tool);
        true
    }

    /// Create and scatter a fresh tool.
    pub fn scatter(&mut self, kind: ToolKind, effectiveness: f32) -> Option<u64> {
        if self.ground.len() >= MAX_GROUND_TOOLS {
            return None;
        }
        let tool = self.make_tool(kind, effectiveness);
        let id = tool.id;
        self.ground.push(tool);
        Some(id)
    }

    /// Take the best usable tool of `kind` from the ground.
    pub fn acquire_from_ground(&mut self, agent_index: usize, kind: ToolKind) -> Option<u64> {
        let has_room = self.agents.get(agent_index)?.tools.len() < MAX_TOOLS_PER_AGENT;
        if !has_room {
            return None;
        }
        let mut best: Option<(usize, f32)> = None;
        for (index, tool) in self.ground.iter().enumerate() {
            if tool.kind != kind || !tool.is_usable() {
                continue;
            }
            let power = tool.effective_power();
            if best.map_or(true, |(_, best_power)| power > best_power) {
                best = Some((index, power));
            }
        }
        let (index, _) = best?;
        let tool = self.ground.remove(index);
        let id = tool.id;
        self.agents[agent_index].tools.push(tool);
        self.stats.tool_acquisitions = self.stats.tool_acquisitions.saturating_add(1);
        Some(id)
    }

    /// Drop the least effective tool of `kind` on the ground.
    pub fn drop_tool(&mut self, agent_index: usize, kind: ToolKind) -> Option<u64> {
        if self.ground.len() >= MAX_GROUND_TOOLS {
            return None;
        }
        let agent = self.agents.get_mut(agent_index)?;
        let tool = agent.drop_worst(kind)?;
        let id = tool.id;
        self.ground.push(tool);
        self.stats.tool_drops = self.stats.tool_drops.saturating_add(1);
        Some(id)
    }

    /// Repair the most damaged tool of `kind`.
    pub fn repair_tool(&mut self, agent_index: usize, kind: ToolKind) -> Option<(u64, f32)> {
        let agent = self.agents.get_mut(agent_index)?;
        let repaired = agent.repair(kind)?;
        self.stats.repairs = self.stats.repairs.saturating_add(1);
        Some(repaired)
    }

    /// Attempt one task. `allow_tools = false` forces the bare-hand baseline.
    pub fn perform_task(
        &mut self,
        agent_index: usize,
        task: Task,
        allow_tools: bool,
    ) -> Option<TaskOutcome> {
        let task = Task::new(task.kind, task.difficulty);
        let agent = self.agents.get(agent_index)?;
        let competence = agent.competence.tool(task.kind);

        let (tool_index, tool_id, chance) = match agent.best_tool_index(task.kind) {
            Some(index) if allow_tools => {
                let tool = &agent.tools[index];
                (
                    Some(index),
                    Some(tool.id),
                    task.success_chance(competence, Some(tool)),
                )
            }
            _ => (None, None, task.bare_chance(competence)),
        };

        let success = self.rng.unit() < chance;

        let mut wear = 0.0;
        let mut broke = false;
        if let Some(index) = tool_index {
            let agent = &mut self.agents[agent_index];
            let tool = &mut agent.tools[index];
            let was_broken = tool.is_broken();
            let amount = wear_amount(task, tool.effectiveness);
            wear = tool.wear(amount);
            if tool.is_broken() && !was_broken {
                broke = true;
            }
            agent.tool_uses = agent.tool_uses.saturating_add(1);
        }

        {
            let agent = &mut self.agents[agent_index];
            agent.tasks_attempted = agent.tasks_attempted.saturating_add(1);
            if success {
                agent.tasks_succeeded = agent.tasks_succeeded.saturating_add(1);
                agent.competence.reward_tool(task.kind, task.difficulty);
            }
        }

        self.stats.tasks_total = self.stats.tasks_total.saturating_add(1);
        self.stats.total_wear += f64::from(wear);
        if tool_id.is_some() {
            self.stats.tasks_with_tool = self.stats.tasks_with_tool.saturating_add(1);
            self.stats.tool_uses = self.stats.tool_uses.saturating_add(1);
            if success {
                self.stats.successes_with_tool = self.stats.successes_with_tool.saturating_add(1);
            }
        } else {
            self.stats.tasks_without_tool = self.stats.tasks_without_tool.saturating_add(1);
            if success {
                self.stats.successes_without_tool =
                    self.stats.successes_without_tool.saturating_add(1);
            }
        }
        if broke {
            self.stats.tools_broken = self.stats.tools_broken.saturating_add(1);
        }

        Some(TaskOutcome {
            success,
            chance,
            used_tool: tool_id,
            wear,
            broke,
        })
    }

    /// Count a pile and feed exactness back into the agent's competence.
    pub fn count(&mut self, agent_index: usize, true_count: u32) -> Option<Tally> {
        let competence = self.agents.get(agent_index)?.competence.counting;
        let result = tally(true_count, competence, &mut self.rng);
        self.counting.observe(result);
        let agent = &mut self.agents[agent_index];
        agent.counts_made = agent.counts_made.saturating_add(1);
        if result.exact {
            agent.competence.reward_counting();
        }
        Some(result)
    }

    /// Judge a trade and feed objective fairness back into competence.
    pub fn trade(
        &mut self,
        agent_index: usize,
        given: Basket,
        received: Basket,
    ) -> Option<TradeJudgement> {
        let competence = self.agents.get(agent_index)?.competence.trading;
        let judgement = judge_trade(given, received, competence, &mut self.rng);
        self.trades.observe(judgement);
        let agent = &mut self.agents[agent_index];
        agent.trades_made = agent.trades_made.saturating_add(1);
        if judgement.fair {
            agent.competence.reward_trading();
        }
        Some(judgement)
    }

    /// Plan a construction and feed decision correctness back into competence.
    pub fn plan_construction(
        &mut self,
        agent_index: usize,
        width: f32,
        height: f32,
        area_budget: f32,
    ) -> Option<ConstructionEstimate> {
        let competence = self.agents.get(agent_index)?.competence.estimation;
        let estimate = estimate_construction(width, height, area_budget, competence, &mut self.rng);
        self.stats.construction_plans = self.stats.construction_plans.saturating_add(1);
        if estimate.correct_fit {
            self.stats.construction_correct = self.stats.construction_correct.saturating_add(1);
            self.agents[agent_index].competence.reward_estimation();
        }
        Some(estimate)
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn agent(lab: &mut ToolLab, level: f32) -> usize {
        lab.spawn_agent(level).expect("lab has room")
    }

    #[test]
    fn tool_improves_success_and_wears() {
        let mut lab = ToolLab::new(11);
        let tool_agent = agent(&mut lab, 0.30);
        let bare_agent = agent(&mut lab, 0.30);
        let tool_id = lab
            .give_tool(tool_agent, ToolKind::Dig, 0.9)
            .expect("tool fits");
        let task = Task::new(ToolKind::Dig, 0.5);
        let start_durability = lab.agents[tool_agent].tools[0].durability;

        for _ in 0..80 {
            let with_tool = lab
                .perform_task(tool_agent, task, true)
                .expect("agent exists");
            assert_eq!(with_tool.used_tool, Some(tool_id));
            assert!(with_tool.wear > 0.0);
            let bare = lab
                .perform_task(bare_agent, task, false)
                .expect("agent exists");
            assert_eq!(bare.used_tool, None);
            assert_eq!(bare.wear, 0.0);
        }

        let with_rate = lab.stats.success_rate_with_tools();
        let without_rate = lab.stats.success_rate_without_tools();
        assert!(
            with_rate > without_rate + 0.15,
            "tool should improve success: with={with_rate:.3} without={without_rate:.3}"
        );
        assert!(lab.stats.tool_advantage() > 0.15);
        assert!(
            lab.agents[tool_agent].tools[0].durability < start_durability,
            "tool must wear"
        );
        assert!(lab.stats.total_wear > 0.0);
        assert_eq!(lab.stats.tasks_with_tool, 80);
        assert_eq!(lab.stats.tasks_without_tool, 80);
        assert!(
            lab.agents[tool_agent].competence.tool(ToolKind::Dig)
                > lab.agents[bare_agent].competence.tool(ToolKind::Dig),
            "tool successes must teach more"
        );
    }

    #[test]
    fn broken_tools_stop_working_and_can_be_repaired() {
        let mut lab = ToolLab::new(12);
        let index = agent(&mut lab, 0.40);
        let mut broken = lab.make_tool(ToolKind::Strike, 0.95);
        broken.durability = 0.0;
        assert!(broken.is_broken());
        assert!(!broken.is_usable());
        assert_eq!(broken.effective_power(), 0.0);
        let tool_id = broken.id;
        lab.agents[index]
            .try_acquire(broken)
            .expect("belt has room");

        let task = Task::new(ToolKind::Strike, 0.5);
        for _ in 0..60 {
            let competence = lab.agents[index].competence.tool(ToolKind::Strike);
            let bare_chance = task.bare_chance(competence);
            let outcome = lab.perform_task(index, task, true).expect("agent exists");
            assert_eq!(outcome.used_tool, None, "broken tool must not be used");
            assert_eq!(outcome.wear, 0.0);
            assert!(
                (outcome.chance - bare_chance).abs() < 1e-6,
                "broken tool must not add a bonus"
            );
        }
        assert_eq!(lab.stats.tasks_with_tool, 0);
        assert_eq!(lab.stats.tasks_without_tool, 60);
        assert_eq!(lab.agents[index].tools[0].durability, 0.0);

        let (repaired_id, restored) = lab
            .repair_tool(index, ToolKind::Strike)
            .expect("broken tool can be repaired");
        assert_eq!(repaired_id, tool_id);
        assert!(restored > 0.0);
        assert!(lab.agents[index].tools[0].is_usable());

        let competence = lab.agents[index].competence.tool(ToolKind::Strike);
        let bare_chance = task.bare_chance(competence);
        let outcome = lab.perform_task(index, task, true).expect("agent exists");
        assert_eq!(outcome.used_tool, Some(tool_id));
        assert!(
            outcome.chance > bare_chance + 0.05,
            "repaired tool must work again: {:.3} vs {bare_chance:.3}",
            outcome.chance
        );
        assert_eq!(lab.stats.repairs, 1);
    }

    #[test]
    fn counting_accuracy_decreases_with_n() {
        let competence = 0.6;
        let counts = [4u32, 16, 64, 256];
        let mut relative = Vec::new();
        let mut exact = Vec::new();

        for (trial, count) in counts.iter().enumerate() {
            let mut rng = LabRng::new(100 + trial as u64);
            let mut stats = CountStats::default();
            for _ in 0..256 {
                let result = tally(*count, competence, &mut rng);
                assert!(result.estimate <= MAX_TALLY * 2);
                stats.observe(result);
            }
            relative.push(stats.mean_relative_error());
            exact.push(stats.exact_rate());
        }

        for pair in relative.windows(2) {
            assert!(
                pair[1] > pair[0],
                "counting error must grow with N: {relative:?}"
            );
        }
        assert!(
            exact[0] > exact[3],
            "exact counts must get rarer with N: {exact:?}"
        );
        assert!(relative[0] < 0.15 && relative[3] < 0.5);
    }

    #[test]
    fn trade_ratio_errors_and_fairness() {
        let given = Basket::new(10, 0, 0, 0);
        let equal = Basket::new(0, 4, 0, 0); // 4 hides * 2.5 == 10
        let poor = Basket::new(3, 0, 0, 0);

        fn measure(competence: f32, seed: u64) -> TradeStats {
            let mut rng = LabRng::new(seed);
            let mut stats = TradeStats::default();
            let given = Basket::new(10, 0, 0, 0);
            let equal = Basket::new(0, 4, 0, 0);
            for _ in 0..400 {
                stats.observe(judge_trade(given, equal, competence, &mut rng));
            }
            stats
        }

        let low = measure(0.2, 5);
        let high = measure(0.95, 5);
        assert!(low.mean_ratio_error() > 0.01, "errors must be visible");
        assert!(
            high.mean_ratio_error() < low.mean_ratio_error() * 0.5,
            "competence must reduce ratio error: low={:.3} high={:.3}",
            low.mean_ratio_error(),
            high.mean_ratio_error()
        );
        assert!(high.mean_ratio_error() <= MAX_RATIO_ERROR);
        assert!(high.acceptance_rate() > 0.9);
        assert!((low.fairness_rate() - 1.0).abs() < 1e-6);
        assert!((high.fairness_rate() - 1.0).abs() < 1e-6);

        let mut rng = LabRng::new(7);
        let fair = judge_trade(given, equal, 0.5, &mut rng);
        assert!(fair.fair);
        assert!((fair.true_ratio - 1.0).abs() < 1e-5);
        let unfair = judge_trade(given, poor, 0.5, &mut rng);
        assert!(!unfair.fair);
        assert!(unfair.true_ratio < 0.5);

        let mut mixed = TradeStats::default();
        for index in 0..200 {
            let received = if index % 2 == 0 { equal } else { poor };
            mixed.observe(judge_trade(given, received, 0.6, &mut rng));
        }
        assert!((mixed.fairness_rate() - 0.5).abs() < 0.01);
        assert!(mixed.mean_ratio_error().is_finite());
    }

    #[test]
    fn measurement_errors_fall_with_competence() {
        fn measure(competence: f32, seed: u64) -> (f32, f32) {
            let mut rng = LabRng::new(seed);
            let mut distance_error = 0.0;
            let mut area_error = 0.0;
            for _ in 0..200 {
                distance_error += estimate_distance(25.0, competence, &mut rng).relative_error;
                area_error += estimate_area(8.0, 5.0, competence, &mut rng).relative_error;
            }
            (distance_error / 200.0, area_error / 200.0)
        }

        let (low_distance, low_area) = measure(0.2, 9);
        let (high_distance, high_area) = measure(0.9, 9);
        assert!(low_distance > high_distance);
        assert!(low_area > high_area);
        assert!(high_distance < 0.15);
        assert!(low_area.is_finite() && high_area.is_finite());

        let mut lab = ToolLab::new(3);
        let index = agent(&mut lab, 0.5);
        let estimate = lab
            .plan_construction(index, 10.0, 10.0, 50.0)
            .expect("agent exists");
        assert_eq!(estimate.true_area, 100.0);
        assert!(!estimate.fits_budget);
        assert!(estimate.correct_fit);
        assert_eq!(lab.stats.construction_plans, 1);
        assert_eq!(lab.stats.construction_correct, 1);
    }

    #[test]
    fn quantity_discrimination_tracks_the_ratio() {
        fn accuracy(ratio: u32, seed: u64) -> f32 {
            let mut rng = LabRng::new(seed);
            let mut correct = 0;
            for _ in 0..400 {
                if discriminate(10, 10 * ratio, 0.6, &mut rng).correct {
                    correct += 1;
                }
            }
            correct as f32 / 400.0
        }

        let subtle = accuracy(1, 21);
        let obvious = accuracy(4, 21);
        assert_eq!(subtle, 1.0, "equal piles are a correct tie");
        assert!(obvious > 0.9);
    }

    #[test]
    fn acquisition_repair_and_drop_are_bounded() {
        let mut lab = ToolLab::new(14);
        let index = agent(&mut lab, 0.5);

        let mut accepted = 0;
        for _ in 0..20 {
            if lab.give_tool(index, ToolKind::Cut, 0.6).is_some() {
                accepted += 1;
            }
        }
        assert_eq!(accepted, MAX_TOOLS_PER_AGENT);
        assert_eq!(lab.agents[index].tools.len(), MAX_TOOLS_PER_AGENT);

        let dropped = lab.drop_tool(index, ToolKind::Cut).expect("a tool to drop");
        assert_eq!(lab.agents[index].tools.len(), MAX_TOOLS_PER_AGENT - 1);
        assert!(lab.ground.iter().any(|tool| tool.id == dropped));
        assert_eq!(lab.stats.tool_drops, 1);

        let acquired = lab
            .acquire_from_ground(index, ToolKind::Cut)
            .expect("ground tool to acquire");
        assert_eq!(acquired, dropped);
        assert_eq!(lab.agents[index].tools.len(), MAX_TOOLS_PER_AGENT);

        for tool in &mut lab.agents[index].tools {
            tool.durability = 0.0;
        }
        for _ in 0..10 {
            lab.repair_tool(index, ToolKind::Cut);
        }
        for tool in &lab.agents[index].tools {
            assert!(tool.durability > 0.0 && tool.durability <= MAX_DURABILITY);
        }
    }

    #[test]
    fn malformed_inputs_and_extremes_stay_bounded() {
        let mut tool = Tool::with_durability(1, ToolKind::Carry, f32::NAN, f32::INFINITY);
        assert_eq!(tool.effectiveness, 0.0);
        assert_eq!(tool.durability, MAX_DURABILITY);
        assert_eq!(tool.repair(f32::INFINITY), 0.0);
        tool.durability = 0.0;
        assert!(tool.is_broken());
        assert!(tool.repair(f32::NAN) == 0.0);

        let mut rng = LabRng::new(1);
        let huge = tally(u32::MAX, f32::NAN, &mut rng);
        assert_eq!(huge.true_count, MAX_TALLY);
        assert!(huge.estimate <= MAX_TALLY * 2);
        assert!(huge.relative_error().is_finite());

        let basket = Basket::new(u32::MAX, u32::MAX, u32::MAX, u32::MAX);
        assert!(basket.value().is_finite());
        assert_eq!(basket.total_units(), 4 * u64::from(MAX_BASKET_GOODS));

        let judgement = judge_trade(Basket::default(), Basket::new(1, 0, 0, 0), 0.5, &mut rng);
        assert!(judgement.true_ratio <= MAX_TRADE_RATIO);
        assert!(judgement.perceived_ratio <= MAX_TRADE_RATIO);
        assert!(judgement.ratio_error <= MAX_RATIO_ERROR);
        assert!(!judgement.fair);

        let distance = estimate_distance(f32::INFINITY, 0.5, &mut rng);
        assert!(distance.estimate.is_finite() && distance.estimate <= MAX_ESTIMATE);
        let area = estimate_area(f32::INFINITY, f32::INFINITY, 0.5, &mut rng);
        assert!(area.estimate.is_finite() && area.estimate <= MAX_AREA);

        let mut lab = ToolLab::new(2);
        let index = agent(&mut lab, 0.5);
        for _ in 0..5000 {
            lab.agents[index]
                .competence
                .reward_tool(ToolKind::Dig, f32::INFINITY);
            lab.agents[index].competence.reward_counting();
        }
        let competence = lab.agents[index].competence;
        assert!(competence.tools.iter().all(|value| value.is_finite()));
        assert!((0.0..=1.0).contains(&competence.counting));
        assert!((0.0..=1.0).contains(&competence.tool(ToolKind::Dig)));

        let task = Task::new(ToolKind::Dig, f32::NAN);
        assert_eq!(task.difficulty, 0.0);
        assert!(task.bare_chance(f32::NAN).is_finite());
    }

    #[test]
    fn same_seed_replays_exactly() {
        fn run(seed: u64) -> (u64, f64, f32, u32, u32, f32) {
            let mut lab = ToolLab::new(seed);
            let mut indices = Vec::new();
            for index in 0..8 {
                let agent = agent(&mut lab, 0.25 + index as f32 * 0.03);
                lab.give_tool(agent, ToolKind::ALL[index % TOOL_KIND_COUNT], 0.7);
                indices.push(agent);
            }
            for round in 0..30 {
                for &agent in &indices {
                    let kind = ToolKind::ALL[(agent + round) % TOOL_KIND_COUNT];
                    let task = Task::new(kind, 0.2 + (round % 5) as f32 * 0.12);
                    lab.perform_task(agent, task, true);
                    if round % 7 == 0 {
                        lab.repair_tool(agent, kind);
                    }
                }
            }
            let counted = lab.count(0, 37).expect("agent exists");
            let trade = lab
                .trade(0, Basket::of_food(10), Basket::of_hide(4))
                .expect("agent exists");
            (
                lab.stats.tasks_total,
                lab.stats.total_wear,
                lab.stats.success_rate_with_tools(),
                counted.estimate,
                counted.abs_error(),
                trade.ratio_error,
            )
        }

        assert_eq!(run(77), run(77), "same seed must replay exactly");
    }

    #[test]
    #[ignore]
    fn smoke_200_agents_tools_and_counting() {
        let mut lab = ToolLab::new(2026);
        let agents = 200usize;
        for index in 0..agents {
            let level = 0.15 + ((index * 7) % 9) as f32 * 0.025;
            let slot = agent(&mut lab, level);
            let primary = ToolKind::ALL[index % TOOL_KIND_COUNT];
            lab.give_tool(slot, primary, 0.50 + ((index * 3) % 5) as f32 * 0.10);
            if index % 3 == 0 {
                lab.give_tool(slot, ToolKind::ALL[(index + 1) % TOOL_KIND_COUNT], 0.45);
            }
        }

        let sample_counts = [4u32, 7, 12, 24, 40, 70, 110, 250];
        let difficulties = [0.15f32, 0.30, 0.45, 0.60, 0.75];
        for round in 0..40usize {
            for index in 0..agents {
                let kind = ToolKind::ALL[index % TOOL_KIND_COUNT];
                let task = Task::new(kind, difficulties[(index + round) % difficulties.len()]);
                lab.perform_task(index, task, true);
                if (index + round) % 9 == 0 {
                    lab.repair_tool(index, kind);
                }
                let count = sample_counts[(index + round) % sample_counts.len()]
                    + ((index * round) % 3) as u32;
                lab.count(index, count);
                if round % 4 == index % 4 {
                    let given = Basket::of_food(10);
                    let received = if (index + round / 4) % 2 == 0 {
                        Basket::of_hide(4)
                    } else {
                        Basket::of_food(3)
                    };
                    lab.trade(index, given, received);
                }
                if (index + round) % 11 == 0 {
                    let width = 4.0 + (index % 7) as f32;
                    let height = 5.0 + (round % 5) as f32;
                    lab.plan_construction(index, width, height, 35.0);
                }
            }
        }

        let tool_agent = agent(&mut lab, 0.30);
        let bare_agent = agent(&mut lab, 0.30);
        lab.give_tool(tool_agent, ToolKind::Dig, 0.9);
        let mut tool_success = 0u32;
        let mut bare_success = 0u32;
        let trials = 200u32;
        for trial in 0..trials {
            let task = Task::new(ToolKind::Dig, 0.15 + (trial % 6) as f32 * 0.14);
            if lab
                .perform_task(tool_agent, task, true)
                .expect("agent exists")
                .success
            {
                tool_success += 1;
            }
            if lab
                .perform_task(bare_agent, task, false)
                .expect("agent exists")
                .success
            {
                bare_success += 1;
            }
        }

        println!(
            "lab_tools smoke: agents={} tasks={} tool_use_rate={:.3}",
            lab.agents.len(),
            lab.stats.tasks_total,
            lab.stats.tool_use_rate()
        );
        println!(
            "  tool success {:.3} vs bare {:.3} (delta {:+.3}) | uses={} acq={} repairs={} broken={} wear={:.1}",
            lab.stats.success_rate_with_tools(),
            lab.stats.success_rate_without_tools(),
            lab.stats.tool_advantage(),
            lab.stats.tool_uses,
            lab.stats.tool_acquisitions,
            lab.stats.repairs,
            lab.stats.tools_broken,
            lab.stats.total_wear,
        );
        println!(
            "  matched-pair: with tool {:.3} vs bare {:.3}",
            tool_success as f32 / trials as f32,
            bare_success as f32 / trials as f32
        );
        println!("  counting by magnitude:");
        for bucket in 0..COUNT_BUCKETS {
            let stat = &lab.counting.buckets[bucket];
            println!(
                "    n={:>6}: trials={:>4} exact={:.3} mean_rel_err={:.3} mean_abs_err={:.2}",
                COUNT_BUCKET_LABELS[bucket],
                stat.trials,
                stat.exact_rate(),
                stat.mean_relative_error(),
                stat.mean_abs_error()
            );
        }
        println!(
            "  trades={} fairness={:.3} acceptance={:.3} mean_ratio_error={:.3} | construction={} correct={:.3}",
            lab.trades.trades,
            lab.trades.fairness_rate(),
            lab.trades.acceptance_rate(),
            lab.trades.mean_ratio_error(),
            lab.stats.construction_plans,
            lab.stats.construction_accuracy()
        );

        assert!((0.0..=1.0).contains(&lab.stats.tool_use_rate()));
        assert!(lab.stats.tool_use_rate() > 0.5);
        assert!(lab.stats.success_rate_with_tools() > lab.stats.success_rate_without_tools());
        assert!(lab.counting.buckets[0].exact_rate() > lab.counting.buckets[5].exact_rate());
        assert!(lab
            .counting
            .buckets
            .iter()
            .all(|bucket| { bucket.mean_relative_error().is_finite() }));
        assert!(lab.trades.fairness_rate() > 0.3 && lab.trades.fairness_rate() < 0.7);
        assert_eq!(lab.counting.trials(), 200 * 40);
        assert_eq!(lab.trades.trades, 200 * 10);
    }
}
