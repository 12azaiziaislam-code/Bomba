//! Emergent referential signaling for living citizens.
//!
//! This is the *live* counterpart of the standalone [`crate::lab_signaling`]
//! experiment. Every citizen owns a small, bounded code:
//!
//! * a production table `context -> symbol` (one row per meaning);
//! * an interpretation table `symbol -> meaning` (one row per symbol).
//!
//! Nothing here assigns meanings to symbols. A newborn starts with a random,
//! deterministic code and can only change it from real communicative events:
//! a speaker reports the context it is actually living, nearby listeners hear
//! the symbol and ground it against their own situation, and successful
//! communication reinforces the association. Multiple speakers start with
//! different random mappings, so population-level `I(symbol; context)` is low
//! until listeners imitate and align their production tables through contact.
//!
//! # Bounds and determinism
//!
//! Tables have exactly `N_LIVE_SYMBOLS x N_LIVE_MEANINGS` and
//! `N_LIVE_MEANINGS x N_LIVE_SYMBOLS` weights. Rows are kept as normalized
//! probability distributions, and no method allocates per event. The live code
//! never consumes the world RNG stream: initialisation, inheritance and
//! mutation use a local SplitMix64 keyed by a caller-supplied seed. A fixed
//! world seed therefore produces the same signal trajectory.
//!
//! # Persistence
//!
//! The per-citizen code and the live-event telemetry are **in-memory only**.
//! They are not written to world saves, so the save version is unchanged. A
//! loaded world re-seeds every citizen's code deterministically from its id and
//! starts fresh telemetry; the rest of the world state is unaffected.

use std::collections::VecDeque;

/// Number of meanings a live signal can report.
pub const N_LIVE_MEANINGS: usize = 4;
/// Number of symbols in the live channel. Extra symbols keep the code from
/// being a trivial one-to-one cipher and allow dialect variants to compete.
pub const N_LIVE_SYMBOLS: usize = 8;
/// Number of live production/decode events kept for the recent metric window.
pub const LIVE_METRIC_WINDOW: usize = 512;
/// Hard bound on per-tribe consensus rows kept in telemetry.
pub const MAX_LIVE_TRIBES: usize = 64;
/// Learning rate used by the live speech path.
pub const LIVE_SIGNAL_LEARNING_RATE: f32 = 0.22;
/// Probability that one table row mutates when a child inherits a code.
const MUTATION_ROW_CHANCE: f32 = 0.08;
/// Numerical guard for row normalisation.
const EPS: f32 = 1.0e-9;
/// Domain separator for the local generator.
const DOMAIN_LIVE_SIGNAL: u64 = 0x11FE_51A9_1E11_0001;

/// The four grounded situations a living citizen can report.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum LiveSignalMeaning {
    Food = 0,
    Danger = 1,
    Kin = 2,
    Place = 3,
}

impl LiveSignalMeaning {
    /// Canonical order.
    pub const ALL: [LiveSignalMeaning; N_LIVE_MEANINGS] = [
        LiveSignalMeaning::Food,
        LiveSignalMeaning::Danger,
        LiveSignalMeaning::Kin,
        LiveSignalMeaning::Place,
    ];

    /// Stable index in `0..N_LIVE_MEANINGS`.
    pub fn index(self) -> usize {
        self as usize
    }

    /// Inverse of [`LiveSignalMeaning::index`]. Out-of-range values wrap, so a
    /// malformed caller can never index outside the tables.
    pub fn from_index(index: usize) -> LiveSignalMeaning {
        match index % N_LIVE_MEANINGS {
            0 => LiveSignalMeaning::Food,
            1 => LiveSignalMeaning::Danger,
            2 => LiveSignalMeaning::Kin,
            _ => LiveSignalMeaning::Place,
        }
    }

    /// Human-readable label for the inspector.
    pub fn label(self) -> &'static str {
        match self {
            LiveSignalMeaning::Food => "food",
            LiveSignalMeaning::Danger => "danger",
            LiveSignalMeaning::Kin => "kin",
            LiveSignalMeaning::Place => "place",
        }
    }
}

/// A bounded production/interpretation code owned by one citizen.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveSignalCode {
    /// `meanings x symbols`: for a situation, how strongly each symbol is used.
    prod: [[f32; N_LIVE_SYMBOLS]; N_LIVE_MEANINGS],
    /// `symbols x meanings`: for a symbol, how strongly each meaning is read.
    interp: [[f32; N_LIVE_MEANINGS]; N_LIVE_SYMBOLS],
}

impl LiveSignalCode {
    /// A code with uniform rows (no preference at all).
    pub fn uniform() -> Self {
        Self {
            prod: [[1.0 / N_LIVE_SYMBOLS as f32; N_LIVE_SYMBOLS]; N_LIVE_MEANINGS],
            interp: [[1.0 / N_LIVE_MEANINGS as f32; N_LIVE_MEANINGS]; N_LIVE_SYMBOLS],
        }
    }

    /// A random but deterministic newborn code. Every row is a distribution
    /// with small random weights; no symbol is pre-assigned to a meaning.
    pub fn newborn(seed: u64) -> Self {
        let mut code = Self::uniform();
        let mut rng = SplitMix64::new(seed ^ DOMAIN_LIVE_SIGNAL);
        for row in code.prod.iter_mut() {
            for weight in row.iter_mut() {
                *weight = 0.10 + rng.unit();
            }
            normalize_row(row);
        }
        for row in code.interp.iter_mut() {
            for weight in row.iter_mut() {
                *weight = 0.10 + rng.unit();
            }
            normalize_row(row);
        }
        code
    }

    /// Exact cultural inheritance, used by tests and by any caller that wants
    /// a faithful copy without mutation.
    pub fn inherit(&self) -> Self {
        self.clone()
    }

    /// Inheritance with a small, bounded mutation. One random row may receive
    /// a little extra weight on one option; normalisation keeps the table a
    /// valid distribution. The child's code remains close to its parent's.
    pub fn inherit_mutated(&self, seed: u64) -> Self {
        let mut child = self.clone();
        let mut rng = SplitMix64::new(seed ^ DOMAIN_LIVE_SIGNAL ^ 0xA5A5_5A5A_1234_5678);
        for row in child.prod.iter_mut() {
            if rng.unit() < MUTATION_ROW_CHANCE {
                let index = rng.below(row.len());
                row[index] = (row[index] + 0.10 + 0.35 * rng.unit()).max(EPS);
            }
            normalize_row(row);
        }
        for row in child.interp.iter_mut() {
            if rng.unit() < MUTATION_ROW_CHANCE {
                let index = rng.below(row.len());
                row[index] = (row[index] + 0.10 + 0.35 * rng.unit()).max(EPS);
            }
            normalize_row(row);
        }
        child
    }

    /// Emit the current best symbol for `meaning`. Ties resolve to the lowest
    /// symbol, so the same code always emits the same symbol for a situation.
    pub fn produce(&self, meaning: LiveSignalMeaning) -> usize {
        argmax(&self.prod[meaning.index()])
    }

    /// Decode a symbol into the citizen's current best meaning. Any symbol
    /// value is safe; out-of-range values wrap into the bounded alphabet.
    pub fn decode(&self, symbol: usize) -> LiveSignalMeaning {
        LiveSignalMeaning::from_index(argmax(&self.interp[symbol % N_LIVE_SYMBOLS]))
    }

    /// Sender reinforcement from a real communicative outcome. Only the chosen
    /// symbol moves; positive rewards make it more likely, negative rewards
    /// make it less likely so another convention can be tried.
    pub fn learn_production(
        &mut self,
        meaning: LiveSignalMeaning,
        symbol: usize,
        reward: f32,
        learning_rate: f32,
    ) {
        let reward = finite_or(reward, 0.0).clamp(-0.5, 1.0);
        let rate = finite_or(learning_rate, LIVE_SIGNAL_LEARNING_RATE).clamp(0.0, 1.0);
        if rate <= 0.0 || reward == 0.0 {
            return;
        }
        let row = &mut self.prod[meaning.index()];
        let chosen = symbol % N_LIVE_SYMBOLS;
        if reward > 0.0 {
            row[chosen] += rate * reward * (1.0 - row[chosen]);
        } else {
            row[chosen] *= 1.0 + rate * reward;
        }
        normalize_row(row);
    }

    /// Listener update from a heard symbol. `meaning` is the listener's own
    /// grounded situation, not a table supplied by the speaker. A positive
    /// reward means the utterance fitted that situation; non-positive outcomes
    /// teach nothing because the listener cannot tell what the speaker meant.
    pub fn observe(
        &mut self,
        symbol: usize,
        meaning: LiveSignalMeaning,
        reward: f32,
        learning_rate: f32,
    ) {
        let reward = finite_or(reward, 0.0).clamp(0.0, 1.0);
        let rate = finite_or(learning_rate, LIVE_SIGNAL_LEARNING_RATE).clamp(0.0, 1.0);
        if rate <= 0.0 || reward <= 0.05 {
            return;
        }
        let row = &mut self.interp[symbol % N_LIVE_SYMBOLS];
        let target = meaning.index();
        let weight = rate * reward;
        for (index, value) in row.iter_mut().enumerate() {
            if index == target {
                *value += weight * (1.0 - *value);
            } else {
                *value *= 1.0 - weight;
            }
        }
        normalize_row(row);
    }

    /// After a successful exchange, a listener also tends to reuse the form it
    /// just understood for the same situation. This horizontal transmission is
    /// what aligns independent random codes into a shared convention.
    pub fn align_production(
        &mut self,
        meaning: LiveSignalMeaning,
        symbol: usize,
        reward: f32,
        learning_rate: f32,
    ) {
        let reward = finite_or(reward, 0.0).clamp(0.0, 1.0);
        let rate = finite_or(learning_rate, LIVE_SIGNAL_LEARNING_RATE).clamp(0.0, 1.0);
        if rate <= 0.0 || reward <= 0.05 {
            return;
        }
        let row = &mut self.prod[meaning.index()];
        let chosen = symbol % N_LIVE_SYMBOLS;
        let weight = rate * reward * 0.75;
        for (index, value) in row.iter_mut().enumerate() {
            if index == chosen {
                *value += weight * (1.0 - *value);
            } else {
                *value *= 1.0 - weight;
            }
        }
        normalize_row(row);
    }

    /// True when every row is a finite, normalised distribution. Used by tests
    /// and by defensive telemetry checks.
    pub fn is_bounded(&self) -> bool {
        self.prod.iter().all(|row| row_is_bounded(row))
            && self.interp.iter().all(|row| row_is_bounded(row))
    }

    /// Production row for a meaning, read-only (inspector/CSV helpers).
    pub fn production_row(&self, meaning: LiveSignalMeaning) -> &[f32; N_LIVE_SYMBOLS] {
        &self.prod[meaning.index()]
    }

    /// Interpretation row for a symbol, read-only (inspector/CSV helpers).
    pub fn interpretation_row(&self, symbol: usize) -> &[f32; N_LIVE_MEANINGS] {
        &self.interp[symbol % N_LIVE_SYMBOLS]
    }
}

/// Measurements over one window of real live events.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LiveSignalWindowMetrics {
    /// Number of signals actually spoken in this window.
    pub events: u64,
    /// Number of signals actually heard and judged in this window.
    pub decode_trials: u64,
    /// Fraction of heard symbols decoded to the speaker's real context.
    pub accuracy: f32,
    /// Uniform-guess baseline for [`Self::accuracy`].
    pub chance_accuracy: f32,
    /// Plug-in `I(symbol; speaker context)` in bits over spoken events.
    pub mi_bits: f32,
    /// Distinct symbols spoken at least once in this window.
    pub symbols_in_use: usize,
}

/// Consensus of one tribe's live production events.
#[derive(Clone, Debug, PartialEq)]
pub struct TribeSignalConsensus {
    pub tribe_id: u32,
    /// Signals produced by members of this tribe.
    pub events: u64,
    /// Distinct symbols used by the tribe.
    pub symbols_in_use: usize,
    /// Weighted fraction of events following the tribe's modal symbol for
    /// their context. `0` when the tribe has not spoken.
    pub consensus: f32,
    /// Modal symbol per meaning, in canonical meaning order.
    pub modal_symbols: [usize; N_LIVE_MEANINGS],
}

/// Full live signaling report built only from observed events.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LiveSignalReport {
    /// All events since world start/load.
    pub cumulative: LiveSignalWindowMetrics,
    /// First [`LIVE_METRIC_WINDOW`] events; useful as a baseline.
    pub early: LiveSignalWindowMetrics,
    /// Most recent [`LIVE_METRIC_WINDOW`] events.
    pub recent: LiveSignalWindowMetrics,
    /// One row per tribe that has produced a signal.
    pub tribe_consensus: Vec<TribeSignalConsensus>,
}

impl LiveSignalReport {
    /// Whether the recent window has enough evidence to compare against the
    /// early window.
    pub fn has_comparison(&self) -> bool {
        self.early.decode_trials >= 8 && self.recent.decode_trials >= 8
    }

    /// Change in decoding accuracy from the early window to the recent one.
    pub fn accuracy_gain(&self) -> f32 {
        self.recent.accuracy - self.early.accuracy
    }

    /// Change in mutual information from the early window to the recent one.
    pub fn mi_gain(&self) -> f32 {
        self.recent.mi_bits - self.early.mi_bits
    }

    /// Mean consensus across tribes with at least one event.
    pub fn mean_tribe_consensus(&self) -> f32 {
        let mut sum = 0.0;
        let mut count = 0usize;
        for tribe in &self.tribe_consensus {
            if tribe.events > 0 {
                sum += tribe.consensus;
                count += 1;
            }
        }
        if count == 0 {
            0.0
        } else {
            sum / count as f32
        }
    }
}

#[derive(Clone, Debug, Default)]
struct Counts {
    joint: [[u64; N_LIVE_MEANINGS]; N_LIVE_SYMBOLS],
    decodes: u64,
    correct: u64,
}

impl Counts {
    fn record_production(&mut self, symbol: usize, meaning: LiveSignalMeaning) {
        self.joint[symbol % N_LIVE_SYMBOLS][meaning.index()] =
            self.joint[symbol % N_LIVE_SYMBOLS][meaning.index()].saturating_add(1);
    }

    fn record_decode(&mut self, correct: bool) {
        self.decodes = self.decodes.saturating_add(1);
        if correct {
            self.correct = self.correct.saturating_add(1);
        }
    }

    fn events(&self) -> u64 {
        self.joint
            .iter()
            .flat_map(|row| row.iter())
            .copied()
            .sum::<u64>()
    }

    fn metrics(&self) -> LiveSignalWindowMetrics {
        let events = self.events();
        let decode_trials = self.decodes;
        LiveSignalWindowMetrics {
            events,
            decode_trials,
            accuracy: if decode_trials == 0 {
                0.0
            } else {
                (self.correct as f32 / decode_trials as f32).clamp(0.0, 1.0)
            },
            chance_accuracy: 1.0 / N_LIVE_MEANINGS as f32,
            mi_bits: mutual_information_bits(&self.joint),
            symbols_in_use: self
                .joint
                .iter()
                .filter(|row| row.iter().any(|&n| n > 0))
                .count(),
        }
    }
}

#[derive(Clone, Debug)]
struct TribeCounts {
    tribe_id: u32,
    joint: [[u64; N_LIVE_MEANINGS]; N_LIVE_SYMBOLS],
}

impl TribeCounts {
    fn events(&self) -> u64 {
        self.joint
            .iter()
            .flat_map(|row| row.iter())
            .copied()
            .sum::<u64>()
    }

    fn consensus(&self) -> TribeSignalConsensus {
        let events = self.events();
        let mut modal_symbols = [0usize; N_LIVE_MEANINGS];
        let mut matched = 0u64;
        for (meaning, modal) in modal_symbols.iter_mut().enumerate() {
            let mut best_symbol = 0usize;
            let mut best_count = 0u64;
            for symbol in 0..N_LIVE_SYMBOLS {
                let count = self.joint[symbol][meaning];
                if count > best_count {
                    best_count = count;
                    best_symbol = symbol;
                }
            }
            *modal = best_symbol;
            matched = matched.saturating_add(best_count);
        }
        let symbols_in_use = self
            .joint
            .iter()
            .filter(|row| row.iter().any(|&n| n > 0))
            .count();
        TribeSignalConsensus {
            tribe_id: self.tribe_id,
            events,
            symbols_in_use,
            consensus: if events == 0 {
                0.0
            } else {
                (matched as f32 / events as f32).clamp(0.0, 1.0)
            },
            modal_symbols,
        }
    }
}

/// Live event collector. It accumulates only what the simulation actually
/// spoke and heard; the standalone lab is never consulted.
#[derive(Clone, Debug)]
pub struct LiveSignalTelemetry {
    cumulative: Counts,
    early: Counts,
    early_events: u64,
    early_decodes: u64,
    recent_production: VecDeque<(u8, u8)>,
    recent_decode: VecDeque<bool>,
    tribes: Vec<TribeCounts>,
}

impl Default for LiveSignalTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveSignalTelemetry {
    pub fn new() -> Self {
        Self {
            cumulative: Counts::default(),
            early: Counts::default(),
            early_events: 0,
            early_decodes: 0,
            recent_production: VecDeque::with_capacity(LIVE_METRIC_WINDOW),
            recent_decode: VecDeque::with_capacity(LIVE_METRIC_WINDOW),
            tribes: Vec::with_capacity(MAX_LIVE_TRIBES),
        }
    }

    /// One real spoken signal.
    pub fn record_production(
        &mut self,
        tribe_id: Option<u32>,
        symbol: usize,
        meaning: LiveSignalMeaning,
    ) {
        let symbol = symbol % N_LIVE_SYMBOLS;
        self.cumulative.record_production(symbol, meaning);
        if self.early_events < LIVE_METRIC_WINDOW as u64 {
            self.early.record_production(symbol, meaning);
            self.early_events = self.early_events.saturating_add(1);
        }
        if self.recent_production.len() >= LIVE_METRIC_WINDOW {
            self.recent_production.pop_front();
        }
        self.recent_production
            .push_back((symbol as u8, meaning.index() as u8));
        if let Some(tribe) = tribe_id {
            if let Some(row) = self.tribe_mut(tribe) {
                row.joint[symbol][meaning.index()] =
                    row.joint[symbol][meaning.index()].saturating_add(1);
            }
        }
    }

    /// One real heard signal, judged against the speaker's actual context.
    pub fn record_decoding(&mut self, _tribe_id: Option<u32>, correct: bool) {
        self.cumulative.record_decode(correct);
        if self.early_decodes < LIVE_METRIC_WINDOW as u64 {
            self.early.record_decode(correct);
            self.early_decodes = self.early_decodes.saturating_add(1);
        }
        if self.recent_decode.len() >= LIVE_METRIC_WINDOW {
            self.recent_decode.pop_front();
        }
        self.recent_decode.push_back(correct);
    }

    fn tribe_mut(&mut self, tribe_id: u32) -> Option<&mut TribeCounts> {
        if let Some(index) = self.tribes.iter().position(|t| t.tribe_id == tribe_id) {
            return self.tribes.get_mut(index);
        }
        if self.tribes.len() >= MAX_LIVE_TRIBES {
            return None;
        }
        self.tribes.push(TribeCounts {
            tribe_id,
            joint: [[0; N_LIVE_MEANINGS]; N_LIVE_SYMBOLS],
        });
        self.tribes.last_mut()
    }

    fn recent_counts(&self) -> Counts {
        let mut counts = Counts::default();
        for &(symbol, meaning) in &self.recent_production {
            let meaning = LiveSignalMeaning::from_index(meaning as usize);
            counts.record_production(symbol as usize, meaning);
        }
        for &correct in &self.recent_decode {
            counts.record_decode(correct);
        }
        counts
    }

    /// Build a report from the accumulated live events.
    pub fn report(&self) -> LiveSignalReport {
        LiveSignalReport {
            cumulative: self.cumulative.metrics(),
            early: self.early.metrics(),
            recent: self.recent_counts().metrics(),
            tribe_consensus: self.tribes.iter().map(TribeCounts::consensus).collect(),
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Number of events observed. Cheap health check for the UI and tests.
    pub fn total_events(&self) -> u64 {
        self.cumulative.events()
    }
}

fn mutual_information_bits(joint: &[[u64; N_LIVE_MEANINGS]; N_LIVE_SYMBOLS]) -> f32 {
    let total: u64 = joint.iter().flat_map(|row| row.iter()).copied().sum();
    if total == 0 {
        return 0.0;
    }
    let mut symbol_totals = [0u64; N_LIVE_SYMBOLS];
    let mut meaning_totals = [0u64; N_LIVE_MEANINGS];
    for symbol in 0..N_LIVE_SYMBOLS {
        for meaning in 0..N_LIVE_MEANINGS {
            let n = joint[symbol][meaning];
            symbol_totals[symbol] += n;
            meaning_totals[meaning] += n;
        }
    }
    let total_f = total as f32;
    let mut mi = 0.0f32;
    for symbol in 0..N_LIVE_SYMBOLS {
        for meaning in 0..N_LIVE_MEANINGS {
            let n = joint[symbol][meaning];
            if n == 0 {
                continue;
            }
            let p_xy = n as f32 / total_f;
            let p_x = symbol_totals[symbol] as f32 / total_f;
            let p_y = meaning_totals[meaning] as f32 / total_f;
            let denominator = (p_x * p_y).max(EPS);
            mi += p_xy * (p_xy / denominator).max(EPS).log2();
        }
    }
    mi.max(0.0)
}

fn normalize_row(row: &mut [f32]) {
    let sum: f32 = row
        .iter()
        .filter(|value| value.is_finite() && **value > 0.0)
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

fn row_is_bounded(row: &[f32]) -> bool {
    if row.is_empty() {
        return true;
    }
    let mut sum = 0.0f32;
    for value in row {
        if !value.is_finite() || *value < 0.0 {
            return false;
        }
        sum += *value;
    }
    (sum - 1.0).abs() <= 1.0e-3
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0usize;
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

fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        fallback
    }
}

/// Deterministic SplitMix64 local to this module. It never touches world RNG.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seeded_speakers(count: usize) -> Vec<LiveSignalCode> {
        (0..count)
            .map(|index| LiveSignalCode::newborn(0x51A9_0000 + index as u64 * 7919))
            .collect()
    }

    fn aggregate_joint(speakers: &[LiveSignalCode]) -> [[u64; N_LIVE_MEANINGS]; N_LIVE_SYMBOLS] {
        let mut joint = [[0u64; N_LIVE_MEANINGS]; N_LIVE_SYMBOLS];
        for speaker in speakers {
            for meaning in LiveSignalMeaning::ALL {
                let symbol = speaker.produce(meaning);
                joint[symbol][meaning.index()] += 1;
            }
        }
        joint
    }

    #[test]
    fn newborn_code_is_deterministic_bounded_and_has_no_fixed_vocabulary() {
        let a = LiveSignalCode::newborn(12345);
        let b = LiveSignalCode::newborn(12345);
        assert_eq!(a, b, "same seed must produce the same code");
        assert!(a.is_bounded());
        // Independent seeds must not magically agree on every context.
        let mut different = 0;
        for seed in 1..32u64 {
            let other = LiveSignalCode::newborn(seed);
            for meaning in LiveSignalMeaning::ALL {
                if other.produce(meaning) != a.produce(meaning) {
                    different += 1;
                }
            }
        }
        assert!(
            different > 0,
            "a random code must be able to differ between founders"
        );
    }

    #[test]
    fn live_feedback_improves_decoding_and_population_mi() {
        // A small closed population. Every round one citizen speaks and every
        // other citizen is a grounded listener; next round the role rotates.
        let mut agents = seeded_speakers(12);
        let before_mi = mutual_information_bits(&aggregate_joint(&agents));
        let mut before_correct = 0usize;
        let mut before_total = 0usize;
        for listener in &agents {
            for meaning in LiveSignalMeaning::ALL {
                let symbol = agents[0].produce(meaning);
                before_total += 1;
                if listener.decode(symbol) == meaning {
                    before_correct += 1;
                }
            }
        }

        for round in 0..160usize {
            let speaker = round % agents.len();
            let meaning = LiveSignalMeaning::ALL[(round / agents.len()) % N_LIVE_MEANINGS];
            let symbol = agents[speaker].produce(meaning);
            for listener in 0..agents.len() {
                if listener == speaker {
                    continue;
                }
                agents[listener].observe(symbol, meaning, 1.0, LIVE_SIGNAL_LEARNING_RATE);
                agents[listener].align_production(meaning, symbol, 1.0, LIVE_SIGNAL_LEARNING_RATE);
            }
            agents[speaker].learn_production(meaning, symbol, 1.0, LIVE_SIGNAL_LEARNING_RATE);
        }

        let after_mi = mutual_information_bits(&aggregate_joint(&agents));
        let mut after_correct = 0usize;
        let mut after_total = 0usize;
        for listener in &agents {
            for meaning in LiveSignalMeaning::ALL {
                let symbol = agents[0].produce(meaning);
                after_total += 1;
                if listener.decode(symbol) == meaning {
                    after_correct += 1;
                }
            }
        }
        let before_rate = before_correct as f32 / before_total.max(1) as f32;
        let after_rate = after_correct as f32 / after_total.max(1) as f32;
        assert!(
            after_rate > before_rate + 0.35,
            "decoding should improve from a random start: {before_rate} -> {after_rate}"
        );
        assert!(
            after_mi > before_mi + 0.25,
            "population MI should improve as codes align: {before_mi} -> {after_mi}"
        );
    }

    #[test]
    fn inheritance_preserves_a_code_and_mutation_stays_bounded() {
        let mut parent = LiveSignalCode::newborn(77);
        for meaning in LiveSignalMeaning::ALL {
            let symbol = parent.produce(meaning);
            parent.observe(symbol, meaning, 1.0, LIVE_SIGNAL_LEARNING_RATE);
            parent.learn_production(meaning, symbol, 1.0, LIVE_SIGNAL_LEARNING_RATE);
        }
        let exact = parent.inherit();
        assert_eq!(exact, parent, "exact inheritance must preserve the code");
        for meaning in LiveSignalMeaning::ALL {
            assert_eq!(
                exact.produce(meaning),
                parent.produce(meaning),
                "child must reproduce the parent's symbol"
            );
        }
        for seed in 0..64u64 {
            let child = parent.inherit_mutated(seed);
            assert!(child.is_bounded(), "mutated child must stay bounded");
            let matches = LiveSignalMeaning::ALL
                .iter()
                .filter(|&&m| child.produce(m) == parent.produce(m))
                .count();
            assert!(
                matches >= 2,
                "mutation must not erase the inherited convention (seed {seed})"
            );
        }
    }

    #[test]
    fn malformed_inputs_are_safe() {
        let mut code = LiveSignalCode::newborn(3);
        let _ = code.decode(usize::MAX);
        let _ = code.decode(999_999);
        let _ = code.produce(LiveSignalMeaning::from_index(usize::MAX));
        code.observe(
            usize::MAX,
            LiveSignalMeaning::Place,
            f32::NAN,
            f32::INFINITY,
        );
        code.learn_production(LiveSignalMeaning::Food, usize::MAX, -7.0, -2.0);
        code.align_production(LiveSignalMeaning::Danger, usize::MAX, f32::NAN, 0.2);
        assert!(code.is_bounded());
        assert!(code
            .production_row(LiveSignalMeaning::Place)
            .iter()
            .all(|v| v.is_finite()));
    }

    #[test]
    fn telemetry_uses_only_recorded_live_events() {
        let mut telemetry = LiveSignalTelemetry::new();
        assert_eq!(telemetry.report().cumulative.events, 0);
        let mut code = LiveSignalCode::newborn(11);
        let symbol = code.produce(LiveSignalMeaning::Food);
        telemetry.record_production(Some(7), symbol, LiveSignalMeaning::Food);
        telemetry.record_decoding(Some(7), code.decode(symbol) == LiveSignalMeaning::Food);
        let report = telemetry.report();
        assert_eq!(report.cumulative.events, 1);
        assert_eq!(report.cumulative.decode_trials, 1);
        assert_eq!(report.tribe_consensus.len(), 1);
        assert_eq!(report.tribe_consensus[0].tribe_id, 7);
        assert!(report.cumulative.mi_bits >= 0.0);

        // No event, no metric: there is no fallback to a lab result.
        telemetry.reset();
        let empty = telemetry.report();
        assert_eq!(empty.cumulative.events, 0);
        assert_eq!(empty.cumulative.mi_bits, 0.0);
        assert_eq!(empty.early.accuracy, 0.0);
        let _ = code.observe(0, LiveSignalMeaning::Food, 1.0, 0.1);
    }

    #[test]
    fn recent_window_metric_sees_improvement() {
        let mut telemetry = LiveSignalTelemetry::new();
        // Early random guesses: 1 in 4 correct.
        for index in 0..LIVE_METRIC_WINDOW {
            telemetry.record_production(None, index % N_LIVE_SYMBOLS, LiveSignalMeaning::Food);
            telemetry.record_decoding(None, index % 4 == 0);
        }
        // Later the same code is decoded correctly.
        for _ in 0..LIVE_METRIC_WINDOW {
            telemetry.record_production(None, 0, LiveSignalMeaning::Food);
            telemetry.record_decoding(None, true);
        }
        let report = telemetry.report();
        assert!(report.recent.accuracy > report.early.accuracy);
        assert!(report.recent.mi_bits >= report.early.mi_bits);
    }
}
