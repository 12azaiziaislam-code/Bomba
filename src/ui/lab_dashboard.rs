//! Compact research dashboard for the in-game lab.
//!
//! The dashboard runs five *small* deterministic experiments from the existing
//! lab modules on a background thread, then renders their real curves with
//! `egui::Painter`. It never invents data: a metric with no observations is
//! shown as `n/a`, and a chart without finite samples says so.
//!
//! Everything except the egui paint calls is pure and unit-tested:
//!
//! * [`build_dashboard`] produces the five datasets from one seed;
//! * [`chart_scale`] maps finite values onto the plot range;
//! * [`bounded_indices`] bounds how many points a chart or CSV can contain;
//! * [`format_*`] helpers attach units and use `n/a` for non-finite values;
//! * [`render_csv`] exports exactly the series visible on the selected card.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{SystemTime, UNIX_EPOCH};

use eframe::egui::{
    self, Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2,
};

use crate::lab_core::{self, CoreConfig};
use crate::lab_culture::{CultureConfig, CultureSim};
use crate::lab_genome::LabArch;
use crate::lab_openended::{OpenEndedConfig, OpenEndedEngine, OpenEndedMetrics};
use crate::lab_signaling::{self, SignalingConfig};
use crate::lab_tools::{CountStats, Task, ToolKind, ToolLab, COUNT_BUCKET_LABELS};

use super::theme;

/// Fixed seed used by the in-game dashboard. Tests reuse it so the displayed
/// curves are reproducible.
pub const DASHBOARD_SEED: u64 = 0x5EED_D45B_0A2D_2026;
/// Maximum samples drawn for one chart series (and written to CSV).
pub const MAX_CHART_POINTS: usize = 240;
/// Bounded evolution experiment: ticks.
const EVO_TICKS: u32 = 160;
/// Bounded evolution experiment: agents.
const EVO_AGENTS: usize = 24;
/// Bounded evolution experiment: world edge in cells.
const EVO_WORLD: usize = 36;
/// Bounded evolution experiment: sampling interval in ticks.
const EVO_REPORT_EVERY: u32 = 8;
/// Bounded signaling experiment: generations.
const SIG_GENERATIONS: usize = 24;
/// Bounded signaling experiment: agents.
const SIG_AGENTS: usize = 12;
/// Bounded signaling experiment: training games per agent/gen.
const SIG_EPISODES: usize = 16;
/// Bounded signaling experiment: held-out evaluation games per gen.
const SIG_EVAL_EPISODES: usize = 96;
/// Bounded culture experiment: generations.
const CULTURE_GENERATIONS: u32 = 40;
/// Bounded culture experiment: agents per generation.
const CULTURE_AGENTS: usize = 40;
/// Bounded open-ended experiment: generations.
const OE_GENERATIONS: usize = 24;
/// Bounded open-ended experiment: population.
const OE_POPULATION: usize = 32;

// ---------------------------------------------------------------------------
// Formatters
// ---------------------------------------------------------------------------

/// Integer count with `n/a` for non-finite values.
pub fn format_count(value: f32) -> String {
    if value.is_finite() {
        format!("{value:.0}")
    } else {
        "n/a".to_string()
    }
}

/// Count with an explicit unit, e.g. `24 agents`.
pub fn format_count_unit(value: f32, unit: &str) -> String {
    if value.is_finite() {
        format!("{} {unit}", format_count(value))
    } else {
        "n/a".to_string()
    }
}

/// A rate in `0..=1` as a percentage.
pub fn format_rate(value: f32) -> String {
    if value.is_finite() {
        format!("{:.1}%", value * 100.0)
    } else {
        "n/a".to_string()
    }
}

/// A rate derived from a numerator/denominator. Empty samples are `n/a`.
pub fn format_rate_opt(value: Option<f32>) -> String {
    value.map(format_rate).unwrap_or_else(|| "n/a".to_string())
}

/// A rate plus its sample count, e.g. `62.5% (n=80)`.
pub fn format_rate_n(value: Option<f32>, n: u64) -> String {
    match value {
        Some(rate) if n > 0 => format!("{} (n={n})", format_rate(rate)),
        _ => "n/a".to_string(),
    }
}

/// Percentage-point difference, e.g. `+18.3 pp`.
pub fn format_percentage_points(value: Option<f32>) -> String {
    match value {
        Some(value) if value.is_finite() => format!("{:+.1} pp", value * 100.0),
        _ => "n/a".to_string(),
    }
}

/// Mutual information in bits.
pub fn format_bits(value: f32) -> String {
    if value.is_finite() {
        format!("{value:.3} bits")
    } else {
        "n/a".to_string()
    }
}

/// Mean organism energy with its unit.
pub fn format_energy(value: f32) -> String {
    if value.is_finite() {
        format!("{value:.3} energy")
    } else {
        "n/a".to_string()
    }
}

/// Signed energy change with its unit.
pub fn format_signed_energy(value: f32) -> String {
    if value.is_finite() {
        format!("{value:+.4} energy")
    } else {
        "n/a".to_string()
    }
}

/// A cultural level with its unit.
pub fn format_level(value: f32) -> String {
    if value.is_finite() {
        format!("{value:.2} level")
    } else {
        "n/a".to_string()
    }
}

/// A value already normalised into `0..=1`.
pub fn format_fraction(value: f32) -> String {
    if value.is_finite() {
        format!("{value:.3} (0-1)")
    } else {
        "n/a".to_string()
    }
}

/// Compact axis tick. Uses enough decimals to avoid collapsing distinct ticks.
pub fn format_axis(value: f32) -> String {
    if !value.is_finite() {
        return "n/a".to_string();
    }
    let magnitude = value.abs();
    if magnitude >= 100.0 {
        format!("{value:.0}")
    } else if magnitude >= 10.0 {
        format!("{value:.1}")
    } else if magnitude >= 1.0 {
        format!("{value:.2}")
    } else if magnitude == 0.0 {
        "0".to_string()
    } else {
        format!("{value:.3}")
    }
}

/// Axis label for a value, using percent for fraction charts.
pub fn format_axis_value(value: f32, unit: &str) -> String {
    if !value.is_finite() {
        "n/a".to_string()
    } else if unit.starts_with("fraction") {
        format!("{:.0}%", value * 100.0)
    } else {
        format_axis(value)
    }
}

/// A chart value plus its unit, e.g. `1.235 bits` or `34.0%`.
pub fn format_chart_value(value: f32, unit: &str) -> String {
    if !value.is_finite() {
        "n/a".to_string()
    } else if unit.starts_with("fraction") {
        format!("{:.1}%", value * 100.0)
    } else {
        format!("{} {unit}", format_axis(value))
    }
}

fn ratio(numerator: u64, denominator: u64) -> Option<f32> {
    (denominator > 0).then(|| numerator as f32 / denominator as f32)
}

// ---------------------------------------------------------------------------
// Data model
// ---------------------------------------------------------------------------

/// One chart line. Non-finite values are gaps, not zeroes.
#[derive(Clone, Debug, PartialEq)]
pub struct Series {
    pub label: String,
    pub color: Color32,
    pub values: Vec<f32>,
}

impl Series {
    fn new(label: impl Into<String>, color: Color32, values: Vec<f32>) -> Self {
        Self {
            label: label.into(),
            color,
            values,
        }
    }

    /// Last finite value, used by the legend so a reader sees the current
    /// number without hovering.
    pub fn last_finite(&self) -> Option<f32> {
        self.values
            .iter()
            .rev()
            .copied()
            .find(|value| value.is_finite())
    }
}

/// Chart variants rendered by the Painter backend.
#[derive(Clone, Debug, PartialEq)]
pub enum ChartKind {
    Lines {
        x_label: &'static str,
        x_start: f32,
        x_end: f32,
        series: Vec<Series>,
    },
    Bars {
        categories: Vec<&'static str>,
        values: Vec<Option<f32>>,
    },
}

/// A self-contained chart specification. All text is owned/static so the data
/// can cross the worker thread boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct ChartSpec {
    pub title: &'static str,
    pub y_unit: &'static str,
    pub y_bounds: Option<(f32, f32)>,
    pub kind: ChartKind,
}

impl ChartSpec {
    fn lines(
        title: &'static str,
        y_unit: &'static str,
        x_label: &'static str,
        x_start: f32,
        x_end: f32,
        y_bounds: Option<(f32, f32)>,
        series: Vec<Series>,
    ) -> Self {
        Self {
            title,
            y_unit,
            y_bounds,
            kind: ChartKind::Lines {
                x_label,
                x_start,
                x_end,
                series,
            },
        }
    }

    fn bars(
        title: &'static str,
        y_unit: &'static str,
        categories: Vec<&'static str>,
        values: Vec<Option<f32>>,
    ) -> Self {
        Self {
            title,
            y_unit,
            y_bounds: Some((0.0, 1.0)),
            kind: ChartKind::Bars { categories, values },
        }
    }
}

/// A metric row with its unit already baked into the formatted value.
#[derive(Clone, Debug, PartialEq)]
pub struct MetricRow {
    pub label: &'static str,
    pub value: String,
    pub color: Color32,
}

/// Evolution experiment: evolving versus frozen (mutation disabled) controls.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EvolutionData {
    pub ticks: u32,
    pub evolving_population: Vec<f32>,
    pub evolving_energy: Vec<f32>,
    pub frozen_population: Vec<f32>,
    pub frozen_energy: Vec<f32>,
    pub evolving_final_population: u32,
    pub frozen_final_population: u32,
    pub evolving_mean_energy: f32,
    pub frozen_mean_energy: f32,
    pub learning_delta: f32,
    pub births: u64,
    pub deaths: u64,
}

/// Signaling experiment curves and final measurements.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SignalingData {
    pub accuracy: Vec<f32>,
    pub mi_bits: Vec<f32>,
    pub compositionality: Vec<f32>,
    pub stability: Vec<f32>,
    pub transmission_fidelity: Vec<f32>,
    pub final_mi_bits: f32,
    pub chance_mi_bits: f32,
    pub final_accuracy: f32,
    pub baseline_accuracy: f32,
    pub final_compositionality: f32,
    pub final_stability: f32,
    pub mean_transmission_fidelity: Option<f32>,
    pub distinct_symbols: usize,
    pub generations: usize,
}

/// Cumulative-culture curves and totals.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CultureData {
    pub best: Vec<f32>,
    pub mean: Vec<f32>,
    pub peak: Vec<f32>,
    pub fidelity: Vec<f32>,
    pub cumulative_losses: Vec<f32>,
    pub best_level: f32,
    pub mean_level: f32,
    pub peak_level: f32,
    pub transmission_fidelity: Option<f32>,
    pub loss_events: u64,
    pub transmissions: u64,
    pub improvements: u64,
    pub known_traits: u32,
    pub generations: u32,
}

/// Tool-use and counting outcomes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToolsData {
    pub tasks_with_tool: u64,
    pub tasks_without_tool: u64,
    pub success_with_tool: Option<f32>,
    pub success_without_tool: Option<f32>,
    pub counting_trials: u64,
    pub counting_exact: Option<f32>,
    pub counting_accuracy_by_bucket: Vec<Option<f32>>,
    pub counting_mean_relative_error: Option<f32>,
    pub tool_uses: u64,
}

/// Open-ended search curves and final archive/grid state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OpenEndedData {
    pub coverage: Vec<f32>,
    pub qd_score: Vec<f32>,
    pub novelty_mean: Vec<f32>,
    pub archive_size: Vec<f32>,
    pub final_coverage: f32,
    pub final_qd_score: f32,
    pub final_novelty_mean: f32,
    pub final_novelty_max: f32,
    pub archive_size_final: usize,
    pub archive_capacity: usize,
    pub best_fitness: f32,
    pub mean_fitness: f32,
    pub filled: usize,
    pub capacity: usize,
    pub frontier: usize,
    pub generations: usize,
}

/// All five cards plus the seed that produced them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DashboardData {
    pub seed: u64,
    pub evolution: EvolutionData,
    pub signaling: SignalingData,
    pub culture: CultureData,
    pub tools: ToolsData,
    pub openended: OpenEndedData,
}

/// Cards selectable in the dashboard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DashboardCard {
    Evolution,
    Signaling,
    Culture,
    Tools,
    OpenEndedness,
}

impl DashboardCard {
    pub const ALL: [Self; 5] = [
        Self::Evolution,
        Self::Signaling,
        Self::Culture,
        Self::Tools,
        Self::OpenEndedness,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Self::Evolution => "Evolution",
            Self::Signaling => "Signaling",
            Self::Culture => "Culture",
            Self::Tools => "Tools",
            Self::OpenEndedness => "Open-endedness",
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::Evolution => "evolution",
            Self::Signaling => "signaling",
            Self::Culture => "culture",
            Self::Tools => "tools",
            Self::OpenEndedness => "openended",
        }
    }
}

// ---------------------------------------------------------------------------
// Experiment drivers
// ---------------------------------------------------------------------------

/// Runs all five bounded experiments. This is deterministic for a fixed seed
/// and is intended to be called from a worker thread, never the paint thread.
pub fn build_dashboard(seed: u64) -> DashboardData {
    DashboardData {
        seed,
        evolution: build_evolution(seed),
        signaling: build_signaling(seed),
        culture: build_culture(seed),
        tools: build_tools(seed),
        openended: build_openended(seed),
    }
}

fn build_evolution(seed: u64) -> EvolutionData {
    let base = CoreConfig {
        seed,
        agents: EVO_AGENTS,
        ticks: EVO_TICKS,
        world_w: EVO_WORLD,
        world_h: EVO_WORLD,
        food_density: 0.35,
        mutation: 0.08,
        hidden: 12,
        use_gpu: false,
        report_every: EVO_REPORT_EVERY,
    };
    let evolving = lab_core::run(base.clone());
    let mut frozen_config = base;
    frozen_config.mutation = 0.0;
    let frozen = lab_core::run(frozen_config);

    let evolving_report = evolving.report();
    let frozen_report = frozen.report();
    EvolutionData {
        ticks: EVO_TICKS,
        evolving_population: evolving_report
            .samples
            .iter()
            .map(|sample| sample.population as f32)
            .collect(),
        evolving_energy: evolving_report
            .samples
            .iter()
            .map(|sample| sample.mean_energy)
            .collect(),
        frozen_population: frozen_report
            .samples
            .iter()
            .map(|sample| sample.population as f32)
            .collect(),
        frozen_energy: frozen_report
            .samples
            .iter()
            .map(|sample| sample.mean_energy)
            .collect(),
        evolving_final_population: evolving_report.final_population(),
        frozen_final_population: frozen_report.final_population(),
        evolving_mean_energy: evolving_report.final_mean_energy(),
        frozen_mean_energy: frozen_report.final_mean_energy(),
        learning_delta: evolving_report.learning_delta(),
        births: evolving_report.total_births(),
        deaths: evolving_report.total_deaths(),
    }
}

fn build_signaling(seed: u64) -> SignalingData {
    let config = SignalingConfig {
        seed,
        variants: 3,
        agents: SIG_AGENTS,
        generations: SIG_GENERATIONS,
        episodes_per_agent: SIG_EPISODES,
        eval_episodes: SIG_EVAL_EPISODES,
        bottleneck: lab_signaling::N_CATEGORIES * 3,
        ..SignalingConfig::default()
    };
    let report = lab_signaling::run_signaling(&config);
    let mut metrics: Vec<_> = report.history.iter().collect();
    metrics.insert(0, &report.baseline);

    SignalingData {
        accuracy: metrics.iter().map(|m| m.accuracy).collect(),
        mi_bits: metrics.iter().map(|m| m.mi_bits).collect(),
        compositionality: metrics.iter().map(|m| m.compositionality).collect(),
        stability: metrics.iter().map(|m| m.stability).collect(),
        transmission_fidelity: metrics.iter().map(|m| m.transmission_fidelity).collect(),
        final_mi_bits: report.final_metrics().mi_bits,
        chance_mi_bits: report.final_metrics().chance_mi_bits,
        final_accuracy: report.final_metrics().accuracy,
        baseline_accuracy: report.baseline.accuracy,
        final_compositionality: report.final_metrics().compositionality,
        final_stability: report.final_metrics().stability,
        mean_transmission_fidelity: (report.history.len() > 1)
            .then(|| report.mean_transmission_fidelity()),
        distinct_symbols: report.final_metrics().distinct_symbols,
        generations: report.history.len(),
    }
}

fn build_culture(seed: u64) -> CultureData {
    let config = CultureConfig {
        seed,
        agents: CULTURE_AGENTS,
        generations: CULTURE_GENERATIONS,
        traits: 8,
        initial_traits: 2,
        teaching_pairs: 40,
        innovation_rate: 0.10,
        discovery_rate: 0.03,
        vertical: 0.6,
        book_rate: 0.3,
        book_use: 0.6,
        noise: 0.10,
    };
    let report = CultureSim::new(config).run();

    let mut cumulative = 0.0f32;
    let cumulative_losses = report
        .samples
        .iter()
        .map(|sample| {
            cumulative += sample.loss_events as f32;
            cumulative
        })
        .collect();

    CultureData {
        best: report.best_curve(),
        mean: report
            .samples
            .iter()
            .map(|sample| sample.mean_level)
            .collect(),
        peak: report.peak_curve(),
        fidelity: report
            .samples
            .iter()
            .map(|sample| {
                if sample.transmissions == 0 {
                    f32::NAN
                } else {
                    sample.mean_fidelity
                }
            })
            .collect(),
        cumulative_losses,
        best_level: report.best_level,
        mean_level: report.mean_level,
        peak_level: report.peak_level,
        transmission_fidelity: (report.transmissions > 0).then_some(report.transmission_fidelity),
        loss_events: report.loss_events,
        transmissions: report.transmissions,
        improvements: report.improvements,
        known_traits: report.known_traits,
        generations: report.generations,
    }
}

fn build_tools(seed: u64) -> ToolsData {
    let mut lab = ToolLab::new(seed);
    let task = Task::new(ToolKind::Dig, 0.55);
    // Paired fresh agents isolate the causal tool effect: both sides start at
    // the same competence and neither accumulates learning across trials.
    for _ in 0..60 {
        let with_tool = lab.spawn_agent(0.35).expect("tool lab has room");
        let bare = lab.spawn_agent(0.35).expect("tool lab has room");
        let _ = lab.give_tool(with_tool, ToolKind::Dig, 0.90);
        let _ = lab.perform_task(with_tool, task, true);
        let _ = lab.perform_task(bare, task, false);
    }

    // Counting: an adaptive counter samples every bucket twenty times. The
    // competence reward on exact answers is part of the real lab behaviour.
    let counter = lab.spawn_agent(0.50).expect("tool lab has room");
    for _ in 0..20 {
        for count in [2u32, 7, 14, 32, 70, 140] {
            let _ = lab.count(counter, count);
        }
    }

    let stats = lab.stats;
    let counting: &CountStats = &lab.counting;
    let exact_trials: u64 = counting.buckets.iter().map(|bucket| bucket.exact).sum();
    let trials = counting.trials();
    let accuracy_by_bucket = counting
        .buckets
        .iter()
        .map(|bucket| (bucket.trials > 0).then(|| bucket.exact_rate()))
        .collect();

    ToolsData {
        tasks_with_tool: stats.tasks_with_tool,
        tasks_without_tool: stats.tasks_without_tool,
        success_with_tool: (stats.tasks_with_tool > 0).then(|| stats.success_rate_with_tools()),
        success_without_tool: (stats.tasks_without_tool > 0)
            .then(|| stats.success_rate_without_tools()),
        counting_trials: trials,
        counting_exact: ratio(exact_trials, trials),
        counting_accuracy_by_bucket: accuracy_by_bucket,
        counting_mean_relative_error: (trials > 0).then(|| counting.mean_relative_error()),
        tool_uses: stats.tool_uses,
    }
}

fn build_openended(seed: u64) -> OpenEndedData {
    let config = OpenEndedConfig {
        population: OE_POPULATION,
        resolution: 8,
        novelty_k: 8,
        archive_capacity: 256,
        ..OpenEndedConfig::default()
    };
    let mut engine = OpenEndedEngine::new(seed, LabArch::default(), config);
    let mut coverage = Vec::with_capacity(OE_GENERATIONS);
    let mut qd_score = Vec::with_capacity(OE_GENERATIONS);
    let mut novelty_mean = Vec::with_capacity(OE_GENERATIONS);
    let mut archive_size = Vec::with_capacity(OE_GENERATIONS);
    for _ in 0..OE_GENERATIONS {
        let metrics = engine.step();
        push_openended(
            &metrics,
            &mut coverage,
            &mut qd_score,
            &mut novelty_mean,
            &mut archive_size,
        );
    }
    let final_metrics = engine.metrics();

    OpenEndedData {
        coverage,
        qd_score,
        novelty_mean,
        archive_size,
        final_coverage: final_metrics.coverage,
        final_qd_score: final_metrics.qd_score,
        final_novelty_mean: final_metrics.novelty_mean,
        final_novelty_max: final_metrics.novelty_max,
        archive_size_final: final_metrics.archive_size,
        archive_capacity: engine.archive().capacity(),
        best_fitness: final_metrics.best_fitness,
        mean_fitness: final_metrics.mean_fitness,
        filled: final_metrics.filled,
        capacity: final_metrics.capacity,
        frontier: final_metrics.frontier,
        generations: OE_GENERATIONS,
    }
}

fn push_openended(
    metrics: &OpenEndedMetrics,
    coverage: &mut Vec<f32>,
    qd_score: &mut Vec<f32>,
    novelty_mean: &mut Vec<f32>,
    archive_size: &mut Vec<f32>,
) {
    coverage.push(metrics.coverage);
    qd_score.push(metrics.qd_score);
    novelty_mean.push(metrics.novelty_mean);
    archive_size.push(metrics.archive_size as f32);
}

// ---------------------------------------------------------------------------
// Chart scaling
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChartScale {
    pub min: f32,
    pub max: f32,
}

impl ChartScale {
    pub fn span(self) -> f32 {
        self.max - self.min
    }
}

/// Computes a plot range from finite series samples. Returns `None` when there
/// is nothing finite to draw. A single value (or a flat line) is padded so it
/// remains visible instead of dividing by zero.
pub fn chart_scale(series: &[Series], bounds: Option<(f32, f32)>) -> Option<ChartScale> {
    let has_finite = series
        .iter()
        .any(|series| series.values.iter().any(|value| value.is_finite()));
    if !has_finite {
        return None;
    }
    if let Some((min, max)) = bounds {
        if min.is_finite() && max.is_finite() && max > min {
            return Some(ChartScale { min, max });
        }
    }
    chart_scale_values(
        series
            .iter()
            .flat_map(|series| series.values.iter().copied()),
    )
}

fn chart_scale_values(values: impl Iterator<Item = f32>) -> Option<ChartScale> {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut seen = false;
    for value in values {
        if !value.is_finite() {
            continue;
        }
        seen = true;
        min = min.min(value);
        max = max.max(value);
    }
    if !seen {
        return None;
    }
    if (max - min).abs() < 1.0e-6 {
        let pad = (max.abs() * 0.10).max(0.5);
        Some(ChartScale {
            min: min - pad,
            max: max + pad,
        })
    } else {
        Some(ChartScale { min, max })
    }
}

/// Maps a value to a y pixel inside `plot`. Non-finite values are skipped.
pub fn map_y(value: f32, scale: ChartScale, plot: Rect) -> Option<f32> {
    if !value.is_finite() || !scale.min.is_finite() || !scale.max.is_finite() {
        return None;
    }
    let span = scale.span();
    if span <= 0.0 {
        return None;
    }
    let t = ((value - scale.min) / span).clamp(0.0, 1.0);
    Some(plot.bottom() - t * plot.height())
}

/// Indices sampled for a chart. Always includes the first and last point and
/// never returns more than `max` entries, even for a 100k-sample series.
pub fn bounded_indices(len: usize, max: usize) -> Vec<usize> {
    if len == 0 || max == 0 {
        return Vec::new();
    }
    if len <= max {
        return (0..len).collect();
    }
    if max == 1 {
        return vec![0];
    }
    let mut indices = Vec::with_capacity(max);
    for i in 0..max {
        let index = i * (len - 1) / (max - 1);
        if indices.last().copied() != Some(index) {
            indices.push(index);
        }
    }
    indices
}

// ---------------------------------------------------------------------------
// Card content
// ---------------------------------------------------------------------------

impl DashboardData {
    /// Metric rows for the selected card. Values always carry their unit or
    /// read `n/a` when the underlying experiment has no observations.
    pub fn metrics(&self, card: DashboardCard) -> Vec<MetricRow> {
        match card {
            DashboardCard::Evolution => {
                let evo = &self.evolution;
                vec![
                    row(
                        "Evolving final population",
                        format_count_unit(evo.evolving_final_population as f32, "agents"),
                        theme::CYAN,
                    ),
                    row(
                        "No-mutation final population",
                        format_count_unit(evo.frozen_final_population as f32, "agents"),
                        theme::TEXT_DIM,
                    ),
                    row(
                        "Evolving mean energy",
                        format_energy(evo.evolving_mean_energy),
                        theme::GREEN,
                    ),
                    row(
                        "No-mutation mean energy",
                        format_energy(evo.frozen_mean_energy),
                        theme::TEXT_DIM,
                    ),
                    row(
                        "Learning delta",
                        format_signed_energy(evo.learning_delta),
                        theme::TEAL,
                    ),
                    row(
                        "Births / deaths",
                        format!("{} / {} events", evo.births, evo.deaths),
                        theme::TEXT_DIM,
                    ),
                    row(
                        "Experiment length",
                        format!("{} ticks", evo.ticks),
                        theme::TEXT_DIM,
                    ),
                ]
            }
            DashboardCard::Signaling => {
                let sig = &self.signaling;
                vec![
                    row(
                        "Mutual information",
                        format_bits(sig.final_mi_bits),
                        theme::VIOLET,
                    ),
                    row(
                        "Chance MI",
                        format_bits(sig.chance_mi_bits),
                        theme::TEXT_DIM,
                    ),
                    row(
                        "Held-out accuracy",
                        format_rate(sig.final_accuracy),
                        theme::GREEN,
                    ),
                    row(
                        "Baseline accuracy",
                        format_rate(sig.baseline_accuracy),
                        theme::TEXT_DIM,
                    ),
                    row(
                        "Compositionality",
                        format_fraction(sig.final_compositionality),
                        theme::CYAN,
                    ),
                    row(
                        "Stability",
                        format_fraction(sig.final_stability),
                        theme::TEAL,
                    ),
                    row(
                        "Transmission fidelity",
                        format_rate_opt(sig.mean_transmission_fidelity),
                        theme::TEXT,
                    ),
                    row(
                        "Distinct symbols",
                        format!("{} symbols", sig.distinct_symbols),
                        theme::TEXT_DIM,
                    ),
                ]
            }
            DashboardCard::Culture => {
                let culture = &self.culture;
                vec![
                    row("Best level", format_level(culture.best_level), theme::GOLD),
                    row("Mean level", format_level(culture.mean_level), theme::CYAN),
                    row(
                        "Peak level",
                        format_level(culture.peak_level),
                        theme::VIOLET,
                    ),
                    row(
                        "Transmission fidelity",
                        format_rate_opt(culture.transmission_fidelity),
                        theme::TEAL,
                    ),
                    row(
                        "Loss events",
                        format!("{} events", culture.loss_events),
                        theme::RED,
                    ),
                    row(
                        "Transmissions",
                        format!("{} transmissions", culture.transmissions),
                        theme::TEXT_DIM,
                    ),
                    row(
                        "Improvements",
                        format!("{} improvements", culture.improvements),
                        theme::GREEN,
                    ),
                    row(
                        "Known traits",
                        format!("{} traits", culture.known_traits),
                        theme::TEXT_DIM,
                    ),
                ]
            }
            DashboardCard::Tools => {
                let tools = &self.tools;
                let advantage = match (tools.success_with_tool, tools.success_without_tool) {
                    (Some(with), Some(without)) => Some(with - without),
                    _ => None,
                };
                vec![
                    row(
                        "Success with tools",
                        format_rate_n(tools.success_with_tool, tools.tasks_with_tool),
                        theme::TEAL,
                    ),
                    row(
                        "Success without tools",
                        format_rate_n(tools.success_without_tool, tools.tasks_without_tool),
                        theme::TEXT_DIM,
                    ),
                    row(
                        "Tool advantage",
                        format_percentage_points(advantage),
                        theme::GREEN,
                    ),
                    row(
                        "Counting exact",
                        format_rate_n(tools.counting_exact, tools.counting_trials),
                        theme::CYAN,
                    ),
                    row(
                        "Counting relative error",
                        format_rate_opt(tools.counting_mean_relative_error),
                        theme::TEXT_DIM,
                    ),
                    row(
                        "Task attempts",
                        format!("{} tasks", tools.tasks_with_tool + tools.tasks_without_tool),
                        theme::TEXT_DIM,
                    ),
                ]
            }
            DashboardCard::OpenEndedness => {
                let oe = &self.openended;
                vec![
                    row("Coverage", format_rate(oe.final_coverage), theme::BLUE),
                    row(
                        "QD score",
                        format!("{} qd score", format_axis(oe.final_qd_score)),
                        theme::GOLD,
                    ),
                    row(
                        "Novelty mean",
                        format_fraction(oe.final_novelty_mean),
                        theme::CYAN,
                    ),
                    row(
                        "Novelty max",
                        format_fraction(oe.final_novelty_max),
                        theme::TEAL,
                    ),
                    row(
                        "Archive",
                        format!(
                            "{} / {} entries",
                            oe.archive_size_final, oe.archive_capacity
                        ),
                        theme::VIOLET,
                    ),
                    row(
                        "MAP-Elites cells",
                        format!("{} / {} cells", oe.filled, oe.capacity),
                        theme::TEXT_DIM,
                    ),
                    row(
                        "Best fitness",
                        format_fraction(oe.best_fitness),
                        theme::GREEN,
                    ),
                    row(
                        "Curriculum frontier",
                        format!("{} empty cells", oe.frontier),
                        theme::TEXT_DIM,
                    ),
                ]
            }
        }
    }

    /// Charts shown by the selected card. The CSV export uses the same specs,
    /// so it always matches what is on screen.
    pub fn charts(&self, card: DashboardCard) -> Vec<ChartSpec> {
        match card {
            DashboardCard::Evolution => {
                let evo = &self.evolution;
                vec![
                    ChartSpec::lines(
                        "Population",
                        "agents",
                        "tick",
                        0.0,
                        evo.ticks as f32,
                        None,
                        vec![
                            Series::new(
                                "mutation on",
                                theme::CYAN,
                                evo.evolving_population.clone(),
                            ),
                            Series::new(
                                "mutation off",
                                theme::TEXT_FAINT,
                                evo.frozen_population.clone(),
                            ),
                        ],
                    ),
                    ChartSpec::lines(
                        "Mean energy",
                        "energy (0-3)",
                        "tick",
                        0.0,
                        evo.ticks as f32,
                        None,
                        vec![
                            Series::new("mutation on", theme::GREEN, evo.evolving_energy.clone()),
                            Series::new(
                                "mutation off",
                                theme::TEXT_FAINT,
                                evo.frozen_energy.clone(),
                            ),
                        ],
                    ),
                ]
            }
            DashboardCard::Signaling => {
                let sig = &self.signaling;
                let end = sig.generations as f32;
                vec![
                    ChartSpec::lines(
                        "Mutual information",
                        "bits",
                        "generation",
                        0.0,
                        end,
                        None,
                        vec![Series::new("MI", theme::VIOLET, sig.mi_bits.clone())],
                    ),
                    ChartSpec::lines(
                        "Communication quality",
                        "fraction (0-1)",
                        "generation",
                        0.0,
                        end,
                        Some((0.0, 1.0)),
                        vec![
                            Series::new("accuracy", theme::GREEN, sig.accuracy.clone()),
                            Series::new(
                                "compositionality",
                                theme::CYAN,
                                sig.compositionality.clone(),
                            ),
                            Series::new("stability", theme::TEAL, sig.stability.clone()),
                        ],
                    ),
                ]
            }
            DashboardCard::Culture => {
                let culture = &self.culture;
                let start = 1.0;
                let end = culture.generations.max(1) as f32;
                vec![
                    ChartSpec::lines(
                        "Cultural levels",
                        "level (0-100)",
                        "generation",
                        start,
                        end,
                        None,
                        vec![
                            Series::new("best", theme::GOLD, culture.best.clone()),
                            Series::new("mean", theme::CYAN, culture.mean.clone()),
                            Series::new("peak", theme::VIOLET, culture.peak.clone()),
                        ],
                    ),
                    ChartSpec::lines(
                        "Transmission fidelity",
                        "fraction (0-1)",
                        "generation",
                        start,
                        end,
                        Some((0.0, 1.0)),
                        vec![Series::new(
                            "fidelity",
                            theme::TEAL,
                            culture.fidelity.clone(),
                        )],
                    ),
                    ChartSpec::lines(
                        "Cumulative losses",
                        "loss events",
                        "generation",
                        start,
                        end,
                        None,
                        vec![Series::new(
                            "losses",
                            theme::RED,
                            culture.cumulative_losses.clone(),
                        )],
                    ),
                ]
            }
            DashboardCard::Tools => {
                let tools = &self.tools;
                vec![
                    ChartSpec::bars(
                        "Task success",
                        "fraction (0-1)",
                        vec!["with tool", "bare hands"],
                        vec![tools.success_with_tool, tools.success_without_tool],
                    ),
                    ChartSpec::bars(
                        "Counting accuracy by magnitude",
                        "fraction (0-1)",
                        COUNT_BUCKET_LABELS.to_vec(),
                        tools.counting_accuracy_by_bucket.clone(),
                    ),
                ]
            }
            DashboardCard::OpenEndedness => {
                let oe = &self.openended;
                let end = oe.generations.max(1) as f32;
                vec![
                    ChartSpec::lines(
                        "Coverage and novelty",
                        "fraction (0-1)",
                        "generation",
                        1.0,
                        end,
                        Some((0.0, 1.0)),
                        vec![
                            Series::new("coverage", theme::BLUE, oe.coverage.clone()),
                            Series::new("novelty mean", theme::CYAN, oe.novelty_mean.clone()),
                        ],
                    ),
                    ChartSpec::lines(
                        "Archive size",
                        "archive entries",
                        "generation",
                        1.0,
                        end,
                        None,
                        vec![Series::new(
                            "archive",
                            theme::VIOLET,
                            oe.archive_size.clone(),
                        )],
                    ),
                    ChartSpec::lines(
                        "Quality-diversity score",
                        "qd score",
                        "generation",
                        1.0,
                        end,
                        None,
                        vec![Series::new("QD", theme::GOLD, oe.qd_score.clone())],
                    ),
                ]
            }
        }
    }
}

fn row(label: &'static str, value: String, color: Color32) -> MetricRow {
    MetricRow {
        label,
        value,
        color,
    }
}

// ---------------------------------------------------------------------------
// CSV
// ---------------------------------------------------------------------------

/// Escapes a CSV cell. Series labels are developer-controlled, but quoting
/// keeps the export safe if an experiment name gains punctuation.
fn csv_escape(text: &str) -> String {
    if text.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_string()
    }
}

/// One CSV row per visible series sample. Non-finite values are exported as
/// empty cells instead of being turned into zeroes.
pub fn render_csv(data: &DashboardData, card: DashboardCard) -> String {
    let mut out = String::with_capacity(1024);
    out.push_str("card,seed,chart,series,index,value,unit\n");
    for chart in data.charts(card) {
        match &chart.kind {
            ChartKind::Lines { series, .. } => {
                for series in series {
                    for (index, value) in series.values.iter().enumerate() {
                        let value = if value.is_finite() {
                            format!("{value:.6}")
                        } else {
                            String::new()
                        };
                        let _ = writeln!(
                            out,
                            "{},{},{},{},{index},{value},{}",
                            card.slug(),
                            data.seed,
                            csv_escape(chart.title),
                            csv_escape(&series.label),
                            csv_escape(chart.y_unit),
                        );
                    }
                }
            }
            ChartKind::Bars { categories, values } => {
                for (index, (category, value)) in categories.iter().zip(values).enumerate() {
                    let value = match value {
                        Some(value) if value.is_finite() => format!("{value:.6}"),
                        _ => String::new(),
                    };
                    let _ = writeln!(
                        out,
                        "{},{},{},{},{index},{value},{}",
                        card.slug(),
                        data.seed,
                        csv_escape(chart.title),
                        csv_escape(category),
                        csv_escape(chart.y_unit),
                    );
                }
            }
        }
    }
    out
}

/// Writes the visible series for `card` under `dir` and returns the path.
pub fn export_csv(
    data: &DashboardData,
    card: DashboardCard,
    dir: &Path,
) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0);
    let path = dir.join(format!("genesis_research_{}_{stamp}.csv", card.slug()));
    std::fs::write(&path, render_csv(data, card))?;
    Ok(path)
}

// ---------------------------------------------------------------------------
// Widget
// ---------------------------------------------------------------------------

/// Background worker + selected card + last export path.
pub struct LabDashboard {
    selected: DashboardCard,
    rx: Option<Receiver<Result<DashboardData, String>>>,
    data: Option<DashboardData>,
    error: Option<String>,
    last_export: Option<Result<PathBuf, String>>,
}

impl Default for LabDashboard {
    fn default() -> Self {
        Self::new()
    }
}

impl LabDashboard {
    pub fn new() -> Self {
        Self {
            selected: DashboardCard::Evolution,
            rx: None,
            data: None,
            error: None,
            last_export: None,
        }
    }

    fn ensure_started(&mut self) {
        if self.rx.is_some() || self.data.is_some() || self.error.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        let seed = DASHBOARD_SEED;
        let spawn = std::thread::Builder::new()
            .name("genesis-research-dashboard".to_string())
            .spawn(move || {
                let result = std::panic::catch_unwind(|| build_dashboard(seed));
                let result = match result {
                    Ok(data) => Ok(data),
                    Err(_) => Err("dashboard worker panicked".to_string()),
                };
                let _ = tx.send(result);
            });
        if let Err(err) = spawn {
            self.rx = None;
            self.error = Some(format!("could not spawn dashboard worker: {err}"));
        }
    }

    fn poll(&mut self) {
        let Some(rx) = &self.rx else {
            return;
        };
        match rx.try_recv() {
            Ok(Ok(data)) => {
                self.data = Some(data);
                self.rx = None;
                self.error = None;
                self.last_export = None;
            }
            Ok(Err(message)) => {
                self.rx = None;
                self.error = Some(message);
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => {
                self.rx = None;
                self.error = Some("dashboard worker exited without a result".to_string());
            }
        }
    }

    fn retry(&mut self) {
        self.rx = None;
        self.data = None;
        self.error = None;
        self.last_export = None;
        self.ensure_started();
    }

    fn status(&self) -> (&'static str, Color32) {
        if self.data.is_some() {
            ("READY", theme::GREEN)
        } else if self.error.is_some() {
            ("ERROR", theme::RED)
        } else {
            ("COMPUTING", theme::AMBER)
        }
    }

    fn export_to_temp(data: &DashboardData, card: DashboardCard) -> Result<PathBuf, String> {
        let dir = std::env::temp_dir().join("genesis_lab_dashboard");
        export_csv(data, card, &dir).map_err(|err| format!("CSV export failed: {err}"))
    }

    /// Compact central-panel card.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        self.ensure_started();
        self.poll();
        let (status, status_color) = self.status();
        // Move the payload out for the duration of the card so button actions
        // can borrow `self` without fighting the metric/chart borrows.
        let data = self.data.take();
        let error = self.error.clone();
        let mut selected = self.selected;
        let mut export_state = self.last_export.clone();
        let mut export_changed = false;
        let mut retry_clicked = false;

        theme::section_card(ui, "Research dashboard", theme::CYAN, |ui| {
            ui.horizontal_wrapped(|ui| {
                theme::badge(ui, status, status_color);
                ui.label(
                    RichText::new(format!("seed {DASHBOARD_SEED:#018x}"))
                        .font(FontId::monospace(9.0))
                        .color(theme::TEXT_FAINT),
                );
                ui.label(
                    RichText::new("five bounded deterministic runs, off the UI thread")
                        .size(theme::FONT_CAPTION)
                        .color(theme::TEXT_FAINT),
                );
            });
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                for card in DashboardCard::ALL {
                    if theme::toolbar_button(ui, card.title(), selected == card).clicked() {
                        selected = card;
                        export_state = None;
                    }
                }
            });
            ui.add_space(4.0);
            if let Some(data) = data.as_ref() {
                for metric in data.metrics(selected) {
                    theme::stat_row(ui, metric.label, &metric.value, metric.color);
                }
                ui.add_space(4.0);
                for chart in data.charts(selected) {
                    draw_chart(ui, &chart);
                    ui.add_space(2.0);
                }
                ui.add_space(2.0);
                let mut export_clicked = false;
                ui.horizontal_wrapped(|ui| {
                    if theme::action_button(ui, "Export visible CSV", theme::TEAL).clicked() {
                        export_clicked = true;
                    }
                    ui.label(
                        RichText::new("Visible series only; gaps are blank.")
                            .size(theme::FONT_MICRO)
                            .color(theme::TEXT_FAINT),
                    );
                });
                if export_clicked {
                    export_state = Some(Self::export_to_temp(data, selected));
                    export_changed = true;
                }
                if let Some(result) = &export_state {
                    match result {
                        Ok(path) => {
                            ui.label(
                                RichText::new(format!("CSV: {}", path.display()))
                                    .font(FontId::monospace(9.0))
                                    .color(theme::CYAN),
                            );
                        }
                        Err(message) => {
                            ui.label(
                                RichText::new(message)
                                    .size(theme::FONT_CAPTION)
                                    .color(theme::RED),
                            );
                        }
                    }
                }
            } else if let Some(error) = error.as_ref() {
                theme::empty_state_card(ui, "DASHBOARD UNAVAILABLE", error, |ui| {
                    if theme::action_button(ui, "Retry experiments", theme::AMBER).clicked() {
                        retry_clicked = true;
                    }
                });
            } else {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(
                        RichText::new(
                            "Running evolution, signaling, culture, tools and open-ended probes...",
                        )
                        .size(theme::FONT_CAPTION)
                        .color(theme::TEXT_DIM),
                    );
                });
            }
        });

        self.selected = selected;
        self.data = data;
        if export_changed {
            self.last_export = export_state;
        }
        if retry_clicked {
            self.retry();
        }
    }
}

fn draw_chart(ui: &mut egui::Ui, chart: &ChartSpec) {
    match &chart.kind {
        ChartKind::Lines {
            x_label,
            x_start,
            x_end,
            series,
        } => draw_lines(ui, chart, *x_label, *x_start, *x_end, series),
        ChartKind::Bars { categories, values } => draw_bars(ui, chart, categories, values),
    }
}

fn draw_lines(
    ui: &mut egui::Ui,
    chart: &ChartSpec,
    x_label: &str,
    x_start: f32,
    x_end: f32,
    series: &[Series],
) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 118.0), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, theme::BG_INSET);
    painter.rect_stroke(
        rect,
        4.0,
        Stroke::new(1.0, theme::STROKE_DIM),
        StrokeKind::Inside,
    );
    painter.text(
        Pos2::new(rect.left() + 7.0, rect.top() + 4.0),
        Align2::LEFT_TOP,
        chart.title.to_uppercase(),
        FontId::monospace(8.5),
        theme::TEXT_DIM,
    );
    painter.text(
        Pos2::new(rect.right() - 7.0, rect.top() + 4.0),
        Align2::RIGHT_TOP,
        chart.y_unit,
        FontId::monospace(7.5),
        theme::TEXT_FAINT,
    );

    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + 50.0, rect.top() + 21.0),
        Pos2::new(rect.right() - 11.0, rect.bottom() - 22.0),
    );
    let Some(scale) = chart_scale(series, chart.y_bounds) else {
        painter.text(
            plot.center(),
            Align2::CENTER_CENTER,
            "n/a (no finite samples)",
            FontId::monospace(9.0),
            theme::TEXT_FAINT,
        );
        draw_x_axis(&painter, plot, x_label, x_start, x_end);
        return;
    };

    draw_grid(&painter, plot, scale, chart.y_unit);
    for line in series {
        let indices = bounded_indices(line.values.len(), MAX_CHART_POINTS);
        let mut points: Vec<Pos2> = Vec::new();
        let mut last_drawn: Option<Pos2> = None;
        for index in indices {
            let value = line.values[index];
            let denominator = line.values.len().saturating_sub(1).max(1) as f32;
            let t = if line.values.len() <= 1 {
                0.5
            } else {
                index as f32 / denominator
            };
            let x = plot.left() + t * plot.width();
            match map_y(value, scale, plot) {
                Some(y) => {
                    let point = Pos2::new(x, y);
                    points.push(point);
                    last_drawn = Some(point);
                }
                None => {
                    flush_line(&painter, &mut points, line.color);
                }
            }
        }
        flush_line(&painter, &mut points, line.color);
        if let Some(point) = last_drawn {
            painter.circle_filled(point, 2.0, line.color);
        }
    }
    draw_x_axis(&painter, plot, x_label, x_start, x_end);

    ui.add_space(2.0);
    ui.horizontal_wrapped(|ui| {
        for line in series {
            let value = line
                .last_finite()
                .map(|value| format_chart_value(value, chart.y_unit))
                .unwrap_or_else(|| "n/a".to_string());
            ui.label(
                RichText::new(format!("\u{25A0} {}: {value}", line.label))
                    .font(FontId::monospace(8.5))
                    .color(line.color),
            );
        }
    });
}

fn flush_line(painter: &egui::Painter, points: &mut Vec<Pos2>, color: Color32) {
    if points.len() >= 2 {
        painter.add(egui::Shape::line(
            std::mem::take(points),
            Stroke::new(1.6, color),
        ));
    } else if let Some(point) = points.pop() {
        painter.circle_filled(point, 2.0, color);
    }
}

fn draw_bars(ui: &mut egui::Ui, chart: &ChartSpec, categories: &[&str], values: &[Option<f32>]) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 120.0), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, theme::BG_INSET);
    painter.rect_stroke(
        rect,
        4.0,
        Stroke::new(1.0, theme::STROKE_DIM),
        StrokeKind::Inside,
    );
    painter.text(
        Pos2::new(rect.left() + 7.0, rect.top() + 4.0),
        Align2::LEFT_TOP,
        chart.title.to_uppercase(),
        FontId::monospace(8.5),
        theme::TEXT_DIM,
    );
    painter.text(
        Pos2::new(rect.right() - 7.0, rect.top() + 4.0),
        Align2::RIGHT_TOP,
        chart.y_unit,
        FontId::monospace(7.5),
        theme::TEXT_FAINT,
    );

    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + 44.0, rect.top() + 21.0),
        Pos2::new(rect.right() - 11.0, rect.bottom() - 25.0),
    );
    let finite: Vec<f32> = values.iter().flatten().copied().collect();
    let Some(scale) = chart_scale_values(finite.into_iter()) else {
        painter.text(
            plot.center(),
            Align2::CENTER_CENTER,
            "n/a (no observations)",
            FontId::monospace(9.0),
            theme::TEXT_FAINT,
        );
        return;
    };

    draw_grid(&painter, plot, scale, chart.y_unit);
    if categories.is_empty() {
        return;
    }
    let slot = plot.width() / categories.len() as f32;
    let bar_width = (slot * 0.58).max(4.0);
    for (index, (category, value)) in categories.iter().zip(values).enumerate() {
        let center = plot.left() + slot * (index as f32 + 0.5);
        let x0 = center - bar_width * 0.5;
        let x1 = center + bar_width * 0.5;
        match value.and_then(|value| map_y(value, scale, plot)) {
            Some(y) => {
                painter.rect_filled(
                    Rect::from_min_max(Pos2::new(x0, y), Pos2::new(x1, plot.bottom())),
                    1.0,
                    theme::TEAL,
                );
                let label = format_chart_value(value.unwrap_or(f32::NAN), chart.y_unit);
                painter.text(
                    Pos2::new(center, y - 2.0),
                    Align2::CENTER_BOTTOM,
                    label,
                    FontId::monospace(7.5),
                    theme::TEXT,
                );
            }
            None => {
                painter.text(
                    Pos2::new(center, plot.bottom() - 3.0),
                    Align2::CENTER_BOTTOM,
                    "n/a",
                    FontId::monospace(8.0),
                    theme::TEXT_FAINT,
                );
            }
        }
        painter.text(
            Pos2::new(center, rect.bottom() - 4.0),
            Align2::CENTER_BOTTOM,
            *category,
            FontId::monospace(7.5),
            theme::TEXT_FAINT,
        );
    }
}

fn draw_grid(painter: &egui::Painter, plot: Rect, scale: ChartScale, unit: &str) {
    for step in 0..=4 {
        let t = step as f32 / 4.0;
        let y = plot.bottom() - t * plot.height();
        painter.line_segment(
            [Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)],
            Stroke::new(1.0, theme::STROKE_DIM.gamma_multiply(0.65)),
        );
        let value = scale.min + scale.span() * t;
        painter.text(
            Pos2::new(plot.left() - 5.0, y),
            Align2::RIGHT_CENTER,
            format_axis_value(value, unit),
            FontId::monospace(7.5),
            theme::TEXT_FAINT,
        );
    }
    painter.line_segment(
        [plot.left_top(), plot.left_bottom()],
        Stroke::new(1.0, theme::STROKE_DIM),
    );
    painter.line_segment(
        [plot.left_bottom(), plot.right_bottom()],
        Stroke::new(1.0, theme::STROKE_DIM),
    );
}

fn draw_x_axis(painter: &egui::Painter, plot: Rect, x_label: &str, x_start: f32, x_end: f32) {
    painter.text(
        Pos2::new(plot.left(), plot.bottom() + 3.0),
        Align2::LEFT_TOP,
        format!("{} {x_label}", format_axis(x_start)),
        FontId::monospace(7.5),
        theme::TEXT_FAINT,
    );
    painter.text(
        Pos2::new(plot.right(), plot.bottom() + 3.0),
        Align2::RIGHT_TOP,
        format!("{} {x_label}", format_axis(x_end)),
        FontId::monospace(7.5),
        theme::TEXT_FAINT,
    );
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn series(values: Vec<f32>) -> Series {
        Series::new("test", theme::CYAN, values)
    }

    #[test]
    fn chart_scale_handles_empty_one_many_and_nan() {
        assert_eq!(chart_scale(&[], None), None);
        assert_eq!(chart_scale(&[series(Vec::new())], None), None);
        assert_eq!(chart_scale(&[series(vec![f32::NAN])], None), None);
        assert_eq!(
            chart_scale(&[series(Vec::new())], Some((0.0, 1.0))),
            None,
            "forced bounds must not hide an empty series"
        );

        let one = chart_scale(&[series(vec![5.0])], None).expect("one value");
        assert!(one.min < 5.0 && one.max > 5.0, "{one:?}");

        let many = chart_scale(&[series(vec![1.0, 3.0, 2.0])], None).expect("many");
        assert_eq!(many, ChartScale { min: 1.0, max: 3.0 });

        let with_gap =
            chart_scale(&[series(vec![f32::NAN, 7.0, f32::INFINITY])], None).expect("finite point");
        assert!(with_gap.min < 7.0 && with_gap.max > 7.0);

        let forced = chart_scale(&[series(vec![0.2, 0.8])], Some((0.0, 1.0)));
        assert_eq!(forced, Some(ChartScale { min: 0.0, max: 1.0 }));
    }

    #[test]
    fn chart_projection_skips_nan_and_clamps() {
        let plot = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(100.0, 50.0));
        let scale = ChartScale {
            min: 0.0,
            max: 10.0,
        };
        assert_eq!(map_y(f32::NAN, scale, plot), None);
        assert_eq!(map_y(f32::INFINITY, scale, plot), None);
        assert_eq!(map_y(0.0, scale, plot), Some(50.0));
        assert_eq!(map_y(10.0, scale, plot), Some(0.0));
        assert_eq!(map_y(-5.0, scale, plot), Some(50.0));
        assert_eq!(map_y(20.0, scale, plot), Some(0.0));
    }

    #[test]
    fn bounded_point_count_keeps_endpoints() {
        assert!(bounded_indices(0, MAX_CHART_POINTS).is_empty());
        assert_eq!(bounded_indices(1, MAX_CHART_POINTS), vec![0]);
        assert_eq!(bounded_indices(5, MAX_CHART_POINTS), vec![0, 1, 2, 3, 4]);
        let sampled = bounded_indices(10_000, MAX_CHART_POINTS);
        assert!(sampled.len() <= MAX_CHART_POINTS);
        assert_eq!(sampled.first(), Some(&0));
        assert_eq!(sampled.last(), Some(&9_999));
        assert!(sampled.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(bounded_indices(10, 1), vec![0]);
    }

    #[test]
    fn formatters_include_units_and_na() {
        assert_eq!(format_count(12.4), "12");
        assert_eq!(format_count(f32::NAN), "n/a");
        assert_eq!(format_count_unit(12.4, "agents"), "12 agents");
        assert_eq!(format_rate(0.5), "50.0%");
        assert_eq!(format_rate(f32::INFINITY), "n/a");
        assert_eq!(format_rate_opt(None), "n/a");
        assert_eq!(format_rate_n(Some(0.625), 80), "62.5% (n=80)");
        assert_eq!(format_rate_n(None, 0), "n/a");
        assert_eq!(format_percentage_points(Some(0.183)), "+18.3 pp");
        assert_eq!(format_percentage_points(None), "n/a");
        assert_eq!(format_bits(1.23456), "1.235 bits");
        assert_eq!(format_energy(0.75), "0.750 energy");
        assert_eq!(format_signed_energy(-0.0312), "-0.0312 energy");
        assert_eq!(format_level(12.345), "12.35 level");
        assert_eq!(format_fraction(0.4), "0.400 (0-1)");
        assert_eq!(format_axis(1234.0), "1234");
        assert_eq!(format_axis(0.125), "0.125");
        assert_eq!(format_axis(0.0), "0");
        assert_eq!(format_axis(f32::NAN), "n/a");
        assert_eq!(format_axis_value(0.25, "fraction (0-1)"), "25%");
        assert_eq!(format_chart_value(1.234, "bits"), "1.23 bits");
        assert_eq!(format_chart_value(0.34, "fraction (0-1)"), "34.0%");
    }

    #[test]
    fn deterministic_series_for_fixed_seed() {
        let signaling_a = build_signaling(DASHBOARD_SEED);
        let signaling_b = build_signaling(DASHBOARD_SEED);
        assert_eq!(signaling_a, signaling_b);
        assert!(!signaling_a.mi_bits.is_empty());

        let tools_a = build_tools(DASHBOARD_SEED);
        let tools_b = build_tools(DASHBOARD_SEED);
        assert_eq!(tools_a, tools_b);
        assert_eq!(tools_a.tasks_with_tool, 60);
        assert_eq!(tools_a.tasks_without_tool, 60);
        assert_eq!(tools_a.counting_trials, 120);
    }

    #[test]
    fn full_dashboard_is_deterministic_and_has_all_curves() {
        let a = build_dashboard(DASHBOARD_SEED);
        let b = build_dashboard(DASHBOARD_SEED);
        assert_eq!(a, b);
        assert_eq!(a.seed, DASHBOARD_SEED);
        assert!(!a.evolution.evolving_population.is_empty());
        assert!(!a.signaling.mi_bits.is_empty());
        assert!(!a.culture.best.is_empty());
        assert_eq!(a.tools.counting_trials, 120);
        assert!(!a.openended.coverage.is_empty());
        for card in DashboardCard::ALL {
            assert!(!a.metrics(card).is_empty());
            assert!(!a.charts(card).is_empty());
            let csv = render_csv(&a, card);
            assert!(csv.lines().count() > 1, "{} exports data", card.slug());
        }
    }

    #[test]
    fn csv_export_lists_visible_series_without_nan() {
        let data = DashboardData {
            seed: 7,
            tools: build_tools(7),
            ..DashboardData::default()
        };
        let csv = render_csv(&data, DashboardCard::Tools);
        assert!(csv.starts_with("card,seed,chart,series,index,value,unit\n"));
        assert!(csv.contains("tools,7,Task success,with tool"));
        assert!(csv.contains("Counting accuracy by magnitude"));
        assert!(!csv.to_lowercase().contains("nan"));

        let dir = std::env::temp_dir().join(format!(
            "genesis_dashboard_csv_test_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let path = export_csv(&data, DashboardCard::Tools, &dir).expect("csv writes");
        assert!(path.is_file());
        assert_eq!(std::fs::read_to_string(&path).expect("csv readable"), csv);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn missing_observations_render_na_not_zero() {
        let data = DashboardData::default();
        let tools = data.metrics(DashboardCard::Tools);
        let with_tool = tools
            .iter()
            .find(|row| row.label == "Success with tools")
            .expect("row exists");
        assert_eq!(with_tool.value, "n/a");
        let counting = tools
            .iter()
            .find(|row| row.label == "Counting exact")
            .expect("row exists");
        assert_eq!(counting.value, "n/a");

        let chart = ChartSpec::bars("empty", "fraction (0-1)", vec!["a", "b"], vec![None, None]);
        match chart.kind {
            ChartKind::Bars { values, .. } => assert!(values.iter().all(Option::is_none)),
            _ => panic!("expected bars"),
        }
    }
}
