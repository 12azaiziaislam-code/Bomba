//! Reproducible experiment configs and seed sweeps over [`crate::lab_runner`].
//!
//! A [`ExperimentConfig`] is a named matrix of `seeds x variants`. Every run
//! derives all of its randomness from its seed, so a sweep can be re-run and
//! diffed. All aggregation is delegated to [`crate::lab_metrics`]; this module
//! only maps runner output onto metric [`RunReport`]s and lays the files out.
//! Results are written as:
//!
//! ```text
//! lab_out/<name>/<variant>/<variant>_<seed>.csv
//! lab_out/<name>/<variant>/summary.json   (metrics summary for that variant)
//! lab_out/<name>/summary.json             (sweep summary with A/B comparison)
//! lab_out/<name>/report.md                (short human-readable report)
//! ```

use crate::lab_metrics::{self, AbComparison, CurvePoint, Metric, RunReport, Summary};
use crate::lab_runner::{run, LabConfig, LabReport};
use serde::Serialize;
use std::fs;
use std::io;
use std::path::Path;

/// Lifetime learning rate used by the learning variants.
pub const DEFAULT_LEARNING_RATE: f32 = 0.02;

/// Number of buckets in the per-variant learning curve.
pub const CURVE_BUCKETS: usize = 4;

/// Square (or rectangular) world size for an experiment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct WorldSize {
    pub width: u32,
    pub height: u32,
}

impl WorldSize {
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    pub const fn square(side: u32) -> Self {
        Self::new(side, side)
    }
}

/// One experimental condition. Each variant toggles the matching
/// [`LabConfig`] switches, so the only difference between arms is the mode
/// being studied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    /// Evolution only: no lifetime learning, reproduction enabled.
    NoLearning,
    /// Lifetime learning only: reproduction disabled.
    Learning,
    /// Lifetime learning and reproduction/mutation both enabled.
    LearningEvolution,
}

impl Variant {
    pub const ALL: [Variant; 3] = [
        Variant::NoLearning,
        Variant::Learning,
        Variant::LearningEvolution,
    ];

    /// Stable label used in file paths and JSON.
    pub const fn label(self) -> &'static str {
        match self {
            Variant::NoLearning => "no_learning",
            Variant::Learning => "learning",
            Variant::LearningEvolution => "learning_evolution",
        }
    }

    #[allow(dead_code)]
    pub fn from_label(label: &str) -> Option<Self> {
        Variant::ALL
            .into_iter()
            .find(|variant| variant.label() == label)
    }

    /// Applies this mode to a lab config.
    pub fn apply(self, config: &mut LabConfig) {
        match self {
            Variant::NoLearning => {
                config.learning = 0.0;
                config.evolution = true;
            }
            Variant::Learning => {
                config.learning = DEFAULT_LEARNING_RATE;
                config.evolution = false;
            }
            Variant::LearningEvolution => {
                config.learning = DEFAULT_LEARNING_RATE;
                config.evolution = true;
            }
        }
    }
}

/// Fully describes a reproducible sweep.
#[derive(Clone, Debug, PartialEq)]
pub struct ExperimentConfig {
    pub name: String,
    pub seeds: Vec<u64>,
    pub ticks: u32,
    pub agents: u32,
    pub world: WorldSize,
    pub mutation: f32,
    pub hidden: u32,
    pub variants: Vec<Variant>,
}

impl ExperimentConfig {
    /// Builds a config with the standard sample window (about 20 samples).
    pub fn new(name: impl Into<String>, seeds: Vec<u64>, variants: Vec<Variant>) -> Self {
        Self {
            name: name.into(),
            seeds,
            ticks: 200,
            agents: 60,
            world: WorldSize::square(48),
            mutation: 0.08,
            hidden: 6,
            variants,
        }
    }
}

/// Per-run numbers, derived from a metric [`RunReport`] plus the raw runner
/// report (peak population is not part of the metrics contract).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RunSummary {
    pub seed: u64,
    pub variant: String,
    pub ticks: u32,
    pub final_population: u32,
    pub peak_population: u32,
    pub births: u64,
    pub deaths: u64,
    pub extinct: bool,
    pub final_mean_energy: f32,
    pub learning_delta: f32,
    pub csv: String,
}

/// Aggregation for one variant, computed by [`crate::lab_metrics::summarize`].
#[derive(Clone, Debug, PartialEq)]
pub struct VariantSummary {
    pub variant: String,
    /// The metrics aggregation this row was derived from.
    pub metrics: Summary,
    pub learning_curve: Vec<CurvePoint>,
}

impl VariantSummary {
    fn from_metrics(variant: Variant, metrics: Summary, learning_curve: Vec<CurvePoint>) -> Self {
        Self {
            variant: variant.label().to_string(),
            metrics,
            learning_curve,
        }
    }

    pub fn runs(&self) -> usize {
        self.metrics.runs
    }

    pub fn mean_final_population(&self) -> f32 {
        self.metrics.final_population.mean
    }

    pub fn std_final_population(&self) -> f32 {
        self.metrics.final_population.std
    }

    pub fn learning_delta(&self) -> f32 {
        self.metrics.learning_delta
    }

    pub fn extinction_rate(&self) -> f32 {
        self.metrics.extinction_rate
    }

    pub fn total_births(&self) -> u64 {
        self.metrics.total_births
    }

    pub fn total_deaths(&self) -> u64 {
        self.metrics.total_deaths
    }

    /// Metrics JSON for this variant (stable key order, produced by metrics).
    pub fn metrics_json(&self) -> String {
        self.metrics.to_json()
    }
}

/// One A/B comparison, stored so the report and JSON agree.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct VariantComparison {
    pub a: String,
    pub b: String,
    pub metric: String,
    pub a_value: f32,
    pub b_value: f32,
    pub delta: f32,
    pub relative_pct: f32,
    pub direction: String,
    pub winner: Option<String>,
}

impl VariantComparison {
    fn new(a_label: &str, b_label: &str, cmp: &AbComparison) -> Self {
        Self {
            a: a_label.to_string(),
            b: b_label.to_string(),
            metric: cmp.metric.to_string(),
            a_value: cmp.a_value,
            b_value: cmp.b_value,
            delta: cmp.delta,
            relative_pct: cmp.relative_pct,
            direction: match cmp.direction {
                lab_metrics::Direction::Better => "better".to_string(),
                lab_metrics::Direction::Worse => "worse".to_string(),
                lab_metrics::Direction::Flat => "flat".to_string(),
            },
            winner: cmp.winner.map(|side| match side {
                lab_metrics::Side::A => a_label.to_string(),
                lab_metrics::Side::B => b_label.to_string(),
            }),
        }
    }

    /// One-line summary used by `report.md`.
    pub fn describe(&self) -> String {
        let verdict = match &self.winner {
            _ if self.direction == "flat" => format!("flat ({})", self.metric),
            Some(w) => w.clone(),
            None => "incomparable".to_string(),
        };
        format!(
            "{} on {}: A({})={:.4}, B({})={:.4}, delta={:+.4} ({:+.2}%) -> winner {}",
            self.a,
            self.metric,
            self.a,
            self.a_value,
            self.b,
            self.b_value,
            self.delta,
            self.relative_pct,
            verdict
        )
    }
}

/// Result of a sweep. Serialised to `summary.json` together with each
/// variant's metrics JSON.
#[derive(Clone, Debug, PartialEq)]
pub struct SweepReport {
    pub name: String,
    pub output: String,
    pub summary_path: String,
    pub report_path: String,
    pub ticks: u32,
    pub agents: u32,
    pub world: WorldSize,
    pub seeds: Vec<u64>,
    pub runs: Vec<RunSummary>,
    pub variant_summaries: Vec<VariantSummary>,
    /// A/B comparison of the first and last variant on final population.
    pub ab: Option<VariantComparison>,
    /// Variant labels ordered by mean final population, best first.
    pub ranking: Vec<String>,
    pub best: Option<RunSummary>,
    pub worst: Option<RunSummary>,
    pub extinctions: usize,
}

impl SweepReport {
    /// Renders the sweep summary as pretty JSON. Variant aggregates are the
    /// metrics `to_json` objects, so the numbers cannot drift from the module.
    pub fn to_json(&self) -> String {
        let variants: Vec<serde_json::Value> = self
            .variant_summaries
            .iter()
            .map(|summary| {
                let mut value: serde_json::Value =
                    serde_json::from_str(&summary.metrics_json()).unwrap_or_default();
                value["variant"] = serde_json::Value::String(summary.variant.clone());
                value["learning_curve"] = serde_json::json!(summary
                    .learning_curve
                    .iter()
                    .map(|point| serde_json::json!({
                        "progress": point.progress,
                        "mean_energy": point.mean_energy,
                        "samples": point.samples,
                    }))
                    .collect::<Vec<_>>());
                value
            })
            .collect();
        let doc = serde_json::json!({
            "name": self.name,
            "output": self.output,
            "ticks": self.ticks,
            "agents": self.agents,
            "world": { "width": self.world.width, "height": self.world.height },
            "seeds": self.seeds,
            "extinctions": self.extinctions,
            "ranking": self.ranking,
            "ab": self.ab,
            "variants": variants,
            "runs": self.runs,
        });
        serde_json::to_string_pretty(&doc).unwrap_or_else(|_| "{}".to_string())
    }

    /// Short Markdown report with variants, spread, learning delta,
    /// extinction rate and the A/B winner.
    pub fn to_markdown(&self) -> String {
        let mut out = String::with_capacity(512 + self.variant_summaries.len() * 160);
        out.push_str(&format!("# Experiment: {}\n\n", self.name));
        out.push_str(&format!(
            "{} runs ({} seeds x {} variants), ticks={}, agents={}, world={}x{}.\n\n",
            self.runs.len(),
            self.seeds.len(),
            self.variant_summaries.len(),
            self.ticks,
            self.agents,
            self.world.width,
            self.world.height,
        ));
        out.push_str("| variant | runs | final population (mean +/- std) | learning delta | extinction rate |\n");
        out.push_str("|---|---|---|---|---|\n");
        for summary in &self.variant_summaries {
            out.push_str(&format!(
                "| {} | {} | {:.2} +/- {:.2} | {:+.4} | {:.1}% |\n",
                summary.variant,
                summary.runs(),
                summary.mean_final_population(),
                summary.std_final_population(),
                summary.learning_delta(),
                summary.extinction_rate() * 100.0,
            ));
        }
        out.push('\n');
        out.push_str(
            "`learning delta` is late-minus-early mean energy (last 25% vs first 25% of samples);\n\
             for `no_learning` it reflects ecological change, not lifetime learning.\n\n",
        );
        out.push_str(&format!("Overall extinctions: {}. ", self.extinctions));
        out.push_str(&format!("Ranking: {}.\n\n", self.ranking.join(" > ")));
        match &self.ab {
            Some(ab) => out.push_str(&format!("A/B: {}.\n", ab.describe())),
            None => out.push_str("A/B: not enough variants.\n"),
        }
        out
    }
}

/// Builds the concrete [`LabConfig`] for one `(seed, variant)` cell.
pub fn build_lab_config(config: &ExperimentConfig, seed: u64, variant: Variant) -> LabConfig {
    let report_every = (config.ticks / 20).max(1);
    let mut lab = LabConfig {
        seed,
        width: config.world.width.max(4),
        height: config.world.height.max(4),
        agents: config.agents,
        ticks: config.ticks,
        mutation: config.mutation,
        hidden: config.hidden,
        report_every,
        ..LabConfig::default()
    };
    variant.apply(&mut lab);
    lab
}

/// Converts runner output into the metrics representation. A run is extinct
/// when its final sample has no agents; the runner does not report survey
/// diversity, so that column stays at zero.
pub fn metrics_report(variant: Variant, report: &LabReport) -> RunReport {
    let samples = report
        .samples
        .iter()
        .map(|sample| lab_metrics::Sample {
            tick: sample.tick,
            population: sample.population,
            mean_energy: sample.mean_energy,
            food: sample.food,
            births: sample.births,
            deaths: sample.deaths,
            mean_age: sample.mean_age,
            action_histogram: sample.action_histogram,
            mean_weight_norm: sample.mean_weight_norm,
            diversity: 0.0,
            extinct: sample.population == 0,
        })
        .collect();
    RunReport::new(variant.label(), report.config.seed, samples)
}

/// Runs a sweep into `lab_out/<name>/`.
pub fn run_sweep(config: &ExperimentConfig) -> io::Result<SweepReport> {
    run_sweep_in(config, "lab_out")
}

/// Runs a sweep under `root/<name>/`, which keeps tests out of the repository.
pub fn run_sweep_in(
    config: &ExperimentConfig,
    root: impl AsRef<Path>,
) -> io::Result<SweepReport> {
    validate(config)?;
    let output = root.as_ref().join(&config.name);
    fs::create_dir_all(&output)?;

    let mut runs = Vec::with_capacity(config.seeds.len() * config.variants.len());
    let mut variant_summaries = Vec::with_capacity(config.variants.len());

    for &variant in &config.variants {
        let variant_dir = output.join(variant.label());
        fs::create_dir_all(&variant_dir)?;
        let mut reports = Vec::with_capacity(config.seeds.len());
        for &seed in &config.seeds {
            let lab = build_lab_config(config, seed, variant);
            let lab_report = run(lab);
            let metrics_run = metrics_report(variant, &lab_report);
            let csv = metrics_run.write_csv(&variant_dir)?;
            runs.push(summarize_run(seed, variant, &lab_report, &metrics_run, &csv));
            reports.push(metrics_run);
        }
        let metrics = lab_metrics::summarize(&reports);
        // The variant-level summary is written by the metrics module itself.
        metrics.write_json(variant_dir.join("summary.json"))?;
        let curve = lab_metrics::learning_curve(&reports, CURVE_BUCKETS);
        variant_summaries.push(VariantSummary::from_metrics(variant, metrics, curve));
    }

    let mut ranking: Vec<(String, f32)> = variant_summaries
        .iter()
        .map(|v| (v.variant.clone(), v.mean_final_population()))
        .collect();
    ranking.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let ab = compare_first_last(&variant_summaries, Metric::FinalPopulation);
    let summary_path = output.join("summary.json");
    let report_path = output.join("report.md");
    let report = SweepReport {
        name: config.name.clone(),
        output: output.display().to_string(),
        summary_path: summary_path.display().to_string(),
        report_path: report_path.display().to_string(),
        ticks: config.ticks,
        agents: config.agents,
        world: config.world,
        seeds: config.seeds.clone(),
        extinctions: runs.iter().filter(|run| run.extinct).count(),
        best: pick_best(&runs).cloned(),
        worst: pick_worst(&runs).cloned(),
        runs,
        variant_summaries,
        ab,
        ranking: ranking.into_iter().map(|(label, _)| label).collect(),
    };
    write_summary(&summary_path, &report)?;
    fs::write(&report_path, report.to_markdown())?;
    Ok(report)
}

/// A/B comparison of the first and last variant on `metric`.
pub fn compare_first_last(summaries: &[VariantSummary], metric: Metric) -> Option<VariantComparison> {
    let (first, last) = (summaries.first()?, summaries.last()?);
    if summaries.len() < 2 {
        return None;
    }
    let cmp = lab_metrics::compare_variants(&first.metrics, &last.metrics, metric);
    Some(VariantComparison::new(&first.variant, &last.variant, &cmp))
}

/// Runs one cell without writing files. Useful for reproducibility checks.
#[allow(dead_code)]
pub fn run_single(config: &ExperimentConfig, seed: u64, variant: Variant) -> LabReport {
    run(build_lab_config(config, seed, variant))
}

/// Named presets used by `scripts/lab_experiment.ps1` and the
/// `lab_experiment` binary.
pub fn preset(name: &str) -> Option<ExperimentConfig> {
    let seeds: Vec<u64> = match name {
        "tiny" => vec![1, 2],
        "baseline" => (1..=8).collect(),
        "learning_ab" => (1..=4).collect(),
        _ => return None,
    };
    let mut config = ExperimentConfig::new(name, seeds, Variant::ALL.to_vec());
    match name {
        "tiny" => {
            config.ticks = 200;
            config.agents = 10;
            config.world = WorldSize::square(24);
        }
        "baseline" => {
            config.ticks = 300;
            config.agents = 80;
            config.world = WorldSize::square(48);
        }
        "learning_ab" => {
            config.ticks = 120;
            config.agents = 32;
            config.world = WorldSize::square(40);
        }
        _ => unreachable!("preset name matched above"),
    }
    Some(config)
}

/// Valid preset names, in display order.
pub const PRESETS: [&str; 3] = ["tiny", "baseline", "learning_ab"];

/// Resolves and runs a named preset into `lab_out/<name>/`.
pub fn run_named(name: &str) -> io::Result<SweepReport> {
    let config = preset(name).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "unknown experiment config '{name}'; known configs: {}",
                PRESETS.join(", ")
            ),
        )
    })?;
    run_sweep(&config)
}

/// Reads `--config <name>` / `--config=<name>` / a bare `<name>` argument.
pub fn config_name_from_args<I>(args: I) -> Option<String>
where
    I: IntoIterator<Item = String>,
{
    let mut args = args.into_iter();
    let mut bare: Option<String> = None;
    while let Some(arg) = args.next() {
        if arg == "--config" || arg == "-c" {
            return args.next();
        }
        if let Some(name) = arg.strip_prefix("--config=") {
            return Some(name.to_string());
        }
        if bare.is_none() && !arg.starts_with('-') {
            bare = Some(arg);
        }
    }
    bare
}

fn validate(config: &ExperimentConfig) -> io::Result<()> {
    let invalid = |msg: String| io::Error::new(io::ErrorKind::InvalidInput, msg);
    if config.name.trim().is_empty()
        || config.name.contains('/')
        || config.name.contains('\\')
        || config.name.contains("..")
    {
        return Err(invalid(format!(
            "experiment name '{}' must be a simple path segment",
            config.name
        )));
    }
    if config.seeds.is_empty() {
        return Err(invalid("experiment needs at least one seed".into()));
    }
    if config.variants.is_empty() {
        return Err(invalid("experiment needs at least one variant".into()));
    }
    if config.ticks == 0 {
        return Err(invalid("experiment needs at least one tick".into()));
    }
    if config.world.width < 4 || config.world.height < 4 {
        return Err(invalid("world must be at least 4x4".into()));
    }
    if config.hidden == 0 {
        return Err(invalid("hidden layer needs at least one unit".into()));
    }
    Ok(())
}

fn summarize_run(
    seed: u64,
    variant: Variant,
    report: &LabReport,
    metrics: &RunReport,
    csv_path: &Path,
) -> RunSummary {
    RunSummary {
        seed,
        variant: variant.label().to_string(),
        ticks: report.config.ticks,
        final_population: metrics.final_population(),
        peak_population: report
            .samples
            .iter()
            .map(|s| s.population)
            .max()
            .unwrap_or(0),
        births: metrics.total_births(),
        deaths: metrics.total_deaths(),
        extinct: metrics.is_extinct(),
        final_mean_energy: metrics.final_mean_energy(),
        learning_delta: metrics.learning_delta(),
        csv: csv_path.display().to_string(),
    }
}

fn pick_best(runs: &[RunSummary]) -> Option<&RunSummary> {
    runs.iter().max_by(|a, b| {
        a.final_population
            .cmp(&b.final_population)
            .then_with(|| b.seed.cmp(&a.seed))
    })
}

fn pick_worst(runs: &[RunSummary]) -> Option<&RunSummary> {
    runs.iter().min_by(|a, b| {
        a.final_population
            .cmp(&b.final_population)
            .then_with(|| a.seed.cmp(&b.seed))
    })
}

fn write_summary(path: &Path, report: &SweepReport) -> io::Result<()> {
    fs::write(path, report.to_json())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    fn temp_root(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "genesis_lab_exp_{tag}_{}_{nanos}",
            std::process::id()
        ))
    }

    fn tiny(name: &str) -> ExperimentConfig {
        ExperimentConfig {
            seeds: vec![11, 22],
            ticks: 24,
            agents: 8,
            world: WorldSize::square(16),
            variants: Variant::ALL.to_vec(),
            ..ExperimentConfig::new(name, vec![11, 22], Variant::ALL.to_vec())
        }
    }

    /// Re-reads the CSVs and re-aggregates them with the metrics module.
    fn metrics_from_csv(report: &SweepReport) -> Vec<(String, Summary)> {
        report
            .variant_summaries
            .iter()
            .map(|summary| {
                let runs: Vec<RunReport> = report
                    .runs
                    .iter()
                    .filter(|run| run.variant == summary.variant)
                    .map(|run| {
                        RunReport::read_csv(&run.csv, run.variant.clone(), run.seed)
                            .expect("metrics csv round-trip")
                    })
                    .collect();
                (summary.variant.clone(), lab_metrics::summarize(&runs))
            })
            .collect()
    }

    #[test]
    fn sweep_count_equals_seeds_times_variants() {
        let config = tiny("count");
        let root = temp_root("count");
        let report = run_sweep_in(&config, &root).expect("sweep");
        assert_eq!(report.runs.len(), config.seeds.len() * config.variants.len());
        assert_eq!(report.variant_summaries.len(), config.variants.len());
        for summary in &report.variant_summaries {
            assert_eq!(summary.runs(), config.seeds.len());
        }
        for run in &report.runs {
            assert!(Path::new(&run.csv).is_file(), "missing {}", run.csv);
        }
        let text = fs::read_to_string(&report.summary_path).expect("summary json");
        let value: serde_json::Value = serde_json::from_str(&text).expect("valid json");
        assert_eq!(value["name"], "count");
        assert_eq!(
            value["runs"].as_array().map(|runs| runs.len()),
            Some(config.seeds.len() * config.variants.len())
        );
        assert_eq!(
            value["variants"].as_array().map(|v| v.len()),
            Some(config.variants.len())
        );
        assert!(Path::new(&report.report_path).is_file());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn same_seed_reproduces_same_report() {
        let config = tiny("repro");
        let seed = 11;
        for variant in Variant::ALL {
            let first = run_single(&config, seed, variant);
            let second = run_single(&config, seed, variant);
            assert_eq!(first, second, "seed {seed} must reproduce for {variant:?}");
            assert_eq!(first.config.learning > 0.0, variant != Variant::NoLearning);
            assert_eq!(
                first.config.evolution,
                variant != Variant::Learning,
                "evolution toggle for {variant:?}"
            );
        }
    }

    #[test]
    fn deterministic_sweep_produces_identical_numbers() {
        let config = tiny("deterministic");
        let first_root = temp_root("det_a");
        let second_root = temp_root("det_b");
        let first = run_sweep_in(&config, &first_root).expect("first sweep");
        let second = run_sweep_in(&config, &second_root).expect("second sweep");

        let strip = |report: &SweepReport| -> Vec<RunSummary> {
            report
                .runs
                .iter()
                .cloned()
                .map(|mut run| {
                    run.csv.clear();
                    run
                })
                .collect()
        };
        assert_eq!(strip(&first), strip(&second));
        assert_eq!(first.ranking, second.ranking);
        assert_eq!(first.ab, second.ab);
        assert_eq!(
            first.to_markdown().replace(&first.name, ""),
            second.to_markdown().replace(&second.name, "")
        );
        let _ = fs::remove_dir_all(&first_root);
        let _ = fs::remove_dir_all(&second_root);
    }

    #[test]
    fn variant_labels_toggle_modes() {
        assert_eq!(Variant::NoLearning.label(), "no_learning");
        assert_eq!(Variant::Learning.label(), "learning");
        assert_eq!(Variant::LearningEvolution.label(), "learning_evolution");
        for variant in Variant::ALL {
            assert_eq!(Variant::from_label(variant.label()), Some(variant));
            let mut lab = LabConfig::default();
            variant.apply(&mut lab);
            match variant {
                Variant::NoLearning => {
                    assert_eq!(lab.learning, 0.0);
                    assert!(lab.evolution);
                }
                Variant::Learning => {
                    assert!(lab.learning > 0.0);
                    assert!(!lab.evolution);
                }
                Variant::LearningEvolution => {
                    assert!(lab.learning > 0.0);
                    assert!(lab.evolution);
                }
            }
        }
        assert_eq!(Variant::from_label("nope"), None);
    }

    #[test]
    fn summary_equals_metrics_aggregation() {
        let config = tiny("aggregate");
        let root = temp_root("aggregate");
        let report = run_sweep_in(&config, &root).expect("sweep");
        let recomputed = metrics_from_csv(&report);
        assert_eq!(recomputed.len(), report.variant_summaries.len());

        for (summary, (label, metrics)) in report.variant_summaries.iter().zip(&recomputed) {
            assert_eq!(&summary.variant, label);
            // CSV keeps 6 decimals, so compare floats with that tolerance.
            let close = |a: f32, b: f32| {
                assert!((a - b).abs() < 1e-4, "{label}: {a} != {b}");
            };
            assert_eq!(summary.metrics.final_population.n, metrics.final_population.n);
            assert_eq!(summary.metrics.runs, metrics.runs);
            close(metrics.final_population.mean, summary.metrics.final_population.mean);
            close(metrics.final_population.std, summary.metrics.final_population.std);
            close(metrics.learning_delta, summary.metrics.learning_delta);
            close(metrics.extinction_rate, summary.metrics.extinction_rate);
            assert_eq!(metrics.total_births, summary.metrics.total_births);
            assert_eq!(metrics.total_deaths, summary.metrics.total_deaths);
            for (a, b) in metrics.per_seed.iter().zip(&summary.metrics.per_seed) {
                assert_eq!((a.seed, a.config_name.clone()), (b.seed, b.config_name.clone()));
                assert_eq!(a.final_population, b.final_population);
                assert_eq!(a.births, b.births);
                assert_eq!(a.deaths, b.deaths);
                assert_eq!(a.extinct, b.extinct);
                close(a.learning_delta, b.learning_delta);
            }
            assert_eq!(summary.metrics.final_population.n, summary.runs());
            close(summary.mean_final_population(), metrics.final_population.mean);
            close(summary.std_final_population(), metrics.final_population.std);
            close(summary.learning_delta(), metrics.learning_delta);
            close(summary.extinction_rate(), metrics.extinction_rate);
            assert_eq!(summary.total_births(), metrics.total_births);
            assert_eq!(summary.total_deaths(), metrics.total_deaths);
        }

        // The per-variant JSON file is the metrics rendering, unchanged.
        let first = &report.variant_summaries[0];
        let variant_json = fs::read_to_string(
            Path::new(&report.output)
                .join(&first.variant)
                .join("summary.json"),
        )
        .expect("variant summary json");
        assert_eq!(variant_json, first.metrics_json());

        assert_eq!(report.ranking.len(), config.variants.len());
        assert!(report.ranking.iter().all(|label| {
            config
                .variants
                .iter()
                .any(|variant| variant.label() == label)
        }));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ab_comparison_follows_metrics_direction() {
        let config = tiny("ab");
        let root = temp_root("ab");
        let report = run_sweep_in(&config, &root).expect("sweep");
        let ab = report.ab.clone().expect("tiny has three variants");

        let summaries = metrics_from_csv(&report);
        assert_eq!(summaries.len(), 3);
        let expected = lab_metrics::compare_variants(
            &summaries[0].1,
            &summaries[2].1,
            Metric::FinalPopulation,
        );
        assert_eq!(ab.a, summaries[0].0);
        assert_eq!(ab.b, summaries[2].0);
        assert_eq!(ab.a_value, expected.a_value);
        assert_eq!(ab.b_value, expected.b_value);
        assert_eq!(ab.delta, expected.delta);
        assert_eq!(ab.delta, ab.b_value - ab.a_value);
        let expected_winner = expected.winner.map(|side| match side {
            lab_metrics::Side::A => ab.a.clone(),
            lab_metrics::Side::B => ab.b.clone(),
        });
        assert_eq!(ab.winner, expected_winner);
        match expected.direction {
            lab_metrics::Direction::Better => assert_eq!(ab.winner.as_deref(), Some(ab.b.as_str())),
            lab_metrics::Direction::Worse => assert_eq!(ab.winner.as_deref(), Some(ab.a.as_str())),
            lab_metrics::Direction::Flat => assert_eq!(ab.winner, None),
        }
        assert!(ab.describe().contains(&ab.metric));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn report_file_exists_and_names_every_variant() {
        let config = tiny("report");
        let root = temp_root("report");
        let report = run_sweep_in(&config, &root).expect("sweep");

        assert!(Path::new(&report.report_path).is_file());
        let markdown = fs::read_to_string(&report.report_path).expect("report.md");
        assert!(markdown.starts_with("# Experiment: report"));
        for summary in &report.variant_summaries {
            assert!(markdown.contains(&summary.variant), "missing {}", summary.variant);
        }
        assert!(markdown.contains("mean +/- std"));
        assert!(markdown.contains("learning delta"));
        assert!(markdown.contains("extinction rate"));
        assert!(markdown.contains("A/B:"));
        assert!(markdown.contains("Ranking:"));

        // summary.json embeds the metrics objects and the A/B block.
        let text = fs::read_to_string(&report.summary_path).expect("summary json");
        let value: serde_json::Value = serde_json::from_str(&text).expect("valid json");
        let variants = value["variants"].as_array().expect("variants array");
        for variant in variants {
            assert!(variant["final_population"]["mean"].is_number());
            assert!(variant["learning_delta"].is_number());
            assert_eq!(
                variant["learning_curve"].as_array().map(|c| c.len()),
                Some(CURVE_BUCKETS)
            );
        }
        assert_eq!(value["ab"]["metric"], "final_population");

        // Peak population and extinction flags are consistent with the CSVs.
        for run in &report.runs {
            let parsed =
                RunReport::read_csv(&run.csv, run.variant.clone(), run.seed).expect("csv");
            assert_eq!(run.final_population, parsed.final_population());
            assert_eq!(run.extinct, parsed.is_extinct());
            assert!(run.peak_population >= run.final_population);
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn learning_ab_preset_compares_learning_arms() {
        let config = preset("learning_ab").expect("preset");
        assert_eq!(config.variants, Variant::ALL.to_vec());
        assert_eq!(config.seeds.len(), 4);
        assert!(PRESETS.contains(&"learning_ab"));
        let root = temp_root("ab_preset");
        let mut small = config.clone();
        small.ticks = 16;
        small.agents = 8;
        small.world = WorldSize::square(16);
        small.seeds = vec![1, 2];
        let report = run_sweep_in(&small, &root).expect("sweep");
        assert_eq!(report.runs.len(), 6);
        let ab = report.ab.expect("A/B");
        assert_eq!(ab.a, "no_learning");
        assert_eq!(ab.b, "learning_evolution");
        assert_eq!(ab.metric, "final_population");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn tiny_sweep_is_bounded() {
        let config = tiny("runtime");
        let root = temp_root("runtime");
        let started = Instant::now();
        let report = run_sweep_in(&config, &root).expect("sweep");
        let elapsed = started.elapsed();
        assert_eq!(report.runs.len(), 6);
        assert!(
            elapsed.as_secs_f32() < 10.0,
            "tiny sweep took {elapsed:?}"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn unknown_preset_is_an_error() {
        assert!(preset("does-not-exist").is_none());
        assert!(run_named("does-not-exist").is_err());
        assert_eq!(config_name_from_args(["--config".into(), "tiny".into()]), Some("tiny".into()));
        assert_eq!(config_name_from_args(["--config=tiny".into()]), Some("tiny".into()));
        assert_eq!(config_name_from_args(["tiny".into()]), Some("tiny".into()));
    }
}
