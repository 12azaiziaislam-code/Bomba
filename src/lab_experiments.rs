//! Reproducible experiment configs and seed sweeps over [`crate::lab_runner`].
//!
//! A [`ExperimentConfig`] is a named matrix of `seeds x variants`. Every run
//! derives all of its randomness from its seed, so a sweep can be re-run and
//! diffed. Results are written as:
//!
//! ```text
//! lab_out/<name>/<variant>/seed_<n>.csv
//! lab_out/<name>/summary.json
//! ```
//!
//! The summary is a small, self-contained aggregation (never depends on the
//! separate `lab_metrics` module): mean/std final population, total
//! births/deaths, extinctions, best/worst seed and a variant ranking.

use crate::lab_runner::{run, LabConfig, LabReport};
use serde::Serialize;
use std::fs;
use std::io;
use std::path::Path;

/// Lifetime learning rate used by the learning variants.
pub const DEFAULT_LEARNING_RATE: f32 = 0.02;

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
    pub fn new(
        name: impl Into<String>,
        seeds: Vec<u64>,
        variants: Vec<Variant>,
    ) -> Self {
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

/// Per-run aggregation derived from one [`LabReport`].
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RunSummary {
    pub seed: u64,
    pub variant: String,
    pub ticks: u32,
    pub final_population: u32,
    pub peak_population: u32,
    pub births: u32,
    pub deaths: u32,
    pub extinct: bool,
    pub mean_energy: f32,
    pub food: f32,
    pub csv: String,
}

/// Aggregation for one variant across all of its seeds.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct VariantSummary {
    pub variant: String,
    pub runs: usize,
    pub mean_final_population: f32,
    pub std_final_population: f32,
    pub total_births: u32,
    pub total_deaths: u32,
    pub mean_births: f32,
    pub mean_deaths: f32,
    pub extinctions: usize,
    pub best_seed: Option<u64>,
    pub best_final_population: u32,
    pub worst_seed: Option<u64>,
    pub worst_final_population: u32,
}

/// Result of a sweep, also serialised to `summary.json`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SweepReport {
    pub name: String,
    pub output: String,
    pub summary_path: String,
    pub ticks: u32,
    pub agents: u32,
    pub world: WorldSize,
    pub seeds: Vec<u64>,
    pub runs: Vec<RunSummary>,
    pub variant_summaries: Vec<VariantSummary>,
    /// Variant labels ordered by mean final population, best first.
    pub ranking: Vec<String>,
    pub best: Option<RunSummary>,
    pub worst: Option<RunSummary>,
    pub extinctions: usize,
}

/// Builds the concrete [`LabConfig`] for one `(seed, variant)` cell.
pub fn build_lab_config(
    config: &ExperimentConfig,
    seed: u64,
    variant: Variant,
) -> LabConfig {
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
        let first = runs.len();
        for &seed in &config.seeds {
            let lab = build_lab_config(config, seed, variant);
            let report = run(lab);
            let csv_path = variant_dir.join(format!("seed_{seed}.csv"));
            fs::write(&csv_path, report.to_csv())?;
            runs.push(summarize_run(seed, variant, &report, &csv_path));
        }
        variant_summaries.push(summarize_variant(
            variant,
            &runs[first..],
        ));
    }

    let mut ranking: Vec<(String, f32)> = variant_summaries
        .iter()
        .map(|v| (v.variant.clone(), v.mean_final_population))
        .collect();
    ranking.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let summary_path = output.join("summary.json");
    let report = SweepReport {
        name: config.name.clone(),
        output: output.display().to_string(),
        summary_path: summary_path.display().to_string(),
        ticks: config.ticks,
        agents: config.agents,
        world: config.world,
        seeds: config.seeds.clone(),
        extinctions: runs.iter().filter(|run| run.extinct).count(),
        best: pick_best(&runs).cloned(),
        worst: pick_worst(&runs).cloned(),
        runs,
        variant_summaries,
        ranking: ranking.into_iter().map(|(label, _)| label).collect(),
    };
    write_summary(&summary_path, &report)?;
    Ok(report)
}

/// Runs one cell without writing files. Useful for reproducibility checks.
#[allow(dead_code)]
pub fn run_single(
    config: &ExperimentConfig,
    seed: u64,
    variant: Variant,
) -> LabReport {
    run(build_lab_config(config, seed, variant))
}

/// Named presets used by `scripts/lab_experiment.ps1` and the
/// `lab_experiment` binary.
pub fn preset(name: &str) -> Option<ExperimentConfig> {
    let seeds: Vec<u64> = match name {
        "tiny" => vec![1, 2],
        "baseline" => (1..=8).collect(),
        _ => return None,
    };
    let mut config = ExperimentConfig::new(name, seeds, Variant::ALL.to_vec());
    match name {
        "tiny" => {
            config.ticks = 40;
            config.agents = 10;
            config.world = WorldSize::square(24);
        }
        "baseline" => {
            config.ticks = 300;
            config.agents = 80;
            config.world = WorldSize::square(48);
        }
        _ => unreachable!("preset name matched above"),
    }
    Some(config)
}

/// Valid preset names, in display order.
pub const PRESETS: [&str; 2] = ["tiny", "baseline"];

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
    csv_path: &Path,
) -> RunSummary {
    let births = report.samples.iter().map(|s| s.births).sum();
    let deaths = report.samples.iter().map(|s| s.deaths).sum();
    let final_population = report.last().map(|s| s.population).unwrap_or(0);
    let peak_population = report
        .samples
        .iter()
        .map(|s| s.population)
        .max()
        .unwrap_or(0);
    RunSummary {
        seed,
        variant: variant.label().to_string(),
        ticks: report.config.ticks,
        final_population,
        peak_population,
        births,
        deaths,
        extinct: final_population == 0,
        mean_energy: report.last().map(|s| s.mean_energy).unwrap_or(0.0),
        food: report.last().map(|s| s.food).unwrap_or(0.0),
        csv: csv_path.display().to_string(),
    }
}

fn summarize_variant(variant: Variant, runs: &[RunSummary]) -> VariantSummary {
    let n = runs.len();
    let total_births = runs.iter().map(|r| r.births).sum();
    let total_deaths = runs.iter().map(|r| r.deaths).sum();
    let (mean_pop, std_pop) = mean_std(runs.iter().map(|r| r.final_population));
    let best = pick_best(runs);
    let worst = pick_worst(runs);
    VariantSummary {
        variant: variant.label().to_string(),
        runs: n,
        mean_final_population: mean_pop,
        std_final_population: std_pop,
        total_births,
        total_deaths,
        mean_births: if n > 0 {
            total_births as f32 / n as f32
        } else {
            0.0
        },
        mean_deaths: if n > 0 {
            total_deaths as f32 / n as f32
        } else {
            0.0
        },
        extinctions: runs.iter().filter(|r| r.extinct).count(),
        best_seed: best.map(|r| r.seed),
        best_final_population: best.map(|r| r.final_population).unwrap_or(0),
        worst_seed: worst.map(|r| r.seed),
        worst_final_population: worst.map(|r| r.final_population).unwrap_or(0),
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

fn mean_std(values: impl Iterator<Item = u32>) -> (f32, f32) {
    let values: Vec<f64> = values.map(|v| v as f64).collect();
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values
        .iter()
        .map(|v| (v - mean) * (v - mean))
        .sum::<f64>()
        / values.len() as f64;
    (mean as f32, variance.sqrt() as f32)
}

fn write_summary(path: &Path, report: &SweepReport) -> io::Result<()> {
    let json = serde_json::to_string_pretty(report)
        .map_err(|err| io::Error::new(io::ErrorKind::Other, err))?;
    fs::write(path, json)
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

    #[test]
    fn sweep_count_equals_seeds_times_variants() {
        let config = tiny("count");
        let root = temp_root("count");
        let report = run_sweep_in(&config, &root).expect("sweep");
        assert_eq!(report.runs.len(), config.seeds.len() * config.variants.len());
        assert_eq!(report.variant_summaries.len(), config.variants.len());
        for summary in &report.variant_summaries {
            assert_eq!(summary.runs, config.seeds.len());
        }
        // Every cell has its own CSV and the summary is valid JSON.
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
    fn aggregation_matches_runs_and_ranks_variants() {
        let config = tiny("aggregate");
        let root = temp_root("aggregate");
        let report = run_sweep_in(&config, &root).expect("sweep");
        for summary in &report.variant_summaries {
            let runs: Vec<_> = report
                .runs
                .iter()
                .filter(|r| r.variant == summary.variant)
                .collect();
            assert_eq!(runs.len(), summary.runs);
            let mean = runs
                .iter()
                .map(|r| r.final_population as f32)
                .sum::<f32>()
                / runs.len() as f32;
            assert!((summary.mean_final_population - mean).abs() < 1e-5);
            assert_eq!(
                summary.total_births,
                runs.iter().map(|r| r.births).sum::<u32>()
            );
            assert_eq!(
                summary.extinctions,
                runs.iter().filter(|r| r.extinct).count()
            );
        }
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
