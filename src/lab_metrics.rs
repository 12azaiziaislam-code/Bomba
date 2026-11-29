//! Scientific metrics and reporting for headless lab experiments.
//!
//! This module is deliberately independent of the game simulation and the UI.
//! It consumes runs (as produced by the lab harness), persists them as CSV, and
//! aggregates many seeds into a single comparable summary:
//!
//! * [`Sample`] - one row of measurements for a single tick;
//! * [`RunReport`] - a named configuration, its seed, and its samples;
//! * [`Summary`] - cross-seed statistics, per-seed table and JSON rendering.
//!
//! Every aggregate is bounded in work and safe against missing or non-finite
//! data: empty reports collapse to zeros rather than panics, and `NaN`/infinite
//! readings are skipped instead of poisoning the summary.

use std::error::Error;
use std::fmt::{self, Write as _};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Number of actions tracked in [`Sample::action_histogram`].
pub const N_ACTIONS: usize = 5;
/// Human-readable action names, in histogram order.
pub const ACTION_LABELS: [&str; N_ACTIONS] = ["north", "south", "east", "west", "eat"];

/// CSV header for [`RunReport::to_csv`]. Kept in one place so the writer and
/// reader can never drift apart.
pub const CSV_HEADER: &str = "tick,population,mean_energy,food,births,deaths,mean_age,\
act_north,act_south,act_east,act_west,act_eat,mean_weight_norm,diversity,extinct";

/// Fraction of the run used as the "early" and "late" learning windows.
const LEARNING_WINDOW: f32 = 0.25;
/// Upper bound on learning-curve buckets, so a bad argument stays cheap.
const MAX_CURVE_BUCKETS: usize = 64;
/// Values below this magnitude count as zero for relative comparisons.
const EPS: f32 = 1e-9;

/// One row of measurements for a single tick.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub tick: u32,
    pub population: u32,
    pub mean_energy: f32,
    pub food: f32,
    pub births: u32,
    pub deaths: u32,
    pub mean_age: f32,
    /// Action counts observed in the window ending at `tick`.
    pub action_histogram: [u32; N_ACTIONS],
    pub mean_weight_norm: f32,
    /// Behavioural diversity in `0..=1` (e.g. distinct strategies / population).
    pub diversity: f32,
    /// True when the run had already collapsed by this tick.
    pub extinct: bool,
}

impl Sample {
    /// Population collapsed to nothing.
    pub fn is_extinct(&self) -> bool {
        self.extinct || self.population == 0
    }

    /// Total actions recorded in this window.
    pub fn action_total(&self) -> u64 {
        self.action_histogram.iter().map(|c| u64::from(*c)).sum()
    }
}

/// A single experiment run: named configuration, seed and sampled metrics.
#[derive(Clone, Debug, PartialEq)]
pub struct RunReport {
    pub config_name: String,
    pub seed: u64,
    pub samples: Vec<Sample>,
}

impl RunReport {
    /// Builds a report from already-collected samples.
    pub fn new(config_name: impl Into<String>, seed: u64, samples: Vec<Sample>) -> Self {
        Self {
            config_name: config_name.into(),
            seed,
            samples,
        }
    }

    /// Most recent sample, if the run produced any.
    pub fn last(&self) -> Option<&Sample> {
        self.samples.last()
    }

    /// Population at the end of the run (0 for a run without samples).
    pub fn final_population(&self) -> u32 {
        self.last().map_or(0, |s| s.population)
    }

    /// Mean energy at the end of the run.
    pub fn final_mean_energy(&self) -> f32 {
        self.last().map_or(0.0, |s| s.mean_energy)
    }

    /// True when the final sample reports collapse. An empty run is treated as
    /// "unknown", not extinct, so it does not inflate the extinction rate.
    pub fn is_extinct(&self) -> bool {
        self.last().is_some_and(Sample::is_extinct)
    }

    /// Births summed over every sample window.
    pub fn total_births(&self) -> u64 {
        self.samples.iter().map(|s| u64::from(s.births)).sum()
    }

    /// Deaths summed over every sample window.
    pub fn total_deaths(&self) -> u64 {
        self.samples.iter().map(|s| u64::from(s.deaths)).sum()
    }

    /// Mean energy over the first quarter of the run.
    pub fn early_mean_energy(&self) -> f32 {
        mean_energy_in(&self.samples[..window_len(self.samples.len())])
    }

    /// Mean energy over the last quarter of the run.
    pub fn late_mean_energy(&self) -> f32 {
        let start = self.samples.len() - window_len(self.samples.len());
        mean_energy_in(&self.samples[start..])
    }

    /// Learning delta: late mean energy minus early mean energy. Zero for runs
    /// too short to have two windows.
    pub fn learning_delta(&self) -> f32 {
        if self.samples.len() < 2 {
            return 0.0;
        }
        let delta = f64::from(self.late_mean_energy()) - f64::from(self.early_mean_energy());
        finite_f32(delta as f32)
    }

    /// Renders the run as CSV text (header + one line per sample).
    pub fn to_csv(&self) -> String {
        let mut out = String::with_capacity(128 + self.samples.len() * 112);
        out.push_str(CSV_HEADER);
        out.push('\n');
        for s in &self.samples {
            let _ = writeln!(
                out,
                "{},{},{:.6},{:.6},{},{},{:.4},{},{},{},{},{},{:.6},{:.6},{}",
                s.tick,
                s.population,
                csv_num(s.mean_energy),
                csv_num(s.food),
                s.births,
                s.deaths,
                csv_num(s.mean_age),
                s.action_histogram[0],
                s.action_histogram[1],
                s.action_histogram[2],
                s.action_histogram[3],
                s.action_histogram[4],
                csv_num(s.mean_weight_norm),
                csv_num(s.diversity),
                if s.extinct { 1 } else { 0 },
            );
        }
        out
    }

    /// Parses CSV produced by [`RunReport::to_csv`].
    pub fn from_csv(config_name: impl Into<String>, seed: u64, text: &str) -> Result<Self, CsvError> {
        let mut samples = Vec::new();
        let mut lines = text.lines().enumerate();
        let mut saw_header = false;
        for (idx, raw) in lines.by_ref() {
            let line = raw.trim();
            if line.is_empty() {
                continue;
            }
            if !saw_header {
                saw_header = true;
                if !line.starts_with("tick,") {
                    return Err(CsvError::new(idx + 1, "missing CSV header"));
                }
                continue;
            }
            samples.push(parse_sample(line, idx + 1)?);
        }
        Ok(Self::new(config_name, seed, samples))
    }

    /// Writes `dir/<config_name>_<seed>.csv` and returns the file path.
    pub fn write_csv(&self, dir: impl AsRef<Path>) -> io::Result<PathBuf> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;
        let path = dir.join(format!(
            "{}_{}.csv",
            sanitize_component(&self.config_name),
            self.seed
        ));
        fs::write(&path, self.to_csv())?;
        Ok(path)
    }

    /// Reads a CSV written by [`RunReport::write_csv`].
    pub fn read_csv(
        path: impl AsRef<Path>,
        config_name: impl Into<String>,
        seed: u64,
    ) -> Result<Self, CsvError> {
        let path = path.as_ref();
        let text = fs::read_to_string(path)
            .map_err(|e| CsvError::new(0, format!("{}: {e}", path.display())))?;
        Self::from_csv(config_name, seed, &text)
    }

    /// Compact JSON description of this run (one object).
    pub fn to_json(&self) -> String {
        let final_pop = self.final_population();
        let mut out = String::with_capacity(256);
        out.push_str("{\"config_name\":");
        push_json_string(&mut out, &self.config_name);
        let _ = write!(
            out,
            ",\"seed\":{},\"samples\":{},\"final_population\":{},\
             \"final_mean_energy\":{},\"learning_delta\":{},\"extinct\":{},\
             \"total_births\":{},\"total_deaths\":{}}}",
            self.seed,
            self.samples.len(),
            final_pop,
            json_num(self.final_mean_energy()),
            json_num(self.learning_delta()),
            self.is_extinct(),
            self.total_births(),
            self.total_deaths(),
        );
        out
    }
}

/// Distribution of one metric across runs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub n: usize,
    pub mean: f32,
    /// Population standard deviation (divides by `n`).
    pub std: f32,
    pub min: f32,
    pub max: f32,
}

impl Stats {
    /// Computes stats over the finite values only. Empty/all-NaN input yields
    /// all-zero stats.
    pub fn from_values<S: AsRef<[f32]>>(values: S) -> Self {
        let values = values.as_ref();
        let mut n = 0usize;
        let mut sum = 0.0f64;
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for &v in values {
            if !v.is_finite() {
                continue;
            }
            let v = f64::from(v);
            n += 1;
            sum += v;
            min = min.min(v);
            max = max.max(v);
        }
        if n == 0 {
            return Self::default();
        }
        let mean = sum / n as f64;
        let mut var = 0.0f64;
        for &v in values {
            if v.is_finite() {
                let d = f64::from(v) - mean;
                var += d * d;
            }
        }
        Self {
            n,
            mean: mean as f32,
            std: (var / n as f64).sqrt() as f32,
            min: min as f32,
            max: max as f32,
        }
    }

    /// Value used when a `Stats` is empty; helpful for JSON / tables.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}

/// One row of the per-seed table inside a [`Summary`].
#[derive(Clone, Debug, PartialEq)]
pub struct SeedRow {
    pub seed: u64,
    pub config_name: String,
    pub final_population: u32,
    pub final_mean_energy: f32,
    pub learning_delta: f32,
    pub extinct: bool,
    pub births: u64,
    pub deaths: u64,
}

/// Cross-seed aggregate of many runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    pub runs: usize,
    /// Stats over the final population of each run.
    pub final_population: Stats,
    /// Mean of the per-run learning deltas.
    pub learning_delta: f32,
    /// Fraction of non-empty runs that ended extinct, in `0..=1`.
    pub extinction_rate: f32,
    pub total_births: u64,
    pub total_deaths: u64,
    /// Shannon entropy (bits) of the pooled action histogram.
    pub action_entropy: f32,
    /// Pooled action counts across every sample of every run.
    pub action_counts: [u64; N_ACTIONS],
    pub per_seed: Vec<SeedRow>,
}

impl Summary {
    /// Convenience accessor: mean final population.
    pub fn mean_final_population(&self) -> f32 {
        self.final_population.mean
    }

    /// Renders the summary as a JSON object with a stable key order.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512 + self.per_seed.len() * 192);
        let _ = write!(
            out,
            "{{\"runs\":{},\"final_population\":{{\"n\":{},\"mean\":{},\"std\":{},\
             \"min\":{},\"max\":{}}},\"learning_delta\":{},\"extinction_rate\":{},\
             \"total_births\":{},\"total_deaths\":{},\"action_entropy\":{},\
             \"action_counts\":[",
            self.runs,
            self.final_population.n,
            json_num(self.final_population.mean),
            json_num(self.final_population.std),
            json_num(self.final_population.min),
            json_num(self.final_population.max),
            json_num(self.learning_delta),
            json_num(self.extinction_rate),
            self.total_births,
            self.total_deaths,
            json_num(self.action_entropy),
        );
        for (i, c) in self.action_counts.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{c}");
        }
        out.push_str("],\"per_seed\":[");
        for (i, row) in self.per_seed.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"seed\":");
            let _ = write!(out, "{},\"config_name\":", row.seed);
            push_json_string(&mut out, &row.config_name);
            let _ = write!(
                out,
                ",\"final_population\":{},\"final_mean_energy\":{},\
                 \"learning_delta\":{},\"extinct\":{},\"births\":{},\"deaths\":{}}}",
                row.final_population,
                json_num(row.final_mean_energy),
                json_num(row.learning_delta),
                row.extinct,
                row.births,
                row.deaths,
            );
        }
        out.push_str("]}");
        out
    }

    /// Writes the JSON summary to `path`.
    pub fn write_json(&self, path: impl AsRef<Path>) -> io::Result<PathBuf> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, self.to_json())?;
        Ok(path.to_path_buf())
    }
}

/// Aggregates many runs into a [`Summary`]. Deterministic and NaN-safe.
pub fn summarize(reports: &[RunReport]) -> Summary {
    let mut finals = Vec::with_capacity(reports.len());
    let mut deltas = Vec::with_capacity(reports.len());
    let mut per_seed = Vec::with_capacity(reports.len());
    let mut pooled = [0u64; N_ACTIONS];
    let mut births = 0u64;
    let mut deaths = 0u64;
    let mut with_samples = 0usize;
    let mut extinct = 0usize;

    for run in reports {
        births += run.total_births();
        deaths += run.total_deaths();
        for sample in &run.samples {
            for (slot, count) in pooled.iter_mut().zip(sample.action_histogram) {
                *slot += u64::from(count);
            }
        }
        if !run.samples.is_empty() {
            with_samples += 1;
            if run.is_extinct() {
                extinct += 1;
            }
        }
        finals.push(run.final_population() as f32);
        deltas.push(run.learning_delta());
        per_seed.push(SeedRow {
            seed: run.seed,
            config_name: run.config_name.clone(),
            final_population: run.final_population(),
            final_mean_energy: finite_f32(run.final_mean_energy()),
            learning_delta: run.learning_delta(),
            extinct: run.is_extinct(),
            births: run.total_births(),
            deaths: run.total_deaths(),
        });
    }

    // Stable, deterministic ordering even when seeds are duplicated.
    per_seed.sort_by(|a, b| a.seed.cmp(&b.seed).then_with(|| a.config_name.cmp(&b.config_name)));

    Summary {
        runs: reports.len(),
        final_population: Stats::from_values(&finals),
        learning_delta: finite_f32(mean_of(&deltas)),
        extinction_rate: if with_samples == 0 {
            0.0
        } else {
            extinct as f32 / with_samples as f32
        },
        total_births: births,
        total_deaths: deaths,
        action_entropy: entropy_bits(&pooled),
        action_counts: pooled,
        per_seed,
    }
}

/// One point of a bucketed learning curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurvePoint {
    /// Normalised position in the run, `(bucket + 0.5) / buckets`.
    pub progress: f32,
    pub mean_energy: f32,
    /// Number of samples that landed in this bucket.
    pub samples: usize,
}

/// Bucketed mean energy over normalised run progress. Each run contributes
/// equally regardless of sample count; buckets with no data report `0.0`.
pub fn learning_curve(reports: &[RunReport], buckets: usize) -> Vec<CurvePoint> {
    let buckets = buckets.clamp(1, MAX_CURVE_BUCKETS);
    let mut sums = vec![0.0f64; buckets];
    let mut counts = vec![0usize; buckets];
    for run in reports {
        let n = run.samples.len();
        if n == 0 {
            continue;
        }
        for (idx, sample) in run.samples.iter().enumerate() {
            if !sample.mean_energy.is_finite() {
                continue;
            }
            let frac = if n == 1 {
                0.0
            } else {
                idx as f32 / (n - 1) as f32
            };
            let bucket = ((frac * buckets as f32) as usize).min(buckets - 1);
            sums[bucket] += f64::from(sample.mean_energy);
            counts[bucket] += 1;
        }
    }
    (0..buckets)
        .map(|i| CurvePoint {
            progress: (i as f32 + 0.5) / buckets as f32,
            mean_energy: if counts[i] == 0 {
                0.0
            } else {
                (sums[i] / counts[i] as f64) as f32
            },
            samples: counts[i],
        })
        .collect()
}

/// Run with the largest final population. Ties go to the smallest seed.
pub fn best_run(reports: &[RunReport]) -> Option<&RunReport> {
    reports
        .iter()
        .filter(|r| !r.samples.is_empty())
        .min_by(|a, b| {
            b.final_population()
                .cmp(&a.final_population())
                .then_with(|| a.seed.cmp(&b.seed))
        })
}

/// Run with the smallest final population. Ties go to the smallest seed.
pub fn worst_run(reports: &[RunReport]) -> Option<&RunReport> {
    reports
        .iter()
        .filter(|r| !r.samples.is_empty())
        .min_by(|a, b| {
            a.final_population()
                .cmp(&b.final_population())
                .then_with(|| a.seed.cmp(&b.seed))
        })
}

/// Seed of the run with the largest final population.
pub fn best_seed(reports: &[RunReport]) -> Option<u64> {
    best_run(reports).map(|r| r.seed)
}

/// Seed of the run with the smallest final population.
pub fn worst_seed(reports: &[RunReport]) -> Option<u64> {
    worst_run(reports).map(|r| r.seed)
}

/// Metric selectable for an A/B comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    FinalPopulation,
    MeanEnergy,
    LearningDelta,
    ExtinctionRate,
}

impl Metric {
    /// Stable label used in reports.
    pub fn label(self) -> &'static str {
        match self {
            Metric::FinalPopulation => "final_population",
            Metric::MeanEnergy => "final_mean_energy",
            Metric::LearningDelta => "learning_delta",
            Metric::ExtinctionRate => "extinction_rate",
        }
    }

    /// Whether a larger value is the better outcome.
    pub fn higher_is_better(self) -> bool {
        !matches!(self, Metric::ExtinctionRate)
    }

    fn value(self, summary: &Summary) -> f32 {
        match self {
            Metric::FinalPopulation => summary.final_population.mean,
            Metric::MeanEnergy => summary.per_seed.iter().map(|r| r.final_mean_energy).sum::<f32>()
                / summary.per_seed.len().max(1) as f32,
            Metric::LearningDelta => summary.learning_delta,
            Metric::ExtinctionRate => summary.extinction_rate,
        }
    }
}

/// Which side of a comparison came out ahead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    A,
    B,
}

/// Whether the B-A delta moves in the metric's favourable direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Better,
    Worse,
    Flat,
}

/// Result of comparing two variants on one metric.
#[derive(Clone, Debug, PartialEq)]
pub struct AbComparison {
    pub metric: &'static str,
    pub a_value: f32,
    pub b_value: f32,
    /// `b_value - a_value`.
    pub delta: f32,
    /// `delta` as a percentage of `|a_value|` (bounded; 0 when undefined).
    pub relative_pct: f32,
    pub direction: Direction,
    pub winner: Option<Side>,
}

impl AbComparison {
    /// One-line human-readable description.
    pub fn describe(&self) -> String {
        let verdict = match (self.direction, self.winner) {
            (Direction::Flat, _) => "no difference".to_string(),
            (_, Some(Side::A)) => format!("A better by {:.4}", self.delta.abs()),
            (_, Some(Side::B)) => format!("B better by {:.4}", self.delta.abs()),
            (_, None) => "incomparable".to_string(),
        };
        format!(
            "{}: A={:.4} B={:.4} delta={:+.4} ({:+.2}%) -> {verdict}",
            self.metric, self.a_value, self.b_value, self.delta, self.relative_pct
        )
    }
}

/// Compares summary `a` against summary `b` on `metric`.
///
/// `delta` is always `b - a`; `direction` says whether B improved or regressed
/// relative to A for that metric (lower extinction rate is better).
pub fn compare_variants(a: &Summary, b: &Summary, metric: Metric) -> AbComparison {
    let a_value = finite_f32(metric.value(a));
    let b_value = finite_f32(metric.value(b));
    let delta = finite_f32(b_value - a_value);
    let threshold = EPS.max(1e-6 * a_value.abs().max(b_value.abs()));
    let direction = if delta.abs() <= threshold {
        Direction::Flat
    } else if (delta > 0.0) == metric.higher_is_better() {
        Direction::Better
    } else {
        Direction::Worse
    };
    let winner = match direction {
        Direction::Flat => None,
        Direction::Better => Some(Side::B),
        Direction::Worse => Some(Side::A),
    };
    let relative_pct = if a_value.abs() > EPS {
        finite_f32(delta / a_value.abs() * 100.0)
    } else if delta.abs() <= EPS {
        0.0
    } else {
        100.0 * delta.signum()
    };
    AbComparison {
        metric: metric.label(),
        a_value,
        b_value,
        delta,
        relative_pct,
        direction,
        winner,
    }
}

/// Error raised while parsing metrics CSV.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CsvError {
    /// 1-based source line, or 0 for I/O failures.
    pub line: usize,
    pub message: String,
}

impl CsvError {
    fn new(line: usize, message: impl Into<String>) -> Self {
        Self {
            line,
            message: message.into(),
        }
    }
}

impl fmt::Display for CsvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line == 0 {
            write!(f, "{}", self.message)
        } else {
            write!(f, "line {}: {}", self.line, self.message)
        }
    }
}

impl Error for CsvError {}

/// Length of the early/late learning window for `n` samples.
fn window_len(n: usize) -> usize {
    if n < 2 {
        return n;
    }
    ((n as f32 * LEARNING_WINDOW).round() as usize).clamp(1, n / 2)
}

/// Mean of the finite `mean_energy` values in `samples`.
fn mean_energy_in(samples: &[Sample]) -> f32 {
    let values: Vec<f32> = samples
        .iter()
        .map(|s| s.mean_energy)
        .filter(|v| v.is_finite())
        .collect();
    finite_f32(mean_of(&values))
}

/// f64 mean of a slice, returning 0.0 for an empty slice.
fn mean_of(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for &v in values {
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

/// Replaces non-finite values with 0.0 so aggregates stay usable.
fn finite_f32(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

/// Shannon entropy of a count histogram, in bits.
fn entropy_bits(counts: &[u64]) -> f32 {
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let total = total as f64;
    let mut h = 0.0f64;
    for &c in counts {
        if c == 0 {
            continue;
        }
        let p = c as f64 / total;
        h -= p * p.log2();
    }
    finite_f32(h as f32)
}

/// CSV number rendering; non-finite values keep their parseable spelling.
fn csv_num(v: f32) -> String {
    if v.is_finite() {
        format!("{v:.6}")
    } else {
        format!("{v}")
    }
}

/// JSON number rendering; non-finite values become `null`.
fn json_num(v: f32) -> String {
    if v.is_finite() {
        format!("{v:.6}")
    } else {
        "null".to_string()
    }
}

/// Appends a JSON string literal with the minimal required escaping.
fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Keeps generated file names to a safe character set.
fn sanitize_component(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "run".to_string()
    } else {
        cleaned
    }
}

/// Parses one CSV data row into a [`Sample`].
fn parse_sample(line: &str, line_no: usize) -> Result<Sample, CsvError> {
    let fields: Vec<&str> = line.split(',').map(str::trim).collect();
    if fields.len() != 15 {
        return Err(CsvError::new(
            line_no,
            format!("expected 15 columns, found {}", fields.len()),
        ));
    }
    let mut hist = [0u32; N_ACTIONS];
    let mut hist_error = None;
    for (i, slot) in hist.iter_mut().enumerate() {
        match fields[7 + i].parse::<u32>() {
            Ok(v) => *slot = v,
            Err(_) => hist_error = Some(i),
        }
    }
    if let Some(i) = hist_error {
        return Err(CsvError::new(
            line_no,
            format!("invalid action count for {}", ACTION_LABELS[i]),
        ));
    }
    Ok(Sample {
        tick: parse_u32(fields[0], line_no, "tick")?,
        population: parse_u32(fields[1], line_no, "population")?,
        mean_energy: parse_f32(fields[2], line_no, "mean_energy")?,
        food: parse_f32(fields[3], line_no, "food")?,
        births: parse_u32(fields[4], line_no, "births")?,
        deaths: parse_u32(fields[5], line_no, "deaths")?,
        mean_age: parse_f32(fields[6], line_no, "mean_age")?,
        action_histogram: hist,
        mean_weight_norm: parse_f32(fields[12], line_no, "mean_weight_norm")?,
        diversity: parse_f32(fields[13], line_no, "diversity")?,
        extinct: parse_bool(fields[14], line_no, "extinct")?,
    })
}

fn parse_u32(text: &str, line: usize, field: &str) -> Result<u32, CsvError> {
    text.parse::<u32>()
        .map_err(|_| CsvError::new(line, format!("invalid {field}: {text:?}")))
}

fn parse_f32(text: &str, line: usize, field: &str) -> Result<f32, CsvError> {
    text.parse::<f32>()
        .map_err(|_| CsvError::new(line, format!("invalid {field}: {text:?}")))
}

fn parse_bool(text: &str, line: usize, field: &str) -> Result<bool, CsvError> {
    match text {
        "1" | "true" | "True" | "TRUE" => Ok(true),
        "0" | "false" | "False" | "FALSE" => Ok(false),
        other => Err(CsvError::new(line, format!("invalid {field}: {other:?}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(tick: u32, population: u32, mean_energy: f32) -> Sample {
        Sample {
            tick,
            population,
            mean_energy,
            food: 12.5,
            births: 1,
            deaths: 0,
            mean_age: 7.25,
            action_histogram: [1, 2, 3, 4, 5],
            mean_weight_norm: 2.75,
            diversity: 0.5,
            extinct: population == 0,
        }
    }

    fn run(seed: u64, energies: &[f32], population: u32) -> RunReport {
        let samples = energies
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let mut s = sample(i as u32 * 10, population, *e);
                s.births = 2;
                s.deaths = 1;
                s
            })
            .collect();
        RunReport::new("baseline", seed, samples)
    }

    fn approx(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-4, "expected {b}, got {a}");
    }

    #[test]
    fn csv_round_trip_preserves_samples() {
        let mut original = run(7, &[0.25, 0.5, 0.75, 1.0], 42);
        original.config_name = "cfg a/b".to_string();
        let mut last = original.samples.last().cloned().unwrap();
        last.action_histogram = [9, 8, 7, 6, 5];
        last.diversity = 0.875;
        last.extinct = true;
        *original.samples.last_mut().unwrap() = last;

        let text = original.to_csv();
        assert_eq!(text.lines().next(), Some(CSV_HEADER));
        assert_eq!(text.lines().count(), original.samples.len() + 1);

        let parsed = RunReport::from_csv(original.config_name.clone(), original.seed, &text)
            .expect("parse csv");
        assert_eq!(parsed.seed, original.seed);
        assert_eq!(parsed.config_name, original.config_name);
        assert_eq!(parsed.samples.len(), original.samples.len());
        for (a, b) in parsed.samples.iter().zip(&original.samples) {
            assert_eq!(a.tick, b.tick);
            assert_eq!(a.population, b.population);
            assert_eq!(a.action_histogram, b.action_histogram);
            assert_eq!(a.births, b.births);
            assert_eq!(a.deaths, b.deaths);
            assert_eq!(a.extinct, b.extinct);
            approx(a.mean_energy, b.mean_energy);
            approx(a.food, b.food);
            approx(a.mean_age, b.mean_age);
            approx(a.mean_weight_norm, b.mean_weight_norm);
            approx(a.diversity, b.diversity);
        }
        assert!(parsed.samples.last().unwrap().extinct);

        // File round-trip through the disk helpers.
        let dir = std::env::temp_dir().join(format!("genesis_metrics_{}", std::process::id()));
        let path = original.write_csv(&dir).expect("write csv");
        let reread = RunReport::read_csv(&path, original.config_name.clone(), original.seed)
            .expect("read csv");
        assert_eq!(reread.samples.len(), original.samples.len());

        // Missing header is an error, not a panic.
        assert!(RunReport::from_csv("x", 1, "1,2,3\n").is_err());
        assert!(RunReport::from_csv("x", 1, "").is_ok());
    }

    #[test]
    fn summary_math_is_correct() {
        let reports = vec![
            run(1, &[0.2, 0.2, 1.0, 2.0, 2.0], 10),
            run(2, &[0.4, 0.4, 2.0, 3.0, 3.0], 20),
            run(3, &[0.6, 0.6, 3.0, 4.0, 4.0], 30),
        ];
        let s = summarize(&reports);
        assert_eq!(s.runs, 3);
        assert_eq!(s.final_population.n, 3);
        approx(s.final_population.mean, 20.0);
        approx(s.final_population.min, 10.0);
        approx(s.final_population.max, 30.0);
        // Population std of {10,20,30} = sqrt(200/3).
        approx(s.final_population.std, (200.0f32 / 3.0).sqrt());

        // Each run: early window = first sample, late = last sample.
        // run1 delta = 2.0 - 0.2 = 1.8; run2 = 3.0 - 0.4 = 2.6; run3 = 4.0 - 0.6 = 3.4.
        approx(s.learning_delta, (1.8 + 2.6 + 3.4) / 3.0);

        assert_eq!(s.total_births, 3 * 5 * 2);
        assert_eq!(s.total_deaths, 3 * 5);
        assert_eq!(s.action_counts, [15, 30, 45, 60, 75]);
        // Uniform-ish pooled histogram across 5 bins -> entropy < log2(5).
        assert!(s.action_entropy > 0.0 && s.action_entropy < 5f32.log2() + 1e-4);
        assert_eq!(s.extinction_rate, 0.0);
        assert_eq!(s.per_seed.iter().map(|r| r.seed).collect::<Vec<_>>(), vec![1, 2, 3]);

        let json = s.to_json();
        assert!(json.starts_with("{\"runs\":3"));
        assert!(json.contains("\"learning_delta\":"));
        assert!(json.contains("\"per_seed\":["));
        assert!(json.ends_with("]}"));
        assert_eq!(json.matches('{').count(), json.matches('}').count());
    }

    #[test]
    fn extinction_rate_counts_only_non_empty_runs() {
        let mut dead = run(4, &[1.0, 0.0], 0);
        dead.samples.last_mut().unwrap().extinct = true;
        let alive = run(5, &[1.0, 1.0], 12);
        let empty = RunReport::new("baseline", 6, Vec::new());
        let reports = vec![dead, alive, empty];
        let s = summarize(&reports);
        approx(s.extinction_rate, 0.5);
        assert_eq!(s.final_population.n, 3, "empty runs still contribute a 0");
        assert_eq!(best_seed(&reports), Some(5));
        assert_eq!(worst_seed(&reports), Some(4));
        assert_eq!(best_seed(&[]), None);
    }

    #[test]
    fn ab_comparison_reports_direction() {
        let a = summarize(&[run(1, &[1.0, 1.0], 10), run(2, &[1.0, 1.0], 12)]);
        let b = summarize(&[run(3, &[2.0, 2.0], 20), run(4, &[2.0, 2.0], 24)]);

        let cmp = compare_variants(&a, &b, Metric::FinalPopulation);
        approx(cmp.a_value, 11.0);
        approx(cmp.b_value, 22.0);
        approx(cmp.delta, 11.0);
        approx(cmp.relative_pct, 100.0);
        assert_eq!(cmp.direction, Direction::Better);
        assert_eq!(cmp.winner, Some(Side::B));
        assert!(cmp.describe().contains("B better"));

        let reverse = compare_variants(&b, &a, Metric::FinalPopulation);
        assert_eq!(reverse.direction, Direction::Worse);
        assert_eq!(reverse.winner, Some(Side::A));

        // Extinction rate: lower is better, so a rise is a regression.
        let mut doomed = run(9, &[1.0, 0.0], 0);
        doomed.samples.last_mut().unwrap().extinct = true;
        let risky = summarize(&[doomed]);
        let cmp = compare_variants(&a, &risky, Metric::ExtinctionRate);
        assert_eq!(cmp.direction, Direction::Worse);
        assert_eq!(cmp.winner, Some(Side::A));

        let flat = compare_variants(&a, &a.clone(), Metric::MeanEnergy);
        assert_eq!(flat.direction, Direction::Flat);
        assert_eq!(flat.winner, None);
    }

    #[test]
    fn empty_runs_produce_zeroed_summary() {
        let s = summarize(&[]);
        assert_eq!(s.runs, 0);
        assert_eq!(s.final_population, Stats::default());
        assert!(s.final_population.is_empty());
        approx(s.learning_delta, 0.0);
        approx(s.extinction_rate, 0.0);
        approx(s.action_entropy, 0.0);
        assert!(s.per_seed.is_empty());
        let json = s.to_json();
        assert!(json.contains("\"runs\":0"));
        assert!(json.contains("\"n\":0"));

        let empty = RunReport::new("nothing", 1, Vec::new());
        assert_eq!(empty.final_population(), 0);
        assert_eq!(empty.learning_delta(), 0.0);
        assert!(!empty.is_extinct());
        assert_eq!(empty.to_csv().lines().count(), 1, "header only");
        assert!(empty.to_json().contains("\"samples\":0"));
        let curve = learning_curve(&[empty], 4);
        assert_eq!(curve.len(), 4);
        assert!(curve.iter().all(|p| p.samples == 0 && p.mean_energy == 0.0));
    }

    #[test]
    fn nan_and_infinite_values_are_ignored() {
        let mut dirty = run(1, &[1.0, f32::NAN, f32::INFINITY, 3.0], 10);
        dirty.samples[1].mean_energy = f32::NAN;
        dirty.samples[2].mean_energy = f32::INFINITY;
        dirty.samples[3].food = f32::NAN;
        let clean = run(2, &[1.0, 2.0], 20);

        let s = summarize(&[dirty.clone(), clean.clone()]);
        assert!(s.final_population.mean.is_finite());
        assert!(s.learning_delta.is_finite());
        assert!(s.action_entropy.is_finite());
        assert!(s.per_seed.iter().all(|r| r.final_mean_energy.is_finite()));

        let curve = learning_curve(&[dirty, clean], 8);
        assert_eq!(curve.len(), 8);
        assert!(curve.iter().all(|p| p.mean_energy.is_finite()));

        // JSON stays valid: non-finite prints as null.
        let mut broken = run(3, &[f32::NAN], 1);
        broken.samples[0].mean_energy = f32::NAN;
        assert!(broken.to_json().contains("null"));
        assert!(!broken.to_json().contains("NaN"));
    }

    #[test]
    fn learning_curve_and_seed_extremes_are_bounded() {
        let reports = vec![
            run(1, &[0.0, 0.0, 1.0, 1.0], 5),
            run(2, &[2.0, 2.0, 3.0, 3.0], 15),
            run(3, &[4.0, 4.0, 5.0, 5.0], 25),
        ];
        let curve = learning_curve(&reports, 2);
        assert_eq!(curve.len(), 2);
        approx(curve[0].progress, 0.25);
        approx(curve[1].progress, 0.75);
        overall_ordered(&curve);
        assert!(curve[1].mean_energy > curve[0].mean_energy);
        assert_eq!(curve.iter().map(|p| p.samples).sum::<usize>(), 12);

        assert_eq!(learning_curve(&reports, 0).len(), 1);
        assert_eq!(learning_curve(&reports, 10_000).len(), MAX_CURVE_BUCKETS);

        assert_eq!(best_run(&reports).map(|r| r.seed), Some(3));
        assert_eq!(worst_run(&reports).map(|r| r.seed), Some(1));

        // Ties resolve to the smaller seed deterministically.
        let ties = vec![run(9, &[1.0], 10), run(4, &[1.0], 10)];
        assert_eq!(best_seed(&ties), Some(4));
        assert_eq!(worst_seed(&ties), Some(4));
    }

    /// Asserts a curve never runs backwards (sanity for bucketed means).
    fn overall_ordered(curve: &[CurvePoint]) {
        for w in curve.windows(2) {
            assert!(w[0].progress < w[1].progress);
        }
    }

    #[test]
    fn csv_rejects_malformed_rows() {
        let err = RunReport::from_csv("x", 1, &format!("{CSV_HEADER}\n1,2\n")).unwrap_err();
        assert_eq!(err.line, 2);
        let err = RunReport::from_csv(
            "x",
            1,
            &format!("{CSV_HEADER}\n1,2,3,4,5,6,7,8,9,10,11,nope,0,0,0\n"),
        )
        .unwrap_err();
        assert!(err.to_string().contains("line 2"));
    }
}
