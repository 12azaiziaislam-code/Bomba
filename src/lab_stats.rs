//! Statistical rigour for headless lab experiments.
//!
//! Lab runs are noisy: a single seed can make one configuration look better
//! than another by chance. This module adds uncertainty estimates on top of
//! [`crate::lab_metrics`]:
//!
//! * [`bootstrap_ci`] - deterministic percentile bootstrap CI of a mean;
//! * [`effect_size`] - Cohen's *d* with pooled standard deviation;
//! * [`paired_compare`] - seed-matched A/B comparison with delta, CI, effect
//!   size and a significance flag;
//! * [`extinction_risk`] - extinction rate with a bootstrap CI and a per-seed
//!   table.
//!
//! Everything is bounded and NaN-safe: non-finite readings are ignored, empty
//! inputs collapse to zeros, and the resample count is clamped. The bootstrap
//! uses a small SplitMix64 generator, so no external dependency is needed and
//! the same `(values, resamples, seed)` always produces the same interval.

use std::cmp::Ordering;

use crate::lab_metrics::{Metric, RunReport, Summary};

/// Seed used by the convenient wrappers ([`paired_compare`],
/// [`extinction_risk`]). Fixed so reports are reproducible by default.
pub const DEFAULT_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
/// Default number of bootstrap resamples.
pub const DEFAULT_RESAMPLES: usize = 2_000;
/// Upper bound on bootstrap resamples, keeping a call cheap even if a caller
/// passes a huge number.
pub const MAX_RESAMPLES: usize = 10_000;
/// Two-sided confidence level used by every interval in this module.
pub const CONFIDENCE: f64 = 0.95;
/// Magnitudes below this count as zero variance / zero difference.
const EPS: f64 = 1e-12;

/// Result of comparing variant B against variant A on one metric.
///
/// `delta` and `effect` follow the metric's own direction: a positive value
/// means B measured higher than A. For [`Metric::ExtinctionRate`] a positive
/// delta is therefore a regression, because lower is better.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Comparison {
    /// Stable metric label, matching [`Metric::label`].
    pub metric: &'static str,
    /// Number of seed-matched pairs used (or the smaller group size when the
    /// runs share no seeds).
    pub n: usize,
    /// Mean metric value of variant A.
    pub a_mean: f32,
    /// Mean metric value of variant B.
    pub b_mean: f32,
    /// `b_mean - a_mean`.
    pub delta: f32,
    /// 95% bootstrap confidence interval of `delta` (`lo`, `hi`).
    pub ci: (f32, f32),
    /// Cohen's *d* for B relative to A (positive = B larger).
    pub effect: f32,
    /// True when the CI excludes zero and at least two pairs were available.
    pub significant: bool,
}

/// Per-seed extinction outcome, used by [`ExtinctionRisk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeedRisk {
    pub seed: u64,
    pub extinct: bool,
    pub final_population: u32,
}

/// Extinction rate with uncertainty and a deterministic per-seed table.
#[derive(Clone, Debug, PartialEq)]
pub struct ExtinctionRisk {
    /// Number of non-empty runs considered. Empty runs have unknown outcome
    /// and are excluded, matching [`crate::lab_metrics::Summary`].
    pub runs: usize,
    /// Number of those runs that ended extinct.
    pub extinct: usize,
    /// Point estimate, in `0..=1`.
    pub rate: f32,
    /// 95% bootstrap CI of `rate`.
    pub ci: (f32, f32),
    /// One row per non-empty run, sorted by seed.
    pub per_seed: Vec<SeedRisk>,
}

impl ExtinctionRisk {
    /// True when the CI's lower bound is above zero, i.e. extinction is
    /// unlikely to be a pure artefact of sampling noise.
    pub fn significant(&self) -> bool {
        self.ci.0 > 0.0
    }
}

/// Deterministic percentile bootstrap of the mean.
///
/// Returns `(mean, lo, hi)` with a 95% interval. Non-finite values are
/// ignored. An empty input yields `(0, 0, 0)`; a single finite value yields
/// `(v, v, v)`. `resamples` is clamped to `1..=MAX_RESAMPLES`.
pub fn bootstrap_ci(values: &[f32], resamples: usize, seed: u64) -> (f32, f32, f32) {
    let values = finite_values(values);
    if values.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mean = mean_f64(&values);
    if values.len() == 1 {
        let v = mean as f32;
        return (v, v, v);
    }
    let resamples = clamp_resamples(resamples);
    let mut rng = SplitMix64::new(seed);
    let n = values.len();
    let mut means = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        let mut sum = 0.0f64;
        for _ in 0..n {
            sum += values[rng.below(n)];
        }
        means.push(sum / n as f64);
    }
    means.sort_by(|a, b| a.total_cmp(b));
    (mean as f32, percentile(&means, lo_quantile()) as f32, percentile(&means, hi_quantile()) as f32)
}

/// Cohen's *d* using the pooled sample standard deviation.
///
/// `d = (mean_b - mean_a) / pooled_sd`. Positive means B is larger. Inputs
/// with fewer than two finite values on either side, or with zero pooled
/// variance, return `0.0` instead of `NaN`/`inf`.
pub fn effect_size(a: &[f32], b: &[f32]) -> f32 {
    let a = finite_values(a);
    let b = finite_values(b);
    if a.len() < 2 || b.len() < 2 {
        return 0.0;
    }
    let (mean_a, var_a) = mean_and_sample_var(&a);
    let (mean_b, var_b) = mean_and_sample_var(&b);
    let df = (a.len() + b.len() - 2) as f64;
    let pooled_var = ((a.len() - 1) as f64 * var_a + (b.len() - 1) as f64 * var_b) / df;
    let pooled_sd = pooled_var.max(0.0).sqrt();
    if !pooled_sd.is_finite() || pooled_sd <= EPS {
        return 0.0;
    }
    finite_f32(((mean_b - mean_a) / pooled_sd) as f32)
}

/// Compares `b` against `a` on `metric`, matching runs by seed when possible.
///
/// Runs are paired by seed; with fewer than two common seeds the two groups
/// are compared independently. The CI bootstraps the mean difference (paired
/// differences when matched, two independent groups otherwise) using
/// [`DEFAULT_SEED`], so repeated calls are identical.
pub fn paired_compare(a: &[RunReport], b: &[RunReport], metric: Metric) -> Comparison {
    paired_compare_seeded(a, b, metric, DEFAULT_RESAMPLES, DEFAULT_SEED)
}

/// Seeded form of [`paired_compare`], for callers that want their own
/// reproducibility stream.
pub fn paired_compare_seeded(
    a: &[RunReport],
    b: &[RunReport],
    metric: Metric,
    resamples: usize,
    seed: u64,
) -> Comparison {
    let a_rows = seed_values(a, metric);
    let b_rows = seed_values(b, metric);
    let pairs = match_by_seed(&a_rows, &b_rows);

    let empty = Comparison {
        metric: metric.label(),
        n: 0,
        a_mean: 0.0,
        b_mean: 0.0,
        delta: 0.0,
        ci: (0.0, 0.0),
        effect: 0.0,
        significant: false,
    };
    if a_rows.is_empty() || b_rows.is_empty() {
        return empty;
    }

    if pairs.len() >= 2 {
        let a_vals: Vec<f32> = pairs.iter().map(|(av, _)| *av).collect();
        let b_vals: Vec<f32> = pairs.iter().map(|(_, bv)| *bv).collect();
        let diffs: Vec<f32> = pairs.iter().map(|(av, bv)| bv - av).collect();
        let (delta, lo, hi) = bootstrap_ci(&diffs, resamples, seed);
        return Comparison {
            metric: metric.label(),
            n: pairs.len(),
            a_mean: mean_f32(&a_vals),
            b_mean: mean_f32(&b_vals),
            delta,
            ci: (lo, hi),
            effect: effect_size(&a_vals, &b_vals),
            significant: ci_excludes_zero(lo, hi) && pairs.len() >= 2,
        };
    }

    // No usable seed overlap: compare the groups independently.
    let a_vals: Vec<f32> = a_rows.iter().map(|(_, v)| *v).collect();
    let b_vals: Vec<f32> = b_rows.iter().map(|(_, v)| *v).collect();
    let (delta, ci) = bootstrap_delta(&a_vals, &b_vals, resamples, seed);
    Comparison {
        metric: metric.label(),
        n: a_vals.len().min(b_vals.len()),
        a_mean: mean_f32(&a_vals),
        b_mean: mean_f32(&b_vals),
        delta,
        ci,
        effect: effect_size(&a_vals, &b_vals),
        significant: a_vals.len() >= 2
            && b_vals.len() >= 2
            && ci_excludes_zero(ci.0, ci.1),
    }
}

/// Extinction rate across non-empty runs with a deterministic 95% CI.
pub fn extinction_risk(reports: &[RunReport]) -> ExtinctionRisk {
    extinction_risk_seeded(reports, DEFAULT_RESAMPLES, DEFAULT_SEED)
}

/// Seeded form of [`extinction_risk`].
pub fn extinction_risk_seeded(
    reports: &[RunReport],
    resamples: usize,
    seed: u64,
) -> ExtinctionRisk {
    let mut per_seed: Vec<SeedRisk> = reports
        .iter()
        .filter(|r| !r.samples.is_empty())
        .map(|r| SeedRisk {
            seed: r.seed,
            extinct: r.is_extinct(),
            final_population: r.final_population(),
        })
        .collect();
    per_seed.sort_by(|a, b| a.seed.cmp(&b.seed).then_with(|| a.final_population.cmp(&b.final_population)));
    // Keep one row per seed so the table stays deterministic with duplicates.
    per_seed.dedup_by_key(|row| row.seed);

    let indicators: Vec<f32> = per_seed
        .iter()
        .map(|row| if row.extinct { 1.0 } else { 0.0 })
        .collect();
    let extinct = per_seed.iter().filter(|row| row.extinct).count();
    let (rate, lo, hi) = bootstrap_ci(&indicators, resamples, seed);
    ExtinctionRisk {
        runs: per_seed.len(),
        extinct,
        rate,
        ci: (lo, hi),
        per_seed,
    }
}

/// Bootstrap CI of the mean final population recorded in a [`Summary`].
///
/// Uses the per-seed table, so it reflects seed-to-seed variability rather
/// than the pooled samples.
pub fn population_ci(summary: &Summary, resamples: usize, seed: u64) -> (f32, f32, f32) {
    let values: Vec<f32> = summary
        .per_seed
        .iter()
        .map(|row| row.final_population as f32)
        .collect();
    bootstrap_ci(&values, resamples, seed)
}

/// Per-run values for `metric`, sorted by seed and deduplicated.
fn seed_values(reports: &[RunReport], metric: Metric) -> Vec<(u64, f32)> {
    let mut rows: Vec<(u64, f32)> = reports
        .iter()
        .map(|run| (run.seed, finite_f32(metric_value(run, metric))))
        .collect();
    rows.sort_by_key(|(seed, _)| *seed);
    rows.dedup_by_key(|(seed, _)| *seed);
    rows
}

/// Value of `metric` for a single run.
fn metric_value(run: &RunReport, metric: Metric) -> f32 {
    match metric {
        Metric::FinalPopulation => run.final_population() as f32,
        Metric::MeanEnergy => run.final_mean_energy(),
        Metric::LearningDelta => run.learning_delta(),
        Metric::ExtinctionRate => {
            if run.samples.is_empty() {
                0.0
            } else if run.is_extinct() {
                1.0
            } else {
                0.0
            }
        }
    }
}

/// Inner-joins two seed-sorted tables on seed.
fn match_by_seed(a: &[(u64, f32)], b: &[(u64, f32)]) -> Vec<(f32, f32)> {
    let mut pairs = Vec::with_capacity(a.len().min(b.len()));
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                pairs.push((a[i].1, b[j].1));
                i += 1;
                j += 1;
            }
        }
    }
    pairs
}

/// Bootstrap CI for `mean(b) - mean(a)` with independent groups.
fn bootstrap_delta(a: &[f32], b: &[f32], resamples: usize, seed: u64) -> (f32, (f32, f32)) {
    let a = finite_values(a);
    let b = finite_values(b);
    if a.is_empty() || b.is_empty() {
        return (0.0, (0.0, 0.0));
    }
    let delta = mean_f64(&b) - mean_f64(&a);
    if a.len() == 1 && b.len() == 1 {
        return (delta as f32, (delta as f32, delta as f32));
    }
    let resamples = clamp_resamples(resamples);
    let mut rng = SplitMix64::new(seed);
    let mut deltas = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        let ma = resample_mean(&a, &mut rng);
        let mb = resample_mean(&b, &mut rng);
        deltas.push(mb - ma);
    }
    deltas.sort_by(|x, y| x.total_cmp(y));
    (
        delta as f32,
        (
            percentile(&deltas, lo_quantile()) as f32,
            percentile(&deltas, hi_quantile()) as f32,
        ),
    )
}

fn resample_mean(values: &[f64], rng: &mut SplitMix64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for _ in 0..values.len() {
        sum += values[rng.below(values.len())];
    }
    sum / values.len() as f64
}

fn finite_values(values: &[f32]) -> Vec<f64> {
    values
        .iter()
        .filter(|v| v.is_finite())
        .map(|&v| f64::from(v))
        .collect()
}

fn mean_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

fn mean_f32(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let sum: f64 = values.iter().filter(|v| v.is_finite()).map(|&v| f64::from(v)).sum();
    let n = values.iter().filter(|v| v.is_finite()).count();
    if n == 0 {
        0.0
    } else {
        (sum / n as f64) as f32
    }
}

fn mean_and_sample_var(values: &[f64]) -> (f64, f64) {
    let n = values.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let mean = mean_f64(values);
    if n < 2 {
        return (mean, 0.0);
    }
    let sum_sq: f64 = values.iter().map(|v| (v - mean) * (v - mean)).sum();
    (mean, (sum_sq / (n - 1) as f64).max(0.0))
}

fn finite_f32(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

fn clamp_resamples(resamples: usize) -> usize {
    resamples.clamp(1, MAX_RESAMPLES)
}

fn lo_quantile() -> f64 {
    (1.0 - CONFIDENCE) / 2.0
}

fn hi_quantile() -> f64 {
    1.0 - lo_quantile()
}

/// Linear-interpolated percentile over a sorted slice.
fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - lo as f64;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

fn ci_excludes_zero(lo: f32, hi: f32) -> bool {
    (lo > 0.0 && hi > 0.0) || (lo < 0.0 && hi < 0.0)
}

/// Tiny deterministic PRNG (SplitMix64). Only used for resampling.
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

    /// Uniform index in `0..n` (`n` must be non-zero).
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lab_metrics::Sample;

    fn sample(tick: u32, population: u32, energy: f32) -> Sample {
        Sample {
            tick,
            population,
            mean_energy: energy,
            food: 10.0,
            births: 1,
            deaths: 0,
            mean_age: 5.0,
            action_histogram: [1, 1, 1, 1, 1],
            mean_weight_norm: 1.0,
            diversity: 0.5,
            extinct: population == 0,
        }
    }

    fn run(seed: u64, population: u32) -> RunReport {
        RunReport::new(
            "cfg",
            seed,
            vec![sample(0, population, 1.0), sample(10, population, 1.0)],
        )
    }

    fn extinct_run(seed: u64) -> RunReport {
        RunReport::new(
            "cfg",
            seed,
            vec![
                sample(0, 4, 1.0),
                Sample {
                    extinct: true,
                    ..sample(10, 0, 0.0)
                },
            ],
        )
    }

    fn approx(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-5, "expected {b}, got {a}");
    }

    #[test]
    fn bootstrap_ci_contains_mean_for_known_distribution() {
        let values: Vec<f32> = (1..=100).map(|v| v as f32).collect();
        let (mean, lo, hi) = bootstrap_ci(&values, 2_000, 123);
        approx(mean, 50.5);
        assert!(lo <= mean && mean <= hi, "mean {mean} outside [{lo}, {hi}]");
        assert!(lo >= 1.0 && hi <= 100.0);
        assert!(lo < hi);
    }

    #[test]
    fn bootstrap_is_deterministic_for_a_seed() {
        let values: Vec<f32> = (0..64).map(|v| (v as f32).sin()).collect();
        let first = bootstrap_ci(&values, 500, 7);
        let second = bootstrap_ci(&values, 500, 7);
        assert_eq!(first, second);

        let a = vec![run(1, 10), run(2, 11), run(3, 9)];
        let b = vec![run(1, 20), run(2, 21), run(3, 19)];
        assert_eq!(
            paired_compare(&a, &b, Metric::FinalPopulation),
            paired_compare(&a, &b, Metric::FinalPopulation)
        );
        assert_eq!(
            extinction_risk(&[extinct_run(1), run(2, 5)]),
            extinction_risk(&[extinct_run(1), run(2, 5)])
        );
    }

    #[test]
    fn zero_variance_and_empty_inputs_are_safe() {
        approx(effect_size(&[2.0, 2.0, 2.0], &[2.0, 2.0, 2.0]), 0.0);
        approx(effect_size(&[1.0, 1.0], &[3.0, 3.0]), 0.0);
        assert!(effect_size(&[1.0], &[2.0, 3.0]).is_finite());
        assert_eq!(bootstrap_ci(&[5.0, 5.0, 5.0], 100, 1), (5.0, 5.0, 5.0));
        assert_eq!(bootstrap_ci(&[], 100, 1), (0.0, 0.0, 0.0));

        let flat = paired_compare(
            &[run(1, 10), run(2, 10)],
            &[run(1, 10), run(2, 10)],
            Metric::FinalPopulation,
        );
        approx(flat.delta, 0.0);
        assert_eq!(flat.ci, (0.0, 0.0));
        assert!(!flat.significant);

        let empty = paired_compare(&[], &[], Metric::FinalPopulation);
        assert_eq!(empty.n, 0);
        approx(empty.delta, 0.0);
        assert_eq!(empty.ci, (0.0, 0.0));
        approx(empty.effect, 0.0);
        assert!(!empty.significant);

        let no_runs = extinction_risk(&[]);
        assert_eq!(no_runs.runs, 0);
        assert_eq!(no_runs.extinct, 0);
        approx(no_runs.rate, 0.0);
        assert_eq!(no_runs.ci, (0.0, 0.0));
        assert!(no_runs.per_seed.is_empty());
    }

    #[test]
    fn effect_size_sign_and_magnitude() {
        // Means 2 and 3, pooled sample SD 1 -> d = +1.
        let a = [1.0f32, 2.0, 3.0];
        let b = [2.0f32, 3.0, 4.0];
        approx(effect_size(&a, &b), 1.0);
        approx(effect_size(&b, &a), -1.0);
        assert!(effect_size(&a, &b) > 0.0);
        assert!(effect_size(&b, &a) < 0.0);

        // Non-finite entries are ignored rather than poisoning the result.
        // Means 3 and 4, pooled sample SD 2 -> d = 0.5.
        let dirty_a = [1.0f32, f32::NAN, 3.0, 5.0];
        let dirty_b = [2.0f32, 4.0, 6.0, f32::INFINITY];
        approx(effect_size(&dirty_a, &dirty_b), 0.5);
    }

    #[test]
    fn paired_comparison_reports_direction() {
        // Vary the population so the pooled standard deviation is non-zero.
        let a_pops = [9u32, 10, 11, 10, 9];
        let b_pops = [19u32, 20, 21, 20, 19];
        let a: Vec<RunReport> = (1..=5)
            .zip(a_pops)
            .map(|(seed, pop)| run(seed, pop))
            .collect();
        let b: Vec<RunReport> = (1..=5)
            .zip(b_pops)
            .map(|(seed, pop)| run(seed, pop))
            .collect();

        let cmp = paired_compare(&a, &b, Metric::FinalPopulation);
        assert_eq!(cmp.metric, "final_population");
        assert_eq!(cmp.n, 5);
        approx(cmp.a_mean, 9.8);
        approx(cmp.b_mean, 19.8);
        approx(cmp.delta, 10.0);
        assert!(cmp.ci.0 > 0.0, "CI should exclude zero: {:?}", cmp.ci);
        assert!(cmp.effect > 0.0);
        assert!(cmp.significant);

        let reverse = paired_compare(&b, &a, Metric::FinalPopulation);
        approx(reverse.delta, -10.0);
        assert!(reverse.ci.1 < 0.0);
        assert!(reverse.effect < 0.0);
        assert!(reverse.significant);

        // Different seeds on each side fall back to an independent comparison.
        let x: Vec<RunReport> = (10..=14).map(|seed| run(seed, 10)).collect();
        let y: Vec<RunReport> = (20..=24).map(|seed| run(seed, 20)).collect();
        let independent = paired_compare(&x, &y, Metric::FinalPopulation);
        approx(independent.delta, 10.0);
        assert!(independent.ci.0 > 0.0);
        assert!(independent.significant);
    }

    #[test]
    fn extinction_risk_has_ci_and_per_seed_table() {
        let reports = vec![
            extinct_run(3),
            run(1, 5),
            extinct_run(2),
            RunReport::new("empty", 9, Vec::new()),
        ];
        let risk = extinction_risk_seeded(&reports, 2_000, 42);
        assert_eq!(risk.runs, 3, "empty runs are unknown, not extinct");
        assert_eq!(risk.extinct, 2);
        approx(risk.rate, 2.0 / 3.0);
        assert!(risk.ci.0 <= risk.rate && risk.rate <= risk.ci.1);
        assert_eq!(
            risk.per_seed.iter().map(|r| r.seed).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert!(risk.per_seed.iter().any(|r| r.extinct));

        let all_dead = extinction_risk(&[extinct_run(1), extinct_run(2)]);
        approx(all_dead.rate, 1.0);
        assert_eq!(all_dead.ci, (1.0, 1.0));
        assert!(all_dead.significant());
    }

    #[test]
    fn summary_population_ci_matches_seed_means() {
        let summary = crate::lab_metrics::summarize(&[run(1, 10), run(2, 20), run(3, 30)]);
        let (mean, lo, hi) = population_ci(&summary, 1_000, 9);
        approx(mean, 20.0);
        assert!(lo <= mean && mean <= hi);
    }
}
