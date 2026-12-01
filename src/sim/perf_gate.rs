//! Repeatable release performance gate for the 10,000-citizen live path.
//!
//! The gate reuses the real `perf_10k` benchmark world (founders, warmup,
//! 300 frames at `time_scale = 1.0`) instead of measuring a synthetic kernel.
//! It is `#[ignore]` so the ordinary test suite stays fast; run it explicitly
//! through `scripts/perf_gate.ps1` or:
//!
//! ```powershell
//! cargo test --release --bin genesis_sim_gpu perf_gate_10k_release -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Thresholds are deliberately generous against the documented measurement of
//! ~13.5 ms/frame: 33 ms per frame (about 2.4x headroom) and 1 GiB of process
//! working set (about 4x the measured 244-253 MB). The gate is a regression
//! tripwire, not a 60 FPS guarantee.

use super::perf_10k::{run_perf_10k_seed, BENCH_FRAMES};
use super::perf_2500::{median, percentile};
use std::time::Instant;

/// Mean `Simulation::advance` wall time per frame, in milliseconds.
pub const MEAN_SIM_BUDGET_MS: f64 = 33.0;
/// Peak process working set, in MiB, when Windows reports it.
pub const MEMORY_BUDGET_MB: f64 = 1_024.0;
/// Seed 42 was the slowest of the three documented seeds, so it makes the
/// gate conservative without tripling its runtime.
pub const GATE_SEED: u64 = 42;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "release performance gate; run via scripts/perf_gate.ps1 with --release"]
    fn perf_gate_10k_release() {
        assert!(
            !cfg!(debug_assertions),
            "the performance gate must run with --release (scripts/perf_gate.ps1 does this)"
        );

        let started = Instant::now();
        let run = run_perf_10k_seed(GATE_SEED);
        let times = run.full_sim_times();
        assert_eq!(times.len(), BENCH_FRAMES);
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        let mid = median(&times);
        let p95 = percentile(&times, 0.95);
        let max = percentile(&times, 1.0);
        let elapsed = started.elapsed().as_secs_f64();

        println!(
            "perf_gate: seed={} frames={} total={} active={} dormant={} \
             mean={mean:.3}ms median={mid:.3}ms p95={p95:.3}ms max={max:.3}ms \
             memory_mb={} wall={elapsed:.1}s budgets(mean<={MEAN_SIM_BUDGET_MS:.0}ms, memory<={MEMORY_BUDGET_MB:.0}MB)",
            run.seed,
            times.len(),
            run.total_citizens,
            run.active_citizens,
            run.dormant_citizens,
            run.working_set_mb
                .map(|mb| format!("{mb:.1}"))
                .unwrap_or_else(|| "n/a".to_string()),
        );

        assert!(
            mean < MEAN_SIM_BUDGET_MS,
            "perf gate regression: mean sim step {mean:.3} ms exceeds \
             the {MEAN_SIM_BUDGET_MS:.0} ms budget (seed {GATE_SEED})"
        );
        if let Some(mb) = run.working_set_mb {
            assert!(
                mb < MEMORY_BUDGET_MB,
                "perf gate regression: peak working set {mb:.1} MB exceeds \
                 the {MEMORY_BUDGET_MB:.0} MB budget (seed {GATE_SEED})"
            );
        }
        // A census floor catches accidental no-op worlds without making the
        // gate sensitive to normal births/deaths during the 5 simulated days.
        assert!(
            run.total_citizens >= 10_000,
            "perf gate population unexpectedly small: {}",
            run.total_citizens
        );
    }
}
