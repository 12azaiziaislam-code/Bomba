//! Honest CPU-vs-GPU benchmark for the batched nearest-context kernel.
//!
//! Run with:
//!
//! ```text
//! cargo bench                                              # CPU only
//! cargo bench --features gpu                               # CPU vs GPU
//! cargo bench --features gpu -- --quick                    # one case
//! cargo bench --features gpu -- --require-gpu              # fail if no adapter
//! cargo bench --features gpu -- --output target/gpu.txt    # also write a report
//! ```
//!
//! The bench compiles the production `src/sim/gpu.rs` source through the shim
//! in `benches/sim/mod.rs`, so the measured kernels are exactly the ones the
//! simulation calls. Timings include everything the real caller pays for:
//! input packing, buffer creation/upload, dispatch, device wait, readback and
//! result decoding. Cold device creation is measured once and reported
//! separately because it happens at most once per process.
//!
//! Rules this benchmark follows:
//! * CPU is the reference. Every GPU result must match the CPU index exactly
//!   and the distance within `PARITY_TOLERANCE`.
//! * No adapter / feature not compiled / init failure is a clean skip (exit 0),
//!   unless `--require-gpu` is passed (then exit 2).
//! * A midpoint fallback to CPU during timing is treated as a failure, never
//!   silently reported as a speedup.
//! * Medians of `--repeat` runs are reported, plus the best run; the spread
//!   matters more than a single lucky sample.

#![allow(dead_code)]

#[path = "sim/mod.rs"]
mod sim;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use sim::gpu::{
    self, Accelerator, NearestMatch, MAX_GPU_ENTRIES, MAX_GPU_QUERIES, PARITY_TOLERANCE,
};
use sim::proto_language::CONTEXT_DIM;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::PathBuf;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct Case {
    name: &'static str,
    queries: usize,
    entries: usize,
}

struct Config {
    cases: Vec<Case>,
    repeat: usize,
    warmup: usize,
    require_gpu: bool,
    output: Option<PathBuf>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            cases: vec![
                Case {
                    name: "small",
                    queries: 512,
                    entries: 96,
                },
                Case {
                    name: "typical",
                    queries: 4_096,
                    entries: 96,
                },
                Case {
                    name: "wide-lexicon",
                    queries: 4_096,
                    entries: 1_024,
                },
                Case {
                    name: "max-entries",
                    queries: 4_096,
                    entries: MAX_GPU_ENTRIES,
                },
                Case {
                    name: "max-queries",
                    queries: MAX_GPU_QUERIES,
                    entries: 96,
                },
            ],
            repeat: 7,
            warmup: 2,
            require_gpu: false,
            output: None,
        }
    }
}

const HELP: &str = "\
gpu_nearest: CPU vs GPU nearest-context benchmark

Options:
  --queries N     run a single custom case with N query contexts (default 4096)
  --entries M     lexicon size for the custom case (default 96)
  --repeat N      timed samples per case (default 7)
  --warmup N      untimed warmup calls per case (default 2)
  --quick         run only the 'typical' (4096 x 96) case
  --require-gpu   exit with code 2 when no usable GPU is present
  --output PATH   also write the full report to PATH
  -h, --help      print this help
";

fn take_value(
    args: &[String],
    i: &mut usize,
    inline: Option<&str>,
    flag: &str,
) -> Result<String, String> {
    if let Some(v) = inline {
        return Ok(v.to_string());
    }
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_usize(raw: &str, flag: &str) -> Result<usize, String> {
    raw.parse::<usize>()
        .map_err(|_| format!("{flag}: expected a positive integer, got {raw:?}"))
}

fn parse_args() -> Result<Option<Config>, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cfg = Config::default();
    let mut custom_queries: Option<usize> = None;
    let mut custom_entries: Option<usize> = None;
    let mut quick = false;

    let mut i = 0;
    while i < args.len() {
        let raw = &args[i];
        let (flag, inline) = match raw.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (raw.as_str(), None),
        };
        match flag {
            "-h" | "--help" => return Ok(None),
            "--quick" => quick = true,
            "--require-gpu" => cfg.require_gpu = true,
            "--repeat" => {
                cfg.repeat = parse_usize(&take_value(&args, &mut i, inline, flag)?, flag)?;
            }
            "--warmup" => {
                cfg.warmup = parse_usize(&take_value(&args, &mut i, inline, flag)?, flag)?;
            }
            "--queries" => {
                custom_queries =
                    Some(parse_usize(&take_value(&args, &mut i, inline, flag)?, flag)?);
            }
            "--entries" => {
                custom_entries =
                    Some(parse_usize(&take_value(&args, &mut i, inline, flag)?, flag)?);
            }
            "--output" => {
                cfg.output = Some(PathBuf::from(take_value(&args, &mut i, inline, flag)?));
            }
            other => return Err(format!("unknown option {other:?} (try --help)")),
        }
        i += 1;
    }

    if cfg.repeat == 0 {
        return Err("--repeat must be at least 1".into());
    }
    if quick {
        cfg.cases.retain(|c| c.name == "typical");
    }
    if custom_queries.is_some() || custom_entries.is_some() {
        cfg.cases = vec![Case {
            name: "custom",
            queries: custom_queries.unwrap_or(4_096),
            entries: custom_entries.unwrap_or(96),
        }];
    }
    for case in &cfg.cases {
        if case.queries == 0 || case.entries == 0 {
            return Err(format!(
                "case {:?} must have non-zero queries and entries",
                case.name
            ));
        }
    }
    Ok(Some(cfg))
}

// ---------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------

/// Writes every line to stdout and, when `--output` is set, to a file as well.
struct Report {
    file: Option<(PathBuf, String)>,
}

impl Report {
    fn new(path: Option<PathBuf>) -> Self {
        Self {
            file: path.map(|p| (p, String::new())),
        }
    }

    fn line(&mut self, text: impl AsRef<str>) {
        let text = text.as_ref();
        println!("{text}");
        if let Some((_, buf)) = &mut self.file {
            buf.push_str(text);
            buf.push('\n');
        }
    }

    fn blank(&mut self) {
        self.line("");
    }

    fn save(&self) -> std::io::Result<()> {
        if let Some((path, buf)) = &self.file {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            std::fs::File::create(path)?.write_all(buf.as_bytes())?;
            println!("[gpu-bench] report written to {}", path.display());
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Measurement helpers
// ---------------------------------------------------------------------------

struct Timing {
    median: Duration,
    best: Duration,
}

/// Warm up, then take `repeat` timed samples. Results are black-boxed so the
/// optimizer cannot delete the work under test.
fn measure<F, T>(warmup: usize, repeat: usize, mut f: F) -> Timing
where
    F: FnMut() -> T,
{
    for _ in 0..warmup {
        std::hint::black_box(f());
    }
    let mut samples = Vec::with_capacity(repeat);
    for _ in 0..repeat {
        let start = Instant::now();
        let result = f();
        let elapsed = start.elapsed();
        std::hint::black_box(result);
        samples.push(elapsed);
    }
    samples.sort_unstable();
    Timing {
        median: samples[samples.len() / 2],
        best: samples[0],
    }
}

fn millis(d: Duration) -> f64 {
    d.as_secs_f64() * 1_000.0
}

/// Distance evaluations per second, in millions. One evaluation is one
/// (query context, lexicon entry) pair over all `CONTEXT_DIM` axes.
fn mpairs_per_sec(pairs: u128, d: Duration) -> f64 {
    let secs = d.as_secs_f64();
    if secs <= 0.0 {
        return f64::INFINITY;
    }
    pairs as f64 / secs / 1e6
}

/// Compare one GPU result set against the CPU reference.
/// Returns the worst absolute distance delta on success.
fn parity(gpu_out: &[NearestMatch], cpu_out: &[NearestMatch]) -> Result<f64, String> {
    if gpu_out.len() != cpu_out.len() {
        return Err(format!(
            "length mismatch: gpu={} cpu={}",
            gpu_out.len(),
            cpu_out.len()
        ));
    }
    let mut worst = 0.0f64;
    for (i, (g, c)) in gpu_out.iter().zip(cpu_out.iter()).enumerate() {
        if g.index != c.index {
            return Err(format!(
                "query {i}: winning index differs (gpu={} cpu={})",
                g.index, c.index
            ));
        }
        if !g.distance.is_finite() || !c.distance.is_finite() {
            return Err(format!(
                "query {i}: non-finite distance (gpu={} cpu={})",
                g.distance, c.distance
            ));
        }
        let delta = (g.distance as f64 - c.distance as f64).abs();
        worst = worst.max(delta);
        if delta > PARITY_TOLERANCE as f64 {
            return Err(format!(
                "query {i}: distance delta {delta:.3e} exceeds tolerance {PARITY_TOLERANCE:.1e} (gpu={} cpu={})",
                g.distance, c.distance
            ));
        }
    }
    Ok(worst)
}

fn random_contexts(rng: &mut StdRng, n: usize) -> Vec<[i16; CONTEXT_DIM]> {
    (0..n)
        .map(|_| {
            let mut v = [0i16; CONTEXT_DIM];
            for x in v.iter_mut() {
                *x = rng.gen_range(-1000..=1000);
            }
            v
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    let cfg = match parse_args() {
        Ok(Some(cfg)) => cfg,
        Ok(None) => {
            print!("{HELP}");
            return;
        }
        Err(err) => {
            eprintln!("[gpu-bench] {err}");
            std::process::exit(64);
        }
    };

    let mut report = Report::new(cfg.output.clone());
    let gpu_feature = cfg!(feature = "gpu");

    report.line("gpu_nearest: CPU vs GPU nearest-context benchmark");
    report.line(format!(
        "build: gpu feature compiled={gpu_feature}, os={}, arch={}, cpus={}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
    ));
    report.line(format!(
        "sizes: repeat={} warmup={} context_dim={} gpu_bounds={}x{}",
        cfg.repeat, cfg.warmup, CONTEXT_DIM, MAX_GPU_QUERIES, MAX_GPU_ENTRIES
    ));
    report.blank();

    // CPU work is never optional; the GPU is.
    let mut rng = StdRng::seed_from_u64(0x5EED_2D17);
    let mut acc = Accelerator::new();
    let init_start = Instant::now();
    let info = acc.enable();
    let cold_init = init_start.elapsed();
    let gpu_usable = info.available && acc.is_initialized();

    if gpu_usable {
        report.line(format!(
            "gpu: adapter={:?} backend={:?} device_type={:?}",
            info.adapter, info.backend, info.device_type
        ));
        report.line(format!(
            "gpu: cold device creation {:.1} ms (once per process, excluded from timings)",
            millis(cold_init)
        ));
    } else {
        report.line(format!(
            "gpu: unavailable ({})",
            info.reason.as_deref().unwrap_or("no adapter")
        ));
        report.line("gpu: CPU-only run; GPU columns will show 'skip'");
    }
    report.blank();
    report.line(
        "case              queries  entries        pairs    cpu ms  cpu Mpairs/s    gpu ms  gpu Mpairs/s  speedup  worst_delta",
    );
    report.line(
        "--------------------------------------------------------------------------------------------------------------------------------",
    );

    let mut parity_failures = 0usize;
    let mut gpu_fallbacks = 0usize;

    for case in &cfg.cases {
        let queries = random_contexts(&mut rng, case.queries);
        let entries = random_contexts(&mut rng, case.entries);
        let pairs = (case.queries as u128) * (case.entries as u128);

        let cpu_reference = gpu::nearest_matches_cpu(&queries, &entries);
        let cpu = measure(cfg.warmup, cfg.repeat, || {
            gpu::nearest_matches_cpu(&queries, &entries)
        });
        let cpu_ms = millis(cpu.median);

        if !gpu::batch_fits_gpu(case.queries, case.entries) {
            report.line(format!(
                "{:<16} {:>7} {:>8} {:>12} {:>8.3} {:>13.1} {:>9} {:>13} {:>8} {:>12}",
                case.name,
                case.queries,
                case.entries,
                format!("{pairs}"),
                cpu_ms,
                mpairs_per_sec(pairs, cpu.median),
                "oversize",
                "-",
                "1.00x",
                "-"
            ));
            continue;
        }

        if !gpu_usable {
            report.line(format!(
                "{:<16} {:>7} {:>8} {:>12} {:>8.3} {:>13.1} {:>9} {:>13} {:>8} {:>12}",
                case.name,
                case.queries,
                case.entries,
                format!("{pairs}"),
                cpu_ms,
                mpairs_per_sec(pairs, cpu.median),
                "skip",
                "-",
                "n/a",
                "-"
            ));
            continue;
        }

        // One untimed call produces the parity sample and catches silent
        // fallback before we start trusting the timer.
        acc.last_fallback_reason = None;
        let gpu_sample = acc.nearest_matches(&queries, &entries);
        let fell_back = acc.last_fallback_reason.clone();
        if let Some(reason) = fell_back {
            gpu_fallbacks += 1;
            report.line(format!(
                "{:<16} {:>7} {:>8} {:>12} {:>8.3} {:>13.1} {:>9} {:>13} {:>8} {:>12}",
                case.name,
                case.queries,
                case.entries,
                format!("{pairs}"),
                cpu_ms,
                mpairs_per_sec(pairs, cpu.median),
                "fallback",
                "-",
                "n/a",
                "-"
            ));
            report.line(format!("  ! GPU fell back to CPU: {reason}"));
            continue;
        }

        let (worst_delta, parity_ok) = match parity(&gpu_sample, &cpu_reference) {
            Ok(worst) => (worst, true),
            Err(err) => {
                parity_failures += 1;
                report.line(format!("  ! parity failure on case {}: {err}", case.name));
                (f64::NAN, false)
            }
        };

        acc.last_fallback_reason = None;
        let gpu = measure(cfg.warmup, cfg.repeat, || {
            acc.nearest_matches(&queries, &entries)
        });
        let late_fallback = acc.last_fallback_reason.clone();
        if let Some(reason) = late_fallback {
            gpu_fallbacks += 1;
            report.line(format!(
                "{:<16} {:>7} {:>8} {:>12} {:>8.3} {:>13.1} {:>9} {:>13} {:>8} {:>12}",
                case.name,
                case.queries,
                case.entries,
                format!("{pairs}"),
                cpu_ms,
                mpairs_per_sec(pairs, cpu.median),
                "fallback",
                "-",
                "n/a",
                "-"
            ));
            report.line(format!("  ! GPU fell back to CPU during timing: {reason}"));
            continue;
        }

        let gpu_ms = millis(gpu.median);
        let speedup = if gpu_ms > 0.0 {
            cpu_ms / gpu_ms
        } else {
            f64::INFINITY
        };
        let mut speedup_text = format!("{speedup:.2}x");
        if speedup < 1.0 {
            let _ = write!(speedup_text, " (GPU slower)");
        }
        if !parity_ok {
            speedup_text.push_str(" PARITY-FAIL");
        }
        let delta_text = if parity_ok {
            format!("{worst_delta:.2e}")
        } else {
            "FAIL".to_string()
        };

        report.line(format!(
            "{:<16} {:>7} {:>8} {:>12} {:>8.3} {:>13.1} {:>9.3} {:>13.1} {:>8} {:>12}",
            case.name,
            case.queries,
            case.entries,
            format!("{pairs}"),
            cpu_ms,
            mpairs_per_sec(pairs, cpu.median),
            gpu_ms,
            mpairs_per_sec(pairs, gpu.median),
            speedup_text,
            delta_text
        ));
        report.line(format!(
            "  best-of-{}: cpu {:.3} ms, gpu {:.3} ms",
            cfg.repeat,
            millis(cpu.best),
            millis(gpu.best)
        ));
    }

    report.blank();
    if !gpu_usable {
        report.line(format!(
            "[gpu-bench] result=SKIPPED (CPU timings only; {})",
            info.reason.as_deref().unwrap_or("no GPU adapter")
        ));
        if cfg.require_gpu {
            report.line("[gpu-bench] --require-gpu was set, so this is an error");
            let _ = report.save();
            std::process::exit(2);
        }
    } else if parity_failures == 0 && gpu_fallbacks == 0 {
        report.line("[gpu-bench] result=PASS (GPU matched CPU within tolerance on every case)");
    } else {
        report.line(format!(
            "[gpu-bench] result=FAIL (parity_failures={parity_failures} gpu_fallbacks={gpu_fallbacks})"
        ));
    }

    // Keep the one-line summary easy to grep in CI logs.
    report.line(format!(
        "[gpu-bench] summary gpu_feature={gpu_feature} gpu_usable={gpu_usable} cases={} parity_failures={parity_failures} fallbacks={gpu_fallbacks}",
        cfg.cases.len()
    ));

    if let Err(err) = report.save() {
        eprintln!("[gpu-bench] could not write report: {err}");
        std::process::exit(1);
    }
    if parity_failures > 0 || gpu_fallbacks > 0 {
        std::process::exit(1);
    }
}
