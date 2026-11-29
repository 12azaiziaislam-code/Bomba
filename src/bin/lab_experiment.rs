//! Headless entry point for reproducible lab experiments.

#![allow(dead_code)]

//! ```text
//! cargo run --release --bin lab_experiment -- --config tiny
//! cargo run --release --bin lab_experiment -- baseline
//! ```
//!
//! Runs the named preset from `lab_experiments::PRESETS`, writes
//! `lab_out/<name>/...` under the current directory and prints that path.

#[path = "../lab_experiments.rs"]
mod lab_experiments;
#[path = "../lab_metrics.rs"]
mod lab_metrics;
#[path = "../lab_runner.rs"]
mod lab_runner;

fn main() {
    let name = lab_experiments::config_name_from_args(std::env::args().skip(1))
        .unwrap_or_else(|| "tiny".to_string());

    match lab_experiments::run_named(&name) {
        Ok(report) => {
            println!(
                "experiment '{}': {} runs -> {}",
                report.name,
                report.runs.len(),
                report.output
            );
            println!("summary: {}", report.summary_path);
            println!("report:  {}", report.report_path);
            println!("ranking: {}", report.ranking.join(" > "));
            if let Some(ab) = &report.ab {
                println!("A/B: {}", ab.describe());
            }
        }
        Err(err) => {
            eprintln!("lab_experiment: {err}");
            std::process::exit(2);
        }
    }
}
