//! Headless CLI for portable minds and cross-world evaluation.
//!
//! ```text
//! cargo run --release --bin mind_transfer -- --seed 7 --agents 128 --ticks 300
//! cargo run --release --bin mind_transfer -- --mind lab_out/best.mind
//! cargo run --release --bin mind_transfer -- --seed 3 --export lab_out/best.mind
//! ```
//!
//! The binary embeds the same source modules as the main test target, so no
//! library target or feature flag is required.

#![allow(dead_code)]

#[path = "../gpu_batch.rs"]
mod gpu_batch;
#[path = "../gpu_evolution.rs"]
mod gpu_evolution;
#[path = "../gpu_mind.rs"]
mod gpu_mind;
#[path = "../gpu_perception.rs"]
mod gpu_perception;
#[path = "../lab_core.rs"]
mod lab_core;
#[path = "../lab_genome.rs"]
mod lab_genome;
#[path = "../lab_gpu.rs"]
mod lab_gpu;
#[path = "../lab_metrics.rs"]
mod lab_metrics;
#[path = "../lab_world.rs"]
mod lab_world;
#[path = "../mind.rs"]
mod mind;
#[path = "../mind_transfer.rs"]
mod mind_transfer;

use lab_genome::{LabArch, LabGenome};
use mind::MindError;
use mind_transfer::{
    evaluate_suite, lab_interface_hash, EvalConfig, PortableMind, SuiteConfig, DEFAULT_EVAL_AGENTS,
    DEFAULT_EVAL_TICKS, DEFAULT_FOOD_DENSITY, DEFAULT_VARIANT_FOOD_SCALE,
    DEFAULT_VARIANT_HAZARD_SCALE, DEFAULT_WORLD_DIM, MIND_ACTIONS, MIND_SENSORS,
};
use std::path::PathBuf;

struct Options {
    seed: u64,
    agents: usize,
    ticks: u32,
    world: usize,
    food: f32,
    hazard: f32,
    hidden: usize,
    mind: Option<PathBuf>,
    export: Option<PathBuf>,
    no_gpu: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            seed: 7,
            agents: DEFAULT_EVAL_AGENTS,
            ticks: DEFAULT_EVAL_TICKS,
            world: DEFAULT_WORLD_DIM,
            food: DEFAULT_FOOD_DENSITY,
            hazard: 1.0,
            hidden: 16,
            mind: None,
            export: None,
            no_gpu: false,
        }
    }
}

fn usage() {
    println!(
        "mind_transfer - portable mind export + cross-world evaluation\n\
         \n\
         Usage: mind_transfer [options]\n\
         \n\
         Options:\n\
           --seed N        baseline world seed (default 7)\n\
           --agents N      clonal cohort size (default {DEFAULT_EVAL_AGENTS})\n\
           --ticks N       scenario horizon (default {DEFAULT_EVAL_TICKS})\n\
           --world N       square world edge (default {DEFAULT_WORLD_DIM})\n\
           --food F        baseline food density (default {DEFAULT_FOOD_DENSITY})\n\
           --hazard F      baseline hazard multiplier (default 1.0)\n\
           --hidden N      hidden units when generating a mind (default 16)\n\
           --mind PATH     import a portable mind instead of generating one\n\
           --export PATH   write the evaluated mind as a portable file\n\
           --no-gpu        force the CPU inference reference\n\
           --help          print this help\n\
         \n\
         Variant scenario: food x{DEFAULT_VARIANT_FOOD_SCALE}, hazard \
         x{DEFAULT_VARIANT_HAZARD_SCALE} in the same world seed."
    );
}

fn parse_args() -> Result<Option<Options>, String> {
    let mut opts = Options::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(None),
            "--no-gpu" => opts.no_gpu = true,
            "--seed" => opts.seed = parse_num(&mut args, "--seed")?,
            "--agents" => opts.agents = parse_num(&mut args, "--agents")?,
            "--ticks" => opts.ticks = parse_num(&mut args, "--ticks")?,
            "--world" => opts.world = parse_num(&mut args, "--world")?,
            "--food" => opts.food = parse_num(&mut args, "--food")?,
            "--hazard" => opts.hazard = parse_num(&mut args, "--hazard")?,
            "--hidden" => opts.hidden = parse_num(&mut args, "--hidden")?,
            "--mind" => opts.mind = Some(parse_path(&mut args, "--mind")?),
            "--export" => opts.export = Some(parse_path(&mut args, "--export")?),
            other => return Err(format!("unknown argument {other:?}; try --help")),
        }
    }
    Ok(Some(opts))
}

fn parse_num<T: std::str::FromStr>(
    args: &mut impl Iterator<Item = String>,
    flag: &str,
) -> Result<T, String> {
    let raw = args
        .next()
        .ok_or_else(|| format!("{flag} requires a value"))?;
    raw.parse::<T>()
        .map_err(|_| format!("{flag}: cannot parse {raw:?}"))
}

fn parse_path(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<PathBuf, String> {
    let raw = args
        .next()
        .ok_or_else(|| format!("{flag} requires a path"))?;
    Ok(PathBuf::from(raw))
}

fn main() {
    if let Err(err) = run() {
        eprintln!("mind_transfer: {err}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), MindError> {
    let opts = match parse_args() {
        Ok(Some(opts)) => opts,
        Ok(None) => {
            usage();
            return Ok(());
        }
        Err(message) => {
            eprintln!("mind_transfer: {message}");
            std::process::exit(2);
        }
    };

    let expected = lab_interface_hash();
    let (artifact, provenance) = match &opts.mind {
        Some(path) => {
            let portable = PortableMind::load(path, expected)?;
            println!(
                "loaded {} (interface={:#018x}, source={:?})",
                path.display(),
                portable.interface_hash(),
                portable.source
            );
            (
                portable.artifact.clone(),
                format!("file:{}", path.display()),
            )
        }
        None => {
            let arch = LabArch::new(MIND_SENSORS, opts.hidden, MIND_ACTIONS);
            let genome = LabGenome::random(opts.seed, arch);
            (genome.to_mind()?, format!("lab_genome(seed={})", opts.seed))
        }
    };

    if let Some(path) = &opts.export {
        let portable = PortableMind::new(artifact.clone(), provenance.clone())?;
        portable.save(path)?;
        println!(
            "exported {} (interface={:#018x})",
            path.display(),
            portable.interface_hash()
        );
    }

    let eval = EvalConfig {
        seed: opts.seed,
        agents: opts.agents,
        ticks: opts.ticks,
        world_w: opts.world,
        world_h: opts.world,
        food_density: opts.food,
        hazard_scale: opts.hazard,
        use_gpu: !opts.no_gpu,
    }
    .bounded();
    let suite = SuiteConfig {
        eval,
        ..SuiteConfig::default()
    };
    let report = evaluate_suite(&artifact, &suite)?;

    println!(
        "mind interface={:#018x} arch={} layers={}x{}x{} params={}",
        report.interface_hash,
        artifact.architecture,
        artifact.input,
        artifact.hidden,
        artifact.output,
        artifact.param_count()
    );
    println!(
        "{:<8} {:>20} {:>9} {:>7} {:>7} {:>7} {:>7} {:>8} {:>8}  route",
        "scenario", "seed", "world", "food", "hazard", "agents", "ticks", "survival", "energy"
    );
    for s in report.scenarios() {
        println!(
            "{:<8} {:>20} {:>9} {:>7.3} {:>7.3} {:>7} {:>7} {:>8.3} {:>8.3}  {}",
            s.kind.as_str(),
            s.seed,
            format!("{}x{}", s.world_w, s.world_h),
            s.food_density,
            s.hazard_scale,
            s.agents,
            s.ticks,
            s.survival,
            s.mean_energy,
            s.route.as_str()
        );
        println!(
            "         steps={:.1} accuracy={:.3} eats={}/{} food={:.3} score={:.4}",
            s.mean_steps,
            s.accuracy,
            s.successful_eats,
            s.eat_attempts,
            s.food_eaten,
            s.score()
        );
    }
    println!(
        "transfer gap: new_seed absolute={:+.4} relative={:+.4} | \
         variant absolute={:+.4} relative={:+.4} | mean_relative={:+.4}",
        report.new_seed_gap.absolute,
        report.new_seed_gap.relative,
        report.variant_gap.absolute,
        report.variant_gap.relative,
        report.mean_relative_gap
    );
    Ok(())
}
