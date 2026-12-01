#![cfg_attr(all(not(debug_assertions), not(test)), windows_subsystem = "windows")]

// Ask Windows hybrid-graphics drivers to run the renderer on the discrete GPU
// instead of the integrated one. NVIDIA Optimus and AMD PowerXpress both look
// for these exported symbols.
#[no_mangle]
#[used]
pub static NvOptimusEnablement: u32 = 1;
#[no_mangle]
#[used]
pub static AmdPowerXpressRequestHighPerformance: u32 = 1;

/// Test-only allocation instrumentation.
///
/// The lab memory tests need real allocator counts and high-water bytes, not
/// numbers estimated from `Vec::capacity`. This wrapper delegates to `System`
/// and keeps three relaxed atomics; it exists only in test binaries, so the
/// shipped game binary and its allocator are untouched.
#[cfg(test)]
pub(crate) mod test_memory {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    static CURRENT: AtomicUsize = AtomicUsize::new(0);
    static PEAK: AtomicUsize = AtomicUsize::new(0);
    static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

    /// Snapshot of the counters at one instant.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Snapshot {
        /// Bytes currently allocated.
        pub current: usize,
        /// Highest `current` seen since the last [`reset_peak`].
        pub peak: usize,
        /// Allocation/reallocation events since process start.
        pub allocations: u64,
    }

    #[inline]
    fn record(size: usize) {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        let current = CURRENT.fetch_add(size, Ordering::Relaxed) + size;
        PEAK.fetch_max(current, Ordering::Relaxed);
    }

    pub(crate) fn snapshot() -> Snapshot {
        Snapshot {
            current: CURRENT.load(Ordering::Relaxed),
            peak: PEAK.load(Ordering::Relaxed),
            allocations: ALLOCATIONS.load(Ordering::Relaxed),
        }
    }

    /// Reset the high-water mark to the current live bytes.
    pub(crate) fn reset_peak() {
        PEAK.store(CURRENT.load(Ordering::Relaxed), Ordering::Relaxed);
    }

    pub(crate) struct Tracking;

    // SAFETY: every call forwards to `System` unchanged. The counters only
    // observe successful allocations and are updated before returning; they
    // never allocate themselves.
    unsafe impl GlobalAlloc for Tracking {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let ptr = System.alloc(layout);
            if !ptr.is_null() {
                record(layout.size());
            }
            ptr
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let ptr = System.alloc_zeroed(layout);
            if !ptr.is_null() {
                record(layout.size());
            }
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
            System.dealloc(ptr, layout);
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let new_ptr = System.realloc(ptr, layout, new_size);
            if !new_ptr.is_null() {
                CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
                record(new_size);
            }
            new_ptr
        }
    }
}

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: test_memory::Tracking = test_memory::Tracking;

mod audio;
// Not wired into the tick loop yet; the public API is exercised by its tests.
#[allow(dead_code)]
mod gpu_perception;
mod gpu_mind;
// GPU evolution operators (mutation/crossover/clamping). CPU parity is always
// compiled; the wgpu path is opt-in via `GpuEvolver::enable`.
#[allow(dead_code)]
mod gpu_evolution;
mod gpu_batch;
mod mind;
// One GPU bridge for the research lab: thresholded routing with automatic CPU
// fallback. Not wired into the tick loop yet; its API is exercised by tests.
#[allow(dead_code)]
mod lab_gpu;
// Phase 0 headless research harness: not used by the game binary yet.
#[allow(dead_code)]
mod lab_runner;
// Minimal deterministic environment for large-scale agent research. Standalone
// by design: no renderer, UI or game-simulation dependency.
#[allow(dead_code)]
mod lab_world;
// Metrics/CSV/JSON reporting for lab runs; exercised only by its tests.
#[allow(dead_code)]
mod lab_metrics;
// Bootstrap confidence intervals and effect sizes on top of `lab_metrics`.
// Not wired into the game binary; exercised only by its tests.
#[allow(dead_code)]
mod lab_stats;
// Reproducible seed sweeps and reports over `lab_runner`. The `lab_experiment`
// binary is the headless entry point; the module is declared here so its tests
// run with the main test target.
#[allow(dead_code)]
mod lab_experiments;
// Evolvable genome (weights + traits) for the research core. Built on the
// `mind` layout and the `gpu_evolution` operators; not wired into the UI yet.
#[allow(dead_code)]
mod lab_genome;
// Integrated research core: world + evolving population + GPU/CPU inference +
// metrics. Headless by design; exercised by its tests and the ignored smoke
// run.
#[allow(dead_code)]
mod lab_core;
// Scale-out cohorts, chunked inference and memory budgets for 10k-100k lab
// agents. Standalone by design; no dependency on the integrated core.
#[allow(dead_code)]
mod lab_scale;
// Selection, MAP-Elites niches and diversity metrics for the research core.
// Standalone and deterministic; exercised by its tests.
#[allow(dead_code)]
mod lab_selection;
// Open-ended search: novelty archive, MAP-Elites coverage and a curriculum
// that steers reproduction toward empty behaviour niches. Deterministic and
// standalone; exercised by its tests and ignored smoke run.
#[allow(dead_code)]
mod lab_openended;
// Tool use and proto-mathematics (counting, value comparison, measurement).
// Standalone, deterministic and bounded; exercised by its tests.
#[allow(dead_code)]
mod lab_tools;
// Cumulative culture (ratchet): teaching fidelity, imitation noise, books and
// loss events across non-overlapping generations. Headless and deterministic.
#[allow(dead_code)]
mod lab_culture;
// Emergent referential signaling: iterated learning, mutual information and
// compositionality in a bounded deterministic population. Not wired into the
// game binary yet; exercised by its tests and the ignored smoke run.
#[allow(dead_code)]
mod lab_signaling;
// Cognitive population: language, culture and tools in one loop. Standalone
// and headless; no renderer or game-loop dependency. Exercised by its tests.
#[allow(dead_code)]
mod cog_core;
// Cognitive A/B experiments: composes signaling, culture and tools in one
// shared village and writes `lab_out/cog/` reports. Headless and deterministic.
#[allow(dead_code)]
mod cog_exp;
// Portable mind export/import and cross-world evaluation. Headless and
// deterministic; exercised by its tests and the `mind_transfer` binary.
#[allow(dead_code)]
mod mind_transfer;
// Live citizen brains (RNN genome or NEAT topology + phenotype) can be exported
// to self-checking files, imported into another citizen/world and evaluated
// across worlds. Headless and deterministic; exercised by its tests.
#[allow(dead_code)]
mod live_mind;
// Source-level audit of design/atlas_manifest.json against the real packed
// atlas constants. Report generation is test-driven; the module is compiled
// only into the test harness and is not part of the running game.
#[cfg(test)]
#[allow(dead_code)]
mod design_coverage;
mod sim;
mod snapshot;
mod ui;

/// Temporary startup tracer. Writes timestamped lines to the temp directory so
/// a frozen GUI launch can be diagnosed even with `windows_subsystem = "windows"`.
pub(crate) fn startup_log(msg: &str) {
    use std::io::Write;
    let path = std::env::temp_dir().join("genesis_startup.log");
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let _ = writeln!(f, "{t:.3} {msg}");
    }
}

/// With `--features gpu-render` the UI is drawn through wgpu and the driver is
/// asked for the high-performance adapter (the discrete GPU on hybrid laptops).
/// Set `GENESIS_RENDERER=glow` to fall back to OpenGL at runtime.
#[cfg(feature = "gpu-render")]
fn configure_renderer(mut options: eframe::NativeOptions) -> eframe::NativeOptions {
    use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};
    // Vulkan device/surface creation hangs on some Windows hybrid-GPU drivers
    // (observed on the RTX laptop here): the process never reaches the app
    // creator. DX12 initialises reliably, so prefer it unless the user
    // explicitly overrides `WGPU_BACKEND`.
    #[cfg(target_os = "windows")]
    {
        if std::env::var_os("WGPU_BACKEND").is_none() {
            std::env::set_var("WGPU_BACKEND", "dx12");
        }
    }
    if std::env::var("GENESIS_RENDERER").as_deref() == Ok("glow") {
        // Explicit, not implicit: with `gpu-render` compiled in, eframe's
        // default renderer can be Wgpu, so returning unchanged would still
        // initialise wgpu.
        options.renderer = eframe::Renderer::Glow;
        startup_log("renderer: glow (explicit)");
        return options;
    }
    options.renderer = eframe::Renderer::Wgpu;
    startup_log("renderer: wgpu (dx12 preferred on Windows)");
    options.wgpu_options = WgpuConfiguration {
        wgpu_setup: WgpuSetup::CreateNew(WgpuSetupCreateNew {
            power_preference: eframe::wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }),
        ..Default::default()
    };
    options
}

#[cfg(not(feature = "gpu-render"))]
fn configure_renderer(options: eframe::NativeOptions) -> eframe::NativeOptions {
    options
}

use eframe::egui;
use ui::GenesisApp;

/// Parse the small content CLI surface before any content is loaded:
///
/// * `--mods <dir>` (or `--mods=<dir>`) overrides the content-pack directory,
///   equivalent to `GENESIS_MODS_DIR`.
/// * `--content-report` prints the report and writes
///   `genesis_content_report.txt`, then exits without starting the UI.
fn configure_content_from_args() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut mods_dir: Option<String> = None;
    let mut report_requested = false;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--mods" => match args.get(index + 1) {
                Some(dir) => {
                    mods_dir = Some(dir.clone());
                    index += 1;
                }
                None => {
                    eprintln!("--mods requires a directory path");
                    std::process::exit(2);
                }
            },
            "--content-report" => report_requested = true,
            arg if arg.starts_with("--mods=") => {
                mods_dir = Some(arg["--mods=".len()..].to_string());
            }
            _ => {}
        }
        index += 1;
    }

    if let Some(dir) = mods_dir {
        match sim::defs::set_mods_dir(&dir) {
            Ok(()) => startup_log(&format!("content: mods directory = {dir}")),
            Err(path) => eprintln!(
                "content: mods directory already set; ignoring --mods {} (active: {})",
                dir,
                path.display()
            ),
        }
    }

    if report_requested {
        // The content report must reflect the same persisted enable/disable
        // state that the GUI uses. This is the first content touch, so the
        // selection is still installable here.
        let _ = sim::defs::set_mod_selection(ui::menu::MenuSettings::load().mod_selection());
        let report = sim::defs::content_report().to_string();
        eprintln!("{report}");
        let mut candidates = vec![std::path::PathBuf::from("genesis_content_report.txt")];
        candidates.push(std::env::temp_dir().join("genesis_content_report.txt"));
        let mut written = false;
        for path in candidates {
            if std::fs::write(&path, &report).is_ok() {
                eprintln!("content report written to {}", path.display());
                written = true;
                break;
            }
        }
        if !written {
            eprintln!("content report could not be written to disk");
        }
        std::process::exit(0);
    }
}

fn main() -> eframe::Result<()> {
    // Content must be configured before the first `defs::content()` call.
    configure_content_from_args();

    // GUI binaries have no visible stderr; persist any panic so a crash can be
    // diagnosed instead of the window simply vanishing.
    std::panic::set_hook(Box::new(|info| {
        let bt = std::backtrace::Backtrace::force_capture();
        let msg = format!("{info}\n\nBacktrace:\n{bt}");
        let _ = std::fs::write(std::env::temp_dir().join("genesis_crash.log"), &msg);
        eprintln!("{msg}");
    }));

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1480.0, 880.0])
            .with_min_inner_size([1060.0, 660.0])
            .with_title("Genesis 2D — Solar System, Emergent Neural Life & Language Lab"),
        ..Default::default()
    };
    let options = configure_renderer(options);

    startup_log("main: run_native begin");
    let res = eframe::run_native(
        "Genesis 2D",
        options,
        Box::new(|cc| Ok(Box::new(GenesisApp::new(cc)))),
    );
    startup_log(&format!("main: run_native returned ok={}", res.is_ok()));
    if res.is_ok() {
        std::process::exit(0);
    }
    res
}

#[cfg(test)]
mod tests {
    use crate::sim::beings::BeingGenome;
    use crate::sim::brain::{NeuralBrain, MAX_CONNECTIONS, MAX_HIDDEN, NUM_INPUTS, NUM_OUTPUTS};
    use crate::sim::fauna::Species;
    use crate::sim::hazards::DisasterKind;
    use crate::sim::language::{quantize_word, CommContext, Lexicon, VOCAB_SIZE};
    use crate::sim::persistence;
    use crate::sim::planet::{Biome, Planet, GRID_H, GRID_W};
    use crate::sim::social::{
        act_term, concept_term, Concept, SocialPolicy, SpeechAct, TribeLanguage, Utterance,
        NUM_POLICY_FEATURES,
    };
    use crate::sim::solar_system::SolarSystem;
    use crate::sim::Simulation;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn world_round_trip_preserves_recurrent_brains() {
        let mut sim = Simulation::new(11);
        sim.time_scale = 200.0;
        for _ in 0..12 {
            sim.advance(0.05);
        }
        let (_, recurrent_before) = sim.beings.architecture_census();
        assert!(recurrent_before > 0, "seed must found a recurrent lineage");
        let mutation_before = sim.beings.genome[0].mutation_rate;
        let hash_before = sim
            .beings
            .brains
            .iter()
            .find(|b| b.is_recurrent())
            .and_then(|b| b.recurrent_mind())
            .map(|m| m.genome().hash())
            .expect("recurrent genome");

        let path = std::env::temp_dir().join(format!(
            "genesis_rnn_roundtrip_{}.bin",
            std::process::id()
        ));
        sim.save_world(&path).expect("save world");
        let loaded = Simulation::load_world(&path).expect("load world");
        let _ = std::fs::remove_file(&path);

        let (_, recurrent_after) = loaded.beings.architecture_census();
        assert_eq!(
            recurrent_before, recurrent_after,
            "recurrent population changed across save/load"
        );
        let hash_after = loaded
            .beings
            .brains
            .iter()
            .find(|b| b.is_recurrent())
            .and_then(|b| b.recurrent_mind())
            .map(|m| m.genome().hash())
            .expect("recurrent genome after load");
        assert_eq!(hash_before, hash_after, "recurrent genome changed on load");
        assert_eq!(
            mutation_before, loaded.beings.genome[0].mutation_rate,
            "mutation gene changed on load"
        );
    }

    #[test]
    fn heritable_mutation_gene_scales_body_drift_and_stays_bounded() {
        let mut rng = StdRng::seed_from_u64(404);
        let parent = BeingGenome::random_for_biome(&mut rng, 7, Biome::Forest);
        assert!(
            (0.10..=0.30).contains(&parent.mutation_rate),
            "founder mutation rate must start near the neutral band"
        );
        let mut conservative = parent.clone();
        conservative.mutation_rate = 0.04;
        let mut exploratory = parent.clone();
        exploratory.mutation_rate = 0.60;
        assert!(conservative.mutation_scale() < exploratory.mutation_scale());

        let drift = |genome: &BeingGenome| -> usize {
            let mut rng = StdRng::seed_from_u64(505);
            let mut changed = 0usize;
            for _ in 0..240 {
                let child = genome.mutate(&mut rng);
                if (child.speed_gene - genome.speed_gene).abs() > 1e-6
                    || (child.sensor_range - genome.sensor_range).abs() > 1e-6
                    || (child.immunity_gene - genome.immunity_gene).abs() > 1e-6
                    || (child.longevity_gene - genome.longevity_gene).abs() > 1e-6
                    || (child.mutation_rate - genome.mutation_rate).abs() > 1e-6
                    || (child.hue - genome.hue).abs() > 1e-6
                {
                    changed += 1;
                }
            }
            changed
        };
        let low = drift(&conservative);
        let high = drift(&exploratory);
        assert!(
            high > low,
            "exploratory lineage must mutate more often: {high} vs {low}"
        );

        let mut rng = StdRng::seed_from_u64(606);
        for _ in 0..300 {
            let child = exploratory.mutate(&mut rng);
            assert!((0.04..=0.60).contains(&child.mutation_rate));
            assert!((0.7..=1.6).contains(&child.speed_gene));
            assert!((16.0..=52.0).contains(&child.sensor_range));
            assert!((0.0..=1.0).contains(&child.immunity_gene));
            assert!((0.60..=1.60).contains(&child.longevity_gene));
        }
    }

    #[test]
    #[ignore = "long head-to-head architecture run; execute explicitly"]
    fn recurrent_and_neat_lineages_compete_in_a_live_world() {
        let mut sim = Simulation::new(42);
        sim.time_scale = 200.0;
        let (neat0, rnn0) = sim.beings.architecture_census();
        println!("start: neat={neat0} recurrent={rnn0}");
        for tick in 0..600 {
            sim.advance(0.05);
            if tick % 150 == 149 {
                let (neat, rnn) = sim.beings.architecture_census();
                println!(
                    "year {:.1}: neat={neat} recurrent={rnn} population={}",
                    sim.years(),
                    sim.beings.len()
                );
            }
        }
        let (neat1, rnn1) = sim.beings.architecture_census();
        println!(
            "end year {:.1}: neat={neat1} recurrent={rnn1} population={}",
            sim.years(),
            sim.beings.len()
        );
        assert!(
            neat1 + rnn1 > 0,
            "the mixed-architecture world must not go extinct"
        );
    }

    #[test]
    fn solar_system_orbits_and_seasons_advance() {
        let mut sys = SolarSystem::new(42);
        let initial_earth = sys.earth_pos();
        for _ in 0..91 {
            sys.step(1.0);
        }
        let quarter_earth = sys.earth_pos();
        assert!((initial_earth - quarter_earth).length() > 1.0);
        assert!(sys.earth_season_factor.abs() > 0.8);

        sys.step(274.25);
        let full_earth = sys.earth_pos();
        assert!((initial_earth - full_earth).length() < 0.05);
    }

    #[test]
    fn procedural_earth_has_oceans_and_continents() {
        let planet = Planet::generate(42);
        let total = GRID_W * GRID_H;
        assert!(planet.land_tiles > total / 6, "Too little land generated");
        assert!(
            planet.land_tiles < total * 5 / 6,
            "Too little ocean generated"
        );
        assert!(planet.total_biomass > 100.0);
    }

    #[test]
    fn ecosystem_runs_thousands_of_agents_fast() {
        let mut sim = Simulation::new(42);
        sim.max_population = 10000;
        sim.fauna.spawn_batch(&sim.planet, Species::Deer, 2600);
        sim.fauna.spawn_batch(&sim.planet, Species::Bison, 1000);
        sim.fauna.spawn_batch(&sim.planet, Species::Wolf, 500);
        assert!(sim.fauna.len() >= 5000);

        for _ in 0..20 {
            sim.fauna
                .step(&mut sim.planet, 0.25, sim.max_population, &mut sim.courtship);
        }
        println!(
            "Last fauna tick with {} agents: {:.3} ms",
            sim.fauna.len(),
            sim.fauna.last_step_ms
        );
        // Wall-clock in a parallel test run moves several-fold with compiler
        // and test load. Keep a generous ceiling that still catches a real
        // order-of-magnitude regression; the release budget is enforced by
        // `sim::perf_gate` / scripts/perf_gate.ps1, not by this unit test.
        assert!(
            sim.fauna.last_step_ms < 300.0,
            "Tick took too long: {} ms",
            sim.fauna.last_step_ms
        );
    }

    #[test]
    fn no_creatures_on_water_and_balanced_long_run() {
        let mut sim = Simulation::new(42);
        sim.time_scale = 200.0;
        for _ in 0..300 {
            sim.advance(0.05);
        }
        assert!(
            sim.fauna.herbivore_count >= 100,
            "Herbivores too low: {}",
            sim.fauna.herbivore_count
        );
        assert!(
            sim.fauna.predator_count >= 20,
            "Predators too low: {}",
            sim.fauna.predator_count
        );
        for i in 0..sim.fauna.len() {
            let sp = sim.fauna.species[i];
            if sp.is_aquatic() {
                assert!(
                    sim.planet.is_water_at(sim.fauna.x[i], sim.fauna.y[i]),
                    "Fish {} left water at ({}, {})",
                    sim.fauna.ids[i],
                    sim.fauna.x[i],
                    sim.fauna.y[i]
                );
            } else if !sp.is_aerial() {
                assert!(
                    !sim.planet.is_water_at(sim.fauna.x[i], sim.fauna.y[i]),
                    "Land animal {:?} #{} ended up on water at ({}, {})",
                    sp,
                    sim.fauna.ids[i],
                    sim.fauna.x[i],
                    sim.fauna.y[i]
                );
            }
        }
    }

    #[test]
    fn neural_brain_evaluates_and_evolves_topology() {
        let mut rng = StdRng::seed_from_u64(12345);
        let mut brain = NeuralBrain::new_minimal(&mut rng);
        assert!(brain.hidden_count() >= 2);

        let inputs = [0.5_f32; NUM_INPUTS];
        let out = brain.forward(&inputs);
        assert_eq!(out.len(), NUM_OUTPUTS);
        for v in out {
            assert!(v.is_finite() && (-1.0..=1.0).contains(&v));
        }

        brain.apply_reward(0.8);
        assert_eq!(brain.lifetime_updates, 1);

        let mut max_hidden = brain.hidden_count();
        let mut cur = brain;
        for _ in 0..40 {
            cur = cur.offspring_mutated(&mut rng);
            assert!(cur.plasticity >= 0.005);
            let _ = cur.forward(&inputs);
            max_hidden = max_hidden.max(cur.hidden_count());
        }
        assert!(max_hidden >= 2);
        assert!(cur.active_connection_count() <= MAX_CONNECTIONS);
        assert!(cur.hidden_count() <= MAX_HIDDEN);
    }

    #[test]
    fn neural_brain_learns_from_delayed_reward() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut brain = NeuralBrain::new_minimal(&mut rng);
        let inputs = [0.5_f32; NUM_INPUTS];
        let before: Vec<f32> = brain.connections.iter().map(|c| c.weight).collect();
        for _ in 0..12 {
            let _ = brain.forward(&inputs);
            brain.apply_reward(1.0);
        }
        let changed = brain
            .connections
            .iter()
            .zip(before.iter())
            .any(|(c, old)| (c.weight - old).abs() > 1e-5);
        assert!(changed, "Reward must update plastic synapses");
        assert!(brain.lifetime_updates >= 12);
        assert!(brain.active_connection_count() <= MAX_CONNECTIONS);
    }

    #[test]
    fn learning_checkpoint_survives_restart() {
        let mut sim = Simulation::new(42);
        // The world now mixes NEAT and recurrent founders. This checkpoint
        // test exercises the NEAT synapse stream specifically.
        let idx = sim
            .beings
            .brains
            .iter()
            .position(|brain| !brain.is_recurrent())
            .expect("a NEAT founder");
        sim.beings.brains[idx].apply_reward(1.0);
        let weights: Vec<f32> = sim.beings.brains[idx]
            .connections
            .iter()
            .map(|c| c.weight)
            .collect();
        let path = std::env::temp_dir().join("genesis_learning_roundtrip.bin");
        persistence::save(&path, &sim.beings).unwrap();
        for c in &mut sim.beings.brains[idx].connections {
            c.weight += 1.0;
        }
        let applied = persistence::load(&path, &mut sim.beings).unwrap();
        assert!(applied > 0);
        for (c, w) in sim.beings.brains[idx]
            .connections
            .iter()
            .zip(weights.iter())
        {
            assert!((c.weight - w).abs() < 1e-5);
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn social_language_is_compositional_and_learnable() {
        let mut rng = StdRng::seed_from_u64(3);
        let a = TribeLanguage::new(&mut rng);
        let mut b = TribeLanguage::new(&mut rng);
        let utterance = Utterance {
            speaker_tribe: 1,
            target_tribe: 2,
            act: SpeechAct::Teach,
            topic: Concept::Knowledge,
            object: Concept::Kin,
            value: 0,
            comprehension: 0.2,
            words: [
                a.term_word(act_term(SpeechAct::Teach)),
                a.term_word(concept_term(Concept::Knowledge)),
                a.term_word(concept_term(Concept::Kin)),
            ],
        };
        assert!(utterance.surface_text().len() >= 4);
        assert!(utterance.meaning_text().contains("teach"));
        let before = a.comprehension(&b);
        for _ in 0..24 {
            b.learn_from(&a, 1, &mut rng);
        }
        assert!(a.comprehension(&b) >= before);
        let mut policy = SocialPolicy::new(&mut rng);
        let features = [1.0_f32; NUM_POLICY_FEATURES];
        let before = policy.weights[1][1];
        let chosen = policy.choose(&features, &mut rng);
        policy.reinforce(&features, chosen, 0.5);
        assert!(
            (policy.weights[1][chosen] - before).abs() > 1e-6 || chosen != 1,
            "Social policy must learn from outcome"
        );
    }

    #[test]
    fn high_speed_simulation_stays_bounded() {
        let mut sim = Simulation::new(42);
        sim.time_scale = 5000.0;
        sim.beings.cognition_focus = (640.0, 320.0, 180.0);
        let started = std::time::Instant::now();
        for _ in 0..24 {
            sim.advance(0.05);
        }
        let elapsed = started.elapsed().as_millis();
        println!(
            "High-speed test -> {} ms for 24 frames | citizens {} | tribes {} | era {:?}",
            elapsed,
            sim.beings.len(),
            sim.civ.tribes.len(),
            sim.civ.highest_era
        );
        assert!(
            elapsed < 20_000,
            "High-speed frame budget exceeded: {} ms",
            elapsed
        );
        assert!(
            sim.beings.len() > 0,
            "Population went extinct at high speed"
        );
    }

    #[test]
    fn live_signal_world_measurement_improves_and_stays_bounded() {
        let mut sim = Simulation::new(42);
        sim.time_scale = 200.0;
        let mut half_report = None;
        for tick in 0..600 {
            sim.advance(0.05);
            if tick == 299 {
                half_report = Some(sim.beings.live_signal_report());
            }
        }
        let report = sim.beings.live_signal_report();
        let half = half_report.expect("half-run report");
        println!(
            "LIVE SIGNAL world: citizens {} | events {} | early MI {:.3} acc {:.3} n {} | recent MI {:.3} acc {:.3} n {} | cumulative MI {:.3} acc {:.3} (chance {:.0}%) | half-run acc {:.3} | symbols {} | tribes {} mean consensus {:.3}",
            sim.beings.len(),
            report.cumulative.events,
            report.early.mi_bits,
            report.early.accuracy,
            report.early.decode_trials,
            report.recent.mi_bits,
            report.recent.accuracy,
            report.recent.decode_trials,
            report.cumulative.mi_bits,
            report.cumulative.accuracy,
            report.cumulative.chance_accuracy * 100.0,
            half.cumulative.accuracy,
            report.cumulative.symbols_in_use,
            report.tribe_consensus.len(),
            report.mean_tribe_consensus(),
        );
        assert!(sim.beings.len() > 0, "live world went extinct");
        assert!(
            report.cumulative.events > 0,
            "the live speech path must produce real signal events"
        );
        assert!(
            report.cumulative.decode_trials > 0,
            "listeners must actually decode live signals"
        );
        assert!(report.cumulative.mi_bits.is_finite());
        assert!(report.cumulative.accuracy.is_finite());
        for i in 0..sim.beings.len().min(32) {
            assert!(
                sim.beings.live_signal_codes[i].is_bounded(),
                "live code {i} left its bounded table"
            );
        }
        assert!(
            report.has_comparison(),
            "fixed run must provide an early and a recent window"
        );
        assert!(
            report.recent.accuracy > report.early.accuracy,
            "live decoding must improve: early {:.3} -> recent {:.3}",
            report.early.accuracy,
            report.recent.accuracy
        );
        // Mutual information is not required to be monotonic: once one lived
        // situation dominates the population (a hungry season, a gathering),
        // the entropy of the context distribution falls even while decoding
        // becomes more accurate. Require a live, non-collapsed code plus the
        // accuracy gain above instead of a strict MI curve.
        assert!(
            report.recent.mi_bits > 0.010,
            "live signal code collapsed: recent MI {:.3}",
            report.recent.mi_bits
        );
        assert!(
            report.cumulative.mi_bits > 0.015,
            "cumulative live MI collapsed: {:.3}",
            report.cumulative.mi_bits
        );
    }

    #[test]
    fn emergent_language_hazards_and_beings_run_cleanly() {
        let mut rng = StdRng::seed_from_u64(99);
        let mut lex = Lexicon::new(&mut rng);
        let w = quantize_word(-0.8, 0.7);
        assert!(w < VOCAB_SIZE);
        for _ in 0..10 {
            lex.reinforce(w, CommContext::Predator, 0.15);
        }
        let (dom, conf) = lex.dominant_meaning(w);
        assert_eq!(dom, CommContext::Predator);
        assert!(conf > 0.7);

        let mut sim = Simulation::new(42);
        sim.hazards
            .spawn_disaster(&sim.planet, DisasterKind::Volcano, 0.0);
        sim.hazards.spawn_pathogen(0.0);
        sim.time_scale = 200.0;
        for _ in 0..240 {
            sim.advance(0.05);
        }

        assert!(sim.beings.len() > 0, "Beings went extinct");
        assert!(sim.beings.max_generation >= 2);
        assert!(sim.beings.language_tracker.total_utterances > 50);
        assert!(sim.hazards.total_infections > 0);

        for i in 0..sim.beings.len() {
            assert!(
                !sim.planet.is_water_at(sim.beings.x[i], sim.beings.y[i]),
                "AI Being {} ended up on water",
                sim.beings.ids[i]
            );
        }
        let n_food = sim
            .beings
            .dictionary
            .iter()
            .filter(|w| w.dominant == crate::sim::language::CommContext::Food)
            .count();
        let n_pred = sim
            .beings
            .dictionary
            .iter()
            .filter(|w| w.dominant == crate::sim::language::CommContext::Predator)
            .count();
        let n_gath = sim
            .beings
            .dictionary
            .iter()
            .filter(|w| w.dominant == crate::sim::language::CommContext::Gather)
            .count();
        let n_dis = sim
            .beings
            .dictionary
            .iter()
            .filter(|w| w.dominant == crate::sim::language::CommContext::Disease)
            .count();
        let n_haz = sim
            .beings
            .dictionary
            .iter()
            .filter(|w| w.dominant == crate::sim::language::CommContext::Disaster)
            .count();
        println!(
            "Phase 3 Test -> Beings: {} | Gen: {} | Utterances: {} | Consensus: {:.1}% | Words(F/P/G/D/H): {}/{}/{}/{}/{} | Infections: {} | Step: {:.2} ms",
            sim.beings.len(),
            sim.beings.max_generation,
            sim.beings.language_tracker.total_utterances,
            sim.beings.language_tracker.consensus_score * 100.0,
            n_food, n_pred, n_gath, n_dis, n_haz,
            sim.hazards.total_infections,
            sim.beings.last_step_ms
        );
    }

    #[test]
    fn civilization_forms_tribes_crafts_tools_advances_tech_and_holds_elections() {
        let mut sim = Simulation::new(42);
        sim.time_scale = 200.0;
        for _ in 0..320 {
            sim.advance(0.05);
        }
        assert!(
            !sim.civ.tribes.is_empty(),
            "Expected at least 1 tribe to form"
        );
        assert!(
            sim.beings.total_inventions > 0,
            "Expected neural citizens to make genuine inventions"
        );
        assert!(
            sim.civ.total_elections_held > 0,
            "Expected elections to be held"
        );
        assert!(
            sim.beings.total_p2p_trades > 0 || sim.civ.total_caravan_trades > 0,
            "Expected citizens or caravans to conduct real trade deals"
        );
        assert!(
            sim.civ.social_stats.utterances > 0,
            "Expected tribes to exchange utterances"
        );
        println!(
            "Social -> Utterances: {} | Understood: {} | Wars: {} | Truces: {} | Wills: {} | Shared: {:.0}%",
            sim.civ.social_stats.utterances,
            sim.civ.social_stats.understood,
            sim.civ.social_stats.wars,
            sim.civ.social_stats.peaces,
            sim.civ.social_stats.wills,
            sim.civ.social_stats.shared_terms * 100.0,
        );
        println!(
            "Phase 4 Test -> Tribes: {} | Best Era: {:?} | Inventions: {} | P2P Trades: {} | Caravans: {} | Goods Crafted: {} | Schools Grads: {} | Elections: {}",
            sim.civ.tribes.len(),
            sim.civ.highest_era,
            sim.beings.total_inventions,
            sim.beings.total_p2p_trades,
            sim.civ.total_caravan_trades,
            sim.civ.total_goods_manufactured,
            sim.beings.total_school_graduations,
            sim.civ.total_elections_held,
        );
    }

    #[test]
    fn phase5_space_rockets_and_solar_colonies_work() {
        let mut sim = Simulation::new(42);
        sim.time_scale = 200.0;
        for _ in 0..80 {
            sim.cpu_pressure = 0.0;
            sim.advance(0.05);
        }
        assert_eq!(
            sim.space.total_launches, 0,
            "No rocket may launch before the full prerequisite chain"
        );
        // Clearly marked scripted scenario: install a village that already
        // satisfies every real prerequisite (completed DAG + operational
        // schools, labs, workshops and launchpad). Normal gameplay cannot
        // call this helper.
        sim.install_scripted_space_scenario();
        for _ in 0..240 {
            // This is a functional space scenario, not a CPU benchmark.
            sim.cpu_pressure = 0.0;
            sim.advance(0.05);
        }
        assert!(
            sim.space.total_launches > 0,
            "Expected at least 1 rocket launch"
        );
        assert!(
            !sim.space.colonies.is_empty(),
            "Expected at least 1 off-world colony"
        );
        assert!(
            !sim.space.surface_colonists.is_empty(),
            "Expected offworld colonists walking on colony surfaces"
        );
        println!(
            "Phase 5 Test -> Launches: {} | Colonies: {} | Surface Colonists: {} | Space Pop: {}",
            sim.space.total_launches,
            sim.space.colonies.len(),
            sim.space.surface_colonists.len(),
            sim.space.total_space_population()
        );
    }
}
