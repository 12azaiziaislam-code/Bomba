//! One bridge from the research lab to the GPU, with automatic CPU fallback.
//!
//! The individual accelerators ([`crate::gpu_mind::GpuMindBatch`],
//! [`crate::gpu_perception::GpuPerception`],
//! [`crate::gpu_evolution::GpuEvolver`]) already know how to run their own
//! kernel and how to fall back. This module turns them into one API the lab can
//! call without caring which device answers, and adds the two things the
//! kernels cannot know on their own:
//!
//! * **Honest thresholds.** A dispatch has fixed upload/readback overhead, so a
//!   small batch is *always* served by the deterministic CPU reference. Only
//!   batches of at least [`LabGpu::threshold`] (default
//!   [`DEFAULT_GPU_THRESHOLD`]) are eligible for the GPU. Per-kernel floors
//!   still apply on top: perception is bounded by
//!   [`crate::gpu_perception::MAX_AGENTS`] / grid caps and evolution by
//!   [`crate::gpu_evolution::GPU_MIN_GENES`].
//! * **One status line.** [`LabGpu::status`] reports the route of every kernel,
//!   the fallback reason when it stayed on the CPU, and the wall-clock
//!   milliseconds of the last call.
//!
//! Routing rules, in order (a kernel is never routed to a device that is
//! unavailable or over its caps):
//!
//! 1. [`LabGpu::disable`] was called (or `force_cpu` is set) -> CPU.
//! 2. The batch is smaller than [`LabGpu::threshold`] -> CPU.
//! 3. The `gpu` feature is off, no adapter exists, device creation failed, or
//!    the batch exceeds the kernel's bounded buffers -> CPU, with the wrapped
//!    kernel's own reason recorded in the status.
//! 4. Otherwise -> GPU. Any runtime error inside the kernel falls back to the
//!    CPU kernel for that same call and the error is recorded.
//!
//! ## Determinism / parity
//!
//! The bridge never re-implements a kernel: a CPU route uses the module's CPU
//! reference, a GPU route uses the module's GPU kernel, and the kernels are
//! tested to produce identical output for identical inputs. The one exception
//! is the fully-disabled mind path, which uses a single reusable
//! [`crate::mind::MindRuntime`] built from the same template weights - the same
//! arithmetic as the wrapped batch's CPU fallback - so disabling the bridge
//! never probes a driver.
//!
//! ## Construction
//!
//! [`LabGpu::new`] does no adapter discovery, so startup cannot stall on a
//! wedged driver. The first operation (or an explicit [`LabGpu::enable`])
//! initialises only the kernels it needs, once.

#![allow(dead_code)]

use crate::gpu_batch::{GpuBatch, GpuCaps};
use crate::gpu_evolution::{self, GpuEvolver};
use crate::gpu_mind::{self, GpuMindBatch, MindRoute};
use crate::gpu_perception::{self, GpuPerception, NearestHit, QueryRoute};
use crate::mind::{LabObservation, MindArtifact, MindRuntime};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::fmt;
use std::time::Instant;

/// Default minimum batch size before a kernel is allowed on the GPU.
///
/// Below this the upload + dispatch + readback cost dominates the work itself.
pub const DEFAULT_GPU_THRESHOLD: usize = 512;

/// Sensor width of the bridge's default lab mind.
pub const LAB_SENSORS: usize = 16;
/// Hidden width of the bridge's default lab mind.
pub const LAB_HIDDEN: usize = 8;
/// Action count of the bridge's default lab mind.
pub const LAB_ACTIONS: usize = 4;

/// World size used by [`LabGpu::neighbour_counts`] before the first
/// [`LabGpu::nearest`] call or an explicit [`LabGpu::set_world`].
pub const DEFAULT_WORLD: [f32; 2] = [1024.0, 1024.0];

/// Grid size assumed before the first [`LabGpu::nearest`] call.
const DEFAULT_GRID: (usize, usize) = (64, 64);

/// Fixed seed for the bridge's default template mind, so two bridges are
/// interchangeable.
const LAB_TEMPLATE_SEED: u64 = 0x1AB5_6F00;

/// Kernel slots reported by [`LabGpu::status`].
const K_MIND: usize = 0;
const K_NEAREST: usize = 1;
const K_NEIGHBOURS: usize = 2;
const K_EVOLVE: usize = 3;
const N_KERNELS: usize = 4;
const KERNEL_NAMES: [&str; N_KERNELS] = ["mind", "nearest", "neighbours", "evolve"];

/// Which kernel served the most recent call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LabRoute {
    #[default]
    Cpu,
    Gpu,
}

impl LabRoute {
    pub fn is_gpu(self) -> bool {
        matches!(self, LabRoute::Gpu)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            LabRoute::Cpu => "cpu",
            LabRoute::Gpu => "gpu",
        }
    }
}

impl fmt::Display for LabRoute {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Per-kernel view inside [`LabGpuStatus`].
#[derive(Clone, Debug)]
pub struct KernelStatus {
    /// Stable kernel name: `mind`, `nearest`, `neighbours`, `evolve`.
    pub name: &'static str,
    /// Kernel used by the most recent request (CPU until the first call).
    pub route: LabRoute,
    /// True when this kernel has a live GPU path for the current caps.
    pub available: bool,
    /// Wall-clock milliseconds of the last call, including upload/readback.
    pub last_ms: Option<f64>,
    /// Why the last call stayed on the CPU, or why the GPU path is missing.
    pub reason: Option<String>,
}

impl KernelStatus {
    fn is_ready(&self) -> bool {
        self.available || self.last_ms.is_some()
    }
}

/// Snapshot returned by [`LabGpu::status`]. Safe to log and render.
#[derive(Clone, Debug)]
pub struct LabGpuStatus {
    /// True when at least one kernel has a live GPU path and the bridge is not
    /// disabled.
    pub enabled: bool,
    /// Current GPU eligibility threshold in elements (agents or genes).
    pub threshold: usize,
    /// Agent ceiling used to size the batched mind kernel.
    pub max_agents: usize,
    /// Adapter name when any kernel reported one.
    pub adapter: Option<String>,
    /// Shared [`GpuBatch`] capability snapshot (device-level bounds).
    pub shared_caps: Option<GpuCaps>,
    /// Why the shared device could not be used, if it could not.
    pub shared_reason: Option<String>,
    /// One entry per kernel, in [`KERNEL_NAMES`] order.
    pub kernels: Vec<KernelStatus>,
}

impl LabGpuStatus {
    /// Look up one kernel's status by name.
    pub fn kernel(&self, name: &str) -> Option<&KernelStatus> {
        self.kernels.iter().find(|k| k.name == name)
    }
}

impl fmt::Display for LabGpuStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "lab-gpu enabled={} threshold={} max_agents={} adapter={}",
            self.enabled,
            self.threshold,
            self.max_agents,
            self.adapter.as_deref().unwrap_or("none")
        )?;
        match &self.shared_caps {
            Some(caps) => write!(f, " | shared: ok ({} / {})", caps.adapter, caps.backend)?,
            None => {
                write!(f, " | shared: unavailable")?;
                if let Some(reason) = &self.shared_reason {
                    write!(f, " ({reason})")?;
                }
            }
        }
        for kernel in &self.kernels {
            write!(f, " | {}: {}", kernel.name, kernel.route)?;
            if let Some(ms) = kernel.last_ms {
                write!(f, " {ms:.2}ms")?;
            }
            if !kernel.is_ready() && kernel.reason.is_none() {
                write!(f, " (not initialised)")?;
            } else if let Some(reason) = &kernel.reason {
                write!(f, " ({reason})")?;
            }
        }
        Ok(())
    }
}

/// The lab's single GPU entry point.
///
/// See the module docs for routing rules. The bridge owns one device per
/// wrapped module (the modules each cache their own pipeline) and reuses them
/// across calls.
pub struct LabGpu {
    max_agents: usize,
    threshold: usize,
    world: [f32; 2],
    grid: (usize, usize),
    force_cpu: bool,
    template: MindArtifact,
    /// Reusable CPU reference for the disabled / never-initialised mind path.
    cpu_template: MindRuntime,
    mind: Option<GpuMindBatch>,
    mind_init: bool,
    perception: Option<GpuPerception>,
    perception_dims: Option<(f32, f32, usize, usize)>,
    evolver: GpuEvolver,
    evolve_init: bool,
    shared: GpuBatch,
    shared_init: bool,
    shared_caps: Option<GpuCaps>,
    shared_reason: Option<String>,
    adapter: Option<String>,
    routes: [LabRoute; N_KERNELS],
    reasons: [Option<String>; N_KERNELS],
    last_ms: [Option<f64>; N_KERNELS],
}

impl LabGpu {
    /// Build a bridge for at most `max_agents` minds. No GPU work happens here.
    ///
    /// `max_agents` is clamped to `1..=gpu_mind::MAX_BATCH_AGENTS` (100k).
    /// Requests above the per-dispatch chunk size are split into multiple GPU
    /// dispatches by the wrapped batch.
    pub fn new(max_agents: usize) -> Self {
        let max_agents = max_agents.max(1).min(gpu_mind::MAX_BATCH_AGENTS);
        let mut rng = StdRng::seed_from_u64(LAB_TEMPLATE_SEED);
        let template = MindArtifact::random(LAB_SENSORS, LAB_HIDDEN, LAB_ACTIONS, false, &mut rng)
            .expect("the fixed lab template shape is valid");
        let cpu_template =
            MindRuntime::new(template.clone()).expect("the lab template is always runnable");
        Self {
            max_agents,
            threshold: DEFAULT_GPU_THRESHOLD,
            world: DEFAULT_WORLD,
            grid: DEFAULT_GRID,
            force_cpu: false,
            template,
            cpu_template,
            mind: None,
            mind_init: false,
            perception: None,
            perception_dims: None,
            evolver: GpuEvolver::new(),
            evolve_init: false,
            shared: GpuBatch::new(),
            shared_init: false,
            shared_caps: None,
            shared_reason: None,
            adapter: None,
            routes: [LabRoute::Cpu; N_KERNELS],
            reasons: [None, None, None, None],
            last_ms: [None; N_KERNELS],
        }
    }

    /// Build a bridge whose mind kernel is sized for `input x hidden x output`.
    ///
    /// The default template is `16 x 8 x 4`; research cores that evolve their
    /// own populations need a template matching their genome shape so per-agent
    /// weights can be uploaded. Invalid shapes fall back to the default
    /// template. No GPU work happens here.
    pub fn with_arch(input: usize, hidden: usize, output: usize, max_agents: usize) -> Self {
        let mut lab = Self::new(max_agents);
        let input = input.clamp(1, crate::mind::MAX_DIM);
        let hidden = hidden.clamp(1, crate::mind::MAX_DIM);
        let output = output.clamp(1, crate::mind::MAX_DIM);
        let shape = (input as u64).rotate_left(21)
            ^ (hidden as u64).rotate_left(42)
            ^ (output as u64).rotate_left(11);
        let mut rng = StdRng::seed_from_u64(LAB_TEMPLATE_SEED ^ shape);
        if let Ok(template) = MindArtifact::random(input, hidden, output, false, &mut rng) {
            if let Ok(runtime) = MindRuntime::new(template.clone()) {
                lab.template = template;
                lab.cpu_template = runtime;
                lab.mind = None;
                lab.mind_init = false;
                lab.routes[K_MIND] = LabRoute::Cpu;
                lab.reasons[K_MIND] = None;
                lab.last_ms[K_MIND] = None;
            }
        }
        lab
    }

    /// Builder form of [`set_threshold`](Self::set_threshold).
    pub fn with_threshold(mut self, threshold: usize) -> Self {
        self.set_threshold(threshold);
        self
    }

    /// Change the minimum batch size routed to the GPU. `0` is treated as `1`.
    pub fn set_threshold(&mut self, threshold: usize) {
        self.threshold = threshold.max(1);
    }

    pub fn threshold(&self) -> usize {
        self.threshold
    }

    pub fn max_agents(&self) -> usize {
        self.max_agents
    }

    /// Override the world size used for wrapped distances. Ignored when
    /// `width`/`height` are not finite and positive.
    pub fn set_world(&mut self, width: f32, height: f32) {
        if width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0 {
            self.world = [width, height];
            // Force the perception context to be rebuilt with the new world.
            self.perception_dims = None;
        }
    }

    pub fn world(&self) -> [f32; 2] {
        self.world
    }

    /// Try to bring up the GPU path. Returns `true` when at least one kernel is
    /// live. On any failure the CPU reference stays authoritative and the
    /// reason is visible in [`status`](Self::status).
    pub fn enable(&mut self) -> bool {
        self.force_cpu = false;
        self.ensure_mind();
        self.ensure_shared();
        self.enabled()
    }

    /// Stop routing work to the GPU without dropping already-created devices.
    /// The next calls use the CPU references and report the reason.
    pub fn disable(&mut self) {
        self.force_cpu = true;
        for i in 0..N_KERNELS {
            self.routes[i] = LabRoute::Cpu;
            self.reasons[i] = Some("GPU path disabled by caller".to_string());
        }
    }

    /// Explicitly allow or forbid the GPU path.
    pub fn set_force_cpu(&mut self, force: bool) {
        if force {
            self.disable();
        } else {
            self.force_cpu = false;
        }
    }

    /// True when the bridge is not disabled and at least one kernel has a live
    /// GPU path. Before the first operation no kernel has been probed and this
    /// returns `false`; call [`enable`](Self::enable) to probe eagerly.
    pub fn enabled(&self) -> bool {
        if self.force_cpu {
            return false;
        }
        self.mind.as_ref().map(|m| m.is_gpu()).unwrap_or(false)
            || self
                .perception
                .as_ref()
                .map(|p| p.is_enabled())
                .unwrap_or(false)
            || self.evolver.is_enabled()
    }

    /// Adapter name reported by any wrapped kernel, when known.
    pub fn adapter(&self) -> Option<&str> {
        self.adapter.as_deref()
    }

    /// Batched mind inference: `n` agents, `n * LAB_SENSORS` observations
    /// (row-major). Missing observations are treated as zero sensors, exactly
    /// like the wrapped batch.
    pub fn infer(&mut self, observations: &[f32], n: usize) -> Vec<u16> {
        let start = Instant::now();

        // Fully disabled and never initialised: use the portable runtime only.
        if self.force_cpu && self.mind.is_none() {
            let actions = self.cpu_infer(observations, n);
            self.record(
                K_MIND,
                LabRoute::Cpu,
                Some("GPU path disabled by caller".to_string()),
                start,
            );
            return actions;
        }

        self.ensure_mind();
        let decision = self.gpu_decision(K_MIND, n);
        let wanted_gpu = decision.is_ok();

        let (actions, route, reason) = {
            let mind = self
                .mind
                .as_mut()
                .expect("ensure_mind creates the batch for a valid template");
            mind.set_force_cpu(!wanted_gpu);
            let actions = mind.infer(observations, n);
            mind.set_force_cpu(false);
            let route = match mind.last_route() {
                MindRoute::Gpu => LabRoute::Gpu,
                MindRoute::Cpu => LabRoute::Cpu,
            };
            let reason = if route.is_gpu() {
                None
            } else if wanted_gpu {
                mind.fallback_reason()
                    .map(str::to_string)
                    .or_else(|| Some("GPU mind execution failed; served by CPU".to_string()))
            } else {
                Some(decision.err().unwrap_or_default())
            };
            (actions, route, reason)
        };

        self.record(K_MIND, route, reason, start);
        actions
    }

    /// Nearest positive cell for every position, over the whole `grid_w x
    /// grid_h` grid. By default the world is exactly `grid_w x grid_h` world
    /// units (1x1 cells); use [`set_world`](Self::set_world) for another scale.
    ///
    /// Returns one [`NearestHit`] per position, in input order.
    pub fn nearest(
        &mut self,
        grid: &[f32],
        grid_w: usize,
        grid_h: usize,
        positions: &[[f32; 2]],
        radius: f32,
    ) -> Vec<NearestHit> {
        let start = Instant::now();
        self.ensure_perception(grid_w, grid_h);
        let decision = self.gpu_decision(K_NEAREST, positions.len());

        if decision.is_ok() {
            let (hits, route, reason) = {
                let perception = self
                    .perception
                    .as_mut()
                    .expect("ensure_perception creates the context");
                let hits = perception.nearest_within(grid, positions, radius);
                let route = match perception.last_route() {
                    QueryRoute::Gpu => LabRoute::Gpu,
                    QueryRoute::Cpu => LabRoute::Cpu,
                };
                let reason = if route.is_gpu() {
                    None
                } else {
                    perception
                        .fallback_reason()
                        .map(str::to_string)
                        .or_else(|| Some("GPU nearest query failed; served by CPU".to_string()))
                };
                (hits, route, reason)
            };
            self.record(K_NEAREST, route, reason, start);
            return hits;
        }

        let hits = gpu_perception::nearest_cpu(
            self.world[0],
            self.world[1],
            grid_w,
            grid_h,
            grid,
            positions,
            radius,
        );
        let reason = Some(decision.err().unwrap_or_default());
        self.record(K_NEAREST, LabRoute::Cpu, reason, start);
        hits
    }

    /// Count *other* positions within `radius` for every position.
    ///
    /// Uses the world set by [`set_world`](Self::set_world) (or `grid_w x
    /// grid_h` from the most recent [`nearest`](Self::nearest) call).
    pub fn neighbour_counts(&mut self, positions: &[[f32; 2]], radius: f32) -> Vec<u32> {
        let start = Instant::now();
        let (grid_w, grid_h) = self.grid;
        self.ensure_perception(grid_w, grid_h);
        let decision = self.gpu_decision(K_NEIGHBOURS, positions.len());

        if decision.is_ok() {
            let (counts, route, reason) = {
                let perception = self
                    .perception
                    .as_mut()
                    .expect("ensure_perception creates the context");
                let counts = perception.neighbour_counts(positions, radius);
                let route = match perception.last_route() {
                    QueryRoute::Gpu => LabRoute::Gpu,
                    QueryRoute::Cpu => LabRoute::Cpu,
                };
                let reason = if route.is_gpu() {
                    None
                } else {
                    perception
                        .fallback_reason()
                        .map(str::to_string)
                        .or_else(|| Some("GPU neighbour query failed; served by CPU".to_string()))
                };
                (counts, route, reason)
            };
            self.record(K_NEIGHBOURS, route, reason, start);
            return counts;
        }

        let counts =
            gpu_perception::neighbour_counts_cpu(self.world[0], self.world[1], positions, radius);
        let reason = Some(decision.err().unwrap_or_default());
        self.record(K_NEIGHBOURS, LabRoute::Cpu, reason, start);
        counts
    }

    /// Upload a flat block of per-agent mind weights (`n * params` values) for
    /// subsequent [`infer_genomes`](Self::infer_genomes) calls.
    ///
    /// Returns the number of agent weights accepted (0 when the mind kernel is
    /// unavailable or the block does not match the template shape). The upload
    /// is sanitised into `[-WEIGHT_LIMIT, WEIGHT_LIMIT]`, exactly like the
    /// wrapped [`GpuMindBatch`].
    pub fn upload_genomes(&mut self, flat: &[f32]) -> usize {
        self.ensure_mind();
        let reason = match self.mind.as_mut() {
            Some(mind) => match mind.upload_weights(flat) {
                Ok(n) => return n,
                Err(e) => Some(e.to_string()),
            },
            None => self.reasons[K_MIND]
                .clone()
                .or_else(|| Some("GPU mind kernel unavailable".to_string())),
        };
        self.reasons[K_MIND] = reason;
        0
    }

    /// Batched inference over weights previously uploaded with
    /// [`upload_genomes`](Self::upload_genomes).
    ///
    /// Unlike [`infer`](Self::infer) this always creates the mind batch, because
    /// per-agent weights only exist on the batched path. Routing (threshold,
    /// caps, unavailable device) and the automatic CPU fallback are identical.
    pub fn infer_genomes(&mut self, observations: &[f32], n: usize) -> Vec<u16> {
        self.ensure_mind();
        self.infer(observations, n)
    }

    /// Route of the most recent mind call (`Cpu` before the first call).
    pub fn last_mind_route(&self) -> LabRoute {
        self.routes[K_MIND]
    }

    /// True when the mind kernel has a live GPU path for the current caps.
    pub fn mind_available(&self) -> bool {
        self.mind.as_ref().map(|m| m.is_gpu()).unwrap_or(false)
    }

    /// Mutate `weights` in place as one flat genome. Delegates to the evolution
    /// kernel; the output is bit-identical on both routes.
    pub fn mutate(&mut self, weights: &mut [f32], rate: f32, seed: u64) {
        let start = Instant::now();
        self.ensure_evolve();
        let decision = self.gpu_decision(K_EVOLVE, weights.len());

        if decision.is_ok() {
            let (route, reason) = {
                self.evolver.mutate(weights, rate, seed);
                let route = if self.evolver.last_route == gpu_evolution::EvolveRoute::Gpu {
                    LabRoute::Gpu
                } else {
                    LabRoute::Cpu
                };
                let reason = if route.is_gpu() {
                    None
                } else {
                    self.evolver
                        .last_fallback_reason
                        .clone()
                        .or_else(|| Some("GPU mutation failed; served by CPU".to_string()))
                };
                (route, reason)
            };
            self.record(K_EVOLVE, route, reason, start);
            return;
        }

        gpu_evolution::mutate_cpu(weights, rate, seed);
        let reason = Some(decision.err().unwrap_or_default());
        self.record(K_EVOLVE, LabRoute::Cpu, reason, start);
    }

    /// Snapshot of every kernel's route, fallback reason and last duration.
    pub fn status(&self) -> LabGpuStatus {
        let available = [
            self.mind.as_ref().map(|m| m.is_gpu()).unwrap_or(false),
            self.perception
                .as_ref()
                .map(|p| p.is_enabled())
                .unwrap_or(false),
            self.perception
                .as_ref()
                .map(|p| p.is_enabled())
                .unwrap_or(false),
            self.evolver.is_enabled(),
        ];

        let mut kernels = Vec::with_capacity(N_KERNELS);
        for i in 0..N_KERNELS {
            let reason = self.reasons[i].clone().or_else(|| {
                if self.last_ms[i].is_none() {
                    Some(if available[i] {
                        "initialised, not used yet".to_string()
                    } else {
                        "not initialised".to_string()
                    })
                } else {
                    None
                }
            });
            kernels.push(KernelStatus {
                name: KERNEL_NAMES[i],
                route: self.routes[i],
                available: available[i],
                last_ms: self.last_ms[i],
                reason,
            });
        }

        LabGpuStatus {
            enabled: self.enabled(),
            threshold: self.threshold,
            max_agents: self.max_agents,
            adapter: self.adapter.clone(),
            shared_caps: self.shared_caps.clone(),
            shared_reason: self.shared_reason.clone(),
            kernels,
        }
    }

    // ------------------------------------------------------------------
    // Internals
    // ------------------------------------------------------------------

    fn cpu_infer(&mut self, observations: &[f32], n: usize) -> Vec<u16> {
        let n = n.min(self.max_agents);
        let input = self.template.input;
        let mut actions = Vec::with_capacity(n);
        for agent in 0..n {
            let base = agent * input;
            let sensors: Vec<f32> = (0..input)
                .map(|k| observations.get(base + k).copied().unwrap_or(0.0))
                .collect();
            actions.push(
                self.cpu_template
                    .observe(&LabObservation::new(sensors))
                    .index,
            );
        }
        actions
    }

    fn ensure_mind(&mut self) {
        if self.mind_init {
            return;
        }
        self.mind_init = true;
        match GpuMindBatch::new(&self.template, self.max_agents) {
            Ok(batch) => {
                if self.adapter.is_none() {
                    self.adapter = batch.adapter().map(str::to_string);
                }
                self.reasons[K_MIND] = batch.fallback_reason().map(str::to_string);
                self.mind = Some(batch);
            }
            Err(e) => {
                self.reasons[K_MIND] = Some(e.to_string());
            }
        }
    }

    fn ensure_perception(&mut self, grid_w: usize, grid_h: usize) {
        let grid_w = grid_w.max(1);
        let grid_h = grid_h.max(1);
        let dims = (self.world[0], self.world[1], grid_w, grid_h);
        if self.perception_dims != Some(dims) {
            self.grid = (grid_w, grid_h);
            self.perception = Some(GpuPerception::new(
                self.world[0],
                self.world[1],
                grid_w,
                grid_h,
            ));
            self.perception_dims = Some(dims);
            self.reasons[K_NEAREST] = Some("not initialised".to_string());
            self.reasons[K_NEIGHBOURS] = Some("not initialised".to_string());
        }

        if self.force_cpu {
            self.reasons[K_NEAREST] = Some("GPU path disabled by caller".to_string());
            return;
        }

        if let Some(perception) = self.perception.as_mut() {
            if !perception.is_enabled() {
                if perception.enable() {
                    if self.adapter.is_none() {
                        self.adapter = perception.adapter().map(str::to_string);
                    }
                    self.reasons[K_NEAREST] = None;
                } else {
                    self.reasons[K_NEAREST] = perception.fallback_reason().map(str::to_string);
                }
            }
        }
    }

    fn ensure_evolve(&mut self) {
        if self.evolve_init {
            return;
        }
        if self.force_cpu {
            self.reasons[K_EVOLVE] = Some("GPU path disabled by caller".to_string());
            return;
        }
        self.evolve_init = true;
        let info = self.evolver.enable();
        if info.enabled {
            if self.adapter.is_none() {
                self.adapter = info.adapter.clone();
            }
            self.reasons[K_EVOLVE] = None;
        } else {
            self.reasons[K_EVOLVE] = info
                .reason
                .clone()
                .or_else(|| Some("GPU evolution kernel unavailable".to_string()));
        }
    }

    fn ensure_shared(&mut self) {
        if self.shared_init {
            return;
        }
        self.shared_init = true;
        match self.shared.init() {
            Ok(caps) => {
                if self.adapter.is_none() {
                    self.adapter = Some(caps.adapter.clone());
                }
                self.shared_caps = Some(caps);
                self.shared_reason = None;
            }
            Err(e) => {
                self.shared_reason = Some(e.reason());
            }
        }
    }

    /// Decide whether `kernel` may run on the GPU for a batch of `n` elements.
    /// `Ok(())` means "route to GPU", `Err(reason)` means "use the CPU".
    fn gpu_decision(&mut self, kernel: usize, n: usize) -> Result<(), String> {
        if self.force_cpu {
            return Err("GPU path disabled by caller".to_string());
        }
        if n == 0 {
            return Err("empty batch stays on the CPU".to_string());
        }
        if n < self.threshold {
            return Err(format!(
                "batch of {n} is below the GPU threshold of {}",
                self.threshold
            ));
        }

        match kernel {
            K_MIND => {
                self.ensure_mind();
                match self.mind.as_ref() {
                    Some(mind) if !mind.is_gpu() => Err(mind
                        .fallback_reason()
                        .unwrap_or("GPU mind kernel unavailable")
                        .to_string()),
                    Some(mind) if n > mind.max_batch() => Err(format!(
                        "batch of {n} exceeds the GPU mind request cap of {}",
                        mind.max_batch()
                    )),
                    // Requests above `batch_cap` stay on the GPU: the wrapped
                    // batch splits them into chunked dispatches.
                    Some(_) => Ok(()),
                    None => Err(self.reasons[K_MIND]
                        .clone()
                        .unwrap_or_else(|| "GPU mind kernel unavailable".to_string())),
                }
            }
            K_NEAREST | K_NEIGHBOURS => {
                let (grid_w, grid_h) = self.grid;
                match self.perception.as_ref() {
                    Some(perception) if !perception.is_enabled() => Err(perception
                        .fallback_reason()
                        .unwrap_or("GPU perception kernel unavailable")
                        .to_string()),
                    Some(_) if !gpu_perception::fits_caps(n, grid_w, grid_h) => Err(format!(
                        "query of {n} agents on a {grid_w}x{grid_h} grid exceeds the GPU caps \
                         (agents <= {}, grid <= {}x{})",
                        gpu_perception::MAX_AGENTS,
                        gpu_perception::MAX_GRID_W,
                        gpu_perception::MAX_GRID_H
                    )),
                    Some(_) => Ok(()),
                    None => Err("GPU perception kernel is not initialised".to_string()),
                }
            }
            K_EVOLVE => {
                self.ensure_evolve();
                if !self.evolver.is_enabled() {
                    return Err(self.reasons[K_EVOLVE]
                        .clone()
                        .or_else(|| self.evolver.info().reason)
                        .unwrap_or_else(|| "GPU evolution kernel unavailable".to_string()));
                }
                if !gpu_evolution::genes_fit_gpu(n) {
                    return Err(format!(
                        "gene batch of {n} exceeds the GPU cap of {}",
                        gpu_evolution::MAX_GENES
                    ));
                }
                if n < gpu_evolution::GPU_MIN_GENES {
                    return Err(format!(
                        "gene batch of {n} is below the evolve GPU minimum of {}",
                        gpu_evolution::GPU_MIN_GENES
                    ));
                }
                Ok(())
            }
            _ => Err("unknown kernel".to_string()),
        }
    }

    fn record(&mut self, kernel: usize, route: LabRoute, reason: Option<String>, start: Instant) {
        self.routes[kernel] = route;
        self.reasons[kernel] = reason;
        self.last_ms[kernel] = Some(start.elapsed().as_secs_f64() * 1000.0);
    }
}

// ---------------------------------------------------------------------------
// Tests and benchmark
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn observations(n: usize) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(0x0B5E_0001);
        (0..n * LAB_SENSORS)
            .map(|_| rng.gen_range(-2.0f32..2.0))
            .collect()
    }

    fn positions(n: usize, width: f32, height: f32) -> Vec<[f32; 2]> {
        let mut rng = StdRng::seed_from_u64(0x0B5E_0002);
        (0..n)
            .map(|_| [rng.gen_range(0.0..width), rng.gen_range(0.0..height)])
            .collect()
    }

    fn grid(cells: usize, density: f32) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(0x0B5E_0003);
        (0..cells)
            .map(|_| {
                if rng.gen_bool(density as f64) {
                    rng.gen_range(0.1..4.0)
                } else {
                    0.0
                }
            })
            .collect()
    }

    fn weights(n: usize) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(0x0B5E_0004);
        (0..n).map(|_| rng.gen_range(-1.0f32..1.0)).collect()
    }

    fn assert_nearest_parity(got: &[NearestHit], want: &[NearestHit]) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want.iter()) {
            assert_eq!(g.found, w.found, "found flag must match the CPU reference");
            if !w.found {
                continue;
            }
            assert_eq!(g.cell, w.cell, "winning cell must match the CPU reference");
            let tol = gpu_perception::PARITY_TOLERANCE;
            assert!(
                (g.distance - w.distance).abs() <= tol
                    && (g.dx - w.dx).abs() <= tol
                    && (g.dy - w.dy).abs() <= tol,
                "nearest parity failed: gpu={g:?} cpu={w:?}"
            );
        }
    }

    #[test]
    fn lab_gpu_route_selection_by_batch_size() {
        let mut lab = LabGpu::new(2048);
        lab.set_threshold(64);
        let ready = lab.enable();

        let obs = observations(256);
        let small = lab.infer(&obs, 8);
        assert_eq!(small.len(), 8);
        let status = lab.status();
        assert_eq!(status.kernels[K_MIND].route, LabRoute::Cpu);
        let reason = status.kernels[K_MIND].reason.clone().unwrap_or_default();
        assert!(
            reason.contains("threshold"),
            "small batch must report the threshold: {reason}"
        );

        let big = lab.infer(&obs, 256);
        assert_eq!(big.len(), 256);
        let status = lab.status();
        if status.kernels[K_MIND].available {
            assert_eq!(status.kernels[K_MIND].route, LabRoute::Gpu);
        } else {
            assert_eq!(status.kernels[K_MIND].route, LabRoute::Cpu);
            assert!(status.kernels[K_MIND].reason.is_some());
        }

        // Perception: same rule, applied to both spatial kernels.
        lab.set_world(640.0, 480.0);
        let grid = grid(64 * 48, 0.08);
        let small_pos = positions(8, 640.0, 480.0);
        let big_pos = positions(512, 640.0, 480.0);

        let hits = lab.nearest(&grid, 64, 48, &small_pos, 300.0);
        assert_eq!(hits.len(), small_pos.len());
        let status = lab.status();
        assert_eq!(status.kernels[K_NEAREST].route, LabRoute::Cpu);
        assert!(status.kernels[K_NEAREST]
            .reason
            .as_deref()
            .unwrap_or_default()
            .contains("threshold"));

        let hits = lab.nearest(&grid, 64, 48, &big_pos, 300.0);
        assert_eq!(hits.len(), big_pos.len());
        let status = lab.status();
        if status.kernels[K_NEAREST].available {
            assert_eq!(status.kernels[K_NEAREST].route, LabRoute::Gpu);
        } else {
            assert_eq!(status.kernels[K_NEAREST].route, LabRoute::Cpu);
        }

        let counts = lab.neighbour_counts(&small_pos, 40.0);
        assert_eq!(counts.len(), small_pos.len());
        assert_eq!(lab.status().kernels[K_NEIGHBOURS].route, LabRoute::Cpu);
        let counts = lab.neighbour_counts(&big_pos, 40.0);
        assert_eq!(counts.len(), big_pos.len());
        let status = lab.status();
        if status.kernels[K_NEIGHBOURS].available {
            assert_eq!(status.kernels[K_NEIGHBOURS].route, LabRoute::Gpu);
        }

        // Evolution: threshold first, then the kernel's own gene floor.
        let mut small_weights = weights(32);
        lab.mutate(&mut small_weights, 0.1, 7);
        assert_eq!(lab.status().kernels[K_EVOLVE].route, LabRoute::Cpu);
        assert!(lab.status().kernels[K_EVOLVE]
            .reason
            .as_deref()
            .unwrap_or_default()
            .contains("threshold"));

        let mut big_weights = weights(gpu_evolution::GPU_MIN_GENES);
        lab.mutate(&mut big_weights, 0.1, 7);
        let status = lab.status();
        if status.kernels[K_EVOLVE].available {
            assert_eq!(status.kernels[K_EVOLVE].route, LabRoute::Gpu);
        } else {
            assert_eq!(status.kernels[K_EVOLVE].route, LabRoute::Cpu);
        }

        eprintln!("[lab-gpu] enabled={ready} status: {}", lab.status());
    }

    #[test]
    fn lab_gpu_fallback_when_disabled() {
        let mut lab = LabGpu::new(512);
        lab.set_threshold(16);
        lab.set_world(320.0, 320.0);
        lab.disable();
        assert!(!lab.enabled());

        let obs = observations(64);
        let got = lab.infer(&obs, 64);
        assert_eq!(got.len(), 64);
        let status = lab.status();
        assert_eq!(status.enabled, false);
        assert_eq!(status.kernels[K_MIND].route, LabRoute::Cpu);
        assert!(status.kernels[K_MIND]
            .reason
            .as_deref()
            .unwrap_or_default()
            .contains("disabled"));

        let grid = grid(32 * 32, 0.1);
        let pos = positions(64, 320.0, 320.0);
        assert_eq!(lab.nearest(&grid, 32, 32, &pos, 200.0).len(), pos.len());
        assert_eq!(lab.neighbour_counts(&pos, 30.0).len(), pos.len());
        let mut w = weights(1_024);
        lab.mutate(&mut w, 0.05, 11);

        let status = lab.status();
        for kernel in [K_NEAREST, K_NEIGHBOURS, K_EVOLVE] {
            assert_eq!(status.kernels[kernel].route, LabRoute::Cpu);
            assert!(status.kernels[kernel]
                .reason
                .as_deref()
                .unwrap_or_default()
                .contains("disabled"));
        }

        // Disabling after a successful enable must also fall back cleanly.
        let _ = lab.enable();
        lab.disable();
        let obs = observations(128);
        assert_eq!(lab.infer(&obs, 128).len(), 128);
        assert_eq!(lab.status().kernels[K_MIND].route, LabRoute::Cpu);
    }

    #[test]
    fn lab_gpu_parity_small_and_big_batches() {
        let mut lab = LabGpu::new(2048);
        lab.set_threshold(1);
        lab.set_world(640.0, 480.0);

        let obs = observations(300);
        let grid = grid(64 * 48, 0.08);
        let pos = positions(300, 640.0, 480.0);
        let mut cpu_weights = weights(gpu_evolution::GPU_MIN_GENES);

        // CPU reference through the bridge's own routing.
        lab.set_force_cpu(true);
        let cpu_small = lab.infer(&obs, 32);
        let cpu_big = lab.infer(&obs, 300);
        let cpu_hits = lab.nearest(&grid, 64, 48, &pos, 300.0);
        let cpu_counts = lab.neighbour_counts(&pos, 40.0);
        lab.mutate(&mut cpu_weights, 0.05, 99);
        assert_eq!(cpu_small.len(), 32);
        assert_eq!(cpu_big.len(), 300);

        lab.set_force_cpu(false);
        if !lab.enable() {
            eprintln!(
                "[lab-gpu] parity skipped without an adapter: {}",
                lab.status()
            );
            return;
        }

        assert_eq!(lab.infer(&obs, 32), cpu_small, "small-batch action parity");
        assert_eq!(lab.infer(&obs, 300), cpu_big, "big-batch action parity");

        let gpu_hits = lab.nearest(&grid, 64, 48, &pos, 300.0);
        assert_nearest_parity(&gpu_hits, &cpu_hits);
        assert_eq!(
            lab.neighbour_counts(&pos, 40.0),
            cpu_counts,
            "neighbour counts must match the CPU reference exactly"
        );

        let mut gpu_weights = weights(gpu_evolution::GPU_MIN_GENES);
        lab.mutate(&mut gpu_weights, 0.05, 99);
        assert_eq!(gpu_weights, cpu_weights, "mutation must be bit-identical");

        eprintln!("[lab-gpu] parity ok; {}", lab.status());
    }

    #[test]
    fn lab_gpu_100k_request_cap_and_cpu_fallback() {
        let agents = 100_000;
        let mut lab = LabGpu::new(agents);
        assert_eq!(lab.max_agents(), agents);
        lab.set_threshold(1);
        lab.disable();

        let obs = observations(agents.min(1_000));
        // The disabled path uses the reusable CPU template, not a per-agent
        // runtime, so a 100k request stays bounded and does not truncate.
        let actions = lab.infer(&obs, agents);
        assert_eq!(actions.len(), agents);
        let status = lab.status();
        assert_eq!(status.max_agents, agents);
        assert_eq!(status.kernels[K_MIND].route, LabRoute::Cpu);
        assert!(status.kernels[K_MIND]
            .reason
            .as_deref()
            .unwrap_or_default()
            .contains("disabled"));

        // Uploading 100k flat genomes is accepted (the GPU path chunks them;
        // the CPU path keeps them for fallback parity).
        let params = crate::mind::params_len(LAB_SENSORS, LAB_HIDDEN, LAB_ACTIONS, false).unwrap();
        let flat: Vec<f32> = (0..agents * params)
            .map(|i| ((i as u32).wrapping_mul(2_654_435_761) >> 8) as f32 / 8_388_608.0 - 0.5)
            .collect();
        assert_eq!(lab.upload_genomes(&flat), agents);
    }

    #[test]
    #[ignore = "100k-agent benchmark; run with --ignored --nocapture"]
    fn lab_gpu_bench_100k_mind_and_evolution() {
        const AGENTS: usize = 100_000;
        let params = crate::mind::params_len(LAB_SENSORS, LAB_HIDDEN, LAB_ACTIONS, false).unwrap();
        let genes = AGENTS * params;
        let mut lab = LabGpu::new(AGENTS);
        lab.set_threshold(1);

        let mut rng = StdRng::seed_from_u64(0x100_000);
        let weights: Vec<f32> = (0..genes).map(|_| rng.gen_range(-1.5f32..1.5)).collect();
        assert_eq!(lab.upload_genomes(&weights), AGENTS);
        let obs = observations(AGENTS);
        let adapter = lab.adapter().unwrap_or("none").to_string();
        let init_reason = lab
            .status()
            .kernels
            .iter()
            .find(|k| k.name == "mind")
            .and_then(|k| k.reason.clone());
        eprintln!(
            "[lab-gpu-100k] adapter={adapter} agents={AGENTS} sensors={LAB_SENSORS} \
             hidden={LAB_HIDDEN} actions={LAB_ACTIONS} genes={genes} mind_reason={init_reason:?}"
        );

        lab.set_force_cpu(true);
        let t = Instant::now();
        let cpu_actions = lab.infer(&obs, AGENTS);
        let cpu_ms = t.elapsed().as_secs_f64() * 1000.0;

        lab.set_force_cpu(false);
        if !lab.enable() {
            eprintln!(
                "[lab-gpu-100k] gpu=unavailable; cpu mind={cpu_ms:.3}ms status={}",
                lab.status()
            );
            return;
        }
        // Warm the device, pipeline and resident weight chunks; the timed call
        // measures the steady state where a population's minds are stable.
        let _ = lab.infer(&obs, AGENTS);
        let t = Instant::now();
        let gpu_actions = lab.infer(&obs, AGENTS);
        let gpu_ms = t.elapsed().as_secs_f64() * 1000.0;
        let mind_route = lab.last_mind_route();
        if mind_route != LabRoute::Gpu {
            eprintln!(
                "[lab-gpu-100k] mind fell back: {} (cpu={cpu_ms:.3}ms gpu={gpu_ms:.3}ms)",
                lab.status()
            );
            return;
        }
        assert_eq!(gpu_actions.len(), AGENTS);

        // Sample parity (including the ends); full output is 100k actions.
        for &agent in [0usize, 1, AGENTS / 2, AGENTS - 2, AGENTS - 1].iter() {
            assert_eq!(gpu_actions[agent], cpu_actions[agent], "agent {agent}");
        }
        let mut sample_mismatches = 0usize;
        for agent in (0..AGENTS).step_by(9_973) {
            if gpu_actions[agent] != cpu_actions[agent] {
                sample_mismatches += 1;
            }
        }
        eprintln!(
            "[lab-gpu-100k] op=mind route={mind_route} cpu={cpu_ms:.3}ms gpu={gpu_ms:.3}ms \
             speedup={:.2}x sample_mismatches={sample_mismatches}",
            cpu_ms / gpu_ms.max(1e-9)
        );

        // Evolution on the same 100k-agent weight block (17.2M genes at the
        // default 16x8x4 shape), CPU vs chunked GPU.
        let seed = 0x100_0000_5eed;
        let rate = 0.1f32;
        let mut cpu_weights = weights.clone();
        lab.set_force_cpu(true);
        let t = Instant::now();
        lab.mutate(&mut cpu_weights, rate, seed);
        let cpu_evo_ms = t.elapsed().as_secs_f64() * 1000.0;

        lab.set_force_cpu(false);
        let mut gpu_weights = weights.clone();
        // Warm the evolution device/pipelines/workspace outside the timed call.
        lab.mutate(&mut gpu_weights, rate, seed);
        gpu_weights.copy_from_slice(&weights);
        let t = Instant::now();
        lab.mutate(&mut gpu_weights, rate, seed);
        let gpu_evo_ms = t.elapsed().as_secs_f64() * 1000.0;
        let evolve_route = lab.status().kernels[K_EVOLVE].route;
        if evolve_route == LabRoute::Gpu {
            assert_eq!(gpu_weights, cpu_weights, "mutation must be bit-identical");
            eprintln!(
                "[lab-gpu-100k] op=mutate route={evolve_route} cpu={cpu_evo_ms:.3}ms \
                 gpu={gpu_evo_ms:.3}ms speedup={:.2}x",
                cpu_evo_ms / gpu_evo_ms.max(1e-9)
            );
        } else {
            eprintln!("[lab-gpu-100k] evolution fell back: {}", lab.status());
        }
    }

    #[test]
    fn lab_gpu_status_text() {
        let mut lab = LabGpu::new(128);
        lab.set_threshold(32);
        let _ = lab.enable();
        let obs = observations(64);
        let _ = lab.infer(&obs, 64);

        let status = lab.status();
        let text = status.to_string();
        assert!(text.starts_with("lab-gpu "), "unexpected status: {text}");
        assert!(text.contains("enabled="));
        assert!(text.contains("threshold=32"));
        assert!(text.contains("max_agents=128"));
        for name in KERNEL_NAMES {
            assert!(text.contains(name), "status must mention {name}: {text}");
        }
        assert!(text.contains("ms"), "status must report a duration: {text}");
        assert!(status.kernel("mind").is_some());
        assert!(status.kernel("nope").is_none());
    }

    #[test]
    #[ignore = "benchmark; run with --ignored --nocapture"]
    fn lab_gpu_bench_10k_agents() {
        const N: usize = 10_000;
        let mut lab = LabGpu::new(N);
        lab.set_threshold(1);
        lab.set_world(1024.0, 1024.0);
        let obs = observations(N);

        lab.set_force_cpu(true);
        let start = Instant::now();
        let cpu = lab.infer(&obs, N);
        let cpu_ms = start.elapsed().as_secs_f64() * 1000.0;

        if !lab.enable() {
            eprintln!(
                "[lab-gpu-bench] no adapter; 10k agents CPU={cpu_ms:.2}ms ({})",
                lab.status()
            );
            return;
        }

        let start = Instant::now();
        let gpu = lab.infer(&obs, N);
        let gpu_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(cpu, gpu, "10k-agent GPU run must match the CPU reference");
        eprintln!(
            "[lab-gpu-bench] 10k agents cpu={cpu_ms:.2}ms gpu={gpu_ms:.2}ms route={}",
            lab.status().kernels[K_MIND].route
        );
    }
}
