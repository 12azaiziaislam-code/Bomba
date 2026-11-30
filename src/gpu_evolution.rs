//! CUDA-style GPU evolution operators: mutation, uniform/two-point crossover,
//! and bounds clamping over flat arrays of genomes.
//!
//! The CPU reference kernel is always compiled and is the ground truth. The GPU
//! path is opt-in ([`GpuEvolver::enable`]) and every failure falls back to the
//! CPU kernel instead of panicking, mirroring `src/sim/gpu.rs`.
//!
//! # 100k agents: genome-aligned chunks
//!
//! A 100k-agent population at the default lab shape (8x16x5, 229 genes) is
//! 22.9M `f32` genes, larger than one bounded storage buffer. Calls therefore
//! split into genome-aligned chunks of at most [`MAX_CHUNK_GENES`] genes. The
//! genome index passed to the hash includes a per-chunk `genome_base`, so the
//! result is bit-identical to one big dispatch. Buffers are allocated once per
//! device and reused for every chunk and every call.
//!
//! # Determinism
//!
//! Mutation and crossover do **not** use `rand`. Each gene draws from a
//! stateless hash of `(seed, stream, domain, genome_index, gene_index)`:
//!
//! ```text
//! mix32(x):                       // murmur3-style 32-bit finalizer
//!     x ^= x >> 16; x *= 0x7feb352d
//!     x ^= x >> 15; x *= 0x846ca68b
//!     x ^= x >> 16
//!
//! key = fold(mix32, seed_lo, seed_hi,
//!            stream_lo + 0x9e3779b9, stream_hi * 0x85ebca6b,
//!            genome * 0xc2b2ae35, gene * 0x27d4eb2f, domain * 0xd1b54a35)
//! ```
//!
//! Every step is integer-only (`wrapping_mul`, `^`, `+`, `%`), so the WGSL
//! kernel and the Rust kernel are the same arithmetic on the same words.
//!
//! * Mutation probability is an integer threshold: a gene mutates when
//!   `key % 1_000_000 < (rate * 1_000_000) as u32`. No float RNG exists.
//! * The step is quantised to `2^-10`:
//!   `step = (key2 % 307 - 153) as f32 * 2^-10`, i.e. within `±0.15`. The
//!   product is exactly representable, so a fused multiply-add cannot change
//!   the rounding, and the final `w + step` / clamp are single IEEE-754 f32
//!   operations on both sides.
//! * Crossover selects genes with `key & 1`; two-point cuts are
//!   `key % (genes + 1)` on two independent hashes.
//!
//! Same seed/stream therefore produces bit-identical output on CPU and GPU for
//! finite inputs (and NaN is normalised to 0.0 on both sides).

/// Upper bound on the magnitude of any gene. Kept in lock-step with
/// [`crate::mind::WEIGHT_LIMIT`]; the shader hard-codes the same value.
pub const GENE_LIMIT: f32 = 3.0;
/// Largest single-gene mutation step. Kept in lock-step with
/// [`crate::mind::MAX_MUTATION_STEP`].
pub const MUTATION_STEP: f32 = 0.15;
/// Mutation step granularity: exactly `2^-10`. A power of two keeps
/// `steps * STEP_QUANTUM` exactly representable, so a driver-side fused
/// multiply-add cannot change the rounded result.
pub const STEP_QUANTUM: f32 = 1.0 / 1024.0;
/// Number of quanta in the positive step range: `153 * 2^-10 = 0.1494140625`,
/// just inside the ±0.15 bound.
pub const STEP_STEPS: u32 = 153;
/// Denominator of the per-gene probability check.
pub const PROB_UNITS: u32 = 1_000_000;

/// Domain tag for mutation draws.
pub const DOMAIN_MUTATION: u32 = 0;
/// Domain tag for crossover draws (keeps crossover independent of mutation).
pub const DOMAIN_CROSSOVER: u32 = 1;

/// Maximum total genes accepted by one [`GpuEvolver`] call. 64M genes is
/// 256 MiB of caller-owned `f32` data; the GPU itself never allocates more
/// than one [`MAX_CHUNK_GENES`] workspace. 100k default-shape agents use
/// 22.9M genes, comfortably inside this bound.
pub const MAX_GENES: usize = 64 * 1024 * 1024;

/// Maximum genes per dispatch. Each of the two gene buffers is 4 bytes per
/// gene, so the chunk workspace is bounded at 32 MiB per buffer (96 MiB total
/// for crossover, including readback).
pub const MAX_CHUNK_GENES: usize = 8 * 1024 * 1024;

/// Minimum gene count before a dispatch can beat the CPU kernel. Small genomes
/// (a handful of minds per birth) stay on the deterministic CPU path.
pub const GPU_MIN_GENES: usize = 65_536;

/// Which kernel served the most recent [`GpuEvolver`] request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EvolveRoute {
    #[default]
    Cpu,
    Gpu,
}

/// Crossover strategy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CrossoverMode {
    /// Every gene independently comes from parent A (`key & 1 == 0`) or B.
    #[default]
    Uniform,
    /// Per genome, a single contiguous middle segment comes from parent B and
    /// the two flanking segments from parent A.
    TwoPoint,
}

impl CrossoverMode {
    pub fn as_u32(self) -> u32 {
        match self {
            CrossoverMode::Uniform => 0,
            CrossoverMode::TwoPoint => 1,
        }
    }
}

/// Adapter/capability summary for the evolution kernels.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EvolveInfo {
    /// Whether this binary was compiled with the `gpu` feature.
    pub feature_compiled: bool,
    /// Whether a usable adapter was detected.
    pub available: bool,
    /// Whether this evolver currently routes work to the GPU.
    pub enabled: bool,
    pub adapter: Option<String>,
    pub backend: Option<String>,
    pub device_type: Option<String>,
    pub max_genes: usize,
    /// Human-readable blocker when the GPU path is unavailable.
    pub reason: Option<String>,
}

impl EvolveInfo {
    fn cpu_only(reason: impl Into<String>) -> Self {
        Self {
            feature_compiled: false,
            available: false,
            enabled: false,
            max_genes: MAX_GENES,
            reason: Some(reason.into()),
            ..Default::default()
        }
    }
}

/// Why a GPU evolution request could not be served. Diagnostic only: the public
/// API degrades to CPU and still returns a correct result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvolveGpuError {
    FeatureNotCompiled,
    NoAdapter,
    Init(String),
    BatchTooLarge { genes: usize },
    Execution(String),
}

impl std::fmt::Display for EvolveGpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EvolveGpuError::FeatureNotCompiled => write!(f, "built without the `gpu` feature"),
            EvolveGpuError::NoAdapter => write!(f, "no suitable GPU adapter found"),
            EvolveGpuError::Init(e) => write!(f, "GPU initialization failed: {e}"),
            EvolveGpuError::BatchTooLarge { genes } => {
                write!(f, "gene batch {genes} exceeds the GPU cap of {MAX_GENES}")
            }
            EvolveGpuError::Execution(e) => write!(f, "GPU execution failed: {e}"),
        }
    }
}

/// True when a gene batch fits the bounded GPU buffers.
pub fn genes_fit_gpu(genes: usize) -> bool {
    genes > 0 && genes <= MAX_GENES
}

/// True when a batch is large enough that a GPU dispatch is worthwhile.
pub fn worth_gpu(genes: usize) -> bool {
    genes >= GPU_MIN_GENES && genes_fit_gpu(genes)
}

/// Largest genome-aligned chunk for `genes_per_genome`.
///
/// The result is a multiple of `genes_per_genome` (except that one genome
/// larger than [`MAX_CHUNK_GENES`] is allowed as a single chunk), so a chunk
/// never splits a genome and the shader's `genome_base` correction is exact.
pub fn chunk_len(genes_per_genome: usize) -> usize {
    let gpg = genes_per_genome.max(1);
    (MAX_CHUNK_GENES / gpg).max(1) * gpg
}

/// Number of genome-aligned dispatches for `genes` genes (0 when empty).
pub fn chunk_count(genes: usize, genes_per_genome: usize) -> usize {
    if genes == 0 {
        0
    } else {
        genes.div_ceil(chunk_len(genes_per_genome))
    }
}

// ---------------------------------------------------------------------------
// Hash-based RNG shared by CPU and GPU
// ---------------------------------------------------------------------------

/// 32-bit blend/finalizer. Integer-only, so WGSL and Rust agree bit-for-bit.
pub fn mix32(x: u32) -> u32 {
    let mut h = x;
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    h
}

/// Stateless per-gene key. `domain` separates mutation from crossover draws and
/// `stream` lets a caller run independent evolving lineages from one seed.
pub fn gene_key(seed: u64, stream: u64, domain: u32, genome: u32, gene: u32) -> u32 {
    let mut h = seed as u32;
    h = mix32(h ^ (seed >> 32) as u32);
    h = mix32(h ^ (stream as u32).wrapping_add(0x9e37_79b9));
    h = mix32(h ^ ((stream >> 32) as u32).wrapping_mul(0x85eb_ca6b));
    h = mix32(h ^ genome.wrapping_mul(0xc2b2_ae35));
    h = mix32(h ^ gene.wrapping_mul(0x27d4_eb2f));
    mix32(h ^ domain.wrapping_mul(0xd1b5_4a35))
}

/// Map a mutation rate to the integer threshold used by the kernels.
pub fn mutation_threshold(rate: f32) -> u32 {
    if rate.is_nan() {
        return 0;
    }
    (rate.clamp(0.0, 1.0) * PROB_UNITS as f32) as u32
}

/// Normalise one gene: NaN becomes 0.0, everything else is clamped to
/// `[-GENE_LIMIT, GENE_LIMIT]` (infinities clamp to the bound).
pub fn sanitize_gene(x: f32) -> f32 {
    if x != x {
        0.0
    } else {
        x.clamp(-GENE_LIMIT, GENE_LIMIT)
    }
}

/// Mutation step for a gene, quantised to [`STEP_QUANTUM`] inside ±0.15.
fn mutation_step(key: u32) -> f32 {
    let k2 = mix32(key ^ 0x68bc_21eb);
    ((k2 % (2 * STEP_STEPS + 1)) as i32 - STEP_STEPS as i32) as f32 * STEP_QUANTUM
}
// ---------------------------------------------------------------------------
// CPU reference kernels
// ---------------------------------------------------------------------------

/// In-place mutation of `weights` as one genome.
pub fn mutate_cpu(weights: &mut [f32], rate: f32, seed: u64) {
    let genes = weights.len();
    mutate_genomes_cpu(weights, genes, rate, seed);
}

/// In-place mutation of `weights` as `genomes = len / genes_per_genome` rows.
pub fn mutate_genomes_cpu(weights: &mut [f32], genes_per_genome: usize, rate: f32, seed: u64) {
    mutate_genomes_stream_cpu(weights, genes_per_genome, rate, seed, 0);
}

/// In-place mutation with an explicit RNG stream.
pub fn mutate_genomes_stream_cpu(
    weights: &mut [f32],
    genes_per_genome: usize,
    rate: f32,
    seed: u64,
    stream: u64,
) {
    let row = genes_per_genome.max(1);
    let threshold = mutation_threshold(rate);
    for (i, w) in weights.iter_mut().enumerate() {
        let genome = (i / row) as u32;
        let gene = (i % row) as u32;
        let key = gene_key(seed, stream, DOMAIN_MUTATION, genome, gene);
        let mut out = sanitize_gene(*w);
        if key % PROB_UNITS < threshold {
            out = sanitize_gene(*w + mutation_step(key));
        }
        *w = out;
    }
}

/// Per-gene crossover decision shared by CPU and shader.
fn crossover_takes_a(
    mode: CrossoverMode,
    key: u32,
    cut_key: u32,
    gene: u32,
    genes_per_genome: usize,
) -> bool {
    match mode {
        CrossoverMode::Uniform => key & 1 == 0,
        CrossoverMode::TwoPoint => {
            let g = genes_per_genome.max(1) as u32;
            let c1 = cut_key % (g + 1);
            let c2 = mix32(cut_key ^ 0x68bc_21eb) % (g + 1);
            let (lo, hi) = if c1 <= c2 { (c1, c2) } else { (c2, c1) };
            gene < lo || gene >= hi
        }
    }
}

/// Crossover of one genome pair (uniform).
pub fn crossover_cpu(a: &[f32], b: &[f32], seed: u64) -> Vec<f32> {
    let genes = a.len().min(b.len());
    crossover_batch_cpu(a, b, genes, CrossoverMode::Uniform, seed)
}

/// Crossover of one genome pair (two-point by default).
pub fn crossover_two_point_cpu(a: &[f32], b: &[f32], seed: u64) -> Vec<f32> {
    let genes = a.len().min(b.len());
    crossover_batch_cpu(a, b, genes, CrossoverMode::TwoPoint, seed)
}

/// Batch crossover: `a` and `b` are flat arrays of `genes_per_genome`-sized
/// genomes; the child of genome `g` only reads parents `g`.
pub fn crossover_batch_cpu(
    a: &[f32],
    b: &[f32],
    genes_per_genome: usize,
    mode: CrossoverMode,
    seed: u64,
) -> Vec<f32> {
    crossover_batch_stream_cpu(a, b, genes_per_genome, mode, seed, 0)
}

/// Batch crossover with an explicit RNG stream.
pub fn crossover_batch_stream_cpu(
    a: &[f32],
    b: &[f32],
    genes_per_genome: usize,
    mode: CrossoverMode,
    seed: u64,
    stream: u64,
) -> Vec<f32> {
    let n = a.len().min(b.len());
    let row = genes_per_genome.max(1);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let genome = (i / row) as u32;
        let gene = (i % row) as u32;
        let key = gene_key(seed, stream, DOMAIN_CROSSOVER, genome, gene);
        let cut_key = gene_key(seed, stream, DOMAIN_CROSSOVER, genome, u32::MAX);
        let take_a = crossover_takes_a(mode, key, cut_key, gene, row);
        out.push(sanitize_gene(if take_a { a[i] } else { b[i] }));
    }
    out
}

/// One genome pair at an explicit genome index. This is the unit the batch
/// kernel dispatches, and the reference used by the batch tests.
#[allow(clippy::too_many_arguments)]
pub fn crossover_genome_stream_cpu(
    a: &[f32],
    b: &[f32],
    genes_per_genome: usize,
    genome: u32,
    mode: CrossoverMode,
    seed: u64,
    stream: u64,
) -> Vec<f32> {
    let row = genes_per_genome.max(1);
    let n = a.len().min(b.len()).min(row);
    let mut out = Vec::with_capacity(n);
    for gene in 0..n {
        let g = gene as u32;
        let key = gene_key(seed, stream, DOMAIN_CROSSOVER, genome, g);
        let cut_key = gene_key(seed, stream, DOMAIN_CROSSOVER, genome, u32::MAX);
        let take_a = crossover_takes_a(mode, key, cut_key, g, row);
        out.push(sanitize_gene(if take_a { a[gene] } else { b[gene] }));
    }
    out
}

/// Clamp every gene in place. Returns how many genes actually changed.
pub fn clamp_weights_cpu(weights: &mut [f32]) -> usize {
    let mut changed = 0;
    for w in weights.iter_mut() {
        let c = sanitize_gene(*w);
        if c != *w {
            changed += 1;
        }
        *w = c;
    }
    changed
}

// ---------------------------------------------------------------------------
// wgpu backend
// ---------------------------------------------------------------------------

#[cfg(feature = "gpu")]
mod backend {
    use super::*;
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};
    use std::time::Duration;

    const SHADER: &str = r#"
struct Params {
    n_genes: u32,
    genes_per_genome: u32,
    threshold: u32,
    mode: u32,
    seed_lo: u32,
    seed_hi: u32,
    stream_lo: u32,
    stream_hi: u32,
    n_groups: u32,
    genome_base: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
    _pad4: u32,
    _pad5: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> buf_a: array<f32>;
@group(0) @binding(2) var<storage, read> buf_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> violations: atomic<u32>;

fn mix32(x: u32) -> u32 {
    var h = x;
    h = h ^ (h >> 16u);
    h = h * 0x7feb352du;
    h = h ^ (h >> 15u);
    h = h * 0x846ca68bu;
    h = h ^ (h >> 16u);
    return h;
}

// Must match `gene_key` in src/gpu_evolution.rs exactly.
fn gene_key(genome: u32, gene: u32, domain: u32) -> u32 {
    var h = params.seed_lo;
    h = mix32(h ^ params.seed_hi);
    h = mix32(h ^ (params.stream_lo + 0x9e3779b9u));
    h = mix32(h ^ (params.stream_hi * 0x85ebca6bu));
    h = mix32(h ^ (genome * 0xc2b2ae35u));
    h = mix32(h ^ (gene * 0x27d4eb2fu));
    return mix32(h ^ (domain * 0xd1b54a35u));
}

// Must match `sanitize_gene`: NaN -> 0, otherwise clamp to +/-3.
fn sanitize(x: f32) -> f32 {
    if (x != x) {
        return 0.0;
    }
    return clamp(x, -3.0, 3.0);
}

fn row_indices(i: u32) -> vec2<u32> {
    let g = max(params.genes_per_genome, 1u);
    let genome = i / g + params.genome_base;
    return vec2<u32>(genome, i - (i / g) * g);
}

@compute @workgroup_size(64)
fn mutate(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Grid-stride loop: dispatch is capped at 65_535 workgroups, so large
    // batches reuse each invocation for several genes.
    let stride = params.n_groups * 64u;
    var i = gid.x;
    while (i < params.n_genes) {
        let gi = row_indices(i);
        let key = gene_key(gi.x, gi.y, 0u);
        let w = buf_a[i];
        var out = sanitize(w);
        if ((key % 1000000u) < params.threshold) {
            let k2 = mix32(key ^ 0x68bc21ebu);
            // Steps are exact multiples of 2^-10, so fma contraction cannot
            // alter the result relative to Rust's mul-then-add.
            let step = f32(i32(k2 % 307u) - 153) * 0.0009765625;
            out = sanitize(w + step);
        }
        buf_a[i] = out;
        i = i + stride;
    }
}

@compute @workgroup_size(64)
fn crossover(@builtin(global_invocation_id) gid: vec3<u32>) {
    let stride = params.n_groups * 64u;
    var i = gid.x;
    while (i < params.n_genes) {
        let gi = row_indices(i);
        var take_a = (gene_key(gi.x, gi.y, 1u) & 1u) == 0u;
        if (params.mode == 1u) {
            let g = max(params.genes_per_genome, 1u);
            let ck = gene_key(gi.x, 0xffffffffu, 1u);
            let c1 = ck % (g + 1u);
            let c2 = mix32(ck ^ 0x68bc21ebu) % (g + 1u);
            let lo = min(c1, c2);
            let hi = max(c1, c2);
            take_a = (gi.y < lo) || (gi.y >= hi);
        }
        var v = buf_b[i];
        if (take_a) {
            v = buf_a[i];
        }
        buf_a[i] = sanitize(v);
        i = i + stride;
    }
}

@compute @workgroup_size(64)
fn clamp_weights(@builtin(global_invocation_id) gid: vec3<u32>) {
    let stride = params.n_groups * 64u;
    var i = gid.x;
    while (i < params.n_genes) {
        let w = buf_a[i];
        let c = sanitize(w);
        if (c != w) {
            atomicAdd(&violations, 1u);
        }
        buf_a[i] = c;
        i = i + stride;
    }
}
"#;

    fn block_on<F: Future>(fut: F) -> F::Output {
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        let mut fut = pin!(fut);
        loop {
            match fut.as_mut().poll(&mut cx) {
                Poll::Ready(v) => return v,
                Poll::Pending => std::hint::spin_loop(),
            }
        }
    }

    fn new_instance(backends: wgpu::Backends) -> wgpu::Instance {
        wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        })
    }

    fn rank(info: &wgpu::AdapterInfo) -> u8 {
        use wgpu::DeviceType::*;
        match info.device_type {
            DiscreteGpu => 4,
            IntegratedGpu => 3,
            VirtualGpu => 2,
            Other => 1,
            Cpu => 0,
        }
    }

    fn probe_backend(backends: wgpu::Backends) -> Result<Option<wgpu::AdapterInfo>, ()> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let instance = new_instance(backends);
            let info = instance
                .enumerate_adapters(backends)
                .into_iter()
                .max_by_key(|a| rank(&a.get_info()))
                .map(|a| a.get_info());
            let _ = tx.send(info);
        });
        rx.recv_timeout(Duration::from_secs(2)).map_err(|_| ())
    }

    fn backend_candidates() -> Vec<wgpu::Backends> {
        [
            wgpu::Backends::VULKAN,
            wgpu::Backends::DX12,
            wgpu::Backends::METAL,
            wgpu::Backends::GL,
        ]
        .into_iter()
        .collect()
    }

    /// Device limit for workgroups per dispatch dimension. Batches with more
    /// than `65_535 * 64` genes rely on the shader's grid-stride loop.
    const MAX_WORKGROUPS: u64 = 65_535;

    fn workgroups(n: usize) -> u32 {
        (((n as u64 + 63) / 64).min(MAX_WORKGROUPS)).max(1) as u32
    }

    static CACHE: std::sync::OnceLock<(EvolveInfo, Option<wgpu::Backends>)> =
        std::sync::OnceLock::new();

    pub(super) fn cached_probe() -> Option<EvolveInfo> {
        CACHE.get().map(|(info, _)| info.clone())
    }

    pub(super) fn probe_impl() -> (EvolveInfo, Option<wgpu::Backends>) {
        CACHE
            .get_or_init(|| {
                let mut notes: Vec<String> = Vec::new();
                for backends in backend_candidates() {
                    match probe_backend(backends) {
                        Ok(Some(ai)) => {
                            return (
                                EvolveInfo {
                                    feature_compiled: true,
                                    available: true,
                                    enabled: true,
                                    adapter: Some(ai.name.clone()),
                                    backend: Some(format!("{:?}", ai.backend)),
                                    device_type: Some(format!("{:?}", ai.device_type)),
                                    max_genes: MAX_GENES,
                                    reason: None,
                                },
                                Some(backends),
                            );
                        }
                        Ok(None) => notes.push(format!("{backends:?}: no adapter")),
                        Err(()) => notes.push(format!("{backends:?}: timed out")),
                    }
                }
                (
                    EvolveInfo {
                        feature_compiled: true,
                        available: false,
                        enabled: false,
                        max_genes: MAX_GENES,
                        reason: Some(format!(
                            "no usable GPU adapter ({})",
                            if notes.is_empty() {
                                "no backends compiled".to_string()
                            } else {
                                notes.join(", ")
                            }
                        )),
                        ..Default::default()
                    },
                    None,
                )
            })
            .clone()
    }

    pub(super) fn kernel_with_timeout(backends: wgpu::Backends) -> Result<Kernel, EvolveGpuError> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(Kernel::new(backends));
        });
        match rx.recv_timeout(Duration::from_secs(6)) {
            Ok(result) => result,
            Err(_) => Err(EvolveGpuError::Init(
                "GPU device creation timed out (driver did not respond within 6s)".into(),
            )),
        }
    }

    pub(super) struct Kernel {
        device: wgpu::Device,
        queue: wgpu::Queue,
        mutate_pipeline: wgpu::ComputePipeline,
        crossover_pipeline: wgpu::ComputePipeline,
        clamp_pipeline: wgpu::ComputePipeline,
        /// Reused, bounded per-chunk buffers; grown only when a larger genome
        /// chunk arrives, never per call.
        workspace: Option<Workspace>,
        pub(super) info: EvolveInfo,
    }

    struct Workspace {
        params: wgpu::Buffer,
        genes_a: wgpu::Buffer,
        genes_b: wgpu::Buffer,
        readback: wgpu::Buffer,
        violations: wgpu::Buffer,
        /// Capacity in genes (the logical chunk is passed to the shader).
        capacity: usize,
    }

    impl Workspace {
        fn new(device: &wgpu::Device, genes: usize) -> Self {
            let bytes = genes.max(1) as u64 * 4;
            let storage = wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC;
            let genes_a = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("evolution-genes-a"),
                size: bytes,
                usage: storage,
                mapped_at_creation: false,
            });
            let genes_b = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("evolution-genes-b"),
                size: bytes,
                usage: storage,
                mapped_at_creation: false,
            });
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("evolution-readback"),
                // +4 bytes packs the atomic violation count after the genes.
                size: bytes + 4,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let violations = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("evolution-violations"),
                size: 4,
                usage: storage,
                mapped_at_creation: false,
            });
            let params = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("evolution-params"),
                size: 64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            Self {
                params,
                genes_a,
                genes_b,
                readback,
                violations,
                capacity: genes.max(1),
            }
        }
    }

    /// Reinterpret little-endian f32s as bytes for `queue.write_buffer`.
    fn f32_bytes(values: &[f32]) -> std::borrow::Cow<'_, [u8]> {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: f32 is plain old data with no padding; the byte slice
            // covers exactly the same memory with alignment 1.
            std::borrow::Cow::Borrowed(unsafe {
                std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4)
            })
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut bytes = Vec::with_capacity(values.len() * 4);
            for v in values {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::borrow::Cow::Owned(bytes)
        }
    }

    fn decode_f32_into(bytes: &[u8], out: &mut [f32]) {
        for (i, w) in out.iter_mut().enumerate() {
            let b = &bytes[i * 4..i * 4 + 4];
            *w = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum PassKind {
        Mutate,
        Crossover,
        Clamp,
    }

    impl Kernel {
        pub(super) fn new(backends: wgpu::Backends) -> Result<Self, EvolveGpuError> {
            let instance = new_instance(backends);
            let adapter = instance
                .enumerate_adapters(backends)
                .into_iter()
                .max_by_key(|a| rank(&a.get_info()))
                .ok_or(EvolveGpuError::NoAdapter)?;
            let ai = adapter.get_info();
            let adapter_limits = adapter.limits();
            let (device, queue) = block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("genesis-gpu-evolution"),
                    required_features: wgpu::Features::empty(),
                    // params + two gene buffers + violation counter. Ask for
                    // the adapter's buffer limits so a 32 MiB chunk fits even
                    // when the conservative downlevel set is smaller.
                    required_limits: wgpu::Limits {
                        max_storage_buffers_per_shader_stage: 8,
                        max_buffer_size: adapter_limits.max_buffer_size,
                        max_storage_buffer_binding_size:
                            adapter_limits.max_storage_buffer_binding_size,
                        ..wgpu::Limits::downlevel_defaults()
                    },
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            ))
            .map_err(|e| EvolveGpuError::Init(e.to_string()))?;

            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("evolution-operators"),
                source: wgpu::ShaderSource::Wgsl(SHADER.into()),
            });
            let make = |label: &str, entry: &str| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: None,
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            let mutate_pipeline = make("evolution-mutate", "mutate");
            let crossover_pipeline = make("evolution-crossover", "crossover");
            let clamp_pipeline = make("evolution-clamp", "clamp_weights");

            let info = EvolveInfo {
                feature_compiled: true,
                available: true,
                enabled: true,
                adapter: Some(ai.name),
                backend: Some(format!("{:?}", ai.backend)),
                device_type: Some(format!("{:?}", ai.device_type)),
                max_genes: MAX_GENES,
                reason: None,
            };
            Ok(Self {
                device,
                queue,
                mutate_pipeline,
                crossover_pipeline,
                clamp_pipeline,
                workspace: None,
                info,
            })
        }

        fn ensure_workspace(&mut self, genes: usize) {
            let genes = genes.max(1);
            if self
                .workspace
                .as_ref()
                .map(|w| w.capacity >= genes)
                .unwrap_or(false)
            {
                return;
            }
            self.workspace = Some(Workspace::new(&self.device, genes));
        }

        fn workspace(&self) -> Result<&Workspace, EvolveGpuError> {
            self.workspace
                .as_ref()
                .ok_or_else(|| EvolveGpuError::Execution("evolution workspace missing".into()))
        }

        #[allow(clippy::too_many_arguments)]
        fn write_params(
            &self,
            ws: &Workspace,
            n: usize,
            genes_per_genome: usize,
            threshold: u32,
            mode: u32,
            seed: u64,
            stream: u64,
            genome_base: u32,
        ) {
            let mut p = [0u32; 16];
            p[0] = n as u32;
            p[1] = genes_per_genome.max(1) as u32;
            p[2] = threshold;
            p[3] = mode;
            p[4] = seed as u32;
            p[5] = (seed >> 32) as u32;
            p[6] = stream as u32;
            p[7] = (stream >> 32) as u32;
            p[8] = workgroups(n);
            p[9] = genome_base;
            let mut bytes = [0u8; 64];
            for (i, v) in p.iter().enumerate() {
                bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            self.queue.write_buffer(&ws.params, 0, &bytes);
        }

        /// One compute pass plus the copy to the reusable readback buffer.
        /// Only the bindings actually referenced by the entry point are
        /// included, so the auto layout matches. Clamp appends the violation
        /// counter after the genes.
        fn dispatch(
            &self,
            pipeline: &wgpu::ComputePipeline,
            ws: &Workspace,
            n: usize,
            label: &str,
            kind: PassKind,
        ) {
            let layout = pipeline.get_bind_group_layout(0);
            let mut entries = vec![
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ws.params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ws.genes_a.as_entire_binding(),
                },
            ];
            match kind {
                PassKind::Mutate => {}
                PassKind::Crossover => entries.push(wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ws.genes_b.as_entire_binding(),
                }),
                PassKind::Clamp => entries.push(wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ws.violations.as_entire_binding(),
                }),
            }
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &layout,
                entries: &entries,
            });
            let bytes = (n * 4) as u64;
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(workgroups(n), 1, 1);
            }
            encoder.copy_buffer_to_buffer(&ws.genes_a, 0, &ws.readback, 0, bytes);
            if kind == PassKind::Clamp {
                encoder.copy_buffer_to_buffer(&ws.violations, 0, &ws.readback, bytes, 4);
            }
            self.queue.submit(Some(encoder.finish()));
        }

        fn read_back(&self, ws: &Workspace, len: u64) -> Result<Vec<u8>, EvolveGpuError> {
            let slice = ws.readback.slice(0..len);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = self.device.poll(wgpu::Maintain::Wait);
            match rx.recv_timeout(Duration::from_secs(10)) {
                Err(_) => {
                    ws.readback.unmap();
                    Err(EvolveGpuError::Execution("readback timed out".into()))
                }
                Ok(Err(e)) => Err(EvolveGpuError::Execution(e.to_string())),
                Ok(Ok(())) => {
                    let data = slice.get_mapped_range().to_vec();
                    ws.readback.unmap();
                    Ok(data)
                }
            }
        }

        pub(super) fn mutate(
            &mut self,
            weights: &mut [f32],
            genes_per_genome: usize,
            rate: f32,
            seed: u64,
            stream: u64,
        ) -> Result<(), EvolveGpuError> {
            let n = weights.len();
            if n == 0 {
                return Ok(());
            }
            if !genes_fit_gpu(n) {
                return Err(EvolveGpuError::BatchTooLarge { genes: n });
            }
            let genome = genes_per_genome.max(1);
            let chunk = chunk_len(genome);
            let threshold = mutation_threshold(rate);
            let mut start = 0usize;
            while start < n {
                let count = chunk.min(n - start);
                self.ensure_workspace(count);
                let ws = self.workspace()?;
                self.write_params(
                    ws,
                    count,
                    genome,
                    threshold,
                    0,
                    seed,
                    stream,
                    (start / genome) as u32,
                );
                let bytes = f32_bytes(&weights[start..start + count]);
                self.queue.write_buffer(&ws.genes_a, 0, bytes.as_ref());
                self.dispatch(
                    &self.mutate_pipeline,
                    ws,
                    count,
                    "evolution-mutate-pass",
                    PassKind::Mutate,
                );
                let data = self.read_back(ws, (count * 4) as u64)?;
                decode_f32_into(&data, &mut weights[start..start + count]);
                start += count;
            }
            Ok(())
        }

        pub(super) fn crossover(
            &mut self,
            a: &[f32],
            b: &[f32],
            genes_per_genome: usize,
            mode: CrossoverMode,
            seed: u64,
            stream: u64,
        ) -> Result<Vec<f32>, EvolveGpuError> {
            let n = a.len().min(b.len());
            if n == 0 {
                return Ok(Vec::new());
            }
            if !genes_fit_gpu(n) {
                return Err(EvolveGpuError::BatchTooLarge { genes: n });
            }
            let genome = genes_per_genome.max(1);
            let chunk = chunk_len(genome);
            let mut out = vec![0.0f32; n];
            let mut start = 0usize;
            while start < n {
                let count = chunk.min(n - start);
                self.ensure_workspace(count);
                let ws = self.workspace()?;
                self.write_params(
                    ws,
                    count,
                    genome,
                    PROB_UNITS,
                    mode.as_u32(),
                    seed,
                    stream,
                    (start / genome) as u32,
                );
                let a_bytes = f32_bytes(&a[start..start + count]);
                self.queue.write_buffer(&ws.genes_a, 0, a_bytes.as_ref());
                let b_bytes = f32_bytes(&b[start..start + count]);
                self.queue.write_buffer(&ws.genes_b, 0, b_bytes.as_ref());
                self.dispatch(
                    &self.crossover_pipeline,
                    ws,
                    count,
                    "evolution-crossover-pass",
                    PassKind::Crossover,
                );
                let data = self.read_back(ws, (count * 4) as u64)?;
                decode_f32_into(&data, &mut out[start..start + count]);
                start += count;
            }
            Ok(out)
        }

        pub(super) fn clamp(&mut self, weights: &mut [f32]) -> Result<usize, EvolveGpuError> {
            let n = weights.len();
            if n == 0 {
                return Ok(0);
            }
            if !genes_fit_gpu(n) {
                return Err(EvolveGpuError::BatchTooLarge { genes: n });
            }
            let chunk = chunk_len(1);
            let mut violations = 0usize;
            let mut start = 0usize;
            while start < n {
                let count = chunk.min(n - start);
                self.ensure_workspace(count);
                let ws = self.workspace()?;
                self.write_params(ws, count, 1, PROB_UNITS, 0, 0, 0, 0);
                self.queue
                    .write_buffer(&ws.violations, 0, &0u32.to_le_bytes());
                let bytes = f32_bytes(&weights[start..start + count]);
                self.queue.write_buffer(&ws.genes_a, 0, bytes.as_ref());
                self.dispatch(
                    &self.clamp_pipeline,
                    ws,
                    count,
                    "evolution-clamp-pass",
                    PassKind::Clamp,
                );
                let data = self.read_back(ws, (count * 4 + 4) as u64)?;
                decode_f32_into(&data[..count * 4], &mut weights[start..start + count]);
                let c = &data[count * 4..count * 4 + 4];
                violations += u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize;
                start += count;
            }
            Ok(violations)
        }
    }
}

/// Detects GPU capability without creating a device. Cached process-wide.
pub fn probe() -> EvolveInfo {
    #[cfg(feature = "gpu")]
    {
        backend::probe_impl().0
    }
    #[cfg(not(feature = "gpu"))]
    {
        EvolveInfo::cpu_only(EvolveGpuError::FeatureNotCompiled.to_string())
    }
}

/// Cached GPU evolution accelerator.
///
/// `new()` performs no GPU work; [`enable`](GpuEvolver::enable) creates the
/// device and pipelines once and caches them for subsequent batches.
#[derive(Default)]
pub struct GpuEvolver {
    enabled: bool,
    #[cfg(feature = "gpu")]
    kernel: Option<backend::Kernel>,
    init_attempted: bool,
    /// Last reason the GPU path was skipped; useful for UI/debug reporting.
    pub last_fallback_reason: Option<String>,
    /// Which kernel served the most recent request.
    pub last_route: EvolveRoute,
}

impl GpuEvolver {
    pub fn new() -> Self {
        Self::default()
    }

    /// True once a GPU device has actually been created.
    pub fn is_initialized(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            self.kernel.is_some()
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Initialize the GPU path, caching device + pipelines. On any failure the
    /// evolver stays on the deterministic CPU kernel.
    pub fn enable(&mut self) -> EvolveInfo {
        #[cfg(feature = "gpu")]
        {
            if let Some(k) = &self.kernel {
                self.enabled = true;
                let mut info = k.info.clone();
                info.enabled = true;
                return info;
            }
            if self.init_attempted {
                let mut info = self.info();
                info.enabled = false;
                return info;
            }
            self.init_attempted = true;

            let (caps, backends) = backend::probe_impl();
            let Some(backends) = backends else {
                self.enabled = false;
                self.last_fallback_reason = caps.reason.clone();
                return self.info();
            };
            match backend::kernel_with_timeout(backends) {
                Ok(k) => {
                    let mut info = k.info.clone();
                    info.enabled = true;
                    self.kernel = Some(k);
                    self.enabled = true;
                    self.last_fallback_reason = None;
                    info
                }
                Err(e) => {
                    self.enabled = false;
                    self.kernel = None;
                    self.last_fallback_reason = Some(e.to_string());
                    let mut info = self.info();
                    info.enabled = false;
                    info.reason = Some(e.to_string());
                    info
                }
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            self.init_attempted = true;
            self.enabled = false;
            let info = EvolveInfo::cpu_only(EvolveGpuError::FeatureNotCompiled.to_string());
            self.last_fallback_reason = info.reason.clone();
            info
        }
    }

    pub fn disable(&mut self) {
        self.enabled = false;
        #[cfg(feature = "gpu")]
        {
            self.kernel = None;
        }
    }

    /// Capability snapshot. Never triggers adapter discovery.
    pub fn info(&self) -> EvolveInfo {
        #[cfg(feature = "gpu")]
        {
            if let Some(k) = &self.kernel {
                let mut info = k.info.clone();
                info.enabled = self.enabled;
                return info;
            }
            let mut info = backend::cached_probe().unwrap_or_else(|| EvolveInfo {
                feature_compiled: true,
                available: false,
                enabled: false,
                max_genes: MAX_GENES,
                reason: Some(
                    "GPU not probed yet (call enable() or probe() to detect an adapter)".into(),
                ),
                ..Default::default()
            });
            info.enabled = false;
            if let Some(reason) = &self.last_fallback_reason {
                info.reason = Some(reason.clone());
            }
            info
        }
        #[cfg(not(feature = "gpu"))]
        {
            let mut info = EvolveInfo::cpu_only(EvolveGpuError::FeatureNotCompiled.to_string());
            info.enabled = false;
            if let Some(reason) = &self.last_fallback_reason {
                info.reason = Some(reason.clone());
            }
            info
        }
    }

    /// Mutate `weights` in place, treating the whole slice as one genome.
    ///
    /// Use [`mutate_genomes`](Self::mutate_genomes) for a batch of genomes.
    pub fn mutate(&mut self, weights: &mut [f32], rate: f32, seed: u64) {
        let genes = weights.len();
        self.mutate_genomes(weights, genes, rate, seed);
    }

    /// Mutate a flat batch of `weights.len() / genes_per_genome` genomes.
    pub fn mutate_genomes(
        &mut self,
        weights: &mut [f32],
        genes_per_genome: usize,
        rate: f32,
        seed: u64,
    ) {
        self.mutate_genomes_stream(weights, genes_per_genome, rate, seed, 0);
    }

    /// Mutate with an explicit RNG stream (independent lineages from one seed).
    pub fn mutate_genomes_stream(
        &mut self,
        weights: &mut [f32],
        genes_per_genome: usize,
        rate: f32,
        seed: u64,
        stream: u64,
    ) {
        let n = weights.len();
        self.last_route = EvolveRoute::Cpu;
        if n == 0 {
            return;
        }

        #[cfg(feature = "gpu")]
        {
            if self.enabled && worth_gpu(n) {
                if let Some(k) = self.kernel.as_mut() {
                    match k.mutate(weights, genes_per_genome, rate, seed, stream) {
                        Ok(()) => {
                            self.last_fallback_reason = None;
                            self.last_route = EvolveRoute::Gpu;
                            return;
                        }
                        Err(e) => self.last_fallback_reason = Some(e.to_string()),
                    }
                }
            }
        }
        mutate_genomes_stream_cpu(weights, genes_per_genome, rate, seed, stream);
    }

    /// Uniform crossover of one genome pair.
    pub fn crossover(&mut self, a: &[f32], b: &[f32], seed: u64) -> Vec<f32> {
        let genes = a.len().min(b.len());
        self.crossover_batch(a, b, genes, CrossoverMode::Uniform, seed)
    }

    /// Crossover of one genome pair with an explicit strategy.
    pub fn crossover_mode(
        &mut self,
        a: &[f32],
        b: &[f32],
        mode: CrossoverMode,
        seed: u64,
    ) -> Vec<f32> {
        let genes = a.len().min(b.len());
        self.crossover_batch(a, b, genes, mode, seed)
    }

    /// Batch crossover of flat genome arrays.
    pub fn crossover_batch(
        &mut self,
        a: &[f32],
        b: &[f32],
        genes_per_genome: usize,
        mode: CrossoverMode,
        seed: u64,
    ) -> Vec<f32> {
        self.crossover_batch_stream(a, b, genes_per_genome, mode, seed, 0)
    }

    /// Batch crossover with an explicit RNG stream.
    pub fn crossover_batch_stream(
        &mut self,
        a: &[f32],
        b: &[f32],
        genes_per_genome: usize,
        mode: CrossoverMode,
        seed: u64,
        stream: u64,
    ) -> Vec<f32> {
        let n = a.len().min(b.len());
        self.last_route = EvolveRoute::Cpu;
        if n == 0 {
            return Vec::new();
        }

        #[cfg(feature = "gpu")]
        {
            if self.enabled && worth_gpu(n) {
                if let Some(k) = self.kernel.as_mut() {
                    match k.crossover(&a[..n], &b[..n], genes_per_genome, mode, seed, stream) {
                        Ok(v) => {
                            self.last_fallback_reason = None;
                            self.last_route = EvolveRoute::Gpu;
                            return v;
                        }
                        Err(e) => self.last_fallback_reason = Some(e.to_string()),
                    }
                }
            }
        }
        crossover_batch_stream_cpu(&a[..n], &b[..n], genes_per_genome, mode, seed, stream)
    }

    /// Clamp every gene in place; returns the number that violated the bound.
    pub fn clamp_weights(&mut self, weights: &mut [f32]) -> usize {
        let n = weights.len();
        self.last_route = EvolveRoute::Cpu;
        if n == 0 {
            return 0;
        }

        #[cfg(feature = "gpu")]
        {
            if self.enabled && worth_gpu(n) {
                if let Some(k) = self.kernel.as_mut() {
                    match k.clamp(weights) {
                        Ok(count) => {
                            self.last_fallback_reason = None;
                            self.last_route = EvolveRoute::Gpu;
                            return count;
                        }
                        Err(e) => self.last_fallback_reason = Some(e.to_string()),
                    }
                }
            }
        }
        clamp_weights_cpu(weights)
    }
}

// ---------------------------------------------------------------------------
// Tests and benchmarks
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use std::time::Instant;

    fn random_genes<R: Rng>(rng: &mut R, n: usize) -> Vec<f32> {
        (0..n).map(|_| rng.gen_range(-2.5f32..2.5f32)).collect()
    }

    #[test]
    fn constants_match_mind_limits() {
        assert_eq!(GENE_LIMIT, crate::mind::WEIGHT_LIMIT);
        assert_eq!(MUTATION_STEP, crate::mind::MAX_MUTATION_STEP);
        // The step range stays inside the documented bound and the quantum is
        // an exact power of two (required for FMA-proof CPU/GPU parity).
        let max_step = STEP_STEPS as f32 * STEP_QUANTUM;
        assert!(
            max_step <= MUTATION_STEP,
            "max step {max_step} exceeds bound"
        );
        assert!(max_step > MUTATION_STEP * 0.99, "step range is too small");
        assert_eq!(STEP_QUANTUM, 2.0f32.powi(-10));
    }

    #[test]
    fn hash_is_deterministic_and_seed_sensitive() {
        let a = gene_key(42, 0, DOMAIN_MUTATION, 7, 11);
        assert_eq!(a, gene_key(42, 0, DOMAIN_MUTATION, 7, 11));
        assert_ne!(a, gene_key(43, 0, DOMAIN_MUTATION, 7, 11));
        assert_ne!(a, gene_key(42, 1, DOMAIN_MUTATION, 7, 11));
        assert_ne!(a, gene_key(42, 0, DOMAIN_CROSSOVER, 7, 11));
        assert_ne!(a, gene_key(42, 0, DOMAIN_MUTATION, 8, 11));
        assert_ne!(a, gene_key(42, 0, DOMAIN_MUTATION, 7, 12));
    }

    #[test]
    fn mutation_threshold_is_integer_and_clamped() {
        assert_eq!(mutation_threshold(0.0), 0);
        assert_eq!(mutation_threshold(-1.0), 0);
        assert_eq!(mutation_threshold(0.5), 500_000);
        assert_eq!(mutation_threshold(1.0), PROB_UNITS);
        assert_eq!(mutation_threshold(2.0), PROB_UNITS);
        assert_eq!(mutation_threshold(f32::NAN), 0);
    }

    #[test]
    fn mutation_is_deterministic_cpu() {
        let mut rng = StdRng::seed_from_u64(3);
        let base = random_genes(&mut rng, 10_000);
        let mut a = base.clone();
        let mut b = base.clone();
        mutate_genomes_cpu(&mut a, 1_000, 0.1, 99);
        mutate_genomes_cpu(&mut b, 1_000, 0.1, 99);
        assert_eq!(a, b);
        assert_ne!(a, base, "rate 0.1 must change some genes");

        let mut c = base.clone();
        mutate_genomes_cpu(&mut c, 1_000, 0.1, 100);
        assert_ne!(a, c, "a different seed must produce a different result");
    }

    #[test]
    fn rate_zero_never_mutates_and_rate_one_always_considers() {
        let mut rng = StdRng::seed_from_u64(5);
        let base = random_genes(&mut rng, 5_000);
        let mut zero = base.clone();
        mutate_genomes_cpu(&mut zero, 500, 0.0, 7);
        assert_eq!(zero, base, "rate 0 must only clamp, never mutate");

        // At rate 1 every gene is considered; the step may quantise to 0, so
        // assert the draw can actually change a large fraction.
        let mut one = base.clone();
        mutate_genomes_cpu(&mut one, 500, 1.0, 7);
        let changed = zero.iter().zip(one.iter()).filter(|(x, y)| x != y).count();
        assert!(
            changed > zero.len() / 10,
            "rate 1 only changed {changed}/{} genes",
            zero.len()
        );
    }

    #[test]
    fn mutation_stays_in_bounds_and_sanitizes() {
        // NaN is normalised even when no mutation is drawn.
        let mut nan_gene = vec![f32::NAN];
        mutate_genomes_cpu(&mut nan_gene, 1, 0.0, 1234);
        assert_eq!(nan_gene[0], 0.0, "NaN must normalise to 0");

        let mut genes = vec![
            GENE_LIMIT * 10.0,
            -GENE_LIMIT * 10.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            0.0,
            -1.5,
        ];
        for rate in [0.0, 0.25, 1.0] {
            mutate_genomes_cpu(&mut genes, 3, rate, 1234);
            for (i, g) in genes.iter().enumerate() {
                assert!(g.is_finite(), "gene {i} is not finite: {g}");
                assert!(
                    g.abs() <= GENE_LIMIT,
                    "gene {i} out of bounds: {g} (rate {rate})"
                );
            }
        }
    }

    #[test]
    fn uniform_crossover_only_copies_parent_genes() {
        let mut rng = StdRng::seed_from_u64(11);
        let a = random_genes(&mut rng, 4_000);
        let b = random_genes(&mut rng, 4_000);
        let child = crossover_cpu(&a, &b, 55);
        assert_eq!(child.len(), a.len());
        let mut from_a = 0;
        let mut from_b = 0;
        for (i, c) in child.iter().enumerate() {
            if *c == a[i] {
                from_a += 1;
            } else if *c == b[i] {
                from_b += 1;
            } else {
                panic!("child gene {i} came from neither parent: {c}");
            }
        }
        assert!(from_a > 0 && from_b > 0, "uniform must mix both parents");
        assert_eq!(child, crossover_cpu(&a, &b, 55));
    }

    #[test]
    fn two_point_crossover_is_piecewise_contiguous() {
        let mut rng = StdRng::seed_from_u64(13);
        let a = random_genes(&mut rng, 4_000);
        let b = random_genes(&mut rng, 4_000);
        let child = crossover_two_point_cpu(&a, &b, 77);
        assert_eq!(child.len(), a.len());

        let origin: Vec<u8> = child
            .iter()
            .enumerate()
            .map(|(i, c)| {
                if *c == a[i] {
                    0
                } else if *c == b[i] {
                    1
                } else {
                    panic!("child gene {i} came from neither parent")
                }
            })
            .collect();
        // At most three runs: A, B, A (some may be empty).
        let mut runs = 0;
        for w in origin.windows(2) {
            if w[0] != w[1] {
                runs += 1;
            }
        }
        assert!(runs <= 2, "two-point child has too many segments: {runs}");
        assert_eq!(child, crossover_two_point_cpu(&a, &b, 77));
    }

    #[test]
    fn batch_crossover_matches_per_genome_cpu() {
        let mut rng = StdRng::seed_from_u64(17);
        let genomes = 8;
        let genes = 700;
        let a = random_genes(&mut rng, genomes * genes);
        let b = random_genes(&mut rng, genomes * genes);
        for mode in [CrossoverMode::Uniform, CrossoverMode::TwoPoint] {
            let batch = crossover_batch_cpu(&a, &b, genes, mode, 9);
            for g in 0..genomes {
                let s = g * genes;
                let single = crossover_genome_stream_cpu(
                    &a[s..s + genes],
                    &b[s..s + genes],
                    genes,
                    g as u32,
                    mode,
                    9,
                    0,
                );
                assert_eq!(&batch[s..s + genes], &single[..], "genome {g} mismatch");
            }
        }
    }

    #[test]
    fn clamp_counts_and_normalises() {
        let mut genes = vec![0.5, -0.5, 4.0, -4.0, f32::NAN, f32::INFINITY, GENE_LIMIT];
        let changed = clamp_weights_cpu(&mut genes);
        assert_eq!(changed, 4, "4.0, -4.0, NaN and +inf violate the bound");
        assert_eq!(genes[0], 0.5);
        assert_eq!(genes[1], -0.5);
        assert_eq!(genes[2], GENE_LIMIT);
        assert_eq!(genes[3], -GENE_LIMIT);
        assert_eq!(genes[4], 0.0);
        assert_eq!(genes[5], GENE_LIMIT);
        assert_eq!(genes[6], GENE_LIMIT);
        assert_eq!(clamp_weights_cpu(&mut genes), 0);
    }

    #[test]
    fn small_batches_stay_on_cpu() {
        let mut rng = StdRng::seed_from_u64(19);
        let mut genes = random_genes(&mut rng, 4_000);
        let reference = {
            let mut r = genes.clone();
            mutate_genomes_cpu(&mut r, 400, 0.2, 31);
            r
        };
        let mut ev = GpuEvolver::new();
        let _ = ev.enable();
        ev.mutate_genomes(&mut genes, 400, 0.2, 31);
        assert_eq!(ev.last_route, EvolveRoute::Cpu);
        assert_eq!(genes, reference);
    }

    /// Bit-exact comparison with a compact diagnostic on the first mismatches.
    fn assert_genes_eq(got: &[f32], expect: &[f32]) {
        assert_eq!(got.len(), expect.len());
        let mut wrong = 0;
        for i in 0..got.len() {
            if got[i].to_bits() != expect[i].to_bits() {
                if wrong < 8 {
                    eprintln!(
                        "  mismatch[{i}]: got={} expect={} bits={:#010x}/{:#010x}",
                        got[i],
                        expect[i],
                        got[i].to_bits(),
                        expect[i].to_bits()
                    );
                }
                wrong += 1;
            }
        }
        assert_eq!(wrong, 0, "{wrong} of {} genes differ", got.len());
    }

    fn enable_or_skip(ev: &mut GpuEvolver) -> Option<EvolveInfo> {
        let info = ev.enable();
        if !info.available {
            eprintln!(
                "[gpu-evolution] parity test skipped: {}",
                info.reason.as_deref().unwrap_or("no adapter")
            );
            return None;
        }
        Some(info)
    }

    #[test]
    fn gpu_mutation_parity() {
        let mut ev = GpuEvolver::new();
        let Some(info) = enable_or_skip(&mut ev) else {
            return;
        };
        let mut rng = StdRng::seed_from_u64(101);
        let genomes = 256;
        let genes = 1_024; // 262_144 genes, above the dispatch threshold
        let base = random_genes(&mut rng, genomes * genes);

        let mut cpu = base.clone();
        mutate_genomes_cpu(&mut cpu, genes, 0.15, 0xdead_beef);
        let mut gpu = base;
        ev.mutate_genomes(&mut gpu, genes, 0.15, 0xdead_beef);

        assert_eq!(
            ev.last_route,
            EvolveRoute::Gpu,
            "large mutation batch must route to the GPU (adapter {:?}, reason {:?})",
            info.adapter,
            ev.last_fallback_reason
        );
        assert_genes_eq(&gpu, &cpu);
        eprintln!("[gpu-evolution] mutate parity ok on {:?}", info.adapter);
    }

    #[test]
    fn gpu_mutation_stream_parity() {
        let mut ev = GpuEvolver::new();
        let Some(_info) = enable_or_skip(&mut ev) else {
            return;
        };
        let mut rng = StdRng::seed_from_u64(103);
        let genomes = 128;
        let genes = 2_048; // 262_144 genes
        let base = random_genes(&mut rng, genomes * genes);

        for stream in [0u64, 1, 0x0123_4567_89ab_cdef] {
            let mut cpu = base.clone();
            mutate_genomes_stream_cpu(&mut cpu, genes, 0.4, 4242, stream);
            let mut gpu = base.clone();
            ev.mutate_genomes_stream(&mut gpu, genes, 0.4, 4242, stream);
            assert_eq!(ev.last_route, EvolveRoute::Gpu);
            assert_genes_eq(&gpu, &cpu);
        }
    }

    #[test]
    fn gpu_crossover_parity_both_modes() {
        let mut ev = GpuEvolver::new();
        let Some(_info) = enable_or_skip(&mut ev) else {
            return;
        };
        let mut rng = StdRng::seed_from_u64(107);
        let genomes = 128;
        let genes = 2_048; // 262_144 genes
        let a = random_genes(&mut rng, genomes * genes);
        let b = random_genes(&mut rng, genomes * genes);

        for mode in [CrossoverMode::Uniform, CrossoverMode::TwoPoint] {
            let cpu = crossover_batch_cpu(&a, &b, genes, mode, 0x51ee_d001);
            let gpu = ev.crossover_batch(&a, &b, genes, mode, 0x51ee_d001);
            assert_eq!(
                ev.last_route,
                EvolveRoute::Gpu,
                "large crossover batch must route to the GPU ({mode:?})"
            );
            assert_genes_eq(&gpu, &cpu);
        }
    }

    #[test]
    fn gpu_clamp_parity_and_bounds() {
        let mut ev = GpuEvolver::new();
        let Some(_info) = enable_or_skip(&mut ev) else {
            return;
        };
        let mut rng = StdRng::seed_from_u64(109);
        let n = 200_000;
        let mut base = random_genes(&mut rng, n);
        // Sprinkle violations, including non-finite values.
        for i in (0..n).step_by(997) {
            base[i] = 5.0 + (i % 17) as f32;
            base[i + 1] = -4.0;
        }
        base[3] = f32::NAN;
        base[5] = f32::INFINITY;

        let mut cpu = base.clone();
        let cpu_changed = clamp_weights_cpu(&mut cpu);
        let mut gpu = base;
        let gpu_changed = ev.clamp_weights(&mut gpu);

        assert_eq!(ev.last_route, EvolveRoute::Gpu);
        assert_eq!(gpu_changed, cpu_changed, "violation count must match");
        assert_genes_eq(&gpu, &cpu);
        assert!(gpu.iter().all(|w| w.is_finite() && w.abs() <= GENE_LIMIT));
    }

    #[test]
    fn mutation_bounds_hold_on_gpu() {
        let mut ev = GpuEvolver::new();
        let Some(_info) = enable_or_skip(&mut ev) else {
            return;
        };
        let mut rng = StdRng::seed_from_u64(113);
        let mut genes = random_genes(&mut rng, 100_000);
        for g in genes.iter_mut().take(100) {
            *g = 100.0;
        }
        ev.mutate_genomes(&mut genes, 1_000, 1.0, 5);
        assert_eq!(ev.last_route, EvolveRoute::Gpu);
        for (i, g) in genes.iter().enumerate() {
            assert!(g.is_finite(), "gene {i} is not finite: {g}");
            assert!(g.abs() <= GENE_LIMIT, "gene {i} out of bounds: {g}");
        }
    }

    #[test]
    fn disabled_gpu_matches_cpu() {
        let mut rng = StdRng::seed_from_u64(127);
        let genomes = 200;
        let genes = 1_000;
        let base = random_genes(&mut rng, genomes * genes);
        let mut ev = GpuEvolver::new();
        assert!(!ev.is_enabled());

        let mut cpu = base.clone();
        mutate_genomes_cpu(&mut cpu, genes, 0.25, 8);
        let mut got = base.clone();
        ev.mutate_genomes(&mut got, genes, 0.25, 8);
        assert_eq!(ev.last_route, EvolveRoute::Cpu);
        assert_eq!(got, cpu);

        let a = random_genes(&mut rng, 90_000);
        let b = random_genes(&mut rng, 90_000);
        let expected = crossover_batch_cpu(&a, &b, 90_000, CrossoverMode::TwoPoint, 3);
        assert_eq!(
            ev.crossover_mode(&a, &b, CrossoverMode::TwoPoint, 3),
            expected
        );
    }

    #[test]
    fn gpu_limits_bound_the_buffers() {
        assert!(genes_fit_gpu(1));
        assert!(genes_fit_gpu(MAX_GENES));
        assert!(!genes_fit_gpu(0));
        assert!(!genes_fit_gpu(MAX_GENES + 1));
        assert!(!worth_gpu(GPU_MIN_GENES - 1));
        assert!(worth_gpu(GPU_MIN_GENES));
        assert!(!worth_gpu(MAX_GENES + 1));
        // The per-dispatch workspace is bounded independently of the total
        // call size: two gene buffers + readback, 32 MiB each.
        assert_eq!(chunk_len(1), MAX_CHUNK_GENES);
        assert!(MAX_CHUNK_GENES * 4 * 3 <= 128 * 1024 * 1024);
        assert!(MAX_GENES > MAX_CHUNK_GENES);
        assert_eq!(
            chunk_count(MAX_GENES, 1),
            MAX_GENES.div_ceil(MAX_CHUNK_GENES)
        );
    }

    #[test]
    fn gpu_evolution_chunk_math_100k() {
        // Default lab shape: 8 sensors x 16 hidden x 5 actions = 229 genes.
        let genes_per_genome = 229;
        let total = 100_000 * genes_per_genome;
        assert_eq!(total, 22_900_000);
        assert!(
            genes_fit_gpu(total),
            "100k default genomes must fit the call cap"
        );
        assert!(worth_gpu(total));

        let chunk = chunk_len(genes_per_genome);
        assert_eq!(chunk % genes_per_genome, 0, "chunks must not split genomes");
        assert!(chunk <= MAX_CHUNK_GENES);
        let chunks = chunk_count(total, genes_per_genome);
        assert_eq!(chunks, total.div_ceil(chunk));
        assert_eq!(chunks, 3, "22.9M genes need three ~8M-gene chunks");
        assert!(chunks * chunk >= total);
        // Every chunk boundary is a whole-genome boundary, so the shader's
        // genome_base correction reproduces the global hash keys.
        for i in 0..chunks {
            let start = i * chunk;
            assert_eq!(start % genes_per_genome, 0);
            let count = chunk.min(total - start);
            assert_eq!(count % genes_per_genome, 0);
        }

        assert_eq!(chunk_count(0, genes_per_genome), 0);
        // One genome larger than the chunk target is allowed as one chunk.
        let huge = MAX_CHUNK_GENES + 7;
        assert_eq!(chunk_len(huge), huge);
        assert_eq!(chunk_count(huge * 2, huge), 2);
    }

    #[test]
    fn gpu_evolution_100k_agents_parity_and_determinism() {
        const GENOMES: usize = 100_000;
        const GENES: usize = 229;
        let total = GENOMES * GENES;
        let seed = 0x100_0000_5eed;
        let rate = 0.12;

        let mut ev = GpuEvolver::new();
        let Some(info) = enable_or_skip(&mut ev) else {
            // No adapter: the same 100k request must still be served correctly
            // by the deterministic CPU kernel, with a clear reason recorded.
            let mut cpu: Vec<f32> = (0..total)
                .map(|i| (mix32(i as u32) as f32 / u32::MAX as f32) * 5.0 - 2.5)
                .collect();
            ev.mutate_genomes(&mut cpu, GENES, rate, seed);
            assert_eq!(ev.last_route, EvolveRoute::Cpu);
            assert!(ev.last_fallback_reason.is_some());
            assert!(cpu.iter().all(|g| g.is_finite() && g.abs() <= GENE_LIMIT));
            return;
        };
        assert!(info.available);

        // Deterministic, cheap pseudo-random genes without a heavy RNG.
        let base: Vec<f32> = (0..total)
            .map(|i| (mix32(i as u32) as f32 / u32::MAX as f32) * 5.0 - 2.5)
            .collect();

        let mut cpu = base.clone();
        mutate_genomes_cpu(&mut cpu, GENES, rate, seed);
        let mut gpu = base.clone();
        ev.mutate_genomes(&mut gpu, GENES, rate, seed);
        assert_eq!(ev.last_route, EvolveRoute::Gpu);
        assert_genes_eq(&gpu, &cpu);
        assert_eq!(chunk_count(total, GENES), 3);

        // Re-running the same GPU mutation is bit-identical.
        let mut again = base.clone();
        ev.mutate_genomes(&mut again, GENES, rate, seed);
        assert_genes_eq(&again, &gpu);
        drop(cpu);
        drop(gpu);
        drop(again);
        drop(base);
        drop(ev);

        // Crossover across all 100k genomes (uniform and two-point) is also
        // chunked and bit-exact. Generate fresh parents to keep peak memory
        // bounded for the test.
        let a: Vec<f32> = (0..total)
            .map(|i| (mix32(i as u32 ^ 0x51ee_d001) as f32 / u32::MAX as f32) * 4.0 - 2.0)
            .collect();
        let b: Vec<f32> = (0..total)
            .map(|i| (mix32(i as u32 ^ 0x51ee_d002) as f32 / u32::MAX as f32) * 4.0 - 2.0)
            .collect();
        let mut ev = GpuEvolver::new();
        let Some(_info) = enable_or_skip(&mut ev) else {
            return;
        };
        for mode in [CrossoverMode::Uniform, CrossoverMode::TwoPoint] {
            let cpu = crossover_batch_cpu(&a, &b, GENES, mode, 0x100_0000_c0de);
            let gpu = ev.crossover_batch(&a, &b, GENES, mode, 0x100_0000_c0de);
            assert_eq!(ev.last_route, EvolveRoute::Gpu, "{mode:?}");
            assert_genes_eq(&gpu, &cpu);
        }
    }

    #[test]
    #[ignore = "100k-agent benchmark; run with --ignored --nocapture"]
    fn bench_100k_agents_evolution() {
        const GENOMES: usize = 100_000;
        const GENES: usize = 229; // default lab shape 8 x 16 x 5
        let total = GENOMES * GENES;
        let mut rng = StdRng::seed_from_u64(0x100_000);
        let base = random_genes(&mut rng, total);
        let rate = 0.1f32;
        let seed = 0xfeed_face_00c0_ffeeu64;

        let mut ev = GpuEvolver::new();
        let info = ev.enable();
        eprintln!(
            "[bench-evolution-100k] adapter={:?} backend={:?} available={} genomes={GENOMES} \
             genes_per_genome={GENES} total_genes={total} chunks={}",
            info.adapter,
            info.backend,
            info.available,
            chunk_count(total, GENES)
        );

        let mut cpu = base.clone();
        let t = Instant::now();
        mutate_genomes_cpu(&mut cpu, GENES, rate, seed);
        let cpu_ms = t.elapsed().as_secs_f64() * 1000.0;

        if !info.available {
            eprintln!(
                "[bench-evolution-100k] gpu=unavailable ({}); cpu mutation={cpu_ms:.3}ms",
                info.reason.as_deref().unwrap_or("no adapter")
            );
            return;
        }

        // Warm up the device/pipelines/workspace without polluting the timed
        // input; the timed run starts from the same base genes as the CPU one.
        let mut warm = base.clone();
        ev.mutate_genomes(&mut warm, GENES, rate, seed);
        drop(warm);
        let mut gpu = base.clone();
        let t = Instant::now();
        ev.mutate_genomes(&mut gpu, GENES, rate, seed);
        let gpu_ms = t.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(ev.last_route, EvolveRoute::Gpu);
        assert_genes_eq(&gpu, &cpu);
        eprintln!(
            "[bench-evolution-100k] op=mutate cpu={cpu_ms:.3}ms gpu={gpu_ms:.3}ms \
             speedup={:.2}x route={:?}",
            cpu_ms / gpu_ms.max(1e-9),
            ev.last_route
        );
        drop(cpu);
        drop(gpu);

        // Crossover, both strategies, same 100k genomes.
        let a = base;
        let b = random_genes(&mut rng, total);
        for mode in [CrossoverMode::Uniform, CrossoverMode::TwoPoint] {
            let t = Instant::now();
            let cpu_child = crossover_batch_cpu(&a, &b, GENES, mode, seed);
            let cpu_cross_ms = t.elapsed().as_secs_f64() * 1000.0;

            let t = Instant::now();
            let gpu_child = ev.crossover_batch(&a, &b, GENES, mode, seed);
            let gpu_cross_ms = t.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(ev.last_route, EvolveRoute::Gpu);
            assert_genes_eq(&gpu_child, &cpu_child);
            eprintln!(
                "[bench-evolution-100k] op=crossover-{mode:?} cpu={cpu_cross_ms:.3}ms \
                 gpu={gpu_cross_ms:.3}ms speedup={:.2}x route={:?}",
                cpu_cross_ms / gpu_cross_ms.max(1e-9),
                ev.last_route
            );
        }
    }
}
