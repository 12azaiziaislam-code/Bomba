//! Optional GPU compute for language / neural-adjacent workloads.
//!
//! The simulation's citizen brains and private proto-lexicons are small and
//! highly branchy, so running each one on the GPU would lose more to dispatch
//! than it gains. What *does* batch naturally is the language grounding step:
//! every agent has an 8-axis context vector and its lexicon asks "which known
//! context is nearest?". At population scale that becomes `agents x entries`
//! independent distance evaluations, which maps cleanly onto a compute shader.
//!
//! Design rules:
//! * CPU is always compiled and always works.
//! * The GPU path is opt-in, never touched during `Simulation::new`, so startup
//!   cannot stall on driver or adapter discovery.
//! * Any GPU failure (no adapter, oversize batch, device error, timeout) falls
//!   back to the CPU kernel instead of panicking.
//! * The GPU kernel mirrors the CPU operation order and is tested for parity.
//!
//! Build with `--features gpu` to enable the wgpu backend. Without the feature
//! this module still exposes the same API and reports the blocker in
//! [`probe`]/[`GpuInfo`].

use crate::sim::proto_language::CONTEXT_DIM;

/// Maximum number of query contexts submitted in a single GPU dispatch.
/// 65_536 queries * 8 axes * 4 bytes = 2 MiB for the query buffer.
pub const MAX_GPU_QUERIES: usize = 65_536;
/// Maximum number of lexicon entries in a single GPU dispatch.
/// 262_144 entries * 8 axes * 4 bytes = 8 MiB for the entry buffer. Large
/// enough for a whole-population grounding batch (`max_beings` 2_200 * the
/// 96-entry lexicon cap is ~211k rows).
pub const MAX_GPU_ENTRIES: usize = 262_144;
/// Absolute tolerance used by the CPU/GPU parity tests. Distances are in the
/// same 0..~46 range as [`crate::sim::proto_language::ContextVec::distance`].
pub const PARITY_TOLERANCE: f32 = 1e-3;
/// Minimum number of `query x entry` distance evaluations before a dispatch is
/// worth its fixed cost (buffer creation, submit, map/readback).
///
/// Below this the deterministic CPU kernel wins by a wide margin; the listener
/// learning pass normally lands far under it, so typical ticks stay on the CPU
/// even with the `gpu` feature compiled and enabled. The benchmark
/// `gpu_bench_language_grounding` measures the real crossover on this machine.
pub const GPU_MIN_BATCH_PAIRS: usize = 131_072;

/// Which kernel served the most recent [`Accelerator`] request. Diagnostic /
/// test-facing: the API always returns one result per query regardless.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BatchRoute {
    #[default]
    Cpu,
    Gpu,
}

/// Result of one nearest-context query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NearestMatch {
    /// Euclidean distance in the same scale as `ContextVec::distance`.
    pub distance: f32,
    /// Index of the winning entry, or 0 when the entry set was empty.
    pub index: u32,
}

/// Why a GPU request could not be served. Kept diagnostic-only: the public
/// accelerator API always degrades to CPU instead of surfacing these.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuError {
    /// Built without `--features gpu`.
    FeatureNotCompiled,
    /// Feature compiled but no suitable adapter was found.
    NoAdapter,
    /// Adapter/device initialization failed.
    Init(String),
    /// Inputs exceed [`MAX_GPU_QUERIES`] / [`MAX_GPU_ENTRIES`].
    BatchTooLarge { queries: usize, entries: usize },
    /// Dispatch, mapping, or readback failed or timed out.
    Execution(String),
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuError::FeatureNotCompiled => write!(f, "built without the `gpu` feature"),
            GpuError::NoAdapter => write!(f, "no suitable GPU adapter found"),
            GpuError::Init(e) => write!(f, "GPU initialization failed: {e}"),
            GpuError::BatchTooLarge { queries, entries } => write!(
                f,
                "batch too large for bounded GPU buffers (queries={queries}, entries={entries})"
            ),
            GpuError::Execution(e) => write!(f, "GPU execution failed: {e}"),
        }
    }
}

/// Adapter/capability summary. Safe to query without creating a device.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuInfo {
    /// Whether this binary was compiled with the `gpu` feature.
    pub feature_compiled: bool,
    /// Whether a usable adapter was detected.
    pub available: bool,
    /// Whether the accelerator currently routes work to the GPU.
    pub enabled: bool,
    pub adapter: Option<String>,
    pub backend: Option<String>,
    pub device_type: Option<String>,
    pub max_queries: usize,
    pub max_entries: usize,
    /// Human-readable blocker when the GPU path is unavailable.
    pub reason: Option<String>,
}

impl GpuInfo {
    fn cpu_only(reason: impl Into<String>) -> Self {
        Self {
            feature_compiled: false,
            available: false,
            enabled: false,
            adapter: None,
            backend: None,
            device_type: None,
            max_queries: MAX_GPU_QUERIES,
            max_entries: MAX_GPU_ENTRIES,
            reason: Some(reason.into()),
        }
    }
}

/// True when the batch fits the bounded GPU buffers.
pub fn batch_fits_gpu(queries: usize, entries: usize) -> bool {
    queries <= MAX_GPU_QUERIES && entries <= MAX_GPU_ENTRIES
}

/// True when the batch is large enough that a GPU dispatch can beat the CPU
/// kernel. `pairs` is the number of distance evaluations actually requested
/// (sum of the per-query entry-range lengths).
pub fn batch_worth_gpu(queries: usize, entries: usize, pairs: usize) -> bool {
    queries > 0 && entries > 0 && pairs >= GPU_MIN_BATCH_PAIRS && batch_fits_gpu(queries, entries)
}

/// CPU reference kernel. This is the ground truth for parity tests and the
/// fallback used whenever the GPU path is disabled or cannot run.
///
/// It deliberately mirrors `ContextVec::distance` exactly: each axis is scaled
/// by 1/1000, squared, summed in axis order, then square-rooted. The minimum is
/// chosen with a strict `<` so ties keep the lowest index (same as the shader).
pub fn nearest_matches_cpu(
    queries: &[[i16; CONTEXT_DIM]],
    entries: &[[i16; CONTEXT_DIM]],
) -> Vec<NearestMatch> {
    let mut out = Vec::with_capacity(queries.len());
    for q in queries {
        out.push(nearest_in_slice(q, entries, 0, entries.len()));
    }
    out
}

/// One query against `entries[start..start + len]`, using
/// [`crate::sim::proto_language::ContextVec::distance`] so the CPU fallback is
/// bit-identical to the per-lexicon scan in listener learning.
fn nearest_in_slice(
    q: &[i16; CONTEXT_DIM],
    entries: &[[i16; CONTEXT_DIM]],
    start: usize,
    len: usize,
) -> NearestMatch {
    if entries.is_empty() || len == 0 {
        return NearestMatch {
            distance: f32::INFINITY,
            index: 0,
        };
    }
    let end = start.saturating_add(len).min(entries.len());
    if end <= start {
        return NearestMatch {
            distance: f32::INFINITY,
            index: 0,
        };
    }
    let qv = crate::sim::proto_language::ContextVec::new(*q);
    let mut best = f32::INFINITY;
    let mut best_idx = 0u32;
    for (j, e) in entries[start..end].iter().enumerate() {
        let dist = qv.distance(crate::sim::proto_language::ContextVec::new(*e));
        if dist < best {
            best = dist;
            best_idx = (start + j) as u32;
        }
    }
    NearestMatch {
        distance: best,
        index: best_idx,
    }
}

/// Ranged CPU reference: query `i` only considers
/// `entries[starts[i]..starts[i] + lens[i]]`.
///
/// This is the per-listener grounding shape: every creature's context is
/// compared only against its *own* lexicon, concatenated into one flat entry
/// array. Missing ranges default to "all entries"; out-of-bounds ranges clamp.
pub fn nearest_matches_ranged_cpu(
    queries: &[[i16; CONTEXT_DIM]],
    entries: &[[i16; CONTEXT_DIM]],
    starts: &[u32],
    lens: &[u32],
) -> Vec<NearestMatch> {
    let mut out = Vec::with_capacity(queries.len());
    for (i, q) in queries.iter().enumerate() {
        let start = starts.get(i).copied().unwrap_or(0) as usize;
        let len = lens
            .get(i)
            .copied()
            .unwrap_or(entries.len() as u32) as usize;
        out.push(nearest_in_slice(q, entries, start, len));
    }
    out
}

/// Pure CPU entry point, independent of build features.
pub fn nearest_matches(
    queries: &[[i16; CONTEXT_DIM]],
    entries: &[[i16; CONTEXT_DIM]],
) -> Vec<NearestMatch> {
    nearest_matches_cpu(queries, entries)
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
    n_queries: u32,
    n_entries: u32,
    dim: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> queries: array<i32>;
@group(0) @binding(2) var<storage, read> entries: array<i32>;
@group(0) @binding(3) var<storage, read> starts: array<u32>;
@group(0) @binding(4) var<storage, read> lens: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_dist: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_idx: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let qi = gid.x;
    if (qi >= params.n_queries) {
        return;
    }
    let len = lens[qi];
    if (len == 0u) {
        out_dist[qi] = bitcast<f32>(0x7f800000u);
        out_idx[qi] = 0u;
        return;
    }
    let start = starts[qi];
    var best = 3.402823466e+38;
    var best_i = 0u;
    let base = qi * params.dim;
    for (var j: u32 = 0u; j < len; j = j + 1u) {
        var sum = 0.0;
        let ebase = (start + j) * params.dim;
        for (var k: u32 = 0u; k < params.dim; k = k + 1u) {
            let d = (f32(queries[base + k]) - f32(entries[ebase + k])) / 1000.0;
            sum = sum + d * d;
        }
        let dist = sqrt(sum);
        if (dist < best) {
            best = dist;
            best_i = start + j;
        }
    }
    out_dist[qi] = best;
    out_idx[qi] = best_i;
}
"#;

    /// Minimal executor for wgpu futures. The futures used here resolve without
    /// timers or external IO, so a spinning no-op waker is sufficient and avoids
    /// pulling in an async runtime dependency.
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

    /// Probe one backend at a time. A single broken backend (observed with
    /// DXGI in remote/headless sessions) must not prevent Vulkan from working.
    /// Each probe is isolated on its own thread and bounded by a timeout.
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
        rx.recv_timeout(Duration::from_secs(2))
            .map_err(|_| ())
    }

    fn backend_candidates() -> Vec<wgpu::Backends> {
        // Discrete-capable APIs first. Only compiled backends yield adapters;
        // unsupported bits are harmless.
        [
            wgpu::Backends::VULKAN,
            wgpu::Backends::DX12,
            wgpu::Backends::METAL,
            wgpu::Backends::GL,
        ]
        .into_iter()
        .collect()
    }

    fn info_from(ai: &wgpu::AdapterInfo) -> GpuInfo {
        GpuInfo {
            feature_compiled: true,
            available: true,
            enabled: true,
            adapter: Some(ai.name.clone()),
            backend: Some(format!("{:?}", ai.backend)),
            device_type: Some(format!("{:?}", ai.device_type)),
            max_queries: MAX_GPU_QUERIES,
            max_entries: MAX_GPU_ENTRIES,
            reason: None,
        }
    }

    static CACHE: std::sync::OnceLock<(GpuInfo, Option<wgpu::Backends>)> =
        std::sync::OnceLock::new();

    /// Read the cached detection result without running detection.
    pub(super) fn cached_probe() -> Option<GpuInfo> {
        CACHE.get().map(|(info, _)| info.clone())
    }

    /// Adapter discovery is cached process-wide and never runs during startup.
    /// Returns the capability snapshot plus the backend that worked.
    pub(super) fn probe_impl() -> (GpuInfo, Option<wgpu::Backends>) {
        CACHE
            .get_or_init(|| {
                let mut notes: Vec<String> = Vec::new();
                for backends in backend_candidates() {
                    match probe_backend(backends) {
                        Ok(Some(ai)) => return (info_from(&ai), Some(backends)),
                        Ok(None) => notes.push(format!("{backends:?}: no adapter")),
                        Err(()) => notes.push(format!("{backends:?}: timed out")),
                    }
                }
                (
                    GpuInfo {
                        feature_compiled: true,
                        available: false,
                        enabled: false,
                        max_queries: MAX_GPU_QUERIES,
                        max_entries: MAX_GPU_ENTRIES,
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

    /// Create the device off-thread with a hard timeout. A wedged driver can
    /// otherwise hang the caller indefinitely; on timeout we simply keep using
    /// the CPU kernel.
    pub(super) fn kernel_with_timeout(backends: wgpu::Backends) -> Result<Kernel, GpuError> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(Kernel::new(backends));
        });
        match rx.recv_timeout(Duration::from_secs(6)) {
            Ok(result) => result,
            Err(_) => Err(GpuError::Init(
                "GPU device creation timed out (driver did not respond within 6s)".into(),
            )),
        }
    }

    pub(super) struct Kernel {
        device: wgpu::Device,
        queue: wgpu::Queue,
        pipeline: wgpu::ComputePipeline,
        pub(super) info: GpuInfo,
    }

    impl Kernel {
        pub(super) fn new(backends: wgpu::Backends) -> Result<Self, GpuError> {
            let instance = new_instance(backends);
            let adapter = instance
                .enumerate_adapters(backends)
                .into_iter()
                .max_by_key(|a| rank(&a.get_info()))
                .ok_or(GpuError::NoAdapter)?;
            let ai = adapter.get_info();
            let (device, queue) = block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("genesis-gpu-compute"),
                    required_features: wgpu::Features::empty(),
                    // The ranged kernel needs six storage buffers (queries,
                    // entries, starts, lens, distances, indices); the downlevel
                    // default only allows four per stage.
                    required_limits: wgpu::Limits {
                        max_storage_buffers_per_shader_stage: 8,
                        ..wgpu::Limits::downlevel_defaults()
                    },
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            ))
            .map_err(|e| GpuError::Init(e.to_string()))?;

            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("nearest-context"),
                source: wgpu::ShaderSource::Wgsl(SHADER.into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("nearest-context-pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

            let info = GpuInfo {
                feature_compiled: true,
                available: true,
                enabled: true,
                adapter: Some(ai.name),
                backend: Some(format!("{:?}", ai.backend)),
                device_type: Some(format!("{:?}", ai.device_type)),
                max_queries: MAX_GPU_QUERIES,
                max_entries: MAX_GPU_ENTRIES,
                reason: None,
            };
            Ok(Self {
                device,
                queue,
                pipeline,
                info,
            })
        }

        fn storage_buffer(&self, label: &str, bytes: &[u8]) -> wgpu::Buffer {
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.len() as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: true,
            });
            buffer
                .slice(..)
                .get_mapped_range_mut()
                .copy_from_slice(bytes);
            buffer.unmap();
            buffer
        }

        pub(super) fn run(
            &self,
            queries: &[[i16; CONTEXT_DIM]],
            entries: &[[i16; CONTEXT_DIM]],
        ) -> Result<Vec<NearestMatch>, GpuError> {
            let n = queries.len();
            let starts = vec![0u32; n];
            let lens = vec![entries.len() as u32; n];
            self.run_ranged(queries, entries, &starts, &lens)
        }

        pub(super) fn run_ranged(
            &self,
            queries: &[[i16; CONTEXT_DIM]],
            entries: &[[i16; CONTEXT_DIM]],
            starts: &[u32],
            lens: &[u32],
        ) -> Result<Vec<NearestMatch>, GpuError> {
            let n = queries.len();
            let m = entries.len();
            if n == 0 {
                return Ok(Vec::new());
            }
            if m == 0 || lens.iter().take(n).all(|&l| l == 0) {
                return Ok(vec![
                    NearestMatch {
                        distance: f32::INFINITY,
                        index: 0,
                    };
                    n
                ]);
            }
            if !batch_fits_gpu(n, m) {
                return Err(GpuError::BatchTooLarge {
                    queries: n,
                    entries: m,
                });
            }

            let mut q_bytes = Vec::with_capacity(n * CONTEXT_DIM * 4);
            for q in queries {
                for &v in q {
                    q_bytes.extend_from_slice(&(v as i32).to_le_bytes());
                }
            }
            let mut e_bytes = Vec::with_capacity(m * CONTEXT_DIM * 4);
            for e in entries {
                for &v in e {
                    e_bytes.extend_from_slice(&(v as i32).to_le_bytes());
                }
            }
            let mut start_bytes = Vec::with_capacity(n * 4);
            let mut len_bytes = Vec::with_capacity(n * 4);
            for i in 0..n {
                let start = starts.get(i).copied().unwrap_or(0);
                let len = lens.get(i).copied().unwrap_or(m as u32);
                start_bytes.extend_from_slice(&start.to_le_bytes());
                len_bytes.extend_from_slice(&len.to_le_bytes());
            }

            let q_buf = self.storage_buffer("queries", &q_bytes);
            let e_buf = self.storage_buffer("entries", &e_bytes);
            let s_buf = self.storage_buffer("ranges-start", &start_bytes);
            let l_buf = self.storage_buffer("ranges-len", &len_bytes);

            let mut params = Vec::with_capacity(16);
            params.extend_from_slice(&(n as u32).to_le_bytes());
            params.extend_from_slice(&(m as u32).to_le_bytes());
            params.extend_from_slice(&(CONTEXT_DIM as u32).to_le_bytes());
            params.extend_from_slice(&0u32.to_le_bytes());
            let p_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("params"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM,
                mapped_at_creation: true,
            });
            p_buf
                .slice(..)
                .get_mapped_range_mut()
                .copy_from_slice(&params);
            p_buf.unmap();

            let out_bytes = (n * 4) as u64;
            let d_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("out-dist"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let i_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("out-index"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: out_bytes * 2,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let layout = self.pipeline.get_bind_group_layout(0);
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("nearest-context-bind-group"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: p_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: q_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: e_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: s_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: l_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: d_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: i_buf.as_entire_binding(),
                    },
                ],
            });

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("nearest-context-encoder"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("nearest-context-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                let groups = ((n as u32) + 63) / 64;
                pass.dispatch_workgroups(groups, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&d_buf, 0, &readback, 0, out_bytes);
            encoder.copy_buffer_to_buffer(&i_buf, 0, &readback, out_bytes, out_bytes);
            self.queue.submit(Some(encoder.finish()));

            let slice = readback.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = self.device.poll(wgpu::Maintain::Wait);
            rx.recv_timeout(Duration::from_secs(10))
                .map_err(|_| GpuError::Execution("readback timed out".into()))?
                .map_err(|e| GpuError::Execution(e.to_string()))?;

            let data = slice.get_mapped_range();
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let db = &data[i * 4..i * 4 + 4];
                let ib = &data[out_bytes as usize + i * 4..out_bytes as usize + i * 4 + 4];
                let distance = f32::from_le_bytes([db[0], db[1], db[2], db[3]]);
                let index = u32::from_le_bytes([ib[0], ib[1], ib[2], ib[3]]);
                out.push(NearestMatch { distance, index });
            }
            drop(data);
            readback.unmap();
            Ok(out)
        }
    }
}

/// Detects GPU capability without creating a device.
///
/// Detection runs one backend at a time on a worker thread with a 2s bound per
/// backend and is cached process-wide. It is still an explicit action: the
/// simulation never calls it during startup, and `Accelerator::info` only reads
/// the cache. Worst case on a machine with no responsive driver is a few
/// seconds on the first call; later calls are instant.
pub fn probe() -> GpuInfo {
    #[cfg(feature = "gpu")]
    {
        backend::probe_impl().0
    }
    #[cfg(not(feature = "gpu"))]
    {
        GpuInfo::cpu_only(GpuError::FeatureNotCompiled.to_string())
    }
}

/// Lazily-initialized compute accelerator.
///
/// `new()` does no GPU work. The device is only created by [`enable`], so a
/// normal simulation start is unaffected by drivers or adapter enumeration.
///
/// [`enable`]: Accelerator::enable
#[derive(Default)]
pub struct Accelerator {
    enabled: bool,
    #[cfg(feature = "gpu")]
    kernel: Option<backend::Kernel>,
    /// Set after the first `enable()` so a wedged driver is never retried on
    /// every frame. `reset` builds a fresh accelerator.
    init_attempted: bool,
    /// Last reason the GPU path was skipped; useful for UI/debug reporting.
    pub last_fallback_reason: Option<String>,
    /// Which kernel served the most recent batch request.
    pub last_route: BatchRoute,
    /// Distance evaluations requested by the most recent batch.
    pub last_batch_pairs: usize,
    /// Wall-clock time of the most recent successful GPU dispatch, in
    /// milliseconds. `None` until a kernel actually runs (or after `disable`).
    /// Diagnostic only; the panel labels it as an idle placeholder.
    pub last_kernel_ms: Option<f64>,
}

impl Accelerator {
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

    /// Try to initialize the GPU path. Returns the resulting capability info.
    /// On any failure the accelerator stays in CPU mode.
    pub fn enable(&mut self) -> GpuInfo {
        #[cfg(feature = "gpu")]
        {
            if let Some(k) = &self.kernel {
                self.enabled = true;
                let mut info = k.info.clone();
                info.enabled = true;
                return info;
            }
            if self.init_attempted {
                // Do not hammer a driver that already failed or timed out.
                let mut info = self.info();
                info.enabled = false;
                return info;
            }
            self.init_attempted = true;

            let (caps, backend) = backend::probe_impl();
            let Some(backends) = backend else {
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
            let info = GpuInfo::cpu_only(GpuError::FeatureNotCompiled.to_string());
            self.last_fallback_reason = info.reason.clone();
            info
        }
    }

    pub fn disable(&mut self) {
        self.enabled = false;
        self.last_kernel_ms = None;
        #[cfg(feature = "gpu")]
        {
            self.kernel = None;
        }
    }

    /// Current capability snapshot. Never runs adapter discovery: before the
    /// first `enable()` this reports "not probed yet", so per-frame UI calls
    /// cannot stall the simulation.
    pub fn info(&self) -> GpuInfo {
        #[cfg(feature = "gpu")]
        {
            if let Some(k) = &self.kernel {
                let mut info = k.info.clone();
                info.enabled = self.enabled;
                return info;
            }
            let mut info = backend::cached_probe().unwrap_or_else(|| GpuInfo {
                feature_compiled: true,
                available: false,
                enabled: false,
                max_queries: MAX_GPU_QUERIES,
                max_entries: MAX_GPU_ENTRIES,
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
            let mut info = GpuInfo::cpu_only(GpuError::FeatureNotCompiled.to_string());
            info.enabled = false;
            if let Some(reason) = &self.last_fallback_reason {
                info.reason = Some(reason.clone());
            }
            info
        }
    }

    /// Nearest-context kernel with automatic fallback.
    ///
    /// Uses the GPU only when enabled, the batch fits the bounded buffers, and
    /// it is large enough to pay for a dispatch; otherwise it computes on the
    /// CPU. This method never panics on GPU failure and always returns one
    /// result per query.
    pub fn nearest_matches(
        &mut self,
        queries: &[[i16; CONTEXT_DIM]],
        entries: &[[i16; CONTEXT_DIM]],
    ) -> Vec<NearestMatch> {
        let n = queries.len();
        let full_starts = if n == 0 {
            Vec::new()
        } else {
            vec![0u32; n]
        };
        let full_lens = if n == 0 {
            Vec::new()
        } else {
            vec![entries.len() as u32; n]
        };
        self.nearest_matches_ranged(queries, entries, &full_starts, &full_lens)
    }

    /// Ranged nearest-context kernel: query `i` only considers
    /// `entries[starts[i]..starts[i] + lens[i]]`.
    ///
    /// This is the shape the listener grounding pass needs: every creature's
    /// situation vector is compared only against its own private lexicon, and
    /// all lexicons are concatenated into one flat entry array so a whole tick
    /// is a single batch. Returns absolute indices into `entries`.
    pub fn nearest_matches_ranged(
        &mut self,
        queries: &[[i16; CONTEXT_DIM]],
        entries: &[[i16; CONTEXT_DIM]],
        starts: &[u32],
        lens: &[u32],
    ) -> Vec<NearestMatch> {
        let n = queries.len();
        let pairs: usize = (0..n)
            .map(|i| lens.get(i).copied().unwrap_or(entries.len() as u32) as usize)
            .sum();
        self.last_batch_pairs = pairs;
        self.last_route = BatchRoute::Cpu;

        #[cfg(feature = "gpu")]
        {
            if self.enabled && batch_worth_gpu(n, entries.len(), pairs) {
                if let Some(k) = &self.kernel {
                    let started = std::time::Instant::now();
                    let result = k.run_ranged(queries, entries, starts, lens);
                    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
                    match result {
                        Ok(v) => {
                            self.last_kernel_ms = Some(elapsed_ms);
                            self.last_fallback_reason = None;
                            self.last_route = BatchRoute::Gpu;
                            return v;
                        }
                        Err(e) => {
                            self.last_fallback_reason = Some(e.to_string());
                        }
                    }
                }
            }
        }
        if self.enabled
            && self.last_fallback_reason.is_none()
            && batch_worth_gpu(n, entries.len(), pairs)
        {
            self.last_fallback_reason = Some(GpuError::NoAdapter.to_string());
        }
        nearest_matches_ranged_cpu(queries, entries, starts, lens)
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

    fn random_contexts<R: Rng>(rng: &mut R, n: usize) -> Vec<[i16; CONTEXT_DIM]> {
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

    #[test]
    fn cpu_kernel_matches_context_distance_reference() {
        use crate::sim::proto_language::ContextVec;
        let q = [100, -200, 300, -400, 500, -600, 700, -800];
        let e = [90, -210, 280, -380, 520, -590, 680, -830];
        let got = nearest_matches_cpu(&[q], &[e]);
        let expect = ContextVec::new(q).distance(ContextVec::new(e));
        assert!((got[0].distance - expect).abs() < 1e-6);
        assert_eq!(got[0].index, 0);
    }

    #[test]
    fn cpu_kernel_is_deterministic_and_tie_breaks_to_lowest_index() {
        let q = [[0i16; CONTEXT_DIM]];
        let e = [[0i16; CONTEXT_DIM], [0i16; CONTEXT_DIM], [1i16; CONTEXT_DIM]];
        let a = nearest_matches_cpu(&q, &e);
        let b = nearest_matches_cpu(&q, &e);
        assert_eq!(a, b);
        assert_eq!(a[0].index, 0, "ties must keep the lowest index");
        assert_eq!(a[0].distance, 0.0);
    }

    #[test]
    fn empty_inputs_are_well_defined() {
        let q = [[0i16; CONTEXT_DIM]];
        let empty: [[i16; CONTEXT_DIM]; 0] = [];
        assert!(nearest_matches_cpu(&[], &empty).is_empty());
        let r = nearest_matches_cpu(&q, &empty);
        assert_eq!(r.len(), 1);
        assert!(r[0].distance.is_infinite());
    }

    #[test]
    fn accelerator_construction_does_not_touch_the_gpu() {
        // Startup must not enumerate adapters or create a device.
        let start = Instant::now();
        let acc = Accelerator::new();
        assert!(!acc.is_enabled());
        assert!(!acc.is_initialized());
        assert!(start.elapsed().as_millis() < 250);
    }

    fn assert_matches(got: &[NearestMatch], expect: &[NearestMatch]) {
        assert_eq!(got.len(), expect.len());
        for (g, e) in got.iter().zip(expect.iter()) {
            assert_eq!(g.index, e.index, "winning entry must match reference");
            assert!(
                (g.distance - e.distance).abs() <= PARITY_TOLERANCE,
                "distance out of tolerance: got={} expect={}",
                g.distance,
                e.distance
            );
        }
    }

    #[test]
    fn fallback_works_when_disabled_or_unavailable() {
        let mut rng = StdRng::seed_from_u64(7);
        let queries = random_contexts(&mut rng, 512);
        let entries = random_contexts(&mut rng, 96);
        let reference = nearest_matches_cpu(&queries, &entries);

        let mut acc = Accelerator::new();
        // CPU path, never enabled.
        assert_eq!(acc.nearest_matches(&queries, &entries), reference);

        // Enabling may fail on machines without a GPU; either way results must
        // match the CPU reference and no panic may occur.
        let _info = acc.enable();
        assert_matches(&acc.nearest_matches(&queries, &entries), &reference);

        acc.disable();
        assert_eq!(acc.nearest_matches(&queries, &entries), reference);
    }

    #[test]
    fn gpu_limits_bound_the_buffers() {
        assert!(batch_fits_gpu(MAX_GPU_QUERIES, MAX_GPU_ENTRIES));
        assert!(!batch_fits_gpu(MAX_GPU_QUERIES + 1, 1));
        assert!(!batch_fits_gpu(1, MAX_GPU_ENTRIES + 1));

        // Worst-case device-side allocation stays in the low teens of MiB.
        let query_bytes = MAX_GPU_QUERIES * CONTEXT_DIM * 4;
        let entry_bytes = MAX_GPU_ENTRIES * CONTEXT_DIM * 4;
        let output_bytes = MAX_GPU_QUERIES * 4 * 3; // dist + index + readback copy
        let range_bytes = MAX_GPU_QUERIES * 4 * 2; // start + len
        assert!(
            query_bytes + entry_bytes + output_bytes + range_bytes <= 16 * 1024 * 1024
        );
        // And a whole-population grounding batch (~2_200 agents * 96 entries)
        // fits inside the bounded entry buffer.
        assert!(batch_fits_gpu(2_200, 2_200 * 96));
    }

    #[test]
    fn cpu_ranged_kernel_matches_the_unranged_kernel() {
        let mut rng = StdRng::seed_from_u64(21);
        let entries = random_contexts(&mut rng, 300);
        let queries = random_contexts(&mut rng, 40);
        let full_starts = vec![0u32; queries.len()];
        let full_lens = vec![entries.len() as u32; queries.len()];
        assert_eq!(
            nearest_matches_ranged_cpu(&queries, &entries, &full_starts, &full_lens),
            nearest_matches_cpu(&queries, &entries)
        );

        // Per-listener slices: result must be the min inside that slice with an
        // absolute index, exactly like the old per-lexicon scan.
        let starts = vec![0u32, 100, 250];
        let lens = vec![100u32, 150, 50];
        let q = random_contexts(&mut rng, 3);
        let got = nearest_matches_ranged_cpu(&q, &entries, &starts, &lens);
        for i in 0..3 {
            let s = starts[i] as usize;
            let e = s + lens[i] as usize;
            let local = nearest_matches_cpu(&[q[i]], &entries[s..e]);
            assert_eq!(got[i].index as usize, s + local[0].index as usize);
            assert!((got[i].distance - local[0].distance).abs() < 1e-9);
        }
    }

    #[test]
    fn gpu_batch_threshold_keeps_small_batches_on_cpu() {
        let mut rng = StdRng::seed_from_u64(31);
        let queries = random_contexts(&mut rng, 128);
        let entries = random_contexts(&mut rng, 64);
        let pairs = queries.len() * entries.len();
        assert!(!batch_worth_gpu(queries.len(), entries.len(), pairs));
        assert!(!batch_worth_gpu(0, entries.len(), 0));

        let mut acc = Accelerator::new();
        let _ = acc.enable();
        let got = acc.nearest_matches(&queries, &entries);
        assert_eq!(
            acc.last_route,
            BatchRoute::Cpu,
            "small batches must stay on the deterministic CPU kernel"
        );
        assert_eq!(acc.last_batch_pairs, pairs);
        assert_eq!(got, nearest_matches_cpu(&queries, &entries));

        // A batch above the threshold and inside the buffer caps is eligible.
        assert!(batch_worth_gpu(4_000, 2_000, 8_000_000));
        assert!(!batch_worth_gpu(MAX_GPU_QUERIES + 1, 8, 8_000_000));
        assert!(!batch_worth_gpu(8, MAX_GPU_ENTRIES + 1, 8_000_000));
    }

    #[test]
    fn gpu_disabled_matches_cpu() {
        // With the feature off (and before any `enable()`) results must be
        // bit-identical to the CPU reference and the route must stay CPU.
        let mut rng = StdRng::seed_from_u64(41);
        let queries = random_contexts(&mut rng, 256);
        let entries = random_contexts(&mut rng, 48);
        let reference = nearest_matches_cpu(&queries, &entries);

        let mut acc = Accelerator::new();
        assert!(!acc.is_enabled());
        assert_eq!(acc.nearest_matches(&queries, &entries), reference);
        assert_eq!(acc.last_route, BatchRoute::Cpu);

        #[cfg(not(feature = "gpu"))]
        {
            assert!(!probe().feature_compiled);
            let info = acc.enable();
            assert!(!info.enabled && !info.available);
            assert_eq!(acc.nearest_matches(&queries, &entries), reference);
            assert_eq!(acc.last_route, BatchRoute::Cpu);
        }
    }

    #[test]
    fn oversize_batch_falls_back_to_cpu_without_panic() {
        let mut rng = StdRng::seed_from_u64(11);
        // One past the GPU query cap. This must be served by the CPU.
        let queries = random_contexts(&mut rng, MAX_GPU_QUERIES + 1);
        let entries = random_contexts(&mut rng, 8);
        let mut acc = Accelerator::new();
        let _ = acc.enable();
        let got = acc.nearest_matches(&queries, &entries);
        assert_eq!(got.len(), queries.len());
        let expected = nearest_matches_cpu(&queries, &entries);
        assert_eq!(got, expected);
    }

    #[test]
    fn gpu_parity_matches_cpu_or_reports_blocker() {
        let mut rng = StdRng::seed_from_u64(1234);
        let queries = random_contexts(&mut rng, 4_000);
        let entries = random_contexts(&mut rng, 96);
        let cpu = nearest_matches_cpu(&queries, &entries);

        let mut acc = Accelerator::new();
        let info = acc.enable();
        if !info.available {
            eprintln!(
                "[gpu] parity test skipped: {}",
                info.reason.as_deref().unwrap_or("no adapter")
            );
            return;
        }
        let gpu = acc.nearest_matches(&queries, &entries);
        assert_eq!(gpu.len(), cpu.len());
        let mut worst = 0.0f32;
        for (g, c) in gpu.iter().zip(cpu.iter()) {
            assert_eq!(g.index, c.index, "winning entry must match CPU");
            let delta = (g.distance - c.distance).abs();
            worst = worst.max(delta);
            assert!(
                delta <= PARITY_TOLERANCE,
                "distance parity failed: gpu={} cpu={} delta={}",
                g.distance,
                c.distance,
                delta
            );
        }
        eprintln!(
            "[gpu] parity ok on adapter {:?} (worst delta {:.3e})",
            info.adapter, worst
        );
    }

    /// Build `listeners` synthetic private lexicons with `per` entries each.
    /// Entries cluster around a per-listener base context so the grounding
    /// radius gate (`SAME_MEANING_RADIUS`) is actually exercised.
    fn synthetic_lexicons<R: Rng>(
        rng: &mut R,
        listeners: usize,
        per: usize,
        bases: &mut Vec<[i16; CONTEXT_DIM]>,
    ) -> Vec<crate::sim::proto_language::ProtoLexicon> {
        use crate::sim::proto_language::{ContextVec, LexEntry, ProtoLexicon, SoundSeq};
        let mut out = Vec::with_capacity(listeners);
        for _ in 0..listeners {
            let base = random_contexts(rng, 1)[0];
            bases.push(base);
            let mut lex = ProtoLexicon::new();
            for _ in 0..per {
                let mut v = base;
                for x in v.iter_mut() {
                    *x = (*x as i32 + rng.gen_range(-100..=100)).clamp(-1000, 1000) as i16;
                }
                lex.entries.push(LexEntry {
                    sound: SoundSeq::random(rng),
                    context: ContextVec::new(v),
                    strength: 0.5,
                    uses: 0,
                    confidence: 0.5,
                });
            }
            out.push(lex);
        }
        out
    }

    #[test]
    fn gpu_parity_language_grounding() {
        use crate::sim::proto_language::{grounding_hints, ContextVec, GroundingHint, SoundSeq};
        let mut rng = StdRng::seed_from_u64(2024);
        // 2_560 listeners * 96 entries ≈ 221k ranges, above the dispatch
        // threshold, so this is the exact shape of a full-population tick.
        let listeners = 2_560;
        let per = 96;
        let mut bases = Vec::with_capacity(listeners);
        let lexicons = synthetic_lexicons(&mut rng, listeners, per, &mut bases);
        let mut sounds = Vec::with_capacity(listeners);
        let mut queries = Vec::with_capacity(listeners);
        for i in 0..listeners {
            // Some listeners hear a sound they already know; the rest hear a
            // novel form and must fall back to distance matching.
            let sound = if rng.gen_bool(0.1) {
                let j = rng.gen_range(0..listeners);
                let k = rng.gen_range(0..per);
                lexicons[j].entries[k].sound
            } else {
                SoundSeq::random(&mut rng)
            };
            sounds.push(Some(sound));
            queries.push(Some(ContextVec::new(bases[i])));
        }

        let reference: Vec<GroundingHint> = lexicons
            .iter()
            .zip(sounds.iter())
            .zip(queries.iter())
            .map(|((lex, sound), ctx)| {
                let exact = lex.exact_sound_index(sound.unwrap());
                GroundingHint {
                    exact,
                    same_meaning: if exact.is_none() {
                        lex.same_meaning_index(ctx.unwrap())
                    } else {
                        None
                    },
                }
            })
            .collect();

        let mut acc = Accelerator::new();
        let info = acc.enable();
        let got = grounding_hints(&lexicons, &sounds, &queries, &mut acc);
        assert_eq!(got.len(), reference.len());
        eprintln!(
            "[gpu] language grounding: adapter={:?} route={:?} pairs={} available={}",
            info.adapter, acc.last_route, acc.last_batch_pairs, info.available
        );

        if !info.available {
            // No adapter: the batch must still be served exactly by the CPU.
            eprintln!(
                "[gpu] gpu_parity_language_grounding skipped GPU compare: {}",
                info.reason.as_deref().unwrap_or("no adapter")
            );
            assert_eq!(got, reference);
            return;
        }

        let mut matched = 0usize;
        for (g, r) in got.iter().zip(reference.iter()) {
            assert_eq!(g.exact, r.exact, "exact sound index must match CPU");
            match (g.same_meaning, r.same_meaning) {
                (Some((gi, gd)), Some((ri, rd))) => {
                    assert_eq!(gi, ri, "nearest context must match CPU");
                    assert!(
                        (gd - rd).abs() <= PARITY_TOLERANCE,
                        "distance parity failed: gpu={gd} cpu={rd}"
                    );
                    matched += 1;
                }
                (None, None) => {}
                (g, r) => panic!("same_meaning mismatch: gpu={g:?} cpu={r:?}"),
            }
        }
        assert!(matched > 0, "test must exercise distance matching");
    }

    #[test]
    #[ignore = "benchmark; run with --ignored --nocapture"]
    fn gpu_bench_language_grounding() {
        // 4_000 queries x 2_000 entries = 8M distance evaluations.
        let mut rng = StdRng::seed_from_u64(77);
        let queries = random_contexts(&mut rng, 4_000);
        let entries = random_contexts(&mut rng, 2_000);
        let starts = vec![0u32; queries.len()];
        let lens = vec![entries.len() as u32; queries.len()];

        let mut acc = Accelerator::new();
        let info = acc.enable();
        eprintln!(
            "[bench-language] adapter={:?} backend={:?} available={}",
            info.adapter, info.backend, info.available
        );

        let _ = nearest_matches_cpu(&queries, &entries);
        let t = Instant::now();
        let cpu = nearest_matches_cpu(&queries, &entries);
        let cpu_ms = t.elapsed().as_secs_f64() * 1000.0;

        if !info.available {
            eprintln!(
                "[bench-language] queries={} entries={} pairs={} cpu={cpu_ms:.3}ms gpu=unavailable ({})",
                queries.len(),
                entries.len(),
                queries.len() * entries.len(),
                info.reason.as_deref().unwrap_or("no adapter")
            );
            return;
        }

        let _ = acc.nearest_matches_ranged(&queries, &entries, &starts, &lens);
        let t = Instant::now();
        let gpu = acc.nearest_matches_ranged(&queries, &entries, &starts, &lens);
        let gpu_ms = t.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(gpu.len(), cpu.len());
        assert_eq!(
            acc.last_route,
            BatchRoute::Gpu,
            "8M pairs must route to the GPU"
        );
        let worst = gpu
            .iter()
            .zip(cpu.iter())
            .map(|(g, c)| (g.distance - c.distance).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[bench-language] queries={} entries={} pairs={} cpu={cpu_ms:.3}ms gpu={gpu_ms:.3}ms speedup={:.2}x worst_delta={worst:.2e}",
            queries.len(),
            entries.len(),
            queries.len() * entries.len(),
            cpu_ms / gpu_ms.max(1e-9)
        );
    }

    #[test]
    #[ignore = "benchmark; run with --ignored --nocapture"]
    fn bench_cpu_vs_gpu_1k_10k() {
        let mut rng = StdRng::seed_from_u64(99);
        let entries = random_contexts(&mut rng, 96);
        let mut acc = Accelerator::new();
        let info = acc.enable();
        eprintln!("[bench] gpu available={} reason={:?}", info.available, info.reason);
        for &n in &[1_000usize, 10_000] {
            let queries = random_contexts(&mut rng, n);

            // Warm up and time CPU.
            let _ = nearest_matches_cpu(&queries, &entries);
            let cpu_start = Instant::now();
            let cpu = nearest_matches_cpu(&queries, &entries);
            let cpu_ms = cpu_start.elapsed().as_secs_f64() * 1000.0;

            if info.available {
                let _ = acc.nearest_matches(&queries, &entries);
                let gpu_start = Instant::now();
                let gpu = acc.nearest_matches(&queries, &entries);
                let gpu_ms = gpu_start.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(gpu.len(), cpu.len());
                let worst = gpu
                    .iter()
                    .zip(cpu.iter())
                    .map(|(g, c)| (g.distance - c.distance).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "[bench] agents={n:>5} entries={} cpu={cpu_ms:.3}ms gpu={gpu_ms:.3}ms speedup={:.2}x worst_delta={worst:.2e}",
                    entries.len(),
                    cpu_ms / gpu_ms.max(1e-9)
                );
            } else {
                eprintln!(
                    "[bench] agents={n:>5} entries={} cpu={cpu_ms:.3}ms gpu=unavailable",
                    entries.len()
                );
            }
        }
    }
}
