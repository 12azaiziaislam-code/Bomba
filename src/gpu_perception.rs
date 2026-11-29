//! Optional GPU compute for per-agent perception queries.
//!
//! Every agent asks two purely local questions each tick:
//!
//! * "Where is the nearest food / hazard?" over a coarse scalar world grid,
//! * "How many other agents are within `radius` of me?"
//!
//! Both are `agents x candidates` scans with no cross-agent data flow, which is
//! exactly the shape a compute shader batches well. This module keeps the CPU
//! reference compiled and authoritative:
//!
//! * the GPU path is opt-in via [`GpuPerception::enable`] and never probed
//!   during construction, so world startup cannot stall on a driver;
//! * every query has a bounded buffer budget ([`MAX_AGENTS`], [`MAX_GRID_W`],
//!   [`MAX_GRID_H`]) and oversize input falls back to the CPU instead of
//!   failing;
//! * any device/execution error is reported through [`GpuPerception::fallback_reason`]
//!   and the same query is served by the deterministic CPU kernel;
//! * the neighbour pass buckets agents deterministically (ascending agent index)
//!   and counts order-independently, so parity holds regardless of scheduling.
//!
//! Distances are `sqrt`, directions are `(dx, dy)` from the agent to the winning
//! cell centre. X wraps at the world seam like the planet map; Y is bounded.
//! Ties keep the lowest cell index (resources) or are irrelevant (counts).

/// Maximum agent queries submitted in one dispatch.
/// 10_000 * 8 bytes (position) = 80 KiB input, 160 KiB output.
pub const MAX_AGENTS: usize = 10_000;
/// Maximum resource-grid width accepted by the GPU path.
pub const MAX_GRID_W: usize = 128;
/// Maximum resource-grid height accepted by the GPU path.
/// 128 x 128 * 4 bytes = 64 KiB grid buffer.
pub const MAX_GRID_H: usize = 128;
/// Neighbour bucket columns. Buckets are a CPU-built counting sort so the GPU
/// only has to walk contiguous index ranges.
pub const BUCKET_COLS: usize = 64;
/// Neighbour bucket rows.
pub const BUCKET_ROWS: usize = 64;
/// Distance/direction tolerance for CPU/GPU parity.
pub const PARITY_TOLERANCE: f32 = 1e-3;

/// Which kernel served the most recent query. Diagnostic / test-facing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QueryRoute {
    #[default]
    Cpu,
    Gpu,
}

/// One nearest-resource answer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NearestHit {
    /// Euclidean distance from the agent to the cell centre.
    pub distance: f32,
    /// World-wrapped X offset to the cell centre.
    pub dx: f32,
    /// Y offset to the cell centre.
    pub dy: f32,
    /// Flat grid index of the winning cell.
    pub cell: u32,
    /// False when no positive cell exists inside the query radius.
    pub found: bool,
}

impl NearestHit {
    /// The canonical "nothing in range" answer.
    pub const NONE: Self = Self {
        distance: f32::INFINITY,
        dx: 0.0,
        dy: 0.0,
        cell: 0,
        found: false,
    };
}

/// True when the query fits the bounded GPU buffers.
pub fn fits_caps(agents: usize, grid_w: usize, grid_h: usize) -> bool {
    agents <= MAX_AGENTS && grid_w <= MAX_GRID_W && grid_h <= MAX_GRID_H
}

#[inline]
fn wrap_dx(dx: f32, world_w: f32) -> f32 {
    let half = world_w * 0.5;
    if dx > half {
        dx - world_w
    } else if dx < -half {
        dx + world_w
    } else {
        dx
    }
}

#[inline]
fn bucket_cell(x: f32, y: f32, cw: f32, ch: f32, cols: usize, rows: usize) -> usize {
    let cx = (x / cw).floor() as i32;
    let cy = ((y / ch).floor() as i32).clamp(0, rows.saturating_sub(1) as i32);
    let cx = cx.rem_euclid(cols.max(1) as i32) as usize;
    cy as usize * cols + cx
}

/// Deterministic counting sort of agents into [`BUCKET_COLS`] x [`BUCKET_ROWS`]
/// buckets. Items inside a bucket are ascending by agent index.
fn build_buckets(
    agents: &[[f32; 2]],
    world_w: f32,
    world_h: f32,
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let cols = BUCKET_COLS;
    let rows = BUCKET_ROWS;
    let cw = (world_w.max(1e-6) / cols as f32).max(1e-6);
    let ch = (world_h.max(1e-6) / rows as f32).max(1e-6);
    let mut counts = vec![0u32; cols * rows];
    for p in agents {
        counts[bucket_cell(p[0], p[1], cw, ch, cols, rows)] += 1;
    }
    let mut starts = vec![0u32; cols * rows];
    let mut total = 0u32;
    for (i, c) in counts.iter().enumerate() {
        starts[i] = total;
        total += *c;
    }
    let mut cursor = starts.clone();
    let mut items = vec![0u32; agents.len()];
    for (i, p) in agents.iter().enumerate() {
        let cell = bucket_cell(p[0], p[1], cw, ch, cols, rows);
        items[cursor[cell] as usize] = i as u32;
        cursor[cell] += 1;
    }
    (starts, counts, items)
}

/// CPU reference: nearest positive grid cell for every agent.
///
/// Scans the whole grid (bounded by the caps) in flat index order and keeps a
/// strict `<` minimum, so ties resolve to the lowest cell index. Missing grid
/// entries (short slice) count as zero. Non-finite / non-positive values are
/// ignored.
pub fn nearest_cpu(
    world_w: f32,
    world_h: f32,
    grid_w: usize,
    grid_h: usize,
    grid: &[f32],
    agents: &[[f32; 2]],
    max_radius: f32,
) -> Vec<NearestHit> {
    let mut out = Vec::with_capacity(agents.len());
    if grid_w == 0 || grid_h == 0 || world_w <= 0.0 || world_h <= 0.0 {
        out.resize(agents.len(), NearestHit::NONE);
        return out;
    }
    let cw = world_w / grid_w as f32;
    let ch = world_h / grid_h as f32;
    let diag = (world_w * world_w + world_h * world_h).sqrt();
    let radius = if max_radius.is_finite() && max_radius >= 0.0 {
        max_radius.min(diag)
    } else {
        diag
    };
    let max_r2 = radius * radius;
    for p in agents {
        let mut best = f32::INFINITY;
        let mut hit = NearestHit::NONE;
        for cy in 0..grid_h {
            let y = (cy as f32 + 0.5) * ch;
            let dy = y - p[1];
            if dy * dy > max_r2 {
                continue;
            }
            for cx in 0..grid_w {
                let idx = cy * grid_w + cx;
                let v = grid.get(idx).copied().unwrap_or(0.0);
                if !(v > 0.0) {
                    continue;
                }
                let x = (cx as f32 + 0.5) * cw;
                let dx = wrap_dx(x - p[0], world_w);
                let d2 = dx * dx + dy * dy;
                if d2 > max_r2 || !(d2 < best) {
                    continue;
                }
                best = d2;
                hit = NearestHit {
                    distance: d2.sqrt(),
                    dx,
                    dy,
                    cell: idx as u32,
                    found: true,
                };
            }
        }
        out.push(hit);
    }
    out
}

/// CPU reference: number of *other* agents within `radius`.
///
/// Uses the same bucket layout as the GPU path, but the result is a count so
/// bucket order cannot affect it. Distances use wrapped X and include the
/// boundary (`d2 <= r2`). Radius is clamped to the world diagonal.
pub fn neighbour_counts_cpu(
    world_w: f32,
    world_h: f32,
    agents: &[[f32; 2]],
    radius: f32,
) -> Vec<u32> {
    let mut out = vec![0u32; agents.len()];
    if agents.is_empty() || world_w <= 0.0 || world_h <= 0.0 {
        return out;
    }
    let diag = (world_w * world_w + world_h * world_h).sqrt();
    let radius = if radius.is_finite() && radius >= 0.0 {
        radius.min(diag)
    } else {
        diag
    };
    let r2 = radius * radius;
    let cols = BUCKET_COLS;
    let rows = BUCKET_ROWS;
    let cw = (world_w / cols as f32).max(1e-6);
    let ch = (world_h / rows as f32).max(1e-6);
    let (starts, lens, items) = build_buckets(agents, world_w, world_h);
    let rx = (radius / cw).ceil() as i32;
    let ry = (radius / ch).ceil() as i32;
    let half = world_w * 0.5;
    for (i, p) in agents.iter().enumerate() {
        let cx0 = (p[0] / cw).floor() as i32;
        let cy0 = (p[1] / ch).floor() as i32;
        let mut count = 0u32;
        for dyc in -ry..=ry {
            let cy = cy0 + dyc;
            if cy < 0 || cy >= rows as i32 {
                continue;
            }
            for dxc in -rx..=rx {
                let cx = (cx0 + dxc).rem_euclid(cols as i32);
                let cell = cy as usize * cols + cx as usize;
                let start = starts[cell] as usize;
                let end = start + lens[cell] as usize;
                for &j in &items[start..end] {
                    let j = j as usize;
                    if j == i {
                        continue;
                    }
                    let q = agents[j];
                    let mut dx = q[0] - p[0];
                    if dx > half {
                        dx -= world_w;
                    } else if dx < -half {
                        dx += world_w;
                    }
                    let dy = q[1] - p[1];
                    if dx * dx + dy * dy <= r2 {
                        count += 1;
                    }
                }
            }
        }
        out[i] = count;
    }
    out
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

    const NEAREST_SHADER: &str = r#"
struct Params {
    n_agents: u32,
    grid_w: u32,
    grid_h: u32,
    _pad0: u32,
    world_w: f32,
    world_h: f32,
    max_r2: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> agents: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> grid: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n_agents) {
        return;
    }
    let p = agents[i];
    let cw = params.world_w / f32(params.grid_w);
    let ch = params.world_h / f32(params.grid_h);
    let half = params.world_w * 0.5;
    var best = 3.402823466e+38;
    var bx = 0.0;
    var by = 0.0;
    var bc = 0.0;
    for (var cy: u32 = 0u; cy < params.grid_h; cy = cy + 1u) {
        let dy = (f32(cy) + 0.5) * ch - p.y;
        if (dy * dy > params.max_r2) {
            continue;
        }
        for (var cx: u32 = 0u; cx < params.grid_w; cx = cx + 1u) {
            let idx = cy * params.grid_w + cx;
            let v = grid[idx];
            if (!(v > 0.0)) {
                continue;
            }
            var dx = (f32(cx) + 0.5) * cw - p.x;
            if (dx > half) {
                dx = dx - params.world_w;
            } else if (dx < -half) {
                dx = dx + params.world_w;
            }
            let d2 = dx * dx + dy * dy;
            if (d2 > params.max_r2 || !(d2 < best)) {
                continue;
            }
            best = d2;
            bx = dx;
            by = dy;
            bc = f32(idx + 1u);
        }
    }
    if (bc == 0.0) {
        out[i] = vec4<f32>(3.402823466e+38, 0.0, 0.0, 0.0);
    } else {
        out[i] = vec4<f32>(sqrt(best), bx, by, bc);
    }
}
"#;

    const NEIGHBOUR_SHADER: &str = r#"
struct Params {
    n_agents: u32,
    cols: u32,
    rows: u32,
    _pad0: u32,
    world_w: f32,
    world_h: f32,
    radius2: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> agents: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> starts: array<u32>;
@group(0) @binding(3) var<storage, read> lens: array<u32>;
@group(0) @binding(4) var<storage, read> items: array<u32>;
@group(0) @binding(5) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n_agents) {
        return;
    }
    let p = agents[i];
    let cw = params.world_w / f32(params.cols);
    let ch = params.world_h / f32(params.rows);
    let half = params.world_w * 0.5;
    let radius = sqrt(params.radius2);
    let rx = i32(ceil(radius / cw));
    let ry = i32(ceil(radius / ch));
    let cx0 = i32(floor(p.x / cw));
    let cy0 = i32(floor(p.y / ch));
    let cols_i = i32(params.cols);
    let rows_i = i32(params.rows);
    var count = 0u;
    for (var dyc: i32 = -ry; dyc <= ry; dyc = dyc + 1) {
        let cy = cy0 + dyc;
        if (cy < 0 || cy >= rows_i) {
            continue;
        }
        for (var dxc: i32 = -rx; dxc <= rx; dxc = dxc + 1) {
            let cx = (cx0 + dxc) % cols_i;
            let cell = u32(cy) * params.cols + u32((cx + cols_i) % cols_i);
            let start = starts[cell];
            let end = start + lens[cell];
            for (var k: u32 = start; k < end; k = k + 1u) {
                let j = items[k];
                if (j == i) {
                    continue;
                }
                let q = agents[j];
                var dx = q.x - p.x;
                if (dx > half) {
                    dx = dx - params.world_w;
                } else if (dx < -half) {
                    dx = dx + params.world_w;
                }
                let dy = q.y - p.y;
                if (dx * dx + dy * dy <= params.radius2) {
                    count = count + 1u;
                }
            }
        }
    }
    out[i] = count;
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

    /// Probe one backend at a time; a broken backend must not hide a working
    /// one. Each probe runs on its own thread with a hard timeout.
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

    static PROBE: std::sync::OnceLock<(Option<wgpu::Backends>, String)> =
        std::sync::OnceLock::new();

    /// Returns the backend that has an adapter, plus a human-readable reason on
    /// failure. Cached process-wide like `sim::gpu::probe`.
    pub(super) fn detect() -> (Option<wgpu::Backends>, String) {
        PROBE
            .get_or_init(|| {
                let mut notes = Vec::new();
                for backends in backend_candidates() {
                    match probe_backend(backends) {
                        Ok(Some(_)) => return (Some(backends), String::new()),
                        Ok(None) => notes.push(format!("{backends:?}: no adapter")),
                        Err(()) => notes.push(format!("{backends:?}: timed out")),
                    }
                }
                (
                    None,
                    format!(
                        "no usable GPU adapter ({})",
                        if notes.is_empty() {
                            "no backends compiled".to_string()
                        } else {
                            notes.join(", ")
                        }
                    ),
                )
            })
            .clone()
    }

    /// Device creation runs off-thread so a wedged driver cannot hang the
    /// simulation. On timeout the query stays on the CPU.
    pub(super) fn create_with_timeout(
        backends: wgpu::Backends,
    ) -> Result<Kernel, String> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(Kernel::new(backends));
        });
        match rx.recv_timeout(Duration::from_secs(6)) {
            Ok(result) => result,
            Err(_) => Err("GPU device creation timed out (driver did not respond within 6s)".into()),
        }
    }

    pub(super) struct Kernel {
        device: wgpu::Device,
        queue: wgpu::Queue,
        nearest_pipeline: wgpu::ComputePipeline,
        neighbour_pipeline: wgpu::ComputePipeline,
        pub(super) adapter: String,
    }

    impl Kernel {
        fn new(backends: wgpu::Backends) -> Result<Self, String> {
            let instance = new_instance(backends);
            let adapter = instance
                .enumerate_adapters(backends)
                .into_iter()
                .max_by_key(|a| rank(&a.get_info()))
                .ok_or_else(|| "no suitable GPU adapter found".to_string())?;
            let adapter_name = adapter.get_info().name;
            let (device, queue) = block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("genesis-gpu-perception"),
                    required_features: wgpu::Features::empty(),
                    // Both kernels need five storage buffers plus a uniform in
                    // one stage; the downlevel default only allows four.
                    required_limits: wgpu::Limits {
                        max_storage_buffers_per_shader_stage: 8,
                        ..wgpu::Limits::downlevel_defaults()
                    },
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            ))
            .map_err(|e| format!("GPU init failed: {e}"))?;

            let nearest_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gpu-perception-nearest"),
                source: wgpu::ShaderSource::Wgsl(NEAREST_SHADER.into()),
            });
            let nearest_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("gpu-perception-nearest-pipeline"),
                    layout: None,
                    module: &nearest_shader,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });
            let neighbour_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gpu-perception-neighbour"),
                source: wgpu::ShaderSource::Wgsl(NEIGHBOUR_SHADER.into()),
            });
            let neighbour_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("gpu-perception-neighbour-pipeline"),
                    layout: None,
                    module: &neighbour_shader,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });

            Ok(Self {
                device,
                queue,
                nearest_pipeline,
                neighbour_pipeline,
                adapter: adapter_name,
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

        fn uniform_buffer(&self, label: &str, bytes: &[u8]) -> wgpu::Buffer {
            let padded = ((bytes.len() + 15) / 16 * 16).max(16);
            let mut data = vec![0u8; padded];
            data[..bytes.len()].copy_from_slice(bytes);
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: padded as u64,
                usage: wgpu::BufferUsages::UNIFORM,
                mapped_at_creation: true,
            });
            buffer
                .slice(..)
                .get_mapped_range_mut()
                .copy_from_slice(&data);
            buffer.unmap();
            buffer
        }

        fn output_buffer(&self, label: &str, size: u64) -> wgpu::Buffer {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        }

        fn readback(&self, source: &wgpu::Buffer, size: u64) -> Result<Vec<u8>, String> {
            let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gpu-perception-readback"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gpu-perception-copy"),
                });
            encoder.copy_buffer_to_buffer(source, 0, &readback, 0, size);
            self.queue.submit(Some(encoder.finish()));

            let slice = readback.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = self.device.poll(wgpu::Maintain::Wait);
            rx.recv_timeout(Duration::from_secs(10))
                .map_err(|_| "GPU readback timed out".to_string())?
                .map_err(|e| format!("GPU readback failed: {e}"))?;
            let mapped = slice.get_mapped_range();
            let mut bytes = vec![0u8; size as usize];
            bytes.copy_from_slice(&mapped);
            drop(mapped);
            readback.unmap();
            Ok(bytes)
        }

        pub(super) fn nearest(
            &self,
            world_w: f32,
            world_h: f32,
            grid_w: usize,
            grid_h: usize,
            grid: &[f32],
            agents: &[[f32; 2]],
            max_radius: f32,
        ) -> Result<Vec<NearestHit>, String> {
            let n = agents.len();
            if n == 0 {
                return Ok(Vec::new());
            }
            let cells = grid_w * grid_h;
            if cells == 0 {
                return Ok(vec![NearestHit::NONE; n]);
            }

            let mut agent_bytes = Vec::with_capacity(n * 8);
            for p in agents {
                agent_bytes.extend_from_slice(&p[0].to_le_bytes());
                agent_bytes.extend_from_slice(&p[1].to_le_bytes());
            }
            let mut grid_bytes = Vec::with_capacity(cells * 4);
            for i in 0..cells {
                grid_bytes.extend_from_slice(&grid.get(i).copied().unwrap_or(0.0).to_le_bytes());
            }
            let diag = (world_w * world_w + world_h * world_h).sqrt();
            let radius = if max_radius.is_finite() && max_radius >= 0.0 {
                max_radius.min(diag)
            } else {
                diag
            };
            let mut params = Vec::with_capacity(32);
            params.extend_from_slice(&(n as u32).to_le_bytes());
            params.extend_from_slice(&(grid_w as u32).to_le_bytes());
            params.extend_from_slice(&(grid_h as u32).to_le_bytes());
            params.extend_from_slice(&0u32.to_le_bytes());
            params.extend_from_slice(&world_w.to_le_bytes());
            params.extend_from_slice(&world_h.to_le_bytes());
            params.extend_from_slice(&(radius * radius).to_le_bytes());
            params.extend_from_slice(&0u32.to_le_bytes());

            let p_buf = self.uniform_buffer("nearest-params", &params);
            let a_buf = self.storage_buffer("nearest-agents", &agent_bytes);
            let g_buf = self.storage_buffer("nearest-grid", &grid_bytes);
            let out_bytes = (n * 16) as u64;
            let o_buf = self.output_buffer("nearest-out", out_bytes);

            let layout = self.nearest_pipeline.get_bind_group_layout(0);
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("nearest-bind-group"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: p_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: a_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: g_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: o_buf.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("nearest-encoder"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("nearest-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.nearest_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(((n as u32) + 63) / 64, 1, 1);
            }
            self.queue.submit(Some(encoder.finish()));

            let data = self.readback(&o_buf, out_bytes)?;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let b = &data[i * 16..i * 16 + 16];
                let distance = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                let dx = f32::from_le_bytes([b[4], b[5], b[6], b[7]]);
                let dy = f32::from_le_bytes([b[8], b[9], b[10], b[11]]);
                let cell = f32::from_le_bytes([b[12], b[13], b[14], b[15]]);
                if cell >= 1.0 {
                    out.push(NearestHit {
                        distance,
                        dx,
                        dy,
                        cell: cell as u32 - 1,
                        found: true,
                    });
                } else {
                    out.push(NearestHit::NONE);
                }
            }
            Ok(out)
        }

        pub(super) fn neighbour_counts(
            &self,
            world_w: f32,
            world_h: f32,
            agents: &[[f32; 2]],
            radius: f32,
        ) -> Result<Vec<u32>, String> {
            let n = agents.len();
            if n == 0 {
                return Ok(Vec::new());
            }
            let cols = BUCKET_COLS;
            let rows = BUCKET_ROWS;
            let (starts, lens, items) = build_buckets(agents, world_w, world_h);
            let mut agent_bytes = Vec::with_capacity(n * 8);
            for p in agents {
                agent_bytes.extend_from_slice(&p[0].to_le_bytes());
                agent_bytes.extend_from_slice(&p[1].to_le_bytes());
            }
            let mut start_bytes = Vec::with_capacity(starts.len() * 4);
            let mut len_bytes = Vec::with_capacity(lens.len() * 4);
            for i in 0..starts.len() {
                start_bytes.extend_from_slice(&starts[i].to_le_bytes());
                len_bytes.extend_from_slice(&lens[i].to_le_bytes());
            }
            let mut item_bytes = Vec::with_capacity(items.len() * 4);
            for &j in &items {
                item_bytes.extend_from_slice(&j.to_le_bytes());
            }
            let diag = (world_w * world_w + world_h * world_h).sqrt();
            let radius = if radius.is_finite() && radius >= 0.0 {
                radius.min(diag)
            } else {
                diag
            };
            let mut params = Vec::with_capacity(32);
            params.extend_from_slice(&(n as u32).to_le_bytes());
            params.extend_from_slice(&(cols as u32).to_le_bytes());
            params.extend_from_slice(&(rows as u32).to_le_bytes());
            params.extend_from_slice(&0u32.to_le_bytes());
            params.extend_from_slice(&world_w.to_le_bytes());
            params.extend_from_slice(&world_h.to_le_bytes());
            params.extend_from_slice(&(radius * radius).to_le_bytes());
            params.extend_from_slice(&0u32.to_le_bytes());

            let p_buf = self.uniform_buffer("neighbour-params", &params);
            let a_buf = self.storage_buffer("neighbour-agents", &agent_bytes);
            let s_buf = self.storage_buffer("neighbour-starts", &start_bytes);
            let l_buf = self.storage_buffer("neighbour-lens", &len_bytes);
            let i_buf = self.storage_buffer("neighbour-items", &item_bytes);
            let out_bytes = (n * 4) as u64;
            let o_buf = self.output_buffer("neighbour-out", out_bytes);

            let layout = self.neighbour_pipeline.get_bind_group_layout(0);
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("neighbour-bind-group"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: p_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: a_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: s_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: l_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: i_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: o_buf.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("neighbour-encoder"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("neighbour-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.neighbour_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(((n as u32) + 63) / 64, 1, 1);
            }
            self.queue.submit(Some(encoder.finish()));

            let data = self.readback(&o_buf, out_bytes)?;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let b = &data[i * 4..i * 4 + 4];
                out.push(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            }
            Ok(out)
        }
    }
}

// ---------------------------------------------------------------------------
// Public accelerator
// ---------------------------------------------------------------------------

/// Batched perception queries with automatic CPU fallback.
///
/// `new` performs no GPU work. Call [`enable`](Self::enable) once (for example
/// from an explicit "use GPU" setting) to probe adapters and create the device.
/// Until then every query uses the CPU reference and
/// [`fallback_reason`](Self::fallback_reason) explains why.
pub struct GpuPerception {
    world_w: f32,
    world_h: f32,
    grid_w: usize,
    grid_h: usize,
    enabled: bool,
    init_attempted: bool,
    #[cfg(feature = "gpu")]
    kernel: Option<backend::Kernel>,
    fallback: Option<String>,
    last_route: QueryRoute,
}

impl GpuPerception {
    /// Build a perception query context. No adapter discovery happens here.
    pub fn new(world_w: f32, world_h: f32, grid_w: usize, grid_h: usize) -> Self {
        Self {
            world_w,
            world_h,
            grid_w,
            grid_h,
            enabled: false,
            init_attempted: false,
            #[cfg(feature = "gpu")]
            kernel: None,
            fallback: Some("GPU path not enabled (call enable())".to_string()),
            last_route: QueryRoute::Cpu,
        }
    }

    /// Try to initialize the GPU path. Returns true when it is serving queries.
    /// On any failure the CPU reference remains active and the reason is kept.
    pub fn enable(&mut self) -> bool {
        #[cfg(feature = "gpu")]
        {
            if self.kernel.is_some() {
                self.enabled = true;
                self.fallback = None;
                return true;
            }
            if self.init_attempted {
                self.enabled = false;
                return false;
            }
            self.init_attempted = true;
            let (backends, reason) = backend::detect();
            let Some(backends) = backends else {
                self.fallback = Some(reason);
                return false;
            };
            match backend::create_with_timeout(backends) {
                Ok(k) => {
                    self.kernel = Some(k);
                    self.enabled = true;
                    self.fallback = None;
                    true
                }
                Err(e) => {
                    self.enabled = false;
                    self.fallback = Some(e);
                    false
                }
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            self.init_attempted = true;
            self.enabled = false;
            self.fallback = Some("built without the `gpu` feature".to_string());
            false
        }
    }

    /// Stop routing queries to the GPU. The device is dropped.
    pub fn disable(&mut self) {
        self.enabled = false;
        #[cfg(feature = "gpu")]
        {
            self.kernel = None;
        }
        if self.fallback.is_none() {
            self.fallback = Some("GPU path disabled".to_string());
        }
    }

    /// True once the GPU device was created and queries route to it.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Adapter name when the device is live.
    pub fn adapter(&self) -> Option<&str> {
        #[cfg(feature = "gpu")]
        {
            self.kernel.as_ref().map(|k| k.adapter.as_str())
        }
        #[cfg(not(feature = "gpu"))]
        {
            None
        }
    }

    /// Why the most recent query did not use the GPU, or `None` when it did.
    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback.as_deref()
    }

    /// Which kernel served the most recent query.
    pub fn last_route(&self) -> QueryRoute {
        self.last_route
    }

    fn caps_allowed(&self, agents: usize) -> bool {
        fits_caps(agents, self.grid_w, self.grid_h)
    }

    fn cap_reason(&self, agents: usize) -> String {
        format!(
            "perception query exceeds GPU caps (agents={agents}/{MAX_AGENTS}, grid={}x{}/{}x{})",
            self.grid_w, self.grid_h, MAX_GRID_W, MAX_GRID_H
        )
    }

    fn finish_cpu(&mut self, route_reason: Option<String>) -> QueryRoute {
        self.last_route = QueryRoute::Cpu;
        if let Some(r) = route_reason {
            self.fallback = Some(r);
        } else if !self.enabled && self.fallback.is_none() {
            self.fallback = Some("GPU path not enabled (call enable())".to_string());
        }
        QueryRoute::Cpu
    }

    fn invalid_world(&self) -> bool {
        !(self.world_w > 0.0 && self.world_h > 0.0)
    }

    /// Nearest positive cell for each agent over the whole grid.
    ///
    /// `grid` is row-major `grid_w x grid_h`; values `<= 0` (and NaN) are empty.
    /// Returns one [`NearestHit`] per agent, in input order.
    pub fn nearest(&mut self, grid: &[f32], agents: &[[f32; 2]]) -> Vec<NearestHit> {
        let diag = (self.world_w * self.world_w + self.world_h * self.world_h).sqrt();
        self.nearest_within(grid, agents, diag)
    }

    /// Nearest positive cell, ignoring cells farther than `radius`.
    pub fn nearest_within(
        &mut self,
        grid: &[f32],
        agents: &[[f32; 2]],
        radius: f32,
    ) -> Vec<NearestHit> {
        if agents.is_empty() {
            self.last_route = QueryRoute::Cpu;
            return Vec::new();
        }
        if self.invalid_world() {
            return nearest_cpu(
                self.world_w,
                self.world_h,
                self.grid_w,
                self.grid_h,
                grid,
                agents,
                radius,
            );
        }
        if !self.caps_allowed(agents.len()) {
            let reason = self.cap_reason(agents.len());
            self.finish_cpu(Some(reason));
            return nearest_cpu(
                self.world_w,
                self.world_h,
                self.grid_w,
                self.grid_h,
                grid,
                agents,
                radius,
            );
        }

        #[cfg(feature = "gpu")]
        {
            if self.enabled {
                if let Some(k) = &self.kernel {
                    match k.nearest(
                        self.world_w,
                        self.world_h,
                        self.grid_w,
                        self.grid_h,
                        grid,
                        agents,
                        radius,
                    ) {
                        Ok(v) => {
                            self.last_route = QueryRoute::Gpu;
                            self.fallback = None;
                            return v;
                        }
                        Err(e) => {
                            self.fallback = Some(e);
                        }
                    }
                }
            }
        }
        let reason = if self.enabled {
            None
        } else {
            self.fallback.clone()
        };
        self.finish_cpu(reason);
        nearest_cpu(
            self.world_w,
            self.world_h,
            self.grid_w,
            self.grid_h,
            grid,
            agents,
            radius,
        )
    }

    /// Count *other* agents within `radius` for every agent.
    ///
    /// Uses a deterministic 64 x 64 spatial bucket pass; wrapped X distance,
    /// inclusive boundary. Returns one count per agent in input order.
    pub fn neighbour_counts(&mut self, agents: &[[f32; 2]], radius: f32) -> Vec<u32> {
        if agents.is_empty() {
            self.last_route = QueryRoute::Cpu;
            return Vec::new();
        }
        if self.invalid_world() {
            return neighbour_counts_cpu(self.world_w, self.world_h, agents, radius);
        }
        if !self.caps_allowed(agents.len()) {
            let reason = self.cap_reason(agents.len());
            self.finish_cpu(Some(reason));
            return neighbour_counts_cpu(self.world_w, self.world_h, agents, radius);
        }

        #[cfg(feature = "gpu")]
        {
            if self.enabled {
                if let Some(k) = &self.kernel {
                    match k.neighbour_counts(self.world_w, self.world_h, agents, radius) {
                        Ok(v) => {
                            self.last_route = QueryRoute::Gpu;
                            self.fallback = None;
                            return v;
                        }
                        Err(e) => {
                            self.fallback = Some(e);
                        }
                    }
                }
            }
        }
        let reason = if self.enabled {
            None
        } else {
            self.fallback.clone()
        };
        self.finish_cpu(reason);
        neighbour_counts_cpu(self.world_w, self.world_h, agents, radius)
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

    fn random_agents<R: Rng>(rng: &mut R, n: usize, w: f32, h: f32) -> Vec<[f32; 2]> {
        (0..n)
            .map(|_| [rng.gen_range(0.0..w), rng.gen_range(0.0..h)])
            .collect()
    }

    fn random_grid<R: Rng>(rng: &mut R, cells: usize, density: f32) -> Vec<f32> {
        (0..cells)
            .map(|_| {
                if rng.gen_bool(density as f64) {
                    rng.gen_range(0.1..10.0)
                } else {
                    0.0
                }
            })
            .collect()
    }

    fn assert_nearest_parity(got: &[NearestHit], expect: &[NearestHit]) {
        assert_eq!(got.len(), expect.len());
        let mut checked = 0usize;
        for (g, e) in got.iter().zip(expect.iter()) {
            assert_eq!(g.found, e.found, "found flag must match CPU");
            if !e.found {
                continue;
            }
            checked += 1;
            assert_eq!(g.cell, e.cell, "winning cell must match CPU");
            let dd = (g.distance - e.distance).abs();
            let dx = (g.dx - e.dx).abs();
            let dy = (g.dy - e.dy).abs();
            assert!(
                dd <= PARITY_TOLERANCE && dx <= PARITY_TOLERANCE && dy <= PARITY_TOLERANCE,
                "nearest parity failed: gpu={g:?} cpu={e:?}"
            );
        }
        assert!(checked > 0, "test must find at least one resource");
    }

    #[test]
    fn nearest_cpu_returns_distance_and_direction() {
        let mut grid = vec![0.0f32; 100];
        grid[3 * 10 + 2] = 5.0;
        let got = nearest_cpu(100.0, 100.0, 10, 10, &grid, &[[20.0, 30.0]], f32::INFINITY);
        assert_eq!(got.len(), 1);
        let hit = got[0];
        assert!(hit.found);
        assert_eq!(hit.cell, 32);
        assert!((hit.dx - 5.0).abs() < 1e-6);
        assert!((hit.dy - 5.0).abs() < 1e-6);
        assert!((hit.distance - (50.0f32).sqrt()).abs() < 1e-6);
    }

    #[test]
    fn nearest_cpu_ignores_empty_negative_and_nan_cells() {
        let agents = [[5.0, 5.0]];
        let zeros = vec![0.0f32; 16];
        assert!(!nearest_cpu(40.0, 40.0, 4, 4, &zeros, &agents, f32::INFINITY)[0].found);

        let mut grid = zeros.clone();
        grid[0] = -1.0;
        grid[1] = f32::NAN;
        assert!(!nearest_cpu(40.0, 40.0, 4, 4, &grid, &agents, f32::INFINITY)[0].found);

        assert!(!nearest_cpu(0.0, 40.0, 4, 4, &grid, &agents, f32::INFINITY)[0].found);
        assert!(!nearest_cpu(40.0, 40.0, 0, 4, &grid, &agents, f32::INFINITY)[0].found);
    }

    #[test]
    fn nearest_cpu_ties_keep_lowest_cell_index() {
        let mut grid = vec![0.0f32; 100];
        grid[5] = 1.0;
        grid[6] = 2.0;
        // Agent at x=60 sits exactly between cell centres 55 and 65, y centre.
        let hit = nearest_cpu(100.0, 100.0, 10, 10, &grid, &[[60.0, 5.0]], f32::INFINITY)[0];
        assert!(hit.found);
        assert_eq!(hit.cell, 5);
        assert_eq!(hit.dx, -5.0);
    }

    #[test]
    fn nearest_cpu_wraps_x_at_the_seam() {
        let mut grid = vec![0.0f32; 100];
        grid[0] = 1.0; // centre x=5
        let hit = nearest_cpu(100.0, 100.0, 10, 10, &grid, &[[98.0, 5.0]], f32::INFINITY)[0];
        assert!(hit.found);
        assert!((hit.dx - 7.0).abs() < 1e-6, "expected wrapped +7, got {}", hit.dx);
    }

    #[test]
    fn nearest_cpu_respects_radius() {
        let mut grid = vec![0.0f32; 100];
        grid[0] = 1.0; // centre (5,5)
        let agents = [[50.0, 50.0]];
        assert!(!nearest_cpu(100.0, 100.0, 10, 10, &grid, &agents, 5.0)[0].found);
        assert!(nearest_cpu(100.0, 100.0, 10, 10, &grid, &agents, 70.0)[0].found);
    }

    #[test]
    fn neighbour_counts_cpu_excludes_self_and_is_inclusive() {
        let agents = [[10.0, 10.0], [15.0, 10.0], [30.0, 10.0]];
        let counts = neighbour_counts_cpu(100.0, 100.0, &agents, 10.0);
        assert_eq!(counts, vec![1, 1, 0]);
        // Exactly-on-boundary distance counts.
        let counts = neighbour_counts_cpu(100.0, 100.0, &agents, 5.0);
        assert_eq!(counts, vec![1, 1, 0]);
        assert!(neighbour_counts_cpu(100.0, 100.0, &[], 10.0).is_empty());
        assert_eq!(neighbour_counts_cpu(100.0, 100.0, &[[1.0, 1.0]], 10.0), vec![0]);
    }

    #[test]
    fn neighbour_counts_wrap_x_at_the_seam() {
        let agents = [[2.0, 10.0], [98.0, 10.0]];
        assert_eq!(neighbour_counts_cpu(100.0, 100.0, &agents, 5.0), vec![1, 1]);
        assert_eq!(neighbour_counts_cpu(100.0, 100.0, &agents, 3.0), vec![0, 0]);
    }

    #[test]
    fn caps_bound_the_gpu_buffers() {
        assert!(fits_caps(MAX_AGENTS, MAX_GRID_W, MAX_GRID_H));
        assert!(!fits_caps(MAX_AGENTS + 1, MAX_GRID_W, MAX_GRID_H));
        assert!(!fits_caps(1, MAX_GRID_W + 1, MAX_GRID_H));
        assert!(!fits_caps(1, MAX_GRID_W, MAX_GRID_H + 1));

        // Worst case stays small: positions 80 KiB, nearest output 160 KiB,
        // grid 64 KiB, neighbour buckets ~16 KiB + 40 KiB items.
        let agent_bytes = MAX_AGENTS * 8;
        let out_bytes = MAX_AGENTS * 16;
        let grid_bytes = MAX_GRID_W * MAX_GRID_H * 4;
        let bucket_bytes = BUCKET_COLS * BUCKET_ROWS * 4 * 2;
        assert!(agent_bytes + out_bytes + grid_bytes + bucket_bytes <= 512 * 1024);
    }

    #[test]
    fn construction_does_not_probe_the_gpu() {
        let start = Instant::now();
        let p = GpuPerception::new(1000.0, 500.0, 64, 64);
        assert!(!p.is_enabled());
        assert!(p.adapter().is_none());
        assert!(p.fallback_reason().is_some());
        assert!(start.elapsed().as_millis() < 250);
    }

    #[test]
    fn oversize_queries_fall_back_to_cpu_with_reason() {
        let mut p = GpuPerception::new(1000.0, 500.0, MAX_GRID_W + 1, 64);
        let agents = vec![[1.0f32, 1.0f32]; 4];
        let grid = vec![0.0f32; (MAX_GRID_W + 1) * 64];
        let got = p.nearest(&grid, &agents);
        assert_eq!(got.len(), 4);
        assert_eq!(p.last_route(), QueryRoute::Cpu);
        assert!(p.fallback_reason().unwrap_or("").contains("caps"));

        // Too many agents: CPU still answers and the cap is reported.
        let mut p = GpuPerception::new(1000.0, 500.0, 1, 1);
        let many = vec![[1.0f32, 1.0f32]; MAX_AGENTS + 1];
        let counts = p.neighbour_counts(&many, 10.0);
        assert_eq!(counts.len(), many.len());
        assert_eq!(counts[0], MAX_AGENTS as u32);
        assert_eq!(p.last_route(), QueryRoute::Cpu);
        assert!(p.fallback_reason().unwrap_or("").contains("caps"));
    }

    #[test]
    fn cpu_answers_are_deterministic() {
        let mut rng = StdRng::seed_from_u64(5);
        let agents = random_agents(&mut rng, 256, 500.0, 400.0);
        let grid = random_grid(&mut rng, 32 * 32, 0.1);
        let mut p = GpuPerception::new(500.0, 400.0, 32, 32);
        let a = p.nearest(&grid, &agents);
        let b = p.nearest(&grid, &agents);
        assert_eq!(a, b);
        let c = p.neighbour_counts(&agents, 25.0);
        let d = p.neighbour_counts(&agents, 25.0);
        assert_eq!(c, d);
    }

    #[test]
    fn gpu_parity_nearest_or_reports_blocker() {
        let mut rng = StdRng::seed_from_u64(1234);
        let (w, h, gw, gh) = (4_096.0f32, 2_048.0f32, 64usize, 64usize);
        let agents = random_agents(&mut rng, 512, w, h);
        let grid = random_grid(&mut rng, gw * gh, 0.08);
        let cpu = nearest_cpu(w, h, gw, gh, &grid, &agents, f32::INFINITY);

        let mut p = GpuPerception::new(w, h, gw, gh);
        if !p.enable() {
            eprintln!(
                "[gpu-perception] nearest parity skipped: {}",
                p.fallback_reason().unwrap_or("no adapter")
            );
            assert_eq!(p.nearest(&grid, &agents), cpu);
            return;
        }
        let gpu = p.nearest(&grid, &agents);
        assert_eq!(p.last_route(), QueryRoute::Gpu);
        eprintln!("[gpu-perception] nearest adapter={:?}", p.adapter());
        assert_nearest_parity(&gpu, &cpu);
    }

    #[test]
    fn gpu_parity_neighbour_counts_or_reports_blocker() {
        let mut rng = StdRng::seed_from_u64(4321);
        let (w, h) = (4_096.0f32, 2_048.0f32);
        let agents = random_agents(&mut rng, 1_024, w, h);
        let cpu = neighbour_counts_cpu(w, h, &agents, 90.0);

        let mut p = GpuPerception::new(w, h, 64, 64);
        if !p.enable() {
            eprintln!(
                "[gpu-perception] neighbour parity skipped: {}",
                p.fallback_reason().unwrap_or("no adapter")
            );
            assert_eq!(p.neighbour_counts(&agents, 90.0), cpu);
            return;
        }
        let gpu = p.neighbour_counts(&agents, 90.0);
        assert_eq!(p.last_route(), QueryRoute::Gpu);
        eprintln!("[gpu-perception] neighbour adapter={:?}", p.adapter());
        assert_eq!(gpu, cpu, "neighbour counts must match CPU exactly");
    }

    #[test]
    fn gpu_empty_grid_and_single_agent_are_well_defined() {
        let mut p = GpuPerception::new(1_000.0, 1_000.0, 16, 16);
        let _ = p.enable();
        let empty = vec![0.0f32; 256];
        let hits = p.nearest(&empty, &[[500.0, 500.0]]);
        assert_eq!(hits, vec![NearestHit::NONE]);
        assert!(p.nearest(&empty, &[]).is_empty());
        assert!(p.neighbour_counts(&[], 10.0).is_empty());
        assert_eq!(p.neighbour_counts(&[[5.0, 5.0]], 10.0), vec![0]);
    }

    #[test]
    #[ignore = "benchmark; run with --ignored --nocapture"]
    fn gpu_bench_perception_10k() {
        let mut rng = StdRng::seed_from_u64(77);
        let (w, h, gw, gh) = (4_096.0f32, 2_048.0f32, 64usize, 64usize);
        let agents = random_agents(&mut rng, 10_000, w, h);
        let grid = random_grid(&mut rng, gw * gh, 0.05);

        let mut p = GpuPerception::new(w, h, gw, gh);
        let enabled = p.enable();
        eprintln!(
            "[bench-perception] adapter={:?} enabled={} reason={:?}",
            p.adapter(),
            enabled,
            p.fallback_reason()
        );

        let _ = nearest_cpu(w, h, gw, gh, &grid, &agents, f32::INFINITY);
        let t = Instant::now();
        let cpu_nearest = nearest_cpu(w, h, gw, gh, &grid, &agents, f32::INFINITY);
        let cpu_ms = t.elapsed().as_secs_f64() * 1000.0;

        let _ = neighbour_counts_cpu(w, h, &agents, 120.0);
        let t = Instant::now();
        let cpu_counts = neighbour_counts_cpu(w, h, &agents, 120.0);
        let cpu_counts_ms = t.elapsed().as_secs_f64() * 1000.0;

        if !enabled {
            eprintln!(
                "[bench-perception] agents=10000 nearest_cpu={cpu_ms:.3}ms neighbour_cpu={cpu_counts_ms:.3}ms gpu=unavailable"
            );
            return;
        }

        let _ = p.nearest(&grid, &agents);
        let t = Instant::now();
        let gpu_nearest = p.nearest(&grid, &agents);
        let gpu_ms = t.elapsed().as_secs_f64() * 1000.0;

        let _ = p.neighbour_counts(&agents, 120.0);
        let t = Instant::now();
        let gpu_counts = p.neighbour_counts(&agents, 120.0);
        let gpu_counts_ms = t.elapsed().as_secs_f64() * 1000.0;

        assert_nearest_parity(&gpu_nearest, &cpu_nearest);
        assert_eq!(gpu_counts, cpu_counts);
        eprintln!(
            "[bench-perception] agents=10000 nearest cpu={cpu_ms:.3}ms gpu={gpu_ms:.3}ms speedup={:.2}x | neighbour cpu={cpu_counts_ms:.3}ms gpu={gpu_counts_ms:.3}ms speedup={:.2}x",
            cpu_ms / gpu_ms.max(1e-9),
            cpu_counts_ms / gpu_counts_ms.max(1e-9)
        );
    }
}
