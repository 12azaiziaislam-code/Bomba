#![allow(dead_code)] // Shared infrastructure; the first external kernel will consume it.

//! Reusable wgpu compute infrastructure.
//!
//! Every future GPU kernel should share one device, one queue, one bounded
//! buffer pool and one fallback path instead of re-implementing adapter
//! discovery, timeouts, mapping and error handling. This module provides
//! exactly that layer:
//!
//! * [`GpuBatch`] — lazily-created device/queue plus capability snapshot.
//! * Storage-buffer helpers ([`GpuBatch::create_storage`],
//!   [`GpuBatch::allocate_storage`], [`GpuBatch::upload`],
//!   [`GpuBatch::readback`]).
//! * A pipeline cache keyed by kernel label ([`GpuBatch::precompile`],
//!   [`KernelPlan`]).
//! * A generic dispatch helper ([`GpuBatch::run`]) that works out the workgroup
//!   count, binds storage buffers in declaration order and reads back outputs.
//! * A bounded, cross-call buffer pool ([`PoolStats`]).
//! * Telemetry ([`Telemetry`]) for the last dispatch time, transferred bytes,
//!   kernel label and cache activity.
//!
//! Design rules (mirroring `src/sim/gpu.rs`):
//! * No device, adapter enumeration or driver call happens at construction or
//!   program startup. Work begins on the first explicit [`GpuBatch::init`] /
//!   [`GpuBatch::is_available`] call.
//! * Adapter probing and device creation run on worker threads with hard
//!   timeouts; a wedged driver degrades to a clear [`GpuBatchError`] instead of
//!   hanging or panicking.
//! * The `gpu` feature is optional. Without it the same API compiles and every
//!   call returns [`GpuBatchError::FeatureNotCompiled`], so callers always have
//!   a CPU fallback.
//! * Bounded memory: per-buffer ([`MAX_BUFFER_BYTES`]) and per-dispatch
//!   ([`MAX_DISPATCH_BYTES`]) caps are checked *before* touching the device,
//!   and the pool caps total retained bytes ([`MAX_POOL_BYTES`]).
//!
//! DirectX 12 is preferred on Windows because Vulkan device/surface creation
//! hangs on some hybrid-GPU drivers (see `configure_renderer` in `main.rs`).
//! `WGPU_BACKEND` overrides the order and is honoured strictly.

use std::time::Duration;

// ---------------------------------------------------------------------------
// Public constants
// ---------------------------------------------------------------------------

/// Threads per workgroup used by kernels created through [`KernelPlan::new`].
pub const DEFAULT_WORKGROUP_SIZE: u32 = 64;
/// Largest single upload/output buffer the dispatch path will allocate.
pub const MAX_BUFFER_BYTES: u64 = 64 * 1024 * 1024;
/// Largest sum of input + output bytes in one dispatch.
pub const MAX_DISPATCH_BYTES: u64 = 128 * 1024 * 1024;
/// Largest number of invocations accepted by one dispatch. Kernels that need
/// more elements must loop (grid-stride) inside the shader.
pub const MAX_DISPATCH_INVOCATIONS: u64 = 1 << 24;
/// Bounded pool: maximum number of idling buffers.
pub const MAX_POOL_BUFFERS: usize = 16;
/// Bounded pool: maximum total bytes retained between calls.
pub const MAX_POOL_BYTES: u64 = 128 * 1024 * 1024;

/// Pool allocations are rounded up to this many bytes so similar sizes reuse.
const POOL_ALIGNMENT: u64 = 256;
/// Adapter/device creation bound. A hung driver must not hang the caller.
const DEVICE_TIMEOUT: Duration = Duration::from_secs(6);
/// Buffer map bound. Readback is the only step that can wait on the GPU.
const READBACK_TIMEOUT: Duration = Duration::from_secs(10);

// ---------------------------------------------------------------------------
// Errors and capability reports
// ---------------------------------------------------------------------------

/// Why a GPU batch request could not be served.
///
/// `reason()` always yields a human-readable explanation suitable for a
/// fallback note or a UI/debug log. Nothing in this module panics on a missing
/// adapter; callers get one of these instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuBatchError {
    /// Built without `--features gpu`.
    FeatureNotCompiled,
    /// Explicitly disabled by configuration or by [`GpuBatch::disable`].
    Disabled(String),
    /// No usable adapter was found (includes per-backend notes).
    NoAdapter(String),
    /// Adapter/device/pipeline initialisation failed.
    Init(String),
    /// A request exceeds one of the bounded-memory limits.
    TooLarge {
        what: &'static str,
        requested: u64,
        limit: u64,
    },
    /// The caller passed an inconsistent request (empty label, zero
    /// invocations, unaligned buffer, ...).
    InvalidInput(String),
    /// Dispatch, mapping or readback failed or timed out.
    Execution(String),
}

impl GpuBatchError {
    /// Clear fallback reason, identical to `Display`.
    pub fn reason(&self) -> String {
        self.to_string()
    }
}

impl std::fmt::Display for GpuBatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuBatchError::FeatureNotCompiled => write!(f, "built without the `gpu` feature"),
            GpuBatchError::Disabled(reason) => write!(f, "GPU batch disabled: {reason}"),
            GpuBatchError::NoAdapter(notes) => write!(f, "no usable GPU adapter ({notes})"),
            GpuBatchError::Init(e) => write!(f, "GPU initialisation failed: {e}"),
            GpuBatchError::TooLarge {
                what,
                requested,
                limit,
            } => write!(
                f,
                "{what} is {requested} bytes, above the {limit} byte bound"
            ),
            GpuBatchError::InvalidInput(e) => write!(f, "invalid GPU request: {e}"),
            GpuBatchError::Execution(e) => write!(f, "GPU execution failed: {e}"),
        }
    }
}

impl std::error::Error for GpuBatchError {}

/// Adapter and device capability snapshot. Safe to clone and inspect.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuCaps {
    pub adapter: String,
    pub backend: String,
    pub device_type: String,
    /// `wgpu::Limits::max_buffer_size` as accepted by this device.
    pub max_buffer_size: u64,
    /// `wgpu::Limits::max_storage_buffer_binding_size`.
    pub max_storage_buffer_binding: u64,
    pub max_workgroup_size_x: u32,
    pub max_invocations_per_workgroup: u32,
    pub max_storage_buffers: u32,
    pub max_workgroups_per_dimension: u32,
}

impl GpuCaps {
    /// Effective per-buffer cap: the smaller of our own bound and what the
    /// device actually allows.
    pub fn max_dispatch_buffer_bytes(&self) -> u64 {
        MAX_BUFFER_BYTES
            .min(self.max_buffer_size)
            .min(self.max_storage_buffer_binding.max(1))
    }
}

/// Per-call counters. `last_dispatch_ms` covers upload + dispatch + readback,
/// i.e. everything the caller waits for.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Telemetry {
    /// Label of the last successfully dispatched kernel.
    pub kernel: Option<String>,
    /// Wall-clock milliseconds of the last successful [`GpuBatch::run`].
    pub last_dispatch_ms: f64,
    /// Workgroups in X for the last dispatch.
    pub last_workgroups: u32,
    /// Threads requested by the last dispatch.
    pub last_invocations: u64,
    /// Cumulative input bytes written to the GPU.
    pub bytes_uploaded: u64,
    /// Cumulative output bytes read back from the GPU.
    pub bytes_downloaded: u64,
    /// Successful dispatches since construction.
    pub dispatches: u64,
    /// Pipeline-cache hits / misses.
    pub cache_hits: u64,
    pub cache_misses: u64,
}

/// Snapshot of the bounded buffer pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    /// Requests served from an idling buffer.
    pub hits: u64,
    /// Requests that had to allocate.
    pub misses: u64,
    /// Buffers ever created by the pool.
    pub created: u64,
    /// Buffers currently idling, retained for reuse.
    pub free_buffers: usize,
    /// Bytes currently retained by idling buffers.
    pub free_bytes: u64,
}

// ---------------------------------------------------------------------------
// Kernel description and workgroup sizing
// ---------------------------------------------------------------------------

/// Declarative description of one compute dispatch.
///
/// `label` is both the pipeline-cache key and the telemetry kernel label, so
/// two kernels with different shaders must use different labels. `invocations`
/// is the number of threads the work should cover; the dispatch helper rounds
/// it up to whole workgroups.
#[derive(Clone, Copy, Debug)]
pub struct KernelPlan<'a> {
    pub label: &'a str,
    pub wgsl: &'a str,
    pub entry_point: &'a str,
    pub workgroup_size: u32,
    pub invocations: u64,
}

impl<'a> KernelPlan<'a> {
    /// Plan with entry point `main`, [`DEFAULT_WORKGROUP_SIZE`] and zero
    /// invocations (set them with [`KernelPlan::with_invocations`]).
    pub fn new(label: &'a str, wgsl: &'a str) -> Self {
        Self {
            label,
            wgsl,
            entry_point: "main",
            workgroup_size: DEFAULT_WORKGROUP_SIZE,
            invocations: 0,
        }
    }

    pub fn with_invocations(mut self, invocations: u64) -> Self {
        self.invocations = invocations;
        self
    }

    pub fn with_workgroup_size(mut self, size: u32) -> Self {
        self.workgroup_size = size;
        self
    }

    pub fn with_entry_point(mut self, entry: &'a str) -> Self {
        self.entry_point = entry;
        self
    }

    /// Number of workgroups along X for this plan.
    pub fn workgroups(&self) -> u32 {
        workgroups_for(self.invocations, self.workgroup_size)
    }
}

/// `ceil(invocations / workgroup_size)`, saturating at `u32::MAX`.
/// Returns 0 for a zero-sized grid, which [`validate_request`] rejects.
pub fn workgroups_for(invocations: u64, workgroup_size: u32) -> u32 {
    if invocations == 0 || workgroup_size == 0 {
        return 0;
    }
    let wg = workgroup_size as u64;
    invocations.div_ceil(wg).min(u32::MAX as u64) as u32
}

/// Fast, device-free validation of a dispatch request against the static
/// bounds. Runs before any adapter work, so oversize requests are rejected
/// without initialising a device.
fn validate_request(
    plan: &KernelPlan<'_>,
    inputs: &[&[u8]],
    outputs: &[u64],
) -> Result<u64, GpuBatchError> {
    if plan.label.is_empty() {
        return Err(GpuBatchError::InvalidInput("kernel label is empty".into()));
    }
    if plan.wgsl.trim().is_empty() {
        return Err(GpuBatchError::InvalidInput(format!(
            "kernel `{}` has empty WGSL",
            plan.label
        )));
    }
    if plan.entry_point.is_empty() {
        return Err(GpuBatchError::InvalidInput(format!(
            "kernel `{}` has an empty entry point",
            plan.label
        )));
    }
    if plan.workgroup_size == 0 {
        return Err(GpuBatchError::InvalidInput(format!(
            "kernel `{}` has a zero workgroup size",
            plan.label
        )));
    }
    if plan.invocations == 0 {
        return Err(GpuBatchError::InvalidInput(format!(
            "kernel `{}` requests zero invocations",
            plan.label
        )));
    }
    if plan.invocations > MAX_DISPATCH_INVOCATIONS {
        return Err(GpuBatchError::TooLarge {
            what: "dispatch invocations",
            requested: plan.invocations,
            limit: MAX_DISPATCH_INVOCATIONS,
        });
    }
    if inputs.is_empty() || outputs.is_empty() {
        return Err(GpuBatchError::InvalidInput(format!(
            "kernel `{}` needs at least one input and one output buffer",
            plan.label
        )));
    }

    let mut total = 0u64;
    for (i, data) in inputs.iter().enumerate() {
        let size = data.len() as u64;
        if size == 0 || size % 4 != 0 {
            return Err(GpuBatchError::InvalidInput(format!(
                "input {i} of `{}` must be a non-empty multiple of 4 bytes (got {size})",
                plan.label
            )));
        }
        if size > MAX_BUFFER_BYTES {
            return Err(GpuBatchError::TooLarge {
                what: "input buffer",
                requested: size,
                limit: MAX_BUFFER_BYTES,
            });
        }
        total += size;
    }
    for (i, size) in outputs.iter().enumerate() {
        if *size == 0 || *size % 4 != 0 {
            return Err(GpuBatchError::InvalidInput(format!(
                "output {i} of `{}` must be a non-zero multiple of 4 bytes (got {size})",
                plan.label
            )));
        }
        if *size > MAX_BUFFER_BYTES {
            return Err(GpuBatchError::TooLarge {
                what: "output buffer",
                requested: *size,
                limit: MAX_BUFFER_BYTES,
            });
        }
        total += *size;
    }
    if total > MAX_DISPATCH_BYTES {
        return Err(GpuBatchError::TooLarge {
            what: "dispatch bytes",
            requested: total,
            limit: MAX_DISPATCH_BYTES,
        });
    }
    Ok(total)
}

// ---------------------------------------------------------------------------
// CPU reference kernel (also documents the shader contract)
// ---------------------------------------------------------------------------

/// WGSL for the canonical smoke-test kernel: `out[i] = in[i] + 1`.
///
/// The dispatch helper binds storage buffers in order, so binding 0 is the
/// input and binding 1 the output. `arrayLength` is exact because bindings use
/// the logical slice size, not the (pool-rounded) allocation size.
pub const ADD_ONE_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&src)) {
        return;
    }
    dst[i] = src[i] + 1.0;
}
"#;

/// Label used by the canonical add-one kernel and its benchmark.
pub const ADD_ONE_LABEL: &str = "f32-add-one";

/// CPU reference for [`ADD_ONE_WGSL`], and the fallback used by
/// [`GpuBatch::f32_add_one_or_cpu`].
pub fn add_one_cpu(input: &[f32]) -> Vec<f32> {
    input.iter().map(|v| v + 1.0).collect()
}

// ---------------------------------------------------------------------------
// GPU-side buffer handle
// ---------------------------------------------------------------------------

/// A storage buffer owned by a [`GpuBatch`].
///
/// Created by [`GpuBatch::create_storage`] / [`GpuBatch::allocate_storage`].
/// Reading it back requires the buffer to have been created with `COPY_SRC`,
/// which both constructors do.
pub struct GpuBuffer {
    len: u64,
    #[cfg(feature = "gpu")]
    buffer: wgpu::Buffer,
}

impl GpuBuffer {
    /// Logical byte length (not the padded allocation size).
    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl std::fmt::Debug for GpuBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuBuffer").field("len", &self.len).finish()
    }
}

// ---------------------------------------------------------------------------
// Front-end
// ---------------------------------------------------------------------------

/// Runs a `Backend` method after lazy init and records the fallback reason on
/// failure. On a build without the `gpu` feature the method call is not even
/// type-checked and the caller gets [`GpuBatchError::FeatureNotCompiled`].
macro_rules! backend_call {
    ($batch:ident.$method:ident($($arg:expr),*)) => {{
        #[cfg(feature = "gpu")]
        {
            $batch.ensure_backend()?;
            let result = match $batch.backend.as_mut() {
                Some(backend) => backend.$method($($arg),*),
                None => Err(GpuBatchError::NoAdapter("backend unavailable".into())),
            };
            result.map_err(|error| $batch.fail(error))
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = ($($arg),*);
            $batch.ensure_backend()?;
            Err($batch.fail(GpuBatchError::FeatureNotCompiled))
        }
    }};
}

/// Shared wgpu compute context. Cheap to construct, expensive to initialise.
///
/// ```no_run
/// # use genesis_sim::gpu_batch::GpuBatch;
/// let mut gpu = GpuBatch::new();
/// if let Ok(caps) = gpu.init() {
///     println!("{} on {}", caps.adapter, caps.backend);
/// }
/// ```
pub struct GpuBatch {
    /// Set by [`GpuBatch::disabled`] / [`GpuBatch::disable`]; never initialises.
    disabled_reason: Option<String>,
    /// Set after the first [`GpuBatch::init`], so a wedged driver is not
    /// retried on every call.
    init_attempted: bool,
    /// Cached failure so repeat calls report the original reason.
    failed_init: Option<GpuBatchError>,
    /// Last fallback reason surfaced to callers/UI.
    last_fallback_reason: Option<String>,
    #[cfg(feature = "gpu")]
    backend: Option<wgpu_backend::Backend>,
}

impl Default for GpuBatch {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuBatch {
    /// Construct without touching the GPU. Adapter discovery happens on the
    /// first [`init`](Self::init) / [`is_available`](Self::is_available) call.
    pub fn new() -> Self {
        Self {
            disabled_reason: None,
            init_attempted: false,
            failed_init: None,
            last_fallback_reason: None,
            #[cfg(feature = "gpu")]
            backend: None,
        }
    }

    /// Construct a batch that always reports a fallback reason. Useful for
    /// tests and for runtime configuration that forces the CPU path.
    pub fn disabled() -> Self {
        let mut batch = Self::new();
        batch.disabled_reason = Some("disabled by configuration".into());
        batch
    }

    /// True once a device has actually been created.
    pub fn is_initialized(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            self.backend.is_some()
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    /// True when this build can use the GPU at all (feature compiled and not
    /// explicitly disabled). Does not create a device.
    pub fn feature_available(&self) -> bool {
        cfg!(feature = "gpu") && self.disabled_reason.is_none()
    }

    /// Reason the most recent request fell back, if any.
    pub fn last_fallback_reason(&self) -> Option<&str> {
        self.last_fallback_reason.as_deref()
    }

    /// Initialise the device/queue lazily. Idempotent: after success the cached
    /// capabilities are returned, after failure the original error is repeated.
    /// Never panics on a missing adapter.
    pub fn init(&mut self) -> Result<GpuCaps, GpuBatchError> {
        self.ensure_backend()?;
        self.caps_ref()
            .cloned()
            .ok_or_else(|| GpuBatchError::NoAdapter("backend vanished after init".into()))
    }

    /// Attempts lazy initialisation. The first call may spend up to
    /// [`DEVICE_TIMEOUT`] per backend; later calls are instant.
    pub fn is_available(&mut self) -> bool {
        self.init().is_ok()
    }

    /// Capability snapshot; `None` before a successful [`init`](Self::init).
    pub fn caps(&self) -> Option<GpuCaps> {
        self.caps_ref().cloned()
    }

    /// Drop the device and any pooled buffers. The next call re-initialises.
    pub fn disable(&mut self) {
        self.disabled_reason = Some("disabled by caller".into());
        self.init_attempted = false;
        self.failed_init = None;
        #[cfg(feature = "gpu")]
        {
            self.backend = None;
        }
    }

    /// Telemetry for the last successful dispatch plus cumulative counters.
    pub fn telemetry(&self) -> Telemetry {
        self.telemetry_ref().cloned().unwrap_or_default()
    }

    /// Bounded-pool utilisation.
    pub fn pool_stats(&self) -> PoolStats {
        self.pool_stats_ref().unwrap_or_default()
    }

    /// Number of compiled pipelines currently cached.
    pub fn pipeline_count(&self) -> usize {
        self.pipeline_count_ref()
    }

    /// Compile (or fetch) a pipeline without dispatching. Mostly useful to pay
    /// shader-compilation cost up front.
    pub fn precompile(&mut self, plan: &KernelPlan<'_>) -> Result<(), GpuBatchError> {
        backend_call!(self.precompile(plan))
    }

    /// Create a storage buffer and upload `bytes` into it.
    pub fn create_storage(
        &mut self,
        label: &str,
        bytes: &[u8],
    ) -> Result<GpuBuffer, GpuBatchError> {
        backend_call!(self.create_storage(label, bytes))
    }

    /// Create a zero-filled storage buffer of `len` bytes.
    pub fn allocate_storage(&mut self, label: &str, len: u64) -> Result<GpuBuffer, GpuBatchError> {
        backend_call!(self.allocate_storage(label, len))
    }

    /// Overwrite `bytes` at `offset` in an existing storage buffer.
    pub fn upload(
        &mut self,
        buffer: &GpuBuffer,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), GpuBatchError> {
        backend_call!(self.upload(buffer, offset, bytes))
    }

    /// Copy the whole storage buffer back to the CPU.
    pub fn readback(&mut self, buffer: &GpuBuffer) -> Result<Vec<u8>, GpuBatchError> {
        backend_call!(self.readback(buffer))
    }

    /// Generic dispatch: binds `inputs` to bindings `0..n` (storage read) and
    /// one buffer per entry in `output_sizes` after them (storage read/write),
    /// runs `plan`, and reads every output back.
    ///
    /// Validation against the static bounds happens before device creation, so
    /// an oversized request never allocates or initialises anything.
    pub fn run(
        &mut self,
        plan: &KernelPlan<'_>,
        inputs: &[&[u8]],
        output_sizes: &[u64],
    ) -> Result<Vec<Vec<u8>>, GpuBatchError> {
        validate_request(plan, inputs, output_sizes)?;
        backend_call!(self.dispatch(plan, inputs, output_sizes))
    }

    /// Canonical `out[i] = in[i] + 1` kernel through the full infrastructure.
    pub fn f32_add_one(&mut self, input: &[f32]) -> Result<Vec<f32>, GpuBatchError> {
        if input.is_empty() {
            return Err(GpuBatchError::InvalidInput("empty f32 input".into()));
        }
        let invocations = input.len() as u64;
        if invocations > MAX_DISPATCH_INVOCATIONS {
            let e = GpuBatchError::TooLarge {
                what: "dispatch invocations",
                requested: invocations,
                limit: MAX_DISPATCH_INVOCATIONS,
            };
            return Err(self.fail(e));
        }
        let mut bytes = Vec::with_capacity(input.len() * 4);
        for v in input {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let plan = KernelPlan::new(ADD_ONE_LABEL, ADD_ONE_WGSL).with_invocations(invocations);
        let outputs = self.run(&plan, &[&bytes], &[invocations * 4])?;
        Ok(decode_f32(&outputs[0]))
    }

    /// [`f32_add_one`](Self::f32_add_one) with an automatic CPU fallback. Never
    /// fails; on error the reason is stored in
    /// [`last_fallback_reason`](Self::last_fallback_reason).
    pub fn f32_add_one_or_cpu(&mut self, input: &[f32]) -> Vec<f32> {
        match self.f32_add_one(input) {
            Ok(out) => out,
            Err(_) => add_one_cpu(input),
        }
    }

    /// Record and return a failure so callers and UI see the same reason.
    fn fail(&mut self, error: GpuBatchError) -> GpuBatchError {
        self.last_fallback_reason = Some(error.reason());
        error
    }

    fn ensure_backend(&mut self) -> Result<(), GpuBatchError> {
        if let Some(reason) = &self.disabled_reason {
            return Err(self.fail(GpuBatchError::Disabled(reason.clone())));
        }

        #[cfg(feature = "gpu")]
        {
            if self.backend.is_some() {
                return Ok(());
            }
            if self.init_attempted {
                let cached = self
                    .failed_init
                    .clone()
                    .unwrap_or_else(|| GpuBatchError::NoAdapter("previous init failed".into()));
                return Err(self.fail(cached));
            }
            self.init_attempted = true;
            match wgpu_backend::Backend::create() {
                Ok(backend) => {
                    self.backend = Some(backend);
                    self.failed_init = None;
                    self.last_fallback_reason = None;
                    Ok(())
                }
                Err(e) => {
                    self.failed_init = Some(e.clone());
                    Err(self.fail(e))
                }
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            self.init_attempted = true;
            let e = GpuBatchError::FeatureNotCompiled;
            self.failed_init.get_or_insert_with(|| e.clone());
            Err(self.fail(e))
        }
    }

    fn caps_ref(&self) -> Option<&GpuCaps> {
        #[cfg(feature = "gpu")]
        {
            self.backend.as_ref().map(|b| &b.caps)
        }
        #[cfg(not(feature = "gpu"))]
        {
            None
        }
    }

    fn telemetry_ref(&self) -> Option<&Telemetry> {
        #[cfg(feature = "gpu")]
        {
            self.backend.as_ref().map(|b| &b.telemetry)
        }
        #[cfg(not(feature = "gpu"))]
        {
            None
        }
    }

    fn pool_stats_ref(&self) -> Option<PoolStats> {
        #[cfg(feature = "gpu")]
        {
            self.backend.as_ref().map(|b| b.pool.stats())
        }
        #[cfg(not(feature = "gpu"))]
        {
            None
        }
    }

    fn pipeline_count_ref(&self) -> usize {
        #[cfg(feature = "gpu")]
        {
            self.backend
                .as_ref()
                .map(|b| b.pipelines.len())
                .unwrap_or(0)
        }
        #[cfg(not(feature = "gpu"))]
        {
            0
        }
    }
}

/// Decode little-endian `f32` values; the GPU wrote them with `to_le_bytes`
/// semantics (native little-endian on every supported desktop target).
fn decode_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

// ---------------------------------------------------------------------------
// wgpu backend
// ---------------------------------------------------------------------------

#[cfg(feature = "gpu")]
mod wgpu_backend {
    use super::*;
    use std::collections::HashMap;
    use std::future::Future;
    use std::pin::pin;
    use std::sync::mpsc;
    use std::task::{Context, Poll, Waker};
    use std::time::Instant;

    /// Minimal executor for wgpu futures. The futures used here (request_device,
    /// pop_error_scope) resolve without timers or external IO, so a spinning
    /// no-op waker is sufficient and avoids an async-runtime dependency.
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

    /// Parse `WGPU_BACKEND` into a mask. Accepts the usual names, comma/pipe/
    /// space separated, plus `primary` / `secondary` groups.
    pub(super) fn parse_backend_env(raw: &str) -> Option<wgpu::Backends> {
        let mut mask = wgpu::Backends::empty();
        for token in raw.split([',', '|', ';', ' ']) {
            let name = token.trim().to_ascii_lowercase();
            if name.is_empty() {
                continue;
            }
            mask |= match name.as_str() {
                "dx12" | "d3d12" => wgpu::Backends::DX12,
                "vulkan" | "vk" => wgpu::Backends::VULKAN,
                "metal" => wgpu::Backends::METAL,
                "gl" | "gles" | "opengl" => wgpu::Backends::GL,
                "webgpu" => wgpu::Backends::BROWSER_WEBGPU,
                "primary" => wgpu::Backends::PRIMARY,
                "secondary" => wgpu::Backends::SECONDARY,
                _ => return None,
            };
        }
        if mask.is_empty() {
            None
        } else {
            Some(mask)
        }
    }

    /// Backend probes, most desirable first. DX12 leads on Windows; a single
    /// broken backend must not prevent the rest from being tried.
    pub(super) fn default_candidates() -> Vec<wgpu::Backends> {
        if cfg!(target_os = "windows") {
            vec![
                wgpu::Backends::DX12,
                wgpu::Backends::VULKAN,
                wgpu::Backends::METAL,
                wgpu::Backends::GL,
            ]
        } else if cfg!(target_os = "macos") {
            vec![
                wgpu::Backends::METAL,
                wgpu::Backends::VULKAN,
                wgpu::Backends::GL,
            ]
        } else {
            vec![
                wgpu::Backends::VULKAN,
                wgpu::Backends::DX12,
                wgpu::Backends::METAL,
                wgpu::Backends::GL,
            ]
        }
    }

    /// Honours `WGPU_BACKEND` strictly when it parses; otherwise uses the
    /// platform preference order. An unparsable value is not fatal: it falls
    /// back to the defaults (and the reason surfaces through adapter notes).
    pub(super) fn candidate_backends(raw_env: Option<&str>) -> Vec<wgpu::Backends> {
        if let Some(raw) = raw_env {
            if let Some(mask) = parse_backend_env(raw) {
                return vec![mask];
            }
        }
        default_candidates()
    }

    fn candidates() -> Vec<wgpu::Backends> {
        let env = std::env::var("WGPU_BACKEND").ok();
        candidate_backends(env.as_deref())
    }

    /// Create the device on a worker thread with a hard timeout. `wgpu::Device`
    /// and `wgpu::Queue` are `Send`, so the whole backend moves across.
    fn device_with_timeout(backends: wgpu::Backends) -> Result<Backend, GpuBatchError> {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(create_backend(backends));
        });
        match rx.recv_timeout(DEVICE_TIMEOUT) {
            Ok(result) => result,
            Err(_) => Err(GpuBatchError::Init(format!(
                "{backends:?}: device creation timed out after {}s",
                DEVICE_TIMEOUT.as_secs()
            ))),
        }
    }

    fn create_backend(backends: wgpu::Backends) -> Result<Backend, GpuBatchError> {
        let instance = new_instance(backends);
        let adapter = instance
            .enumerate_adapters(backends)
            .into_iter()
            .max_by_key(|a| rank(&a.get_info()))
            .ok_or_else(|| {
                GpuBatchError::NoAdapter(format!("{backends:?}: no adapter enumerated"))
            })?;
        let info = adapter.get_info();
        let adapter_limits = adapter.limits();

        let descriptor = |limits: wgpu::Limits| wgpu::DeviceDescriptor {
            label: Some("genesis-gpu-batch"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::Performance,
        };

        // Prefer the adapter's full limits; if a driver rejects them, fall back
        // to the conservative downlevel set with enough storage bindings for
        // multi-buffer kernels.
        let device = block_on(adapter.request_device(&descriptor(adapter_limits), None)).or_else(
            |_| {
                block_on(adapter.request_device(
                    &descriptor(wgpu::Limits::downlevel_defaults()),
                    None,
                ))
            },
        );
        let (device, queue) = device.map_err(|e| {
            GpuBatchError::Init(format!("{backends:?} on {}: {e}", info.name))
        })?;

        let limits = device.limits();
        let caps = GpuCaps {
            adapter: info.name.clone(),
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            max_buffer_size: limits.max_buffer_size,
            max_storage_buffer_binding: limits.max_storage_buffer_binding_size as u64,
            max_workgroup_size_x: limits.max_compute_workgroup_size_x,
            max_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
            max_storage_buffers: limits.max_storage_buffers_per_shader_stage,
            max_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
        };
        Ok(Backend {
            device,
            queue,
            caps,
            pipelines: HashMap::new(),
            pool: BufferPool::new(),
            telemetry: Telemetry::default(),
        })
    }

    // -- pool ---------------------------------------------------------------

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum BufferClass {
        Storage,
        Readback,
    }

    impl BufferClass {
        fn usage(self) -> wgpu::BufferUsages {
            match self {
                BufferClass::Storage => {
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC
                }
                BufferClass::Readback => {
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST
                }
            }
        }
    }

    fn align_up(size: u64) -> u64 {
        let size = size.max(4);
        size.div_ceil(POOL_ALIGNMENT) * POOL_ALIGNMENT
    }

    /// Bounded, cross-call pool. Checked-out buffers are handed back with
    /// [`BufferPool::checkin`]; once the pool is full the buffer is dropped and
    /// wgpu reclaims it.
    pub(super) struct BufferPool {
        free: Vec<(BufferClass, wgpu::Buffer)>,
        free_bytes: u64,
        hits: u64,
        misses: u64,
        created: u64,
    }

    impl BufferPool {
        fn new() -> Self {
            Self {
                free: Vec::new(),
                free_bytes: 0,
                hits: 0,
                misses: 0,
                created: 0,
            }
        }

        fn checkout(
            &mut self,
            device: &wgpu::Device,
            class: BufferClass,
            size: u64,
            label: &str,
        ) -> wgpu::Buffer {
            let aligned = align_up(size);
            let mut best: Option<usize> = None;
            let mut best_size = u64::MAX;
            for (i, (cls, buffer)) in self.free.iter().enumerate() {
                if *cls == class {
                    let s = buffer.size();
                    if s >= aligned && s < best_size {
                        best = Some(i);
                        best_size = s;
                    }
                }
            }
            if let Some(i) = best {
                let (_, buffer) = self.free.swap_remove(i);
                self.free_bytes -= buffer.size();
                self.hits += 1;
                return buffer;
            }
            self.misses += 1;
            self.created += 1;
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: aligned,
                usage: class.usage(),
                mapped_at_creation: false,
            })
        }

        fn checkin(&mut self, class: BufferClass, buffer: wgpu::Buffer) {
            let size = buffer.size();
            if self.free.len() >= MAX_POOL_BUFFERS || self.free_bytes + size > MAX_POOL_BYTES {
                return;
            }
            self.free_bytes += size;
            self.free.push((class, buffer));
        }

        pub(super) fn stats(&self) -> PoolStats {
            PoolStats {
                hits: self.hits,
                misses: self.misses,
                created: self.created,
                free_buffers: self.free.len(),
                free_bytes: self.free_bytes,
            }
        }
    }

    // -- backend ------------------------------------------------------------

    pub(super) struct Backend {
        device: wgpu::Device,
        queue: wgpu::Queue,
        pub(super) caps: GpuCaps,
        pub(super) pipelines: HashMap<String, wgpu::ComputePipeline>,
        pub(super) pool: BufferPool,
        pub(super) telemetry: Telemetry,
    }

    impl Backend {
        pub(super) fn create() -> Result<Self, GpuBatchError> {
            let mut notes = Vec::new();
            for backends in candidates() {
                match device_with_timeout(backends) {
                    Ok(backend) => return Ok(backend),
                    Err(e) => notes.push(e.reason()),
                }
            }
            Err(GpuBatchError::NoAdapter(if notes.is_empty() {
                "no backend candidates compiled".into()
            } else {
                notes.join("; ")
            }))
        }

        fn check_size(&self, what: &'static str, size: u64) -> Result<u64, GpuBatchError> {
            if size == 0 || size % 4 != 0 {
                return Err(GpuBatchError::InvalidInput(format!(
                    "{what} must be a non-empty multiple of 4 bytes (got {size})"
                )));
            }
            let limit = self.caps.max_dispatch_buffer_bytes();
            if size > limit {
                return Err(GpuBatchError::TooLarge {
                    what,
                    requested: size,
                    limit,
                });
            }
            Ok(size)
        }

        pub(super) fn create_storage(
            &mut self,
            label: &str,
            bytes: &[u8],
        ) -> Result<GpuBuffer, GpuBatchError> {
            let len = self.check_size("storage buffer", bytes.len() as u64)?;
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: len,
                usage: BufferClass::Storage.usage(),
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&buffer, 0, bytes);
            self.telemetry.bytes_uploaded += len;
            Ok(GpuBuffer { len, buffer })
        }

        pub(super) fn allocate_storage(
            &mut self,
            label: &str,
            len: u64,
        ) -> Result<GpuBuffer, GpuBatchError> {
            let len = self.check_size("storage buffer", len)?;
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: len,
                usage: BufferClass::Storage.usage(),
                mapped_at_creation: false,
            });
            Ok(GpuBuffer { len, buffer })
        }

        pub(super) fn upload(
            &mut self,
            buffer: &GpuBuffer,
            offset: u64,
            bytes: &[u8],
        ) -> Result<(), GpuBatchError> {
            let end = offset
                .checked_add(bytes.len() as u64)
                .ok_or_else(|| GpuBatchError::InvalidInput("upload range overflow".into()))?;
            if offset % 4 != 0 || end > buffer.len {
                return Err(GpuBatchError::InvalidInput(format!(
                    "upload range {offset}..{end} is unaligned or outside the {} byte buffer",
                    buffer.len
                )));
            }
            if !bytes.is_empty() {
                self.queue.write_buffer(&buffer.buffer, offset, bytes);
                self.telemetry.bytes_uploaded += bytes.len() as u64;
            }
            Ok(())
        }

        pub(super) fn readback(&mut self, buffer: &GpuBuffer) -> Result<Vec<u8>, GpuBatchError> {
            let len = buffer.len;
            let readback = self
                .pool
                .checkout(&self.device, BufferClass::Readback, len, "readback");
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gpu-batch-readback"),
                });
            encoder.copy_buffer_to_buffer(&buffer.buffer, 0, &readback, 0, len);
            self.queue.submit(Some(encoder.finish()));

            let result = map_and_read(&self.device, &readback, len);
            self.pool.checkin(BufferClass::Readback, readback);
            let data = result?;
            self.telemetry.bytes_downloaded += data.len() as u64;
            Ok(data)
        }

        pub(super) fn precompile(
            &mut self,
            plan: &KernelPlan<'_>,
        ) -> Result<(), GpuBatchError> {
            self.ensure_pipeline(plan).map(|_| ())
        }

        /// Compile a pipeline or return the cached one. Cache key is the plan
        /// label; shader errors are surfaced as `Init` errors instead of
        /// panicking.
        pub(super) fn ensure_pipeline(
            &mut self,
            plan: &KernelPlan<'_>,
        ) -> Result<wgpu::ComputePipeline, GpuBatchError> {
            if let Some(pipeline) = self.pipelines.get(plan.label) {
                self.telemetry.cache_hits += 1;
                return Ok(pipeline.clone());
            }
            if plan.workgroup_size > self.caps.max_workgroup_size_x {
                return Err(GpuBatchError::InvalidInput(format!(
                    "kernel `{}` workgroup size {} exceeds the device max of {}",
                    plan.label, plan.workgroup_size, self.caps.max_workgroup_size_x
                )));
            }

            self.device
                .push_error_scope(wgpu::ErrorFilter::Validation);
            let shader = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(plan.label),
                source: wgpu::ShaderSource::Wgsl(plan.wgsl.into()),
            });
            let pipeline = self
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(plan.label),
                    layout: None,
                    module: &shader,
                    entry_point: Some(plan.entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                });
            let error = block_on(self.device.pop_error_scope());
            self.telemetry.cache_misses += 1;
            if let Some(error) = error {
                return Err(GpuBatchError::Init(format!(
                    "shader `{}` failed validation: {error}",
                    plan.label
                )));
            }
            self.pipelines
                .insert(plan.label.to_string(), pipeline.clone());
            Ok(pipeline)
        }

        pub(super) fn dispatch(
            &mut self,
            plan: &KernelPlan<'_>,
            inputs: &[&[u8]],
            output_sizes: &[u64],
        ) -> Result<Vec<Vec<u8>>, GpuBatchError> {
            let started = Instant::now();
            let pipeline = self.ensure_pipeline(plan)?;
            let layout = pipeline.get_bind_group_layout(0);

            let workgroups = plan.workgroups();
            if workgroups == 0 || workgroups > self.caps.max_workgroups_per_dimension {
                return Err(GpuBatchError::TooLarge {
                    what: "dispatch workgroups",
                    requested: workgroups as u64,
                    limit: self.caps.max_workgroups_per_dimension as u64,
                });
            }
            let bindings = (inputs.len() + output_sizes.len()) as u32;
            if bindings > self.caps.max_storage_buffers {
                return Err(GpuBatchError::InvalidInput(format!(
                    "kernel `{}` binds {bindings} storage buffers, device allows {}",
                    plan.label, self.caps.max_storage_buffers
                )));
            }

            let mut uploaded = 0u64;
            let per_buffer_limit = self.caps.max_dispatch_buffer_bytes();
            let mut storage = Vec::with_capacity(inputs.len() + output_sizes.len());
            for data in inputs {
                let size = data.len() as u64;
                if size > per_buffer_limit {
                    return Err(GpuBatchError::TooLarge {
                        what: "input buffer",
                        requested: size,
                        limit: per_buffer_limit,
                    });
                }
                let buffer = self
                    .pool
                    .checkout(&self.device, BufferClass::Storage, size, "gpu-batch-input");
                if !data.is_empty() {
                    self.queue.write_buffer(&buffer, 0, data);
                }
                uploaded += size;
                storage.push((size, buffer));
            }
            for size in output_sizes {
                if *size > per_buffer_limit {
                    // Release anything already leased back to the pool first.
                    for (_, buffer) in storage {
                        self.pool.checkin(BufferClass::Storage, buffer);
                    }
                    return Err(GpuBatchError::TooLarge {
                        what: "output buffer",
                        requested: *size,
                        limit: per_buffer_limit,
                    });
                }
                let buffer =
                    self.pool
                        .checkout(&self.device, BufferClass::Storage, *size, "gpu-batch-output");
                storage.push((*size, buffer));
            }

            // Bind exactly the logical slice so `arrayLength` inside the shader
            // sees the kernel's element count, not the pool-rounded allocation.
            let entries: Vec<wgpu::BindGroupEntry<'_>> = storage
                .iter()
                .enumerate()
                .map(|(i, (size, buffer))| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer,
                        offset: 0,
                        size: wgpu::BufferSize::new(*size),
                    }),
                })
                .collect();
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(plan.label),
                layout: &layout,
                entries: &entries,
            });

            let mut readbacks = Vec::with_capacity(output_sizes.len());
            for size in output_sizes {
                readbacks.push(self.pool.checkout(
                    &self.device,
                    BufferClass::Readback,
                    *size,
                    "gpu-batch-readback",
                ));
            }

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gpu-batch-encoder"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gpu-batch-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            for (i, size) in output_sizes.iter().enumerate() {
                let src = &storage[inputs.len() + i].1;
                encoder.copy_buffer_to_buffer(src, 0, &readbacks[i], 0, *size);
            }
            self.queue.submit(Some(encoder.finish()));

            let mut downloaded = 0u64;
            let mut outputs = Vec::with_capacity(output_sizes.len());
            let mut failure = None;
            for (buffer, size) in readbacks.iter().zip(output_sizes.iter()) {
                if failure.is_some() {
                    break;
                }
                match map_and_read(&self.device, buffer, *size) {
                    Ok(data) => {
                        downloaded += data.len() as u64;
                        outputs.push(data);
                    }
                    Err(e) => failure = Some(e),
                }
            }

            // Return every pooled buffer. `map_and_read` unmaps the buffers it
            // touched; an untouched buffer was never mapped, so it is already
            // reusable (unmapping it again would be a validation error).
            for (_, buffer) in storage {
                self.pool.checkin(BufferClass::Storage, buffer);
            }
            for buffer in readbacks {
                self.pool.checkin(BufferClass::Readback, buffer);
            }

            if let Some(error) = failure {
                return Err(error);
            }

            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            self.telemetry.kernel = Some(plan.label.to_string());
            self.telemetry.last_dispatch_ms = elapsed_ms;
            self.telemetry.last_workgroups = workgroups;
            self.telemetry.last_invocations = plan.invocations;
            self.telemetry.bytes_uploaded += uploaded;
            self.telemetry.bytes_downloaded += downloaded;
            self.telemetry.dispatches += 1;
            Ok(outputs)
        }
    }

    /// Map a COPY_DST buffer as read and copy it out. Unmaps on every path.
    fn map_and_read(
        device: &wgpu::Device,
        buffer: &wgpu::Buffer,
        len: u64,
    ) -> Result<Vec<u8>, GpuBatchError> {
        let (tx, rx) = mpsc::channel();
        buffer
            .slice(0..len)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        let _ = device.poll(wgpu::Maintain::Wait);
        let mapped = match rx.recv_timeout(READBACK_TIMEOUT) {
            Ok(result) => result,
            Err(_) => {
                buffer.unmap();
                return Err(GpuBatchError::Execution(format!(
                    "readback timed out after {}s",
                    READBACK_TIMEOUT.as_secs()
                )));
            }
        };
        if let Err(e) = mapped {
            // A failed map leaves the buffer unmapped; do not call `unmap`.
            return Err(GpuBatchError::Execution(format!(
                "readback mapping failed: {e}"
            )));
        }
        let data = buffer.slice(0..len).get_mapped_range().to_vec();
        buffer.unmap();
        Ok(data)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// Initialise a batch, or return `None` (with a printed reason) on machines
    /// without a usable adapter. Tests then skip instead of failing.
    fn batch_or_skip() -> Option<GpuBatch> {
        let mut batch = GpuBatch::new();
        match batch.init() {
            Ok(caps) => {
                eprintln!(
                    "[gpu_batch] adapter={} backend={} type={} max_buffer={}MiB max_wg={}",
                    caps.adapter,
                    caps.backend,
                    caps.device_type,
                    caps.max_buffer_size / (1024 * 1024),
                    caps.max_workgroups_per_dimension
                );
                Some(batch)
            }
            Err(e) => {
                eprintln!("[gpu_batch] GPU test skipped: {e}");
                None
            }
        }
    }

    #[test]
    fn construction_is_lazy_and_does_not_touch_the_gpu() {
        let start = Instant::now();
        let batch = GpuBatch::new();
        assert!(!batch.is_initialized());
        assert!(batch.caps().is_none());
        assert!(batch.telemetry().kernel.is_none());
        assert!(start.elapsed().as_millis() < 250);
    }

    #[test]
    fn disabled_batch_falls_back_with_a_clear_reason() {
        let input = [0.0f32, 1.5, -2.25, 1e6];
        let mut batch = GpuBatch::disabled();

        let err = batch.init().expect_err("disabled batch must not initialise");
        assert!(matches!(err, GpuBatchError::Disabled(_)), "{err:?}");
        assert!(!batch.is_initialized());
        assert!(!batch.is_available());

        let err = batch
            .f32_add_one(&input)
            .expect_err("run must fail on a disabled batch");
        assert!(err.reason().contains("disabled"), "reason: {err}");
        assert!(batch.last_fallback_reason().is_some());

        // Automatic CPU fallback: correct results, no panic.
        assert_eq!(batch.f32_add_one_or_cpu(&input), add_one_cpu(&input));
        assert!(!batch.is_initialized());
        assert_eq!(batch.pool_stats(), PoolStats::default());
    }

    #[test]
    fn oversized_requests_are_rejected_before_device_creation() {
        let mut batch = GpuBatch::new();
        let plan = KernelPlan::new("oversize", ADD_ONE_WGSL).with_invocations(4);
        let input = [0u8; 4];

        let err = batch
            .run(&plan, &[&input], &[MAX_BUFFER_BYTES + 4])
            .expect_err("per-buffer bound must reject");
        assert!(
            matches!(
                err,
                GpuBatchError::TooLarge {
                    what: "output buffer",
                    ..
                }
            ),
            "{err:?}"
        );

        // Three 48 MiB outputs exceed the 128 MiB per-dispatch bound.
        let outputs = [48 * 1024 * 1024u64; 3];
        let err = batch
            .run(&plan, &[&input], &outputs)
            .expect_err("dispatch byte bound must reject");
        assert!(
            matches!(
                err,
                GpuBatchError::TooLarge {
                    what: "dispatch bytes",
                    ..
                }
            ),
            "{err:?}"
        );

        // Rejection happens without initialising a device.
        assert!(!batch.is_initialized());

        // Inconsistent requests are rejected, too.
        let empty_plan = KernelPlan::new("", ADD_ONE_WGSL).with_invocations(1);
        assert!(matches!(
            batch.run(&empty_plan, &[&input], &[4]),
            Err(GpuBatchError::InvalidInput(_))
        ));
        let zero_plan = KernelPlan::new("zero", ADD_ONE_WGSL);
        assert!(matches!(
            batch.run(&zero_plan, &[&input], &[4]),
            Err(GpuBatchError::InvalidInput(_))
        ));
        assert!(!batch.is_initialized());
    }

    #[test]
    fn workgroup_sizing_rounds_up() {
        assert_eq!(workgroups_for(0, 64), 0);
        assert_eq!(workgroups_for(1, 64), 1);
        assert_eq!(workgroups_for(64, 64), 1);
        assert_eq!(workgroups_for(65, 64), 2);
        assert_eq!(workgroups_for(1_000_000, 64), 15_625);
        assert_eq!(workgroups_for(10, 0), 0);
        let plan = KernelPlan::new("wg", ADD_ONE_WGSL).with_invocations(129);
        assert_eq!(plan.workgroups(), 3);
        assert_eq!(plan.with_workgroup_size(256).workgroups(), 1);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn backend_env_is_respected_and_windows_prefers_dx12() {
        use wgpu_backend::{candidate_backends, default_candidates, parse_backend_env};

        assert_eq!(parse_backend_env("dx12"), Some(wgpu::Backends::DX12));
        assert_eq!(parse_backend_env("VULKAN"), Some(wgpu::Backends::VULKAN));
        assert_eq!(
            parse_backend_env("dx12,vulkan"),
            Some(wgpu::Backends::DX12 | wgpu::Backends::VULKAN)
        );
        assert_eq!(parse_backend_env("  "), None);
        assert_eq!(parse_backend_env("nonsense"), None);

        assert_eq!(
            candidate_backends(Some("vulkan")),
            vec![wgpu::Backends::VULKAN]
        );
        // Unparsable values degrade to the platform defaults instead of failing.
        assert_eq!(candidate_backends(Some("nonsense")), default_candidates());

        #[cfg(target_os = "windows")]
        assert_eq!(default_candidates()[0], wgpu::Backends::DX12);
        #[cfg(not(target_os = "windows"))]
        assert_ne!(default_candidates()[0], wgpu::Backends::DX12);
    }

    #[cfg(not(feature = "gpu"))]
    #[test]
    fn feature_off_reports_a_clear_reason() {
        let input = [1.0f32, 2.0, 3.0];
        let mut batch = GpuBatch::new();
        assert!(!batch.feature_available());
        let err = batch.f32_add_one(&input).expect_err("no GPU feature");
        assert_eq!(err, GpuBatchError::FeatureNotCompiled);
        assert!(err.reason().contains("gpu"));
        assert_eq!(batch.f32_add_one_or_cpu(&input), add_one_cpu(&input));
    }

    #[test]
    fn add_one_matches_cpu_bit_exactly() {
        let Some(mut batch) = batch_or_skip() else {
            return;
        };
        assert!(batch.is_initialized());
        let caps = batch.caps().expect("caps after init");
        assert!(!caps.adapter.is_empty());
        assert!(!caps.backend.is_empty());
        assert!(caps.max_buffer_size >= 4);

        // Values exactly representable in f32, so +1.0 is exact and the GPU
        // must agree with the CPU bit for bit.
        let input: Vec<f32> = (0..10_001)
            .map(|i| (i as f32) * 0.5 - 2_500.0)
            .collect();
        let gpu = batch.f32_add_one(&input).expect("gpu add_one");
        let cpu = add_one_cpu(&input);
        assert_eq!(gpu.len(), cpu.len());
        for (i, (g, c)) in gpu.iter().zip(cpu.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                c.to_bits(),
                "mismatch at {i}: gpu={g} cpu={c}"
            );
        }
    }

    #[test]
    fn add_one_is_deterministic_across_runs() {
        let Some(mut batch) = batch_or_skip() else {
            return;
        };
        let input: Vec<f32> = (0..4_096).map(|i| ((i * 37) % 1_000) as f32 * 0.25).collect();
        let first = batch.f32_add_one(&input).expect("first run");
        let second = batch.f32_add_one(&input).expect("second run");
        assert_eq!(first, second);
        for (a, b) in first.iter().zip(second.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn pipeline_cache_and_buffer_pool_are_reused() {
        let Some(mut batch) = batch_or_skip() else {
            return;
        };
        let input: Vec<f32> = (0..1_024).map(|i| i as f32).collect();

        batch.f32_add_one(&input).expect("first run");
        let after_first = batch.pool_stats();
        let telemetry = batch.telemetry();
        assert_eq!(telemetry.cache_misses, 1, "first run compiles the pipeline");
        assert_eq!(telemetry.cache_hits, 0);
        assert_eq!(batch.pipeline_count(), 1);

        batch.f32_add_one(&input).expect("second run");
        let telemetry = batch.telemetry();
        assert_eq!(batch.pipeline_count(), 1, "pipeline must be cached");
        assert!(telemetry.cache_hits >= 1, "cache hit expected: {telemetry:?}");
        assert_eq!(telemetry.cache_misses, 1);

        let after_second = batch.pool_stats();
        assert_eq!(
            after_second.created, after_first.created,
            "identical runs must not allocate new buffers"
        );
        assert!(
            after_second.hits > after_first.hits,
            "second run must reuse pooled buffers ({after_first:?} -> {after_second:?})"
        );
        assert!(after_second.free_buffers <= MAX_POOL_BUFFERS);
        assert!(after_second.free_bytes <= MAX_POOL_BYTES);
    }

    #[test]
    fn telemetry_records_the_dispatch() {
        let Some(mut batch) = batch_or_skip() else {
            return;
        };
        let input: Vec<f32> = (0..2_048).map(|i| i as f32).collect();
        let expected_bytes = input.len() as u64 * 4;
        let _ = batch.f32_add_one(&input).expect("dispatch");

        let telemetry = batch.telemetry();
        assert_eq!(telemetry.kernel.as_deref(), Some(ADD_ONE_LABEL));
        assert_eq!(telemetry.dispatches, 1);
        assert_eq!(telemetry.bytes_uploaded, expected_bytes);
        assert_eq!(telemetry.bytes_downloaded, expected_bytes);
        assert_eq!(telemetry.last_invocations, input.len() as u64);
        assert_eq!(telemetry.last_workgroups, workgroups_for(input.len() as u64, 64));
        assert!(telemetry.last_dispatch_ms >= 0.0);
        assert!(telemetry.last_dispatch_ms < 60_000.0);
    }

    #[test]
    fn large_but_valid_buffer_is_bounded_and_supported() {
        let Some(mut batch) = batch_or_skip() else {
            return;
        };
        // 1 MiB of f32 goes through the pool and stays inside every bound.
        let n = 262_144;
        let input: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let out = batch.f32_add_one(&input).expect("large run");
        assert_eq!(out.len(), n);
        assert_eq!(out[0], 1.0);
        assert_eq!(out[n - 1], (n - 1) as f32 + 1.0);

        let stats = batch.pool_stats();
        assert!(stats.free_bytes <= MAX_POOL_BYTES);
        assert!(stats.free_buffers <= MAX_POOL_BUFFERS);
    }

    #[test]
    fn storage_buffer_helpers_round_trip() {
        let Some(mut batch) = batch_or_skip() else {
            return;
        };
        let bytes: Vec<u8> = (0..64u32).flat_map(|i| i.to_le_bytes()).collect();
        let buffer = batch.create_storage("test-storage", &bytes).expect("create");
        assert_eq!(buffer.len(), bytes.len() as u64);
        assert_eq!(batch.readback(&buffer).expect("readback"), bytes);

        let patch: Vec<u8> = (100u32..108).flat_map(|i| i.to_le_bytes()).collect();
        batch.upload(&buffer, 16, &patch).expect("upload");
        let mut expected = bytes.clone();
        expected[16..16 + patch.len()].copy_from_slice(&patch);
        assert_eq!(batch.readback(&buffer).expect("readback 2"), expected);

        // Out-of-range uploads are rejected, not panicked.
        assert!(matches!(
            batch.upload(&buffer, buffer.len(), &patch),
            Err(GpuBatchError::InvalidInput(_))
        ));

        let zeros = batch.allocate_storage("test-zeros", 32).expect("allocate");
        assert_eq!(batch.readback(&zeros).expect("readback 3"), vec![0u8; 32]);
    }

    #[test]
    #[ignore = "benchmark; run with --ignored --nocapture"]
    fn bench_add_one_1m() {
        let n = 1_000_000usize;
        let input: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
        let Some(mut batch) = batch_or_skip() else {
            return;
        };

        // Warm up the device, pipeline and pool.
        let _ = batch.f32_add_one(&input).expect("warmup");

        let start = Instant::now();
        let out = batch.f32_add_one(&input).expect("bench dispatch");
        let ms = start.elapsed().as_secs_f64() * 1000.0;

        let cpu_start = Instant::now();
        let cpu = add_one_cpu(&input);
        let cpu_ms = cpu_start.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(out.len(), cpu.len());
        assert_eq!(out[n / 2].to_bits(), cpu[n / 2].to_bits());

        let moved = n as f64 * 8.0; // 4 B read + 4 B written per element
        let gbs = moved / (ms / 1000.0) / 1e9;
        let telemetry = batch.telemetry();
        let pool = batch.pool_stats();
        eprintln!(
            "[bench-add-one] n={n} gpu={ms:.3}ms ({gbs:.2} GB/s, {:.1} Melem/s) cpu={cpu_ms:.3}ms \
             workgroups={} pooled_created={} free_bytes={} cached_pipelines={}",
            n as f64 / (ms / 1000.0) / 1e6,
            telemetry.last_workgroups,
            pool.created,
            pool.free_bytes,
            batch.pipeline_count()
        );
    }
}
