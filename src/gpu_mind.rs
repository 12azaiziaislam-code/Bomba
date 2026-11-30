//! Batched mind inference on the GPU.
//!
//! A [`crate::mind::MindArtifact`] is a small tanh MLP. Running one of them is
//! cheap; running tens of thousands of *different* minds every tick is what
//! makes a population-scale simulation expensive. This module packs many flat
//! weight vectors and many sensor vectors into storage buffers, runs one
//! `mlp-tanh` forward pass per agent in a single compute dispatch, and reads
//! back the chosen actions plus the raw output scores.
//!
//! ## Kernel layout
//!
//! ```text
//! weights: n * params_len(input, hidden, output, false)  (one flat MLP per agent)
//!     w1: hidden * input   row-major, one row per hidden unit
//!     b1: hidden
//!     w2: output * hidden  row-major, one row per output unit
//!     b2: output
//! observations: n * input
//! scores:       n * output   (read back for parity / diagnostics)
//! actions:      n           (u32 in the buffer, u16 on the host)
//! ```
//!
//! One invocation handles one agent, so one dispatch is
//! `ceil(n / 64) x 1 x 1` with `@workgroup_size(64)`. The shader mirrors
//! [`crate::mind::MindRuntime::observe`] operation for operation (same
//! summation order, tanh after the hidden bias, argmax with a strict `>` so
//! ties keep the lowest index), which keeps CPU and GPU actions identical.
//!
//! ## 100k agents: chunked dispatches
//!
//! A single dispatch cannot hold 100k minds with wide genomes without
//! exceeding the per-buffer bounds. [`MAX_BATCH_AGENTS`] is therefore the cap
//! on *requests*, not on one dispatch: [`GpuMindBatch::batch_cap`] is the
//! largest agent count whose weights and observations fit the bounded storage
//! buffers, and a larger request is split into `ceil(n / batch_cap)`
//! dispatches. Every chunk uploads only its own weights and observations, so
//! per-dispatch GPU memory is independent of the population size. Weight chunks
//! are kept resident for reuse (the steady state where minds change less often
//! than sensors); that cache is bounded by the request cap, at most
//! `MAX_BATCH_AGENTS * params * 4` bytes (92 MiB for 100k 229-parameter minds).
//!
//! ## Fallback
//!
//! CPU is always compiled and always correct. The GPU path is used only when
//! the `gpu` cargo feature is on and an adapter exists. Otherwise every agent
//! is served by the portable flat forward pass and
//! [`GpuMindBatch::fallback_reason`] explains why. The device and pipeline are
//! created once in [`GpuMindBatch::new`] and reused for every
//! [`GpuMindBatch::infer`] call.
//!
//! Recurrent minds (`mlp-tanh-recurrent`) are rejected by the constructor:
//! their hidden state makes each agent a state machine, which is not a
//! single-pass batch operation.

#![allow(dead_code)]

use crate::mind::{params_len, MindArtifact, ARCH_MLP, INPUT_CLAMP, WEIGHT_LIMIT};

/// Hard cap on agents **per request**, independent of the requested
/// `max_batch`. Requests above [`GpuMindBatch::batch_cap`] are split into
/// chunked dispatches.
pub const MAX_BATCH_AGENTS: usize = 100_000;
/// Upper bound on one dispatch's weight buffer (all agents in that chunk).
pub const MAX_WEIGHT_BYTES: usize = 64 * 1024 * 1024;
/// Upper bound on the per-batch observation buffer.
pub const MAX_OBSERVATION_BYTES: usize = 32 * 1024 * 1024;
/// Absolute score tolerance used by the CPU/GPU parity tests.
pub const PARITY_ABS_TOLERANCE: f32 = 2e-3;
/// Relative score tolerance used by the CPU/GPU parity tests.
pub const PARITY_REL_TOLERANCE: f32 = 2e-3;

/// Which kernel served the most recent inference request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MindRoute {
    #[default]
    Cpu,
    Gpu,
}

/// Errors surfaced by the explicit constructor. Runtime GPU failures never
/// propagate: they are recorded in [`GpuMindBatch::fallback_reason`] and the
/// batch silently serves the request from the CPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuMindError {
    /// The template or an uploaded mind failed [`MindArtifact::validate`].
    InvalidArtifact(String),
    /// Only `mlp-tanh` can be batched in one pass.
    UnsupportedArchitecture {
        found: String,
        supported: &'static str,
    },
    /// `max_batch` was zero or an upload/inference batch exceeded it.
    InvalidBatch { requested: usize, max: usize },
    /// A flat weight upload was not a whole number of agents.
    InvalidWeights { len: usize, params: usize },
    /// Built without `--features gpu`.
    FeatureNotCompiled,
    /// Feature compiled but no usable adapter was found.
    NoAdapter,
    /// Adapter/device/pipeline initialization failed.
    Init(String),
    /// Dispatch, mapping, or readback failed or timed out.
    Execution(String),
}

impl std::fmt::Display for GpuMindError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuMindError::InvalidArtifact(m) => write!(f, "invalid mind artifact: {m}"),
            GpuMindError::UnsupportedArchitecture { found, supported } => write!(
                f,
                "architecture {found:?} cannot run in a single GPU pass (supported: {supported:?})"
            ),
            GpuMindError::InvalidBatch { requested, max } => write!(
                f,
                "batch of {requested} agents exceeds the configured maximum of {max}"
            ),
            GpuMindError::InvalidWeights { len, params } => write!(
                f,
                "flat weight vector of {len} values is not a whole number of {params}-parameter minds"
            ),
            GpuMindError::FeatureNotCompiled => write!(f, "built without the `gpu` feature"),
            GpuMindError::NoAdapter => write!(f, "no suitable GPU adapter found"),
            GpuMindError::Init(m) => write!(f, "GPU initialization failed: {m}"),
            GpuMindError::Execution(m) => write!(f, "GPU execution failed: {m}"),
        }
    }
}

impl std::error::Error for GpuMindError {}

/// Same sanitation rule as the portable runtime: non-finite sensors become
/// zero, finite ones are clamped to `[-clamp, clamp]`.
#[inline]
fn sanitize(x: f32, clamp: f32) -> f32 {
    if x.is_finite() {
        x.clamp(-clamp, clamp)
    } else {
        0.0
    }
}

/// Largest chunk that fits the bounded buffers for this shape.
///
/// Returns 0 for a zero request or an invalid shape. This is the effective
/// per-dispatch cap used by the GPU path; requests larger than it are split
/// into that many dispatches rather than being rejected.
pub fn batch_capacity(input: usize, hidden: usize, output: usize, requested: usize) -> usize {
    if requested == 0 {
        return 0;
    }
    let Ok(params) = params_len(input, hidden, output, false) else {
        return 0;
    };
    let requested = requested.min(MAX_BATCH_AGENTS);
    let weight_cap = MAX_WEIGHT_BYTES / params.saturating_mul(4).max(1);
    let observation_cap = MAX_OBSERVATION_BYTES / input.max(1).saturating_mul(4);
    requested.min(weight_cap.max(1)).min(observation_cap.max(1))
}

/// Number of chunked dispatches needed for `agents` agents at `chunk` agents
/// per dispatch. Returns 0 for either zero input.
pub fn chunk_count(agents: usize, chunk: usize) -> usize {
    if agents == 0 || chunk == 0 {
        0
    } else {
        agents.div_ceil(chunk)
    }
}

/// Reinterpret a little-endian `f32` slice as bytes for a storage buffer.
///
/// wgpu storage buffers are raw bytes and all supported targets are
/// little-endian; the big-endian branch keeps the code honest elsewhere.
#[inline]
fn f32_bytes(values: &[f32]) -> std::borrow::Cow<'_, [u8]> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `f32` is plain old data with no padding, and the resulting
        // slice covers exactly the same memory with alignment 1.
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

/// Reference forward pass shared by the CPU fallback and the parity tests.
///
/// `sensors` must already be sanitised to exactly `input` values (padding is
/// the caller's job, mirroring `MindRuntime::observe`). The summation order is
/// identical to the portable runtime: hidden bias, then inputs in order, then
/// the output bias, then hidden units in order.
fn cpu_forward_scores(
    weights: &[f32],
    input: usize,
    hidden: usize,
    output: usize,
    sensors: &[f32],
    hidden_scratch: &mut [f32],
    scores: &mut [f32],
) {
    let w1_len = hidden * input;
    let b1_off = w1_len;
    let w2_off = b1_off + hidden;
    let b2_off = w2_off + output * hidden;

    for h in 0..hidden {
        let row = &weights[h * input..h * input + input];
        let mut sum = weights[b1_off + h];
        for (w, x) in row.iter().zip(sensors.iter()) {
            sum += w * x;
        }
        hidden_scratch[h] = sum.tanh();
    }
    for o in 0..output {
        let row = &weights[w2_off + o * hidden..w2_off + (o + 1) * hidden];
        let mut sum = weights[b2_off + o];
        for (w, h) in row.iter().zip(hidden_scratch.iter()) {
            sum += w * h;
        }
        scores[o] = sum;
    }
}

/// Lowest index wins ties, exactly like the shader and `MindRuntime::observe`.
fn argmax(scores: &[f32]) -> u16 {
    let mut best = 0usize;
    for (o, v) in scores.iter().enumerate().skip(1) {
        if *v > scores[best] {
            best = o;
        }
    }
    best as u16
}

/// A reusable batched mind-inference engine.
pub struct GpuMindBatch {
    template: MindArtifact,
    input: usize,
    hidden: usize,
    output: usize,
    params: usize,
    max_batch: usize,
    batch_cap: usize,
    /// `n_weights * params` flat weights uploaded for individual agents.
    /// Agents beyond `n_weights` use the template weights.
    weights: Vec<f32>,
    n_weights: usize,
    /// Reused buffer for one chunk's flat, sanitised observation block.
    obs_scratch: Vec<f32>,
    /// Reused buffer for one chunk's weights when the template must be
    /// replicated or uploaded and template weights are mixed. Bounded by
    /// `batch_cap * params`, never by the population size.
    chunk_weights: Vec<f32>,
    /// Bumped whenever the uploaded weights change; lets the backend skip the
    /// weight upload when a population's minds are stable across ticks.
    weight_epoch: u64,
    force_cpu: bool,
    fallback_reason: Option<String>,
    last_route: MindRoute,
    #[cfg(feature = "gpu")]
    kernel: Option<backend::MindKernel>,
}

impl std::fmt::Debug for GpuMindBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuMindBatch")
            .field("input", &self.input)
            .field("hidden", &self.hidden)
            .field("output", &self.output)
            .field("max_batch", &self.max_batch)
            .field("batch_cap", &self.batch_cap)
            .field("uploaded_minds", &self.n_weights)
            .field("is_gpu", &self.is_gpu())
            .field("fallback_reason", &self.fallback_reason)
            .finish()
    }
}

impl GpuMindBatch {
    /// Validate the template, size the batch, and (when compiled with `gpu` and
    /// an adapter exists) create the device and pipeline once.
    ///
    /// A missing adapter or a failed device is not an error: the batch starts
    /// in CPU mode and [`fallback_reason`] reports the blocker.
    pub fn new(artifact_template: &MindArtifact, max_batch: usize) -> Result<Self, GpuMindError> {
        artifact_template
            .validate()
            .map_err(|e| GpuMindError::InvalidArtifact(e.to_string()))?;
        if artifact_template.architecture != ARCH_MLP {
            return Err(GpuMindError::UnsupportedArchitecture {
                found: artifact_template.architecture.clone(),
                supported: ARCH_MLP,
            });
        }
        if max_batch == 0 {
            return Err(GpuMindError::InvalidBatch {
                requested: 0,
                max: MAX_BATCH_AGENTS,
            });
        }

        let input = artifact_template.input;
        let hidden = artifact_template.hidden;
        let output = artifact_template.output;
        let params = params_len(input, hidden, output, false)
            .map_err(|e| GpuMindError::InvalidArtifact(e.to_string()))?;

        let max_batch = max_batch.min(MAX_BATCH_AGENTS);
        let batch_cap = batch_capacity(input, hidden, output, max_batch);

        let mut batch = Self {
            template: artifact_template.clone(),
            input,
            hidden,
            output,
            params,
            max_batch,
            batch_cap,
            weights: Vec::new(),
            n_weights: 0,
            obs_scratch: Vec::new(),
            chunk_weights: Vec::new(),
            weight_epoch: 0,
            force_cpu: false,
            fallback_reason: None,
            last_route: MindRoute::Cpu,
            #[cfg(feature = "gpu")]
            kernel: None,
        };
        batch.init_backend();
        Ok(batch)
    }

    /// `true` when a GPU compute path is compiled, initialized, and not
    /// explicitly forced off. Any request up to [`max_batch`](Self::max_batch)
    /// can use it; requests above [`batch_cap`](Self::batch_cap) are chunked.
    /// Check [`last_route`](Self::last_route) for the kernel actually used.
    pub fn is_gpu(&self) -> bool {
        !self.force_cpu && self.kernel_present()
    }

    /// Why the GPU path is unavailable (feature off, no adapter, init failed,
    /// or explicitly forced CPU), or the last execution error.
    pub fn fallback_reason(&self) -> Option<&str> {
        if self.force_cpu {
            return Some("GPU path disabled by caller (force_cpu)");
        }
        self.fallback_reason.as_deref()
    }

    /// Kernel used by the most recent [`infer`](Self::infer) call.
    pub fn last_route(&self) -> MindRoute {
        self.last_route
    }

    /// Configured (requested) batch ceiling, clamped to [`MAX_BATCH_AGENTS`].
    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// Largest chunk the GPU storage buffers can hold for this shape. A larger
    /// request is split into that many dispatches; it is not rejected.
    pub fn batch_cap(&self) -> usize {
        self.batch_cap
    }

    /// Number of GPU dispatches [`infer`](Self::infer) would use for `n` agents
    /// (`ceil(n / batch_cap)`). Zero for an empty request.
    pub fn chunks_for(&self, n: usize) -> usize {
        chunk_count(n.min(self.max_batch), self.batch_cap)
    }

    /// Adapter name when a GPU device is live, else `None`. Honest reporting
    /// for UIs and benchmarks; never probes a device.
    pub fn adapter(&self) -> Option<&str> {
        #[cfg(feature = "gpu")]
        {
            self.kernel.as_ref().map(|k| k.adapter())
        }
        #[cfg(not(feature = "gpu"))]
        {
            None
        }
    }

    /// Graphics backend (`DX12`, `Vulkan`, ...) when a GPU device is live.
    pub fn backend(&self) -> Option<&str> {
        #[cfg(feature = "gpu")]
        {
            self.kernel.as_ref().map(|k| k.backend())
        }
        #[cfg(not(feature = "gpu"))]
        {
            None
        }
    }

    pub fn input(&self) -> usize {
        self.input
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn output(&self) -> usize {
        self.output
    }

    /// Number of agents with individually uploaded weights; the rest reuse the
    /// template.
    pub fn uploaded_minds(&self) -> usize {
        self.n_weights
    }

    /// Disable (or re-enable) the GPU path without dropping the device. Useful
    /// for deterministic CPU-only runs and for tests.
    pub fn set_force_cpu(&mut self, force: bool) {
        self.force_cpu = force;
    }

    /// Upload one mind per agent. Each mind must match the template's interface
    /// and architecture. Returns the number of agents uploaded.
    pub fn upload_minds(&mut self, minds: &[MindArtifact]) -> Result<usize, GpuMindError> {
        if minds.len() > self.max_batch {
            return Err(GpuMindError::InvalidBatch {
                requested: minds.len(),
                max: self.max_batch,
            });
        }
        for (i, mind) in minds.iter().enumerate() {
            mind.validate()
                .map_err(|e| GpuMindError::InvalidArtifact(format!("mind {i}: {e}")))?;
            if mind.architecture != ARCH_MLP {
                return Err(GpuMindError::UnsupportedArchitecture {
                    found: mind.architecture.clone(),
                    supported: ARCH_MLP,
                });
            }
            if mind.input != self.input || mind.hidden != self.hidden || mind.output != self.output
            {
                return Err(GpuMindError::InvalidArtifact(format!(
                    "mind {i} is {}x{}x{}, batch expects {}x{}x{}",
                    mind.input, mind.hidden, mind.output, self.input, self.hidden, self.output
                )));
            }
        }

        let count = minds.len();
        self.resize_weights(count);
        for (i, mind) in minds.iter().enumerate() {
            let start = i * self.params;
            self.weights[start..start + self.params].copy_from_slice(&mind.weights);
        }
        self.n_weights = self.n_weights.max(count);
        self.weight_epoch = self.weight_epoch.wrapping_add(1);
        self.chunk_weights.clear();
        Ok(count)
    }

    /// Upload a flat block of `n * params` weights, sanitised into the same
    /// `[-WEIGHT_LIMIT, WEIGHT_LIMIT]` range the portable artifact enforces.
    /// Returns the number of agents uploaded.
    pub fn upload_weights(&mut self, flat: &[f32]) -> Result<usize, GpuMindError> {
        if self.params == 0 || flat.len() % self.params != 0 {
            return Err(GpuMindError::InvalidWeights {
                len: flat.len(),
                params: self.params,
            });
        }
        let count = flat.len() / self.params;
        if count > self.max_batch {
            return Err(GpuMindError::InvalidBatch {
                requested: count,
                max: self.max_batch,
            });
        }
        self.resize_weights(count);
        for (dst, src) in self.weights[..count * self.params]
            .iter_mut()
            .zip(flat.iter())
        {
            *dst = sanitize(*src, WEIGHT_LIMIT);
        }
        self.n_weights = self.n_weights.max(count);
        self.weight_epoch = self.weight_epoch.wrapping_add(1);
        self.chunk_weights.clear();
        Ok(count)
    }

    /// Batched forward pass: `n` agents, `n * input` observations (row-major).
    ///
    /// Agents beyond the uploaded weights reuse the template. Agents beyond
    /// `max_batch` are clamped away, so the result length is
    /// `min(n, max_batch)`. Missing observations are treated as zero sensors.
    pub fn infer(&mut self, observations: &[f32], n: usize) -> Vec<u16> {
        self.infer_with_scores(observations, n).0
    }

    /// Like [`infer`](Self::infer) but also returns the raw `output` scores per
    /// agent (`n * output`, row-major). These are the pre-argmax logits, which
    /// makes CPU/GPU parity measurable instead of just action-vs-action.
    pub fn infer_with_scores(&mut self, observations: &[f32], n: usize) -> (Vec<u16>, Vec<f32>) {
        let n = n.min(self.max_batch);
        if n == 0 {
            return (Vec::new(), Vec::new());
        }

        #[cfg(feature = "gpu")]
        if self.is_gpu() {
            match self.try_gpu(observations, n) {
                Ok(result) => {
                    self.last_route = MindRoute::Gpu;
                    self.fallback_reason = None;
                    return result;
                }
                Err(e) => {
                    self.fallback_reason = Some(e.to_string());
                }
            }
        }

        self.last_route = MindRoute::Cpu;
        self.cpu_infer(observations, n)
    }

    fn kernel_present(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            self.kernel.is_some()
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    #[cfg(feature = "gpu")]
    fn init_backend(&mut self) {
        let backends = match backend::detect() {
            Ok(backends) => backends,
            Err(reason) => {
                self.fallback_reason = Some(reason);
                return;
            }
        };
        match backend::MindKernel::with_timeout(
            backends,
            self.input,
            self.hidden,
            self.output,
            self.batch_cap,
        ) {
            Ok(kernel) => self.kernel = Some(kernel),
            Err(e) => self.fallback_reason = Some(e.to_string()),
        }
    }

    #[cfg(not(feature = "gpu"))]
    fn init_backend(&mut self) {
        self.fallback_reason = Some(GpuMindError::FeatureNotCompiled.to_string());
    }

    fn resize_weights(&mut self, agents: usize) {
        let needed = agents * self.params;
        if self.weights.len() < needed {
            self.weights.resize(needed, 0.0);
        }
    }

    /// Sanitise and flatten one chunk's observations into the reused scratch
    /// buffer. `start` is the agent index of the first row.
    fn prepare_observations(&mut self, observations: &[f32], start: usize, n: usize) {
        let input = self.input;
        let total = n * input;
        self.obs_scratch.clear();
        self.obs_scratch.reserve(total);
        for agent in 0..n {
            let base = (start + agent) * input;
            for k in 0..input {
                let raw = observations.get(base + k).copied().unwrap_or(0.0);
                self.obs_scratch.push(sanitize(raw, INPUT_CLAMP));
            }
        }
    }

    #[cfg(feature = "gpu")]
    fn try_gpu(
        &mut self,
        observations: &[f32],
        n: usize,
    ) -> Result<(Vec<u16>, Vec<f32>), GpuMindError> {
        let chunk = self.batch_cap.max(1);
        if self.kernel.is_none() {
            return Err(GpuMindError::NoAdapter);
        }
        let params = self.params;
        let mut actions = Vec::with_capacity(n);
        let mut scores = Vec::with_capacity(n * self.output);
        let mut start = 0usize;

        while start < n {
            let count = chunk.min(n - start);
            self.prepare_observations(observations, start, count);
            let needed = count * params;

            // Uploaded minds are contiguous, so a chunk wholly covered by them
            // can be borrowed directly. Chunks using any template agents need a
            // bounded scratch block (size is `count * params`, never `n * params`),
            // unless the kernel already has this exact chunk resident.
            let uploaded = start + count <= self.n_weights;
            let cached = self.kernel.as_ref().map_or(false, |kernel| {
                kernel.has_weights(self.weight_epoch, start, count)
            });
            if !uploaded && !cached {
                self.chunk_weights.resize(needed, 0.0);
                for slot in 0..count {
                    let agent = start + slot;
                    let dst = &mut self.chunk_weights[slot * params..(slot + 1) * params];
                    if agent < self.n_weights {
                        dst.copy_from_slice(&self.weights[agent * params..(agent + 1) * params]);
                    } else {
                        dst.copy_from_slice(&self.template.weights);
                    }
                }
            }

            let weights: &[f32] = if uploaded {
                let base = start * params;
                &self.weights[base..base + needed]
            } else if cached {
                &[]
            } else {
                &self.chunk_weights[..needed]
            };
            let weights_bytes = f32_bytes(weights);
            let observation_bytes = f32_bytes(&self.obs_scratch);
            // These are disjoint fields, so the immutable borrows can coexist.
            let kernel = self.kernel.as_ref().ok_or(GpuMindError::NoAdapter)?;
            let (chunk_actions, chunk_scores) = kernel.run(
                count,
                start,
                weights_bytes.as_ref(),
                observation_bytes.as_ref(),
                self.output,
                self.weight_epoch,
            )?;
            actions.extend_from_slice(&chunk_actions);
            scores.extend_from_slice(&chunk_scores);
            start += count;
        }
        Ok((actions, scores))
    }

    /// Portable CPU reference for the whole request. Uses the shared flat
    /// forward pass (same arithmetic as `MindRuntime::observe`) so the fallback
    /// does not build one runtime per agent and stays bounded at 100k agents.
    fn cpu_infer(&mut self, observations: &[f32], n: usize) -> (Vec<u16>, Vec<f32>) {
        let input = self.input;
        let hidden = self.hidden;
        let output = self.output;

        let mut actions = Vec::with_capacity(n);
        let mut scores = vec![0.0f32; n * output];
        let mut sensors = vec![0.0f32; input];
        let mut hidden_scratch = vec![0.0f32; hidden];

        for agent in 0..n {
            let base = agent * input;
            for (k, slot) in sensors.iter_mut().enumerate() {
                let raw = observations.get(base + k).copied().unwrap_or(0.0);
                *slot = sanitize(raw, INPUT_CLAMP);
            }

            let weights: &[f32] = if agent < self.n_weights {
                &self.weights[agent * self.params..(agent + 1) * self.params]
            } else {
                &self.template.weights
            };
            let row = &mut scores[agent * output..(agent + 1) * output];
            cpu_forward_scores(
                weights,
                input,
                hidden,
                output,
                &sensors,
                &mut hidden_scratch,
                row,
            );
            actions.push(argmax(row));
        }
        (actions, scores)
    }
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
    n: u32,
    input: u32,
    hidden: u32,
    output: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> observations: array<f32>;
@group(0) @binding(3) var<storage, read_write> scores: array<f32>;
@group(0) @binding(4) var<storage, read_write> actions: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let agent = gid.x;
    if (agent >= params.n) {
        return;
    }
    let input = params.input;
    let hidden = params.hidden;
    let output = params.output;
    let w1_len = hidden * input;
    let b1_off = w1_len;
    let w2_off = b1_off + hidden;
    let b2_off = w2_off + output * hidden;
    let agent_w = agent * (b2_off + output);
    let agent_x = agent * input;

    var best = -3.402823466e+38;
    var best_i = 0u;
    for (var o: u32 = 0u; o < output; o = o + 1u) {
        var sum = weights[agent_w + b2_off + o];
        for (var h: u32 = 0u; h < hidden; h = h + 1u) {
            var s = weights[agent_w + b1_off + h];
            for (var k: u32 = 0u; k < input; k = k + 1u) {
                s = s + weights[agent_w + h * input + k] * observations[agent_x + k];
            }
            sum = sum + weights[agent_w + w2_off + o * hidden + h] * tanh(s);
        }
        scores[agent * output + o] = sum;
        if (sum > best) {
            best = sum;
            best_i = o;
        }
    }
    actions[agent] = best_i;
}
"#;

    /// Minimal executor for wgpu futures; they resolve without timers or IO, so
    /// a spinning no-op waker is enough and avoids an async runtime dependency.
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

    fn backend_candidates() -> [wgpu::Backends; 4] {
        [
            wgpu::Backends::VULKAN,
            wgpu::Backends::DX12,
            wgpu::Backends::METAL,
            wgpu::Backends::GL,
        ]
    }

    /// Probe one backend in isolation so a broken API cannot hide a working one.
    fn probe_backend(backends: wgpu::Backends) -> Result<bool, ()> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let instance = new_instance(backends);
            let found = instance
                .enumerate_adapters(backends)
                .into_iter()
                .max_by_key(|a| rank(&a.get_info()))
                .is_some();
            let _ = tx.send(found);
        });
        rx.recv_timeout(Duration::from_secs(2)).map_err(|_| ())
    }

    static DETECT: std::sync::OnceLock<Result<wgpu::Backends, String>> = std::sync::OnceLock::new();

    /// Process-wide adapter detection. The first call may take a few seconds on
    /// a machine with missing or wedged drivers; later calls are instant.
    pub(super) fn detect() -> Result<wgpu::Backends, String> {
        DETECT
            .get_or_init(|| {
                let mut notes = Vec::new();
                for backends in backend_candidates() {
                    match probe_backend(backends) {
                        Ok(true) => return Ok(backends),
                        Ok(false) => notes.push(format!("{backends:?}: no adapter")),
                        Err(()) => notes.push(format!("{backends:?}: timed out")),
                    }
                }
                Err(format!(
                    "no usable GPU adapter for mind inference ({})",
                    if notes.is_empty() {
                        "no backends compiled".to_string()
                    } else {
                        notes.join(", ")
                    }
                ))
            })
            .clone()
    }

    pub(super) struct MindKernel {
        device: wgpu::Device,
        queue: wgpu::Queue,
        pipeline: wgpu::ComputePipeline,
        params_buf: wgpu::Buffer,
        observations_buf: wgpu::Buffer,
        scores_buf: wgpu::Buffer,
        actions_buf: wgpu::Buffer,
        readback_buf: wgpu::Buffer,
        input: usize,
        hidden: usize,
        /// Resident weight chunks, one storage buffer per chunk. Keeping all
        /// chunks lets a repeated 100k request skip every weight upload, while
        /// each buffer stays inside the per-dispatch bound. Cleared when the
        /// weight epoch changes (population minds were uploaded).
        weights_cache: std::cell::RefCell<Vec<WeightChunk>>,
        adapter: String,
        backend: String,
    }

    struct WeightChunk {
        agent_offset: usize,
        epoch: u64,
        agents: usize,
        buffer: wgpu::Buffer,
    }

    impl MindKernel {
        /// Create the device off-thread with a hard timeout so a wedged driver
        /// cannot hang the caller.
        pub(super) fn with_timeout(
            backends: wgpu::Backends,
            input: usize,
            hidden: usize,
            output: usize,
            batch_cap: usize,
        ) -> Result<Self, GpuMindError> {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let _ = tx.send(Self::new(backends, input, hidden, output, batch_cap));
            });
            match rx.recv_timeout(Duration::from_secs(6)) {
                Ok(result) => result,
                Err(_) => Err(GpuMindError::Init(
                    "GPU device creation timed out (driver did not respond within 6s)".into(),
                )),
            }
        }

        fn new(
            backends: wgpu::Backends,
            input: usize,
            hidden: usize,
            output: usize,
            batch_cap: usize,
        ) -> Result<Self, GpuMindError> {
            let instance = new_instance(backends);
            let adapter = instance
                .enumerate_adapters(backends)
                .into_iter()
                .max_by_key(|a| rank(&a.get_info()))
                .ok_or(GpuMindError::NoAdapter)?;
            let info = adapter.get_info();

            let (device, queue) = block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("genesis-gpu-mind"),
                    required_features: wgpu::Features::empty(),
                    // Four storage buffers are bound in one pass (weights,
                    // observations, scores, actions); the downlevel default only
                    // allows four, so ask for headroom.
                    required_limits: wgpu::Limits {
                        max_storage_buffers_per_shader_stage: 8,
                        ..wgpu::Limits::downlevel_defaults()
                    },
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            ))
            .map_err(|e| GpuMindError::Init(e.to_string()))?;

            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("mind-batch"),
                source: wgpu::ShaderSource::Wgsl(SHADER.into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("mind-batch-pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

            let observation_bytes = batch_cap.saturating_mul(input).saturating_mul(4) as u64;
            let score_bytes = batch_cap.saturating_mul(output).saturating_mul(4) as u64;
            let action_bytes = batch_cap.saturating_mul(4) as u64;

            let observations_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mind-observations"),
                size: observation_bytes.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let scores_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mind-scores"),
                size: score_bytes.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let actions_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mind-actions"),
                size: action_bytes.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mind-params"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mind-readback"),
                size: (score_bytes + action_bytes).max(4),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            Ok(Self {
                device,
                queue,
                pipeline,
                params_buf,
                observations_buf,
                scores_buf,
                actions_buf,
                readback_buf,
                input,
                hidden,
                weights_cache: std::cell::RefCell::new(Vec::new()),
                adapter: info.name,
                backend: format!("{:?}", info.backend),
            })
        }

        pub(super) fn adapter(&self) -> &str {
            &self.adapter
        }

        pub(super) fn backend(&self) -> &str {
            &self.backend
        }

        /// True when a resident buffer already holds this exact chunk, so the
        /// caller can skip building a replicated weight block.
        pub(super) fn has_weights(&self, epoch: u64, agent_offset: usize, n: usize) -> bool {
            self.weights_cache.borrow().iter().any(|chunk| {
                chunk.epoch == epoch && chunk.agent_offset == agent_offset && chunk.agents >= n
            })
        }

        /// One dispatch for `n` agents starting at `agent_offset`. `weights`
        /// covers `n * params` and `observations` covers `n * input` values, as
        /// little-endian bytes. `agent_offset` is only used to decide whether
        /// the resident weight buffer already holds this exact chunk.
        pub(super) fn run(
            &self,
            n: usize,
            agent_offset: usize,
            weights: &[u8],
            observations: &[u8],
            output: usize,
            weight_epoch: u64,
        ) -> Result<(Vec<u16>, Vec<f32>), GpuMindError> {
            if n == 0 {
                return Ok((Vec::new(), Vec::new()));
            }
            // Minds usually change far less often than sensors do: skip the
            // weight upload while the same epoch covers this exact chunk. One
            // resident buffer per chunk means a repeated 100k request re-uploads
            // no weights at all.
            {
                let mut cache = self.weights_cache.borrow_mut();
                cache.retain(|chunk| chunk.epoch == weight_epoch);
                let reuse = cache
                    .iter()
                    .any(|chunk| chunk.agent_offset == agent_offset && chunk.agents >= n);
                if !reuse {
                    let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("mind-weights-chunk"),
                        size: weights.len().max(4) as u64,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    self.queue.write_buffer(&buffer, 0, weights);
                    cache.retain(|chunk| chunk.agent_offset != agent_offset);
                    cache.push(WeightChunk {
                        agent_offset,
                        epoch: weight_epoch,
                        agents: n,
                        buffer,
                    });
                    // Bound the cache even for pathological one-agent chunks.
                    if cache.len() > 256 {
                        let last = cache.pop().expect("just pushed a chunk");
                        cache.clear();
                        cache.push(last);
                    }
                }
            }
            let cache = self.weights_cache.borrow();
            let weight_buffer = cache
                .iter()
                .find(|chunk| chunk.agent_offset == agent_offset && chunk.agents >= n)
                .map(|chunk| &chunk.buffer)
                .ok_or_else(|| {
                    GpuMindError::Execution("weight chunk missing after upload".into())
                })?;
            self.queue
                .write_buffer(&self.observations_buf, 0, observations);

            let mut params = [0u8; 16];
            params[0..4].copy_from_slice(&(n as u32).to_le_bytes());
            params[4..8].copy_from_slice(&(self.input as u32).to_le_bytes());
            params[8..12].copy_from_slice(&(self.hidden as u32).to_le_bytes());
            params[12..16].copy_from_slice(&(output as u32).to_le_bytes());
            self.queue.write_buffer(&self.params_buf, 0, &params);

            let layout = self.pipeline.get_bind_group_layout(0);
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mind-batch-bind-group"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: weight_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.observations_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.scores_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.actions_buf.as_entire_binding(),
                    },
                ],
            });

            let score_bytes = (n * output * 4) as u64;
            let action_bytes = (n * 4) as u64;
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("mind-batch-encoder"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("mind-batch-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                let groups = ((n as u32) + 63) / 64;
                pass.dispatch_workgroups(groups, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&self.scores_buf, 0, &self.readback_buf, 0, score_bytes);
            encoder.copy_buffer_to_buffer(
                &self.actions_buf,
                0,
                &self.readback_buf,
                score_bytes,
                action_bytes,
            );
            self.queue.submit(Some(encoder.finish()));

            let total = (score_bytes + action_bytes) as usize;
            let slice = self.readback_buf.slice(..(total as u64));
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = self.device.poll(wgpu::Maintain::Wait);
            rx.recv_timeout(Duration::from_secs(10))
                .map_err(|_| GpuMindError::Execution("readback timed out".into()))?
                .map_err(|e| GpuMindError::Execution(e.to_string()))?;

            let data = slice.get_mapped_range();
            let mut scores = Vec::with_capacity(n * output);
            let mut actions = Vec::with_capacity(n);
            for i in 0..n * output {
                let b = &data[i * 4..i * 4 + 4];
                scores.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            }
            for i in 0..n {
                let base = score_bytes as usize + i * 4;
                let b = &data[base..base + 4];
                actions.push(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u16);
            }
            drop(data);
            self.readback_buf.unmap();
            Ok((actions, scores))
        }
    }
}

// ---------------------------------------------------------------------------
// Tests and benchmark
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mind::{LabObservation, MindArtifact, MindRuntime, ARCH_MLP};
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use std::time::Instant;

    const SENSORS: usize = 16;
    const HIDDEN: usize = 8;
    const ACTIONS: usize = 4;

    fn template_mind(seed: u64) -> MindArtifact {
        let mut rng = StdRng::seed_from_u64(seed);
        MindArtifact::random(SENSORS, HIDDEN, ACTIONS, false, &mut rng).unwrap()
    }

    /// A population of distinct minds: same interface, different weights.
    fn population(template: &MindArtifact, n: usize, seed: u64) -> Vec<MindArtifact> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..n)
            .map(|_| {
                let mut mind = template.clone();
                for w in mind.weights.iter_mut() {
                    *w = rng.gen_range(-1.5f32..1.5);
                }
                mind.genome.copy_from_slice(&mind.weights);
                mind.validate().unwrap();
                mind
            })
            .collect()
    }

    fn observations(n: usize, seed: u64) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..n * SENSORS)
            .map(|_| rng.gen_range(-2.5f32..2.5))
            .collect()
    }

    fn sanitised(obs: &[f32], agent: usize) -> Vec<f32> {
        (0..SENSORS)
            .map(|k| {
                sanitize(
                    obs.get(agent * SENSORS + k).copied().unwrap_or(0.0),
                    INPUT_CLAMP,
                )
            })
            .collect()
    }

    /// CPU reference using the portable per-agent runtime plus the shared
    /// forward kernel for logits.
    fn cpu_reference(
        minds: &[MindArtifact],
        template: &MindArtifact,
        obs: &[f32],
        n: usize,
    ) -> (Vec<u16>, Vec<f32>) {
        let mut actions = Vec::with_capacity(n);
        let mut scores = Vec::with_capacity(n * ACTIONS);
        let mut hidden = vec![0.0f32; HIDDEN];
        for agent in 0..n {
            let sensors = sanitised(obs, agent);
            let mind = minds.get(agent).unwrap_or(template);
            let mut runtime = MindRuntime::new(mind.clone()).unwrap();
            actions.push(runtime.observe(&LabObservation::new(sensors.clone())).index);
            let mut logits = vec![0.0f32; ACTIONS];
            cpu_forward_scores(
                &mind.weights,
                SENSORS,
                HIDDEN,
                ACTIONS,
                &sensors,
                &mut hidden,
                &mut logits,
            );
            assert_eq!(actions[agent], argmax(&logits));
            scores.extend_from_slice(&logits);
        }
        (actions, scores)
    }

    #[test]
    fn gpu_mind_parity_1_100_1000_agents() {
        let template = template_mind(11);
        let minds = population(&template, 1_000, 22);
        let mut batch = GpuMindBatch::new(&template, 1_000).unwrap();
        batch.upload_minds(&minds).unwrap();

        if !batch.is_gpu() {
            eprintln!(
                "[gpu-mind] GPU unavailable ({}); parity test verifies the CPU fallback",
                batch
                    .fallback_reason()
                    .unwrap_or("no adapter / feature not compiled")
            );
        } else {
            eprintln!(
                "[gpu-mind] adapter present; batch_cap={} max_batch={}",
                batch.batch_cap(),
                batch.max_batch()
            );
        }

        for (case, &n) in [1usize, 100, 1_000].iter().enumerate() {
            let obs = observations(n, 100 + case as u64);
            let (actions, scores) = batch.infer_with_scores(&obs, n);
            assert_eq!(actions.len(), n);
            assert_eq!(scores.len(), n * ACTIONS);

            let (expect_actions, expect_scores) = cpu_reference(&minds, &template, &obs, n);
            for agent in 0..n {
                let got = actions[agent];
                let want = expect_actions[agent];
                // Scores are compared first so a near tie is explained instead
                // of showing up as a mysterious action mismatch.
                let mut worst = 0.0f32;
                for o in 0..ACTIONS {
                    let g = scores[agent * ACTIONS + o];
                    let c = expect_scores[agent * ACTIONS + o];
                    let delta = (g - c).abs();
                    worst = worst.max(delta);
                    assert!(
                        delta <= PARITY_ABS_TOLERANCE + PARITY_REL_TOLERANCE * c.abs(),
                        "agent {agent} output {o}: gpu={g} cpu={c} delta={delta}"
                    );
                }
                assert_eq!(
                    got, want,
                    "agent {agent} (n={n}) action mismatch: gpu={got} cpu={want} worst_score_delta={worst}"
                );
            }
            eprintln!(
                "[gpu-mind] n={n:>4} route={:?} actions and scores match the CPU reference",
                batch.last_route()
            );
        }
    }

    #[test]
    fn gpu_mind_is_deterministic() {
        let template = template_mind(31);
        let minds = population(&template, 257, 32);
        let obs = observations(257, 33);

        let mut batch = GpuMindBatch::new(&template, 257).unwrap();
        batch.upload_minds(&minds).unwrap();
        let first = batch.infer(&obs, 257);
        let second = batch.infer(&obs, 257);
        assert_eq!(first, second, "repeated GPU runs must be identical");

        // A fresh batch/device must reproduce the same actions.
        let mut fresh = GpuMindBatch::new(&template, 257).unwrap();
        fresh.upload_minds(&minds).unwrap();
        assert_eq!(first, fresh.infer(&obs, 257));

        // And the CPU fallback is deterministic too.
        batch.set_force_cpu(true);
        let cpu_first = batch.infer(&obs, 257);
        let cpu_second = batch.infer(&obs, 257);
        assert_eq!(cpu_first, cpu_second);
        assert_eq!(first, cpu_first, "CPU fallback must match the GPU route");
    }

    #[test]
    fn gpu_mind_bounds_and_caps() {
        let template = template_mind(41);
        assert!(matches!(
            GpuMindBatch::new(&template, 0),
            Err(GpuMindError::InvalidBatch { .. })
        ));

        let mut batch = GpuMindBatch::new(&template, 8).unwrap();
        assert_eq!(batch.max_batch(), 8);
        assert!(batch.batch_cap() >= 1 && batch.batch_cap() <= 8);
        assert_eq!(batch.input(), SENSORS);
        assert_eq!(batch.output(), ACTIONS);

        // Requests larger than max_batch clamp instead of panicking, and short
        // observation slices are zero-padded per agent.
        let actions = batch.infer(&[0.5, -0.5, 1.0], 100);
        assert_eq!(actions.len(), 8);
        assert!(actions.iter().all(|&a| (a as usize) < ACTIONS));
        assert!(batch.infer(&[], 0).is_empty());

        // Uploads are bounded by max_batch and must be whole minds.
        let nine = vec![template.clone(); 9];
        assert!(matches!(
            batch.upload_minds(&nine),
            Err(GpuMindError::InvalidBatch { .. })
        ));
        assert!(matches!(
            batch.upload_weights(&[0.25; 3]),
            Err(GpuMindError::InvalidWeights { .. })
        ));
        let params = template.weights.len();
        assert_eq!(batch.upload_weights(&vec![0.25; 8 * params]).unwrap(), 8);
        assert_eq!(batch.uploaded_minds(), 8);

        // Capacity arithmetic: small shapes keep the full request, huge shapes
        // are clamped by the weight/observation byte caps.
        assert_eq!(batch_capacity(SENSORS, HIDDEN, ACTIONS, 1_000), 1_000);
        assert_eq!(batch_capacity(SENSORS, HIDDEN, ACTIONS, 0), 0);
        let big = batch_capacity(1_024, 1_024, 1_024, MAX_BATCH_AGENTS);
        assert!(big >= 1 && big < MAX_BATCH_AGENTS, "capacity was {big}");
        assert!(big * params_len(1_024, 1_024, 1_024, false).unwrap() * 4 <= MAX_WEIGHT_BYTES);
        assert!(batch_capacity(4, 4, 4, MAX_BATCH_AGENTS + 100) <= MAX_BATCH_AGENTS);
    }

    #[test]
    fn gpu_mind_rejects_unsupported_architecture() {
        let mut rng = StdRng::seed_from_u64(51);
        let recurrent = MindArtifact::random(6, 8, 4, true, &mut rng).unwrap();
        match GpuMindBatch::new(&recurrent, 16) {
            Err(GpuMindError::UnsupportedArchitecture { found, supported }) => {
                assert_eq!(found, crate::mind::ARCH_MLP_RECURRENT);
                assert_eq!(supported, ARCH_MLP);
            }
            other => panic!("expected a clean architecture rejection, got {other:?}"),
        }

        // A malformed artifact is rejected before any device work.
        let mut broken = template_mind(52);
        broken.weights.pop();
        assert!(matches!(
            GpuMindBatch::new(&broken, 16),
            Err(GpuMindError::InvalidArtifact(_))
        ));
    }

    #[test]
    fn gpu_mind_template_weights_are_replicated() {
        // No upload: every agent must run the template's weights.
        let template = template_mind(61);
        let obs = observations(64, 62);
        let mut batch = GpuMindBatch::new(&template, 64).unwrap();
        assert_eq!(batch.uploaded_minds(), 0);
        let got = batch.infer(&obs, 64);
        let (expect, _) = cpu_reference(&[], &template, &obs, 64);
        assert_eq!(got, expect);
    }

    #[test]
    fn gpu_mind_100k_config_chunks_and_bounds() {
        assert_eq!(MAX_BATCH_AGENTS, 100_000);
        assert_eq!(chunk_count(0, 4_096), 0);
        assert_eq!(chunk_count(4_096, 0), 0);
        assert_eq!(chunk_count(1, 4_096), 1);
        assert_eq!(chunk_count(4_096, 4_096), 1);
        assert_eq!(chunk_count(4_097, 4_096), 2);
        assert_eq!(chunk_count(100_000, 4_096), 25);

        let template = template_mind(91);
        let mut batch = GpuMindBatch::new(&template, 100_000).unwrap();
        assert_eq!(batch.max_batch(), 100_000);
        let cap = batch.batch_cap();
        assert!(cap >= 1 && cap <= MAX_BATCH_AGENTS, "cap={cap}");
        // The default 16x8x4 shape needs more than 64 MiB for 100k minds, so
        // the request must be chunked, not silently truncated or rejected.
        assert!(
            cap < MAX_BATCH_AGENTS,
            "default shape should need chunking, cap={cap}"
        );
        assert_eq!(batch.chunks_for(0), 0);
        assert_eq!(batch.chunks_for(cap), 1);
        assert_eq!(batch.chunks_for(cap + 1), 2);
        assert_eq!(batch.chunks_for(100_000), 100_000usize.div_ceil(cap));
        assert_eq!(
            chunk_count(100_000, cap),
            100_000usize.div_ceil(cap),
            "chunk count must match ceil(n / cap)"
        );

        // Per-dispatch buffers stay inside the documented caps.
        let params = params_len(SENSORS, HIDDEN, ACTIONS, false).unwrap();
        assert!(cap * params * 4 <= MAX_WEIGHT_BYTES);
        assert!(cap * SENSORS * 4 <= MAX_OBSERVATION_BYTES);
        assert!(batch.upload_weights(&vec![0.0; 100_000 * params]).is_ok());

        // Larger shapes shrink the chunk instead of exceeding the buffers.
        let wide = batch_capacity(256, 256, 128, MAX_BATCH_AGENTS);
        assert!(wide >= 1 && wide < MAX_BATCH_AGENTS, "wide cap={wide}");
        assert!(wide * params_len(256, 256, 128, false).unwrap() * 4 <= MAX_WEIGHT_BYTES);
    }

    #[test]
    fn gpu_mind_100k_chunked_parity_and_determinism() {
        const N: usize = 100_000;
        let template = template_mind(101);
        let params = template.weights.len();
        let mut batch = GpuMindBatch::new(&template, N).unwrap();
        let cap = batch.batch_cap();
        assert!(cap < N, "want chunked dispatches, cap={cap}");

        // 100k distinct minds (18M floats for the default shape), generated
        // deterministically without an RNG state.
        let flat: Vec<f32> = (0..N * params)
            .map(|i| {
                let x = (i as u64)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .rotate_left(17)
                    ^ (i as u64).wrapping_mul(0xc2b2_ae35);
                ((x >> 40) as u32 % 3_001) as f32 / 1_000.0 - 1.5
            })
            .collect();
        assert_eq!(batch.upload_weights(&flat).unwrap(), N);
        let obs = observations(N, 102);

        let (actions, scores) = batch.infer_with_scores(&obs, N);
        assert_eq!(actions.len(), N);
        assert_eq!(scores.len(), N * ACTIONS);
        let route = batch.last_route();
        if route == MindRoute::Gpu {
            assert!(batch.adapter().is_some());
            assert!(batch.backend().is_some());
        } else {
            assert!(batch.fallback_reason().is_some());
        }

        // CPU parity on a sample, including both sides of every chunk boundary.
        let mut hidden = vec![0.0f32; HIDDEN];
        let mut logits = vec![0.0f32; ACTIONS];
        let mut sample = vec![0usize, 1, cap.saturating_sub(1), cap, cap + 1, N - 1];
        for i in 0..N {
            if i % 9_973 == 0 {
                sample.push(i);
            }
        }
        sample.retain(|i| *i < N);
        sample.sort_unstable();
        sample.dedup();
        for &agent in &sample {
            let sensors = sanitised(&obs, agent);
            let weights = &flat[agent * params..(agent + 1) * params];
            cpu_forward_scores(
                weights,
                SENSORS,
                HIDDEN,
                ACTIONS,
                &sensors,
                &mut hidden,
                &mut logits,
            );
            for o in 0..ACTIONS {
                let g = scores[agent * ACTIONS + o];
                let c = logits[o];
                let delta = (g - c).abs();
                assert!(
                    delta <= PARITY_ABS_TOLERANCE + PARITY_REL_TOLERANCE * c.abs(),
                    "agent {agent} output {o}: gpu={g} cpu={c} delta={delta} route={route:?}"
                );
            }
            assert_eq!(
                actions[agent],
                argmax(&logits),
                "agent {agent} action mismatch (route={route:?})"
            );
        }

        // Re-running the same request is bit-identical (chunk order, buffers
        // and weight cache are all deterministic).
        let (again, again_scores) = batch.infer_with_scores(&obs, N);
        assert_eq!(actions, again);
        assert_eq!(
            scores.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            again_scores.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // Forced CPU fallback covers the same 100k request and agrees on the
        // sample instead of truncating at batch_cap.
        batch.set_force_cpu(true);
        let cpu = batch.infer(&obs, N);
        assert_eq!(cpu.len(), N);
        for &agent in &sample {
            assert_eq!(cpu[agent], actions[agent], "CPU fallback agent {agent}");
        }

        // Template-only minds are replicated per chunk without allocating an
        // n-sized weight block.
        let mut template_batch = GpuMindBatch::new(&template, N).unwrap();
        let template_actions = template_batch.infer(&obs, N);
        assert_eq!(template_actions.len(), N);
        for &agent in &sample {
            let sensors = sanitised(&obs, agent);
            cpu_forward_scores(
                &template.weights,
                SENSORS,
                HIDDEN,
                ACTIONS,
                &sensors,
                &mut hidden,
                &mut logits,
            );
            assert_eq!(
                template_actions[agent],
                argmax(&logits),
                "template agent {agent}"
            );
        }
    }

    #[cfg(not(feature = "gpu"))]
    #[test]
    fn gpu_mind_cpu_fallback_without_feature() {
        let template = template_mind(71);
        let obs = observations(120, 72);
        let mut batch = GpuMindBatch::new(&template, 128).unwrap();
        assert!(!batch.is_gpu());
        assert!(batch.fallback_reason().unwrap_or_default().contains("gpu"));
        let got = batch.infer(&obs, 120);
        let (expect, _) = cpu_reference(&[], &template, &obs, 120);
        assert_eq!(got, expect);
        assert_eq!(batch.last_route(), MindRoute::Cpu);
    }

    #[test]
    #[ignore = "benchmark; run with --ignored --nocapture"]
    fn gpu_mind_bench_1k_10k_100k() {
        let template = template_mind(81);
        let mut batch = GpuMindBatch::new(&template, 100_000).unwrap();
        eprintln!(
            "[gpu-mind-bench] adapter={:?} backend={:?} gpu_available={} reason={:?} \
             batch_cap={} max_batch={}",
            batch.adapter(),
            batch.backend(),
            batch.is_gpu(),
            batch.fallback_reason(),
            batch.batch_cap(),
            batch.max_batch()
        );

        let mut hidden = vec![0.0f32; HIDDEN];
        let mut logits = vec![0.0f32; ACTIONS];
        let mut sensors = vec![0.0f32; SENSORS];

        for (case, &n) in [1_000usize, 10_000, 100_000].iter().enumerate() {
            let obs = observations(n, 900 + case as u64);

            // CPU reference: flat forward, same math the fallback uses.
            let mut cpu_actions = Vec::with_capacity(n);
            let cpu_ms = {
                let start = Instant::now();
                for agent in 0..n {
                    let base = agent * SENSORS;
                    for (k, slot) in sensors.iter_mut().enumerate() {
                        *slot = sanitize(obs.get(base + k).copied().unwrap_or(0.0), INPUT_CLAMP);
                    }
                    cpu_forward_scores(
                        &template.weights,
                        SENSORS,
                        HIDDEN,
                        ACTIONS,
                        &sensors,
                        &mut hidden,
                        &mut logits,
                    );
                    cpu_actions.push(argmax(&logits));
                }
                start.elapsed().as_secs_f64() * 1000.0
            };

            let _ = batch.infer(&obs, n); // warm-up / buffer fill
            let start = Instant::now();
            let got = batch.infer(&obs, n);
            let gpu_ms = start.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(got.len(), n);
            let route = batch.last_route();
            // Sample parity, including chunk boundaries.
            let cap = batch.batch_cap();
            let mut sample = vec![0usize, cap.saturating_sub(1), cap, n - 1];
            sample.extend((0..n).step_by(9_973));
            sample.sort_unstable();
            sample.dedup();
            for &agent in &sample {
                if agent < n {
                    assert_eq!(
                        got[agent], cpu_actions[agent],
                        "agent {agent} action mismatch on {route:?}"
                    );
                }
            }

            eprintln!(
                "[gpu-mind-bench] agents={n:>6} sensors={SENSORS} hidden={HIDDEN} outputs={ACTIONS} \
                 chunks={} cpu={cpu_ms:.3}ms {route:?}={gpu_ms:.3}ms speedup={:.2}x",
                batch.chunks_for(n),
                cpu_ms / gpu_ms.max(1e-9)
            );
        }
    }
}
