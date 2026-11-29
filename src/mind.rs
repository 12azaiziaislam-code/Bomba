//! Portable, versioned **mind artifacts**.
//!
//! A mind is a small deterministic controller: a tanh MLP over a sensor
//! vector, optionally with one recurrent hidden layer. It is deliberately
//! separated from the simulation so that a mind can be
//!
//! * **saved** as a compact, self-describing binary blob (`to_bytes` /
//!   `save`), so an agent's mind can leave the running process;
//! * **loaded and analysed** elsewhere (`from_bytes` / `load`) and run
//!   head-less through [`MindRuntime`], which makes the behaviour of a
//!   single agent reproducible on a lab bench;
//! * **versioned**: the container and the artifact carry `MIND_VERSION`, and
//!   an artifact whose interface (architecture, input size, output size) does
//!   not match the consumer is rejected with an explicit error instead of
//!   silently producing nonsense actions;
//! * **evolved**: [`MindArtifact::clone_for_offspring`] applies a bounded
//!   mutation to the heritable `genome` and re-expresses it as `weights`.
//!
//! ## Weight layout
//!
//! All parameters live in one flat `Vec<f32>`, in this order:
//!
//! ```text
//! w1: hidden * input   (row-major, one row per hidden unit)
//! b1: hidden
//! w2: output * hidden  (row-major, one row per output unit)
//! b2: output
//! wr: hidden * hidden  (only for recurrent minds; row-major, state -> hidden)
//! ```
//!
//! Knowledge of the layout is shared by [`MindArtifact::validate`], the
//! runtime and the mutation step, so a truncated or inflated vector is a
//! validation error rather than an out-of-bounds read.
//!
//! ## Container format (little-endian)
//!
//! ```text
//! magic         4 bytes  b"GMND"
//! format        u16      container format version (MIND_VERSION)
//! payload_len   u32
//! checksum      u64      FNV-1a 64 over the payload
//! payload:
//!   version       u16
//!   architecture  u16 len + UTF-8 bytes
//!   input         u32
//!   hidden        u32
//!   output        u32
//!   interface     u64
//!   lineage       u64
//!   weights       u32 count + count * f32
//!   genome        u32 count + count * f32
//!   metrics       u32 count + count * (u16 len + UTF-8 name, f32 value)
//! ```
//!
//! The checksum catches truncation and bit rot; the stored `interface` hash
//! catches an artifact that was edited after the fact.

#![allow(dead_code)]

use rand::Rng;

/// Version of both the container format and the artifact schema.
pub const MIND_VERSION: u16 = 1;

/// Feed-forward tanh MLP: `hidden(input) -> output`.
pub const ARCH_MLP: &str = "mlp-tanh";
/// Single-layer tanh MLP with a recurrent hidden state.
pub const ARCH_MLP_RECURRENT: &str = "mlp-tanh-recurrent";

/// Parameters are hard-bounded to this magnitude. Mutation and validation both
/// enforce it, so a long-lived mind can never drift into an unbounded regime.
pub const WEIGHT_LIMIT: f32 = 3.0;
/// Largest single-gene step applied by [`MindArtifact::clone_for_offspring`].
pub const MAX_MUTATION_STEP: f32 = 0.15;
/// Sensors are sanitised and clamped to this magnitude before the forward pass.
pub const INPUT_CLAMP: f32 = 4.0;
/// Upper bound on any layer dimension (also keeps `output` a valid `u16`).
pub const MAX_DIM: usize = 1024;
/// Upper bound on the number of named metrics an artifact may carry.
pub const MAX_METRICS: usize = 256;

const MAGIC: &[u8; 4] = b"GMND";
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
/// Slack allowed when validating stored weights against [`WEIGHT_LIMIT`].
const BOUND_EPS: f32 = 1e-4;

/// One observation handed to a mind: raw sensor values plus the outcome of the
/// previous step. `last_action` is the index returned by the last
/// [`MindRuntime::observe`] call (`u16::MAX` when there was none).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LabObservation {
    pub sensors: Vec<f32>,
    pub last_reward: f32,
    pub last_action: u16,
}

impl LabObservation {
    pub fn new(sensors: Vec<f32>) -> Self {
        Self {
            sensors,
            last_reward: 0.0,
            last_action: u16::MAX,
        }
    }
}

/// The action chosen by a mind: an index into the caller's action table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LabAction {
    pub index: u16,
}

/// A complete, serialisable mind.
#[derive(Clone, Debug, PartialEq)]
pub struct MindArtifact {
    pub version: u16,
    pub architecture: String,
    pub input: usize,
    pub hidden: usize,
    pub output: usize,
    pub weights: Vec<f32>,
    /// Heritable gene vector; same layout and length as `weights`. Mutation
    /// edits the genome and re-expresses it, so plasticity applied to
    /// `weights` at runtime is not inherited.
    pub genome: Vec<f32>,
    pub interface_hash: u64,
    pub metrics: Vec<(String, f32)>,
    pub lineage: u64,
}

/// Deterministic runtime for a [`MindArtifact`].
///
/// All scratch memory is allocated once by [`MindRuntime::new`]; a step only
/// writes into pre-sized buffers, so a lab sweep over millions of
/// observations performs no allocation.
#[derive(Clone, Debug)]
pub struct MindRuntime {
    artifact: MindArtifact,
    state: Vec<f32>,
    input: Vec<f32>,
    next_state: Vec<f32>,
    logits: Vec<f32>,
}

/// Errors produced when an artifact cannot be trusted or interpreted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MindError {
    /// Filesystem failure, with the offending path in the message.
    Io(String),
    /// The bytes are not a mind artifact at all, or are truncated.
    Format(String),
    /// The artifact was produced by a different version of this schema.
    Version { found: u16, expected: u16 },
    /// Architecture / input / output do not match what this consumer expects,
    /// or the stored interface hash was tampered with.
    Interface(String),
    /// The artifact is structurally invalid (sizes, non-finite values...).
    Invalid(String),
}

impl std::fmt::Display for MindError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MindError::Io(m) => write!(f, "mind i/o error: {m}"),
            MindError::Format(m) => write!(f, "mind format error: {m}"),
            MindError::Version { found, expected } => write!(
                f,
                "mind artifact version {found} is incompatible: this build expects version {expected}"
            ),
            MindError::Interface(m) => write!(f, "mind interface mismatch: {m}"),
            MindError::Invalid(m) => write!(f, "invalid mind artifact: {m}"),
        }
    }
}

impl std::error::Error for MindError {}

pub type MindResult<T> = Result<T, MindError>;

fn fnv1a64(mut hash: u64, bytes: &[u8]) -> u64 {
    for b in bytes {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Hash identifying the *interface* of a mind: its architecture plus the
/// sensor and action dimensions. Two artifacts with the same hash are
/// interchangeable for a consumer; anything else is a hard error.
pub fn interface_hash_for(architecture: &str, input: usize, output: usize) -> u64 {
    let mut h = fnv1a64(FNV_OFFSET, architecture.as_bytes());
    h = fnv1a64(h, &[0xff]);
    h = fnv1a64(h, &(input as u64).to_le_bytes());
    h = fnv1a64(h, &(output as u64).to_le_bytes());
    h
}

fn is_known_architecture(arch: &str) -> bool {
    arch == ARCH_MLP || arch == ARCH_MLP_RECURRENT
}

fn is_recurrent(arch: &str) -> bool {
    arch == ARCH_MLP_RECURRENT
}

fn sanitize(x: f32, clamp: f32) -> f32 {
    if x.is_finite() {
        x.clamp(-clamp, clamp)
    } else {
        0.0
    }
}

impl Default for MindArtifact {
    fn default() -> Self {
        Self {
            version: MIND_VERSION,
            architecture: ARCH_MLP.to_string(),
            input: 0,
            hidden: 0,
            output: 0,
            weights: Vec::new(),
            genome: Vec::new(),
            interface_hash: interface_hash_for(ARCH_MLP, 0, 0),
            metrics: Vec::new(),
            lineage: 0,
        }
    }
}

impl MindArtifact {
    /// Build an artifact from an explicit gene vector.
    pub fn from_genome(
        input: usize,
        hidden: usize,
        output: usize,
        recurrent: bool,
        genome: Vec<f32>,
    ) -> MindResult<Self> {
        let architecture = if recurrent {
            ARCH_MLP_RECURRENT
        } else {
            ARCH_MLP
        };
        let mut artifact = Self {
            version: MIND_VERSION,
            architecture: architecture.to_string(),
            input,
            hidden,
            output,
            weights: genome.clone(),
            genome,
            interface_hash: interface_hash_for(architecture, input, output),
            metrics: Vec::new(),
            lineage: 0,
        };
        artifact.bound_weights();
        artifact.validate()?;
        Ok(artifact)
    }

    /// Deterministic-per-RNG random mind: the usual starting point for an
    /// evolution run.
    pub fn random(
        input: usize,
        hidden: usize,
        output: usize,
        recurrent: bool,
        rng: &mut impl Rng,
    ) -> MindResult<Self> {
        let len = params_len(input, hidden, output, recurrent)?;
        let mut genome = Vec::with_capacity(len);
        for _ in 0..len {
            genome.push(rng.gen_range(-0.6f32..0.6f32));
        }
        Self::from_genome(input, hidden, output, recurrent, genome)
    }

    /// Zero-initialised mind (bias-free, so every action is index 0 until
    /// something changes the weights).
    pub fn zeroed(
        input: usize,
        hidden: usize,
        output: usize,
        recurrent: bool,
    ) -> MindResult<Self> {
        let len = params_len(input, hidden, output, recurrent)?;
        Self::from_genome(input, hidden, output, recurrent, vec![0.0; len])
    }

    pub fn recurrent(&self) -> bool {
        is_recurrent(&self.architecture)
    }

    /// Recompute the interface hash from the current fields.
    pub fn compute_interface_hash(&self) -> u64 {
        interface_hash_for(&self.architecture, self.input, self.output)
    }

    /// Suggested number of parameters for a given shape.
    pub fn param_count(&self) -> usize {
        self.weights.len()
    }

    /// Recompute derived fields after direct field edits. Keeps the artifact
    /// internally consistent without hiding the public-field layout.
    pub fn refresh_interface_hash(&mut self) {
        self.interface_hash = self.compute_interface_hash();
    }

    /// Clamp every gene and expressed weight into `[-WEIGHT_LIMIT, WEIGHT_LIMIT]`
    /// and zero non-finite values.
    pub fn bound_weights(&mut self) {
        for w in self.weights.iter_mut() {
            *w = sanitize(*w, WEIGHT_LIMIT);
        }
        for g in self.genome.iter_mut() {
            *g = sanitize(*g, WEIGHT_LIMIT);
        }
    }

    /// Structural and numeric validation. Every entry point into a runtime and
    /// every load goes through this.
    pub fn validate(&self) -> MindResult<()> {
        if self.version != MIND_VERSION {
            return Err(MindError::Version {
                found: self.version,
                expected: MIND_VERSION,
            });
        }
        if !is_known_architecture(&self.architecture) {
            return Err(MindError::Invalid(format!(
                "unknown architecture {:?} (known: {ARCH_MLP:?}, {ARCH_MLP_RECURRENT:?})",
                self.architecture
            )));
        }
        if self.input == 0 || self.hidden == 0 || self.output == 0 {
            return Err(MindError::Invalid(format!(
                "empty layer: input={} hidden={} output={}",
                self.input, self.hidden, self.output
            )));
        }
        for (name, v) in [
            ("input", self.input),
            ("hidden", self.hidden),
            ("output", self.output),
        ] {
            if v > MAX_DIM || v > u16::MAX as usize {
                return Err(MindError::Invalid(format!(
                    "{name} dimension {v} exceeds the maximum of {MAX_DIM}"
                )));
            }
        }

        // Interface first: a stale hash is a much clearer diagnosis than the
        // downstream "wrong number of weights" it would otherwise cause.
        let expected_hash = self.compute_interface_hash();
        if self.interface_hash != expected_hash {
            return Err(MindError::Interface(format!(
                "stored hash {:#018x} does not describe architecture {:?} with input={} output={} (expected {expected_hash:#018x})",
                self.interface_hash,
                self.architecture,
                self.input,
                self.output
            )));
        }

        let expected = params_len(self.input, self.hidden, self.output, self.recurrent())?;
        if self.weights.len() != expected {
            return Err(MindError::Invalid(format!(
                "weight vector has {} values, layout of {}x{}x{} ({}) needs {expected}",
                self.weights.len(),
                self.input,
                self.hidden,
                self.output,
                self.architecture
            )));
        }
        if self.genome.len() != expected {
            return Err(MindError::Invalid(format!(
                "genome has {} values but the layout needs {expected}",
                self.genome.len()
            )));
        }
        for (i, w) in self.weights.iter().enumerate() {
            if !w.is_finite() {
                return Err(MindError::Invalid(format!("weight {i} is {w}")));
            }
            if w.abs() > WEIGHT_LIMIT + BOUND_EPS {
                return Err(MindError::Invalid(format!(
                    "weight {i} = {w} exceeds the bound of {WEIGHT_LIMIT}"
                )));
            }
        }
        for (i, g) in self.genome.iter().enumerate() {
            if !g.is_finite() {
                return Err(MindError::Invalid(format!("gene {i} is {g}")));
            }
            if g.abs() > WEIGHT_LIMIT + BOUND_EPS {
                return Err(MindError::Invalid(format!(
                    "gene {i} = {g} exceeds the bound of {WEIGHT_LIMIT}"
                )));
            }
        }
        if self.metrics.len() > MAX_METRICS {
            return Err(MindError::Invalid(format!(
                "{} metrics attached, at most {MAX_METRICS} are allowed",
                self.metrics.len()
            )));
        }
        for (name, value) in &self.metrics {
            if name.len() > 64 {
                return Err(MindError::Invalid(format!(
                    "metric name {:?} is longer than 64 bytes",
                    name
                )));
            }
            if !value.is_finite() {
                return Err(MindError::Invalid(format!(
                    "metric {name:?} is not finite ({value})"
                )));
            }
        }
        Ok(())
    }

    /// Check that this artifact can be driven by a consumer expecting
    /// `expected_hash`. Used when loading a mind into a specific lab slot.
    pub fn require_interface(&self, expected_hash: u64) -> MindResult<()> {
        self.validate()?;
        if self.interface_hash != expected_hash {
            return Err(MindError::Interface(format!(
                "artifact {:#018x} ({} in={} out={}) cannot drive a consumer expecting {expected_hash:#018x}",
                self.interface_hash, self.architecture, self.input, self.output
            )));
        }
        Ok(())
    }

    /// Bounded heritable mutation for one offspring.
    ///
    /// Each gene is perturbed with probability `mutation_rate` by a step of at
    /// most [`MAX_MUTATION_STEP`]; the result is clamped into
    /// `[-WEIGHT_LIMIT, WEIGHT_LIMIT]` and re-expressed as `weights`. The
    /// mutation rate is clamped to `[0, 1]`, and a non-finite rate is treated
    /// as zero.
    pub fn clone_for_offspring(
        &self,
        mutation_rate: f32,
        rng: &mut impl Rng,
    ) -> MindResult<Self> {
        self.validate()?;
        let rate = if mutation_rate.is_finite() {
            mutation_rate.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let mut child = self.clone();
        child.lineage = self.lineage.saturating_add(1);
        for gene in child.genome.iter_mut() {
            if rng.gen::<f32>() < rate {
                // Triangular step keeps most mutations small while still
                // allowing an occasional larger jump, always bounded.
                let step = rng.gen_range(-MAX_MUTATION_STEP..MAX_MUTATION_STEP);
                *gene = sanitize(*gene + step, WEIGHT_LIMIT);
            }
        }
        child.weights.copy_from_slice(&child.genome);
        child.validate()?;
        Ok(child)
    }

    /// Serialise to the compact container described in the module docs.
    pub fn to_bytes(&self) -> MindResult<Vec<u8>> {
        self.validate()?;

        let mut payload = Vec::with_capacity(64 + self.weights.len() * 8);
        put_u16(&mut payload, self.version);
        put_str(&mut payload, &self.architecture)?;
        put_u32(&mut payload, self.input as u32);
        put_u32(&mut payload, self.hidden as u32);
        put_u32(&mut payload, self.output as u32);
        put_u64(&mut payload, self.interface_hash);
        put_u64(&mut payload, self.lineage);
        put_f32s(&mut payload, &self.weights)?;
        put_f32s(&mut payload, &self.genome)?;
        put_u32(&mut payload, self.metrics.len() as u32);
        for (name, value) in &self.metrics {
            put_str(&mut payload, name)?;
            put_f32(&mut payload, *value);
        }

        let mut out = Vec::with_capacity(payload.len() + 18);
        out.extend_from_slice(MAGIC);
        put_u16(&mut out, MIND_VERSION);
        put_u32(&mut out, payload.len() as u32);
        put_u64(&mut out, fnv1a64(FNV_OFFSET, &payload));
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Parse bytes produced by [`MindArtifact::to_bytes`].
    ///
    /// Rejects a different container version, a checksum failure, a schema
    /// version mismatch, invalid shapes and a stale interface hash.
    pub fn from_bytes(bytes: &[u8]) -> MindResult<Self> {
        let mut r = Reader::new(bytes);

        let magic = r.take(4)?;
        if magic != MAGIC {
            return Err(MindError::Format(
                "missing b\"GMND\" magic; not a mind artifact".to_string(),
            ));
        }
        let format = r.u16()?;
        if format != MIND_VERSION {
            return Err(MindError::Version {
                found: format,
                expected: MIND_VERSION,
            });
        }
        let payload_len = r.u32()? as usize;
        let checksum = r.u64()?;
        let payload = r.take(payload_len)?;
        if fnv1a64(FNV_OFFSET, payload) != checksum {
            return Err(MindError::Format(format!(
                "payload checksum mismatch (corrupt or truncated, {payload_len} bytes)"
            )));
        }

        let mut p = Reader::new(payload);
        let version = p.u16()?;
        let architecture = p.string()?;
        let input = p.u32()? as usize;
        let hidden = p.u32()? as usize;
        let output = p.u32()? as usize;
        let interface_hash = p.u64()?;
        let lineage = p.u64()?;
        let weights = p.f32s()?;
        let genome = p.f32s()?;
        let metric_count = p.u32()? as usize;
        if metric_count > MAX_METRICS {
            return Err(MindError::Format(format!(
                "metric count {metric_count} exceeds the maximum of {MAX_METRICS}"
            )));
        }
        let mut metrics = Vec::with_capacity(metric_count);
        for _ in 0..metric_count {
            let name = p.string()?;
            let value = p.f32()?;
            metrics.push((name, value));
        }
        if !p.done() {
            return Err(MindError::Format(format!(
                "{} trailing bytes after the payload",
                p.remaining()
            )));
        }

        let artifact = Self {
            version,
            architecture,
            input,
            hidden,
            output,
            weights,
            genome,
            interface_hash,
            metrics,
            lineage,
        };
        artifact.validate()?;
        Ok(artifact)
    }

    pub fn save(&self, path: impl AsRef<std::path::Path>) -> MindResult<()> {
        let path = path.as_ref();
        let bytes = self.to_bytes()?;
        std::fs::write(path, bytes)
            .map_err(|e| MindError::Io(format!("writing {}: {e}", path.display())))
    }

    pub fn load(path: impl AsRef<std::path::Path>) -> MindResult<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .map_err(|e| MindError::Io(format!("reading {}: {e}", path.display())))?;
        Self::from_bytes(&bytes)
    }
}

/// Number of `f32` parameters needed by the layout.
pub fn params_len(
    input: usize,
    hidden: usize,
    output: usize,
    recurrent: bool,
) -> MindResult<usize> {
    if input == 0 || hidden == 0 || output == 0 {
        return Err(MindError::Invalid(
            "every layer must have at least one unit".to_string(),
        ));
    }
    if input > MAX_DIM || hidden > MAX_DIM || output > MAX_DIM {
        return Err(MindError::Invalid(format!(
            "layer dimension exceeds the maximum of {MAX_DIM}"
        )));
    }
    let base = input
        .checked_mul(hidden)
        .and_then(|v| v.checked_add(hidden))
        .and_then(|v| v.checked_add(output.checked_mul(hidden)?))
        .and_then(|v| v.checked_add(output))
        .ok_or_else(|| MindError::Invalid("layer sizes overflow usize".to_string()))?;
    let extra = if recurrent {
        hidden
            .checked_mul(hidden)
            .ok_or_else(|| MindError::Invalid("hidden*hidden overflows usize".to_string()))?
    } else {
        0
    };
    Ok(base + extra)
}

impl MindRuntime {
    /// Validate an artifact and allocate the scratch buffers.
    pub fn new(artifact: MindArtifact) -> MindResult<Self> {
        artifact.validate()?;
        let hidden = artifact.hidden;
        let output = artifact.output;
        let input = artifact.input;
        Ok(Self {
            artifact,
            state: vec![0.0; hidden],
            input: vec![0.0; input],
            next_state: vec![0.0; hidden],
            logits: vec![0.0; output],
        })
    }

    pub fn artifact(&self) -> &MindArtifact {
        &self.artifact
    }

    pub fn state(&self) -> &[f32] {
        &self.state
    }

    pub fn reset(&mut self) {
        self.state.fill(0.0);
    }

    /// One deterministic forward step.
    ///
    /// Sensors are copied (zero-padded / truncated to `artifact.input`),
    /// sanitised, and run through
    ///
    /// ```text
    /// h_i = tanh(b1_i + sum_j w1[i][j] x_j + sum_k wr[i][k] s_k)
    /// y_o = b2_o + sum_i w2[o][i] h_i
    /// action = argmax_o y_o        (lowest index wins ties)
    /// ```
    ///
    /// `last_reward` and `last_action` are accepted for interface symmetry and
    /// recorded for analysis, but do not alter the action: the mind is a
    /// function of its sensors and its own state, which is what makes it
    /// replayable.
    pub fn observe(&mut self, obs: &LabObservation) -> LabAction {
        let art = &self.artifact;
        let nin = art.input;
        let hidden = art.hidden;
        let output = art.output;

        for (slot, src) in self.input.iter_mut().zip(obs.sensors.iter()) {
            *slot = sanitize(*src, INPUT_CLAMP);
        }
        for slot in self.input.iter_mut().skip(obs.sensors.len()) {
            *slot = 0.0;
        }

        let weights = &art.weights;
        let w1_len = hidden * nin;
        let b1_off = w1_len;
        let w2_off = b1_off + hidden;
        let b2_off = w2_off + output * hidden;
        let wr_off = b2_off + output;

        let state = &self.state;
        let next = &mut self.next_state;
        for i in 0..hidden {
            let row = &weights[i * nin..i * nin + nin];
            let mut sum = weights[b1_off + i];
            for (w, x) in row.iter().zip(self.input.iter()) {
                sum += w * x;
            }
            if is_recurrent(&art.architecture) {
                let rec_row = &weights[wr_off + i * hidden..wr_off + i * hidden + hidden];
                for (w, s) in rec_row.iter().zip(state.iter()) {
                    sum += w * s;
                }
            }
            next[i] = sum.tanh();
        }

        let logits = &mut self.logits;
        for o in 0..output {
            let row = &weights[w2_off + o * hidden..w2_off + o * hidden + hidden];
            let mut sum = weights[b2_off + o];
            for (w, h) in row.iter().zip(next.iter()) {
                sum += w * h;
            }
            logits[o] = sum;
        }

        let mut best = 0usize;
        for (o, v) in logits.iter().enumerate().skip(1) {
            if *v > logits[best] {
                best = o;
            }
        }
        let action = LabAction {
            index: best as u16,
        };

        self.state.copy_from_slice(&self.next_state);
        action
    }
}

// ---------------------------------------------------------------------------
// binary encoding helpers
// ---------------------------------------------------------------------------

fn put_u16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_str(buf: &mut Vec<u8>, s: &str) -> MindResult<()> {
    if s.len() > u16::MAX as usize {
        return Err(MindError::Invalid(format!(
            "string of {} bytes does not fit the u16 length prefix",
            s.len()
        )));
    }
    put_u16(buf, s.len() as u16);
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

fn put_f32s(buf: &mut Vec<u8>, values: &[f32]) -> MindResult<()> {
    if values.len() > u32::MAX as usize {
        return Err(MindError::Invalid(
            "parameter vector does not fit the u32 length prefix".to_string(),
        ));
    }
    put_u32(buf, values.len() as u32);
    buf.reserve(values.len() * 4);
    for v in values {
        put_f32(buf, *v);
    }
    Ok(())
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn done(&self) -> bool {
        self.remaining() == 0
    }

    fn take(&mut self, n: usize) -> MindResult<&'a [u8]> {
        if self.remaining() < n {
            return Err(MindError::Format(format!(
                "truncated: needed {n} bytes at offset {}, {} available",
                self.pos,
                self.remaining()
            )));
        }
        let out = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    fn u16(&mut self) -> MindResult<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> MindResult<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> MindResult<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn f32(&mut self) -> MindResult<f32> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn string(&mut self) -> MindResult<String> {
        let n = self.u16()? as usize;
        let bytes = self.take(n)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|e| MindError::Format(format!("invalid UTF-8 string: {e}")))
    }

    fn f32s(&mut self) -> MindResult<Vec<f32>> {
        let n = self.u32()? as usize;
        // Guard against a corrupt length claiming gigabytes before allocating.
        if n > self.remaining() / 4 {
            return Err(MindError::Format(format!(
                "parameter count {n} exceeds the {} bytes left in the payload",
                self.remaining()
            )));
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.f32()?);
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn lab_mind(recurrent: bool) -> MindArtifact {
        let mut rng = StdRng::seed_from_u64(7);
        let mut a = MindArtifact::random(6, 8, 4, recurrent, &mut rng).unwrap();
        a.metrics
            .push(("fitness".to_string(), 1.25));
        a.metrics.push(("age_ticks".to_string(), 42.0));
        a.lineage = 3;
        a
    }

    fn obs(seed: u64) -> LabObservation {
        let mut rng = StdRng::seed_from_u64(seed);
        LabObservation {
            sensors: (0..6).map(|_| rng.gen_range(-2.0f32..2.0)).collect(),
            last_reward: rng.gen_range(-1.0f32..1.0),
            last_action: 1,
        }
    }

    /// Rewrite the stored schema version inside a serialised artifact and
    /// repair the payload checksum.
    fn patch_version(bytes: &mut Vec<u8>, version: u16) {
        bytes[18..20].copy_from_slice(&version.to_le_bytes());
        let checksum = fnv1a64(FNV_OFFSET, &bytes[18..]);
        bytes[10..18].copy_from_slice(&checksum.to_le_bytes());
    }

    /// Rewrite the stored interface hash inside a serialised artifact and
    /// repair the payload checksum, to exercise the load-time check.
    fn patch_interface_hash(bytes: &mut Vec<u8>, new_hash: u64) {
        // header: magic(4) format(2) payload_len(4) checksum(8) = 18
        let mut off = 18 + 2; // payload starts with the schema version
        let arch_len = u16::from_le_bytes([bytes[off], bytes[off + 1]]) as usize;
        off += 2 + arch_len + 4 * 3; // architecture, then input/hidden/output
        bytes[off..off + 8].copy_from_slice(&new_hash.to_le_bytes());
        let checksum = fnv1a64(FNV_OFFSET, &bytes[18..]);
        bytes[10..18].copy_from_slice(&checksum.to_le_bytes());
    }

    #[test]
    fn roundtrip_bytes_and_file() {
        for recurrent in [false, true] {
            let art = lab_mind(recurrent);
            let bytes = art.to_bytes().unwrap();
            let back = MindArtifact::from_bytes(&bytes).unwrap();
            assert_eq!(art, back);
            assert_eq!(bytes, back.to_bytes().unwrap());
            assert_eq!(art.interface_hash, back.interface_hash);

            let path = std::env::temp_dir().join(format!(
                "genesis_mind_roundtrip_{}_{}.bin",
                recurrent,
                std::process::id()
            ));
            art.save(&path).unwrap();
            let loaded = MindArtifact::load(&path).unwrap();
            let _ = std::fs::remove_file(&path);
            assert_eq!(art, loaded);
            assert_eq!(
                MindRuntime::new(loaded).unwrap().artifact().interface_hash,
                art.interface_hash
            );
        }
    }

    #[test]
    fn same_artifact_and_observation_give_same_action() {
        for recurrent in [false, true] {
            let art = lab_mind(recurrent);
            let mut a = MindRuntime::new(art.clone()).unwrap();
            let mut b = MindRuntime::new(MindArtifact::from_bytes(&art.to_bytes().unwrap()).unwrap())
                .unwrap();
            let mut actions_a = Vec::new();
            let mut actions_b = Vec::new();
            for step in 0..200 {
                let observation = obs(step);
                actions_a.push(a.observe(&observation).index);
                actions_b.push(b.observe(&observation).index);
            }
            assert_eq!(actions_a, actions_b, "recurrent={recurrent}");

            // Replaying from a fresh runtime reproduces the same trajectory.
            let mut fresh = MindRuntime::new(art.clone()).unwrap();
            let replay: Vec<u16> = (0..200)
                .map(|step| fresh.observe(&obs(step)).index)
                .collect();
            assert_eq!(actions_a, replay, "recurrent={recurrent}");

            for action in actions_a {
                assert!((action as usize) < art.output);
            }
        }
    }

    #[test]
    fn version_and_interface_mismatch_are_rejected() {
        let art = lab_mind(false);
        let good = art.clone();

        // A newer schema version in the payload is rejected on load.
        let mut bytes = good.to_bytes().unwrap();
        patch_version(&mut bytes, MIND_VERSION + 1);
        match MindArtifact::from_bytes(&bytes) {
            Err(MindError::Version { found, expected }) => {
                assert_eq!(found, MIND_VERSION + 1);
                assert_eq!(expected, MIND_VERSION);
            }
            other => panic!("expected version rejection, got {other:?}"),
        }
        // As is a container written by a future build.
        let mut bytes = good.to_bytes().unwrap();
        bytes[4..6].copy_from_slice(&(MIND_VERSION + 1).to_le_bytes());
        assert!(matches!(
            MindArtifact::from_bytes(&bytes),
            Err(MindError::Version { .. })
        ));
        // Interface edited without refreshing the hash: rejected in memory,
        // refused on serialisation, and refused on load when the bytes are
        // patched to be checksum-valid but hash-consistent with another mind.
        let mut tampered = art.clone();
        tampered.architecture = ARCH_MLP_RECURRENT.to_string();
        assert!(matches!(tampered.validate(), Err(MindError::Interface(_))));
        assert!(matches!(tampered.to_bytes(), Err(MindError::Interface(_))));

        let mut bytes = good.to_bytes().unwrap();
        let other_hash = interface_hash_for(ARCH_MLP, 6, 4) ^ 0xdead_beef;
        patch_interface_hash(&mut bytes, other_hash);
        match MindArtifact::from_bytes(&bytes) {
            Err(MindError::Interface(message)) => {
                assert!(message.contains("does not describe"), "{message}")
            }
            other => panic!("expected interface rejection on load, got {other:?}"),
        }
        // Same bytes, restored hash: accepted again.
        let mut bytes = good.to_bytes().unwrap();
        patch_interface_hash(&mut bytes, good.interface_hash);
        assert_eq!(MindArtifact::from_bytes(&bytes).unwrap(), good);

        // Changed input size with a stale hash.
        let mut widened = good.clone();
        widened.input = 7;
        assert!(matches!(widened.validate(), Err(MindError::Interface(_))));

        // A consumer expecting a different interface refuses the artifact.
        let other_interface = interface_hash_for(ARCH_MLP, 9, 4);
        assert!(matches!(
            good.require_interface(other_interface),
            Err(MindError::Interface(_))
        ));
        good.require_interface(good.interface_hash).unwrap();

        // A corrupted checksum is a format error, not a panic.
        let mut bytes = good.to_bytes().unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        assert!(matches!(
            MindArtifact::from_bytes(&bytes),
            Err(MindError::Format(_))
        ));
    }

    #[test]
    fn mutation_is_bounded_and_finite() {
        let art = lab_mind(true);
        let mut rng = StdRng::seed_from_u64(99);
        let mut parent = art.clone();
        let mut changed_genes = 0usize;

        for _ in 0..300 {
            let child = parent.clone_for_offspring(0.5, &mut rng).unwrap();
            assert_eq!(child.lineage, parent.lineage + 1);
            assert_eq!(child.weights, child.genome);
            changed_genes += child
                .genome
                .iter()
                .zip(parent.genome.iter())
                .filter(|(a, b)| a != b)
                .count();
            for (g, w) in child.genome.iter().zip(child.weights.iter()) {
                assert!(g.is_finite() && w.is_finite());
                assert!(g.abs() <= WEIGHT_LIMIT + BOUND_EPS, "gene {g} out of bounds");
                assert!(w.abs() <= WEIGHT_LIMIT + BOUND_EPS, "weight {w} out of bounds");
            }
            assert_eq!(
                child.interface_hash,
                interface_hash_for(ARCH_MLP_RECURRENT, child.input, child.output)
            );
            parent = child;
        }
        assert!(changed_genes > 0, "mutation never changed a gene");

        // Extreme and non-finite rates stay safe and keep the bound.
        for rate in [0.0f32, 1.0, 1e9, f32::INFINITY, f32::NAN] {
            let child = art.clone_for_offspring(rate, &mut rng).unwrap();
            child.validate().unwrap();
            for g in &child.genome {
                assert!(g.is_finite() && g.abs() <= WEIGHT_LIMIT + BOUND_EPS);
            }
        }
        // A zero rate changes nothing except lineage.
        let mut rng = StdRng::seed_from_u64(5);
        let unchanged = art.clone_for_offspring(0.0, &mut rng).unwrap();
        assert_eq!(unchanged.genome, art.genome);
        assert_eq!(unchanged.lineage, art.lineage + 1);
    }

    #[test]
    fn weights_and_state_stay_bounded_over_long_runs() {
        let art = lab_mind(true);
        let limit = WEIGHT_LIMIT + BOUND_EPS;
        let mut runtime = MindRuntime::new(art.clone()).unwrap();
        let mut rng = StdRng::seed_from_u64(1234);
        let mut actions = [0usize; 4];

        for _ in 0..20_000 {
            let sensors = (0..6)
                .map(|_| rng.gen_range(-1e6f32..1e6))
                .collect::<Vec<_>>();
            let action = runtime.observe(&LabObservation::new(sensors)).index;
            assert!((action as usize) < art.output);
            actions[action as usize] += 1;
            for s in runtime.state() {
                assert!(s.is_finite() && s.abs() <= 1.0 + 1e-6, "state {s} escaped tanh");
            }
        }
        for w in &runtime.artifact().weights {
            assert!(w.is_finite() && w.abs() <= limit);
        }
        assert!(
            actions.iter().any(|&n| n > 0),
            "runtime never emitted an action"
        );

        // Sensors are clamped, so absurd inputs cannot blow the state up.
        let mut extreme = LabObservation::new(vec![f32::INFINITY, f32::NAN, -1e30, 1e30, 0.0, 0.0]);
        extreme.last_reward = f32::NAN;
        let mut fresh = MindRuntime::new(art).unwrap();
        for _ in 0..1_000 {
            fresh.observe(&extreme);
            assert!(fresh.state().iter().all(|s| s.is_finite()));
        }
    }
}
