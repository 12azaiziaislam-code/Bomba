//! Live citizen mind portability.
//!
//! [`crate::mind_transfer`] moves *lab* minds between lab worlds. This module
//! does the same for the mind of a **living citizen**: the full
//! [`NeuralBrain`] phenotype (either the 256-neuron recurrent genome or the
//! evolved NEAT topology + plastic state), plus provenance and an interface
//! hash, is written to a self-checking file and can be imported into another
//! citizen or another world.
//!
//! # File format
//!
//! ```text
//! magic         4 bytes  b"GLVM"
//! version       u16      LIVE_VERSION
//! architecture  u8       0 = NEAT, 1 = recurrent RNN
//! interface     u64      live_interface_hash()
//! payload_len   u32
//! payload:
//!   provenance  being id / lineage / generation / bounded name / traits
//!   brain state activation, eligibility, exploration RNG, world model, ...
//!   architecture-specific genome / topology / learned weights
//! checksum      u64      FNV-1a over every byte before it
//! ```
//!
//! The interface hash covers the live sensor/action width (32 inputs, 16
//! outputs) and the live architecture family. A lab artifact (`8` sensors,
//! `5` actions) or a file for a different interface is rejected with
//! [`MindError::Interface`] before any brain state is installed.
//!
//! # Evaluation
//!
//! [`evaluate_live_brain`] drops a bounded clonal cohort of the imported mind
//! into a real [`LabWorld`] and records survival, mean final energy and eat
//! accuracy. [`evaluate_live_suite`] runs the same-world, new-seed and variant
//! scenarios and reuses [`mind_transfer`]'s [`TransferReport`] and
//! [`ScoreGap`], so the live transfer gap is directly comparable to the lab
//! one. Every loop is bounded by [`MAX_LIVE_AGENTS`], [`MAX_LIVE_TICKS`] and
//! [`MAX_LIVE_AGENT_TICKS`].

#![allow(dead_code)]

use crate::lab_core::{
    BASE_METABOLISM, EAT_EFFICIENCY, ENERGY_CAP, INITIAL_AGE_SPREAD, MAX_AGE_MIN, MAX_AGE_SPREAD,
    MOVE_COST, REGROW_DT, START_ENERGY,
};
use crate::lab_gpu::LabRoute;
use crate::lab_world::LabWorld;
use crate::mind::{interface_hash_for, MindError, MindResult};
use crate::mind_transfer::{
    EvalConfig, ScenarioKind, ScenarioResult, SuiteConfig, TransferReport, HAZARD_DAMAGE,
    MAX_HAZARD_SCALE, NEW_SEED_SALT,
};
use crate::sim::brain::{
    BrainState, ConnectionGene, NeuralBrain, NodeGene, NodeKind, MAX_STATE_CONNECTIONS,
    MAX_STATE_NODES, NUM_INPUTS, NUM_OUTPUTS,
};
use crate::sim::curiosity::{ForwardModelState, ACT, CTX, OBS};
use crate::sim::rnn_brain::{RnnExport, GENOME_LEN, NEURONS};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::f32::consts::TAU;
use std::path::Path;

/// Live sensor width, matching [`crate::sim::brain::NUM_INPUTS`].
pub const LIVE_INPUTS: usize = NUM_INPUTS;
/// Live action width, matching [`crate::sim::brain::NUM_OUTPUTS`].
pub const LIVE_OUTPUTS: usize = NUM_OUTPUTS;
/// Interface family stored in the hash (architecture-independent on purpose:
/// a citizen can replace a NEAT mind with an RNN mind because both consume the
/// same sensors and emit the same actions).
pub const LIVE_INTERFACE_ARCH: &str = "genesis-live-brain";
/// Container version for live mind files.
pub const LIVE_VERSION: u16 = 1;
/// Longest accepted provenance name.
pub const MAX_NAME_BYTES: usize = 64;
/// Upper bound on the serialised payload.
pub const MAX_PAYLOAD_BYTES: usize = 512 * 1024;
/// Number of body traits carried as provenance metadata.
pub const LIVE_TRAIT_COUNT: usize = 7;
/// Maximum clonal cohort for live evaluation.
pub const MAX_LIVE_AGENTS: usize = 128;
/// Hard horizon cap for one live scenario.
pub const MAX_LIVE_TICKS: u32 = 1_024;
/// Aggregate agent-tick budget for one live scenario.
pub const MAX_LIVE_AGENT_TICKS: u64 = 300_000;
/// Fixed sensing radius used by the isolated live evaluation (cells).
pub const LIVE_SENSE_RADIUS: f32 = 6.0;
/// Fixed body speed used by the isolated live evaluation (cells per unit).
pub const LIVE_SPEED: f32 = 1.0;

const MAGIC: [u8; 4] = *b"GLVM";
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const PLACEMENT_STRIDE: u64 = 0x9e37_79b9_7f4a_7c15;

/// Architecture tag stored in the file.
pub const ARCH_NEAT: u8 = 0;
/// Architecture tag stored in the file.
pub const ARCH_RNN: u8 = 1;

/// Interface hash every live citizen mind must carry.
pub fn live_interface_hash() -> u64 {
    interface_hash_for(LIVE_INTERFACE_ARCH, LIVE_INPUTS, LIVE_OUTPUTS)
}

// ---------------------------------------------------------------------------
// Provenance
// ---------------------------------------------------------------------------

/// Who and what a live mind came from. Metadata only; never evaluated.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveProvenance {
    pub being_id: u64,
    pub lineage_id: u32,
    pub generation: u32,
    /// Bounded citizen name (at most [`MAX_NAME_BYTES`] UTF-8 bytes).
    pub name: String,
    /// Body traits at export time:
    /// `[speed_gene, sensor_range, immunity, longevity, mutation_rate, energy, age_days]`.
    pub traits: [f32; LIVE_TRAIT_COUNT],
}

impl LiveProvenance {
    pub fn new(being_id: u64, lineage_id: u32, generation: u32, name: impl Into<String>) -> Self {
        Self {
            being_id,
            lineage_id,
            generation,
            name: bounded_name(&name.into()),
            traits: [0.0; LIVE_TRAIT_COUNT],
        }
    }

    fn sanitized(mut self) -> Self {
        self.name = bounded_name(&self.name);
        for value in &mut self.traits {
            if !value.is_finite() {
                *value = 0.0;
            } else {
                *value = value.clamp(-1.0e6, 1.0e6);
            }
        }
        self
    }
}

/// Truncate a name to [`MAX_NAME_BYTES`] without splitting a UTF-8 scalar.
pub fn bounded_name(name: &str) -> String {
    if name.len() <= MAX_NAME_BYTES {
        return name.to_string();
    }
    let mut end = MAX_NAME_BYTES;
    while end > 0 && !name.is_char_boundary(end) {
        end -= 1;
    }
    name[..end].to_string()
}

// ---------------------------------------------------------------------------
// Live mind envelope
// ---------------------------------------------------------------------------

/// A living citizen's full brain plus provenance, serialisable to a file.
#[derive(Clone, Debug)]
pub struct LiveMind {
    pub brain: NeuralBrain,
    pub provenance: LiveProvenance,
}

impl LiveMind {
    /// Wrap a brain after validating that its state can be reconstructed.
    pub fn new(brain: NeuralBrain, mut provenance: LiveProvenance) -> MindResult<Self> {
        provenance = provenance.sanitized();
        let state = brain.state();
        validate_state(&state)?;
        Ok(Self { brain, provenance })
    }

    /// Architecture tag of the carried brain.
    pub fn arch(&self) -> u8 {
        if self.brain.is_recurrent() {
            ARCH_RNN
        } else {
            ARCH_NEAT
        }
    }

    /// Human-readable architecture description for the inspector.
    pub fn arch_label(&self) -> &'static str {
        if self.brain.is_recurrent() {
            "RNN 256"
        } else {
            "NEAT"
        }
    }

    /// Serialise the envelope.
    pub fn to_bytes(&self) -> MindResult<Vec<u8>> {
        let state = self.brain.state();
        validate_state(&state)?;
        let payload = encode_payload(&state, &self.provenance)?;
        if payload.len() > MAX_PAYLOAD_BYTES {
            return Err(MindError::Invalid(format!(
                "live mind payload is {} bytes; at most {MAX_PAYLOAD_BYTES} are allowed",
                payload.len()
            )));
        }
        let mut out = Vec::with_capacity(4 + 2 + 1 + 8 + 4 + payload.len() + 8);
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&LIVE_VERSION.to_le_bytes());
        out.push(self.arch());
        out.extend_from_slice(&live_interface_hash().to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        let checksum = fnv1a64(FNV_OFFSET, &out);
        out.extend_from_slice(&checksum.to_le_bytes());
        Ok(out)
    }

    /// Parse and validate an envelope. `expected_interface` must equal
    /// [`live_interface_hash`] (or another hash the consumer deliberately
    /// implements); anything else is rejected before the brain is built.
    pub fn from_bytes(bytes: &[u8], expected_interface: u64) -> MindResult<Self> {
        const HEADER: usize = 4 + 2 + 1 + 8 + 4;
        if bytes.len() < HEADER + 8 {
            return Err(MindError::Format(
                "live mind envelope is truncated".to_string(),
            ));
        }
        if bytes[0..4] != MAGIC {
            return Err(MindError::Format(
                "missing b\"GLVM\" magic; not a live mind".to_string(),
            ));
        }
        let payload = &bytes[..bytes.len() - 8];
        let stored = u64::from_le_bytes(bytes[bytes.len() - 8..].try_into().unwrap());
        if fnv1a64(FNV_OFFSET, payload) != stored {
            return Err(MindError::Format(
                "live mind checksum mismatch (corrupt or truncated)".to_string(),
            ));
        }
        let mut r = Reader::new(bytes);
        r.skip(4)?;
        let version = r.u16()?;
        if version != LIVE_VERSION {
            return Err(MindError::Version {
                found: version,
                expected: LIVE_VERSION,
            });
        }
        let arch = r.u8()?;
        if arch != ARCH_NEAT && arch != ARCH_RNN {
            return Err(MindError::Format(format!(
                "unknown live brain architecture tag {arch}"
            )));
        }
        let interface = r.u64()?;
        if interface != expected_interface {
            return Err(MindError::Interface(format!(
                "file implements interface {interface:#018x}, consumer expects {expected_interface:#018x}"
            )));
        }
        let payload_len = r.u32()? as usize;
        if payload_len != bytes.len() - HEADER - 8 {
            return Err(MindError::Format(format!(
                "payload length {payload_len} does not match {} available bytes",
                bytes.len() - HEADER - 8
            )));
        }
        if payload_len > MAX_PAYLOAD_BYTES {
            return Err(MindError::Format(format!(
                "live mind payload is {payload_len} bytes; at most {MAX_PAYLOAD_BYTES} are allowed"
            )));
        }
        let (state, provenance) = decode_payload(&mut r, payload_len)?;
        if (arch == ARCH_RNN) != state.recurrent.is_some() {
            return Err(MindError::Format(
                "architecture tag does not match the embedded brain".to_string(),
            ));
        }
        validate_state(&state)?;
        let brain = NeuralBrain::from_state(state)
            .map_err(|e| MindError::Invalid(format!("brain state rejected: {e}")))?;
        Ok(Self {
            brain,
            provenance: provenance.sanitized(),
        })
    }

    /// Write the envelope to `path`.
    pub fn save(&self, path: impl AsRef<Path>) -> MindResult<()> {
        let path = path.as_ref();
        let bytes = self.to_bytes()?;
        std::fs::write(path, bytes)
            .map_err(|e| MindError::Io(format!("writing {}: {e}", path.display())))
    }

    /// Read and validate an envelope from `path`.
    pub fn load(path: impl AsRef<Path>, expected_interface: u64) -> MindResult<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .map_err(|e| MindError::Io(format!("reading {}: {e}", path.display())))?;
        Self::from_bytes(&bytes, expected_interface)
    }
}

/// Export a live brain to `path`, returning the preserved interface hash.
pub fn export_live_mind(
    brain: &NeuralBrain,
    provenance: &LiveProvenance,
    path: impl AsRef<Path>,
) -> MindResult<u64> {
    let mind = LiveMind::new(brain.clone(), provenance.clone())?;
    mind.save(path)?;
    Ok(live_interface_hash())
}

/// Import a live brain for a consumer expecting `expected_interface`.
pub fn import_live_mind(path: impl AsRef<Path>, expected_interface: u64) -> MindResult<LiveMind> {
    LiveMind::load(path, expected_interface)
}

// ---------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------

fn encode_payload(state: &BrainState, provenance: &LiveProvenance) -> MindResult<Vec<u8>> {
    let mut out = Vec::with_capacity(16 * 1024);
    put_u64(&mut out, provenance.being_id);
    put_u32(&mut out, provenance.lineage_id);
    put_u32(&mut out, provenance.generation);
    let name = bounded_name(&provenance.name);
    put_u16(&mut out, name.len() as u16);
    out.extend_from_slice(name.as_bytes());
    for value in provenance.traits {
        put_f32(&mut out, value);
    }

    put_u64(&mut out, state.rng_state);
    put_f32(&mut out, state.plasticity);
    put_u32(&mut out, state.lifetime_updates);
    put_f32(&mut out, state.trace_decay);
    put_f32(&mut out, state.expected_reward);
    put_f32(&mut out, state.prediction_error);
    put_f32(&mut out, state.dopamine);
    put_f32(&mut out, state.habituation);
    put_f32(&mut out, state.exploration);
    put_f32(&mut out, state.novelty);
    put_f32(&mut out, state.competence);
    put_f32(&mut out, state.pending_intrinsic);

    for row in &state.world_model.w {
        for value in row {
            put_f32(&mut out, *value);
        }
    }
    for value in state.world_model.prev_ctx {
        put_f32(&mut out, value);
    }
    out.push(u8::from(state.world_model.has_prev));
    put_f32(&mut out, state.world_model.err_fast);
    put_f32(&mut out, state.world_model.err_slow);
    put_u32(&mut out, state.world_model.updates);

    if let Some(rnn) = &state.recurrent {
        put_u16(&mut out, rnn.genes.len() as u16);
        for gene in &rnn.genes {
            put_u32(&mut out, *gene);
        }
        put_u16(&mut out, rnn.weights.len() as u16);
        for weight in &rnn.weights {
            put_f32(&mut out, *weight);
        }
        put_u16(&mut out, rnn.neurons.len() as u16);
        for neuron in &rnn.neurons {
            put_f32(&mut out, *neuron);
        }
        put_f32(&mut out, rnn.plasticity);
        put_f32(&mut out, rnn.hidden_decay);
        put_f32(&mut out, rnn.trace_decay);
        put_u32(&mut out, rnn.lifetime_updates);
        put_u64(&mut out, rnn.rng_state);
    } else {
        put_u16(&mut out, state.nodes.len() as u16);
        for node in &state.nodes {
            out.push(node_kind_tag(node.kind));
            put_f32(&mut out, node.layer);
            put_f32(&mut out, node.bias);
        }
        put_u16(&mut out, state.connections.len() as u16);
        for connection in &state.connections {
            put_u16(&mut out, connection.from);
            put_u16(&mut out, connection.to);
            put_f32(&mut out, connection.weight);
            out.push(u8::from(connection.enabled));
        }
        put_vec_f32(&mut out, &state.act);
        put_vec_f32(&mut out, &state.prev_act);
        put_vec_f32(&mut out, &state.eligibility);
    }
    Ok(out)
}

fn decode_payload(
    r: &mut Reader<'_>,
    payload_len: usize,
) -> MindResult<(BrainState, LiveProvenance)> {
    let being_id = r.u64()?;
    let lineage_id = r.u32()?;
    let generation = r.u32()?;
    let name_len = r.u16()? as usize;
    if name_len > MAX_NAME_BYTES {
        return Err(MindError::Format(format!(
            "provenance name is {name_len} bytes; at most {MAX_NAME_BYTES} are allowed"
        )));
    }
    let name = std::str::from_utf8(r.slice(name_len)?)
        .map_err(|e| MindError::Format(format!("provenance name is not UTF-8: {e}")))?
        .to_string();
    let mut traits = [0.0f32; LIVE_TRAIT_COUNT];
    for slot in &mut traits {
        *slot = r.f32()?;
    }
    let provenance = LiveProvenance {
        being_id,
        lineage_id,
        generation,
        name,
        traits,
    };

    let rng_state = r.u64()?;
    let plasticity = r.f32()?;
    let lifetime_updates = r.u32()?;
    let trace_decay = r.f32()?;
    let expected_reward = r.f32()?;
    let prediction_error = r.f32()?;
    let dopamine = r.f32()?;
    let habituation = r.f32()?;
    let exploration = r.f32()?;
    let novelty = r.f32()?;
    let competence = r.f32()?;
    let pending_intrinsic = r.f32()?;

    let mut w = [[0.0f32; CTX]; OBS];
    for row in &mut w {
        for value in row {
            *value = r.f32()?;
        }
    }
    let mut prev_ctx = [0.0f32; CTX];
    for value in &mut prev_ctx {
        *value = r.f32()?;
    }
    let has_prev = match r.u8()? {
        0 => false,
        1 => true,
        other => {
            return Err(MindError::Format(format!(
                "world model has_prev flag is {other}, expected 0 or 1"
            )))
        }
    };
    let world_model = ForwardModelState {
        w,
        prev_ctx,
        has_prev,
        err_fast: r.f32()?,
        err_slow: r.f32()?,
        updates: r.u32()?,
    };

    let needs_rnn = r.arch == ARCH_RNN;
    let recurrent = if needs_rnn {
        let gene_n = r.u16()? as usize;
        if gene_n != GENOME_LEN {
            return Err(MindError::Format(format!(
                "recurrent genome has {gene_n} genes, expected {GENOME_LEN}"
            )));
        }
        let genes = r.u32_vec(gene_n)?;
        let weight_n = r.u16()? as usize;
        if weight_n != GENOME_LEN {
            return Err(MindError::Format(format!(
                "recurrent weights have {weight_n} entries, expected {GENOME_LEN}"
            )));
        }
        let weights = r.f32_vec(weight_n)?;
        let neuron_n = r.u16()? as usize;
        if neuron_n != NEURONS {
            return Err(MindError::Format(format!(
                "recurrent state has {neuron_n} neurons, expected {NEURONS}"
            )));
        }
        let neurons = r.f32_vec(neuron_n)?;
        Some(RnnExport {
            genes,
            weights,
            neurons,
            plasticity: r.f32()?,
            hidden_decay: r.f32()?,
            trace_decay: r.f32()?,
            lifetime_updates: r.u32()?,
            rng_state: r.u64()?,
        })
    } else {
        None
    };

    let (nodes, connections, act, prev_act, eligibility) = if recurrent.is_some() {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
    } else {
        let node_n = r.u16()? as usize;
        if node_n > MAX_STATE_NODES {
            return Err(MindError::Format(format!(
                "brain has {node_n} nodes; at most {MAX_STATE_NODES} are allowed"
            )));
        }
        let mut nodes = Vec::with_capacity(node_n);
        for _ in 0..node_n {
            nodes.push(NodeGene {
                kind: node_kind_from_tag(r.u8()?)?,
                layer: r.f32()?,
                bias: r.f32()?,
            });
        }
        let conn_n = r.u16()? as usize;
        if conn_n > MAX_STATE_CONNECTIONS {
            return Err(MindError::Format(format!(
                "brain has {conn_n} connections; at most {MAX_STATE_CONNECTIONS} are allowed"
            )));
        }
        let mut connections = Vec::with_capacity(conn_n);
        for _ in 0..conn_n {
            let from = r.u16()?;
            let to = r.u16()?;
            let weight = r.f32()?;
            let enabled = match r.u8()? {
                0 => false,
                1 => true,
                other => {
                    return Err(MindError::Format(format!(
                        "connection enabled flag is {other}, expected 0 or 1"
                    )))
                }
            };
            if from as usize >= node_n || to as usize >= node_n {
                return Err(MindError::Format(format!(
                    "connection {from} -> {to} points outside {node_n} nodes"
                )));
            }
            connections.push(ConnectionGene {
                from,
                to,
                weight,
                enabled,
            });
        }
        let act = r.f32_vec_bounded(node_n)?;
        let prev_act = r.f32_vec_bounded(node_n)?;
        let eligibility = r.f32_vec_bounded(conn_n)?;
        (nodes, connections, act, prev_act, eligibility)
    };

    // Reader indexes absolute bytes; the payload starts after the 19-byte
    // header (magic + version + arch + interface + payload_len = 19).
    let expected_end = 4 + 2 + 1 + 8 + 4 + payload_len;
    if r.at != expected_end {
        return Err(MindError::Format(
            "live mind payload length does not match its contents".to_string(),
        ));
    }

    Ok((
        BrainState {
            recurrent,
            nodes,
            connections,
            act,
            prev_act,
            eligibility,
            plasticity,
            lifetime_updates,
            trace_decay,
            expected_reward,
            prediction_error,
            dopamine,
            habituation,
            exploration,
            novelty,
            competence,
            pending_intrinsic,
            rng_state,
            world_model,
        },
        provenance,
    ))
}

fn validate_state(state: &BrainState) -> MindResult<()> {
    if state.nodes.len() > MAX_STATE_NODES {
        return Err(MindError::Invalid(format!(
            "brain has {} nodes; at most {MAX_STATE_NODES} are allowed",
            state.nodes.len()
        )));
    }
    if state.connections.len() > MAX_STATE_CONNECTIONS {
        return Err(MindError::Invalid(format!(
            "brain has {} connections; at most {MAX_STATE_CONNECTIONS} are allowed",
            state.connections.len()
        )));
    }
    if let Some(rnn) = &state.recurrent {
        if rnn.genes.len() != GENOME_LEN
            || rnn.weights.len() != GENOME_LEN
            || rnn.neurons.len() != NEURONS
        {
            return Err(MindError::Invalid(format!(
                "recurrent brain has {}/{}/{} genes, weights and neurons; expected {GENOME_LEN}/{GENOME_LEN}/{NEURONS}",
                rnn.genes.len(),
                rnn.weights.len(),
                rnn.neurons.len()
            )));
        }
    } else {
        if state.nodes.len() < NUM_INPUTS + NUM_OUTPUTS {
            return Err(MindError::Invalid(format!(
                "NEAT brain has {} nodes; at least {} are required",
                state.nodes.len(),
                NUM_INPUTS + NUM_OUTPUTS
            )));
        }
        for connection in &state.connections {
            if connection.from as usize >= state.nodes.len()
                || connection.to as usize >= state.nodes.len()
            {
                return Err(MindError::Invalid(format!(
                    "connection {} -> {} points outside {} nodes",
                    connection.from,
                    connection.to,
                    state.nodes.len()
                )));
            }
        }
    }
    Ok(())
}

fn node_kind_tag(kind: NodeKind) -> u8 {
    match kind {
        NodeKind::Input => 0,
        NodeKind::Hidden => 1,
        NodeKind::Output => 2,
    }
}

fn node_kind_from_tag(tag: u8) -> MindResult<NodeKind> {
    match tag {
        0 => Ok(NodeKind::Input),
        1 => Ok(NodeKind::Hidden),
        2 => Ok(NodeKind::Output),
        other => Err(MindError::Format(format!(
            "unknown brain node kind tag {other}"
        ))),
    }
}

fn put_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_f32(out: &mut Vec<u8>, value: f32) {
    let value = if value.is_finite() { value } else { 0.0 };
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_vec_f32(out: &mut Vec<u8>, values: &[f32]) {
    put_u16(out, values.len().min(u16::MAX as usize) as u16);
    for value in values.iter().take(u16::MAX as usize) {
        put_f32(out, *value);
    }
}

fn fnv1a64(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
    arch: u8,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        // Re-read the architecture tag once; the header has already been
        // checksum-verified by the caller.
        let arch = bytes.get(4 + 2).copied().unwrap_or(255);
        Self { bytes, at: 0, arch }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.at)
    }

    fn skip(&mut self, count: usize) -> MindResult<()> {
        self.slice(count).map(|_| ())
    }

    fn slice(&mut self, count: usize) -> MindResult<&'a [u8]> {
        let end = self
            .at
            .checked_add(count)
            .ok_or_else(|| MindError::Format("live mind offset overflow".to_string()))?;
        if end > self.bytes.len() {
            return Err(MindError::Format(
                "live mind payload is truncated".to_string(),
            ));
        }
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }

    fn u8(&mut self) -> MindResult<u8> {
        Ok(self.slice(1)?[0])
    }

    fn u16(&mut self) -> MindResult<u16> {
        Ok(u16::from_le_bytes(self.slice(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> MindResult<u32> {
        Ok(u32::from_le_bytes(self.slice(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> MindResult<u64> {
        Ok(u64::from_le_bytes(self.slice(8)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> MindResult<f32> {
        Ok(f32::from_le_bytes(self.slice(4)?.try_into().unwrap()))
    }

    fn u32_vec(&mut self, count: usize) -> MindResult<Vec<u32>> {
        let mut out = Vec::with_capacity(count.min(MAX_STATE_CONNECTIONS));
        for _ in 0..count {
            out.push(self.u32()?);
        }
        Ok(out)
    }

    fn f32_vec(&mut self, count: usize) -> MindResult<Vec<f32>> {
        let mut out = Vec::with_capacity(count.min(MAX_STATE_CONNECTIONS));
        for _ in 0..count {
            out.push(self.f32()?);
        }
        Ok(out)
    }

    fn f32_vec_bounded(&mut self, limit: usize) -> MindResult<Vec<f32>> {
        let count = self.u16()? as usize;
        if count > limit {
            return Err(MindError::Format(format!(
                "activation array has {count} entries; at most {limit} are allowed"
            )));
        }
        self.f32_vec(count)
    }
}

// ---------------------------------------------------------------------------
// Cross-world evaluation
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct LiveAgent {
    x: i32,
    y: i32,
    heading: f32,
    energy: f32,
    age: u32,
    max_age: u32,
    lifetime: u32,
    brain: NeuralBrain,
}

fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn spawn_live_agents(
    brain: &NeuralBrain,
    seed: u64,
    n: usize,
    width: usize,
    height: usize,
) -> Vec<LiveAgent> {
    let w = width.max(1) as u64;
    let h = height.max(1) as u64;
    let mut agents = Vec::with_capacity(n);
    for index in 0..n {
        let key = mix64(
            seed ^ (index as u64)
                .wrapping_mul(PLACEMENT_STRIDE)
                .wrapping_add(0x51ed_2701),
        );
        let x = (key % w) as i32;
        let y = ((key >> 32) % h) as i32;
        let heading = ((key >> 16) & 0xffff) as f32 / 65_535.0 * TAU;
        let age = (mix64(key ^ 0xa5a5_5a5a) % u64::from(INITIAL_AGE_SPREAD)) as u32;
        let max_age = MAX_AGE_MIN + (mix64(key ^ 0x5a5a_a5a5) % u64::from(MAX_AGE_SPREAD)) as u32;
        agents.push(LiveAgent {
            x,
            y,
            heading,
            energy: START_ENERGY,
            age,
            max_age,
            lifetime: 0,
            brain: brain.clone(),
        });
    }
    agents
}

/// Run one live brain in one world and return the measured scenario.
///
/// The world and placement are the same [`LabWorld`] used by
/// [`crate::mind_transfer`], so survival/energy/accuracy are measured on real
/// food, water and hazard. The body profile is fixed (one cell per thrust,
/// [`LIVE_SENSE_RADIUS`]) so the reported score isolates the transferred mind.
pub fn evaluate_live_brain(
    brain: &NeuralBrain,
    config: &EvalConfig,
    kind: ScenarioKind,
) -> ScenarioResult {
    let mut config = config.clone().bounded();
    config.agents = config.agents.clamp(1, MAX_LIVE_AGENTS);
    config.ticks = config.ticks.clamp(1, MAX_LIVE_TICKS);
    let budget_ticks = (MAX_LIVE_AGENT_TICKS / config.agents.max(1) as u64).max(1);
    config.ticks = config
        .ticks
        .min(budget_ticks.min(u32::MAX as u64) as u32)
        .max(1);

    let mut world = LabWorld::new(
        config.seed,
        config.world_w,
        config.world_h,
        config.food_density,
    );
    let mut agents = spawn_live_agents(
        brain,
        config.seed,
        config.agents,
        config.world_w,
        config.world_h,
    );
    let initial = agents.len();
    let mut total_steps = 0u64;
    let mut eat_attempts = 0u64;
    let mut successful_eats = 0u64;
    let mut food_eaten = 0.0f32;

    for _ in 0..config.ticks {
        world.tick(REGROW_DT);
        if agents.is_empty() {
            break;
        }
        for agent in &mut agents {
            let sense = world.sense(agent.x, agent.y, agent.heading, LIVE_SENSE_RADIUS);
            let mut inputs = [0.0f32; LIVE_INPUTS];
            inputs[0] = 1.0;
            inputs[1] = (agent.energy / ENERGY_CAP).clamp(0.0, 1.0);
            inputs[2] = (agent.age as f32 / agent.max_age.max(1) as f32).clamp(0.0, 1.0);
            inputs[3] = sense[0];
            inputs[4] = sense[1];
            inputs[5] = sense[2];
            inputs[12] = sense[7];
            inputs[17] = (sense[6] * config.hazard_scale).clamp(0.0, 1.0);
            inputs[LIVE_INPUTS - 1] = (1.0 - sense[0]).clamp(0.0, 1.0);

            let out = agent.brain.forward(&inputs);
            agent.brain.observe_world(&inputs, &out);
            let intrinsic = agent.brain.take_intrinsic();

            let turn = out[0].clamp(-1.0, 1.0);
            let thrust = out[1].clamp(-1.0, 1.0);
            let eat = out[2].clamp(-1.0, 1.0);
            agent.heading = (agent.heading + turn * 0.7).rem_euclid(TAU);
            let mut energy = agent.energy - BASE_METABOLISM;
            if thrust > 0.1 {
                energy -= MOVE_COST * thrust;
                let (nx, ny) = world.step_agent_move(
                    agent.x,
                    agent.y,
                    agent.heading,
                    LIVE_SPEED * (0.5 + thrust * 1.5),
                );
                agent.x = nx;
                agent.y = ny;
            }

            let mut extrinsic = 0.0f32;
            if eat > 0.25 {
                eat_attempts = eat_attempts.saturating_add(1);
                let eaten = world.eat(agent.x, agent.y);
                if eaten > 0.0 {
                    successful_eats = successful_eats.saturating_add(1);
                    food_eaten = (food_eaten + eaten).max(0.0);
                    energy += eaten * EAT_EFFICIENCY;
                    extrinsic += 0.4;
                } else {
                    extrinsic -= 0.02;
                }
            }
            let hazard = world.hazard_at(agent.x, agent.y) * config.hazard_scale;
            if hazard > 0.0 {
                energy -= hazard * HAZARD_DAMAGE;
                extrinsic -= 0.10 * hazard.min(1.0);
            }
            agent.energy = if energy.is_finite() {
                energy.clamp(0.0, ENERGY_CAP)
            } else {
                0.0
            };
            agent.brain.apply_reward(extrinsic + intrinsic * 0.5);
            agent.age = agent.age.saturating_add(1);
            agent.lifetime = agent.lifetime.saturating_add(1);
        }

        agents.retain(|agent| {
            let alive = agent.energy.is_finite() && agent.energy > 0.0 && agent.age < agent.max_age;
            if !alive {
                total_steps = total_steps.saturating_add(u64::from(agent.lifetime));
            }
            alive
        });
    }

    let survivors = agents.len();
    let mut final_energy = 0.0f64;
    for agent in &agents {
        final_energy += f64::from(agent.energy.max(0.0));
        total_steps = total_steps.saturating_add(u64::from(agent.lifetime));
    }
    let inv = 1.0 / initial.max(1) as f32;
    let survival = (survivors as f32 * inv).clamp(0.0, 1.0);
    let mean_steps = (total_steps as f32 * inv).clamp(0.0, config.ticks as f32);
    let mean_energy = ((final_energy as f32) * inv / ENERGY_CAP).clamp(0.0, 1.0);
    let accuracy = if eat_attempts > 0 {
        (successful_eats as f32 / eat_attempts as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };

    ScenarioResult {
        kind,
        seed: config.seed,
        agents: config.agents,
        ticks: config.ticks,
        world_w: config.world_w,
        world_h: config.world_h,
        food_density: config.food_density,
        hazard_scale: config.hazard_scale,
        survivors,
        survival,
        mean_steps,
        mean_energy,
        accuracy,
        eat_attempts,
        successful_eats,
        food_eaten: if food_eaten.is_finite() {
            food_eaten.max(0.0)
        } else {
            0.0
        },
        route: LabRoute::Cpu,
        gpu_available: false,
    }
}

/// Run the baseline, new-seed and variant scenarios over one live brain.
pub fn evaluate_live_suite(brain: &NeuralBrain, config: &SuiteConfig) -> TransferReport {
    let eval = config.eval.clone().bounded();
    let baseline = evaluate_live_brain(brain, &eval, ScenarioKind::Baseline);

    let salt = if config.new_seed_salt == 0 {
        NEW_SEED_SALT
    } else {
        config.new_seed_salt
    };
    let mut new_seed_cfg = eval.clone();
    new_seed_cfg.seed = eval.seed.wrapping_add(salt);
    let new_seed = evaluate_live_brain(brain, &new_seed_cfg, ScenarioKind::NewSeed);

    let food_scale = if config.variant_food_scale.is_finite() {
        config.variant_food_scale.max(0.0)
    } else {
        1.0
    };
    let hazard_scale = if config.variant_hazard_scale.is_finite() {
        config.variant_hazard_scale.max(0.0)
    } else {
        1.0
    };
    let mut variant_cfg = eval;
    variant_cfg.food_density = (variant_cfg.food_density * food_scale).clamp(0.0, 1.0);
    variant_cfg.hazard_scale =
        (variant_cfg.hazard_scale * hazard_scale).clamp(0.0, MAX_HAZARD_SCALE);
    let variant = evaluate_live_brain(brain, &variant_cfg, ScenarioKind::Variant);

    TransferReport::new(live_interface_hash(), baseline, new_seed, variant)
}

/// A compact, English-only summary for the inspector.
pub fn transfer_summary(report: &TransferReport) -> String {
    format!(
        "baseline {:.3} | new seed {:.3} (gap {:+.3}) | variant {:.3} (gap {:+.3}) | mean gap {:+.3}",
        report.baseline.score(),
        report.new_seed.score(),
        report.new_seed_gap.absolute,
        report.variant.score(),
        report.variant_gap.absolute,
        report.mean_relative_gap
    )
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn provenance() -> LiveProvenance {
        let mut p = LiveProvenance::new(42, 7, 3, "Ada");
        p.traits = [1.1, 28.0, 0.6, 1.05, 0.2, 0.8, 120.0];
        p
    }

    fn inputs(seed: u64) -> [f32; LIVE_INPUTS] {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut values = [0.0f32; LIVE_INPUTS];
        for value in &mut values {
            *value = rng.gen_range(-1.0f32..1.0f32);
        }
        values
    }

    fn warm(brain: &mut NeuralBrain, seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        for step in 0..16 {
            let mut values = inputs(seed.wrapping_add(step));
            values[0] = 1.0;
            let out = brain.forward(&values);
            brain.observe_world(&values, &out);
            brain.apply_reward(if step % 3 == 0 { 0.3 } else { -0.05 });
        }
    }

    #[test]
    fn recurrent_live_mind_round_trips_and_keeps_decisions() {
        let mut rng = StdRng::seed_from_u64(11);
        let mut original = NeuralBrain::new_recurrent(&mut rng);
        warm(&mut original, 21);
        let mind = LiveMind::new(original.clone(), provenance()).expect("valid mind");
        let bytes = mind.to_bytes().expect("serialise");
        let restored = LiveMind::from_bytes(&bytes, live_interface_hash()).expect("parse");
        assert_eq!(restored.provenance, provenance());
        assert_eq!(restored.arch(), ARCH_RNN);

        let mut a = original;
        let mut b = restored.brain;
        for step in 0..12 {
            let values = inputs(100 + step);
            let out_a = a.forward(&values);
            let out_b = b.forward(&values);
            for (x, y) in out_a.iter().zip(out_b.iter()) {
                assert_eq!(x.to_bits(), y.to_bits(), "step {step}");
            }
        }
    }

    #[test]
    fn neat_live_mind_round_trips_and_keeps_decisions() {
        let mut rng = StdRng::seed_from_u64(12);
        let mut original = NeuralBrain::new_minimal(&mut rng);
        warm(&mut original, 22);
        let mind = LiveMind::new(original.clone(), provenance()).expect("valid mind");
        let bytes = mind.to_bytes().expect("serialise");
        let restored = LiveMind::from_bytes(&bytes, live_interface_hash()).expect("parse");
        assert_eq!(restored.arch(), ARCH_NEAT);

        let mut a = original;
        let mut b = restored.brain;
        for step in 0..12 {
            let values = inputs(200 + step);
            let out_a = a.forward(&values);
            let out_b = b.forward(&values);
            for (x, y) in out_a.iter().zip(out_b.iter()) {
                assert_eq!(x.to_bits(), y.to_bits(), "step {step}");
            }
        }
    }

    #[test]
    fn incompatible_interface_is_rejected() {
        let mut rng = StdRng::seed_from_u64(13);
        let brain = NeuralBrain::new_recurrent(&mut rng);
        let bytes = LiveMind::new(brain, provenance())
            .expect("valid mind")
            .to_bytes()
            .expect("serialise");
        let lab = crate::mind_transfer::lab_interface_hash();
        let error = LiveMind::from_bytes(&bytes, lab).expect_err("lab interface must fail");
        assert!(matches!(error, MindError::Interface(_)), "{error:?}");
        let wrong = interface_hash_for("someone-else", LIVE_INPUTS, LIVE_OUTPUTS);
        let error = LiveMind::from_bytes(&bytes, wrong).expect_err("wrong interface must fail");
        assert!(matches!(error, MindError::Interface(_)), "{error:?}");
    }

    #[test]
    fn corrupt_or_truncated_files_are_rejected_without_panic() {
        let mut rng = StdRng::seed_from_u64(14);
        let brain = NeuralBrain::new_recurrent(&mut rng);
        let good = LiveMind::new(brain, provenance())
            .expect("valid mind")
            .to_bytes()
            .expect("serialise");

        assert!(LiveMind::from_bytes(&[], live_interface_hash()).is_err());
        assert!(LiveMind::from_bytes(b"not a mind", live_interface_hash()).is_err());
        for cut in [1, 4, 8, 12, 19, good.len() / 2, good.len() - 1] {
            assert!(
                LiveMind::from_bytes(&good[..cut], live_interface_hash()).is_err(),
                "truncation at {cut} was accepted"
            );
        }
        for index in [0, 3, 4, 6, 7, 10, 19, good.len() / 2, good.len() - 2] {
            let mut bad = good.clone();
            bad[index] ^= 0x5a;
            assert!(
                LiveMind::from_bytes(&bad, live_interface_hash()).is_err(),
                "bit flip at {index} was accepted"
            );
        }
        let mut huge = good.clone();
        huge[15..19].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(LiveMind::from_bytes(&huge, live_interface_hash()).is_err());
    }

    #[test]
    fn eval_config_is_bounded_and_reports_finite_scores() {
        let mut rng = StdRng::seed_from_u64(15);
        let brain = NeuralBrain::new_recurrent(&mut rng);
        let config = EvalConfig {
            seed: 3,
            agents: usize::MAX,
            ticks: u32::MAX,
            world_w: 4,
            world_h: 9999,
            food_density: f32::NAN,
            hazard_scale: f32::INFINITY,
            use_gpu: false,
        };
        let result = evaluate_live_brain(&brain, &config, ScenarioKind::Baseline);
        assert!(result.is_bounded(), "{result:?}");
        assert!(result.agents <= MAX_LIVE_AGENTS);
        assert!(result.ticks <= MAX_LIVE_TICKS);
    }

    #[test]
    fn imported_mind_behaves_deterministically_in_another_world() {
        let mut rng = StdRng::seed_from_u64(16);
        let mut brain = NeuralBrain::new_recurrent(&mut rng);
        warm(&mut brain, 23);
        let bytes = LiveMind::new(brain, provenance())
            .expect("valid mind")
            .to_bytes()
            .expect("serialise");
        let imported = LiveMind::from_bytes(&bytes, live_interface_hash()).expect("parse");

        let suite = SuiteConfig {
            eval: EvalConfig {
                seed: 41,
                agents: 6,
                ticks: 24,
                world_w: 32,
                world_h: 32,
                food_density: 0.45,
                hazard_scale: 1.0,
                use_gpu: false,
            },
            ..SuiteConfig::default()
        };
        let first = evaluate_live_suite(&imported.brain, &suite);
        let second = evaluate_live_suite(&imported.brain, &suite);
        assert_eq!(first, second);
        assert_ne!(first.new_seed.seed, first.baseline.seed);
        for scenario in first.scenarios() {
            assert!(scenario.is_bounded(), "{scenario:?}");
        }
        // A second import of the same bytes must produce the same report too.
        let again = LiveMind::from_bytes(&bytes, live_interface_hash()).expect("parse");
        assert_eq!(first, evaluate_live_suite(&again.brain, &suite));
    }

    #[test]
    fn file_round_trip_and_bounded_provenance() {
        let dir = std::env::temp_dir().join("genesis_live_mind_test");
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("ada.glvm");
        let mut rng = StdRng::seed_from_u64(17);
        let brain = NeuralBrain::new_minimal(&mut rng);
        let long = "A".repeat(MAX_NAME_BYTES * 3);
        let mut p = provenance();
        p.name = long;
        export_live_mind(&brain, &p, &path).expect("export");
        let imported = import_live_mind(&path, live_interface_hash()).expect("import");
        assert!(imported.provenance.name.len() <= MAX_NAME_BYTES);
        assert_eq!(imported.provenance.being_id, 42);
        let _ = std::fs::remove_file(path);
    }
}
