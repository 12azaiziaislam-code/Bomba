use crate::sim::curiosity::{ForwardModel, ForwardModelState, ACT, OBS};
use crate::sim::rnn_brain::{RnnExport, RnnMind, RNN_GENOME, RNN_HIDDEN};
use rand::Rng;

// The brain is deliberately larger than the original reflex net, but every
// budget is bounded so thousands of agents can still think every tick.
pub const NUM_INPUTS: usize = 32;
pub const NUM_OUTPUTS: usize = 16;
pub const MAX_HIDDEN: usize = 32;
pub const MAX_CONNECTIONS: usize = 360;

pub const INPUT_LABELS: [&str; NUM_INPUTS] = [
    "Bias",
    "Energy",
    "Age",
    "LocalFood",
    "FoodFwd",
    "FoodSide",
    "PreyDist",
    "PreyAng",
    "PredDist",
    "PredAng",
    "KinDist",
    "KinAng",
    "WaterFwd",
    "HeardMean",
    "MemFoodA",
    "MemFoodS",
    "Sickness",
    "Hazard",
    "Materials",
    "TechKnown",
    "HomeDist",
    "HomeDir",
    "SocialNeed",
    "Crowd",
    "DayPhase",
    "Season",
    "TribeThreat",
    "HeardAct",
    "HeardTrust",
    "HasTool",
    "Wealth",
    "Novelty",
];

pub const OUTPUT_LABELS: [&str; NUM_OUTPUTS] = [
    "Turn",
    "Thrust",
    "Eat/Hunt",
    "Sprint",
    "Reproduce",
    "PhonemeX",
    "PhonemeY",
    "SpeakGate",
    "HarvBuild",
    "InventTeach",
    "Dialogue",
    "DlgTopic",
    "Give/Share",
    "Fight/Flee",
    "Migrate",
    "Rest",
];

/// Legacy individual-knowledge bits earned by neural curiosity, teaching or
/// reading. These bits are useful for citizen biographies, books and school
/// lessons, but they are not institutional technology. The authoritative
/// village DAG lives in `sim::tech::TechState`; only that state can raise an
/// era or authorise advanced buildings and launches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum Discovery {
    Fire = 1 << 0,
    FlintTools = 1 << 1,
    ShelterCraft = 1 << 2,
    Agriculture = 1 << 3,
    Herbalism = 1 << 4,
    Masonry = 1 << 5,
    Smelting = 1 << 6,
    Writing = 1 << 7,
    Architecture = 1 << 8,
    Engineering = 1 << 9,
    Electricity = 1 << 10,
    Computing = 1 << 11,
    Chemistry = 1 << 12,
    Rocketry = 1 << 13,
}

impl Discovery {
    pub const ALL: [Discovery; 14] = [
        Discovery::Fire,
        Discovery::FlintTools,
        Discovery::ShelterCraft,
        Discovery::Agriculture,
        Discovery::Herbalism,
        Discovery::Masonry,
        Discovery::Smelting,
        Discovery::Writing,
        Discovery::Architecture,
        Discovery::Engineering,
        Discovery::Electricity,
        Discovery::Computing,
        Discovery::Chemistry,
        Discovery::Rocketry,
    ];

    /// Stable key used by `assets/data/tech.json`.
    pub fn key(self) -> &'static str {
        match self {
            Discovery::Fire => "fire",
            Discovery::FlintTools => "flint_tools",
            Discovery::ShelterCraft => "shelter_craft",
            Discovery::Agriculture => "agriculture",
            Discovery::Herbalism => "herbalism",
            Discovery::Masonry => "masonry",
            Discovery::Smelting => "smelting",
            Discovery::Writing => "writing",
            Discovery::Architecture => "architecture",
            Discovery::Engineering => "engineering",
            Discovery::Electricity => "electricity",
            Discovery::Computing => "computing",
            Discovery::Chemistry => "chemistry",
            Discovery::Rocketry => "rocketry",
        }
    }

    pub fn is_organic(self) -> bool {
        matches!(
            self,
            Discovery::Fire
                | Discovery::FlintTools
                | Discovery::ShelterCraft
                | Discovery::Agriculture
                | Discovery::Herbalism
                | Discovery::Masonry
        )
    }

    pub fn from_key(key: &str) -> Option<Self> {
        match key {
            "fire" => Some(Discovery::Fire),
            "flint_tools" => Some(Discovery::FlintTools),
            "shelter_craft" => Some(Discovery::ShelterCraft),
            "agriculture" => Some(Discovery::Agriculture),
            "herbalism" => Some(Discovery::Herbalism),
            "masonry" => Some(Discovery::Masonry),
            "smelting" => Some(Discovery::Smelting),
            "writing" => Some(Discovery::Writing),
            "architecture" => Some(Discovery::Architecture),
            "engineering" => Some(Discovery::Engineering),
            "electricity" => Some(Discovery::Electricity),
            "computing" => Some(Discovery::Computing),
            "chemistry" => Some(Discovery::Chemistry),
            "rocketry" => Some(Discovery::Rocketry),
            _ => None,
        }
    }

    /// Human-readable name from the content pack.
    pub fn name(self) -> &'static str {
        crate::sim::defs::content()
            .tech
            .get(self.key())
            .map(|tech| tech.name.as_str())
            .unwrap_or_else(|| self.key())
    }

    /// Bit mask of prerequisite discoveries, loaded from `assets/data/tech.json`.
    pub fn prereq_mask(self) -> u16 {
        let Some(tech) = crate::sim::defs::content().tech.get(self.key()) else {
            return 0;
        };
        let mut mask = 0u16;
        for prerequisite in &tech.prerequisites {
            if let Some(discovery) = Discovery::from_key(prerequisite) {
                mask |= discovery as u16;
            }
        }
        mask
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeKind {
    Input,
    Hidden,
    Output,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NodeGene {
    pub kind: NodeKind,
    pub layer: f32,
    pub bias: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConnectionGene {
    pub from: u16,
    pub to: u16,
    pub weight: f32,
    pub enabled: bool,
}

/// NEAT-inspired dynamic topology with reward-modulated eligibility traces.
///
/// The forward pass is CSR-based: each node only visits its own incoming
/// edges instead of scanning the full connection list. This is what lets the
/// network grow without turning the simulation into a CPU furnace.
#[derive(Clone, Debug)]
pub struct NeuralBrain {
    /// When present, this is a deep recurrent brain ported from Vivarium. The
    /// NEAT nodes/connections are then only a small persistence skeleton and
    /// are never evaluated.
    pub recurrent: Option<Box<RnnMind>>,
    pub nodes: Vec<NodeGene>,
    pub connections: Vec<ConnectionGene>,
    eval_order: Vec<u16>,
    incoming_offsets: Vec<u32>,
    incoming_indices: Vec<u32>,
    pub act: Vec<f32>,
    pub prev_act: Vec<f32>,
    pub eligibility: Vec<f32>,
    pub plasticity: f32,
    pub lifetime_updates: u32,
    pub trace_decay: f32,
    /// Running expectation of the reward this brain's recent actions produce.
    /// Learning is driven by the prediction error `reward - expected_reward`,
    /// not by raw reinforcement, so repeated outcomes stop teaching once they
    /// are expected.
    pub expected_reward: f32,
    /// Last temporal-difference style prediction error, exposed for
    /// biographies/telemetry and for tests.
    pub prediction_error: f32,
    /// Dopamine-like global modulator: surprises raise it and it scales the
    /// effective learning rate.
    pub dopamine: f32,
    /// Habituation to repeated rewards in `[0, 0.85]`. It lowers sensitivity
    /// so constant rewards cannot saturate the weights.
    pub habituation: f32,
    /// Exploration magnitude for action noise. Decays with experience and
    /// competence but keeps a small floor so agents never stop probing.
    pub exploration: f32,
    /// Novelty/uncertainty copied from the newest input vector. It gives
    /// surprising outcomes in unfamiliar states a little extra pull.
    pub novelty: f32,
    /// Running competence estimate in `[0, 1]`, built only from real
    /// outcomes. Higher competence means less exploration.
    pub competence: f32,
    /// Learned model of how the world responds to this being's own actions.
    /// Its learning progress is the source of intrinsic curiosity.
    pub world_model: ForwardModel,
    /// Curiosity reward earned since the last `take_intrinsic` call.
    pending_intrinsic: f32,
    /// Deterministic noise state, so exploration is reproducible per seed.
    rng_state: u64,
}

/// Upper bound on nodes/connections accepted from a portable brain file. These
/// mirror the world-save limits so an imported file can never allocate more
/// than a saved world already could.
pub const MAX_STATE_NODES: usize = 1_024;
pub const MAX_STATE_CONNECTIONS: usize = 16_384;

/// Complete portable phenotype of a [`NeuralBrain`].
///
/// Both implementations are represented: the RNN keeps its [`RnnExport`] and
/// the NEAT brain keeps its evolved topology plus every plastic state value
/// that can change the next forward pass (activation, eligibility, exploration
/// RNG, reward expectation and world model).
#[derive(Clone, Debug, PartialEq)]
pub struct BrainState {
    pub recurrent: Option<RnnExport>,
    pub nodes: Vec<NodeGene>,
    pub connections: Vec<ConnectionGene>,
    pub act: Vec<f32>,
    pub prev_act: Vec<f32>,
    pub eligibility: Vec<f32>,
    pub plasticity: f32,
    pub lifetime_updates: u32,
    pub trace_decay: f32,
    pub expected_reward: f32,
    pub prediction_error: f32,
    pub dopamine: f32,
    pub habituation: f32,
    pub exploration: f32,
    pub novelty: f32,
    pub competence: f32,
    pub pending_intrinsic: f32,
    pub rng_state: u64,
    pub world_model: ForwardModelState,
}

/// Smallest exploration the brain keeps so a mature agent can still escape a
/// stale loop. It is intentionally tiny: mature behaviour stays predictable.
const MIN_EXPLORATION: f32 = 0.012;
/// Hard synapse bound shared by learning and mutation.
const MAX_WEIGHT: f32 = 4.0;
/// Bit-flip probability per recurrent gene at birth (≈3 genes per child).
const RECURRENT_MUTATION_RATE: f32 = 0.006;
/// Homeostatic decay applied to every plastic synapse on each reward update.
const WEIGHT_DECAY: f32 = 0.9996;

/// Finite, range-limited value used when restoring imported brain state.
#[inline]
fn bounded(value: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if value.is_finite() {
        value.clamp(lo, hi)
    } else {
        fallback
    }
}

impl NeuralBrain {
    pub fn new_minimal<R: Rng>(rng: &mut R) -> Self {
        let mut nodes = Vec::with_capacity(NUM_INPUTS + NUM_OUTPUTS + 8);
        for _ in 0..NUM_INPUTS {
            nodes.push(NodeGene {
                kind: NodeKind::Input,
                layer: 0.0,
                bias: 0.0,
            });
        }
        for _ in 0..NUM_OUTPUTS {
            nodes.push(NodeGene {
                kind: NodeKind::Output,
                layer: 1.0,
                bias: rng.gen_range(-0.25..0.25),
            });
        }
        // Start with four hidden neurons, then let evolution expand toward 32.
        for h in 0..4 {
            nodes.push(NodeGene {
                kind: NodeKind::Hidden,
                layer: 0.35 + 0.1 * h as f32,
                bias: rng.gen_range(-0.2..0.2),
            });
        }

        let mut connections: Vec<ConnectionGene> = Vec::with_capacity(MAX_CONNECTIONS);
        for inp in 0..NUM_INPUTS {
            for out_idx in 0..NUM_OUTPUTS {
                if rng.gen_bool(0.18) {
                    connections.push(ConnectionGene {
                        from: inp as u16,
                        to: (NUM_INPUTS + out_idx) as u16,
                        weight: rng.gen_range(-1.0..1.0),
                        enabled: true,
                    });
                }
            }
            for h in 0..4 {
                if rng.gen_bool(0.30) {
                    connections.push(ConnectionGene {
                        from: inp as u16,
                        to: (NUM_INPUTS + NUM_OUTPUTS + h) as u16,
                        weight: rng.gen_range(-1.0..1.0),
                        enabled: true,
                    });
                }
            }
        }
        for h in 0..4 {
            let h_id = (NUM_INPUTS + NUM_OUTPUTS + h) as u16;
            for out_idx in 0..NUM_OUTPUTS {
                if rng.gen_bool(0.9) {
                    connections.push(ConnectionGene {
                        from: h_id,
                        to: (NUM_INPUTS + out_idx) as u16,
                        weight: rng.gen_range(-0.9..0.9),
                        enabled: true,
                    });
                }
            }
        }

        // Small instinctive priors. They are not a script: they only bias the
        // newborn network toward staying alive long enough to learn.
        let mut add_prior = |from: usize, to: usize, weight: f32| {
            if !connections
                .iter()
                .any(|c| c.from as usize == from && c.to as usize == to)
            {
                connections.push(ConnectionGene {
                    from: from as u16,
                    to: to as u16,
                    weight,
                    enabled: true,
                });
            }
        };
        add_prior(5, NUM_INPUTS, 0.9); // food ahead -> turn
        add_prior(4, NUM_INPUTS + 1, 0.8); // food side -> thrust
        add_prior(12, NUM_INPUTS, if rng.gen_bool(0.5) { 0.9 } else { -0.9 }); // water ahead -> turn
        add_prior(3, NUM_INPUTS + 2, 0.9); // local food -> eat
        add_prior(18, NUM_INPUTS + 8, 0.85); // materials -> harvest/build
        add_prior(1, NUM_INPUTS + 15, 0.8); // low energy -> rest
        add_prior(1, NUM_INPUTS + 9, 0.35); // low energy -> invent/teach
        add_prior(22, NUM_INPUTS + 10, 0.7); // social need -> dialogue
        add_prior(13, NUM_INPUTS + 11, 0.5); // heard meaning -> dialogue topic

        let n_len = nodes.len();
        let mut brain = Self {
            recurrent: None,
            nodes,
            connections,
            eval_order: Vec::new(),
            incoming_offsets: Vec::new(),
            incoming_indices: Vec::new(),
            act: vec![0.0; n_len],
            prev_act: vec![0.0; n_len],
            eligibility: Vec::new(),
            plasticity: rng.gen_range(0.015..0.065),
            lifetime_updates: 0,
            trace_decay: 0.86,
            expected_reward: 0.0,
            prediction_error: 0.0,
            dopamine: 0.0,
            habituation: 0.0,
            exploration: 0.18,
            novelty: 0.0,
            competence: 0.0,
            world_model: ForwardModel::new(),
            pending_intrinsic: 0.0,
            rng_state: (rng.gen::<u64>() | 1) ^ 0x9E37_79B9_7F4A_7C15,
        };
        brain.rebuild_eval_order();
        brain
    }

    /// A deep recurrent brain with 256 neurons, 208 hidden units and a
    /// 512-gene genome. This is the architecture ported from Vivarium.
    pub fn new_recurrent<R: Rng>(rng: &mut R) -> Self {
        Self::recurrent_skeleton(RnnMind::random_structured(rng))
    }

    /// Pure Vivarium topology (uniform random genes, no developmental prior).
    /// Used by experiments that want the exact original distribution.
    pub fn new_recurrent_pure<R: Rng>(rng: &mut R) -> Self {
        Self::recurrent_skeleton(RnnMind::random(rng))
    }

    fn recurrent_skeleton(mind: RnnMind) -> Self {
        let mut nodes = Vec::with_capacity(NUM_INPUTS + NUM_OUTPUTS);
        for _ in 0..NUM_INPUTS {
            nodes.push(NodeGene {
                kind: NodeKind::Input,
                layer: 0.0,
                bias: 0.0,
            });
        }
        for _ in 0..NUM_OUTPUTS {
            nodes.push(NodeGene {
                kind: NodeKind::Output,
                layer: 1.0,
                bias: 0.0,
            });
        }
        let n_len = nodes.len();
        let mut brain = Self {
            recurrent: Some(Box::new(mind)),
            nodes,
            connections: Vec::new(),
            eval_order: Vec::new(),
            incoming_offsets: Vec::new(),
            incoming_indices: Vec::new(),
            act: vec![0.0; n_len],
            prev_act: vec![0.0; n_len],
            eligibility: Vec::new(),
            plasticity: 0.025,
            lifetime_updates: 0,
            trace_decay: 0.86,
            expected_reward: 0.0,
            prediction_error: 0.0,
            dopamine: 0.0,
            habituation: 0.0,
            exploration: 0.18,
            novelty: 0.0,
            competence: 0.0,
            world_model: ForwardModel::new(),
            pending_intrinsic: 0.0,
            rng_state: 0x9E37_79B9_7F4A_7C15,
        };
        brain.rebuild_eval_order();
        brain
    }

    /// Restore a saved recurrent brain. The NEAT skeleton is rebuilt empty;
    /// only the recurrent genome and phenotype are used.
    pub fn from_recurrent_export(export: RnnExport) -> Result<Self, String> {
        let mind = RnnMind::import(export)?;
        Ok(Self::recurrent_skeleton(mind))
    }

    pub fn is_recurrent(&self) -> bool {
        self.recurrent.is_some()
    }

    pub fn recurrent_mind(&self) -> Option<&RnnMind> {
        self.recurrent.as_deref()
    }

    pub fn export_recurrent(&self) -> Option<RnnExport> {
        self.recurrent.as_deref().map(RnnMind::export)
    }

    /// Snapshot every value needed to reproduce this brain's next decision.
    pub fn state(&self) -> BrainState {
        BrainState {
            recurrent: self.export_recurrent(),
            nodes: self.nodes.clone(),
            connections: self.connections.clone(),
            act: self.act.clone(),
            prev_act: self.prev_act.clone(),
            eligibility: self.eligibility.clone(),
            plasticity: self.plasticity,
            lifetime_updates: self.lifetime_updates,
            trace_decay: self.trace_decay,
            expected_reward: self.expected_reward,
            prediction_error: self.prediction_error,
            dopamine: self.dopamine,
            habituation: self.habituation,
            exploration: self.exploration,
            novelty: self.novelty,
            competence: self.competence,
            pending_intrinsic: self.pending_intrinsic,
            rng_state: self.rng_state,
            world_model: self.world_model.state(),
        }
    }

    /// Restore a [`BrainState`], rejecting structurally impossible values and
    /// sanitising every number into its documented bound. This is the only
    /// entry point an imported brain file uses, so corrupt input cannot reach
    /// the simulation's forward pass.
    pub fn from_state(state: BrainState) -> Result<Self, String> {
        if state.nodes.len() > MAX_STATE_NODES {
            return Err(format!(
                "brain has {} nodes; at most {MAX_STATE_NODES} are allowed",
                state.nodes.len()
            ));
        }
        if state.connections.len() > MAX_STATE_CONNECTIONS {
            return Err(format!(
                "brain has {} connections; at most {MAX_STATE_CONNECTIONS} are allowed",
                state.connections.len()
            ));
        }
        if state.recurrent.is_none() {
            if state.nodes.len() < NUM_INPUTS + NUM_OUTPUTS {
                return Err(format!(
                    "brain has {} nodes; at least {} are required",
                    state.nodes.len(),
                    NUM_INPUTS + NUM_OUTPUTS
                ));
            }
            for c in &state.connections {
                if c.from as usize >= state.nodes.len() || c.to as usize >= state.nodes.len() {
                    return Err(format!(
                        "brain connection {} -> {} points outside {} nodes",
                        c.from,
                        c.to,
                        state.nodes.len()
                    ));
                }
            }
        }

        let mut brain = if let Some(export) = state.recurrent {
            Self::from_recurrent_export(export)?
        } else {
            let nodes: Vec<NodeGene> = state
                .nodes
                .iter()
                .map(|n| NodeGene {
                    kind: n.kind,
                    layer: bounded(n.layer, 0.0, -1.0, 2.0),
                    bias: bounded(n.bias, 0.0, -2.5, 2.5),
                })
                .collect();
            let connections: Vec<ConnectionGene> = state
                .connections
                .iter()
                .map(|c| ConnectionGene {
                    from: c.from,
                    to: c.to,
                    weight: bounded(c.weight, 0.0, -MAX_WEIGHT, MAX_WEIGHT),
                    enabled: c.enabled,
                })
                .collect();
            let n_len = nodes.len();
            let mut brain = Self {
                recurrent: None,
                nodes,
                connections,
                eval_order: Vec::new(),
                incoming_offsets: Vec::new(),
                incoming_indices: Vec::new(),
                act: vec![0.0; n_len],
                prev_act: vec![0.0; n_len],
                eligibility: Vec::new(),
                plasticity: 0.025,
                lifetime_updates: 0,
                trace_decay: 0.86,
                expected_reward: 0.0,
                prediction_error: 0.0,
                dopamine: 0.0,
                habituation: 0.0,
                exploration: 0.18,
                novelty: 0.0,
                competence: 0.0,
                world_model: ForwardModel::new(),
                pending_intrinsic: 0.0,
                rng_state: 0x9E37_79B9_7F4A_7C15,
            };
            brain.rebuild_eval_order();
            brain
        };

        brain.plasticity = bounded(state.plasticity, 0.025, 0.0, 0.25);
        brain.lifetime_updates = state.lifetime_updates;
        brain.trace_decay = bounded(state.trace_decay, 0.86, 0.0, 1.0);
        brain.expected_reward = bounded(state.expected_reward, 0.0, -1.5, 1.5);
        brain.prediction_error = bounded(state.prediction_error, 0.0, -2.0, 2.0);
        brain.dopamine = bounded(state.dopamine, 0.0, 0.0, 2.0);
        brain.habituation = bounded(state.habituation, 0.0, 0.0, 0.85);
        brain.exploration = bounded(state.exploration, 0.18, MIN_EXPLORATION, 0.30);
        brain.novelty = bounded(state.novelty, 0.0, 0.0, 1.0);
        brain.competence = bounded(state.competence, 0.0, 0.0, 1.0);
        brain.pending_intrinsic = bounded(
            state.pending_intrinsic,
            0.0,
            0.0,
            crate::sim::curiosity::MAX_INTRINSIC,
        );
        brain.rng_state = if state.rng_state == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            state.rng_state
        };
        brain.world_model = ForwardModel::from_state(state.world_model);

        // Restore the NEAT activation path. The arrays are resized to the
        // rebuilt topology, so a file that omits or overstates them cannot
        // desynchronise the forward pass.
        let n_len = brain.nodes.len();
        brain.act.resize(n_len, 0.0);
        brain.prev_act.resize(n_len, 0.0);
        for (slot, value) in brain.act.iter_mut().zip(state.act.iter()) {
            *slot = bounded(*value, 0.0, -8.0, 8.0);
        }
        for (slot, value) in brain.prev_act.iter_mut().zip(state.prev_act.iter()) {
            *slot = bounded(*value, 0.0, -8.0, 8.0);
        }
        let c_len = brain.connections.len();
        brain.eligibility.resize(c_len, 0.0);
        for (slot, value) in brain.eligibility.iter_mut().zip(state.eligibility.iter()) {
            *slot = bounded(*value, 0.0, -4.0, 4.0);
        }
        Ok(brain)
    }

    pub fn rnn_activation(&self, index: usize) -> Option<f32> {
        self.recurrent.as_deref().map(|m| m.activation(index))
    }

    pub fn rnn_traits(&self) -> Option<[f32; 7]> {
        self.recurrent.as_deref().map(|m| m.genome().traits())
    }

    /// Metabolic cost of running this architecture. A recurrent brain has many
    /// more neurons, but it is a single fixed pass; the NEAT brain pays per
    /// evolved hidden node and synapse. Both stay within a narrow band so the
    /// architectures can compete without one being taxed to death.
    pub fn energy_tax(&self) -> f32 {
        if self.is_recurrent() {
            1.65
        } else {
            self.hidden_count() as f32 * 0.04
        }
    }

    pub fn rebuild_eval_order(&mut self) {
        let mut order: Vec<u16> = (NUM_INPUTS..self.nodes.len()).map(|i| i as u16).collect();
        order.sort_by(|&a, &b| {
            self.nodes[a as usize]
                .layer
                .total_cmp(&self.nodes[b as usize].layer)
                .then_with(|| a.cmp(&b))
        });
        self.eval_order = order;
        self.act.resize(self.nodes.len(), 0.0);
        self.prev_act.resize(self.nodes.len(), 0.0);
        self.eligibility.resize(self.connections.len(), 0.0);
        self.rebuild_incoming();
    }

    fn rebuild_incoming(&mut self) {
        let n = self.nodes.len();
        self.incoming_offsets.clear();
        self.incoming_offsets.resize(n + 1, 0);
        for c in &self.connections {
            if c.enabled && (c.to as usize) < n {
                self.incoming_offsets[c.to as usize + 1] += 1;
            }
        }
        for i in 0..n {
            self.incoming_offsets[i + 1] += self.incoming_offsets[i];
        }
        let total = self.incoming_offsets[n] as usize;
        self.incoming_indices.clear();
        self.incoming_indices.resize(total, 0);
        let mut cursor = self.incoming_offsets.clone();
        for (idx, c) in self.connections.iter().enumerate() {
            if c.enabled && (c.to as usize) < n {
                let slot = cursor[c.to as usize] as usize;
                self.incoming_indices[slot] = idx as u32;
                cursor[c.to as usize] += 1;
            }
        }
    }

    pub fn forward(&mut self, inputs: &[f32; NUM_INPUTS]) -> [f32; NUM_OUTPUTS] {
        self.prev_act.copy_from_slice(&self.act);
        self.act[..NUM_INPUTS].copy_from_slice(inputs);
        // The last input is real uncertainty: weak/absent food memory. It is
        // reused as a curiosity signal, not invented.
        self.novelty = inputs[NUM_INPUTS - 1].clamp(0.0, 1.0);

        if let Some(rnn) = self.recurrent.as_mut() {
            let mut out = rnn.forward(inputs);
            self.act[NUM_INPUTS..NUM_INPUTS + NUM_OUTPUTS].copy_from_slice(&out);
            self.shape_actions(&mut out);
            return out;
        }

        for order_index in 0..self.eval_order.len() {
            let dst = self.eval_order[order_index] as usize;
            let start = self.incoming_offsets[dst] as usize;
            let end = self.incoming_offsets[dst + 1] as usize;
            let mut sum = self.nodes[dst].bias;
            for k in start..end {
                let ci = self.incoming_indices[k] as usize;
                let from = self.connections[ci].from as usize;
                let weight = self.connections[ci].weight;
                let val = if self.nodes[from].layer < self.nodes[dst].layer {
                    self.act[from]
                } else {
                    self.prev_act[from]
                };
                sum += val * weight;
            }
            self.act[dst] = sum.clamp(-8.0, 8.0).tanh();
            // Anti-degeneracy: a neuron that sits exactly on the zero plane
            // can never receive gradient through tanh. Nudge it off with a
            // tiny deterministic jitter instead of leaving it permanently
            // silent.
            if self.nodes[dst].kind != NodeKind::Input && self.act[dst].abs() < 1e-4 {
                let sign = if self.next_noise() >= 0.0 { 1.0 } else { -1.0 };
                self.nodes[dst].bias =
                    (self.nodes[dst].bias + sign * 0.0008).clamp(-2.5, 2.5);
            }
        }

        // Eligibility traces let delayed rewards (finding food later, escaping
        // a predator later) credit the synapses that actually fired.
        for (i, c) in self.connections.iter().enumerate() {
            if c.enabled {
                let trace = self.eligibility[i] * self.trace_decay
                    + self.act[c.from as usize] * self.act[c.to as usize];
                self.eligibility[i] = trace.clamp(-4.0, 4.0);
            } else {
                self.eligibility[i] *= self.trace_decay;
            }
        }

        let mut out = [0.0_f32; NUM_OUTPUTS];
        out.copy_from_slice(&self.act[NUM_INPUTS..(NUM_INPUTS + NUM_OUTPUTS)]);

        self.shape_actions(&mut out);
        out
    }

    /// Curiosity-driven exploration shared by both architectures. Unfamiliar
    /// states and an uncertain world model probe harder, competence suppresses
    /// noise, and a tiny floor keeps a mature agent from locking into one
    /// action forever.
    fn shape_actions(&mut self, out: &mut [f32; NUM_OUTPUTS]) {
        let explore = self.exploration_amplitude();
        if explore > 1e-4 {
            for value in out.iter_mut() {
                *value = (*value + self.next_noise() * explore).clamp(-1.0, 1.0);
            }
        }
        // Experience and competence both shrink exploration, but never to 0.
        let decay = 0.00022 + 0.00090 * self.competence.clamp(0.0, 1.0);
        self.exploration = (self.exploration - decay).max(MIN_EXPLORATION);
    }

    /// How much action noise the brain would add right now. Derived from the
    /// real novelty input and the world model's own prediction uncertainty,
    /// then suppressed by competence. Public for telemetry and tests.
    pub fn exploration_amplitude(&self) -> f32 {
        let uncertainty = self.world_model.uncertainty();
        let novelty = self.novelty.clamp(0.0, 1.0).max(0.35 * uncertainty);
        let competence_scale = 1.0 - 0.65 * self.competence.clamp(0.0, 1.0);
        let curiosity_scale = 1.0 + 0.8 * novelty;
        (self.exploration * competence_scale * curiosity_scale).clamp(0.0, 0.30)
    }

    /// Normalized curiosity from the most recent world-model prediction.
    pub fn curiosity(&self) -> f32 {
        (self.world_model.last_reward() / crate::sim::curiosity::MAX_INTRINSIC).clamp(0.0, 1.0)
    }

    /// Normalized raw learning progress of the forward model.
    pub fn learning_progress(&self) -> f32 {
        (self.world_model.progress() * 10.0).clamp(0.0, 1.0)
    }

    /// World-model uncertainty in `[0, 1]`; exploration and the inspector both
    /// read this rather than inventing a separate signal.
    pub fn uncertainty(&self) -> f32 {
        self.world_model.uncertainty()
    }

    /// Deterministic xorshift noise in `[-1, 1]`. Keeping the state inside the
    /// brain means exploration is reproducible for a given simulation seed
    /// without touching the global RNG or breaking the parallel brain pass.
    fn next_noise(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        let unit = ((x >> 40) as u32) as f32 / 16_777_215.0;
        unit * 2.0 - 1.0
    }

    /// Update the internal world model with this tick's observation and the
    /// action just chosen. The resulting curiosity reward accumulates until
    /// [`Self::take_intrinsic`] is called.
    pub fn observe_world(&mut self, inputs: &[f32; NUM_INPUTS], out: &[f32; NUM_OUTPUTS]) {
        // LocalFood, FoodFwd, PredDist, KinDist, Hazard
        let obs: [f32; OBS] = [inputs[3], inputs[4], inputs[8], inputs[10], inputs[17]];
        // Turn, Thrust, Eat/Hunt
        let act: [f32; ACT] = [out[0], out[1], out[2]];
        let r = self.world_model.observe(obs, act);
        self.pending_intrinsic = (self.pending_intrinsic + r).min(crate::sim::curiosity::MAX_INTRINSIC);
    }

    /// Return and clear the curiosity reward collected so far.
    pub fn take_intrinsic(&mut self) -> f32 {
        std::mem::take(&mut self.pending_intrinsic)
    }

    pub fn apply_reward(&mut self, reward: f32) {
        if reward.abs() < 0.001 || self.plasticity < 0.001 {
            return;
        }
        self.lifetime_updates = self.lifetime_updates.saturating_add(1);

        // Temporal credit: compare the real outcome with what this brain
        // expected. Positive surprise strengthens recently active synapses;
        // an outcome worse than expected weakens them even if it is still
        // nominally "good".
        let reward = reward.clamp(-2.0, 2.0);
        let prediction_error = reward - self.expected_reward;
        self.prediction_error = prediction_error;
        self.expected_reward =
            (self.expected_reward + 0.12 * prediction_error).clamp(-1.5, 1.5);

        // Habituation: repeated rewards lose potency but sensitivity never
        // drops below 30%, so an agent can always adapt.
        self.habituation = (self.habituation * 0.992
            + 0.018 * reward.abs().min(1.5))
        .min(0.85);
        let sensitivity = 1.0 - 0.70 * self.habituation;

        // Intrinsic curiosity: in a novel state an unexpected outcome teaches
        // slightly more. The bonus is derived from the genuine prediction
        // error, so it cannot manufacture a reward on its own.
        let curiosity =
            0.08 * self.novelty.clamp(0.0, 1.0) * prediction_error.abs();
        let direction = if prediction_error >= 0.0 { 1.0 } else { -1.0 };
        let effective_error = (prediction_error + curiosity * direction).clamp(-1.7, 1.7);

        // Dopamine-like global signal. Surprise raises it quickly, it decays
        // slowly, and it scales the learning rate rather than the reward.
        let surprise = prediction_error.abs().clamp(0.0, 2.0);
        self.dopamine = (self.dopamine * 0.90 + 0.10 * (0.35 + 1.25 * surprise))
            .clamp(0.0, 2.0);
        let learning_rate = self.plasticity * sensitivity * (0.45 + 0.85 * self.dopamine);

        if let Some(rnn) = self.recurrent.as_mut() {
            // The recurrent brain owns its 512 plastic synapses and eligibility
            // traces. It receives the same prediction error as NEAT.
            rnn.learn(effective_error, learning_rate);
        } else {
            for (i, c) in self.connections.iter_mut().enumerate() {
                if !c.enabled {
                    continue;
                }
                let delta = effective_error * learning_rate * self.eligibility[i] * 0.32;
                // Decay is a homeostatic brake against runaway loops and keeps
                // the weight distribution from pinning at ±MAX_WEIGHT.
                let next = (c.weight * WEIGHT_DECAY + delta).clamp(-MAX_WEIGHT, MAX_WEIGHT);
                c.weight = if next.is_finite() { next } else { 0.0 };
            }
            // Eligibility fades after being consumed, but a little remains so
            // an outcome a few ticks later can still claim recent actions.
            for e in &mut self.eligibility {
                *e *= 0.5;
            }
        }

        // Competence only rises on genuinely positive outcomes and decays on
        // bad ones; it is bounded and drives exploration down.
        let outcome = reward.clamp(-1.0, 1.0);
        self.competence = (self.competence * 0.995 + 0.01 * outcome).clamp(0.0, 1.0);

        // Periodic sanitation keeps long runs finite and bounded. This is
        // cheap: it runs once per 64 reward updates.
        if self.lifetime_updates % 64 == 0 {
            for c in &mut self.connections {
                c.weight = if c.weight.is_finite() {
                    c.weight.clamp(-MAX_WEIGHT, MAX_WEIGHT)
                } else {
                    0.0
                };
            }
            for node in self.nodes.iter_mut().skip(NUM_INPUTS) {
                node.bias = if node.bias.is_finite() {
                    node.bias.clamp(-2.5, 2.5)
                } else {
                    0.0
                };
            }
        }
    }

    /// Running reward expectation. Children inherit most of it, which gives
    /// them a better-informed starting point than a random newborn.
    pub fn skill_score(&self) -> f32 {
        self.expected_reward.clamp(-1.0, 1.0)
    }

    /// Current reward sensitivity after habituation, exposed for telemetry
    /// and tests.
    pub fn reward_sensitivity(&self) -> f32 {
        1.0 - 0.70 * self.habituation
    }

    pub fn offspring_mutated<R: Rng>(&self, rng: &mut R) -> Self {
        self.offspring_mutated_scaled(rng, 1.0)
    }

    /// Birth mutation with the lineage's heritable mutation pressure. The
    /// scale comes from `BeingGenome::mutation_scale`, so body and brain
    /// evolvability stay coupled.
    pub fn offspring_mutated_scaled<R: Rng>(&self, rng: &mut R, scale: f32) -> Self {
        let scale = scale.clamp(0.25, 3.0);
        let p = |base: f32| ((base * scale).clamp(0.0, 0.90)) as f64;
        let mut child = self.clone();
        child.act.fill(0.0);
        child.prev_act.fill(0.0);
        child.eligibility.fill(0.0);
        child.lifetime_updates = 0;
        child.world_model = self.world_model.inherit();
        child.pending_intrinsic = 0.0;

        // Meta-learning: a child keeps most of its parent's reward expectation
        // and competence, so it starts with a useful prior instead of random
        // confidence. The values are deliberately discounted and bounded.
        child.expected_reward = (self.expected_reward * 0.75).clamp(-1.0, 1.0);
        child.prediction_error = 0.0;
        child.dopamine = (self.dopamine * 0.35).clamp(0.0, 1.0);
        child.habituation = (self.habituation * 0.30).clamp(0.0, 0.4);
        child.competence = (self.competence * 0.50).clamp(0.0, 0.75);
        child.exploration = (self.exploration + 0.06).clamp(0.04, 0.22);
        child.novelty = 0.0;
        child.rng_state = (self.rng_state
            ^ rng.gen::<u64>()
            ^ 0xA24B_AED4_963E_E407)
            | 1;

        // Recurrent lineages inherit the genome, reset the phenotype and mutate
        // the bit-packed genes. Nothing from the NEAT path is touched.
        if let Some(mind) = self.recurrent.as_deref() {
            child.recurrent = Some(Box::new(
                mind.mutated(rng, RECURRENT_MUTATION_RATE * scale),
            ));
            child.rebuild_eval_order();
            return child;
        }

        if rng.gen_bool(p(0.15)) {
            child.plasticity = (child.plasticity + rng.gen_range(-0.015..0.015)).clamp(0.005, 0.15);
        }
        if rng.gen_bool(p(0.10)) {
            child.trace_decay = (child.trace_decay + rng.gen_range(-0.05..0.05)).clamp(0.55, 0.97);
        }
        for node in child.nodes.iter_mut().skip(NUM_INPUTS) {
            if rng.gen_bool(p(0.18)) {
                node.bias = (node.bias + rng.gen_range(-0.22..0.22)).clamp(-2.5, 2.5);
            }
        }
        for c in &mut child.connections {
            if rng.gen_bool(p(0.25)) {
                if rng.gen_bool(p(0.06)) {
                    c.weight = rng.gen_range(-2.0..2.0);
                } else {
                    c.weight = (c.weight + rng.gen_range(-0.32..0.32)).clamp(-4.0, 4.0);
                }
            }
            if rng.gen_bool(p(0.02)) {
                c.enabled = !c.enabled;
            }
        }

        if rng.gen_bool(p(0.12)) && child.connections.len() < MAX_CONNECTIONS {
            let n_nodes = child.nodes.len();
            let from = rng.gen_range(0..n_nodes) as u16;
            let to = rng.gen_range(NUM_INPUTS..n_nodes) as u16;
            if from != to
                && !child
                    .connections
                    .iter()
                    .any(|c| c.from == from && c.to == to)
            {
                child.connections.push(ConnectionGene {
                    from,
                    to,
                    weight: rng.gen_range(-1.2..1.2),
                    enabled: true,
                });
            }
        }

        let hidden_count = child.hidden_count();
        if hidden_count < MAX_HIDDEN
            && child.connections.len() + 2 <= MAX_CONNECTIONS
            && rng.gen_bool(p(0.045))
            && !child.connections.is_empty()
        {
            let c_idx = rng.gen_range(0..child.connections.len());
            if child.connections[c_idx].enabled {
                let from = child.connections[c_idx].from;
                let to = child.connections[c_idx].to;
                let old_w = child.connections[c_idx].weight;
                let l_from = child.nodes[from as usize].layer;
                let l_to = child.nodes[to as usize].layer;
                if (l_to - l_from).abs() > 0.04 {
                    child.connections[c_idx].enabled = false;
                    let new_id = child.nodes.len() as u16;
                    let new_layer = ((l_from + l_to) * 0.5).clamp(0.08, 0.92);
                    child.nodes.push(NodeGene {
                        kind: NodeKind::Hidden,
                        layer: new_layer,
                        bias: 0.0,
                    });
                    child.connections.push(ConnectionGene {
                        from,
                        to: new_id,
                        weight: 1.0,
                        enabled: true,
                    });
                    child.connections.push(ConnectionGene {
                        from: new_id,
                        to,
                        weight: old_w,
                        enabled: true,
                    });
                }
            }
        }

        child.rebuild_eval_order();
        child
    }

    pub fn hidden_count(&self) -> usize {
        if self.is_recurrent() {
            RNN_HIDDEN
        } else {
            self.nodes.len().saturating_sub(NUM_INPUTS + NUM_OUTPUTS)
        }
    }

    pub fn active_connection_count(&self) -> usize {
        if self.is_recurrent() {
            RNN_GENOME
        } else {
            self.connections.iter().filter(|c| c.enabled).count()
        }
    }

    pub fn complexity_score(&self) -> f32 {
        if self.is_recurrent() {
            // The recurrent brain has far more units but a fixed, cheap pass.
            // Report a complexity comparable to a mature NEAT brain so the
            // two architectures are not ranked by raw neuron count alone.
            RNN_HIDDEN as f32 * 0.06 + RNN_GENOME as f32 * 0.02
        } else {
            self.hidden_count() as f32 * 2.0 + self.active_connection_count() as f32 * 0.05
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::defs;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn fixed_inputs(value: f32) -> [f32; NUM_INPUTS] {
        [value; NUM_INPUTS]
    }

    #[test]
    fn prediction_error_drives_weights_in_the_correct_direction() {
        let mut rng = StdRng::seed_from_u64(11);
        let brain = NeuralBrain::new_minimal(&mut rng);
        let mut up = brain.clone();
        let _ = up.forward(&fixed_inputs(0.5));

        let candidate = (0..up.connections.len()).find(|&i| {
            up.connections[i].enabled
                && up.eligibility[i].abs() > 0.05
                && up.connections[i].weight.abs() < 3.0
        });
        let idx = candidate.expect("expected at least one plastic eligible synapse");
        let before = up.connections[idx].weight;
        let eligibility = up.eligibility[idx];

        // A better-than-expected outcome moves the synapse in the direction
        // its eligibility trace fired.
        let positive_reward = if eligibility > 0.0 { 0.8 } else { -0.8 };
        up.apply_reward(positive_reward);
        let after_positive = up.connections[idx].weight;
        assert!(
            (after_positive - before) * eligibility.signum() > 0.0,
            "positive surprise must move the weight with its eligibility"
        );

        // The same outcome, but now fully expected to be bad, is a negative
        // prediction error and must move the synapse the other way.
        let mut down = brain.clone();
        let _ = down.forward(&fixed_inputs(0.5));
        down.expected_reward = 1.0;
        let negative_reward = if eligibility > 0.0 { -0.5 } else { 0.5 };
        down.apply_reward(negative_reward);
        let after_negative = down.connections[idx].weight;
        assert!(
            (after_negative - before) * eligibility.signum() < 0.0,
            "worse-than-expected outcome must weaken the active synapse"
        );
    }

    #[test]
    fn reward_habituation_is_bounded_and_recovers_sensitivity() {
        let mut rng = StdRng::seed_from_u64(12);
        let mut brain = NeuralBrain::new_minimal(&mut rng);
        let inputs = fixed_inputs(0.5);
        for _ in 0..2_000 {
            let _ = brain.forward(&inputs);
            brain.apply_reward(1.0);
        }
        assert!(brain.habituation <= 0.85 + 1e-6);
        assert!(brain.reward_sensitivity() >= 0.30 - 1e-6);
        assert!(brain.habituation.is_finite());
        let saturated = brain.habituation;

        // More identical rewards cannot push habituation past its bound.
        for _ in 0..1_000 {
            let _ = brain.forward(&inputs);
            brain.apply_reward(1.0);
        }
        assert!(brain.habituation <= 0.85 + 1e-6);
        assert!((brain.habituation - saturated).abs() < 0.2);
    }

    #[test]
    fn novelty_raises_exploration_and_competence_suppresses_it() {
        let mut rng = StdRng::seed_from_u64(17);
        let mut brain = NeuralBrain::new_minimal(&mut rng);
        brain.exploration = 0.15;
        brain.novelty = 0.0;
        brain.competence = 0.0;
        let calm = brain.exploration_amplitude();

        brain.novelty = 1.0;
        let novel = brain.exploration_amplitude();
        assert!(
            novel > calm * 1.5,
            "novelty must raise exploration: calm {calm}, novel {novel}"
        );

        // Competence is a suppressor: the same novel state probes far less
        // once the agent has genuinely become good at the world.
        brain.competence = 1.0;
        let skilled = brain.exploration_amplitude();
        assert!(
            skilled < novel * 0.6,
            "competence must suppress exploration: novel {novel}, skilled {skilled}"
        );
        assert!(skilled >= 0.0 && skilled <= 0.30);
    }

    #[test]
    fn curiosity_signal_is_bounded_and_derived_from_the_world_model() {
        let mut rng = StdRng::seed_from_u64(19);
        let mut brain = NeuralBrain::new_minimal(&mut rng);
        assert_eq!(brain.curiosity(), 0.0);
        assert!(brain.learning_progress() == 0.0);
        for step in 0..600 {
            let mut inputs = fixed_inputs(0.4);
            inputs[3] = ((step as f32) * 0.2).sin() * 0.5 + 0.5;
            inputs[NUM_INPUTS - 1] = 0.4;
            let out = brain.forward(&inputs);
            brain.observe_world(&inputs, &out);
            let intrinsic = brain.take_intrinsic();
            assert!(intrinsic.is_finite());
            assert!((0.0..=crate::sim::curiosity::MAX_INTRINSIC + 1e-6).contains(&intrinsic));
            assert!((0.0..=1.0).contains(&brain.curiosity()));
            assert!((0.0..=1.0).contains(&brain.learning_progress()));
            assert!((0.0..=1.0).contains(&brain.uncertainty()));
        }
    }

    #[test]
    fn exploration_decays_without_collapsing_to_one_action() {
        let mut rng = StdRng::seed_from_u64(13);
        let mut brain = NeuralBrain::new_minimal(&mut rng);
        let started = brain.exploration;
        for _ in 0..800 {
            let _ = brain.forward(&fixed_inputs(0.5));
        }
        assert!(
            brain.exploration < started,
            "exploration must decay with experience"
        );
        assert!(
            brain.exploration >= MIN_EXPLORATION - 1e-6,
            "exploration must keep a small floor"
        );

        // Even a mature brain still reacts differently to genuinely
        // different situations instead of emitting one constant action.
        let mut actions = std::collections::HashSet::new();
        for step in 0..96 {
            let mut inputs = fixed_inputs(0.5);
            inputs[3] = ((step as f32) * 0.17).sin() * 0.5 + 0.5;
            inputs[5] = ((step as f32) * 0.31).cos() * 0.5 + 0.5;
            inputs[7] = ((step as f32) * 0.07).sin();
            inputs[31] = ((step as f32) * 0.11).cos() * 0.5 + 0.5;
            let out = brain.forward(&inputs);
            let mut best = 0usize;
            for k in 1..NUM_OUTPUTS {
                if out[k] > out[best] {
                    best = k;
                }
            }
            actions.insert(best);
        }
        assert!(
            actions.len() > 1,
            "decayed exploration must not collapse to a single action"
        );
    }

    #[test]
    fn weights_stay_finite_and_bounded_over_long_runs() {
        let mut rng = StdRng::seed_from_u64(14);
        let mut brain = NeuralBrain::new_minimal(&mut rng);
        for step in 0..6_000 {
            let mut inputs = fixed_inputs(0.5);
            inputs[1] = ((step as f32) * 0.01).sin() * 0.5 + 0.5;
            inputs[3] = ((step as f32) * 0.03).cos() * 0.5 + 0.5;
            inputs[31] = ((step as f32) * 0.005).sin() * 0.5 + 0.5;
            let _ = brain.forward(&inputs);
            // Alternate strongly good and bad outcomes so both the positive
            // and negative branches of the rule are exercised.
            let reward = if (step / 7) % 2 == 0 { 1.2 } else { -1.2 };
            brain.apply_reward(reward);
        }
        for connection in &brain.connections {
            assert!(connection.weight.is_finite());
            assert!(connection.weight.abs() <= MAX_WEIGHT + 1e-4);
        }
        for value in brain.act.iter().chain(brain.eligibility.iter()) {
            assert!(value.is_finite());
        }
        assert!(brain.expected_reward.is_finite());
        assert!(brain.dopamine.is_finite());
    }

    #[test]
    fn inherited_seeds_transfer_useful_skill() {
        let mut rng = StdRng::seed_from_u64(15);
        let mut parent = NeuralBrain::new_minimal(&mut rng);
        let inputs = fixed_inputs(0.5);

        // Learn a real positive outcome until the parent can predict it.
        for _ in 0..400 {
            let _ = parent.forward(&inputs);
            parent.apply_reward(0.6);
        }
        assert!(
            parent.skill_score() > 0.25,
            "parent should build a positive expectation, got {}",
            parent.skill_score()
        );

        let child = parent.offspring_mutated(&mut rng);
        let fresh = NeuralBrain::new_minimal(&mut rng);
        assert!(
            child.skill_score() > fresh.skill_score(),
            "child must inherit a better initial reward expectation"
        );
        // On the same familiar outcome, the child's prediction error is
        // smaller than a random newborn's, i.e. it starts better calibrated.
        let child_error = (0.6 - child.expected_reward).abs();
        let fresh_error = (0.6 - fresh.expected_reward).abs();
        assert!(child_error < fresh_error);
    }

    #[test]
    fn every_discovery_has_a_content_entry() {
        let content = defs::content();
        assert_eq!(content.tech.len(), Discovery::ALL.len());
        for discovery in Discovery::ALL {
            assert!(
                content.tech.contains(discovery.key()),
                "missing tech entry for {:?}",
                discovery
            );
            assert_eq!(
                Discovery::from_key(discovery.key()),
                Some(discovery),
                "key round trip failed for {:?}",
                discovery
            );
        }
    }

    #[test]
    fn prerequisite_masks_come_from_the_data_pack() {
        let content = defs::content();
        for discovery in Discovery::ALL {
            let entry = content.tech.get(discovery.key()).unwrap();
            let mut expected = 0u16;
            for prerequisite in &entry.prerequisites {
                expected |= Discovery::from_key(prerequisite).unwrap() as u16;
            }
            assert_eq!(
                discovery.prereq_mask(),
                expected,
                "prerequisite mask mismatch for {:?}",
                discovery
            );
        }
        assert_eq!(
            Discovery::Rocketry.prereq_mask(),
            (Discovery::Engineering as u16)
                | (Discovery::Computing as u16)
                | (Discovery::Chemistry as u16)
        );
        assert_eq!(Discovery::Fire.prereq_mask(), 0);
    }

    #[test]
    fn recurrent_brain_has_deep_capacity_and_bounded_actions() {
        let mut rng = StdRng::seed_from_u64(101);
        let mut brain = NeuralBrain::new_recurrent(&mut rng);
        assert!(brain.is_recurrent());
        assert_eq!(brain.hidden_count(), crate::sim::rnn_brain::HIDDEN);
        assert_eq!(
            brain.active_connection_count(),
            crate::sim::rnn_brain::GENOME_LEN
        );
        assert!(brain.complexity_score() > 20.0);
        for _ in 0..16 {
            let out = brain.forward(&[0.4; NUM_INPUTS]);
            for value in out {
                assert!(value.is_finite() && (-1.0..=1.0).contains(&value));
            }
        }
    }

    #[test]
    fn recurrent_brain_learns_during_lifetime() {
        let mut rng = StdRng::seed_from_u64(103);
        let mut brain = NeuralBrain::new_recurrent(&mut rng);
        let inputs = [0.3; NUM_INPUTS];
        let _ = brain.forward(&inputs);
        let before = brain.export_recurrent().expect("recurrent").weights;
        brain.apply_reward(1.0);
        let after = brain.export_recurrent().expect("recurrent").weights;
        let changed = before
            .iter()
            .zip(&after)
            .filter(|(a, b)| (*a - *b).abs() > 1e-7)
            .count();
        assert!(changed > 0, "at least one recurrent synapse must learn");
        assert!(brain.lifetime_updates >= 1);
    }

    #[test]
    fn recurrent_child_inherits_architecture_and_mutates_genome() {
        let mut rng = StdRng::seed_from_u64(107);
        let mut parent = NeuralBrain::new_recurrent(&mut rng);
        for _ in 0..8 {
            let _ = parent.forward(&[0.2; NUM_INPUTS]);
        }
        parent.apply_reward(0.7);
        let parent_hash = parent
            .recurrent_mind()
            .expect("recurrent")
            .genome()
            .hash();
        let child = parent.offspring_mutated(&mut rng);
        assert!(child.is_recurrent());
        let child_hash = child.recurrent_mind().expect("recurrent").genome().hash();
        assert_ne!(parent_hash, child_hash, "birth must mutate the genome");
        // The child starts with a fresh phenotype, not the parent's learned
        // weights: evolution stays Darwinian.
        let child_weights = child.export_recurrent().expect("recurrent").weights;
        let parent_weights = parent.export_recurrent().expect("recurrent").weights;
        assert!(
            child_weights
                .iter()
                .zip(&parent_weights)
                .any(|(a, b)| (a - b).abs() > 1e-6),
            "learned weights must not be inherited verbatim"
        );
    }

    #[test]
    fn heritable_mutation_pressure_scales_neural_drift() {
        let mut rng = StdRng::seed_from_u64(211);
        let neat = NeuralBrain::new_minimal(&mut rng);
        let counted = |children: Vec<NeuralBrain>| -> f32 {
            let mut changed = 0usize;
            let mut total = 0usize;
            for child in &children {
                for (a, b) in child.connections.iter().zip(&neat.connections) {
                    total += 1;
                    if (a.weight - b.weight).abs() > 1e-6 {
                        changed += 1;
                    }
                }
            }
            changed as f32 / total.max(1) as f32
        };
        let low: Vec<_> = (0..60)
            .map(|seed| {
                neat.offspring_mutated_scaled(&mut StdRng::seed_from_u64(seed), 0.25)
            })
            .collect();
        let high: Vec<_> = (0..60)
            .map(|seed| {
                neat.offspring_mutated_scaled(&mut StdRng::seed_from_u64(seed), 3.0)
            })
            .collect();
        assert!(
            counted(high) > counted(low) * 2.0,
            "higher mutation pressure must drift more synapses"
        );

        // A recurrent lineage uses the same pressure on its 512 genes.
        let rnn = NeuralBrain::new_recurrent(&mut StdRng::seed_from_u64(223));
        let parent_genes = rnn.recurrent_mind().unwrap().genome().genes().to_vec();
        let gene_drift = |children: Vec<NeuralBrain>| -> f32 {
            let mut changed = 0usize;
            let mut total = 0usize;
            for child in &children {
                let genes = child.recurrent_mind().unwrap().genome().genes();
                for (a, b) in genes.iter().zip(&parent_genes) {
                    total += 1;
                    if a != b {
                        changed += 1;
                    }
                }
            }
            changed as f32 / total.max(1) as f32
        };
        let low: Vec<_> = (0..60)
            .map(|seed| {
                rnn.offspring_mutated_scaled(&mut StdRng::seed_from_u64(seed), 0.25)
            })
            .collect();
        let high: Vec<_> = (0..60)
            .map(|seed| {
                rnn.offspring_mutated_scaled(&mut StdRng::seed_from_u64(seed), 3.0)
            })
            .collect();
        assert!(
            gene_drift(high) > gene_drift(low) * 2.0,
            "higher mutation pressure must mutate more recurrent genes"
        );
    }

    #[test]
    fn recurrent_export_rebuilds_the_same_mind() {
        let mut rng = StdRng::seed_from_u64(109);
        let mut brain = NeuralBrain::new_recurrent(&mut rng);
        for _ in 0..5 {
            let _ = brain.forward(&[0.1; NUM_INPUTS]);
        }
        brain.apply_reward(0.5);
        let export = brain.export_recurrent().expect("recurrent");
        let hash = brain.recurrent_mind().unwrap().genome().hash();
        let restored = NeuralBrain::from_recurrent_export(export).expect("valid export");
        assert!(restored.is_recurrent());
        assert_eq!(restored.recurrent_mind().unwrap().genome().hash(), hash);
        assert_eq!(restored.hidden_count(), brain.hidden_count());
    }
}
