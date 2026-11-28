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

#[derive(Clone, Debug)]
pub struct NodeGene {
    pub kind: NodeKind,
    pub layer: f32,
    pub bias: f32,
}

#[derive(Clone, Debug)]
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
        };
        brain.rebuild_eval_order();
        brain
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

        for &nid in &self.eval_order {
            let dst = nid as usize;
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
        out
    }

    pub fn apply_reward(&mut self, reward: f32) {
        if reward.abs() < 0.001 || self.plasticity < 0.001 {
            return;
        }
        let r = reward.clamp(-1.0, 1.0) * self.plasticity;
        for (i, c) in self.connections.iter_mut().enumerate() {
            if !c.enabled {
                continue;
            }
            let delta = r * self.eligibility[i] * 0.35;
            if delta.abs() > 1e-6 {
                c.weight = (c.weight + delta).clamp(-4.0, 4.0);
            }
        }
        for e in &mut self.eligibility {
            *e *= 0.35;
        }
        self.lifetime_updates = self.lifetime_updates.saturating_add(1);
    }

    pub fn offspring_mutated<R: Rng>(&self, rng: &mut R) -> Self {
        let mut child = self.clone();
        child.act.fill(0.0);
        child.prev_act.fill(0.0);
        child.eligibility.fill(0.0);
        child.lifetime_updates = 0;

        if rng.gen_bool(0.15) {
            child.plasticity = (child.plasticity + rng.gen_range(-0.015..0.015)).clamp(0.005, 0.15);
        }
        if rng.gen_bool(0.10) {
            child.trace_decay = (child.trace_decay + rng.gen_range(-0.05..0.05)).clamp(0.55, 0.97);
        }
        for node in child.nodes.iter_mut().skip(NUM_INPUTS) {
            if rng.gen_bool(0.18) {
                node.bias = (node.bias + rng.gen_range(-0.22..0.22)).clamp(-2.5, 2.5);
            }
        }
        for c in &mut child.connections {
            if rng.gen_bool(0.25) {
                if rng.gen_bool(0.06) {
                    c.weight = rng.gen_range(-2.0..2.0);
                } else {
                    c.weight = (c.weight + rng.gen_range(-0.32..0.32)).clamp(-4.0, 4.0);
                }
            }
            if rng.gen_bool(0.02) {
                c.enabled = !c.enabled;
            }
        }

        if rng.gen_bool(0.12) && child.connections.len() < MAX_CONNECTIONS {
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
            && rng.gen_bool(0.045)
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
        self.nodes.len().saturating_sub(NUM_INPUTS + NUM_OUTPUTS)
    }

    pub fn active_connection_count(&self) -> usize {
        self.connections.iter().filter(|c| c.enabled).count()
    }

    pub fn complexity_score(&self) -> f32 {
        self.hidden_count() as f32 * 2.0 + self.active_connection_count() as f32 * 0.05
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::defs;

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
}
