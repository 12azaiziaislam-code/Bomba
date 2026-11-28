use rand::Rng;

pub const NUM_INPUTS: usize = 20;
pub const NUM_OUTPUTS: usize = 10;
pub const MAX_HIDDEN: usize = 20;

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
];

/// Real Discoveries earned individually via neural curiosity & experimentation (never scripted!).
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

    pub fn name(self) -> &'static str {
        match self {
            Discovery::Fire => "Fire",
            Discovery::FlintTools => "Flint Tools",
            Discovery::ShelterCraft => "Shelter Craft",
            Discovery::Agriculture => "Agriculture",
            Discovery::Herbalism => "Herbal Medicine",
            Discovery::Masonry => "Masonry",
            Discovery::Smelting => "Metallurgy",
            Discovery::Writing => "Writing",
            Discovery::Architecture => "Architecture",
            Discovery::Engineering => "Engineering",
            Discovery::Electricity => "Electricity",
            Discovery::Computing => "Computing",
            Discovery::Chemistry => "Chemistry",
            Discovery::Rocketry => "Rocketry",
        }
    }

    pub fn prereq_mask(self) -> u16 {
        match self {
            Discovery::Fire | Discovery::FlintTools => 0,
            Discovery::ShelterCraft => Discovery::FlintTools as u16,
            Discovery::Agriculture => (Discovery::Fire as u16) | (Discovery::FlintTools as u16),
            Discovery::Herbalism => Discovery::Fire as u16,
            Discovery::Masonry => (Discovery::ShelterCraft as u16) | (Discovery::FlintTools as u16),
            Discovery::Smelting => (Discovery::Fire as u16) | (Discovery::Masonry as u16),
            Discovery::Writing => Discovery::Agriculture as u16,
            Discovery::Architecture => (Discovery::Masonry as u16) | (Discovery::Smelting as u16),
            Discovery::Engineering => (Discovery::Smelting as u16) | (Discovery::Writing as u16),
            Discovery::Electricity => Discovery::Engineering as u16,
            Discovery::Computing => (Discovery::Electricity as u16) | (Discovery::Writing as u16),
            Discovery::Chemistry => (Discovery::Herbalism as u16) | (Discovery::Smelting as u16),
            Discovery::Rocketry => {
                (Discovery::Engineering as u16)
                    | (Discovery::Computing as u16)
                    | (Discovery::Chemistry as u16)
            }
        }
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

/// NEAT-inspired dynamic neural topology with recurrent memory and reward-modulated Hebbian plasticity.
#[derive(Clone, Debug)]
pub struct NeuralBrain {
    pub nodes: Vec<NodeGene>,
    pub connections: Vec<ConnectionGene>,
    eval_order: Vec<u16>,
    pub act: Vec<f32>,
    pub prev_act: Vec<f32>,
    pub plasticity: f32,
    pub lifetime_updates: u32,
}

impl NeuralBrain {
    pub fn new_minimal<R: Rng>(rng: &mut R) -> Self {
        let mut nodes = Vec::with_capacity(NUM_INPUTS + NUM_OUTPUTS + 4);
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
        for h in 0..2 {
            nodes.push(NodeGene {
                kind: NodeKind::Hidden,
                layer: 0.45 + 0.1 * h as f32,
                bias: rng.gen_range(-0.2..0.2),
            });
        }

        let mut connections = Vec::new();
        for inp in 0..NUM_INPUTS {
            for out_idx in 0..NUM_OUTPUTS {
                if rng.gen_bool(0.30) {
                    connections.push(ConnectionGene {
                        from: inp as u16,
                        to: (NUM_INPUTS + out_idx) as u16,
                        weight: rng.gen_range(-1.0..1.0),
                        enabled: true,
                    });
                }
            }
            for h in 0..2 {
                if rng.gen_bool(0.40) {
                    connections.push(ConnectionGene {
                        from: inp as u16,
                        to: (NUM_INPUTS + NUM_OUTPUTS + h) as u16,
                        weight: rng.gen_range(-1.0..1.0),
                        enabled: true,
                    });
                }
            }
        }
        for h in 0..2 {
            let h_id = (NUM_INPUTS + NUM_OUTPUTS + h) as u16;
            for out_idx in 0..NUM_OUTPUTS {
                connections.push(ConnectionGene {
                    from: h_id,
                    to: (NUM_INPUTS + out_idx) as u16,
                    weight: rng.gen_range(-0.9..0.9),
                    enabled: true,
                });
            }
        }

        // Gentle instinctive priors for foraging & curiosity (everything else evolves!)
        connections.push(ConnectionGene { from: 5, to: NUM_INPUTS as u16, weight: 0.9, enabled: true });
        connections.push(ConnectionGene { from: 4, to: (NUM_INPUTS + 1) as u16, weight: 0.8, enabled: true });
        connections.push(ConnectionGene {
            from: 12,
            to: NUM_INPUTS as u16,
            weight: rng.gen_range(0.6..1.2) * if rng.gen_bool(0.5) { 1.0 } else { -1.0 },
            enabled: true,
        });
        connections.push(ConnectionGene { from: 3, to: (NUM_INPUTS + 2) as u16, weight: 0.9, enabled: true });
        connections.push(ConnectionGene { from: 18, to: (NUM_INPUTS + 8) as u16, weight: 0.85, enabled: true });
        connections.push(ConnectionGene { from: 1, to: (NUM_INPUTS + 9) as u16, weight: 0.55, enabled: true });

        let n_len = nodes.len();
        let mut brain = Self {
            nodes,
            connections,
            eval_order: Vec::new(),
            act: vec![0.0; n_len],
            prev_act: vec![0.0; n_len],
            plasticity: rng.gen_range(0.015..0.065),
            lifetime_updates: 0,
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
    }

    pub fn forward(&mut self, inputs: &[f32; NUM_INPUTS]) -> [f32; NUM_OUTPUTS] {
        self.prev_act.copy_from_slice(&self.act);
        self.act[..NUM_INPUTS].copy_from_slice(inputs);

        for &nid in &self.eval_order {
            self.act[nid as usize] = self.nodes[nid as usize].bias;
        }

        for &nid in &self.eval_order {
            let dst_idx = nid as usize;
            let dst_layer = self.nodes[dst_idx].layer;
            let mut sum = self.nodes[dst_idx].bias;
            for c in &self.connections {
                if c.enabled && c.to == nid {
                    let src_idx = c.from as usize;
                    let val = if self.nodes[src_idx].layer < dst_layer {
                        self.act[src_idx]
                    } else {
                        self.prev_act[src_idx]
                    };
                    sum += val * c.weight;
                }
            }
            self.act[dst_idx] = sum.clamp(-8.0, 8.0).tanh();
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
        for c in &mut self.connections {
            if !c.enabled {
                continue;
            }
            let pre = self.act[c.from as usize];
            let post = self.act[c.to as usize];
            let delta = r * pre * post;
            if delta.abs() > 1e-5 {
                c.weight = (c.weight + delta).clamp(-4.0, 4.0);
            }
        }
        self.lifetime_updates = self.lifetime_updates.saturating_add(1);
    }

    pub fn offspring_mutated<R: Rng>(&self, rng: &mut R) -> Self {
        let mut child = self.clone();
        child.act.fill(0.0);
        child.prev_act.fill(0.0);
        child.lifetime_updates = 0;

        if rng.gen_bool(0.15) {
            child.plasticity = (child.plasticity + rng.gen_range(-0.015..0.015)).clamp(0.005, 0.15);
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

        if rng.gen_bool(0.12) && child.connections.len() < 180 {
            let n_nodes = child.nodes.len();
            let from = rng.gen_range(0..n_nodes) as u16;
            let to = rng.gen_range(NUM_INPUTS..n_nodes) as u16;
            if !child.connections.iter().any(|c| c.from == from && c.to == to) {
                child.connections.push(ConnectionGene {
                    from,
                    to,
                    weight: rng.gen_range(-1.2..1.2),
                    enabled: true,
                });
            }
        }

        let hidden_count = child.hidden_count();
        if hidden_count < MAX_HIDDEN && rng.gen_bool(0.045) && !child.connections.is_empty() {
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
                    child.connections.push(ConnectionGene { from, to: new_id, weight: 1.0, enabled: true });
                    child.connections.push(ConnectionGene { from: new_id, to, weight: old_w, enabled: true });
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
        self.hidden_count() as f32 * 2.5 + self.active_connection_count() as f32 * 0.25
    }
}
