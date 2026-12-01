//! Physical infrastructure and transport for the civilization layer.
//!
//! The subsystem intentionally keeps the network model small enough to run
//! alongside the full simulation every tick:
//!
//! * road, water, sewer, power and telecom networks are explicit graphs;
//! * links have a capacity, an age/condition and a maintenance cost;
//! * utilities use a bounded path-augmentation flow solver;
//! * roads carry traffic and are used by era-gated transport modes;
//! * ports and rail depots unlock sea/rail transport as technology allows.
//!
//! Buildings are connected to their settlement hub through physical links.
//! Coverage is therefore an output of the graph rather than a global flag:
//! destroying or neglecting a link immediately reduces service.

use crate::sim::civilization::{BuildingKind, TechEra, Tribe};
use crate::sim::planet::{
    CrossingPolicy, Planet, RoadSurface, GRID_H, GRID_W, SETTLEMENT_PAVING_PER_TICK,
};
use crate::sim::tech::TechId;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};

/// Hard bounds keep a runaway save or a pathological auto-builder bounded.
pub const MAX_NODES: usize = 8_192;
pub const MAX_LINKS: usize = 32_768;
pub const MAX_NODES_PER_TRIBE: usize = 192;
pub const MAX_LINKS_PER_TRIBE: usize = 768;

/// Number of service networks tracked per node.
pub const NET_COUNT: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NetworkKind {
    Road = 0,
    Water = 1,
    Sewer = 2,
    Power = 3,
    Telecom = 4,
    Sea = 5,
}

impl NetworkKind {
    pub const ALL: [NetworkKind; NET_COUNT] = [
        NetworkKind::Road,
        NetworkKind::Water,
        NetworkKind::Sewer,
        NetworkKind::Power,
        NetworkKind::Telecom,
        NetworkKind::Sea,
    ];

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            NetworkKind::Road => "Road",
            NetworkKind::Water => "Water",
            NetworkKind::Sewer => "Sewer",
            NetworkKind::Power => "Power",
            NetworkKind::Telecom => "Telecom",
            NetworkKind::Sea => "Sea",
        }
    }

    /// Utilities whose flow is capacity-limited. Sea is a connectivity layer.
    pub fn is_utility(self) -> bool {
        matches!(
            self,
            NetworkKind::Water | NetworkKind::Sewer | NetworkKind::Power | NetworkKind::Telecom
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeKind {
    Settlement,
    Home,
    Farm,
    Clinic,
    Academy,
    Workshop,
    Market,
    Lab,
    Launchpad,
    Waterworks,
    PowerPlant,
    TelecomTower,
    Port,
    RailDepot,
}

impl NodeKind {
    pub fn from_building(kind: BuildingKind) -> Self {
        match kind {
            BuildingKind::Hearth | BuildingKind::Hut | BuildingKind::House
            | BuildingKind::Estate => NodeKind::Home,
            BuildingKind::FarmPlot | BuildingKind::Barn => NodeKind::Farm,
            BuildingKind::Clinic => NodeKind::Clinic,
            BuildingKind::Academy => NodeKind::Academy,
            BuildingKind::Workshop => NodeKind::Workshop,
            BuildingKind::Market => NodeKind::Market,
            BuildingKind::Lab => NodeKind::Lab,
            BuildingKind::Launchpad => NodeKind::Launchpad,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            NodeKind::Settlement => "Settlement",
            NodeKind::Home => "Home",
            NodeKind::Farm => "Farm",
            NodeKind::Clinic => "Clinic",
            NodeKind::Academy => "Academy",
            NodeKind::Workshop => "Workshop",
            NodeKind::Market => "Market",
            NodeKind::Lab => "Lab",
            NodeKind::Launchpad => "Launchpad",
            NodeKind::Waterworks => "Waterworks",
            NodeKind::PowerPlant => "Power plant",
            NodeKind::TelecomTower => "Telecom tower",
            NodeKind::Port => "Port",
            NodeKind::RailDepot => "Rail depot",
        }
    }

    /// A node represents a constructed building (as opposed to a settlement
    /// hub or a utility source).
    pub fn is_building(self) -> bool {
        !matches!(
            self,
            NodeKind::Settlement
                | NodeKind::Waterworks
                | NodeKind::PowerPlant
                | NodeKind::TelecomTower
                | NodeKind::Port
                | NodeKind::RailDepot
        )
    }

    /// Demand per network: road, water, sewer, power, telecom, sea.
    pub fn demand(self) -> [f32; NET_COUNT] {
        match self {
            NodeKind::Settlement => [0.0; NET_COUNT],
            NodeKind::Home => [1.0, 0.8, 0.35, 0.15, 0.10, 0.0],
            NodeKind::Farm => [1.0, 0.6, 0.05, 0.05, 0.02, 0.0],
            NodeKind::Clinic => [1.0, 0.7, 0.6, 0.4, 0.2, 0.0],
            NodeKind::Academy => [1.0, 0.5, 0.2, 0.3, 0.5, 0.0],
            NodeKind::Workshop => [1.0, 0.4, 0.2, 1.2, 0.3, 0.0],
            NodeKind::Market => [1.0, 0.4, 0.2, 0.2, 0.6, 0.0],
            NodeKind::Lab => [1.0, 0.5, 0.3, 1.5, 0.8, 0.0],
            NodeKind::Launchpad => [1.0, 0.5, 0.2, 1.8, 0.5, 0.0],
            NodeKind::Waterworks => [0.5, 0.0, 0.0, 0.2, 0.1, 0.0],
            NodeKind::PowerPlant => [0.5, 0.6, 0.0, 0.0, 0.1, 0.0],
            NodeKind::TelecomTower => [0.2, 0.1, 0.0, 0.3, 0.0, 0.0],
            NodeKind::Port => [0.0; NET_COUNT],
            NodeKind::RailDepot => [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Utility supply per network. Values are scaled by era when the source
    /// node is created (see [`InfrastructureSystem::sync_tribe`]).
    pub fn supply(self) -> [f32; NET_COUNT] {
        let mut s = [0.0; NET_COUNT];
        match self {
            NodeKind::Waterworks => {
                s[NetworkKind::Water.index()] = 10.0;
                s[NetworkKind::Sewer.index()] = 6.0;
            }
            NodeKind::PowerPlant => s[NetworkKind::Power.index()] = 12.0,
            NodeKind::TelecomTower => s[NetworkKind::Telecom.index()] = 8.0,
            NodeKind::Port => s[NetworkKind::Sea.index()] = 1.0,
            _ => {}
        }
        s
    }

    fn source_offset(self) -> (f32, f32) {
        match self {
            NodeKind::Waterworks => (-6.0, -6.0),
            NodeKind::PowerPlant => (6.0, -6.0),
            NodeKind::TelecomTower => (-7.0, 5.0),
            NodeKind::Port => (8.0, 7.0),
            NodeKind::RailDepot => (-9.0, 0.0),
            _ => (0.0, 0.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkKind {
    DirtRoad,
    PavedRoad,
    Rail,
    Aqueduct,
    SewerPipe,
    PowerLine,
    TelecomCable,
    SeaLane,
}

impl LinkKind {
    pub fn name(self) -> &'static str {
        match self {
            LinkKind::DirtRoad => "Dirt road",
            LinkKind::PavedRoad => "Paved road",
            LinkKind::Rail => "Rail",
            LinkKind::Aqueduct => "Aqueduct",
            LinkKind::SewerPipe => "Sewer pipe",
            LinkKind::PowerLine => "Power line",
            LinkKind::TelecomCable => "Telecom cable",
            LinkKind::SeaLane => "Sea lane",
        }
    }

    pub fn network(self) -> NetworkKind {
        match self {
            LinkKind::DirtRoad | LinkKind::PavedRoad | LinkKind::Rail => NetworkKind::Road,
            LinkKind::Aqueduct => NetworkKind::Water,
            LinkKind::SewerPipe => NetworkKind::Sewer,
            LinkKind::PowerLine => NetworkKind::Power,
            LinkKind::TelecomCable => NetworkKind::Telecom,
            LinkKind::SeaLane => NetworkKind::Sea,
        }
    }

    pub fn base_capacity(self) -> f32 {
        match self {
            LinkKind::DirtRoad => 24.0,
            LinkKind::PavedRoad => 90.0,
            LinkKind::Rail => 240.0,
            LinkKind::Aqueduct => 12.0,
            LinkKind::SewerPipe => 10.0,
            LinkKind::PowerLine => 20.0,
            LinkKind::TelecomCable => 30.0,
            LinkKind::SeaLane => 140.0,
        }
    }

    pub fn cost_per_tile(self) -> f32 {
        match self {
            LinkKind::DirtRoad => 0.12,
            LinkKind::PavedRoad => 0.55,
            LinkKind::Rail => 1.20,
            LinkKind::Aqueduct => 0.40,
            LinkKind::SewerPipe => 0.35,
            LinkKind::PowerLine => 0.30,
            LinkKind::TelecomCable => 0.28,
            LinkKind::SeaLane => 0.05,
        }
    }

    pub fn repair_cost_per_tile(self) -> f32 {
        self.cost_per_tile() * 0.35
    }

    pub fn build_days_per_tile(self) -> f32 {
        match self {
            LinkKind::DirtRoad => 0.30,
            LinkKind::PavedRoad => 0.70,
            LinkKind::Rail => 1.30,
            LinkKind::Aqueduct => 0.80,
            LinkKind::SewerPipe => 0.60,
            LinkKind::PowerLine => 0.45,
            LinkKind::TelecomCable => 0.40,
            LinkKind::SeaLane => 0.10,
        }
    }

    pub fn repair_days_per_tile(self) -> f32 {
        self.build_days_per_tile() * 0.45
    }

    pub fn wear_per_day(self) -> f32 {
        match self {
            LinkKind::DirtRoad => 0.020,
            LinkKind::PavedRoad => 0.010,
            LinkKind::Rail => 0.007,
            LinkKind::Aqueduct => 0.009,
            LinkKind::SewerPipe => 0.012,
            LinkKind::PowerLine => 0.008,
            LinkKind::TelecomCable => 0.006,
            LinkKind::SeaLane => 0.002,
        }
    }

    pub fn min_era(self) -> TechEra {
        match self {
            LinkKind::DirtRoad => TechEra::StoneAndFire,
            LinkKind::PavedRoad => TechEra::Metallurgy,
            LinkKind::Rail => TechEra::Engineering,
            LinkKind::Aqueduct => TechEra::Agriculture,
            LinkKind::SewerPipe => TechEra::Medicine,
            LinkKind::PowerLine => TechEra::Metallurgy,
            LinkKind::TelecomCable => TechEra::WritingAndSchools,
            LinkKind::SeaLane => TechEra::Agriculture,
        }
    }

    /// Road surface used for newly built building links and inter-settlement
    /// roads in this era. Rails remain separate depots.
    pub fn road_for_era(era: TechEra) -> LinkKind {
        if era >= TechEra::Metallurgy {
            LinkKind::PavedRoad
        } else {
            LinkKind::DirtRoad
        }
    }

    pub fn utility_for(net: NetworkKind) -> Option<LinkKind> {
        match net {
            NetworkKind::Water => Some(LinkKind::Aqueduct),
            NetworkKind::Sewer => Some(LinkKind::SewerPipe),
            NetworkKind::Power => Some(LinkKind::PowerLine),
            NetworkKind::Telecom => Some(LinkKind::TelecomCable),
            _ => None,
        }
    }

    pub fn allows(self, mode: TransportMode) -> bool {
        match self {
            LinkKind::DirtRoad | LinkKind::PavedRoad => matches!(
                mode,
                TransportMode::Foot
                    | TransportMode::PackHorse
                    | TransportMode::Cart
                    | TransportMode::Truck
            ),
            LinkKind::Rail => mode == TransportMode::Rail,
            LinkKind::SeaLane => mode == TransportMode::Boat,
            _ => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransportMode {
    Foot,
    PackHorse,
    Cart,
    Boat,
    Rail,
    Truck,
}

impl TransportMode {
    pub const ALL: [TransportMode; 6] = [
        TransportMode::Foot,
        TransportMode::PackHorse,
        TransportMode::Cart,
        TransportMode::Boat,
        TransportMode::Rail,
        TransportMode::Truck,
    ];

    pub fn name(self) -> &'static str {
        match self {
            TransportMode::Foot => "On foot",
            TransportMode::PackHorse => "Horse / pack animal",
            TransportMode::Cart => "Ox cart",
            TransportMode::Boat => "River / coastal boat",
            TransportMode::Rail => "Rail",
            TransportMode::Truck => "Motor truck",
        }
    }

    /// Tech gates for vehicles. This is the single source of truth used by the
    /// UI, the economy and tests.
    pub fn available(self, era: TechEra) -> bool {
        match self {
            TransportMode::Foot => true,
            TransportMode::PackHorse => era >= TechEra::Agriculture,
            TransportMode::Cart => era >= TechEra::Metallurgy,
            TransportMode::Boat => era >= TechEra::Agriculture,
            TransportMode::Rail => era >= TechEra::Engineering,
            TransportMode::Truck => era >= TechEra::Computing,
        }
    }

    /// Cargo units carried per trip.
    pub fn capacity(self) -> f32 {
        match self {
            TransportMode::Foot => 0.4,
            TransportMode::PackHorse => 2.0,
            TransportMode::Cart => 8.0,
            TransportMode::Boat => 30.0,
            TransportMode::Rail => 120.0,
            TransportMode::Truck => 16.0,
        }
    }

    /// Base speed in tiles per simulated day before link quality is applied.
    pub fn speed(self) -> f32 {
        match self {
            TransportMode::Foot => 6.0,
            TransportMode::PackHorse => 10.0,
            TransportMode::Cart => 14.0,
            TransportMode::Boat => 12.0,
            TransportMode::Rail => 42.0,
            TransportMode::Truck => 22.0,
        }
    }

    /// Wealth cost per tile travelled (before route congestion).
    pub fn cost_per_tile(self) -> f32 {
        match self {
            TransportMode::Foot => 0.002,
            TransportMode::PackHorse => 0.006,
            TransportMode::Cart => 0.010,
            TransportMode::Boat => 0.008,
            TransportMode::Rail => 0.004,
            TransportMode::Truck => 0.020,
        }
    }
}

/// Returns the transport modes unlocked at `era`, cheapest/slowest first.
pub fn available_modes(era: TechEra) -> Vec<TransportMode> {
    TransportMode::ALL
        .iter()
        .copied()
        .filter(|m| m.available(era))
        .collect()
}

#[derive(Clone, Copy, Debug, Default)]
pub struct VehicleFleet {
    pub tribe_id: u32,
    pub foot: u32,
    pub horses: u32,
    pub carts: u32,
    pub boats: u32,
    pub trains: u32,
    pub trucks: u32,
}

impl VehicleFleet {
    /// Derive a plausible fleet from era, population and physical terminals.
    pub fn for_era(
        tribe_id: u32,
        era: TechEra,
        population: usize,
        has_port: bool,
        has_rail: bool,
    ) -> Self {
        let pop = population.max(1) as u32;
        Self {
            tribe_id,
            foot: pop,
            horses: if era >= TechEra::Agriculture {
                (pop / 8).max(1)
            } else {
                0
            },
            carts: if era >= TechEra::Metallurgy {
                (pop / 20).max(1)
            } else {
                0
            },
            boats: if era >= TechEra::Agriculture && has_port {
                (pop / 60).clamp(1, 8)
            } else {
                0
            },
            trains: if era >= TechEra::Engineering && has_rail {
                (pop / 150).clamp(1, 4)
            } else {
                0
            },
            trucks: if era >= TechEra::Computing {
                (pop / 40).max(1)
            } else {
                0
            },
        }
    }

    /// Remove every vehicle the tribe has not actually invented. `mask` uses
    /// the bits of `transport_tech::HaulStage`.
    pub fn restrict_to_known(&mut self, mask: u16) {
        use crate::sim::transport_tech::HaulStage;
        if mask & HaulStage::PackAnimal.bit() == 0 {
            self.horses = 0;
        }
        if mask & HaulStage::Cart.bit() == 0 {
            self.carts = 0;
        }
        if mask & HaulStage::Boat.bit() == 0 {
            self.boats = 0;
        }
        if mask & HaulStage::Rail.bit() == 0 {
            self.trains = 0;
        }
        if mask & HaulStage::Truck.bit() == 0 {
            self.trucks = 0;
        }
    }

    pub fn count(&self, mode: TransportMode) -> u32 {
        match mode {
            TransportMode::Foot => self.foot,
            TransportMode::PackHorse => self.horses,
            TransportMode::Cart => self.carts,
            TransportMode::Boat => self.boats,
            TransportMode::Rail => self.trains,
            TransportMode::Truck => self.trucks,
        }
    }

    pub fn has(&self, mode: TransportMode) -> bool {
        self.count(mode) > 0
    }

    pub fn total_capacity(&self) -> f32 {
        TransportMode::ALL
            .iter()
            .map(|&m| self.count(m) as f32 * m.capacity())
            .sum()
    }
}

#[derive(Clone, Debug)]
pub struct InfraNode {
    pub id: u32,
    pub tribe_id: u32,
    pub kind: NodeKind,
    pub x: f32,
    pub y: f32,
    pub building_id: Option<u32>,
    pub demand: [f32; NET_COUNT],
    pub supply: [f32; NET_COUNT],
    pub service: [f32; NET_COUNT],
    pub connected: [bool; NET_COUNT],
    pub rail_connected: bool,
}

#[derive(Clone, Debug)]
pub struct InfraLink {
    pub id: u32,
    pub tribe_id: u32,
    pub kind: LinkKind,
    pub a: u32,
    pub b: u32,
    pub length: f32,
    pub capacity: f32,
    /// Units moved this tick on the link's own network (traffic for roads).
    pub flow: f32,
    /// 1.0 = new, 0.0 = collapsed.
    pub condition: f32,
    /// Construction progress 0..1. Completed links are active.
    pub progress: f32,
    pub active: bool,
    pub built_year: f64,
}

impl InfraLink {
    pub fn is_complete(&self) -> bool {
        self.progress >= 0.999
    }

    pub fn load(&self) -> f32 {
        (self.flow / self.capacity.max(1e-3)).clamp(0.0, 3.0)
    }

    pub fn congested(&self) -> bool {
        self.active && self.is_complete() && self.load() > 0.95
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ServiceCoverage {
    pub water: f32,
    pub sewer: f32,
    pub power: f32,
    pub telecom: f32,
    pub road: f32,
    pub rail: f32,
    pub port: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct InfraEffects {
    pub water_coverage: f32,
    pub sewer_coverage: f32,
    pub power_coverage: f32,
    pub telecom_coverage: f32,
    pub road_coverage: f32,
    pub rail_coverage: f32,
    pub port_coverage: f32,
    pub road_quality: f32,
    /// Multiplier on market supply / trade throughput.
    pub trade_multiplier: f32,
    /// Multiplier on healing/recovery.
    pub health_multiplier: f32,
    /// Multiplier on construction speed.
    pub construction_multiplier: f32,
    /// Logistics multiplier used by raids and future armies.
    pub conflict_mobility: f32,
    /// Multiplier on caravan speed.
    pub transport_speed: f32,
    /// Multiplier on transport money cost (lower is better).
    pub transport_cost: f32,
    pub maintenance_failures: u32,
}

impl Default for InfraEffects {
    fn default() -> Self {
        Self {
            water_coverage: 0.0,
            sewer_coverage: 0.0,
            power_coverage: 0.0,
            telecom_coverage: 0.0,
            road_coverage: 0.0,
            rail_coverage: 0.0,
            port_coverage: 0.0,
            road_quality: 0.0,
            trade_multiplier: 1.0,
            health_multiplier: 1.0,
            construction_multiplier: 1.0,
            conflict_mobility: 1.0,
            transport_speed: 1.0,
            transport_cost: 1.0,
            maintenance_failures: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct InfraStats {
    pub links_built: u64,
    pub links_failed: u64,
    pub link_upgrades: u64,
    pub maintenance_spent: f32,
    pub flow_units: f32,
    pub transport_trips: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransportEstimate {
    pub mode: TransportMode,
    pub days: f32,
    pub cost: f32,
    pub distance: f32,
}

pub struct InfrastructureSystem {
    pub nodes: Vec<InfraNode>,
    pub links: Vec<InfraLink>,
    pub fleets: BTreeMap<u32, VehicleFleet>,
    /// Transport stages each tribe has really invented (bit mask of
    /// `transport_tech::HaulStage`). Published by the civilization layer.
    pub transport_unlocked: BTreeMap<u32, u16>,
    pub effects: BTreeMap<u32, InfraEffects>,
    pub stats: InfraStats,
    pub log: VecDeque<String>,
    next_node_id: u32,
    next_link_id: u32,
    intertribe_cooldown: f32,
    /// Last observed (completed building count, era, completed tech mask) per
    /// tribe. Avoids rebuilding the node/link star every tick when nothing
    /// changed while still reacting when Electricity is researched.
    synced: BTreeMap<u32, (usize, TechEra, u64)>,
    seed: u64,
}

impl InfrastructureSystem {
    pub fn new(seed: u64) -> Self {
        Self {
            nodes: Vec::new(),
            links: Vec::new(),
            fleets: BTreeMap::new(),
            transport_unlocked: BTreeMap::new(),
            effects: BTreeMap::new(),
            stats: InfraStats::default(),
            log: VecDeque::with_capacity(40),
            next_node_id: 1,
            next_link_id: 1,
            intertribe_cooldown: 6.0,
            synced: BTreeMap::new(),
            seed,
        }
    }

    /// Replace the physical graph with a restored one. Derived data (coverage
    /// effects, per-tribe sync signatures) is cleared so the next `step`
    /// recomputes it exactly once against the restored nodes.
    pub(crate) fn restore_state(
        &mut self,
        nodes: Vec<InfraNode>,
        links: Vec<InfraLink>,
        fleets: BTreeMap<u32, VehicleFleet>,
        next_node_id: u32,
        next_link_id: u32,
    ) {
        let max_node = nodes.iter().map(|n| n.id).max().unwrap_or(0);
        let max_link = links.iter().map(|l| l.id).max().unwrap_or(0);
        self.nodes = nodes;
        self.links = links;
        self.fleets = fleets;
        self.next_node_id = next_node_id.max(max_node.saturating_add(1)).max(1);
        self.next_link_id = next_link_id.max(max_link.saturating_add(1)).max(1);
        self.effects.clear();
        self.synced.clear();
        self.stats = InfraStats::default();
        self.log.clear();
        self.intertribe_cooldown = 6.0;
    }

    pub fn node(&self, id: u32) -> Option<&InfraNode> {
        self.nodes.iter().find(|n| n.id == id)
    }

    pub(crate) fn next_node_id(&self) -> u32 {
        self.next_node_id
    }

    pub(crate) fn next_link_id(&self) -> u32 {
        self.next_link_id
    }

    pub fn link(&self, id: u32) -> Option<&InfraLink> {
        self.links.iter().find(|l| l.id == id)
    }

    pub fn link_mut(&mut self, id: u32) -> Option<&mut InfraLink> {
        self.links.iter_mut().find(|l| l.id == id)
    }

    pub fn fleet(&self, tribe_id: u32) -> Option<&VehicleFleet> {
        self.fleets.get(&tribe_id)
    }

    pub fn coverage_for(&self, tribe_id: u32) -> ServiceCoverage {
        self.compute_coverage(tribe_id)
    }

    pub fn effects_for(&self, tribe_id: u32) -> InfraEffects {
        self.effects
            .get(&tribe_id)
            .copied()
            .unwrap_or_else(InfraEffects::default)
    }

    fn push_log(&mut self, msg: String) {
        if self.log.len() >= 40 {
            self.log.pop_front();
        }
        self.log.push_back(msg);
    }

    fn add_node(
        &mut self,
        tribe_id: u32,
        kind: NodeKind,
        x: f32,
        y: f32,
        building_id: Option<u32>,
    ) -> Option<u32> {
        if self.nodes.len() >= MAX_NODES {
            return None;
        }
        let tribe_nodes = self
            .nodes
            .iter()
            .filter(|n| n.tribe_id == tribe_id)
            .count();
        if tribe_nodes >= MAX_NODES_PER_TRIBE {
            return None;
        }
        let id = self.next_node_id;
        self.next_node_id += 1;
        self.nodes.push(InfraNode {
            id,
            tribe_id,
            kind,
            x: x.rem_euclid(GRID_W as f32),
            y: y.clamp(1.0, (GRID_H - 2) as f32),
            building_id,
            demand: kind.demand(),
            supply: kind.supply(),
            service: [0.0; NET_COUNT],
            connected: [false; NET_COUNT],
            rail_connected: false,
        });
        Some(id)
    }

    fn add_link(
        &mut self,
        tribe_id: u32,
        kind: LinkKind,
        a: u32,
        b: u32,
        completed: bool,
        year: f64,
    ) -> Option<u32> {
        if a == b || self.links.len() >= MAX_LINKS {
            return None;
        }
        if self
            .links
            .iter()
            .filter(|l| l.tribe_id == tribe_id)
            .count()
            >= MAX_LINKS_PER_TRIBE
        {
            return None;
        }
        // Never duplicate a physical link between the same endpoints.
        if self.links.iter().any(|l| {
            l.tribe_id == tribe_id
                && l.kind == kind
                && ((l.a == a && l.b == b) || (l.a == b && l.b == a))
        }) {
            return None;
        }
        let (ax, ay) = self.node(a).map(|n| (n.x, n.y))?;
        let (bx, by) = self.node(b).map(|n| (n.x, n.y))?;
        let length = wrapped_distance(ax, ay, bx, by);
        let id = self.next_link_id;
        self.next_link_id += 1;
        self.links.push(InfraLink {
            id,
            tribe_id,
            kind,
            a,
            b,
            length,
            capacity: kind.base_capacity(),
            flow: 0.0,
            condition: if completed { 1.0 } else { 1.0 },
            progress: if completed { 1.0 } else { 0.0 },
            active: completed,
            built_year: year,
        });
        if completed {
            self.stats.links_built += 1;
        }
        Some(id)
    }

    fn count_links(&self, tribe_id: u32) -> usize {
        self.links
            .iter()
            .filter(|l| l.tribe_id == tribe_id)
            .count()
    }

    fn ensure_node(
        &mut self,
        tribe_id: u32,
        kind: NodeKind,
        x: f32,
        y: f32,
        building_id: Option<u32>,
    ) -> Option<u32> {
        if let Some(n) = self.nodes.iter().find(|n| {
            n.tribe_id == tribe_id
                && n.kind == kind
                && n.building_id == building_id
        }) {
            return Some(n.id);
        }
        self.add_node(tribe_id, kind, x, y, building_id)
    }

    fn find_kind(&self, tribe_id: u32, kind: NodeKind) -> Option<u32> {
        self.nodes
            .iter()
            .find(|n| n.tribe_id == tribe_id && n.kind == kind)
            .map(|n| n.id)
    }

    fn ensure_link(
        &mut self,
        tribe_id: u32,
        kind: LinkKind,
        a: u32,
        b: u32,
        year: f64,
    ) -> Option<u32> {
        if self.links.iter().any(|l| {
            l.tribe_id == tribe_id
                && l.kind == kind
                && ((l.a == a && l.b == b) || (l.a == b && l.b == a))
        }) {
            return self
                .links
                .iter()
                .find(|l| {
                    l.tribe_id == tribe_id
                        && l.kind == kind
                        && ((l.a == a && l.b == b) || (l.a == b && l.b == a))
                })
                .map(|l| l.id);
        }
        self.add_link(tribe_id, kind, a, b, false, year)
    }

    /// Keep node state in sync with the tribe's completed buildings. New
    /// buildings are wired into the hub; demolished buildings release their
    /// nodes and attached links.
    fn sync_tribe(&mut self, planet: &Planet, t: &Tribe, year: f64) {
        let valid: Vec<u32> = t
            .buildings
            .iter()
            .filter(|b| b.construction_left <= 0.0 && b.condition > 0.05)
            .map(|b| b.id)
            .collect();
        self.prune_tribe(t.id, &valid);

        let Some(hub) = self.ensure_node(
            t.id,
            NodeKind::Settlement,
            t.center_x,
            t.center_y,
            None,
        ) else {
            return;
        };

        // A well/waterworks always exists. Coastal settlements get a larger
        // source and can later support a port.
        let water_near = self.coast_near(planet, t.center_x, t.center_y);
        if self.find_kind(t.id, NodeKind::Waterworks).is_none() {
            let (ox, oy) = NodeKind::Waterworks.source_offset();
            if let Some(n) = self.add_node(
                t.id,
                NodeKind::Waterworks,
                t.center_x + ox,
                t.center_y + oy,
                None,
            ) {
                if let Some(node) = self.nodes.iter_mut().find(|x| x.id == n) {
                    let era_mult = 1.0 + t.era as usize as f32 * 0.22;
                    node.supply[NetworkKind::Water.index()] =
                        (if water_near { 10.0 } else { 4.0 }) * era_mult;
                    if t.era >= TechEra::Medicine {
                        node.supply[NetworkKind::Sewer.index()] =
                            (if water_near { 6.0 } else { 2.5 }) * era_mult;
                    }
                }
            }
        }

        // A power plant is not a free era bonus: it exists only after the
        // Electricity technology and only while real workshops run generators.
        let workshop_generators = t.operational_buildings(BuildingKind::Workshop) as f32;
        let power_supply = if t.tech.is_complete(TechId::Electricity) {
            workshop_generators * 6.0
        } else {
            0.0
        };
        if power_supply > 0.0 {
            if let Some(n) = self.find_kind(t.id, NodeKind::PowerPlant) {
                if let Some(node) = self.nodes.iter_mut().find(|x| x.id == n) {
                    node.supply[NetworkKind::Power.index()] = power_supply;
                }
            } else {
                let (ox, oy) = NodeKind::PowerPlant.source_offset();
                if let Some(n) = self.add_node(
                    t.id,
                    NodeKind::PowerPlant,
                    t.center_x + ox,
                    t.center_y + oy,
                    None,
                ) {
                    if let Some(node) = self.nodes.iter_mut().find(|x| x.id == n) {
                        node.supply[NetworkKind::Power.index()] = power_supply;
                    }
                }
            }
        }

        if t.era >= TechEra::WritingAndSchools
            && self.find_kind(t.id, NodeKind::TelecomTower).is_none()
        {
            let (ox, oy) = NodeKind::TelecomTower.source_offset();
            if let Some(n) = self.add_node(
                t.id,
                NodeKind::TelecomTower,
                t.center_x + ox,
                t.center_y + oy,
                None,
            ) {
                if let Some(node) = self.nodes.iter_mut().find(|x| x.id == n) {
                    node.supply[NetworkKind::Telecom.index()] =
                        4.0 + t.era as usize as f32 * 2.0;
                }
            }
        }

        if t.era >= TechEra::Agriculture
            && water_near
            && self.find_kind(t.id, NodeKind::Port).is_none()
        {
            let (ox, oy) = NodeKind::Port.source_offset();
            self.add_node(
                t.id,
                NodeKind::Port,
                t.center_x + ox,
                t.center_y + oy,
                None,
            );
        }

        if t.era >= TechEra::Engineering
            && self.find_kind(t.id, NodeKind::RailDepot).is_none()
        {
            let (ox, oy) = NodeKind::RailDepot.source_offset();
            self.add_node(
                t.id,
                NodeKind::RailDepot,
                t.center_x + ox,
                t.center_y + oy,
                None,
            );
        }

        // Connect source nodes to the settlement trunk.
        for kind in [
            NodeKind::Waterworks,
            NodeKind::PowerPlant,
            NodeKind::TelecomTower,
            NodeKind::Port,
            NodeKind::RailDepot,
        ] {
            let Some(src) = self.find_kind(t.id, kind) else {
                continue;
            };
            let network = match kind {
                NodeKind::Waterworks => NetworkKind::Water,
                NodeKind::PowerPlant => NetworkKind::Power,
                NodeKind::TelecomTower => NetworkKind::Telecom,
                NodeKind::Port => NetworkKind::Sea,
                NodeKind::RailDepot => NetworkKind::Road,
                _ => continue,
            };
            if network == NetworkKind::Sea {
                continue; // sea links are built between ports, not to the hub
            }
            if kind == NodeKind::RailDepot {
                self.ensure_link(t.id, LinkKind::Rail, src, hub, year);
                continue;
            }
            if let Some(lk) = LinkKind::utility_for(network) {
                // A waterworks that also purifies sewage gets both trunks.
                if network == NetworkKind::Water {
                    let has_sewer = self
                        .nodes
                        .iter()
                        .find(|n| n.id == src)
                        .map(|n| n.supply[NetworkKind::Sewer.index()] > 0.0)
                        .unwrap_or(false);
                    if has_sewer {
                        self.ensure_link(t.id, LinkKind::SewerPipe, src, hub, year);
                    }
                }
                self.ensure_link(t.id, lk, src, hub, year);
            }
        }

        // Each completed building becomes a demand node wired to the hub.
        let road_kind = LinkKind::road_for_era(t.era);
        let waterworks = self.find_kind(t.id, NodeKind::Waterworks);
        let powerplant = self.find_kind(t.id, NodeKind::PowerPlant);
        let tower = self.find_kind(t.id, NodeKind::TelecomTower);
        let sewer_src = waterworks.filter(|&w| {
            self.nodes
                .iter()
                .find(|n| n.id == w)
                .map(|n| n.supply[NetworkKind::Sewer.index()] > 0.0)
                .unwrap_or(false)
        });
        let mut building_nodes: Vec<(u32, NodeKind)> = Vec::new();
        for b in t
            .buildings
            .iter()
            .filter(|b| b.construction_left <= 0.0 && b.condition > 0.05)
        {
            if let Some(n) = self.nodes.iter().find(|n| {
                n.tribe_id == t.id && n.building_id == Some(b.id)
            }) {
                building_nodes.push((n.id, n.kind));
                continue;
            }
            let nk = NodeKind::from_building(b.kind);
            if let Some(nid) = self.add_node(t.id, nk, b.x, b.y, Some(b.id)) {
                building_nodes.push((nid, nk));
            }
        }

        for (nid, nk) in building_nodes {
            self.ensure_link(t.id, road_kind, hub, nid, year);
            if let Some(w) = waterworks {
                if nk.demand()[NetworkKind::Water.index()] > 0.0 {
                    self.ensure_link(t.id, LinkKind::Aqueduct, w, hub, year);
                    self.ensure_link(t.id, LinkKind::Aqueduct, hub, nid, year);
                }
            }
            if let Some(s) = sewer_src {
                if nk.demand()[NetworkKind::Sewer.index()] > 0.0 {
                    self.ensure_link(t.id, LinkKind::SewerPipe, s, hub, year);
                    self.ensure_link(t.id, LinkKind::SewerPipe, hub, nid, year);
                }
            }
            if let Some(p) = powerplant {
                if nk.demand()[NetworkKind::Power.index()] > 0.0 {
                    self.ensure_link(t.id, LinkKind::PowerLine, p, hub, year);
                    self.ensure_link(t.id, LinkKind::PowerLine, hub, nid, year);
                }
            }
            if let Some(tw) = tower {
                if nk.demand()[NetworkKind::Telecom.index()] > 0.0 {
                    self.ensure_link(t.id, LinkKind::TelecomCable, tw, hub, year);
                    self.ensure_link(t.id, LinkKind::TelecomCable, hub, nid, year);
                }
            }
        }
    }

    fn coast_near(&self, planet: &Planet, x: f32, y: f32) -> bool {
        let r = 26i32;
        for oy in (-r..=r).step_by(7) {
            for ox in (-r..=r).step_by(7) {
                if planet.is_water_at(
                    (x + ox as f32).rem_euclid(GRID_W as f32),
                    (y + oy as f32).clamp(0.0, (GRID_H - 1) as f32),
                ) {
                    return true;
                }
            }
        }
        false
    }

    fn prune_tribe(&mut self, tribe_id: u32, valid_buildings: &[u32]) {
        let removed: Vec<u32> = self
            .nodes
            .iter()
            .filter(|n| {
                n.tribe_id == tribe_id
                    && n.building_id
                        .map(|id| !valid_buildings.contains(&id))
                        .unwrap_or(false)
            })
            .map(|n| n.id)
            .collect();
        if removed.is_empty() {
            return;
        }
        self.nodes.retain(|n| !removed.contains(&n.id));
        self.links
            .retain(|l| !removed.contains(&l.a) && !removed.contains(&l.b));
    }

    /// Queue inter-settlement road/rail/sea links at a bounded rate.
    fn plan_intertribe(&mut self, tribes: &[Tribe], dt_days: f32, year: f64, events: &mut Vec<String>) {
        self.intertribe_cooldown -= dt_days;
        if self.intertribe_cooldown > 0.0 || tribes.len() < 2 {
            return;
        }
        self.intertribe_cooldown = 18.0;
        let hubs: Vec<(u32, u32, f32, f32, TechEra)> = tribes
            .iter()
            .filter_map(|t| {
                self.find_kind(t.id, NodeKind::Settlement)
                    .map(|id| (id, t.id, t.center_x, t.center_y, t.era))
            })
            .collect();
        for i in 0..hubs.len() {
            let (a, ta, ax, ay, ea) = hubs[i];
            let mut best: Option<(usize, f32)> = None;
            for (j, &(_, _, bx, by, _)) in hubs.iter().enumerate() {
                if i == j {
                    continue;
                }
                let d = wrapped_distance(ax, ay, bx, by);
                if d > 420.0 {
                    continue;
                }
                if best.map(|(_, bd)| d < bd).unwrap_or(true) {
                    best = Some((j, d));
                }
            }
            let Some((j, _)) = best else {
                continue;
            };
            let (b, tb, _, _, eb) = hubs[j];
            let era = ea.max(eb);
            let road = LinkKind::road_for_era(era);
            let before = self.links.len();
            self.ensure_link(ta, road, a, b, year);
            if self.links.len() > before {
                // Links are charged during construction; no materials vanish
                // here. The event is emitted only when the link is new.
                events.push(format!(
                    "{}->{} survey: {} trunk under construction",
                    ta,
                    tb,
                    road.name()
                ));
            }
            if era >= TechEra::Engineering {
                if let (Some(pa), Some(pb)) = (
                    self.find_kind(ta, NodeKind::Port),
                    self.find_kind(tb, NodeKind::Port),
                ) {
                    self.ensure_link(ta, LinkKind::SeaLane, pa, pb, year);
                }
                if let (Some(ra), Some(rb)) = (
                    self.find_kind(ta, NodeKind::RailDepot),
                    self.find_kind(tb, NodeKind::RailDepot),
                ) {
                    self.ensure_link(ta, LinkKind::Rail, ra, rb, year);
                }
            }
        }
    }

    fn advance_construction(
        &mut self,
        planet: &mut Planet,
        t: &mut Tribe,
        dt_days: f32,
        events: &mut Vec<String>,
    ) {
        let tid = t.id;
        let labour = (t.member_count as f32 * 0.10 + 1.0)
            * dt_days.max(0.0)
            * (1.0 + t.era as usize as f32 * 0.08);
        let mut labour_left = labour;
        let mut budget = (t.materials * 0.25).max(0.0);
        let start_budget = budget;
        let mut completed: Vec<(LinkKind, f32, f32, f32, f32)> = Vec::new();
        for link in self.links.iter_mut() {
            if link.tribe_id != tid || link.progress >= 0.999 {
                continue;
            }
            if labour_left <= 1e-4 {
                break;
            }
            let total_days = link.kind.build_days_per_tile() * link.length.max(1.0);
            if total_days <= 0.0 {
                link.progress = 1.0;
                link.active = true;
                continue;
            }
            let remaining_days = total_days * (1.0 - link.progress);
            let work = labour_left.min(remaining_days);
            let mat_needed = link.kind.cost_per_tile() * link.length.max(1.0) * (work / total_days);
            let mat = mat_needed.min(budget);
            if mat_needed > 1e-4 && mat <= 1e-4 {
                continue;
            }
            let effective = if mat_needed > 1e-4 {
                work * (mat / mat_needed).clamp(0.0, 1.0)
            } else {
                work
            };
            budget -= mat;
            labour_left -= effective;
            link.progress = (link.progress + effective / total_days).min(1.0);
            if link.progress >= 0.999 {
                link.progress = 1.0;
                link.active = true;
                link.condition = 1.0;
                let a_pos = self
                    .nodes
                    .iter()
                    .find(|n| n.id == link.a)
                    .map(|n| (n.x, n.y));
                let b_pos = self
                    .nodes
                    .iter()
                    .find(|n| n.id == link.b)
                    .map(|n| (n.x, n.y));
                if let (Some((ax, ay)), Some((bx, by))) = (a_pos, b_pos) {
                    completed.push((link.kind, ax, ay, bx, by));
                }
            }
        }
        let mut crossing_spent = 0.0f32;
        for (kind, ax, ay, bx, by) in completed {
            self.stats.links_built += 1;
            if kind.network() == NetworkKind::Road {
                let surface = match kind {
                    LinkKind::Rail => Some(RoadSurface::Railway),
                    LinkKind::PavedRoad => Some(RoadSurface::settlement_target(t.era)),
                    LinkKind::DirtRoad => Some(RoadSurface::from_era(t.era)),
                    _ => None,
                };
                if let Some(surface) = surface {
                    // Crossings are paid for out of the same material pool as
                    // the link. If the tribe cannot afford the whole span the
                    // road still reaches the bank and can be finished later.
                    let available = (t.materials - crossing_spent).max(0.0);
                    let report = planet.paint_road_with_crossings(
                        ax,
                        ay,
                        bx,
                        by,
                        surface,
                        CrossingPolicy::for_era(t.era, available),
                    );
                    crossing_spent += report.spent;
                    if report.bridges > 0 {
                        events.push(format!(
                            "{} built {} river crossing(s) on the {} link",
                            t.name,
                            report.bridges,
                            kind.name()
                        ));
                    }
                }
                events.push(format!(
                    "{}'s {} link completed ({} tiles)",
                    t.name,
                    kind.name(),
                    wrapped_distance(ax, ay, bx, by).round()
                ));
            }
        }
        t.materials = (t.materials - (start_budget - budget) - crossing_spent).max(0.0);
    }

    fn wear_and_maintain(&mut self, t: &mut Tribe, dt_days: f32, events: &mut Vec<String>) {
        let failures = self.wear_links(t.id, dt_days);
        if failures > 0 {
            events.push(format!(
                "⚠ {} infrastructure link(s) failed from wear",
                failures
            ));
        }
        let era_engineers = if t.era >= TechEra::Engineering {
            1.0
        } else {
            0.0
        };
        let engineers = t.member_count as f32 * 0.05 + era_engineers;
        self.maintain_links(t.id, &mut t.materials, engineers, dt_days);
    }

    /// Wear active links using the traffic/flow from the previous tick.
    /// Returns the number of links that collapsed this call.
    pub fn wear_links(&mut self, tribe_id: u32, dt_days: f32) -> u32 {
        let mut failures = 0u32;
        for link in self.links.iter_mut() {
            if link.tribe_id != tribe_id || !link.active || !link.is_complete() {
                continue;
            }
            let load = link.load();
            let wear = link.kind.wear_per_day() * (0.35 + load * 1.4) * dt_days.max(0.0);
            link.condition = (link.condition - wear).max(0.0);
            if link.condition < 0.12 {
                link.active = false;
                failures += 1;
            }
        }
        self.stats.links_failed += failures as u64;
        failures
    }

    /// Spend materials and engineer-days repairing the worst links first.
    /// Returns the materials actually spent.
    pub fn maintain_links(
        &mut self,
        tribe_id: u32,
        materials: &mut f32,
        engineers: f32,
        dt_days: f32,
    ) -> f32 {
        if engineers <= 0.0 || *materials <= 0.0 {
            return 0.0;
        }
        let mut budget = (*materials * 0.20).min(60.0 * dt_days.max(0.0) + 1.0);
        let mut labour_left = engineers.max(0.0) * dt_days.max(0.0);
        let mut spent = 0.0f32;
        for link in self.links.iter_mut() {
            if link.tribe_id != tribe_id || !link.is_complete() {
                continue;
            }
            let deficit = 1.0 - link.condition;
            if deficit <= 1e-4 {
                continue;
            }
            let repair_days = link.length.max(1.0) * link.kind.repair_days_per_tile();
            let mat_cost = link.length.max(1.0) * link.kind.repair_cost_per_tile();
            let by_labour = if repair_days > 1e-5 {
                labour_left / repair_days
            } else {
                deficit
            };
            let by_material = if mat_cost > 1e-5 {
                budget / mat_cost
            } else {
                deficit
            };
            let gain = deficit.min(by_labour).min(by_material);
            if gain <= 1e-4 {
                continue;
            }
            link.condition = (link.condition + gain).min(1.0);
            labour_left -= gain * repair_days;
            let cost = gain * mat_cost;
            budget -= cost;
            spent += cost;
            if !link.active && link.condition > 0.35 {
                link.active = true;
            }
        }
        *materials = (*materials - spent).max(0.0);
        self.stats.maintenance_spent += spent;
        spent
    }

    /// Era upgrade: dirt roads become paved once metallurgy is known, and the
    /// map is repainted with the era's pavement so the upgrade is visible,
    /// not just a faster link in the transport graph.
    fn upgrade_links(&mut self, planet: &mut Planet, t: &mut Tribe, dt_days: f32) {
        if t.era < TechEra::Metallurgy || dt_days <= 0.0 {
            return;
        }
        let tid = t.id;
        let surface = RoadSurface::settlement_target(t.era);
        let mut budget = (t.materials * 0.08).max(0.0);
        let start = budget;
        let mut upgrades = 0u32;
        let mut repaint: Vec<(f32, f32, f32, f32)> = Vec::new();
        for link in self.links.iter_mut() {
            if upgrades >= 2 || budget <= 0.0 {
                break;
            }
            if link.tribe_id != tid
                || link.kind != LinkKind::DirtRoad
                || !link.is_complete()
                || link.condition < 0.35
            {
                continue;
            }
            let cost = 4.0 * link.length.max(1.0);
            if budget < cost {
                continue;
            }
            budget -= cost;
            link.kind = LinkKind::PavedRoad;
            link.capacity = LinkKind::PavedRoad.base_capacity();
            upgrades += 1;
            if let (Some(a), Some(b)) = (
                self.nodes.iter().find(|n| n.id == link.a),
                self.nodes.iter().find(|n| n.id == link.b),
            ) {
                repaint.push((a.x, a.y, b.x, b.y));
            }
        }
        // Repaint after the loop: the same endpoint-seeded path is stamped, so
        // the widened paved surface covers the old dirt track exactly.
        for (ax, ay, bx, by) in repaint {
            planet.paint_road(ax, ay, bx, by, surface);
        }
        let spent = start - budget;
        t.materials = (t.materials - spent).max(0.0);
        if upgrades > 0 {
            self.stats.link_upgrades += upgrades as u64;
            self.push_log(format!(
                "{} upgraded {} road link(s) to paved",
                t.name, upgrades
            ));
        }
    }

    /// Era-driven settlement paving.
    ///
    /// Existing footpaths and lanes inside the settlement disc are rebuilt one
    /// class at a time toward the surface this era can produce. The pass is
    /// bounded by `SETTLEMENT_PAVING_PER_TICK`, costs no treasury material
    /// (municipal labour is already abstracted in road wear) and is limited to
    /// this settlement's ground, so neighbouring tribes' roads are untouched.
    fn pave_settlement_streets(
        &self,
        planet: &mut Planet,
        cx: f32,
        cy: f32,
        territory_radius: f32,
        era: TechEra,
    ) {
        let target = RoadSurface::settlement_target(era);
        if target <= RoadSurface::Trail {
            return;
        }
        let radius = (territory_radius * 0.85).clamp(10.0, 56.0);
        planet.upgrade_settlement_road_surfaces(
            cx,
            cy,
            radius,
            target,
            SETTLEMENT_PAVING_PER_TICK,
        );
    }

    fn refresh_fleet(&mut self, t: &Tribe) {
        let has_port = self.find_kind(t.id, NodeKind::Port).is_some();
        let has_rail = self.find_kind(t.id, NodeKind::RailDepot).is_some();
        let mut fleet = VehicleFleet::for_era(t.id, t.era, t.member_count, has_port, has_rail);
        // Vehicles only exist once the tribe has worked them out itself. When
        // no knowledge mask is published (unit tests, tools) the era-based
        // estimate is kept unchanged.
        if let Some(mask) = self.transport_unlocked.get(&t.id) {
            fleet.restrict_to_known(*mask);
        }
        self.fleets.insert(t.id, fleet);
    }

    fn build_adjacency(
        &self,
        tribe_id: u32,
        net: NetworkKind,
        pos: &HashMap<u32, usize>,
        rail_only: bool,
    ) -> Vec<Vec<(usize, usize)>> {
        let mut adj = vec![Vec::new(); pos.len()];
        for (li, link) in self.links.iter().enumerate() {
            if link.tribe_id != tribe_id
                || !link.active
                || !link.is_complete()
                || link.kind.network() != net
            {
                continue;
            }
            if rail_only && link.kind != LinkKind::Rail {
                continue;
            }
            if let (Some(&a), Some(&b)) = (pos.get(&link.a), pos.get(&link.b)) {
                adj[a].push((b, li));
                adj[b].push((a, li));
            }
        }
        adj
    }

    fn flow_utility(
        &mut self,
        globals: &[usize],
        pos: &HashMap<u32, usize>,
        net: NetworkKind,
        adj: &[Vec<(usize, usize)>],
    ) {
        let ni = net.index();
        let n = globals.len();
        for &gi in globals {
            self.nodes[gi].service[ni] = 0.0;
        }
        let sources: Vec<usize> = globals
            .iter()
            .copied()
            .filter(|&gi| self.nodes[gi].supply[ni] > 0.0)
            .collect();
        for &src_gi in &sources {
            let Some(&src_local) = pos.get(&self.nodes[src_gi].id) else {
                continue;
            };
            let mut remaining = self.nodes[src_gi].supply[ni];
            let mut guard = 0u32;
            while remaining > 1e-4 && guard < 96 {
                guard += 1;
                let mut prev: Vec<Option<(usize, usize)>> = vec![None; n];
                let mut seen = vec![false; n];
                seen[src_local] = true;
                let mut queue = VecDeque::new();
                queue.push_back(src_local);
                let mut sink: Option<usize> = None;
                while let Some(cur) = queue.pop_front() {
                    if cur != src_local {
                        let gi = globals[cur];
                        let demand_left =
                            (self.nodes[gi].demand[ni] - self.nodes[gi].service[ni]).max(0.0);
                        if demand_left > 1e-4 {
                            sink = Some(cur);
                            break;
                        }
                    }
                    for &(to, li) in &adj[cur] {
                        if seen[to] {
                            continue;
                        }
                        let residual = (self.links[li].capacity - self.links[li].flow).max(0.0);
                        if residual <= 1e-4 {
                            continue;
                        }
                        seen[to] = true;
                        prev[to] = Some((cur, li));
                        queue.push_back(to);
                    }
                }
                let Some(mut cur) = sink else {
                    break;
                };
                let mut bottleneck = remaining;
                while cur != src_local {
                    let Some((p, li)) = prev[cur] else {
                        break;
                    };
                    let residual = (self.links[li].capacity - self.links[li].flow).max(0.0);
                    bottleneck = bottleneck.min(residual);
                    cur = p;
                }
                let sink_gi = globals[sink.unwrap()];
                let demand_left =
                    (self.nodes[sink_gi].demand[ni] - self.nodes[sink_gi].service[ni]).max(0.0);
                bottleneck = bottleneck.min(demand_left).max(0.0);
                if bottleneck <= 1e-4 {
                    break;
                }
                let mut walk = sink.unwrap();
                while walk != src_local {
                    let Some((p, li)) = prev[walk] else {
                        break;
                    };
                    self.links[li].flow += bottleneck;
                    walk = p;
                }
                self.nodes[sink_gi].service[ni] += bottleneck;
                remaining -= bottleneck;
            }
        }
        self.stats.flow_units += globals
            .iter()
            .map(|&gi| self.nodes[gi].service[ni])
            .sum::<f32>();
    }

    fn compute_road_connectivity(
        &mut self,
        globals: &[usize],
        pos: &HashMap<u32, usize>,
        adj: &[Vec<(usize, usize)>],
    ) {
        let Some(hub_local) = globals
            .iter()
            .position(|&gi| self.nodes[gi].kind == NodeKind::Settlement)
        else {
            return;
        };
        let n = globals.len();
        let mut parent: Vec<Option<(usize, usize)>> = vec![None; n];
        let mut seen = vec![false; n];
        seen[hub_local] = true;
        self.nodes[globals[hub_local]].connected[NetworkKind::Road.index()] = true;
        let mut queue = VecDeque::new();
        queue.push_back(hub_local);
        while let Some(cur) = queue.pop_front() {
            for &(to, li) in &adj[cur] {
                if seen[to] {
                    continue;
                }
                seen[to] = true;
                parent[to] = Some((cur, li));
                queue.push_back(to);
            }
        }
        for local in 0..n {
            if local == hub_local || !seen[local] {
                continue;
            }
            let gi = globals[local];
            if self.nodes[gi].building_id.is_some() {
                self.nodes[gi].connected[NetworkKind::Road.index()] = true;
                let traffic = self.nodes[gi].demand[NetworkKind::Road.index()].max(0.1);
                let mut walk = local;
                while walk != hub_local {
                    let Some((p, li)) = parent[walk] else {
                        break;
                    };
                    self.links[li].flow += traffic;
                    walk = p;
                }
            }
        }
    }

    fn compute_rail_connectivity(
        &mut self,
        globals: &[usize],
        _pos: &HashMap<u32, usize>,
        adj: &[Vec<(usize, usize)>],
    ) {
        let Some(depot_local) = globals
            .iter()
            .position(|&gi| self.nodes[gi].kind == NodeKind::RailDepot)
        else {
            return;
        };
        let n = globals.len();
        let mut seen = vec![false; n];
        seen[depot_local] = true;
        let mut queue = VecDeque::new();
        queue.push_back(depot_local);
        while let Some(cur) = queue.pop_front() {
            for &(to, _) in &adj[cur] {
                if !seen[to] {
                    seen[to] = true;
                    queue.push_back(to);
                }
            }
        }
        for local in 0..n {
            if seen[local] {
                self.nodes[globals[local]].rail_connected = true;
            }
        }
    }

    fn compute_coverage(&self, tribe_id: u32) -> ServiceCoverage {
        let nodes: Vec<&InfraNode> = self
            .nodes
            .iter()
            .filter(|n| n.tribe_id == tribe_id)
            .collect();
        let buildings: Vec<&InfraNode> = nodes
            .iter()
            .copied()
            .filter(|n| n.building_id.is_some())
            .collect();
        if buildings.is_empty() {
            return ServiceCoverage::default();
        }
        let mut coverage = ServiceCoverage::default();
        let mut demand = [0.0f32; NET_COUNT];
        let mut served = [0.0f32; NET_COUNT];
        for node in &buildings {
            for net in 0..NET_COUNT {
                demand[net] += node.demand[net];
                served[net] += node.service[net].min(node.demand[net]);
            }
        }
        for net in [
            NetworkKind::Water,
            NetworkKind::Sewer,
            NetworkKind::Power,
            NetworkKind::Telecom,
        ] {
            let d = demand[net.index()];
            let s = served[net.index()];
            let c = if d > 1e-4 { (s / d).clamp(0.0, 1.0) } else { 0.0 };
            match net {
                NetworkKind::Water => coverage.water = c,
                NetworkKind::Sewer => coverage.sewer = c,
                NetworkKind::Power => coverage.power = c,
                NetworkKind::Telecom => coverage.telecom = c,
                _ => {}
            }
        }
        let total = buildings.len() as f32;
        let road_ok = buildings
            .iter()
            .filter(|n| n.connected[NetworkKind::Road.index()])
            .count() as f32;
        let rail_ok = buildings.iter().filter(|n| n.rail_connected).count() as f32;
        coverage.road = (road_ok / total).clamp(0.0, 1.0);
        coverage.rail = (rail_ok / total).clamp(0.0, 1.0);
        coverage.port = if nodes.iter().any(|n| n.kind == NodeKind::Port) {
            1.0
        } else {
            0.0
        };
        coverage
    }

    fn update_effects(&mut self, tribe_id: u32) {
        let coverage = self.compute_coverage(tribe_id);
        let road_links: Vec<&InfraLink> = self
            .links
            .iter()
            .filter(|l| {
                l.tribe_id == tribe_id
                    && l.active
                    && l.is_complete()
                    && l.kind.network() == NetworkKind::Road
            })
            .collect();
        let road_quality = if road_links.is_empty() {
            0.0
        } else {
            let sum: f32 = road_links.iter().map(|l| l.condition).sum();
            let mean = sum / road_links.len() as f32;
            (mean * (0.55 + 0.45 * coverage.road)).clamp(0.0, 1.0)
        };
        let failures = self
            .links
            .iter()
            .filter(|l| {
                l.tribe_id == tribe_id && !l.active && l.is_complete()
            })
            .count() as u32;
        self.effects.insert(
            tribe_id,
            Self::effects_from(coverage, road_quality, failures),
        );
    }

    /// Replace the flow-derived power coverage with the settlement power
    /// model's result and refresh the multipliers that depend on it. The
    /// physical graph still supplies water, roads and telecom; electricity is
    /// authoritative in `power_grid`.
    pub fn set_power_coverage(&mut self, tribe_id: u32, power: f32) {
        let Some(existing) = self.effects.get(&tribe_id).copied() else {
            return;
        };
        let mut coverage = self.compute_coverage(tribe_id);
        coverage.power = power.clamp(0.0, 1.0);
        self.effects.insert(
            tribe_id,
            Self::effects_from(coverage, existing.road_quality, existing.maintenance_failures),
        );
    }

    fn effects_from(
        coverage: ServiceCoverage,
        road_quality: f32,
        failures: u32,
    ) -> InfraEffects {
        let trade_multiplier = (1.0
            + road_quality * 0.15
            + coverage.road * 0.10
            + coverage.rail * 0.20
            + coverage.port * 0.12
            + coverage.telecom * 0.10
            + coverage.power * 0.05)
            .clamp(0.75, 1.85);
        let health_multiplier = (0.82
            + coverage.water * 0.18
            + coverage.sewer * 0.12
            + coverage.power * 0.03)
            .clamp(0.75, 1.35);
        let construction_multiplier =
            (1.0 + road_quality * 0.12 + coverage.power * 0.10 + coverage.telecom * 0.05)
                .clamp(1.0, 1.45);
        let conflict_mobility = (1.0
            + road_quality * 0.18
            + coverage.rail * 0.25
            + coverage.road * 0.10)
            .clamp(0.9, 1.7);
        let transport_speed = (1.0
            + road_quality * 0.15
            + coverage.rail * 0.50
            + coverage.port * 0.15)
            .clamp(1.0, 2.0);
        let transport_cost = (1.0 - road_quality * 0.12 - coverage.rail * 0.20)
            .clamp(0.55, 1.0);
        InfraEffects {
            water_coverage: coverage.water,
            sewer_coverage: coverage.sewer,
            power_coverage: coverage.power,
            telecom_coverage: coverage.telecom,
            road_coverage: coverage.road,
            rail_coverage: coverage.rail,
            port_coverage: coverage.port,
            road_quality,
            trade_multiplier,
            health_multiplier,
            construction_multiplier,
            conflict_mobility,
            transport_speed,
            transport_cost,
            maintenance_failures: failures,
        }
    }

    /// Recompute flows, connectivity and coverage for one tribe.
    pub fn recompute_tribe(&mut self, tribe_id: u32) {
        let globals: Vec<usize> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.tribe_id == tribe_id)
            .map(|(i, _)| i)
            .collect();
        if globals.is_empty() {
            self.effects
                .insert(tribe_id, InfraEffects::default());
            return;
        }
        let pos: HashMap<u32, usize> = globals
            .iter()
            .enumerate()
            .map(|(li, &gi)| (self.nodes[gi].id, li))
            .collect();
        for &gi in &globals {
            self.nodes[gi].service = [0.0; NET_COUNT];
            self.nodes[gi].connected = [false; NET_COUNT];
            self.nodes[gi].rail_connected = false;
        }
        for link in self.links.iter_mut() {
            if link.tribe_id == tribe_id {
                link.flow = 0.0;
            }
        }
        for net in [
            NetworkKind::Water,
            NetworkKind::Sewer,
            NetworkKind::Power,
            NetworkKind::Telecom,
        ] {
            let adj = self.build_adjacency(tribe_id, net, &pos, false);
            self.flow_utility(&globals, &pos, net, &adj);
        }
        let road_adj = self.build_adjacency(tribe_id, NetworkKind::Road, &pos, false);
        self.compute_road_connectivity(&globals, &pos, &road_adj);
        let rail_adj = self.build_adjacency(tribe_id, NetworkKind::Road, &pos, true);
        self.compute_rail_connectivity(&globals, &pos, &rail_adj);
        // Sea ports are connectivity nodes; a port is useful only when it is
        // physically present. Sea lanes themselves are transport routes.
        if let Some(&port_gi) = globals
            .iter()
            .find(|&&gi| self.nodes[gi].kind == NodeKind::Port)
        {
            self.nodes[port_gi].connected[NetworkKind::Sea.index()] = true;
        }
        self.update_effects(tribe_id);
    }

    /// Is there an active, serviceable path between two nodes on `net`?
    pub fn is_connected(&self, a: u32, b: u32, net: NetworkKind) -> bool {
        if a == b {
            return true;
        }
        if self.node(a).is_none() || self.node(b).is_none() {
            return false;
        }
        let mut seen: Vec<u32> = vec![a];
        let mut idx = 0;
        while idx < seen.len() {
            let cur = seen[idx];
            idx += 1;
            if cur == b {
                return true;
            }
            for link in &self.links {
                if link.kind.network() != net || !link.active || !link.is_complete() {
                    continue;
                }
                let next = if link.a == cur {
                    link.b
                } else if link.b == cur {
                    link.a
                } else {
                    continue;
                };
                if !seen.contains(&next) {
                    seen.push(next);
                }
            }
        }
        false
    }

    /// Dijkstra over transport links for one mode. Cost is returned in
    /// simulated days and wealth units.
    pub fn transport_time_cost(
        &self,
        from: u32,
        to: u32,
        mode: TransportMode,
    ) -> Option<TransportEstimate> {
        if self.node(from).is_none() || self.node(to).is_none() {
            return None;
        }
        let n = self.nodes.len();
        if n == 0 {
            return None;
        }
        let index: HashMap<u32, usize> = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, node)| (node.id, i))
            .collect();
        let start = *index.get(&from)?;
        let goal = *index.get(&to)?;
        let mut dist_days = vec![f32::INFINITY; n];
        let mut dist_tiles = vec![0.0f32; n];
        let mut heap = BinaryHeap::new();
        dist_days[start] = 0.0;
        heap.push(Reverse((0u32, start)));
        while let Some(Reverse((cost_ms, cur))) = heap.pop() {
            let cur_cost = cost_ms as f32 / 1000.0;
            if cur_cost > dist_days[cur] + 1e-4 {
                continue;
            }
            if cur == goal {
                break;
            }
            for link in &self.links {
                if !link.active || !link.is_complete() || !link.kind.allows(mode) {
                    continue;
                }
                let next_id = if link.a == self.nodes[cur].id {
                    link.b
                } else if link.b == self.nodes[cur].id {
                    link.a
                } else {
                    continue;
                };
                let Some(&next) = index.get(&next_id) else {
                    continue;
                };
                let speed = mode.speed()
                    * link_quality_factor(link.condition)
                    * link_surface_factor(link.kind);
                if speed <= 0.0 {
                    continue;
                }
                let days = link.length / speed;
                let candidate = cur_cost + days;
                if candidate + 1e-4 < dist_days[next] {
                    dist_days[next] = candidate;
                    dist_tiles[next] = dist_tiles[cur] + link.length;
                    heap.push(Reverse(((candidate * 1000.0) as u32, next)));
                }
            }
        }
        if !dist_days[goal].is_finite() {
            return None;
        }
        // Approximate congestion: count congested links on the reachable graph.
        let congestion = self
            .links
            .iter()
            .filter(|l| l.tribe_id == self.nodes[start].tribe_id && l.congested())
            .count() as f32
            * 0.02;
        Some(TransportEstimate {
            mode,
            days: dist_days[goal],
            cost: dist_tiles[goal] * mode.cost_per_tile() * (1.0 + congestion),
            distance: dist_tiles[goal],
        })
    }

    /// Best available mode by travel time, with cost as a tie-breaker.
    pub fn best_transport(&self, from: u32, to: u32, era: TechEra) -> Option<TransportEstimate> {
        let mut best: Option<TransportEstimate> = None;
        for mode in available_modes(era) {
            if let Some(est) = self.transport_time_cost(from, to, mode) {
                let better = best
                    .map(|b| est.days < b.days - 1e-3
                        || ((est.days - b.days).abs() <= 1e-3 && est.cost < b.cost))
                    .unwrap_or(true);
                if better {
                    best = Some(est);
                }
            }
        }
        best
    }

    fn paint_services(&self, planet: &mut Planet) {
        for node in &self.nodes {
            if node.building_id.is_none() {
                continue;
            }
            let mut bytes = [0u8; 4];
            for (i, net) in [
                NetworkKind::Water,
                NetworkKind::Sewer,
                NetworkKind::Power,
                NetworkKind::Telecom,
            ]
            .iter()
            .enumerate()
            {
                let d = node.demand[net.index()];
                let c = if d > 1e-4 {
                    (node.service[net.index()] / d).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                bytes[i] = (c * 255.0) as u8;
            }
            planet.paint_service(node.x, node.y, bytes[0], bytes[1], bytes[2], bytes[3]);
        }
    }

    /// Main per-tick entry point. Returns human-readable infrastructure events.
    pub fn step(
        &mut self,
        planet: &mut Planet,
        tribes: &mut [Tribe],
        dt_days: f32,
        year: f64,
    ) -> Vec<String> {
        let mut events = Vec::new();
        if dt_days <= 0.0 || tribes.is_empty() {
            return events;
        }
        for t in tribes.iter() {
            let sig = (
                t.buildings
                    .iter()
                    .filter(|b| b.construction_left <= 0.0 && b.condition > 0.05)
                    .count(),
                t.era,
                t.tech.completed_mask(),
            );
            if self.synced.get(&t.id).copied() != Some(sig) {
                self.sync_tribe(planet, t, year);
                self.synced.insert(t.id, sig);
            }
        }
        self.plan_intertribe(tribes, dt_days, year, &mut events);
        for t in tribes.iter_mut() {
            self.advance_construction(planet, t, dt_days, &mut events);
            self.wear_and_maintain(t, dt_days, &mut events);
            self.upgrade_links(planet, t, dt_days);
            self.pave_settlement_streets(
                planet,
                t.center_x,
                t.center_y,
                t.territory_radius,
                t.era,
            );
            self.refresh_fleet(t);
            self.recompute_tribe(t.id);
        }
        self.paint_services(planet);
        for msg in events.iter() {
            self.push_log(msg.clone());
        }
        events
    }

    /// Deterministic hash used for tiny source-position jitter without an RNG
    /// stream shared with gameplay. Keeps the transport graph stable across
    /// save/load and test runs.
    #[allow(dead_code)]
    fn jitter(&self, a: u32, b: u32) -> f32 {
        let mut x = self.seed ^ ((a as u64) << 32) ^ b as u64;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51afd7ed558ccd);
        x ^= x >> 33;
        (x & 0xffff) as f32 / 65535.0
    }
}

#[inline]
fn wrapped_distance(ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let dx = wrapped_dx(ax, bx);
    let dy = (by - ay).abs();
    (dx * dx + dy * dy).sqrt()
}

#[inline]
fn wrapped_dx(a: f32, b: f32) -> f32 {
    let d = (a - b).abs() % GRID_W as f32;
    d.min(GRID_W as f32 - d)
}

#[inline]
fn link_quality_factor(condition: f32) -> f32 {
    (0.45 + 0.55 * condition.clamp(0.0, 1.0)).clamp(0.45, 1.0)
}

#[inline]
fn link_surface_factor(kind: LinkKind) -> f32 {
    match kind {
        LinkKind::DirtRoad => 0.78,
        LinkKind::PavedRoad => 1.20,
        LinkKind::Rail => 1.15,
        LinkKind::SeaLane => 1.0,
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn add_road_network(sys: &mut InfrastructureSystem) -> (u32, u32, u32, u32) {
        let hub = sys
            .add_node(1, NodeKind::Settlement, 100.0, 100.0, None)
            .unwrap();
        let home = sys
            .add_node(1, NodeKind::Home, 112.0, 100.0, Some(1))
            .unwrap();
        let market = sys
            .add_node(1, NodeKind::Market, 126.0, 104.0, Some(2))
            .unwrap();
        let clinic = sys
            .add_node(1, NodeKind::Clinic, 112.0, 88.0, Some(3))
            .unwrap();
        sys.add_link(1, LinkKind::DirtRoad, hub, home, true, 0.0);
        sys.add_link(1, LinkKind::DirtRoad, hub, market, true, 0.0);
        sys.add_link(1, LinkKind::DirtRoad, hub, clinic, true, 0.0);
        sys.recompute_tribe(1);
        (hub, home, market, clinic)
    }

    #[test]
    fn network_connectivity_and_road_coverage() {
        let mut sys = InfrastructureSystem::new(7);
        let (hub, home, market, clinic) = add_road_network(&mut sys);
        assert!(sys.is_connected(hub, home, NetworkKind::Road));
        assert!(sys.is_connected(home, clinic, NetworkKind::Road));
        assert!(sys.is_connected(market, hub, NetworkKind::Road));
        let cov = sys.coverage_for(1);
        assert!(cov.road > 0.99, "road coverage {}", cov.road);
        assert!(sys.effects_for(1).trade_multiplier > 1.0);
        assert!(sys.links.iter().any(|l| l.flow > 0.0));
    }

    #[test]
    fn water_and_power_flow_reach_buildings() {
        let mut sys = InfrastructureSystem::new(11);
        let hub = sys.add_node(1, NodeKind::Settlement, 200.0, 200.0, None).unwrap();
        let water = sys
            .add_node(1, NodeKind::Waterworks, 194.0, 194.0, None)
            .unwrap();
        let power = sys
            .add_node(1, NodeKind::PowerPlant, 206.0, 194.0, None)
            .unwrap();
        let home = sys
            .add_node(1, NodeKind::Home, 202.0, 206.0, Some(10))
            .unwrap();
        let workshop = sys
            .add_node(1, NodeKind::Workshop, 208.0, 210.0, Some(11))
            .unwrap();
        // Utility trunks and building service drops.
        sys.add_link(1, LinkKind::Aqueduct, water, hub, true, 0.0);
        sys.add_link(1, LinkKind::Aqueduct, hub, home, true, 0.0);
        sys.add_link(1, LinkKind::Aqueduct, hub, workshop, true, 0.0);
        sys.add_link(1, LinkKind::PowerLine, power, hub, true, 0.0);
        sys.add_link(1, LinkKind::PowerLine, hub, home, true, 0.0);
        sys.add_link(1, LinkKind::PowerLine, hub, workshop, true, 0.0);
        sys.recompute_tribe(1);
        let cov = sys.coverage_for(1);
        assert!(cov.water > 0.95, "water coverage {}", cov.water);
        assert!(cov.power > 0.95, "power coverage {}", cov.power);
        let fx = sys.effects_for(1);
        assert!(fx.health_multiplier > 1.0);
        assert!(fx.power_coverage > 0.95);
    }

    #[test]
    fn road_cost_and_time_respond_to_mode() {
        let mut sys = InfrastructureSystem::new(3);
        let hub = sys.add_node(1, NodeKind::Settlement, 300.0, 100.0, None).unwrap();
        let market = sys
            .add_node(1, NodeKind::Market, 330.0, 100.0, Some(5))
            .unwrap();
        sys.add_link(1, LinkKind::PavedRoad, hub, market, true, 0.0);
        let foot = sys
            .transport_time_cost(hub, market, TransportMode::Foot)
            .unwrap();
        let cart = sys
            .transport_time_cost(hub, market, TransportMode::Cart)
            .unwrap();
        assert!(foot.distance > 29.0 && foot.distance < 31.0);
        assert!(foot.days > 0.0 && foot.cost > 0.0);
        assert!(cart.days < foot.days, "cart should be faster than walking");
        assert!(cart.cost > foot.cost, "cart should cost more than walking");
        assert!(sys.best_transport(hub, market, TechEra::Metallurgy).is_some());
        assert!(sys
            .transport_time_cost(hub, market, TransportMode::Rail)
            .is_none());
    }

    #[test]
    fn vehicles_unlock_with_era_and_terminals() {
        assert_eq!(
            available_modes(TechEra::StoneAndFire),
            vec![TransportMode::Foot]
        );
        let agri = available_modes(TechEra::Agriculture);
        assert!(agri.contains(&TransportMode::PackHorse));
        assert!(agri.contains(&TransportMode::Boat));
        assert!(!agri.contains(&TransportMode::Cart));
        assert!(available_modes(TechEra::Metallurgy).contains(&TransportMode::Cart));
        assert!(available_modes(TechEra::Engineering).contains(&TransportMode::Rail));
        assert!(available_modes(TechEra::Computing).contains(&TransportMode::Truck));

        let early = VehicleFleet::for_era(1, TechEra::StoneAndFire, 100, false, false);
        assert!(early.has(TransportMode::Foot));
        assert!(!early.has(TransportMode::PackHorse));
        let port = VehicleFleet::for_era(1, TechEra::Agriculture, 100, true, false);
        assert!(port.has(TransportMode::Boat));
        let rail = VehicleFleet::for_era(1, TechEra::Engineering, 300, true, true);
        assert!(rail.has(TransportMode::Rail));
        assert!(rail.total_capacity() > early.total_capacity());
    }

    #[test]
    fn neglected_link_fails_and_maintenance_restores_it() {
        let mut sys = InfrastructureSystem::new(5);
        let hub = sys.add_node(1, NodeKind::Settlement, 50.0, 50.0, None).unwrap();
        let home = sys
            .add_node(1, NodeKind::Home, 70.0, 50.0, Some(9))
            .unwrap();
        let id = sys
            .add_link(1, LinkKind::DirtRoad, hub, home, true, 0.0)
            .unwrap();
        sys.recompute_tribe(1);
        assert!(sys.is_connected(hub, home, NetworkKind::Road));

        sys.link_mut(id).unwrap().condition = 0.08;
        let failures = sys.wear_links(1, 1.0);
        assert_eq!(failures, 1);
        assert!(!sys.link(id).unwrap().active);
        assert!(!sys.is_connected(hub, home, NetworkKind::Road));
        sys.recompute_tribe(1);
        assert!(sys.coverage_for(1).road < 0.01);
        assert!(sys.stats.links_failed >= 1);

        let mut materials = 100.0;
        let spent = sys.maintain_links(1, &mut materials, 40.0, 4.0);
        assert!(spent > 0.0);
        assert!(sys.link(id).unwrap().condition > 0.35);
        assert!(sys.link(id).unwrap().active);
        assert!(materials < 100.0);
        sys.recompute_tribe(1);
        assert!(sys.coverage_for(1).road > 0.99);
    }

    /// Settlement paving is wired to the era gate: a trail inside the disc
    /// becomes cobble at Metallurgy, a road outside the disc is left alone,
    /// and a Stone & Fire settlement keeps its footpaths.
    #[test]
    fn era_road_paving_reaches_stone_inside_the_settlement() {
        let mut planet = Planet::flat_test();
        planet.paint_road(100.0, 300.0, 140.0, 300.0, RoadSurface::Trail);
        // The painted street meanders, so pick a real road tile near the
        // settlement centre rather than assuming the exact centre is paved.
        let mut inside = 0;
        for y in 294..=306 {
            for x in 114..=126 {
                let idx = y * GRID_W + x;
                if planet.road[idx] >= crate::sim::planet::ROAD_TILE_MIN {
                    inside = idx;
                }
            }
        }
        assert!(inside != 0, "painted settlement street not found");
        let outside = planet.idx_at(400.0, 300.0);
        planet.road[outside] = RoadSurface::Trail.strength();
        planet.road_surface[outside] = RoadSurface::Trail as u8;

        let sys = InfrastructureSystem::new(9);
        for _ in 0..8 {
            sys.pave_settlement_streets(&mut planet, 120.0, 300.0, 40.0, TechEra::Metallurgy);
        }
        assert_eq!(planet.road_surface[inside], RoadSurface::Paved as u8);
        assert_eq!(planet.road_surface[outside], RoadSurface::Trail as u8);

        let mut early = Planet::flat_test();
        early.paint_road(200.0, 300.0, 240.0, 300.0, RoadSurface::Trail);
        let mut path = 0;
        for y in 294..=306 {
            for x in 214..=226 {
                let idx = y * GRID_W + x;
                if early.road[idx] >= crate::sim::planet::ROAD_TILE_MIN {
                    path = idx;
                }
            }
        }
        assert!(path != 0, "painted early street not found");
        for _ in 0..4 {
            sys.pave_settlement_streets(&mut early, 220.0, 300.0, 40.0, TechEra::StoneAndFire);
        }
        assert_eq!(early.road_surface[path], RoadSurface::Trail as u8);
    }

    #[test]
    fn large_network_is_bounded_and_fast() {
        let mut sys = InfrastructureSystem::new(13);
        let hub = sys.add_node(1, NodeKind::Settlement, 400.0, 200.0, None).unwrap();
        // Attempt far more nodes than the per-tribe cap allows.
        for i in 0..2_000 {
            let _ = sys.add_node(
                1,
                NodeKind::Home,
                (400.0 + (i % 40) as f32) * 1.0,
                (180.0 + (i / 40) as f32).min(600.0),
                Some(10_000 + i as u32),
            );
        }
        assert!(sys.nodes.len() <= MAX_NODES_PER_TRIBE);
        let node_ids: Vec<u32> = sys.nodes.iter().map(|n| n.id).collect();
        for (i, &a) in node_ids.iter().enumerate() {
            let b = node_ids[(i + 1) % node_ids.len()];
            let _ = sys.add_link(1, LinkKind::DirtRoad, a, b, true, 0.0);
        }
        assert!(sys.links.len() <= MAX_LINKS_PER_TRIBE);
        let started = Instant::now();
        for _ in 0..40 {
            sys.recompute_tribe(1);
        }
        let elapsed = started.elapsed().as_millis();
        assert!(
            elapsed < 4_000,
            "bounded recompute took {} ms for {} nodes",
            elapsed,
            sys.nodes.len()
        );
        assert!(sys.links.len() <= MAX_LINKS);
    }
}
