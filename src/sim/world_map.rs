//! Hierarchical multi-scale world foundation.
//!
//! The existing `Planet` remains the authoritative, high-resolution map of the
//! home region. `WorldMap` adds a deterministic planet-wide hierarchy above and
//! below it:
//!
//! ```text
//! Planet chunk  (5120 x 2560 world units)
//!   Region chunk (1280 x  640)   <- the existing Planet is one region
//!     Settlement chunk (320 x 160)
//!       Local chunk (80 x 40)    <- person / building-interior detail
//! ```
//!
//! Only chunks that intersect the current camera are materialised. The number
//! of resident chunks is hard-capped, so walking from planet view down to an
//! interior never allocates the whole world. Every generated value is a pure
//! function of `(seed, level, chunk, cell)`, which keeps streaming order
//! independent results.
//!
//! This module deliberately does not touch the economic, conflict or language
//! systems. It exposes data and hooks they can opt into later.

// The public surface is a foundation: several accessors are consumed by tests
// now and by future gameplay/UI layers later, so not every entry point has a
// call site in the current binary yet.
#![allow(dead_code)]

use crate::sim::planet::{classify_biome, Biome, Planet, GRID_H, GRID_W};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Width of the abstract world in home-region tiles. X wraps.
pub const WORLD_W: u32 = 20_480;
/// Height of the abstract world in home-region tiles. Y is bounded.
pub const WORLD_H: u32 = 10_240;
/// Cells per chunk side. Every level uses the same storage footprint.
pub const CHUNK_CELLS: usize = 64;
/// Hard cap on resident chunks. This is the streaming memory bound.
pub const MAX_ACTIVE_CHUNKS: usize = 64;
/// Chunks generated per `stream` call when the caller uses the default budget.
pub const STREAM_BUDGET: usize = 6;
/// Maximum resident discovery records.
pub const MAX_DISCOVERY_RECORDS: usize = 4_096;
/// Maximum buffered discovery events.
pub const MAX_DISCOVERY_EVENTS: usize = 128;
/// Maximum named landmarks.
pub const MAX_LANDMARKS: usize = 24;
/// Deepest supported camera zoom (pixels per world unit).
pub const MAX_DEEP_ZOOM: f32 = 256.0;
/// Lowest supported camera zoom.
pub const MIN_WORLD_ZOOM: f32 = 0.05;

const MACRO_W: usize = 256;
const MACRO_H: usize = 128;
const HOME_OVERLAY_W: usize = 160;
const HOME_OVERLAY_H: usize = 80;
const MAX_INFRA_NODES: usize = 512;
const MAX_INFRA_EDGES: usize = 1_024;

// ---------------------------------------------------------------------------
// Coordinates and hierarchy
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorldPos {
    pub x: f32,
    pub y: f32,
}

impl WorldPos {
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    pub fn wrapped(self) -> Self {
        Self {
            x: wrap_x(self.x),
            y: self.y.clamp(0.0, WORLD_H as f32 - 0.001),
        }
    }

    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    pub fn distance(self, other: Self) -> f32 {
        self.distance_sq(other).sqrt()
    }

    pub fn distance_sq(self, other: Self) -> f32 {
        let dx = wrapped_delta(self.x, other.x);
        let dy = self.y - other.y;
        dx * dx + dy * dy
    }
}

#[inline]
fn wrap_x(x: f32) -> f32 {
    x.rem_euclid(WORLD_W as f32)
}

#[inline]
fn wrapped_delta(a: f32, b: f32) -> f32 {
    let mut d = a - b;
    let w = WORLD_W as f32;
    if d > w * 0.5 {
        d -= w;
    } else if d < -w * 0.5 {
        d += w;
    }
    d
}

/// Data resolution of a chunk. `Local` is used by both the person and the
/// interior camera tiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ChunkLevel {
    Planet,
    Region,
    Settlement,
    Local,
}

impl ChunkLevel {
    pub const ALL: [ChunkLevel; 4] = [
        ChunkLevel::Planet,
        ChunkLevel::Region,
        ChunkLevel::Settlement,
        ChunkLevel::Local,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            ChunkLevel::Planet => "planet",
            ChunkLevel::Region => "region",
            ChunkLevel::Settlement => "settlement",
            ChunkLevel::Local => "local",
        }
    }

    pub const fn index(self) -> usize {
        match self {
            ChunkLevel::Planet => 0,
            ChunkLevel::Region => 1,
            ChunkLevel::Settlement => 2,
            ChunkLevel::Local => 3,
        }
    }

    pub const fn from_index(index: usize) -> Self {
        match index {
            0 => ChunkLevel::Planet,
            1 => ChunkLevel::Region,
            2 => ChunkLevel::Settlement,
            _ => ChunkLevel::Local,
        }
    }

    /// Chunk size in world units.
    pub const fn chunk_size(self) -> (u32, u32) {
        match self {
            ChunkLevel::Planet => (5_120, 2_560),
            ChunkLevel::Region => (1_280, 640),
            ChunkLevel::Settlement => (320, 160),
            ChunkLevel::Local => (80, 40),
        }
    }

    pub const fn chunks_x(self) -> i32 {
        (WORLD_W / self.chunk_size().0) as i32
    }

    pub const fn chunks_y(self) -> i32 {
        (WORLD_H / self.chunk_size().1) as i32
    }

    pub fn total_chunks(self) -> usize {
        self.chunks_x() as usize * self.chunks_y() as usize
    }

    pub fn cell_size(self) -> (f32, f32) {
        let (w, h) = self.chunk_size();
        (w as f32 / CHUNK_CELLS as f32, h as f32 / CHUNK_CELLS as f32)
    }

    pub fn parent(self) -> Option<ChunkLevel> {
        match self {
            ChunkLevel::Planet => None,
            ChunkLevel::Region => Some(ChunkLevel::Planet),
            ChunkLevel::Settlement => Some(ChunkLevel::Region),
            ChunkLevel::Local => Some(ChunkLevel::Settlement),
        }
    }
}

/// Address of one chunk. Construction normalises wrapped X and clamped Y.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChunkKey {
    pub level: ChunkLevel,
    pub cx: u16,
    pub cy: u16,
}

impl ChunkKey {
    pub fn new(level: ChunkLevel, cx: i32, cy: i32) -> Self {
        let width = level.chunks_x();
        let height = level.chunks_y();
        let x = cx.rem_euclid(width) as u16;
        let y = cy.clamp(0, height - 1) as u16;
        Self {
            level,
            cx: x,
            cy: y,
        }
    }

    pub fn from_world(level: ChunkLevel, pos: WorldPos) -> Self {
        let (w, h) = level.chunk_size();
        let x = (wrap_x(pos.x) / w as f32).floor() as i32;
        let y = (pos.y.clamp(0.0, WORLD_H as f32 - 0.001) / h as f32).floor() as i32;
        Self::new(level, x, y)
    }

    pub fn origin(self) -> WorldPos {
        let (w, h) = self.level.chunk_size();
        WorldPos::new(self.cx as f32 * w as f32, self.cy as f32 * h as f32)
    }

    pub fn size(self) -> (f32, f32) {
        let (w, h) = self.level.chunk_size();
        (w as f32, h as f32)
    }

    pub fn center(self) -> WorldPos {
        let (w, h) = self.size();
        let o = self.origin();
        WorldPos::new(o.x + w * 0.5, o.y + h * 0.5)
    }

    pub fn cell_world(self, lx: usize, ly: usize) -> WorldPos {
        let (cw, ch) = self.level.cell_size();
        let o = self.origin();
        WorldPos::new(
            o.x + (lx.min(CHUNK_CELLS - 1) as f32 + 0.5) * cw,
            o.y + (ly.min(CHUNK_CELLS - 1) as f32 + 0.5) * ch,
        )
    }

    /// Local cell containing `pos`, or `None` if the position is outside this
    /// chunk. X never needs seam handling because chunks tile exactly.
    pub fn index_of(self, pos: WorldPos) -> Option<usize> {
        let o = self.origin();
        let (w, h) = self.size();
        let mut dx = pos.x - o.x;
        if dx < 0.0 {
            dx += WORLD_W as f32;
        }
        let dy = pos.y - o.y;
        if dx < 0.0 || dy < 0.0 || dx >= w || dy >= h {
            return None;
        }
        let (cw, ch) = self.level.cell_size();
        let lx = (dx / cw).floor() as usize;
        let ly = (dy / ch).floor() as usize;
        if lx < CHUNK_CELLS && ly < CHUNK_CELLS {
            Some(ly * CHUNK_CELLS + lx)
        } else {
            None
        }
    }

    pub fn parent(self) -> Option<Self> {
        self.level.parent().map(|level| {
            let (pw, ph) = level.chunk_size();
            let (w, h) = self.level.chunk_size();
            let rel_x = (self.cx as u32 * w) / pw;
            let rel_y = (self.cy as u32 * h) / ph;
            Self::new(level, rel_x as i32, rel_y as i32)
        })
    }

    /// Four-by-four children. The hierarchy intentionally uses a 4x4 split so
    /// every parent has 16 direct children at every level.
    pub fn children(self) -> Vec<Self> {
        let level = match self.level {
            ChunkLevel::Planet => ChunkLevel::Region,
            ChunkLevel::Region => ChunkLevel::Settlement,
            ChunkLevel::Settlement => ChunkLevel::Local,
            ChunkLevel::Local => return Vec::new(),
        };
        let base_x = self.cx as i32 * 4;
        let base_y = self.cy as i32 * 4;
        let mut out = Vec::with_capacity(16);
        for oy in 0..4 {
            for ox in 0..4 {
                out.push(Self::new(level, base_x + ox, base_y + oy));
            }
        }
        out
    }

    pub fn distance_to(self, pos: WorldPos) -> f32 {
        self.center().distance(pos)
    }
}

// ---------------------------------------------------------------------------
// Camera and zoom tiers
// ---------------------------------------------------------------------------

/// Continuous camera tiers. `Person` and `Interior` both read the same local
/// chunks; the split lets the UI switch presentation without changing the data
/// budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ZoomTier {
    Planet,
    Region,
    Settlement,
    Person,
    Interior,
}

impl ZoomTier {
    pub const ALL: [ZoomTier; 5] = [
        ZoomTier::Planet,
        ZoomTier::Region,
        ZoomTier::Settlement,
        ZoomTier::Person,
        ZoomTier::Interior,
    ];

    /// Thresholds are in screen pixels per world unit (the unit used by the
    /// existing `earth_zoom`).
    pub fn from_zoom(zoom: f32) -> Self {
        if !zoom.is_finite() || zoom < 0.75 {
            Self::Planet
        } else if zoom < 3.0 {
            Self::Region
        } else if zoom < 12.0 {
            Self::Settlement
        } else if zoom < 48.0 {
            Self::Person
        } else {
            Self::Interior
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Planet => "Planet",
            Self::Region => "Region",
            Self::Settlement => "Settlement",
            Self::Person => "Person",
            Self::Interior => "Close-up",
        }
    }

    pub const fn chunk_level(self) -> ChunkLevel {
        match self {
            Self::Planet => ChunkLevel::Planet,
            Self::Region => ChunkLevel::Region,
            Self::Settlement => ChunkLevel::Settlement,
            Self::Person | Self::Interior => ChunkLevel::Local,
        }
    }

    /// A representative zoom for UI buttons/tests.
    pub const fn zoom(self) -> f32 {
        match self {
            Self::Planet => 0.6,
            Self::Region => 1.75,
            Self::Settlement => 8.0,
            Self::Person => 24.0,
            Self::Interior => 96.0,
        }
    }

    pub const fn index(self) -> usize {
        match self {
            Self::Planet => 0,
            Self::Region => 1,
            Self::Settlement => 2,
            Self::Person => 3,
            Self::Interior => 4,
        }
    }
}

/// Camera state in world units. The UI keeps its own `earth_center/earth_zoom`
/// but mirrors it here through `WorldMap::stream_home`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldCamera {
    pub focus: WorldPos,
    pub zoom: f32,
    pub viewport: [f32; 2],
}

impl WorldCamera {
    pub const MIN_ZOOM: f32 = MIN_WORLD_ZOOM;
    pub const MAX_ZOOM: f32 = MAX_DEEP_ZOOM;

    pub fn new(focus: WorldPos, zoom: f32, viewport: [f32; 2]) -> Self {
        let mut cam = Self {
            focus: focus.wrapped(),
            zoom: zoom.clamp(Self::MIN_ZOOM, Self::MAX_ZOOM),
            viewport: [
                viewport[0].max(1.0).min(16_384.0),
                viewport[1].max(1.0).min(16_384.0),
            ],
        };
        if !cam.zoom.is_finite() {
            cam.zoom = 1.0;
        }
        cam
    }

    pub fn set_zoom(&mut self, zoom: f32) {
        if zoom.is_finite() {
            self.zoom = zoom.clamp(Self::MIN_ZOOM, Self::MAX_ZOOM);
        }
    }

    pub fn tier(&self) -> ZoomTier {
        ZoomTier::from_zoom(self.zoom)
    }

    /// World-space bounds of the viewport, expanded by one chunk of margin by
    /// the caller when needed. Returned max may exceed `WORLD_H`; X may exceed
    /// `WORLD_W` and is handled with wrapping in `visible_chunks`.
    pub fn world_view_rect(&self) -> (WorldPos, WorldPos) {
        let half_w = self.viewport[0] / (2.0 * self.zoom.max(0.0001));
        let half_h = self.viewport[1] / (2.0 * self.zoom.max(0.0001));
        (
            WorldPos::new(self.focus.x - half_w, self.focus.y - half_h),
            WorldPos::new(self.focus.x + half_w, self.focus.y + half_h),
        )
    }

    /// Chunks of `level` intersecting the viewport plus a one-chunk margin,
    /// nearest first. The result is truncated to `cap`.
    pub fn visible_chunks(&self, level: ChunkLevel, cap: usize) -> Vec<ChunkKey> {
        let (min, max) = self.world_view_rect();
        let (cw, ch) = level.chunk_size();
        let cw = cw as f32;
        let ch = ch as f32;

        let span_x = max.x - min.x;
        let start_x = if span_x >= WORLD_W as f32 {
            0
        } else {
            (min.x / cw).floor() as i32 - 1
        };
        let end_x = if span_x >= WORLD_W as f32 {
            level.chunks_x() - 1
        } else {
            (max.x / cw).floor() as i32 + 1
        };
        let start_y = ((min.y / ch).floor() as i32 - 1).max(0);
        let end_y = ((max.y / ch).floor() as i32 + 1).min(level.chunks_y() - 1);

        let mut set = BTreeSet::new();
        if start_y <= end_y {
            for cy in start_y..=end_y {
                for cx in start_x..=end_x {
                    set.insert(ChunkKey::new(level, cx, cy));
                }
            }
        }

        let mut keys: Vec<ChunkKey> = set.into_iter().collect();
        keys.sort_by(|a, b| {
            let da = a.center().distance_sq(self.focus);
            let db = b.center().distance_sq(self.focus);
            da.total_cmp(&db).then_with(|| a.cmp(b))
        });
        keys.truncate(cap.max(1).min(MAX_ACTIVE_CHUNKS));
        keys
    }
}

// ---------------------------------------------------------------------------
// Chunk data
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkCell {
    pub elevation: u8,
    pub moisture: u8,
    pub temperature: i8,
    pub biome: Biome,
    /// Generic richness of the locally dominant resource, 0..255.
    pub resource: u8,
    /// Road wear carried over from the home Planet (0 for distant chunks).
    pub road: u8,
}

impl ChunkCell {
    pub fn elevation_f32(self) -> f32 {
        self.elevation as f32 / 255.0
    }

    pub fn moisture_f32(self) -> f32 {
        self.moisture as f32 / 255.0
    }

    pub fn temperature_c(self) -> f32 {
        self.temperature as f32
    }

    pub fn is_water(self) -> bool {
        self.biome.is_water()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResourceKind {
    FertileSoil,
    FreshWater,
    Timber,
    Ore,
    Fuel,
    Fish,
    RareMetals,
}

impl ResourceKind {
    pub const ALL: [ResourceKind; 7] = [
        ResourceKind::FertileSoil,
        ResourceKind::FreshWater,
        ResourceKind::Timber,
        ResourceKind::Ore,
        ResourceKind::Fuel,
        ResourceKind::Fish,
        ResourceKind::RareMetals,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::FertileSoil => "fertile soil",
            Self::FreshWater => "fresh water",
            Self::Timber => "timber",
            Self::Ore => "ore",
            Self::Fuel => "fuel",
            Self::Fish => "fish",
            Self::RareMetals => "rare metals",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ResourcePotential {
    pub soil: f32,
    pub fresh_water: f32,
    pub timber: f32,
    pub ore: f32,
    pub fuel: f32,
    pub fish: f32,
}

impl ResourcePotential {
    pub fn get(self, kind: ResourceKind) -> f32 {
        match kind {
            ResourceKind::FertileSoil => self.soil,
            ResourceKind::FreshWater => self.fresh_water,
            ResourceKind::Timber => self.timber,
            ResourceKind::Ore => self.ore,
            ResourceKind::Fuel => self.fuel,
            ResourceKind::Fish => self.fish,
            ResourceKind::RareMetals => self.ore * 0.25,
        }
    }

    pub fn total(self) -> f32 {
        self.soil + self.fresh_water + self.timber + self.ore + self.fuel + self.fish
    }

    pub fn dominant(self) -> Option<ResourceKind> {
        let mut best = None;
        let mut score = 0.02;
        for kind in ResourceKind::ALL {
            let v = self.get(kind);
            if v > score {
                score = v;
                best = Some(kind);
            }
        }
        best
    }

    fn normalised(mut self) -> Self {
        self.soil = self.soil.clamp(0.0, 1.0);
        self.fresh_water = self.fresh_water.clamp(0.0, 1.0);
        self.timber = self.timber.clamp(0.0, 1.0);
        self.ore = self.ore.clamp(0.0, 1.0);
        self.fuel = self.fuel.clamp(0.0, 1.0);
        self.fish = self.fish.clamp(0.0, 1.0);
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResourceDeposit {
    pub kind: ResourceKind,
    pub pos: WorldPos,
    pub richness: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FeatureKind {
    Landfall,
    SettlementSite,
    FreshwaterSpring,
    Cave,
    Ruin,
    Dock,
    Farmland,
    Well,
    RoadJunction,
    InteriorEntrance,
}

impl FeatureKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Landfall => "landfall",
            Self::SettlementSite => "settlement site",
            Self::FreshwaterSpring => "freshwater spring",
            Self::Cave => "cave",
            Self::Ruin => "ruin",
            Self::Dock => "dock",
            Self::Farmland => "farmland",
            Self::Well => "well",
            Self::RoadJunction => "road junction",
            Self::InteriorEntrance => "interior entrance",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChunkFeature {
    pub kind: FeatureKind,
    pub pos: WorldPos,
    pub richness: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WorldChunk {
    pub key: ChunkKey,
    /// Row-major, `CHUNK_CELLS * CHUNK_CELLS` entries.
    pub cells: Vec<ChunkCell>,
    pub resources: ResourcePotential,
    pub deposits: Vec<ResourceDeposit>,
    pub features: Vec<ChunkFeature>,
}

impl WorldChunk {
    pub fn cell(&self, lx: usize, ly: usize) -> Option<ChunkCell> {
        if lx >= CHUNK_CELLS || ly >= CHUNK_CELLS {
            return None;
        }
        self.cells.get(ly * CHUNK_CELLS + lx).copied()
    }

    pub fn cell_at(&self, pos: WorldPos) -> Option<ChunkCell> {
        self.key
            .index_of(pos)
            .and_then(|idx| self.cells.get(idx).copied())
    }
}

// ---------------------------------------------------------------------------
// Discovery
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiscoveryStage {
    Unknown,
    Charted,
    Surveyed,
    Visited,
    Settled,
}

impl DiscoveryStage {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Charted => "charted",
            Self::Surveyed => "surveyed",
            Self::Visited => "visited",
            Self::Settled => "settled",
        }
    }

    pub const fn rank(self) -> u8 {
        match self {
            Self::Unknown => 0,
            Self::Charted => 1,
            Self::Surveyed => 2,
            Self::Visited => 3,
            Self::Settled => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LandmassKind {
    Continent,
    Ocean,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LandmassInfo {
    pub id: u16,
    pub name: String,
    pub kind: LandmassKind,
    pub center: WorldPos,
    pub area_cells: u32,
    pub home: bool,
    pub discovered: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LandmarkKind {
    NaturalWonder,
    AncientRuin,
    MountainPass,
    GreatLake,
    OldSettlement,
}

impl LandmarkKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::NaturalWonder => "natural wonder",
            Self::AncientRuin => "ancient ruin",
            Self::MountainPass => "mountain pass",
            Self::GreatLake => "great lake",
            Self::OldSettlement => "old settlement",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Landmark {
    pub id: u16,
    pub name: String,
    pub kind: LandmarkKind,
    pub pos: WorldPos,
    pub discovered: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DiscoveryEvent {
    Chunk {
        key: ChunkKey,
        stage: DiscoveryStage,
        tick: u64,
    },
    Landmark {
        id: u16,
        name: String,
        kind: LandmarkKind,
        tick: u64,
    },
    Landmass {
        id: u16,
        name: String,
        kind: LandmassKind,
        tick: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DiscoveryRecord {
    stage: DiscoveryStage,
    tick: u64,
}

// ---------------------------------------------------------------------------
// Infrastructure layers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InfraKind {
    Road,
    Water,
    Power,
}

impl InfraKind {
    pub const ALL: [InfraKind; 3] = [InfraKind::Road, InfraKind::Water, InfraKind::Power];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Road => "road",
            Self::Water => "water",
            Self::Power => "power",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InfraNode {
    pub id: u32,
    pub kind: InfraKind,
    pub pos: WorldPos,
    pub capacity: f32,
    pub online: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InfraEdge {
    pub a: u32,
    pub b: u32,
    pub kind: InfraKind,
    pub throughput: f32,
    pub condition: f32,
}

#[derive(Clone, Debug)]
pub struct InfraLayer {
    kind: InfraKind,
    nodes: Vec<InfraNode>,
    edges: Vec<InfraEdge>,
    next_id: u32,
    max_nodes: usize,
    max_edges: usize,
}

impl InfraLayer {
    pub fn new(kind: InfraKind) -> Self {
        Self {
            kind,
            nodes: Vec::new(),
            edges: Vec::new(),
            next_id: 1,
            max_nodes: MAX_INFRA_NODES,
            max_edges: MAX_INFRA_EDGES,
        }
    }

    pub fn kind(&self) -> InfraKind {
        self.kind
    }

    pub fn nodes(&self) -> &[InfraNode] {
        &self.nodes
    }

    pub fn edges(&self) -> &[InfraEdge] {
        &self.edges
    }

    pub fn node(&self, id: u32) -> Option<&InfraNode> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// Adds a node if the layer is below its hard cap.
    pub fn add_node(&mut self, pos: WorldPos, capacity: f32) -> Option<u32> {
        if self.nodes.len() >= self.max_nodes || !pos.is_finite() {
            return None;
        }
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.nodes.push(InfraNode {
            id,
            kind: self.kind,
            pos: pos.wrapped(),
            capacity: capacity.max(0.0),
            online: true,
        });
        Some(id)
    }

    pub fn remove_node(&mut self, id: u32) -> bool {
        let before = self.nodes.len();
        self.nodes.retain(|n| n.id != id);
        if self.nodes.len() == before {
            return false;
        }
        self.edges.retain(|e| e.a != id && e.b != id);
        true
    }

    /// Connects two nodes. The pair is undirected and duplicate links are
    /// rejected. Returns `false` for cap overflow, unknown nodes or kind
    /// mismatch.
    pub fn link(&mut self, a: u32, b: u32, throughput: f32, condition: f32) -> bool {
        if a == b || self.edges.len() >= self.max_edges {
            return false;
        }
        let (Some(na), Some(nb)) = (self.node(a), self.node(b)) else {
            return false;
        };
        if na.kind != self.kind || nb.kind != self.kind {
            return false;
        }
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        if self
            .edges
            .iter()
            .any(|e| (e.a == lo && e.b == hi) || (e.a == hi && e.b == lo))
        {
            return false;
        }
        self.edges.push(InfraEdge {
            a: lo,
            b: hi,
            kind: self.kind,
            throughput: throughput.max(0.0),
            condition: condition.clamp(0.0, 1.0),
        });
        true
    }

    pub fn edge_between(&self, a: u32, b: u32) -> Option<&InfraEdge> {
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        self.edges
            .iter()
            .find(|e| (e.a == lo && e.b == hi) || (e.a == hi && e.b == lo))
    }

    fn node_online(&self, id: u32) -> bool {
        self.node(id).map(|n| n.online).unwrap_or(false)
    }

    fn usable_edge(&self, e: &InfraEdge) -> bool {
        e.kind == self.kind && e.condition > 0.05 && self.node_online(e.a) && self.node_online(e.b)
    }

    /// Breadth-first reachability over usable edges.
    pub fn reachable(&self, from: u32, to: u32) -> bool {
        if from == to {
            return self.node_online(from);
        }
        if !self.node_online(from) || !self.node_online(to) {
            return false;
        }
        let mut seen = BTreeSet::new();
        let mut queue = VecDeque::new();
        seen.insert(from);
        queue.push_back(from);
        while let Some(cur) = queue.pop_front() {
            if cur == to {
                return true;
            }
            for e in &self.edges {
                if !self.usable_edge(e) {
                    continue;
                }
                let next = if e.a == cur {
                    Some(e.b)
                } else if e.b == cur {
                    Some(e.a)
                } else {
                    None
                };
                if let Some(next) = next {
                    if seen.insert(next) {
                        queue.push_back(next);
                    }
                }
            }
        }
        false
    }

    pub fn coverage_from(&self, from: u32) -> Vec<u32> {
        let mut out = Vec::new();
        if !self.node_online(from) {
            return out;
        }
        let mut seen = BTreeSet::new();
        let mut queue = VecDeque::new();
        seen.insert(from);
        queue.push_back(from);
        while let Some(cur) = queue.pop_front() {
            out.push(cur);
            for e in &self.edges {
                if !self.usable_edge(e) {
                    continue;
                }
                let next = if e.a == cur {
                    Some(e.b)
                } else if e.b == cur {
                    Some(e.a)
                } else {
                    None
                };
                if let Some(next) = next {
                    if seen.insert(next) {
                        queue.push_back(next);
                    }
                }
            }
        }
        out
    }

    /// Slow deterioration used by future economy/conflict layers. Returns the
    /// number of nodes that went offline this call.
    pub fn maintenance(&mut self, dt_years: f32, decay_per_year: f32) -> usize {
        if dt_years <= 0.0 || decay_per_year <= 0.0 {
            return 0;
        }
        let loss = (dt_years * decay_per_year).clamp(0.0, 1.0);
        let mut offline = 0;
        for e in &mut self.edges {
            e.condition = (e.condition - loss).clamp(0.0, 1.0);
        }
        for n in &mut self.nodes {
            let degraded = self
                .edges
                .iter()
                .filter(|e| e.a == n.id || e.b == n.id)
                .all(|e| e.condition < 0.08);
            if n.online && degraded {
                n.online = false;
                offline += 1;
            }
        }
        offline
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InfrastructureSummary {
    pub nodes: u16,
    pub links: u16,
    pub online_nodes: u16,
}

#[derive(Clone, Debug)]
pub struct InfrastructureLayers {
    pub roads: InfraLayer,
    pub water: InfraLayer,
    pub power: InfraLayer,
}

impl Default for InfrastructureLayers {
    fn default() -> Self {
        Self::new()
    }
}

impl InfrastructureLayers {
    pub fn new() -> Self {
        Self {
            roads: InfraLayer::new(InfraKind::Road),
            water: InfraLayer::new(InfraKind::Water),
            power: InfraLayer::new(InfraKind::Power),
        }
    }

    pub fn layer(&self, kind: InfraKind) -> &InfraLayer {
        match kind {
            InfraKind::Road => &self.roads,
            InfraKind::Water => &self.water,
            InfraKind::Power => &self.power,
        }
    }

    pub fn layer_mut(&mut self, kind: InfraKind) -> &mut InfraLayer {
        match kind {
            InfraKind::Road => &mut self.roads,
            InfraKind::Water => &mut self.water,
            InfraKind::Power => &mut self.power,
        }
    }

    pub fn total_nodes(&self) -> usize {
        self.roads.nodes.len() + self.water.nodes.len() + self.power.nodes.len()
    }

    pub fn total_edges(&self) -> usize {
        self.roads.edges.len() + self.water.edges.len() + self.power.edges.len()
    }

    pub fn summary_for_chunk(&self, key: ChunkKey) -> InfrastructureSummary {
        let inside = |p: WorldPos| ChunkKey::from_world(key.level, p) == key;
        let mut out = InfrastructureSummary::default();
        for layer in [&self.roads, &self.water, &self.power] {
            for n in &layer.nodes {
                if inside(n.pos) {
                    out.nodes = out.nodes.saturating_add(1);
                    if n.online {
                        out.online_nodes = out.online_nodes.saturating_add(1);
                    }
                }
            }
            for e in &layer.edges {
                let (Some(a), Some(b)) = (layer.node(e.a), layer.node(e.b)) else {
                    continue;
                };
                let midpoint = WorldPos::new((a.pos.x + b.pos.x) * 0.5, (a.pos.y + b.pos.y) * 0.5);
                if inside(a.pos) || inside(b.pos) || inside(midpoint.wrapped()) {
                    out.links = out.links.saturating_add(1);
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Interiors
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RoomKind {
    MainHall,
    Kitchen,
    Bedroom,
    Workshop,
    Storage,
    Stairwell,
    Courtyard,
}

impl RoomKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::MainHall => "main hall",
            Self::Kitchen => "kitchen",
            Self::Bedroom => "bedroom",
            Self::Workshop => "workshop",
            Self::Storage => "storage",
            Self::Stairwell => "stairwell",
            Self::Courtyard => "courtyard",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InteriorRoom {
    pub kind: RoomKind,
    /// Rectangles use the local chunk's 64x64 cell space.
    pub x: u8,
    pub y: u8,
    pub w: u8,
    pub h: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InteriorLayout {
    pub chunk: ChunkKey,
    pub rooms: Vec<InteriorRoom>,
    pub entrances: u8,
}

// ---------------------------------------------------------------------------
// Streaming stats
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamingStats {
    pub level: Option<ChunkLevel>,
    pub visible: usize,
    pub loaded: usize,
    pub evicted: usize,
    pub active: usize,
}

// ---------------------------------------------------------------------------
// Internal macro map + home overlay
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct MacroCell {
    elevation: f32,
    moisture: f32,
    temperature: f32,
    biome: Biome,
}

#[derive(Clone, Debug)]
struct HomeOverlay {
    cells: Vec<ChunkCell>,
}

impl HomeOverlay {
    fn sample_planet(planet: &Planet, origin: WorldPos) -> Self {
        let _ = origin;
        let mut cells = Vec::with_capacity(HOME_OVERLAY_W * HOME_OVERLAY_H);
        for oy in 0..HOME_OVERLAY_H {
            for ox in 0..HOME_OVERLAY_W {
                let tx = (((ox as f32 + 0.5) / HOME_OVERLAY_W as f32) * GRID_W as f32)
                    .floor()
                    .clamp(0.0, (GRID_W - 1) as f32) as usize;
                let ty = (((oy as f32 + 0.5) / HOME_OVERLAY_H as f32) * GRID_H as f32)
                    .floor()
                    .clamp(0.0, (GRID_H - 1) as f32) as usize;
                let idx = ty * GRID_W + tx;
                let biome = planet.biome[idx];
                let ore = planet.ore[idx];
                let resource = if ore > 0.08 {
                    (ore * 255.0).clamp(0.0, 255.0) as u8
                } else {
                    resource_for_biome(biome, planet.elevation[idx], planet.moisture[idx])
                };
                cells.push(ChunkCell {
                    elevation: (planet.elevation[idx] * 255.0).clamp(0.0, 255.0) as u8,
                    moisture: (planet.moisture[idx] * 255.0).clamp(0.0, 255.0) as u8,
                    temperature: planet.base_temp[idx].clamp(-80.0, 80.0) as i8,
                    biome,
                    resource,
                    road: planet.road[idx],
                });
            }
        }
        Self { cells }
    }

    fn sample(&self, pos: WorldPos, origin: WorldPos) -> Option<ChunkCell> {
        let ux = (pos.x - origin.x) / GRID_W as f32;
        let uy = (pos.y - origin.y) / GRID_H as f32;
        if !(0.0..1.0).contains(&ux) || !(0.0..1.0).contains(&uy) {
            return None;
        }
        let ox = (ux * HOME_OVERLAY_W as f32).floor() as usize;
        let oy = (uy * HOME_OVERLAY_H as f32).floor() as usize;
        self.cells
            .get(oy.min(HOME_OVERLAY_H - 1) * HOME_OVERLAY_W + ox.min(HOME_OVERLAY_W - 1))
            .copied()
    }
}

#[derive(Clone, Debug)]
struct HomeRegion {
    region: ChunkKey,
    origin: WorldPos,
    overlay: Option<HomeOverlay>,
}

impl HomeRegion {
    fn cell_at(&self, pos: WorldPos) -> Option<ChunkCell> {
        self.overlay
            .as_ref()
            .and_then(|o| o.sample(pos, self.origin))
    }
}

// ---------------------------------------------------------------------------
// WorldMap
// ---------------------------------------------------------------------------

pub struct WorldMap {
    seed: u64,
    macro_cells: Vec<MacroCell>,
    macro_landmass: Vec<u16>,
    landmasses: Vec<LandmassInfo>,
    landmarks: Vec<Landmark>,
    home: HomeRegion,
    active: BTreeMap<ChunkKey, WorldChunk>,
    camera: WorldCamera,
    discovery: BTreeMap<ChunkKey, DiscoveryRecord>,
    discovery_events: VecDeque<DiscoveryEvent>,
    infrastructure: InfrastructureLayers,
    stats: StreamingStats,
}

impl WorldMap {
    /// Generate a distant world without the home Planet overlay. Primarily
    /// useful for tests and for abstract worlds.
    pub fn new(seed: u64) -> Self {
        Self::build(seed, None)
    }

    /// Generate a world whose home region is resampled from the live Planet,
    /// so the existing high-detail map and the hierarchy agree at home.
    pub fn from_planet(seed: u64, planet: &Planet) -> Self {
        Self::build(seed, Some(planet))
    }

    fn build(seed: u64, planet: Option<&Planet>) -> Self {
        let seed = mix64(seed ^ 0xA13F_9C2D_77E1_0043);
        let home_region = ChunkKey::new(ChunkLevel::Region, 8, 8);
        let origin = home_region.origin();
        let overlay = planet.map(|p| HomeOverlay::sample_planet(p, origin));
        let home = HomeRegion {
            region: home_region,
            origin,
            overlay,
        };
        let macro_cells = generate_macro_cells(seed, &home);
        let (landmasses, macro_landmass) = classify_landmasses(seed, &macro_cells, origin);
        let landmarks = generate_landmarks(seed, &landmasses);
        let camera = WorldCamera::new(
            WorldPos::new(origin.x + 640.0, origin.y + 320.0),
            ZoomTier::Region.zoom(),
            [1_280.0, 640.0],
        );
        Self {
            seed,
            macro_cells,
            macro_landmass,
            landmasses,
            landmarks,
            home,
            active: BTreeMap::new(),
            camera,
            discovery: BTreeMap::new(),
            discovery_events: VecDeque::new(),
            infrastructure: InfrastructureLayers::new(),
            stats: StreamingStats::default(),
        }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn home_region(&self) -> ChunkKey {
        self.home.region
    }

    pub fn home_origin(&self) -> WorldPos {
        self.home.origin
    }

    pub fn home_settlement(&self) -> ChunkKey {
        ChunkKey::from_world(ChunkLevel::Settlement, self.home.region.center())
    }

    pub fn world_from_home(&self, x: f32, y: f32) -> WorldPos {
        WorldPos::new(self.home.origin.x + x, self.home.origin.y + y).wrapped()
    }

    pub fn home_from_world(&self, pos: WorldPos) -> (f32, f32) {
        let dx = wrapped_delta(pos.x, self.home.origin.x);
        (dx, pos.y - self.home.origin.y)
    }

    pub fn camera(&self) -> WorldCamera {
        self.camera
    }

    pub fn set_camera(&mut self, camera: WorldCamera) {
        self.camera = camera;
    }

    pub fn streaming_stats(&self) -> StreamingStats {
        self.stats
    }

    pub fn camera_from_home(&self, x: f32, y: f32, zoom: f32, viewport: [f32; 2]) -> WorldCamera {
        WorldCamera::new(self.world_from_home(x, y), zoom, viewport)
    }

    /// Convenience used by the UI: mirror `earth_center/earth_zoom` and stream
    /// the matching LOD.
    pub fn stream_home(
        &mut self,
        x: f32,
        y: f32,
        zoom: f32,
        viewport: [f32; 2],
        budget: usize,
    ) -> StreamingStats {
        let cam = self.camera_from_home(x, y, zoom, viewport);
        self.stream(&cam, budget)
    }

    pub fn stream_camera(&mut self, budget: usize) -> StreamingStats {
        let cam = self.camera;
        self.stream(&cam, budget)
    }

    /// Active-region LOD streaming. Evicts anything outside the current view,
    /// generates up to `budget` missing chunks and returns bounded statistics.
    pub fn stream(&mut self, camera: &WorldCamera, budget: usize) -> StreamingStats {
        let level = camera.tier().chunk_level();
        let desired = camera.visible_chunks(level, MAX_ACTIVE_CHUNKS);
        let desired_set: BTreeSet<ChunkKey> = desired.iter().copied().collect();

        let before = self.active.len();
        self.active.retain(|k, _| desired_set.contains(k));
        let evicted = before - self.active.len();

        let mut loaded = 0;
        for key in &desired {
            if loaded >= budget {
                break;
            }
            if !self.active.contains_key(key) {
                let chunk = self.generate_chunk(*key);
                self.active.insert(*key, chunk);
                loaded += 1;
            }
        }

        self.camera = *camera;
        self.stats = StreamingStats {
            level: Some(level),
            visible: desired.len(),
            loaded,
            evicted,
            active: self.active.len(),
        };
        self.stats
    }

    pub fn active_chunk_count(&self) -> usize {
        self.active.len()
    }

    pub fn active_chunks(&self) -> impl Iterator<Item = &WorldChunk> {
        self.active.values()
    }

    pub fn active_keys(&self) -> Vec<ChunkKey> {
        self.active.keys().copied().collect()
    }

    pub fn active_chunk(&self, key: ChunkKey) -> Option<&WorldChunk> {
        self.active.get(&key)
    }

    pub fn active_level(&self) -> Option<ChunkLevel> {
        self.stats.level
    }

    /// Directly sample any scale, whether or not its chunk is resident. Home
    /// cells come from the Planet overlay; distant cells are pure noise-based
    /// generation.
    pub fn sample_cell(&self, level: ChunkLevel, pos: WorldPos) -> ChunkCell {
        let key = ChunkKey::from_world(level, pos);
        if let Some(chunk) = self.active.get(&key) {
            if let Some(idx) = key.index_of(pos) {
                if let Some(cell) = chunk.cells.get(idx) {
                    return *cell;
                }
            }
        }
        let idx = key.index_of(pos).unwrap_or(0);
        self.generate_cell(key, idx % CHUNK_CELLS, idx / CHUNK_CELLS)
    }

    pub fn sample_cell_home(&self, level: ChunkLevel, x: f32, y: f32) -> ChunkCell {
        self.sample_cell(level, self.world_from_home(x, y))
    }

    pub fn biome_at(&self, pos: WorldPos) -> Biome {
        self.sample_cell(ChunkLevel::Local, pos).biome
    }

    pub fn landmasses(&self) -> &[LandmassInfo] {
        &self.landmasses
    }

    pub fn continents(&self) -> impl Iterator<Item = &LandmassInfo> {
        self.landmasses
            .iter()
            .filter(|l| l.kind == LandmassKind::Continent)
    }

    pub fn oceans(&self) -> impl Iterator<Item = &LandmassInfo> {
        self.landmasses
            .iter()
            .filter(|l| l.kind == LandmassKind::Ocean)
    }

    pub fn landmass_at(&self, pos: WorldPos) -> Option<&LandmassInfo> {
        let (mx, my) = self.macro_coords(pos);
        let id = *self.macro_landmass.get(my * MACRO_W + mx)?;
        if id == u16::MAX {
            None
        } else {
            self.landmasses.get(id as usize)
        }
    }

    pub fn landmarks(&self) -> &[Landmark] {
        &self.landmarks
    }

    pub fn infrastructure(&self) -> &InfrastructureLayers {
        &self.infrastructure
    }

    pub fn infrastructure_mut(&mut self) -> &mut InfrastructureLayers {
        &mut self.infrastructure
    }

    pub fn interior_at(&self, pos: WorldPos) -> InteriorLayout {
        let chunk = ChunkKey::from_world(ChunkLevel::Local, pos);
        let h = hash01(chunk.cx as i32, chunk.cy as i32, self.seed ^ 0x1D7E_0011);
        let mut rooms = vec![
            InteriorRoom {
                kind: RoomKind::MainHall,
                x: 2,
                y: 2,
                w: 28,
                h: 28,
            },
            InteriorRoom {
                kind: RoomKind::Kitchen,
                x: 34,
                y: 2,
                w: 14,
                h: 13,
            },
            InteriorRoom {
                kind: RoomKind::Workshop,
                x: 50,
                y: 2,
                w: 12,
                h: 13,
            },
            InteriorRoom {
                kind: RoomKind::Bedroom,
                x: 2,
                y: 34,
                w: 28,
                h: 28,
            },
            InteriorRoom {
                kind: RoomKind::Storage,
                x: 34,
                y: 34,
                w: 28,
                h: 13,
            },
        ];
        if h > 0.5 {
            rooms.push(InteriorRoom {
                kind: RoomKind::Courtyard,
                x: 34,
                y: 50,
                w: 28,
                h: 12,
            });
        } else {
            rooms.push(InteriorRoom {
                kind: RoomKind::Stairwell,
                x: 34,
                y: 50,
                w: 28,
                h: 12,
            });
        }
        InteriorLayout {
            chunk,
            rooms,
            entrances: 1 + (h * 3.0) as u8,
        }
    }

    pub fn memory_estimate_bytes(&self) -> usize {
        let mut bytes = std::mem::size_of::<Self>();
        bytes += self.macro_cells.capacity() * std::mem::size_of::<MacroCell>();
        bytes += self.macro_landmass.capacity() * std::mem::size_of::<u16>();
        bytes += self
            .landmasses
            .iter()
            .map(|l| std::mem::size_of::<LandmassInfo>() + l.name.capacity())
            .sum::<usize>();
        bytes += self
            .landmarks
            .iter()
            .map(|l| std::mem::size_of::<Landmark>() + l.name.capacity())
            .sum::<usize>();
        if let Some(overlay) = &self.home.overlay {
            bytes += overlay.cells.capacity() * std::mem::size_of::<ChunkCell>();
        }
        for chunk in self.active.values() {
            bytes += std::mem::size_of::<WorldChunk>();
            bytes += chunk.cells.capacity() * std::mem::size_of::<ChunkCell>();
            bytes += chunk.deposits.capacity() * std::mem::size_of::<ResourceDeposit>();
            bytes += chunk.features.capacity() * std::mem::size_of::<ChunkFeature>();
        }
        bytes += self.discovery.len()
            * (std::mem::size_of::<ChunkKey>() + std::mem::size_of::<DiscoveryRecord>());
        bytes += self.discovery_events.capacity() * std::mem::size_of::<DiscoveryEvent>();
        for layer in [
            &self.infrastructure.roads,
            &self.infrastructure.water,
            &self.infrastructure.power,
        ] {
            bytes += layer.nodes.capacity() * std::mem::size_of::<InfraNode>();
            bytes += layer.edges.capacity() * std::mem::size_of::<InfraEdge>();
        }
        bytes
    }

    // -----------------------------------------------------------------------
    // Discovery hooks
    // -----------------------------------------------------------------------

    pub fn discovery_stage(&self, key: ChunkKey) -> DiscoveryStage {
        self.discovery
            .get(&key)
            .map(|r| r.stage)
            .unwrap_or(DiscoveryStage::Unknown)
    }

    /// Raises a chunk's discovery stage. Returns true only when the stage
    /// advanced, so callers can emit their own consequences.
    pub fn discover(&mut self, key: ChunkKey, stage: DiscoveryStage, tick: u64) -> bool {
        if stage == DiscoveryStage::Unknown {
            return false;
        }
        if self.discovery.len() >= MAX_DISCOVERY_RECORDS && !self.discovery.contains_key(&key) {
            let victim = self
                .discovery
                .iter()
                .min_by_key(|(k, r)| (r.stage.rank(), r.tick, **k))
                .map(|(k, _)| *k);
            if let Some(victim) = victim {
                self.discovery.remove(&victim);
            }
        }
        let entry = self.discovery.entry(key).or_insert(DiscoveryRecord {
            stage: DiscoveryStage::Unknown,
            tick,
        });
        if stage.rank() <= entry.stage.rank() {
            return false;
        }
        entry.stage = stage;
        entry.tick = tick;
        self.push_event(DiscoveryEvent::Chunk { key, stage, tick });
        true
    }

    pub fn discover_landmark(&mut self, id: u16, tick: u64) -> bool {
        let Some(lm) = self.landmarks.get_mut(id as usize) else {
            return false;
        };
        if lm.discovered {
            return false;
        }
        lm.discovered = true;
        let event = DiscoveryEvent::Landmark {
            id: lm.id,
            name: lm.name.clone(),
            kind: lm.kind,
            tick,
        };
        self.push_event(event);
        true
    }

    pub fn discover_landmass(&mut self, id: u16, tick: u64) -> bool {
        let Some(lm) = self.landmasses.get_mut(id as usize) else {
            return false;
        };
        if lm.discovered {
            return false;
        }
        lm.discovered = true;
        let event = DiscoveryEvent::Landmass {
            id: lm.id,
            name: lm.name.clone(),
            kind: lm.kind,
            tick,
        };
        self.push_event(event);
        true
    }

    /// Charts every chunk in the current camera and any landmass/ocean whose
    /// centre is in view. Typical hook for a "camera reveals map" UI.
    pub fn auto_chart_visible(&mut self, tick: u64) -> usize {
        self.discover_visible(DiscoveryStage::Charted, tick)
    }

    pub fn discover_visible(&mut self, stage: DiscoveryStage, tick: u64) -> usize {
        if stage == DiscoveryStage::Unknown {
            return 0;
        }
        let cam = self.camera;
        let keys = cam.visible_chunks(cam.tier().chunk_level(), MAX_ACTIVE_CHUNKS);
        let mut changed = 0;
        for key in keys {
            if self.discover(key, stage, tick) {
                changed += 1;
            }
        }

        if stage.rank() >= DiscoveryStage::Charted.rank() {
            let (min, max) = cam.world_view_rect();
            let span_x = (max.x - min.x).max(1.0);
            let span_y = (max.y - min.y).max(1.0);
            let mut landmarks = Vec::new();
            for (idx, lm) in self.landmarks.iter().enumerate() {
                if !lm.discovered
                    && wrapped_delta(lm.pos.x, cam.focus.x).abs() <= span_x * 0.5
                    && (lm.pos.y - cam.focus.y).abs() <= span_y * 0.5
                {
                    landmarks.push(idx as u16);
                }
            }
            for id in landmarks {
                if self.discover_landmark(id, tick) {
                    changed += 1;
                }
            }
            let mut masses = Vec::new();
            for (idx, lm) in self.landmasses.iter().enumerate() {
                if !lm.discovered
                    && wrapped_delta(lm.center.x, cam.focus.x).abs() <= span_x * 0.5
                    && (lm.center.y - cam.focus.y).abs() <= span_y * 0.5
                {
                    masses.push(idx as u16);
                }
            }
            for id in masses {
                if self.discover_landmass(id, tick) {
                    changed += 1;
                }
            }
        }
        changed
    }

    pub fn take_discovery_events(&mut self) -> Vec<DiscoveryEvent> {
        self.discovery_events.drain(..).collect()
    }

    pub fn discovered_chunk_count(&self) -> usize {
        self.discovery.len()
    }

    pub fn discovered_fraction(&self, level: ChunkLevel) -> f32 {
        let n = self.discovery.keys().filter(|k| k.level == level).count() as f32;
        n / level.total_chunks().max(1) as f32
    }

    fn push_event(&mut self, event: DiscoveryEvent) {
        if self.discovery_events.len() >= MAX_DISCOVERY_EVENTS {
            self.discovery_events.pop_front();
        }
        self.discovery_events.push_back(event);
    }

    // -----------------------------------------------------------------------
    // Generation
    // -----------------------------------------------------------------------

    fn generate_chunk(&self, key: ChunkKey) -> WorldChunk {
        let mut cells = Vec::with_capacity(CHUNK_CELLS * CHUNK_CELLS);
        for ly in 0..CHUNK_CELLS {
            for lx in 0..CHUNK_CELLS {
                cells.push(self.generate_cell(key, lx, ly));
            }
        }
        let resources = aggregate_resources(&cells);
        let deposits = generate_deposits(self.seed, key, &cells);
        let features = generate_features(self.seed, key, &cells, resources);
        WorldChunk {
            key,
            cells,
            resources,
            deposits,
            features,
        }
    }

    fn generate_cell(&self, key: ChunkKey, lx: usize, ly: usize) -> ChunkCell {
        let pos = key.cell_world(lx, ly);
        if let Some(cell) = self.home.cell_at(pos) {
            return cell;
        }

        let (macro_e, macro_m) = self.sample_macro(pos);
        let (feature, period, amp) = match key.level {
            ChunkLevel::Planet => (1_280.0, 16, 0.040),
            ChunkLevel::Region => (160.0, 128, 0.065),
            ChunkLevel::Settlement => (20.0, 1_024, 0.080),
            ChunkLevel::Local => (2.5, 8_192, 0.055),
        };
        let detail = fbm_periodic(
            pos.x / feature,
            pos.y / feature,
            period,
            self.seed ^ 0xD17A_1100,
            2,
        );
        let fine = fbm_periodic(
            pos.x / (feature * 0.5),
            pos.y / (feature * 0.5),
            period * 2,
            self.seed ^ 0x51F7_2200,
            2,
        );

        let e = (macro_e + (detail - 0.5) * amp + (fine - 0.5) * amp * 0.45).clamp(0.005, 0.995);
        let m = (macro_m + (fine - 0.5) * 0.16).clamp(0.0, 1.0);
        let lat = pos.y / WORLD_H as f32 * 2.0 - 1.0;
        let temp =
            32.0 - 54.0 * lat.abs().powf(1.35) - (e - 0.44).max(0.0) * 42.0 + (detail - 0.5) * 3.0;
        let biome = classify_biome(e, m, temp);
        let ore = if matches!(biome, Biome::Mountain | Biome::SnowPeak) {
            ((e - 0.58) / 0.42).clamp(0.0, 1.0) * (0.55 + 0.45 * detail)
        } else if !biome.is_water() && e > 0.56 {
            0.12 * detail
        } else {
            0.0
        };

        ChunkCell {
            elevation: (e * 255.0).round().clamp(0.0, 255.0) as u8,
            moisture: (m * 255.0).round().clamp(0.0, 255.0) as u8,
            temperature: temp.round().clamp(-80.0, 80.0) as i8,
            biome,
            resource: resource_for_biome(biome, e, m).max((ore * 255.0) as u8),
            road: 0,
        }
    }

    fn sample_macro(&self, pos: WorldPos) -> (f32, f32) {
        let mx = wrap_x(pos.x) / WORLD_W as f32 * MACRO_W as f32 - 0.5;
        let my = pos.y / WORLD_H as f32 * MACRO_H as f32 - 0.5;
        let x0 = mx.floor() as i32;
        let y0 = my.floor() as i32;
        let tx = mx - x0 as f32;
        let ty = my - y0 as f32;
        let xa = x0.rem_euclid(MACRO_W as i32) as usize;
        let xb = (x0 + 1).rem_euclid(MACRO_W as i32) as usize;
        let ya = y0.clamp(0, MACRO_H as i32 - 1) as usize;
        let yb = (y0 + 1).clamp(0, MACRO_H as i32 - 1) as usize;
        let c00 = self.macro_cells[ya * MACRO_W + xa];
        let c10 = self.macro_cells[ya * MACRO_W + xb];
        let c01 = self.macro_cells[yb * MACRO_W + xa];
        let c11 = self.macro_cells[yb * MACRO_W + xb];
        let e = lerp(
            lerp(c00.elevation, c10.elevation, tx),
            lerp(c01.elevation, c11.elevation, tx),
            ty,
        );
        let m = lerp(
            lerp(c00.moisture, c10.moisture, tx),
            lerp(c01.moisture, c11.moisture, tx),
            ty,
        );
        (e, m)
    }

    fn macro_coords(&self, pos: WorldPos) -> (usize, usize) {
        let x = (wrap_x(pos.x) / WORLD_W as f32 * MACRO_W as f32)
            .floor()
            .clamp(0.0, (MACRO_W - 1) as f32) as usize;
        let y = (pos.y.clamp(0.0, WORLD_H as f32 - 0.001) / WORLD_H as f32 * MACRO_H as f32)
            .floor()
            .clamp(0.0, (MACRO_H - 1) as f32) as usize;
        (x, y)
    }

    /// Low-resolution RGBA overview of the planet-wide map. Useful for a UI
    /// mini-map or menu preview without touching the active chunk cache.
    pub fn render_overview_rgba(&self, width: usize, height: usize) -> Vec<u8> {
        let w = width.clamp(1, 2_048);
        let h = height.clamp(1, 2_048);
        let mut out = vec![255_u8; w * h * 4];
        for y in 0..h {
            let my = (y * MACRO_H / h).min(MACRO_H - 1);
            for x in 0..w {
                let mx = (x * MACRO_W / w).min(MACRO_W - 1);
                let cell = self.macro_cells[my * MACRO_W + mx];
                let shade = 0.74 + cell.elevation * 0.36;
                let rgb = cell.biome.base_color();
                let p = (y * w + x) * 4;
                out[p] = ((rgb[0] as f32 * shade).clamp(0.0, 255.0)) as u8;
                out[p + 1] = ((rgb[1] as f32 * shade).clamp(0.0, 255.0)) as u8;
                out[p + 2] = ((rgb[2] as f32 * shade).clamp(0.0, 255.0)) as u8;
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Macro generation
// ---------------------------------------------------------------------------

fn generate_macro_cells(seed: u64, home: &HomeRegion) -> Vec<MacroCell> {
    let n = MACRO_W * MACRO_H;
    let mut raw = vec![0.0_f32; n];
    let mut moisture = vec![0.0_f32; n];

    let home_center = WorldPos::new(
        home.origin.x + GRID_W as f32 * 0.5,
        home.origin.y + GRID_H as f32 * 0.5,
    );
    let cell_w = WORLD_W as f32 / MACRO_W as f32;
    let cell_h = WORLD_H as f32 / MACRO_H as f32;

    for y in 0..MACRO_H {
        let wy = (y as f32 + 0.5) * cell_h;
        for x in 0..MACRO_W {
            let wx = (x as f32 + 0.5) * cell_w;
            let base = fbm_periodic(wx / 2_560.0, wy / 2_560.0, 8, seed ^ 0x6A09_E667, 4);
            let blobs = continent_blobs(wx, wy, seed);
            let hd = wrapped_delta(wx, home_center.x) / 1_800.0;
            let vd = (wy - home_center.y) / 900.0;
            let home_bump = 0.16 * (-(hd * hd + vd * vd) * 3.0).exp();
            raw[y * MACRO_W + x] = base * 0.60 + blobs * 0.40 + home_bump;

            moisture[y * MACRO_W + x] =
                fbm_periodic(wx / 1_280.0, wy / 1_280.0, 16, seed ^ 0xBB67_AE85, 4);
        }
    }

    calibrate_elevation(&mut raw);

    let mut out = Vec::with_capacity(n);
    for y in 0..MACRO_H {
        let lat = (y as f32 + 0.5) / MACRO_H as f32 * 2.0 - 1.0;
        for x in 0..MACRO_W {
            let idx = y * MACRO_W + x;
            let e = raw[idx];
            let m = moisture[idx].clamp(0.0, 1.0);
            let t = 32.0 - 54.0 * lat.abs().powf(1.35) - (e - 0.44).max(0.0) * 42.0;
            let biome = classify_biome(e, m, t);
            out.push(MacroCell {
                elevation: e,
                moisture: m,
                temperature: t,
                biome,
            });
        }
    }

    // The live Planet is authoritative inside its own region. Overwriting the
    // macro cells keeps the hierarchy and the detailed render aligned at home.
    if let Some(overlay) = &home.overlay {
        for y in 0..MACRO_H {
            let wy = (y as f32 + 0.5) * cell_h;
            for x in 0..MACRO_W {
                let wx = (x as f32 + 0.5) * cell_w;
                if let Some(cell) = overlay.sample(WorldPos::new(wx, wy), home.origin) {
                    out[y * MACRO_W + x] = MacroCell {
                        elevation: cell.elevation_f32(),
                        moisture: cell.moisture_f32(),
                        temperature: cell.temperature_c(),
                        biome: cell.biome,
                    };
                }
            }
        }
    }

    out
}

fn continent_blobs(wx: f32, wy: f32, seed: u64) -> f32 {
    let mut sum = 0.0;
    for i in 0..7 {
        let cx = hash01(i, 11, seed) * WORLD_W as f32;
        let cy = (0.12 + 0.76 * hash01(i, 29, seed)) * WORLD_H as f32;
        let rx = (0.055 + 0.135 * hash01(i, 41, seed)) * WORLD_W as f32;
        let ry = (0.05 + 0.16 * hash01(i, 53, seed)) * WORLD_H as f32;
        let dx = wrapped_delta(wx, cx) / rx;
        let dy = (wy - cy) / ry;
        let amp = 0.45 + 0.55 * hash01(i, 67, seed);
        sum += amp * (-(dx * dx + dy * dy) * 2.1).exp();
    }
    (sum / 3.2).clamp(0.0, 1.0)
}

fn calibrate_elevation(raw: &mut [f32]) {
    if raw.is_empty() {
        return;
    }
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for v in raw.iter().copied() {
        min = min.min(v);
        max = max.max(v);
    }
    let range = max - min;
    if range < 1e-6 {
        raw.fill(0.5);
        return;
    }
    for v in raw.iter_mut() {
        *v = ((*v - min) / range).clamp(0.0, 1.0);
    }
    let mut sorted = raw.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let sea_idx = ((sorted.len() as f32) * 0.60) as usize;
    let sea = sorted[sea_idx.min(sorted.len() - 1)].clamp(0.02, 0.98);
    let up = (1.0 - sea).max(0.02);
    for v in raw.iter_mut() {
        *v = if *v <= sea {
            *v / sea * 0.36
        } else {
            0.36 + (*v - sea) / up * 0.64
        };
    }
}

fn classify_landmasses(
    seed: u64,
    macro_cells: &[MacroCell],
    home_origin: WorldPos,
) -> (Vec<LandmassInfo>, Vec<u16>) {
    let n = MACRO_W * MACRO_H;
    let mut visited = vec![false; n];
    let mut components: Vec<(bool, Vec<usize>)> = Vec::new();
    let mut queue = VecDeque::new();
    let cell_w = WORLD_W as f32 / MACRO_W as f32;
    let cell_h = WORLD_H as f32 / MACRO_H as f32;

    for start in 0..n {
        if visited[start] {
            continue;
        }
        let is_land = !macro_cells[start].biome.is_water();
        visited[start] = true;
        queue.clear();
        queue.push_back(start);
        let mut members = Vec::new();
        while let Some(idx) = queue.pop_front() {
            members.push(idx);
            let x = idx % MACRO_W;
            let y = idx / MACRO_W;
            let mut neighbors = [usize::MAX; 4];
            neighbors[0] = y * MACRO_W + (x + 1) % MACRO_W;
            neighbors[1] = y * MACRO_W + (x + MACRO_W - 1) % MACRO_W;
            if y > 0 {
                neighbors[2] = (y - 1) * MACRO_W + x;
            }
            if y + 1 < MACRO_H {
                neighbors[3] = (y + 1) * MACRO_W + x;
            }
            for ni in neighbors {
                if ni == usize::MAX || visited[ni] {
                    continue;
                }
                if !macro_cells[ni].biome.is_water() == is_land {
                    visited[ni] = true;
                    queue.push_back(ni);
                }
            }
        }
        if !members.is_empty() {
            components.push((is_land, members));
        }
    }

    let home_mx = (home_origin.x + GRID_W as f32 * 0.5) / WORLD_W as f32 * MACRO_W as f32;
    let home_my = (home_origin.y + GRID_H as f32 * 0.5) / WORLD_H as f32 * MACRO_H as f32;
    let home_idx =
        (home_my as usize).min(MACRO_H - 1) * MACRO_W + (home_mx as usize).min(MACRO_W - 1);

    let mut land: Vec<Vec<usize>> = components
        .iter()
        .filter(|(land, _)| *land)
        .map(|(_, m)| m.clone())
        .collect();
    let mut ocean: Vec<Vec<usize>> = components
        .iter()
        .filter(|(land, _)| !*land)
        .map(|(_, m)| m.clone())
        .collect();
    land.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));
    ocean.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));

    let mut out = Vec::new();
    let mut map = vec![u16::MAX; n];
    for (kind, list) in [
        (LandmassKind::Continent, land),
        (LandmassKind::Ocean, ocean),
    ] {
        let take = if kind == LandmassKind::Continent {
            8
        } else {
            5
        };
        for members in list.into_iter().take(take) {
            let id = out.len() as u16;
            let (mut sx, mut sy, mut cx, mut cy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let mut sum_sin = 0.0f64;
            let mut sum_cos = 0.0f64;
            for idx in &members {
                let x = (*idx % MACRO_W) as f32;
                let y = (*idx / MACRO_W) as f32;
                let lon = (x + 0.5) / MACRO_W as f32 * std::f32::consts::TAU;
                sum_sin += lon.sin() as f64;
                sum_cos += lon.cos() as f64;
                sx += (x + 0.5) as f64 * cell_w as f64;
                sy += (y + 0.5) as f64 * cell_h as f64;
                cx += (x + 0.5) as f64;
                cy += (y + 0.5) as f64;
            }
            let m = members.len() as f64;
            let lon = sum_sin.atan2(sum_cos) as f32;
            let center = WorldPos::new(
                lon.rem_euclid(std::f32::consts::TAU) / std::f32::consts::TAU * WORLD_W as f32,
                (sy / m) as f32,
            );
            let _ = (sx, cx, cy);
            let home = members.contains(&home_idx);
            out.push(LandmassInfo {
                id,
                name: landmass_name(seed, id, kind),
                kind,
                center,
                area_cells: members.len() as u32,
                home,
                discovered: false,
            });
            for idx in members {
                map[idx] = id;
            }
        }
    }
    (out, map)
}

fn generate_landmarks(seed: u64, landmasses: &[LandmassInfo]) -> Vec<Landmark> {
    let mut out = Vec::new();
    for lm in landmasses
        .iter()
        .filter(|l| l.kind == LandmassKind::Continent)
    {
        for i in 0..2 {
            if out.len() >= MAX_LANDMARKS {
                break;
            }
            let h = hash01(lm.id as i32, i, seed ^ 0x9ABC_1133);
            let kind = match (h * 5.0) as u8 {
                0 => LandmarkKind::NaturalWonder,
                1 => LandmarkKind::AncientRuin,
                2 => LandmarkKind::MountainPass,
                3 => LandmarkKind::GreatLake,
                _ => LandmarkKind::OldSettlement,
            };
            let pos = WorldPos::new(
                lm.center.x + (hash01(lm.id as i32, 31 + i, seed) - 0.5) * 900.0,
                (lm.center.y + (hash01(lm.id as i32, 61 + i, seed) - 0.5) * 500.0)
                    .clamp(8.0, WORLD_H as f32 - 8.0),
            )
            .wrapped();
            out.push(Landmark {
                id: out.len() as u16,
                name: format!("{} {}", landmark_prefix(seed, out.len() as u16), lm.name),
                kind,
                pos,
                discovered: false,
            });
        }
    }
    out.truncate(MAX_LANDMARKS);
    out
}

fn landmass_name(seed: u64, id: u16, kind: LandmassKind) -> String {
    const LEAD: [&str; 12] = [
        "Ael", "Dor", "Mor", "Vel", "Kae", "Thal", "Oren", "Sira", "Nym", "Ith", "Bran", "Cald",
    ];
    const MID: [&str; 10] = ["a", "e", "i", "o", "u", "ae", "io", "or", "an", "el"];
    const TAIL: [&str; 10] = [
        "ria", "dor", "mir", "vale", "sea", "land", "mar", "thys", "gard", "wyn",
    ];
    let i = (hash01(id as i32, kind as i32 + 3, seed) * LEAD.len() as f32) as usize;
    let j = (hash01(id as i32, kind as i32 + 7, seed) * MID.len() as f32) as usize;
    let k = (hash01(id as i32, kind as i32 + 11, seed) * TAIL.len() as f32) as usize;
    format!(
        "{}{}{}",
        LEAD[i.min(LEAD.len() - 1)],
        MID[j.min(MID.len() - 1)],
        TAIL[k.min(TAIL.len() - 1)]
    )
}

fn landmark_prefix(seed: u64, id: u16) -> &'static str {
    const NAMES: [&str; 10] = [
        "Sunken",
        "Elder",
        "Silver",
        "Broken",
        "High",
        "Forgotten",
        "Amber",
        "Storm",
        "Pale",
        "Old",
    ];
    NAMES[(hash01(id as i32, 77, seed) * NAMES.len() as f32) as usize % NAMES.len()]
}

fn aggregate_resources(cells: &[ChunkCell]) -> ResourcePotential {
    let mut r = ResourcePotential::default();
    let n = cells.len().max(1) as f32;
    for c in cells {
        let land = !c.biome.is_water();
        r.soil += if land {
            c.biome.carrying_capacity()
        } else {
            0.0
        };
        r.fresh_water += if c.biome.is_water() {
            0.45
        } else {
            c.moisture_f32() * 0.16
        };
        r.timber += match c.biome {
            Biome::Forest => 0.9,
            Biome::Taiga => 0.65,
            _ => 0.0,
        };
        r.ore += if matches!(c.biome, Biome::Mountain | Biome::SnowPeak) {
            c.resource as f32 / 255.0
        } else {
            0.0
        };
        r.fuel += match c.biome {
            Biome::Desert => 0.55,
            Biome::Savanna => 0.18,
            Biome::Tundra => 0.10,
            _ => 0.0,
        };
        r.fish += match c.biome {
            Biome::ShallowWater => 0.85,
            Biome::DeepOcean => 0.22,
            _ => 0.0,
        };
    }
    ResourcePotential {
        soil: r.soil / n * 1.15,
        fresh_water: r.fresh_water / n * 1.6,
        timber: r.timber / n,
        ore: r.ore / n * 3.0,
        fuel: r.fuel / n * 2.0,
        fish: r.fish / n * 1.4,
    }
    .normalised()
}

fn generate_deposits(seed: u64, key: ChunkKey, cells: &[ChunkCell]) -> Vec<ResourceDeposit> {
    let mut out: Vec<ResourceDeposit> = Vec::new();
    let base = key_seed(seed, key);
    for attempt in 0..20u64 {
        if out.len() >= 4 {
            break;
        }
        let idx = (mix64(base.wrapping_add(attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
            % cells.len().max(1) as u64) as usize;
        let cell = cells[idx];
        let (kind, score) = match cell.biome {
            Biome::ShallowWater => (ResourceKind::Fish, 0.55 + cell.moisture_f32() * 0.35),
            Biome::DeepOcean => (ResourceKind::Fish, 0.25 + cell.moisture_f32() * 0.2),
            Biome::Mountain | Biome::SnowPeak => {
                if hash01(idx as i32, attempt as i32, base) > 0.68 {
                    (ResourceKind::RareMetals, cell.resource as f32 / 255.0)
                } else {
                    (ResourceKind::Ore, cell.resource as f32 / 255.0)
                }
            }
            Biome::Forest | Biome::Taiga => (ResourceKind::Timber, 0.45),
            Biome::Desert | Biome::Savanna => (ResourceKind::Fuel, 0.32),
            Biome::Beach | Biome::Grassland => (ResourceKind::FertileSoil, 0.45),
            Biome::Tundra => (ResourceKind::FreshWater, 0.30),
        };
        let richness =
            (score * (0.55 + 0.45 * hash01(idx as i32, attempt as i32 + 91, base))).clamp(0.0, 1.0);
        if richness < 0.28 || out.iter().any(|d| d.kind == kind) {
            continue;
        }
        let lx = idx % CHUNK_CELLS;
        let ly = idx / CHUNK_CELLS;
        out.push(ResourceDeposit {
            kind,
            pos: key.cell_world(lx, ly),
            richness,
        });
    }
    out
}

fn generate_features(
    seed: u64,
    key: ChunkKey,
    cells: &[ChunkCell],
    resources: ResourcePotential,
) -> Vec<ChunkFeature> {
    let mut out = Vec::new();
    let Some(land_idx) = cells.iter().position(|c| !c.biome.is_water()) else {
        return out;
    };
    let land = cells[land_idx];
    let pos = key.cell_world(land_idx % CHUNK_CELLS, land_idx / CHUNK_CELLS);
    let h = hash01(key.cx as i32, key.cy as i32, seed ^ 0x7E11_0055);
    let push = |out: &mut Vec<ChunkFeature>, kind: FeatureKind, richness: f32| {
        if out.len() < 3 {
            out.push(ChunkFeature {
                kind,
                pos,
                richness: richness.clamp(0.0, 1.0),
            });
        }
    };
    match key.level {
        ChunkLevel::Planet => {
            if h > 0.22 {
                push(&mut out, FeatureKind::Landfall, 0.4 + h * 0.6);
            }
        }
        ChunkLevel::Region => {
            if land.biome.carrying_capacity() > 0.25 {
                push(&mut out, FeatureKind::SettlementSite, 0.35 + h * 0.65);
            }
            if matches!(land.biome, Biome::Mountain | Biome::SnowPeak) {
                push(&mut out, FeatureKind::Cave, 0.3 + h * 0.5);
            }
        }
        ChunkLevel::Settlement => {
            if resources.fresh_water > 0.02 {
                push(&mut out, FeatureKind::Well, resources.fresh_water);
            }
            if resources.soil > 0.06 {
                push(&mut out, FeatureKind::Farmland, resources.soil);
            }
            if resources.ore > 0.02 {
                push(&mut out, FeatureKind::RoadJunction, 0.4);
            }
            if matches!(
                land.biome,
                Biome::Beach | Biome::ShallowWater | Biome::DeepOcean
            ) {
                push(&mut out, FeatureKind::Dock, 0.5);
            }
        }
        ChunkLevel::Local => {
            push(&mut out, FeatureKind::InteriorEntrance, 0.5 + h * 0.5);
        }
    }
    out
}

fn resource_for_biome(biome: Biome, elevation: f32, moisture: f32) -> u8 {
    let v = match biome {
        Biome::DeepOcean => 0.10,
        Biome::ShallowWater => 0.55,
        Biome::Beach => 0.25,
        Biome::Desert => 0.30,
        Biome::Savanna => 0.45,
        Biome::Grassland => 0.70,
        Biome::Forest => 0.90,
        Biome::Taiga => 0.65,
        Biome::Tundra => 0.28,
        Biome::Mountain => (0.35 + elevation * 0.65).clamp(0.0, 1.0),
        Biome::SnowPeak => 0.30,
    };
    ((v * 0.72 + moisture * 0.28) * 255.0).clamp(0.0, 255.0) as u8
}

// ---------------------------------------------------------------------------
// Deterministic noise helpers
// ---------------------------------------------------------------------------

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn hash01(x: i32, y: i32, seed: u64) -> f32 {
    let h = mix64(
        seed ^ (x as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (y as i64 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F),
    );
    ((h >> 40) as f32) / ((1u32 << 24) as f32)
}

fn periodic_noise(x: f32, y: f32, period: i32, seed: u64) -> f32 {
    let xf = x.floor();
    let yf = y.floor();
    let tx = smooth(x - xf);
    let ty = smooth(y - yf);
    let xi = xf as i64;
    let yi = yf as i64;
    let p = period.max(1) as i64;
    let x0 = xi.rem_euclid(p) as i32;
    let x1 = (xi + 1).rem_euclid(p) as i32;
    let y0 = yi as i32;
    let y1 = y0.wrapping_add(1);
    let a = hash01(x0, y0, seed);
    let b = hash01(x1, y0, seed);
    let c = hash01(x0, y1, seed);
    let d = hash01(x1, y1, seed);
    lerp(lerp(a, b, tx), lerp(c, d, tx), ty)
}

fn fbm_periodic(x: f32, y: f32, period: i32, seed: u64, octaves: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut total = 0.0;
    let mut freq = 1.0;
    for o in 0..octaves.max(1) {
        sum += amp
            * periodic_noise(
                x * freq,
                y * freq,
                period * (1 << o).max(1),
                seed ^ (o as u64).wrapping_mul(0x9E37_79B9),
            );
        total += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    if total > 0.0 {
        sum / total
    } else {
        0.5
    }
}

fn key_seed(seed: u64, key: ChunkKey) -> u64 {
    mix64(
        seed ^ (key.level.index() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (key.cx as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ (key.cy as u64).wrapping_mul(0x1656_67B1_9E37_79F9),
    )
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn home_camera(map: &WorldMap, zoom: f32, viewport: [f32; 2]) -> WorldCamera {
        let h = map.home_origin();
        WorldCamera::new(WorldPos::new(h.x + 640.0, h.y + 320.0), zoom, viewport)
    }

    #[test]
    fn hierarchy_is_nested_and_deterministic() {
        for level in ChunkLevel::ALL {
            assert_eq!(
                level.chunks_x() * level.chunks_y(),
                level.total_chunks() as i32
            );
            for key in [ChunkKey::new(level, 0, 0), ChunkKey::new(level, 1, 2)] {
                if let Some(parent) = key.parent() {
                    assert_eq!(parent.level, level.parent().unwrap());
                    assert!(key.origin().distance(parent.center()) <= parent.size().0);
                }
                let children = key.children();
                if level != ChunkLevel::Local {
                    assert_eq!(children.len(), 16);
                    assert!(children.iter().all(|c| c.parent() == Some(key)));
                }
            }
        }

        let cam = WorldCamera::new(WorldPos::new(6_000.0, 4_000.0), 8.0, [800.0, 600.0]);
        let mut a = WorldMap::new(77);
        let mut b = WorldMap::new(77);
        let sa = a.stream(&cam, usize::MAX);
        let sb = b.stream(&cam, usize::MAX);
        assert_eq!(sa, sb);
        assert_eq!(sa.active, sa.visible);
        for key in a.active_keys() {
            assert_eq!(a.active_chunk(key), b.active_chunk(key));
        }

        let sample = WorldPos::new(9_123.0, 4_321.0);
        assert_eq!(
            a.sample_cell(ChunkLevel::Local, sample),
            b.sample_cell(ChunkLevel::Local, sample)
        );
    }

    #[test]
    fn chunk_activation_streams_lod_and_evicts() {
        let mut map = WorldMap::new(11);
        let cam = home_camera(&map, ZoomTier::Settlement.zoom(), [1_200.0, 800.0]);
        let stats = map.stream(&cam, usize::MAX);
        assert_eq!(stats.level, Some(ChunkLevel::Settlement));
        assert!(stats.active > 0);
        assert_eq!(stats.active, stats.visible);
        assert!(map.active_chunk_count() <= MAX_ACTIVE_CHUNKS);
        assert!(map
            .active_chunks()
            .all(|c| c.key.level == ChunkLevel::Settlement));
        let first = map.active_keys();

        let far = WorldPos::new(map.home_origin().x + 6_000.0, 3_000.0);
        let moved = WorldCamera::new(far, ZoomTier::Settlement.zoom(), [1_200.0, 800.0]);
        let stats2 = map.stream(&moved, usize::MAX);
        assert!(stats2.evicted > 0);
        assert!(map
            .active_chunks()
            .all(|c| c.key.level == ChunkLevel::Settlement));
        assert_ne!(map.active_keys(), first);

        let deep = WorldCamera::new(far, ZoomTier::Interior.zoom(), [800.0, 600.0]);
        let stats3 = map.stream(&deep, usize::MAX);
        assert_eq!(stats3.level, Some(ChunkLevel::Local));
        assert!(stats3.active > 0);
        assert!(map
            .active_chunks()
            .all(|c| c.key.level == ChunkLevel::Local));

        // A tiny viewport has only a few local chunks and must stay well below
        // the hard cap.
        let tight = WorldCamera::new(far, 128.0, [320.0, 240.0]);
        let stats4 = map.stream(&tight, 2);
        assert!(stats4.active <= stats4.visible);
        assert!(stats4.visible <= 16);
        assert!(stats4.active <= MAX_ACTIVE_CHUNKS);

        // Budgeted streaming must load incrementally instead of allocating the
        // whole visible set in one frame.
        let mut incremental = WorldMap::new(11);
        let wide = home_camera(
            &incremental,
            ZoomTier::Settlement.zoom(),
            [2_000.0, 1_200.0],
        );
        let s1 = incremental.stream(&wide, 1);
        assert_eq!(s1.loaded, 1);
        assert_eq!(s1.active, 1);
        let s2 = incremental.stream(&wide, 1);
        assert!(s2.active <= 2);
        assert!(s2.active <= s2.visible);
        incremental.stream(&wide, usize::MAX);
        let expected = wide
            .visible_chunks(ChunkLevel::Settlement, MAX_ACTIVE_CHUNKS)
            .len();
        assert_eq!(incremental.active_chunk_count(), expected);
    }

    #[test]
    fn zoom_tiers_cover_world_to_interior() {
        assert_eq!(ZoomTier::from_zoom(0.1), ZoomTier::Planet);
        assert_eq!(ZoomTier::from_zoom(0.74), ZoomTier::Planet);
        assert_eq!(ZoomTier::from_zoom(0.75), ZoomTier::Region);
        assert_eq!(ZoomTier::from_zoom(2.9), ZoomTier::Region);
        assert_eq!(ZoomTier::from_zoom(3.0), ZoomTier::Settlement);
        assert_eq!(ZoomTier::from_zoom(11.9), ZoomTier::Settlement);
        assert_eq!(ZoomTier::from_zoom(12.0), ZoomTier::Person);
        assert_eq!(ZoomTier::from_zoom(47.9), ZoomTier::Person);
        assert_eq!(ZoomTier::from_zoom(48.0), ZoomTier::Interior);

        assert_eq!(ZoomTier::Planet.chunk_level(), ChunkLevel::Planet);
        assert_eq!(ZoomTier::Region.chunk_level(), ChunkLevel::Region);
        assert_eq!(ZoomTier::Settlement.chunk_level(), ChunkLevel::Settlement);
        assert_eq!(ZoomTier::Person.chunk_level(), ChunkLevel::Local);
        assert_eq!(ZoomTier::Interior.chunk_level(), ChunkLevel::Local);

        let mut cam = WorldCamera::new(
            WorldPos::new(1_000.0, 500.0),
            ZoomTier::Region.zoom(),
            [800.0, 600.0],
        );
        cam.set_zoom(MAX_DEEP_ZOOM * 10.0);
        assert_eq!(cam.zoom, MAX_DEEP_ZOOM);
        assert_eq!(cam.tier(), ZoomTier::Interior);
        cam.set_zoom(0.0001);
        assert_eq!(cam.zoom, MIN_WORLD_ZOOM);

        let layout = WorldMap::new(3).interior_at(WorldPos::new(1_000.0, 500.0));
        assert_eq!(layout.chunk.level, ChunkLevel::Local);
        assert!(layout.rooms.len() >= 5);
        assert!(layout.entrances >= 1);
    }

    #[test]
    fn memory_and_streaming_stay_bounded_and_fast() {
        let started = Instant::now();
        let mut map = WorldMap::new(5);
        assert!(
            started.elapsed().as_secs_f64() < 5.0,
            "world generation was unexpectedly slow"
        );

        let cam = home_camera(&map, ZoomTier::Settlement.zoom(), [2_000.0, 1_200.0]);
        let started = Instant::now();
        let stats = map.stream(&cam, usize::MAX);
        let first_ms = started.elapsed().as_secs_f64() * 1_000.0;
        assert!(stats.active > 0);
        assert!(
            first_ms < 5_000.0,
            "streaming {} chunks took {:.1} ms",
            stats.active,
            first_ms
        );

        let started = Instant::now();
        for _ in 0..8 {
            map.stream(&cam, usize::MAX);
        }
        let repeat_ms = started.elapsed().as_secs_f64() * 1_000.0 / 8.0;
        assert!(
            repeat_ms < 250.0,
            "steady-state stream took {:.1} ms",
            repeat_ms
        );
        assert!(map.active_chunk_count() <= MAX_ACTIVE_CHUNKS);
        let mem = map.memory_estimate_bytes();
        assert!(
            mem < 8 * 1_024 * 1_024,
            "world memory estimate too large: {} bytes",
            mem
        );

        // Discovery bookkeeping is also bounded.
        for i in 0..(MAX_DISCOVERY_RECORDS + 100) {
            let key = ChunkKey::new(ChunkLevel::Local, i as i32, (i / 4) as i32);
            map.discover(key, DiscoveryStage::Charted, i as u64);
        }
        assert!(map.discovered_chunk_count() <= MAX_DISCOVERY_RECORDS);
        assert!(map.take_discovery_events().len() <= MAX_DISCOVERY_EVENTS);
    }

    #[test]
    fn resources_landmasses_and_discovery_hooks_work() {
        let mut map = WorldMap::new(123);
        assert!(
            map.continents().next().is_some(),
            "expected at least one distant continent"
        );
        assert!(
            map.oceans().next().is_some(),
            "expected at least one distant ocean"
        );
        assert!(map.landmasses().len() <= 13);
        assert!(map.landmarks().len() <= MAX_LANDMARKS);

        let cam = home_camera(&map, ZoomTier::Planet.zoom(), [800.0, 600.0]);
        let stats = map.stream(&cam, usize::MAX);
        assert_eq!(stats.level, Some(ChunkLevel::Planet));
        assert!(stats.active > 0);
        for chunk in map.active_chunks() {
            for value in [
                chunk.resources.soil,
                chunk.resources.fresh_water,
                chunk.resources.timber,
                chunk.resources.ore,
                chunk.resources.fuel,
                chunk.resources.fish,
            ] {
                assert!((0.0..=1.0).contains(&value));
                assert!(value.is_finite());
            }
            assert!(chunk.deposits.len() <= 4);
            assert!(chunk.features.len() <= 3);
        }

        let first = map.auto_chart_visible(10);
        assert!(first > 0);
        let events = map.take_discovery_events();
        assert!(!events.is_empty());
        let key = map.active_keys()[0];
        assert_eq!(map.discovery_stage(key), DiscoveryStage::Charted);
        assert!(!map.discover(key, DiscoveryStage::Charted, 11));
        assert!(map.discover(key, DiscoveryStage::Surveyed, 12));
        assert_eq!(map.discovery_stage(key), DiscoveryStage::Surveyed);
        assert!(map.discovered_fraction(ChunkLevel::Planet) > 0.0);

        let overview = map.render_overview_rgba(96, 48);
        assert_eq!(overview.len(), 96 * 48 * 4);
        assert!(map.memory_estimate_bytes() < 8 * 1_024 * 1_024);
    }

    #[test]
    fn infrastructure_layers_are_separate_and_connected() {
        let mut layers = InfrastructureLayers::new();
        let a = layers
            .water
            .add_node(WorldPos::new(100.0, 100.0), 10.0)
            .unwrap();
        let b = layers
            .water
            .add_node(WorldPos::new(180.0, 120.0), 8.0)
            .unwrap();
        let c = layers
            .water
            .add_node(WorldPos::new(260.0, 140.0), 6.0)
            .unwrap();
        assert!(layers.water.link(a, b, 5.0, 0.9));
        assert!(layers.water.link(b, c, 6.0, 0.8));
        assert!(
            !layers.water.link(a, b, 5.0, 0.9),
            "duplicate link accepted"
        );
        assert!(layers.water.reachable(a, c));
        assert_eq!(layers.water.coverage_from(a), vec![a, b, c]);

        let p = layers
            .power
            .add_node(WorldPos::new(100.0, 100.0), 4.0)
            .unwrap();
        let q = layers
            .power
            .add_node(WorldPos::new(200.0, 100.0), 4.0)
            .unwrap();
        assert!(!layers.power.link(p, a, 1.0, 1.0));
        assert!(layers.power.link(p, q, 3.0, 1.0));
        assert!(layers.power.reachable(p, q));
        // Node ids are layer-local; an unknown id is unreachable.
        assert!(!layers.water.reachable(a, 9_999));

        assert!(layers.water.maintenance(2.0, 0.6) >= 1);
        assert!(!layers.water.reachable(a, c));

        let chunk = ChunkKey::from_world(ChunkLevel::Local, WorldPos::new(100.0, 100.0));
        let summary = layers.summary_for_chunk(chunk);
        assert!(summary.nodes >= 1);
    }

    #[test]
    fn home_region_matches_the_planet_overlay() {
        let planet = Planet::generate(42);
        let mut map = WorldMap::from_planet(42, &planet);
        let origin = map.home_origin();

        // Find unambiguous land and water tiles (same class in the 3x3
        // neighbourhood) so nearest-neighbour overlay sampling cannot land on
        // the opposite side of a coastline.
        let mut land = None;
        let mut water = None;
        for y in 4..(GRID_H - 4) {
            for x in 4..(GRID_W - 4) {
                let idx = y * GRID_W + x;
                let is_water = planet.biome[idx].is_water();
                if (land.is_none() && !is_water) || (water.is_none() && is_water) {
                    let mut uniform = true;
                    for oy in -1..=1 {
                        for ox in -1..=1 {
                            if planet.biome
                                [(y as i32 + oy) as usize * GRID_W + (x as i32 + ox) as usize]
                                .is_water()
                                != is_water
                            {
                                uniform = false;
                            }
                        }
                    }
                    if uniform {
                        if is_water {
                            water = Some((x, y));
                        } else {
                            land = Some((x, y));
                        }
                    }
                }
                if land.is_some() && water.is_some() {
                    break;
                }
            }
            if land.is_some() && water.is_some() {
                break;
            }
        }
        let (lx, ly) = land.expect("planet has no unambiguous land tile");
        let (wx, wy) = water.expect("planet has no unambiguous water tile");
        let land_cell = map.sample_cell(
            ChunkLevel::Local,
            WorldPos::new(origin.x + lx as f32 + 0.5, origin.y + ly as f32 + 0.5),
        );
        let water_cell = map.sample_cell(
            ChunkLevel::Local,
            WorldPos::new(origin.x + wx as f32 + 0.5, origin.y + wy as f32 + 0.5),
        );
        assert!(!land_cell.is_water());
        assert!(water_cell.is_water());

        let home_cam = home_camera(&map, ZoomTier::Region.zoom(), [1_280.0, 640.0]);
        map.stream(&home_cam, usize::MAX);
        assert!(map.active_chunk_count() > 0);
        assert!(map
            .active_chunks()
            .all(|c| c.key.level == ChunkLevel::Region));
    }
}
