//! Real, mutating underground space.
//!
//! The world is divided into fixed-size *regions* (one per 48x48 surface tile
//! block). Each region lazily generates [`LEVELS`] Z-levels of rock, natural
//! caves, ore veins, water/gas pockets and natural tunnels from the world seed
//! and the region coordinates. Nothing here is a decorative overlay: mining
//! removes cells, yields are subtracted from finite ore reserves, supports are
//! physical cells that prevent collapse, and collapse turns open tunnel cells
//! into rubble.
//!
//! Memory and work are bounded:
//! * at most [`MAX_REGIONS`] regions are kept; regions without a mine entrance
//!   are evicted least-recently-used first;
//! * each mining face queue, collapse queue and per-step collapse scan is
//!   capped;
//! * every region is generated with a fixed number of deterministic veins and
//!   pockets, independent of generation order.

use crate::sim::planet::{Planet, GRID_H, GRID_W};
use std::collections::{BTreeMap, VecDeque};

pub const REGION_W: usize = 48;
pub const REGION_H: usize = 48;
pub const LEVELS: usize = 3;
pub const MAX_REGIONS: usize = 48;
pub const MAX_ENTRANCES: usize = 28;
pub const MAX_FACE: usize = 96;
pub const MAX_UNSTABLE: usize = 4096;
pub const MAX_COLLAPSE_CHECKS_PER_STEP: usize = 256;
/// Work (miner-days) needed to cross one metre of tunnel is not modelled;
/// instead every cell stores a small integer work requirement.
pub const ROCK_UNITS_PER_TILE: u16 = 4;
pub const SUPPORT_WOOD_COST: f32 = 2.5;
const COLLAPSE_STRESS_LIMIT: u8 = 200;
const SUPPORT_SCAN_CAP: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum OreKind {
    Iron,
    Copper,
    Coal,
    Gold,
    Stone,
}

impl OreKind {
    pub const ALL: [OreKind; 5] = [
        OreKind::Iron,
        OreKind::Copper,
        OreKind::Coal,
        OreKind::Gold,
        OreKind::Stone,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            OreKind::Iron => "Iron",
            OreKind::Copper => "Copper",
            OreKind::Coal => "Coal",
            OreKind::Gold => "Gold",
            OreKind::Stone => "Stone",
        }
    }

    pub fn from_index(idx: usize) -> Option<Self> {
        Self::ALL.get(idx).copied()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellKind {
    Rock,
    Air,
    /// Collapsed ceiling debris. It can be cleared but yields no fresh ore or
    /// stone, which keeps collapse from creating resources.
    Rubble,
    /// Sealed water pocket embedded in rock. Mining it releases its finite
    /// volume instead of creating water.
    WaterPocket,
    /// Sealed gas pocket. Mining it releases a finite, hazardous volume.
    GasPocket,
}

impl CellKind {
    pub fn is_solid(self) -> bool {
        !matches!(self, CellKind::Air)
    }

    pub fn is_open(self) -> bool {
        matches!(self, CellKind::Air)
    }

    /// Rock-like cells hold the normal per-tile stone reserve. Rubble is
    /// already broken material and pays out nothing.
    pub fn is_rock_like(self) -> bool {
        matches!(
            self,
            CellKind::Rock | CellKind::WaterPocket | CellKind::GasPocket
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cell {
    pub kind: CellKind,
    pub ore: Option<OreKind>,
    /// Remaining finite ore in this cell, in ore units.
    pub ore_units: u16,
    /// Work required to break the cell (100 progress units per work unit).
    pub hardness: u16,
    /// Accumulated work in hundredths of a miner-day.
    pub progress: u16,
    pub water_units: u16,
    pub gas_units: u16,
    /// Timber or masonry support installed by miners.
    pub support: bool,
    /// Natural cave or natural tunnel, stable without timbering.
    pub natural: bool,
    /// Accumulated unsupported-span stress. Collapses at
    /// `COLLAPSE_STRESS_LIMIT`.
    pub stress: u8,
}

impl Cell {
    pub fn rock(hardness: u16) -> Self {
        Self {
            kind: CellKind::Rock,
            ore: None,
            ore_units: 0,
            hardness: hardness.max(1),
            progress: 0,
            water_units: 0,
            gas_units: 0,
            support: false,
            natural: false,
            stress: 0,
        }
    }

    pub fn air(natural: bool) -> Self {
        Self {
            kind: CellKind::Air,
            ore: None,
            ore_units: 0,
            hardness: 0,
            progress: 0,
            water_units: 0,
            gas_units: 0,
            support: false,
            natural,
            stress: 0,
        }
    }

    pub fn is_solid(&self) -> bool {
        self.kind.is_solid()
    }

    pub fn ore_kind(&self) -> Option<OreKind> {
        self.ore
    }

    pub fn is_supported(&self) -> bool {
        self.support || self.natural
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CellPos {
    pub level: u8,
    pub x: u8,
    pub y: u8,
}

impl CellPos {
    pub fn new(level: usize, x: usize, y: usize) -> Option<Self> {
        if level >= LEVELS || x >= REGION_W || y >= REGION_H {
            return None;
        }
        Some(Self {
            level: level as u8,
            x: x as u8,
            y: y as u8,
        })
    }

    pub fn level(self) -> usize {
        self.level as usize
    }

    pub fn x(self) -> usize {
        self.x as usize
    }

    pub fn y(self) -> usize {
        self.y as usize
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MiningOutcome {
    pub region_id: u32,
    pub pos: CellPos,
    /// Ore removed by this mining call. Only reported when the cell is
    /// completely broken; a partially mined cell reports `None`.
    pub ore: Option<OreKind>,
    pub ore_units: u32,
    /// Stone removed by this mining call (zero for rubble).
    pub stone_units: u32,
    /// Finite water volume released by breaching a pocket.
    pub water_released: u32,
    /// Finite gas volume released by breaching a pocket.
    pub gas_released: u32,
    pub completed: bool,
    /// Actual work spent, clipped to the remaining work on the cell.
    pub work_done: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct CollapseEvent {
    pub region_id: u32,
    pub pos: CellPos,
    pub world_x: i32,
    pub world_y: i32,
    /// 0..1; deeper and wider collapses are more severe.
    pub severity: f32,
    /// Mine entrance in the same region, when one exists.
    pub entrance: Option<u32>,
    /// 1-based sequence number of this collapse (used for save-friendly logs).
    pub sequence: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EntranceHaul {
    pub ore: [u32; 5],
    pub stone: u32,
}

impl EntranceHaul {
    pub fn total(&self) -> u32 {
        self.ore.iter().sum::<u32>() + self.stone
    }
}

#[derive(Clone, Debug)]
pub struct MineEntrance {
    pub id: u32,
    pub tribe_id: u32,
    pub region_id: u32,
    pub world_x: i32,
    pub world_y: i32,
    pub shaft_x: u8,
    pub shaft_y: u8,
    /// Current working level. Incremented by digging deeper.
    pub level: u8,
    pub created_day: f64,
    /// Ore/stone stockpiled at the surface (unhauled).
    stock: [u32; 5],
    stone_stock: u32,
    ore_hauled: [u64; 5],
    stone_hauled: u64,
    /// Solid frontier adjacent to already excavated cells, capped at
    /// [`MAX_FACE`].
    pub(crate) face: VecDeque<CellPos>,
}

impl MineEntrance {
    fn new(
        id: u32,
        tribe_id: u32,
        region_id: u32,
        world_x: i32,
        world_y: i32,
        shaft: CellPos,
        created_day: f64,
    ) -> Self {
        Self {
            id,
            tribe_id,
            region_id,
            world_x,
            world_y,
            shaft_x: shaft.x,
            shaft_y: shaft.y,
            level: shaft.level,
            created_day,
            stock: [0; 5],
            stone_stock: 0,
            ore_hauled: [0; 5],
            stone_hauled: 0,
            face: VecDeque::with_capacity(MAX_FACE),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn restore(
        id: u32,
        tribe_id: u32,
        region_id: u32,
        world_x: i32,
        world_y: i32,
        shaft_x: u8,
        shaft_y: u8,
        level: u8,
        created_day: f64,
        stock: [u32; 5],
        stone_stock: u32,
        ore_hauled: [u64; 5],
        stone_hauled: u64,
        face: VecDeque<CellPos>,
    ) -> Self {
        let mut face = face;
        face.truncate(MAX_FACE);
        Self {
            id,
            tribe_id,
            region_id,
            world_x,
            world_y,
            shaft_x,
            shaft_y,
            level,
            created_day,
            stock,
            stone_stock,
            ore_hauled,
            stone_hauled,
            face,
        }
    }

    pub fn stock(&self) -> [u32; 5] {
        self.stock
    }

    pub fn stone_stock(&self) -> u32 {
        self.stone_stock
    }

    pub fn hauled_ore(&self) -> [u64; 5] {
        self.ore_hauled
    }

    pub fn hauled_stone(&self) -> u64 {
        self.stone_hauled
    }

    pub fn frontier_len(&self) -> usize {
        self.face.len()
    }

    fn add_outcome(&mut self, out: &MiningOutcome) {
        if let Some(kind) = out.ore {
            self.stock[kind.index()] =
                self.stock[kind.index()].saturating_add(out.ore_units);
        }
        self.stone_stock = self.stone_stock.saturating_add(out.stone_units);
    }
}

#[derive(Clone, Debug)]
pub(crate) struct RegionRestore {
    pub id: u32,
    pub region_x: i32,
    pub region_y: i32,
    /// Cells that differ from the deterministic generated baseline.
    pub diffs: Vec<(CellPos, Cell)>,
    pub initial_ore: [u32; 5],
    pub ore_remaining: [u32; 5],
    pub ore_mined: [u32; 5],
    pub initial_stone: u64,
    pub stone_remaining: u64,
    pub stone_mined: u64,
    pub solid_tiles: u32,
    pub mined_tiles: u32,
    pub collapsed_tiles: u32,
    pub supports_built: u32,
    pub natural_cave_tiles: u32,
    pub water_pockets: u32,
    pub gas_pockets: u32,
    pub surface_elevation: f32,
    pub surface_ore: f32,
}

pub struct UndergroundRegion {
    pub id: u32,
    pub region_x: i32,
    pub region_y: i32,
    pub cells: Vec<Cell>,
    /// Finite ore totals at generation time.
    pub initial_ore: [u32; 5],
    /// Remaining ore in the region. Invariant:
    /// `ore_remaining[k] + ore_mined[k] == initial_ore[k]`.
    pub ore_remaining: [u32; 5],
    pub ore_mined: [u32; 5],
    pub initial_stone: u64,
    pub stone_remaining: u64,
    pub stone_mined: u64,
    pub solid_tiles: u32,
    pub mined_tiles: u32,
    pub collapsed_tiles: u32,
    pub supports_built: u32,
    pub natural_cave_tiles: u32,
    pub water_pockets: u32,
    pub gas_pockets: u32,
    pub surface_elevation: f32,
    pub surface_ore: f32,
    unstable: VecDeque<CellPos>,
    support_cursor: usize,
    last_touch: u64,
}

impl UndergroundRegion {
    pub fn cell(&self, level: usize, x: usize, y: usize) -> Option<&Cell> {
        let level = level.min(LEVELS - 1);
        if x >= REGION_W || y >= REGION_H {
            return None;
        }
        Some(&self.cells[cell_index(level, x, y)])
    }

    pub fn cell_at(&self, pos: CellPos) -> Option<&Cell> {
        self.cell(pos.level(), pos.x(), pos.y())
    }

    pub fn ore_remaining_total(&self) -> u32 {
        self.ore_remaining.iter().sum()
    }

    pub fn ore_initial_total(&self) -> u32 {
        self.initial_ore.iter().sum()
    }

    pub fn unstable_len(&self) -> usize {
        self.unstable.len()
    }

    /// Deterministic content hash. Region ids and generation order are not
    /// included, so two worlds that generate the same coords in any order must
    /// produce the same fingerprint.
    pub fn fingerprint(&self) -> u64 {
        let mut h = FNV_OFFSET;
        hash_u32(&mut h, self.region_x as u32);
        hash_u32(&mut h, self.region_y as u32);
        for cell in &self.cells {
            hash_u8(&mut h, cell.kind as u8);
            hash_u8(
                &mut h,
                match cell.ore {
                    None => 0,
                    Some(k) => 1 + k as u8,
                },
            );
            hash_u16(&mut h, cell.ore_units);
            hash_u16(&mut h, cell.hardness);
            hash_u16(&mut h, cell.progress);
            hash_u16(&mut h, cell.water_units);
            hash_u16(&mut h, cell.gas_units);
            hash_u8(&mut h, cell.support as u8);
            hash_u8(&mut h, cell.natural as u8);
            hash_u8(&mut h, cell.stress);
        }
        h
    }

    fn index(&self, pos: CellPos) -> usize {
        cell_index(pos.level(), pos.x(), pos.y())
    }

    fn push_unstable(&mut self, pos: CellPos) {
        if self.unstable.len() >= MAX_UNSTABLE {
            // Bounded queue: forget the oldest pending check. New cuts get
            // priority, so a pathological world cannot grow memory forever.
            self.unstable.pop_front();
        }
        self.unstable.push_back(pos);
    }

    fn cell_at_mut(&mut self, pos: CellPos) -> Option<&mut Cell> {
        let idx = self.index(pos);
        self.cells.get_mut(idx)
    }
}

pub struct UndergroundWorld {
    pub seed: u64,
    regions: BTreeMap<u32, UndergroundRegion>,
    region_index: BTreeMap<(i32, i32), u32>,
    entrances: BTreeMap<u32, MineEntrance>,
    entrance_at: BTreeMap<(i32, i32), u32>,
    next_region_id: u32,
    next_entrance_id: u32,
    tick: u64,
    pub total_mined_ore: [u64; 5],
    pub total_mined_stone: u64,
    pub total_water_released: u64,
    pub total_gas_released: u64,
    pub total_collapses: u64,
}

impl UndergroundWorld {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            regions: BTreeMap::new(),
            region_index: BTreeMap::new(),
            entrances: BTreeMap::new(),
            entrance_at: BTreeMap::new(),
            next_region_id: 1,
            next_entrance_id: 1,
            tick: 0,
            total_mined_ore: [0; 5],
            total_mined_stone: 0,
            total_water_released: 0,
            total_gas_released: 0,
            total_collapses: 0,
        }
    }

    pub fn region_count(&self) -> usize {
        self.regions.len()
    }

    pub(crate) fn tick(&self) -> u64 {
        self.tick
    }

    pub(crate) fn next_region_id(&self) -> u32 {
        self.next_region_id
    }

    pub(crate) fn next_entrance_id(&self) -> u32 {
        self.next_entrance_id
    }

    pub fn entrance_count(&self) -> usize {
        self.entrances.len()
    }

    pub fn regions(&self) -> impl Iterator<Item = &UndergroundRegion> {
        self.regions.values()
    }

    pub fn region(&self, id: u32) -> Option<&UndergroundRegion> {
        self.regions.get(&id)
    }

    pub fn entrances(&self) -> impl Iterator<Item = &MineEntrance> {
        self.entrances.values()
    }

    pub fn entrance(&self, id: u32) -> Option<&MineEntrance> {
        self.entrances.get(&id)
    }

    pub fn entrance_for_tribe(&self, tribe_id: u32) -> Option<&MineEntrance> {
        self.entrances.values().find(|e| e.tribe_id == tribe_id)
    }

    pub fn entrance_for_region(&self, region_id: u32) -> Option<&MineEntrance> {
        self.entrances.values().find(|e| e.region_id == region_id)
    }

    pub fn entrance_near(&self, wx: i32, wy: i32, radius: i32) -> bool {
        let r2 = radius * radius;
        self.entrances.values().any(|e| {
            let dx = wrapped_dx_i(e.world_x, wx);
            let dy = e.world_y - wy;
            dx * dx + dy * dy <= r2
        })
    }

    /// Stable region id for a world tile if the region is currently loaded.
    pub fn region_id_at(&self, wx: i32, wy: i32) -> Option<u32> {
        self.region_index
            .get(&region_coords(wx, wy))
            .copied()
    }

    /// Bytes held by generated regions and entrance bookkeeping. This is a
    /// conservative estimate including capacity overhead for fixed arrays.
    pub fn estimated_memory_bytes(&self) -> usize {
        let region_bytes = std::mem::size_of::<UndergroundRegion>()
            + REGION_W * REGION_H * LEVELS * std::mem::size_of::<Cell>();
        let entrance_bytes =
            std::mem::size_of::<MineEntrance>() + MAX_FACE * std::mem::size_of::<CellPos>();
        self.regions.len() * region_bytes + self.entrances.len() * entrance_bytes
    }

    /// Generate (or return) the region containing `wx, wy`. When the region
    /// cap is reached, a region without an entrance is evicted; regions with
    /// active mine entrances are pinned.
    pub fn ensure_region(&mut self, planet: &Planet, wx: i32, wy: i32) -> Option<u32> {
        let key = region_coords(wx, wy);
        if let Some(&id) = self.region_index.get(&key) {
            if let Some(region) = self.regions.get_mut(&id) {
                region.last_touch = self.tick;
            }
            return Some(id);
        }
        if self.regions.len() >= MAX_REGIONS && !self.evict_one_region() {
            return None;
        }
        let id = self.next_region_id;
        self.next_region_id = self.next_region_id.saturating_add(1);
        let region = generate_region(self.seed, id, key.0, key.1, planet);
        self.regions.insert(id, region);
        self.region_index.insert(key, id);
        Some(id)
    }

    /// Rebuild a region deterministically, then apply the sparse cell edits
    /// recorded in the save. Only cells that actually changed are stored, so a
    /// pristine region costs just its small header.
    pub(crate) fn restore_region(&mut self, planet: &Planet, state: RegionRestore) {
        let mut region = generate_region(self.seed, state.id, state.region_x, state.region_y, planet);
        region.id = state.id;
        region.initial_ore = state.initial_ore;
        region.ore_remaining = state.ore_remaining;
        region.ore_mined = state.ore_mined;
        region.initial_stone = state.initial_stone;
        region.stone_remaining = state.stone_remaining;
        region.stone_mined = state.stone_mined;
        region.solid_tiles = state.solid_tiles;
        region.mined_tiles = state.mined_tiles;
        region.collapsed_tiles = state.collapsed_tiles;
        region.supports_built = state.supports_built;
        region.natural_cave_tiles = state.natural_cave_tiles;
        region.water_pockets = state.water_pockets;
        region.gas_pockets = state.gas_pockets;
        region.surface_elevation = state.surface_elevation;
        region.surface_ore = state.surface_ore;
        region.unstable.clear();
        region.support_cursor = 0;
        region.last_touch = self.tick;
        for (pos, cell) in state.diffs {
            if pos.level() < LEVELS && pos.x() < REGION_W && pos.y() < REGION_H {
                let idx = region.index(pos);
                if idx < region.cells.len() {
                    region.cells[idx] = cell;
                }
            }
        }
        self.region_index
            .insert((state.region_x, state.region_y), state.id);
        self.regions.insert(state.id, region);
    }

    pub(crate) fn insert_restored_entrance(&mut self, entrance: MineEntrance) {
        self.entrance_at
            .insert((entrance.world_x, entrance.world_y), entrance.id);
        self.entrances.insert(entrance.id, entrance);
    }

    pub(crate) fn restore_counters(
        &mut self,
        next_region_id: u32,
        next_entrance_id: u32,
        tick: u64,
    ) {
        let max_region = self.regions.keys().copied().max().unwrap_or(0);
        let max_entrance = self.entrances.keys().copied().max().unwrap_or(0);
        self.next_region_id = next_region_id.max(max_region.saturating_add(1)).max(1);
        self.next_entrance_id = next_entrance_id
            .max(max_entrance.saturating_add(1))
            .max(1);
        self.tick = tick;
    }

    fn evict_one_region(&mut self) -> bool {
        let pinned: Vec<u32> = self.entrances.values().map(|e| e.region_id).collect();
        let victim = self
            .regions
            .values()
            .filter(|r| !pinned.contains(&r.id))
            .min_by_key(|r| (r.last_touch, r.id))
            .map(|r| (r.id, (r.region_x, r.region_y)));
        if let Some((id, key)) = victim {
            self.regions.remove(&id);
            self.region_index.remove(&key);
            true
        } else {
            false
        }
    }

    /// Open a surface entrance and a vertical shaft down to level 0. The shaft
    /// itself is excavated with the normal mining rules, so any ore removed by
    /// the initial cut is stored at the entrance rather than created from
    /// nothing.
    pub fn create_entrance(
        &mut self,
        planet: &Planet,
        wx: i32,
        wy: i32,
        tribe_id: u32,
        day: f64,
    ) -> Option<u32> {
        if self.entrances.len() >= MAX_ENTRANCES {
            return None;
        }
        let wy = wy.clamp(0, GRID_H as i32 - 1);
        let wx = wx.rem_euclid(GRID_W as i32);
        if self.entrance_at.contains_key(&(wx, wy)) {
            return None;
        }
        let pidx = planet_index(wx, wy);
        if planet.biome[pidx].is_water() {
            return None;
        }
        let region_id = self.ensure_region(planet, wx, wy)?;
        let lx = wx.rem_euclid(REGION_W as i32) as usize;
        let ly = wy.rem_euclid(REGION_H as i32) as usize;
        // Guarantee that the first working face is not a dead end.
        self.ensure_vein_near(region_id, lx, ly, 0);

        let shaft = CellPos::new(0, lx, ly)?;
        let initial = self.mine_cell_pos(region_id, shaft, 1_000_000.0);
        // The portal itself is stable. It is still a real excavated cell, but
        // it is a natural arch and is not part of the timbering economy.
        if let Some(region) = self.regions.get_mut(&region_id) {
            let idx = region.index(shaft);
            if let Some(cell) = region.cells.get_mut(idx) {
                if cell.kind == CellKind::Air {
                    cell.natural = true;
                    cell.support = true;
                    cell.stress = 0;
                }
            }
        }

        let id = self.next_entrance_id;
        self.next_entrance_id = self.next_entrance_id.saturating_add(1);
        let mut entrance =
            MineEntrance::new(id, tribe_id, region_id, wx, wy, shaft, day);
        if let Some(out) = initial {
            entrance.add_outcome(&out);
        }
        entrance.face = self.solid_neighbors(region_id, shaft);
        self.entrance_at.insert((wx, wy), id);
        self.entrances.insert(id, entrance);
        Some(id)
    }

    /// Pick the best deterministic surface site inside a settlement's reach.
    /// This is a pure query; no region is generated.
    pub fn pick_mine_site(
        &self,
        planet: &Planet,
        center_x: f32,
        center_y: f32,
        radius: f32,
        salt: u64,
    ) -> Option<(i32, i32)> {
        let r = radius.clamp(12.0, 64.0) as i32;
        let cx = center_x as i32;
        let cy = center_y as i32;
        let mut best: Option<(i32, i32)> = None;
        let mut best_score = -1.0_f32;
        for oy in -r..=r {
            if oy % 3 != 0 {
                continue;
            }
            for ox in -r..=r {
                if ox % 3 != 0 {
                    continue;
                }
                let d2 = ox * ox + oy * oy;
                if d2 < 16 {
                    continue;
                }
                let wx = (cx + ox).rem_euclid(GRID_W as i32);
                let wy = (cy + oy).clamp(0, GRID_H as i32 - 1);
                let prospect = planet.mining_prospect_score(wx as f32, wy as f32);
                if prospect <= 0.0 || self.entrance_near(wx, wy, 10) {
                    continue;
                }
                let dist_penalty = (d2 as f32).sqrt() / r.max(1) as f32 * 0.08;
                let jitter = (hash2(wx, wy, self.seed ^ salt.rotate_left(17)) as f32
                    / u64::MAX as f32)
                    * 0.03;
                let score = prospect - dist_penalty + jitter;
                if score > best_score {
                    best_score = score;
                    best = Some((wx, wy));
                }
            }
        }
        best
    }

    /// Excavate one cell at an explicitly chosen position. Used by the
    /// simulation and by scripts/tests. Work accumulates; the cell must be
    /// solid and no ore is reported until it breaks.
    pub fn mine_cell(
        &mut self,
        region_id: u32,
        level: usize,
        x: usize,
        y: usize,
        work: f32,
    ) -> Option<MiningOutcome> {
        let pos = CellPos::new(level, x, y)?;
        self.mine_cell_pos(region_id, pos, work)
    }

    pub fn mine_cell_pos(
        &mut self,
        region_id: u32,
        pos: CellPos,
        work: f32,
    ) -> Option<MiningOutcome> {
        if !work.is_finite() || work <= 0.0 {
            return None;
        }
        let work = work.min(1_000_000.0);
        let region = self.regions.get_mut(&region_id)?;
        let idx = region.index(pos);
        let cell = region.cells.get_mut(idx)?;
        if !cell.kind.is_solid() {
            return None;
        }

        let need = cell.hardness.max(1) as f32 * 100.0;
        let current = cell.progress as f32;
        let added = work * 100.0;
        let completed = current + added >= need;
        if !completed {
            cell.progress = (current + added).min(need).round() as u16;
            return Some(MiningOutcome {
                region_id,
                pos,
                ore: None,
                ore_units: 0,
                stone_units: 0,
                water_released: 0,
                gas_released: 0,
                completed: false,
                work_done: work,
            });
        }

        let spent = ((need - current).max(0.0) / 100.0).min(work);
        let ore = cell.ore;
        let ore_units = cell.ore_units as u32;
        let stone_units = if cell.kind.is_rock_like() {
            ROCK_UNITS_PER_TILE as u32
        } else {
            0
        };
        let water_released = cell.water_units as u32;
        let gas_released = cell.gas_units as u32;
        let was_natural = cell.natural;

        cell.kind = CellKind::Air;
        cell.ore = None;
        cell.ore_units = 0;
        cell.water_units = 0;
        cell.gas_units = 0;
        cell.hardness = 0;
        cell.progress = 0;
        cell.support = false;
        cell.natural = was_natural;
        cell.stress = 0;

        if let Some(kind) = ore {
            let ki = kind.index();
            let take = ore_units.min(region.ore_remaining[ki]);
            region.ore_remaining[ki] -= take;
            region.ore_mined[ki] = region.ore_mined[ki].saturating_add(take);
        }
        if stone_units > 0 {
            let take = (stone_units as u64).min(region.stone_remaining);
            region.stone_remaining -= take;
            region.stone_mined = region.stone_mined.saturating_add(take);
        }
        region.solid_tiles = region.solid_tiles.saturating_sub(1);
        region.mined_tiles = region.mined_tiles.saturating_add(1);
        region.push_unstable(pos);

        self.total_mined_stone = self.total_mined_stone.saturating_add(stone_units as u64);
        if let Some(kind) = ore {
            self.total_mined_ore[kind.index()] = self
                .total_mined_ore[kind.index()]
                .saturating_add(ore_units as u64);
        }
        self.total_water_released = self
            .total_water_released
            .saturating_add(water_released as u64);
        self.total_gas_released = self
            .total_gas_released
            .saturating_add(gas_released as u64);

        Some(MiningOutcome {
            region_id,
            pos,
            ore,
            ore_units,
            stone_units,
            water_released,
            gas_released,
            completed: true,
            work_done: spent,
        })
    }

    /// Advance one being's shift at a mine entrance. The entrance keeps a
    /// deterministic frontier of workable cells and digs downward when the
    /// current level is exhausted.
    pub fn dig_from_entrance(&mut self, entrance_id: u32, work: f32) -> Option<MiningOutcome> {
        if !work.is_finite() || work <= 0.0 {
            return None;
        }
        let (region_id, mut level, shaft, mut face) = {
            let e = self.entrances.get(&entrance_id)?;
            (
                e.region_id,
                e.level,
                CellPos {
                    level: e.level,
                    x: e.shaft_x,
                    y: e.shaft_y,
                },
                e.face.clone(),
            )
        };

        // Pop stale solid entries. The loop is bounded to keep each being
        // action O(MAX_FACE).
        let mut target: Option<CellPos> = None;
        for _ in 0..MAX_FACE {
            let Some(pos) = face.pop_front() else {
                break;
            };
            if self.cell_is_solid(region_id, pos) {
                target = Some(pos);
                break;
            }
        }

        if target.is_none() {
            // Frontier exhausted: try the shaft neighbours once more, then
            // sink the shaft one level.
            let fresh = self.solid_neighbors(region_id, shaft);
            if !fresh.is_empty() {
                face.extend(fresh);
            } else if level as usize + 1 < LEVELS {
                level += 1;
                let next_shaft = CellPos {
                    level,
                    x: shaft.x,
                    y: shaft.y,
                };
                let outcome = self.mine_cell_pos(region_id, next_shaft, 1_000_000.0);
                if let Some(region) = self.regions.get_mut(&region_id) {
                    let idx = region.index(next_shaft);
                    if let Some(cell) = region.cells.get_mut(idx) {
                        if cell.kind == CellKind::Air {
                            cell.natural = true;
                            cell.support = true;
                            cell.stress = 0;
                        }
                    }
                }
                face = self.solid_neighbors(region_id, next_shaft);
                if let Some(e) = self.entrances.get_mut(&entrance_id) {
                    e.level = level;
                    e.face = face;
                    if let Some(out) = outcome {
                        e.add_outcome(&out);
                    }
                }
                return outcome;
            } else {
                // Bottom level fully explored.
                if let Some(e) = self.entrances.get_mut(&entrance_id) {
                    e.face = face;
                }
                return None;
            }
        }

        let pos = target?;
        let outcome = self.mine_cell_pos(region_id, pos, work)?;
        if outcome.completed {
            let neighbors = self.solid_neighbors(region_id, pos);
            for n in neighbors {
                if face.len() >= MAX_FACE {
                    break;
                }
                if !face.contains(&n) {
                    face.push_back(n);
                }
            }
        } else if face.len() < MAX_FACE {
            // Still workable next shift, keep it at the head.
            face.push_front(pos);
        }

        if let Some(e) = self.entrances.get_mut(&entrance_id) {
            e.level = level;
            e.face = face;
            e.add_outcome(&outcome);
        }
        Some(outcome)
    }

    /// Install a physical timber support in an open tunnel cell. The caller is
    /// responsible for spending [`SUPPORT_WOOD_COST`] wood.
    pub fn install_support(&mut self, region_id: u32, pos: CellPos) -> bool {
        let Some(region) = self.regions.get_mut(&region_id) else {
            return false;
        };
        let Some(cell) = region.cell_at_mut(pos) else {
            return false;
        };
        if cell.kind != CellKind::Air || cell.support {
            return false;
        }
        cell.support = true;
        cell.natural = false;
        cell.stress = 0;
        region.supports_built = region.supports_built.saturating_add(1);
        true
    }

    /// Deterministic, bounded search for an unsupported engineered tunnel
    /// cell. Natural caves and the entrance shaft are not selected.
    pub fn next_support_site(&mut self, region_id: u32) -> Option<CellPos> {
        let region = self.regions.get_mut(&region_id)?;
        let total = region.cells.len();
        let start = region.support_cursor % total;
        let mut found = None;
        for step in 0..SUPPORT_SCAN_CAP {
            let idx = (start + step) % total;
            let cell = &region.cells[idx];
            if cell.kind == CellKind::Air && !cell.natural && !cell.support {
                found = Some(idx);
                break;
            }
        }
        let idx = found?;
        region.support_cursor = (idx + 1) % total;
        let level = idx / (REGION_W * REGION_H);
        let rem = idx % (REGION_W * REGION_H);
        let y = rem / REGION_W;
        let x = rem % REGION_W;
        CellPos::new(level, x, y)
    }

    /// Haul up to `max_units` units from the entrance stockpile. Stone is
    /// hauled last, after ore.
    pub fn haul_from_entrance(&mut self, entrance_id: u32, max_units: u32) -> EntranceHaul {
        let mut out = EntranceHaul::default();
        let Some(e) = self.entrances.get_mut(&entrance_id) else {
            return out;
        };
        let mut budget = max_units;
        for (i, stock) in e.stock.iter_mut().enumerate() {
            if budget == 0 {
                break;
            }
            let take = (*stock).min(budget);
            *stock -= take;
            out.ore[i] = take;
            e.ore_hauled[i] = e.ore_hauled[i].saturating_add(take as u64);
            budget -= take;
        }
        if budget > 0 && e.stone_stock > 0 {
            let take = e.stone_stock.min(budget);
            e.stone_stock -= take;
            out.stone = take;
            e.stone_hauled = e.stone_hauled.saturating_add(take as u64);
        }
        out
    }

    /// One bounded collapse pass. Unsupported engineered air cells accumulate
    /// deterministic stress; at the limit they become rubble. Supported and
    /// natural arches are skipped. Returns at most
    /// [`MAX_COLLAPSE_CHECKS_PER_STEP`] events.
    pub fn step(&mut self, _dt_days: f32) -> Vec<CollapseEvent> {
        self.tick = self.tick.saturating_add(1);
        let mut entrance_by_region: BTreeMap<u32, u32> = BTreeMap::new();
        for e in self.entrances.values() {
            entrance_by_region.entry(e.region_id).or_insert(e.id);
        }
        let ids: Vec<u32> = self.regions.keys().copied().collect();
        let mut events = Vec::new();
        let mut budget = MAX_COLLAPSE_CHECKS_PER_STEP;
        for id in ids {
            if budget == 0 {
                break;
            }
            let Some(region) = self.regions.get_mut(&id) else {
                continue;
            };
            region.last_touch = self.tick;
            let checks = region.unstable.len().min(budget);
            budget -= checks;
            for _ in 0..checks {
                let Some(pos) = region.unstable.pop_front() else {
                    break;
                };
                let idx = region.index(pos);
                let Some(state) = region.cells.get(idx).map(|c| (c.kind, c.is_supported(), c.stress))
                else {
                    continue;
                };
                if state.0 != CellKind::Air || state.1 {
                    continue;
                }
                let open = open_neighbor_count(region, pos);
                let inc = 22u8
                    .saturating_add(pos.level.saturating_mul(4))
                    .saturating_add((open as u8).saturating_mul(4));
                let stress = state.2.saturating_add(inc);
                if stress < COLLAPSE_STRESS_LIMIT {
                    if let Some(cell) = region.cells.get_mut(idx) {
                        cell.stress = stress;
                    }
                    region.push_unstable(pos);
                    continue;
                }

                let Some(cell) = region.cells.get_mut(idx) else {
                    continue;
                };
                cell.kind = CellKind::Rubble;
                cell.hardness = 2;
                cell.progress = 0;
                cell.stress = 0;
                cell.support = false;
                cell.natural = false;
                region.solid_tiles = region.solid_tiles.saturating_add(1);
                region.collapsed_tiles = region.collapsed_tiles.saturating_add(1);
                region.push_unstable(pos);
                let severity =
                    (((open + 1) as f32 / 9.0) + pos.level as f32 * 0.15).clamp(0.05, 1.0);
                let world_x = region.region_x * REGION_W as i32 + pos.x() as i32;
                let world_y = (region.region_y * REGION_H as i32 + pos.y() as i32)
                    .clamp(0, GRID_H as i32 - 1);
                let sequence = self.total_collapses + events.len() as u64 + 1;
                events.push(CollapseEvent {
                    region_id: id,
                    pos,
                    world_x,
                    world_y,
                    severity,
                    entrance: entrance_by_region.get(&id).copied(),
                    sequence,
                });
            }
        }
        self.total_collapses = self.total_collapses.saturating_add(events.len() as u64);
        events
    }

    fn cell_is_solid(&self, region_id: u32, pos: CellPos) -> bool {
        self.regions
            .get(&region_id)
            .and_then(|r| r.cell_at(pos))
            .map(|c| c.is_solid())
            .unwrap_or(false)
    }

    fn solid_neighbors(&self, region_id: u32, pos: CellPos) -> VecDeque<CellPos> {
        let mut out = VecDeque::new();
        let Some(region) = self.regions.get(&region_id) else {
            return out;
        };
        let lv = pos.level();
        let x = pos.x();
        let y = pos.y();
        // Deterministic order: cardinal first, then diagonals.
        for (dx, dy) in [
            (0i32, -1i32),
            (0, 1),
            (-1, 0),
            (1, 0),
            (-1, -1),
            (1, -1),
            (-1, 1),
            (1, 1),
        ] {
            let nx = x as i32 + dx;
            let ny = y as i32 + dy;
            let Some(n) = CellPos::new(lv, nx as usize, ny as usize) else {
                continue;
            };
            if region.cell_at(n).map(|c| c.is_solid()).unwrap_or(false) {
                out.push_back(n);
            }
        }
        out
    }

    fn ensure_vein_near(&mut self, region_id: u32, x: usize, y: usize, level: usize) {
        let Some(region) = self.regions.get_mut(&region_id) else {
            return;
        };
        // Search nearby rock in a deterministic square spiral.
        let mut target = None;
        'search: for radius in 2..12usize {
            for oy in -(radius as i32)..=(radius as i32) {
                for ox in -(radius as i32)..=(radius as i32) {
                    if ox.abs().max(oy.abs()) != radius as i32 {
                        continue;
                    }
                    let nx = x as i32 + ox;
                    let ny = y as i32 + oy;
                    if nx < 0 || ny < 0 || nx >= REGION_W as i32 || ny >= REGION_H as i32 {
                        continue;
                    }
                    let pos = CellPos {
                        level: level as u8,
                        x: nx as u8,
                        y: ny as u8,
                    };
                    let idx = region.index(pos);
                    let c = region.cells[idx];
                    if c.kind == CellKind::Rock && c.ore.is_none() {
                        target = Some((idx, pos));
                        break 'search;
                    }
                }
            }
        }
        let Some((idx, pos)) = target else {
            return;
        };
        let kind = if level >= 2 {
            OreKind::Gold
        } else if level == 1 {
            OreKind::Copper
        } else {
            OreKind::Iron
        };
        let units = 18u16 + (region.surface_ore * 14.0) as u16;
        let cell = &mut region.cells[idx];
        cell.ore = Some(kind);
        cell.ore_units = units;
        cell.hardness = cell.hardness.saturating_add(2);
        region.initial_ore[kind.index()] =
            region.initial_ore[kind.index()].saturating_add(units as u32);
        region.ore_remaining[kind.index()] =
            region.ore_remaining[kind.index()].saturating_add(units as u32);
        let _ = pos;
    }
}

fn cell_index(level: usize, x: usize, y: usize) -> usize {
    (level * REGION_H + y) * REGION_W + x
}

fn region_coords(wx: i32, wy: i32) -> (i32, i32) {
    (
        wx.div_euclid(REGION_W as i32),
        wy.clamp(0, GRID_H as i32 - 1).div_euclid(REGION_H as i32),
    )
}

fn planet_index(wx: i32, wy: i32) -> usize {
    let x = wx.rem_euclid(GRID_W as i32) as usize;
    let y = wy.clamp(0, GRID_H as i32 - 1) as usize;
    y * GRID_W + x
}

fn wrapped_dx_i(from: i32, to: i32) -> i32 {
    let mut d = to - from;
    let w = GRID_W as i32;
    if d > w / 2 {
        d -= w;
    } else if d < -w / 2 {
        d += w;
    }
    d
}

fn open_neighbor_count(region: &UndergroundRegion, pos: CellPos) -> usize {
    let lv = pos.level();
    let x = pos.x();
    let y = pos.y();
    let mut open = 0;
    for (dx, dy) in [
        (0i32, -1i32),
        (0, 1),
        (-1, 0),
        (1, 0),
        (-1, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
    ] {
        let nx = x as i32 + dx;
        let ny = y as i32 + dy;
        if nx < 0 || ny < 0 || nx >= REGION_W as i32 || ny >= REGION_H as i32 {
            continue;
        }
        if region
            .cell(lv, nx as usize, ny as usize)
            .map(|c| c.kind == CellKind::Air)
            .unwrap_or(false)
        {
            open += 1;
        }
    }
    open
}

pub(crate) fn generate_region(
    seed: u64,
    id: u32,
    region_x: i32,
    region_y: i32,
    planet: &Planet,
) -> UndergroundRegion {
    let total = REGION_W * REGION_H * LEVELS;
    let mut cells = vec![Cell::rock(8); total];
    let (surface_elevation, surface_ore) = sample_surface(planet, region_x, region_y);
    let base_hardness = (6.0 + surface_elevation.clamp(0.0, 1.0) * 7.0) as u16;
    let mut natural_cave_tiles = 0u32;

    for level in 0..LEVELS {
        let threshold = 0.615 + level as f32 * 0.018;
        for y in 0..REGION_H {
            for x in 0..REGION_W {
                let wx = region_x * REGION_W as i32 + x as i32;
                let wy = region_y * REGION_H as i32 + y as i32;
                let n = fbm(
                    wx as f32 * 0.085,
                    wy as f32 * 0.085 + level as f32 * 27.3,
                    seed ^ (0xCA7E_0000 + level as u64 * 0x9E37),
                    4,
                );
                let idx = cell_index(level, x, y);
                if n > threshold {
                    cells[idx] = Cell::air(true);
                    natural_cave_tiles += 1;
                } else {
                    cells[idx] = Cell::rock(base_hardness + level as u16 * 2);
                }
            }
        }

        // Natural tunnels connect cave blobs and occasionally reach the
        // surface region boundary. They are still ordinary air cells.
        let mut rng = DetRng::new(seed, region_x, region_y, level, 0x7133);
        for _ in 0..3 {
            let mut x = rng.range(REGION_W);
            let mut y = rng.range(REGION_H);
            let len = 18 + rng.range(28);
            let mut dir = rng.range(8);
            for _ in 0..len {
                let idx = cell_index(level, x, y);
                if cells[idx].kind != CellKind::WaterPocket && cells[idx].kind != CellKind::GasPocket
                {
                    if cells[idx].kind != CellKind::Air {
                        natural_cave_tiles += 1;
                    }
                    cells[idx] = Cell::air(true);
                }
                if rng.range(100) < 24 {
                    dir = rng.range(8);
                }
                let (dx, dy) = DIRS[dir];
                x = (x as i32 + dx).clamp(0, REGION_W as i32 - 1) as usize;
                y = (y as i32 + dy).clamp(0, REGION_H as i32 - 1) as usize;
            }
        }
    }

    // Ore veins. Surface ore richness biases vein count, but every region gets
    // a deterministic baseline so no region is unreachable dead rock.
    let richness = (0.55 + surface_ore.clamp(0.0, 1.0) * 1.4).clamp(0.55, 1.9);
    let base_counts = [5usize, 4, 5, 1, 3];
    for level in 0..LEVELS {
        for (ki, kind) in OreKind::ALL.into_iter().enumerate() {
            let mut count = (base_counts[ki] as f32 * richness).round() as usize;
            if kind == OreKind::Gold {
                count += level;
            }
            let mut rng = DetRng::new(seed, region_x, region_y, level, 0xA0 + ki as u64);
            for _ in 0..count {
                let mut x = rng.range(REGION_W);
                let mut y = rng.range(REGION_H);
                let len = 10 + rng.range(20);
                let mut dir = rng.range(8);
                for _ in 0..len {
                    let idx = cell_index(level, x, y);
                    let cell = &mut cells[idx];
                    if cell.kind == CellKind::Rock && cell.ore.is_none() {
                        cell.ore = Some(kind);
                        cell.ore_units =
                            ore_units(kind, level, rng.range(1000) as u16);
                        cell.hardness = cell.hardness.saturating_add(3);
                    }
                    if rng.range(100) < 26 {
                        dir = rng.range(8);
                    }
                    let (dx, dy) = DIRS[dir];
                    x = (x as i32 + dx).clamp(0, REGION_W as i32 - 1) as usize;
                    y = (y as i32 + dy).clamp(0, REGION_H as i32 - 1) as usize;
                }
            }
        }
    }

    // Finite water and gas pockets sealed in rock.
    let mut water_pockets = 0u32;
    let mut gas_pockets = 0u32;
    for level in 0..LEVELS {
        let mut rng = DetRng::new(seed, region_x, region_y, level, 0xBEE5);
        for (target_kind, count) in [(CellKind::WaterPocket, 6usize), (CellKind::GasPocket, 5)]
        {
            let mut placed = 0;
            for _ in 0..(count * 18) {
                if placed >= count {
                    break;
                }
                let x = rng.range(REGION_W);
                let y = rng.range(REGION_H);
                let idx = cell_index(level, x, y);
                let cell = &mut cells[idx];
                if cell.kind != CellKind::Rock || cell.ore.is_some() {
                    continue;
                }
                if target_kind == CellKind::WaterPocket {
                    cell.kind = CellKind::WaterPocket;
                    cell.water_units = 40 + rng.range(140) as u16;
                    water_pockets += 1;
                } else {
                    cell.kind = CellKind::GasPocket;
                    cell.gas_units = 20 + rng.range(70) as u16;
                    gas_pockets += 1;
                }
                placed += 1;
            }
        }
    }

    // Guarantee at least one real cave/vein feature even in pathological noise.
    let mut initial_ore = [0u32; 5];
    for cell in &cells {
        if let Some(kind) = cell.ore {
            initial_ore[kind.index()] =
                initial_ore[kind.index()].saturating_add(cell.ore_units as u32);
        }
    }
    if initial_ore.iter().all(|&n| n == 0) {
        let idx = cell_index(0, REGION_W / 2, REGION_H / 2);
        let cell = &mut cells[idx];
        cell.kind = CellKind::Rock;
        cell.natural = false;
        cell.ore = Some(OreKind::Iron);
        cell.ore_units = 24;
        initial_ore[OreKind::Iron.index()] = 24;
        natural_cave_tiles = natural_cave_tiles.max(1);
    }

    let mut solid_tiles = 0u32;
    let mut initial_stone = 0u64;
    let mut natural = 0u32;
    for cell in &cells {
        if cell.kind.is_solid() {
            solid_tiles += 1;
        }
        if cell.kind.is_rock_like() {
            initial_stone = initial_stone.saturating_add(ROCK_UNITS_PER_TILE as u64);
        }
        if cell.kind == CellKind::Air && cell.natural {
            natural += 1;
        }
    }

    UndergroundRegion {
        id,
        region_x,
        region_y,
        cells,
        initial_ore,
        ore_remaining: initial_ore,
        ore_mined: [0; 5],
        initial_stone,
        stone_remaining: initial_stone,
        stone_mined: 0,
        solid_tiles,
        mined_tiles: 0,
        collapsed_tiles: 0,
        supports_built: 0,
        natural_cave_tiles: natural.max(natural_cave_tiles),
        water_pockets,
        gas_pockets,
        surface_elevation,
        surface_ore,
        unstable: VecDeque::with_capacity(64),
        support_cursor: 0,
        last_touch: 0,
    }
}

fn sample_surface(planet: &Planet, region_x: i32, region_y: i32) -> (f32, f32) {
    let mut elev = 0.0f32;
    let mut ore = 0.0f32;
    let mut count = 0.0f32;
    for oy in (0..REGION_H).step_by(8) {
        for ox in (0..REGION_W).step_by(8) {
            let wx = region_x * REGION_W as i32 + ox as i32;
            let wy = (region_y * REGION_H as i32 + oy as i32).clamp(0, GRID_H as i32 - 1);
            let idx = planet_index(wx, wy);
            elev += planet.elevation[idx];
            ore += planet.ore[idx];
            count += 1.0;
        }
    }
    if count > 0.0 {
        (elev / count, ore / count)
    } else {
        (0.5, 0.0)
    }
}

fn ore_units(kind: OreKind, level: usize, salt: u16) -> u16 {
    let base = match kind {
        OreKind::Iron => 10,
        OreKind::Copper => 8,
        OreKind::Coal => 12,
        OreKind::Gold => 5,
        OreKind::Stone => 9,
    };
    let spread = match kind {
        OreKind::Gold => 8,
        _ => 14,
    };
    let depth = 1.0 + level as f32 * 0.18;
    ((base as f32 + (salt % spread) as f32) * depth).round() as u16
}

// ---------------------------------------------------------------------------
// Deterministic RNG / noise. StdRng would also be deterministic inside one
// crate version, but a tiny local generator keeps generation reproducible
// across platforms and independent of iteration order.
// ---------------------------------------------------------------------------

const DIRS: [(i32, i32); 8] = [
    (0, -1),
    (0, 1),
    (-1, 0),
    (1, 0),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
];

struct DetRng {
    state: u64,
}

impl DetRng {
    fn new(seed: u64, rx: i32, ry: i32, level: usize, salt: u64) -> Self {
        let mut state = seed;
        state ^= (rx as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        state ^= (ry as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        state ^= (level as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        state ^= salt.wrapping_mul(0xD6E8_FEB8_6659_FD93);
        Self { state }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() % n as u64) as usize
        }
    }
}

fn hash2(x: i32, y: i32, seed: u64) -> u64 {
    let mut z = seed
        ^ (x as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as i64 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn value_noise(x: f32, y: f32, seed: u64) -> f32 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let fx = x - xi as f32;
    let fy = y - yi as f32;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let h = |x: i32, y: i32| (hash2(x, y, seed) >> 40) as f32 / (1u64 << 24) as f32;
    let a = h(xi, yi);
    let b = h(xi + 1, yi);
    let c = h(xi, yi + 1);
    let d = h(xi + 1, yi + 1);
    let ab = a + (b - a) * sx;
    let cd = c + (d - c) * sx;
    ab + (cd - ab) * sy
}

fn fbm(x: f32, y: f32, seed: u64, octaves: usize) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.55;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        sum += value_noise(x * freq, y * freq, seed ^ (o as u64).wrapping_mul(0x9E37_79B9))
            * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    if norm > 0.0 {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;

fn hash_u8(h: &mut u64, v: u8) {
    *h ^= v as u64;
    *h = h.wrapping_mul(0x0000_0100_0000_01B3);
}

fn hash_u16(h: &mut u64, v: u16) {
    hash_u8(h, (v & 0xFF) as u8);
    hash_u8(h, (v >> 8) as u8);
}

fn hash_u32(h: &mut u64, v: u32) {
    for b in v.to_le_bytes() {
        hash_u8(h, b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_planet() -> Planet {
        Planet::flat_test()
    }

    fn first_ore_cell(region: &UndergroundRegion) -> (CellPos, OreKind, u16) {
        for level in 0..LEVELS {
            for y in 0..REGION_H {
                for x in 0..REGION_W {
                    let pos = CellPos::new(level, x, y).unwrap();
                    let cell = region.cell_at(pos).unwrap();
                    if let Some(kind) = cell.ore {
                        return (pos, kind, cell.ore_units);
                    }
                }
            }
        }
        panic!("generated region has no ore");
    }

    #[test]
    fn cave_generation_is_deterministic_and_order_independent() {
        let planet = flat_planet();
        let mut a = UndergroundWorld::new(0xDEAD_BEEF);
        let mut b = UndergroundWorld::new(0xDEAD_BEEF);
        let id_a = a.ensure_region(&planet, 300, 200).unwrap();
        let id_b = b.ensure_region(&planet, 300, 200).unwrap();
        let ra = a.region(id_a).unwrap();
        let rb = b.region(id_b).unwrap();
        assert_eq!(ra.fingerprint(), rb.fingerprint());
        assert!(ra.natural_cave_tiles > 0, "natural caves must exist");
        assert!(ra.ore_initial_total() > 0, "ore veins must exist");
        assert!(
            ra.water_pockets > 0 || ra.gas_pockets > 0,
            "water/gas pockets must be generated"
        );

        // Different generation order must not change content.
        let mut c = UndergroundWorld::new(0xDEAD_BEEF);
        let _ = c.ensure_region(&planet, 900, 400).unwrap();
        let id_c = c.ensure_region(&planet, 300, 200).unwrap();
        assert_eq!(a.region(id_a).unwrap().fingerprint(), c.region(id_c).unwrap().fingerprint());
        assert_eq!(a.region(id_a).unwrap().ore_initial_total(), c.region(id_c).unwrap().ore_initial_total());
    }

    #[test]
    fn different_world_seed_changes_underground() {
        let planet = flat_planet();
        let mut a = UndergroundWorld::new(11);
        let mut b = UndergroundWorld::new(12);
        let ia = a.ensure_region(&planet, 300, 200).unwrap();
        let ib = b.ensure_region(&planet, 300, 200).unwrap();
        assert_ne!(
            a.region(ia).unwrap().fingerprint(),
            b.region(ib).unwrap().fingerprint()
        );
    }

    #[test]
    fn entrance_digs_tunnels_and_ore() {
        let planet = flat_planet();
        let mut w = UndergroundWorld::new(0xC0FF_EE00);
        let eid = w.create_entrance(&planet, 320, 240, 7, 0.0).unwrap();
        let rid = w.entrance(eid).unwrap().region_id;
        let before = w.region(rid).unwrap().natural_cave_tiles;
        let before_mined = w.region(rid).unwrap().mined_tiles;
        for _ in 0..400 {
            if w.dig_from_entrance(eid, 8.0).is_none() {
                break;
            }
        }
        let r = w.region(rid).unwrap();
        assert!(r.mined_tiles > before_mined + 8, "tunnel must advance");
        assert!(r.natural_cave_tiles >= before);
        assert!(w.entrance(eid).unwrap().frontier_len() > 0);
        // Every extracted unit is accounted for by the entrance stockpile.
        let hauled = w.entrance(eid).unwrap().stock().iter().sum::<u32>()
            + w.entrance(eid).unwrap().stone_stock();
        assert!(hauled > 0, "digging must yield ore or stone");
    }

    #[test]
    fn ore_extraction_conserves_the_reserve() {
        let planet = flat_planet();
        let mut w = UndergroundWorld::new(77);
        let rid = w.ensure_region(&planet, 640, 320).unwrap();
        let (pos, kind, units) = first_ore_cell(w.region(rid).unwrap());
        let initial_total = w.region(rid).unwrap().ore_initial_total();
        let initial_kind = w.region(rid).unwrap().initial_ore[kind.index()];

        let out = w.mine_cell(rid, pos.level(), pos.x(), pos.y(), 1_000.0).unwrap();
        assert!(out.completed);
        assert_eq!(out.ore, Some(kind));
        assert_eq!(out.ore_units, units as u32);
        assert_eq!(w.region(rid).unwrap().cell_at(pos).unwrap().kind, CellKind::Air);
        assert_eq!(
            w.region(rid).unwrap().ore_remaining[kind.index()],
            initial_kind - units as u32
        );
        assert_eq!(
            w.region(rid).unwrap().ore_remaining_total() + w.region(rid).unwrap().ore_mined.iter().sum::<u32>(),
            initial_total
        );
        // The same cell cannot be mined twice.
        assert!(w.mine_cell(rid, pos.level(), pos.x(), pos.y(), 1_000.0).is_none());
    }

    #[test]
    fn unsupported_tunnel_collapses_but_support_holds() {
        let planet = flat_planet();
        let mut w = UndergroundWorld::new(99);
        let rid_a = w.ensure_region(&planet, 200, 150).unwrap();
        // Find rock away from natural caves.
        let pos_a = (0..LEVELS)
            .flat_map(|l| (0..REGION_H).flat_map(move |y| (0..REGION_W).map(move |x| (l, x, y))))
            .find_map(|(l, x, y)| {
                let p = CellPos::new(l, x, y)?;
                w.region(rid_a)
                    .and_then(|r| r.cell_at(p))
                    .filter(|c| c.kind == CellKind::Rock && c.ore.is_none())
                    .map(|_| p)
            })
            .expect("rock cell");
        assert!(w
            .mine_cell(rid_a, pos_a.level(), pos_a.x(), pos_a.y(), 1_000.0)
            .unwrap()
            .completed);
        let mut collapsed = false;
        for _ in 0..60 {
            let ev = w.step(1.0);
            if ev.iter().any(|e| e.pos == pos_a) {
                collapsed = true;
                break;
            }
        }
        assert!(collapsed, "unsupported manufactured tunnel must collapse");
        assert_eq!(
            w.region(rid_a).unwrap().cell_at(pos_a).unwrap().kind,
            CellKind::Rubble
        );

        let rid_b = w.ensure_region(&planet, 800, 500).unwrap();
        let pos_b = (0..LEVELS)
            .flat_map(|l| (0..REGION_H).flat_map(move |y| (0..REGION_W).map(move |x| (l, x, y))))
            .find_map(|(l, x, y)| {
                let p = CellPos::new(l, x, y)?;
                w.region(rid_b)
                    .and_then(|r| r.cell_at(p))
                    .filter(|c| c.kind == CellKind::Rock && c.ore.is_none())
                    .map(|_| p)
            })
            .expect("rock cell");
        w.mine_cell(rid_b, pos_b.level(), pos_b.x(), pos_b.y(), 1_000.0)
            .unwrap();
        assert!(w.install_support(rid_b, pos_b));
        for _ in 0..80 {
            let _ = w.step(1.0);
        }
        assert_eq!(
            w.region(rid_b).unwrap().cell_at(pos_b).unwrap().kind,
            CellKind::Air,
            "supported tunnel must not collapse"
        );
        assert!(w.region(rid_b).unwrap().supports_built >= 1);
    }

    #[test]
    fn water_and_gas_pockets_release_finite_volumes() {
        let planet = flat_planet();
        let mut w = UndergroundWorld::new(4242);
        let rid = w.ensure_region(&planet, 100, 100).unwrap();
        let mut water = None;
        let mut gas = None;
        for level in 0..LEVELS {
            for y in 0..REGION_H {
                for x in 0..REGION_W {
                    let p = CellPos::new(level, x, y).unwrap();
                    let c = w.region(rid).unwrap().cell_at(p).unwrap();
                    if water.is_none() && c.kind == CellKind::WaterPocket {
                        water = Some((p, c.water_units));
                    }
                    if gas.is_none() && c.kind == CellKind::GasPocket {
                        gas = Some((p, c.gas_units));
                    }
                }
            }
        }
        let (wp, wu) = water.expect("water pocket");
        let out = w.mine_cell(rid, wp.level(), wp.x(), wp.y(), 1_000.0).unwrap();
        assert_eq!(out.water_released, wu as u32);
        assert_eq!(w.total_water_released, wu as u64);
        let (gp, gu) = gas.expect("gas pocket");
        let out = w.mine_cell(rid, gp.level(), gp.x(), gp.y(), 1_000.0).unwrap();
        assert_eq!(out.gas_released, gu as u32);
        assert_eq!(w.total_gas_released, gu as u64);
    }

    #[test]
    fn partial_mining_accumulates_work() {
        let planet = flat_planet();
        let mut w = UndergroundWorld::new(123);
        let rid = w.ensure_region(&planet, 500, 300).unwrap();
        let pos = (0..LEVELS)
            .flat_map(|l| (0..REGION_H).flat_map(move |y| (0..REGION_W).map(move |x| (l, x, y))))
            .find_map(|(l, x, y)| {
                let p = CellPos::new(l, x, y)?;
                w.region(rid)
                    .and_then(|r| r.cell_at(p))
                    .filter(|c| c.kind == CellKind::Rock)
                    .map(|_| p)
            })
            .unwrap();
        let out = w.mine_cell(rid, pos.level(), pos.x(), pos.y(), 0.5).unwrap();
        assert!(!out.completed);
        assert!(w.region(rid).unwrap().cell_at(pos).unwrap().progress > 0);
        assert!(w.region(rid).unwrap().cell_at(pos).unwrap().kind.is_solid());
    }

    #[test]
    fn memory_and_work_are_bounded() {
        let planet = flat_planet();
        let mut w = UndergroundWorld::new(7);
        for ry in 0..(GRID_H as i32 / REGION_H as i32) {
            for rx in 0..(GRID_W as i32 / REGION_W as i32) {
                let _ = w.ensure_region(&planet, rx * REGION_W as i32, ry * REGION_H as i32);
            }
        }
        assert!(w.region_count() <= MAX_REGIONS);
        assert!(
            w.estimated_memory_bytes() <= 16 * 1024 * 1024,
            "underground memory must stay bounded, got {} bytes",
            w.estimated_memory_bytes()
        );
        // Collapse work per call is capped.
        let rid = w.ensure_region(&planet, 0, 0).unwrap();
        assert!(w.region(rid).is_some());
        for _ in 0..MAX_COLLAPSE_CHECKS_PER_STEP * 4 {
            let events = w.step(1.0);
            assert!(events.len() <= MAX_COLLAPSE_CHECKS_PER_STEP);
        }
        // Mining queues are capped as well.
        for level in 0..LEVELS {
            for y in 0..REGION_H {
                for x in 0..REGION_W {
                    let _ = w.mine_cell(rid, level, x, y, 1_000.0);
                }
            }
        }
        assert!(w.region(rid).unwrap().unstable_len() <= MAX_UNSTABLE);
    }

    #[test]
    fn mine_site_selection_is_deterministic() {
        let planet = flat_planet();
        let a = UndergroundWorld::new(31337);
        let b = UndergroundWorld::new(31337);
        let sa = a.pick_mine_site(&planet, 600.0, 300.0, 50.0, 3);
        let sb = b.pick_mine_site(&planet, 600.0, 300.0, 50.0, 3);
        assert_eq!(sa, sb);
        assert!(sa.is_some());
        let (x, y) = sa.unwrap();
        assert!(!planet.biome[planet_index(x, y)].is_water());
    }

    #[test]
    fn subsidence_lowers_planet_surface() {
        let mut planet = flat_planet();
        let idx = planet_idx(300, 200);
        let before_e = planet.elevation[idx];
        let before_b = planet.biomass[idx];
        planet.surface_subsidence(300.0, 200.0, 1.0);
        assert!(planet.elevation[idx] < before_e);
        assert!(planet.biomass[idx] <= before_b);
    }

    fn planet_idx(x: usize, y: usize) -> usize {
        y * GRID_W + x
    }
}
