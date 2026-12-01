use crate::sim::road_art::{self, EdgeTexel, RoadPlacement, StreetCross};
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};

pub const GRID_W: usize = 1280;
pub const GRID_H: usize = 640;
/// Texels per tile. Deliberately kept at 2.
///
/// Raising this to 4 would quadruple the Earth texture budget (13.1 MB ->
/// 52.4 MB of RGBA) and the per-frame `render_rgba` cost. Measured cost on the
/// dev machine is ~29 ms/frame at scale 2 (see `bench_ground_render_cost`),
/// already inside the 65 ms texture-refresh budget; scale 4 would be ~116 ms
/// and blow it. Close-zoom break-up is solved instead with coherent tile
/// tinting plus world-space ground-detail sprites, whose cost is O(visible
/// tiles) rather than O(texture pixels).
pub const TEX_SCALE: usize = 2;
pub const TEX_W: usize = GRID_W * TEX_SCALE;
pub const TEX_H: usize = GRID_H * TEX_SCALE;

pub const OFFWORLD_W: usize = 400;
pub const OFFWORLD_H: usize = 200;
pub const OFFWORLD_TEX_W: usize = OFFWORLD_W * TEX_SCALE;
pub const OFFWORLD_TEX_H: usize = OFFWORLD_H * TEX_SCALE;

/// Coarse simulation chunk size in tiles.  This intentionally matches the
/// statistical cohort grid so a dirty chunk can be handed directly to the
/// off-camera systems.
pub const CHUNK_TILES: usize = 80;
pub const CHUNK_COLS: usize = GRID_W / CHUNK_TILES;
pub const CHUNK_ROWS: usize = GRID_H / CHUNK_TILES;
pub const CHUNK_COUNT: usize = CHUNK_COLS * CHUNK_ROWS;
const CHUNK_WORDS: usize = (CHUNK_COUNT + 63) / 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Biome {
    DeepOcean,
    ShallowWater,
    Beach,
    Desert,
    Savanna,
    Grassland,
    Forest,
    Taiga,
    Tundra,
    Mountain,
    SnowPeak,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapOverlay {
    Biome,
    Temperature,
    Biomass,
}

/// Minimum road wear that counts as a visible path. Wear below this is just
/// scuffed ground and must not be painted.
pub const ROAD_TILE_MIN: u8 = 24;

/// Bounded paving budget: how many road tiles one settlement may repave in a
/// single tick. Paving a large town therefore takes several ticks instead of
/// one unbounded sweep, and the cost never scales with territory area.
pub const SETTLEMENT_PAVING_PER_TICK: usize = 64;

/// Warm ambient lift applied to shadowed ground at night. Applying the same
/// multiplier to every channel made dusk a cold blue-green wash; lifting red
/// most and blue least keeps the night readable and neutral-warm while still
/// darkening the ground below sprites and buildings.
const NIGHT_AMBIENT_LIFT: [f32; 3] = [26.0, 20.0, 13.0];

/// Physical pavement class of a road tile.
///
/// Roads are not a boolean. The class is stored per tile so the renderer can
/// pick an era-appropriate material (dirt, rutted cart track, cobble, asphalt)
/// and so a later upgrade visibly replaces the older surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum RoadSurface {
    /// Animal trail / bare footpath. Ragged, grass shows through.
    Trail = 0,
    /// Cleared dirt path connecting an agricultural settlement.
    Dirt = 1,
    /// Rutted ox-cart track.
    Cart = 2,
    /// Cobbled or gravel-paved road.
    Paved = 3,
    /// Modern asphalt or concrete highway.
    Asphalt = 4,
    /// Rail bed: gravel ballast with sleepers and steel.
    Railway = 5,
}

impl RoadSurface {
    pub const ALL: [RoadSurface; 6] = [
        RoadSurface::Trail,
        RoadSurface::Dirt,
        RoadSurface::Cart,
        RoadSurface::Paved,
        RoadSurface::Asphalt,
        RoadSurface::Railway,
    ];

    pub const fn from_u8(value: u8) -> Self {
        match value {
            1 => RoadSurface::Dirt,
            2 => RoadSurface::Cart,
            3 => RoadSurface::Paved,
            4 => RoadSurface::Asphalt,
            5 => RoadSurface::Railway,
            _ => RoadSurface::Trail,
        }
    }

    /// Surface a settlement rebuilds its streets to once it reaches `era`.
    ///
    /// This is the single era gate for paving: newly built roads
    /// ([`Self::from_era`]) and existing settlement streets
    /// ([`Planet::upgrade_settlement_road_surfaces`]) both read it, so the map
    /// never shows a paved link beside a dirt main street in the same town.
    ///
    /// * Stone & Fire: bare footpaths only (`Trail`);
    /// * Agriculture: cleared dirt lanes (`Dirt`);
    /// * Medicine: wheeled cart ruts (`Cart`);
    /// * Metallurgy: first masonry/cobble (`Paved`); this is the same gate
    ///   that promotes a dirt road link to a paved one;
    /// * Writing & Schools: still cobbled (`Paved`);
    /// * Engineering: industrial asphalt (`Asphalt`);
    /// * Computing / Aerospace: keep asphalt, never downgraded.
    pub fn settlement_target(era: crate::sim::tech::TechEra) -> Self {
        use crate::sim::tech::TechEra;
        match era {
            TechEra::StoneAndFire => RoadSurface::Trail,
            TechEra::Agriculture => RoadSurface::Dirt,
            TechEra::Medicine => RoadSurface::Cart,
            TechEra::Metallurgy | TechEra::WritingAndSchools => RoadSurface::Paved,
            TechEra::Engineering | TechEra::Computing | TechEra::Aerospace => RoadSurface::Asphalt,
        }
    }

    /// Surface a tribe of `era` naturally builds for ordinary roads.
    pub fn from_era(era: crate::sim::tech::TechEra) -> Self {
        Self::settlement_target(era)
    }

    /// One bounded paving step toward `target`.
    ///
    /// Primitive surfaces climb one class at a time, so a footpath becomes a
    /// dirt lane, then a cart track, then cobble instead of jumping straight
    /// to stone. A surface already at or above the target is returned
    /// unchanged: paving never downgrades a better road, and a rail bed is
    /// never stripped by an ordinary street pass.
    pub fn upgraded_toward(self, target: RoadSurface) -> Self {
        if self >= target {
            return self;
        }
        match self {
            RoadSurface::Trail => RoadSurface::Dirt,
            RoadSurface::Dirt => RoadSurface::Cart,
            RoadSurface::Cart => RoadSurface::Paved,
            RoadSurface::Paved => RoadSurface::Asphalt,
            // Railway sorts above every paved class; a street pass leaves it.
            RoadSurface::Asphalt | RoadSurface::Railway => self,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            RoadSurface::Trail => "Footpath",
            RoadSurface::Dirt => "Dirt road",
            RoadSurface::Cart => "Cart track",
            RoadSurface::Paved => "Paved road",
            RoadSurface::Asphalt => "Highway",
            RoadSurface::Railway => "Rail bed",
        }
    }

    /// Full paved width in tiles. Footpaths are barely wider than one tile and
    /// rely on ragged grass fringes; highways fill four tiles.
    pub const fn width_tiles(self) -> f32 {
        match self {
            RoadSurface::Trail => 2.0,
            RoadSurface::Dirt => 2.1,
            RoadSurface::Cart => 2.5,
            RoadSurface::Paved => 3.2,
            RoadSurface::Asphalt => 4.2,
            RoadSurface::Railway => 2.6,
        }
    }

    /// Wear written into `Planet::road` when the surface is built.
    pub const fn strength(self) -> u8 {
        match self {
            RoadSurface::Trail => 52,
            RoadSurface::Dirt => 82,
            RoadSurface::Cart => 108,
            RoadSurface::Paved => 146,
            RoadSurface::Asphalt => 186,
            RoadSurface::Railway => 176,
        }
    }

    /// Lateral wander amplitude in tiles. Primitive paths meander; engineered
    /// roads are deliberately straighter.
    pub const fn wander_tiles(self) -> f32 {
        match self {
            RoadSurface::Trail => 3.6,
            RoadSurface::Dirt => 3.0,
            RoadSurface::Cart => 2.4,
            RoadSurface::Paved => 1.6,
            RoadSurface::Asphalt => 1.0,
            RoadSurface::Railway => 1.2,
        }
    }

    /// Steepest local elevation change the surface is willing to cross. A
    /// footpath simply stops at a cliff; a modern highway is graded through.
    pub const fn max_slope(self) -> f32 {
        match self {
            RoadSurface::Trail => 0.055,
            RoadSurface::Dirt => 0.070,
            RoadSurface::Cart => 0.085,
            RoadSurface::Paved => 0.110,
            RoadSurface::Asphalt => 0.150,
            RoadSurface::Railway => 0.080,
        }
    }

    /// Base material palette used by the baked road texture and by the
    /// bridge/approach pass: `(body, lit grain, shadow grain)`. Keeping it in
    /// one place is what makes a bridge deck and the road on both banks read
    /// as the same material.
    pub const fn palette(self) -> ([u8; 3], [u8; 3], [u8; 3]) {
        match self {
            RoadSurface::Trail => ([126, 105, 72], [150, 128, 90], [96, 82, 58]),
            RoadSurface::Dirt => ([139, 112, 76], [162, 136, 96], [108, 88, 62]),
            RoadSurface::Cart => ([130, 113, 86], [156, 140, 110], [96, 84, 66]),
            RoadSurface::Paved => ([126, 124, 116], [154, 152, 144], [92, 92, 88]),
            RoadSurface::Asphalt => ([72, 74, 80], [96, 98, 104], [52, 54, 60]),
            RoadSurface::Railway => ([104, 100, 92], [132, 126, 114], [74, 72, 68]),
        }
    }
}

/// Maximum number of bridge/ford spans retained per planet. A span is a
/// bounded, explicit record (two banks, a kind and the road surface it
/// carries); it is not a per-tile raster and therefore cannot grow without
/// limit as roads are repainted.
pub const MAX_BRIDGE_SPANS: usize = 4096;

/// Explicit structure carrying a road across water.
///
/// Ordinary road wear/pavement is never written onto water tiles. A crossing
/// is a separate, visible structure: a ford (shallow passable stones) or a
/// bridge whose material follows the builder's era.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum CrossingKind {
    None = 0,
    Ford = 1,
    LogBridge = 2,
    StoneBridge = 3,
    SteelBridge = 4,
}

impl CrossingKind {
    pub const fn from_u8(value: u8) -> Self {
        match value {
            1 => CrossingKind::Ford,
            2 => CrossingKind::LogBridge,
            3 => CrossingKind::StoneBridge,
            4 => CrossingKind::SteelBridge,
            _ => CrossingKind::None,
        }
    }

    pub const fn is_crossing(self) -> bool {
        !matches!(self, CrossingKind::None)
    }

    pub const fn is_bridge(self) -> bool {
        matches!(
            self,
            CrossingKind::LogBridge | CrossingKind::StoneBridge | CrossingKind::SteelBridge
        )
    }

    pub const fn is_ford(self) -> bool {
        matches!(self, CrossingKind::Ford)
    }

    /// Bridge material available to a culture of `era`. Fords are handled
    /// separately because they are a shallow-water shortcut, not a structure.
    pub fn bridge_for_era(era: crate::sim::tech::TechEra) -> Self {
        use crate::sim::tech::TechEra;
        match era {
            TechEra::StoneAndFire | TechEra::Agriculture => CrossingKind::LogBridge,
            TechEra::Medicine | TechEra::Metallurgy | TechEra::WritingAndSchools => {
                CrossingKind::StoneBridge
            }
            TechEra::Engineering | TechEra::Computing | TechEra::Aerospace => {
                CrossingKind::SteelBridge
            }
        }
    }

    /// Widest water gap (bank centre to bank centre, in tiles) this crossing
    /// can span. This is the bound that keeps a road from bridging an ocean.
    pub const fn max_span_tiles(self) -> f32 {
        match self {
            CrossingKind::None => 0.0,
            CrossingKind::Ford => 3.0,
            CrossingKind::LogBridge => 3.5,
            CrossingKind::StoneBridge => 8.0,
            CrossingKind::SteelBridge => 24.0,
        }
    }

    /// Materials charged per crossing tile. Fords need little more than
    /// clearance labour; steel is an engineered structure.
    pub const fn cost_per_tile(self) -> f32 {
        match self {
            CrossingKind::None => 0.0,
            CrossingKind::Ford => 0.35,
            CrossingKind::LogBridge => 1.5,
            CrossingKind::StoneBridge => 5.0,
            CrossingKind::SteelBridge => 12.0,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            CrossingKind::None => "No crossing",
            CrossingKind::Ford => "Ford",
            CrossingKind::LogBridge => "Log bridge",
            CrossingKind::StoneBridge => "Stone bridge",
            CrossingKind::SteelBridge => "Steel bridge",
        }
    }
}

/// One world-space crossing between two banks. `ax/ay` and `bx/by` are tile
/// coordinates in the road's unwrapped frame (x may fall just outside
/// `0..GRID_W` near the world seam); renderers wrap them deterministically.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BridgeSpan {
    pub ax: f32,
    pub ay: f32,
    pub bx: f32,
    pub by: f32,
    pub kind: CrossingKind,
    pub surface: u8,
}

impl BridgeSpan {
    pub fn surface_kind(&self) -> RoadSurface {
        RoadSurface::from_u8(self.surface)
    }

    pub fn length_tiles(&self) -> f32 {
        let mut dx = (self.bx - self.ax).rem_euclid(GRID_W as f32);
        if dx > GRID_W as f32 * 0.5 {
            dx -= GRID_W as f32;
        }
        (dx * dx + (self.by - self.ay) * (self.by - self.ay)).sqrt()
    }
}

/// How a road paint pass may treat water. Designing this as an explicit policy
/// keeps the plain [`Planet::paint_road`] behaviour (stop at the bank) available
/// for tests and for callers that do not want structures.
#[derive(Clone, Copy, Debug)]
pub struct CrossingPolicy {
    pub enabled: bool,
    pub era: crate::sim::tech::TechEra,
    /// Materials available for crossings in this pass. A crossing whose
    /// estimate exceeds the remaining budget is refused and the road stops at
    /// the near bank.
    pub budget: f32,
    pub allow_fords: bool,
}

impl CrossingPolicy {
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            era: crate::sim::tech::TechEra::StoneAndFire,
            budget: 0.0,
            allow_fords: false,
        }
    }

    pub fn for_era(era: crate::sim::tech::TechEra, budget: f32) -> Self {
        Self {
            enabled: true,
            era,
            budget: budget.max(0.0),
            allow_fords: true,
        }
    }
}

/// Side effects of one road paint pass, used to charge bridge materials and to
/// emit a construction event.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RoadPaintReport {
    pub crossing_tiles: u32,
    pub bridges: u32,
    pub fords: u32,
    pub spent: f32,
}

/// Longest door connector a settlement will carve in one pass, in tiles.
///
/// Access roads are deliberately short: a door either reaches the existing
/// street network (or the village centre) within this distance, or the site is
/// left alone and retried when the network grows closer.
pub const ACCESS_ROAD_MAX_TILES: i32 = 24;

/// Side effects of one door-connector carve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AccessRoadReport {
    /// Path tiles that gained a new road surface (widening is not counted).
    pub tiles: u32,
    /// True when a valid one-bend path reached the requested target.
    pub reached: bool,
}

impl Biome {
    fn content_def(self) -> &'static crate::sim::defs::BiomeDef {
        crate::sim::defs::content()
            .biome(self as usize)
            .expect("Biome order must match the validated content pack")
    }

    pub fn name(self) -> &'static str {
        self.content_def().name.as_str()
    }

    pub fn is_water(self) -> bool {
        self.content_def().water
    }

    pub fn carrying_capacity(self) -> f32 {
        self.content_def().carrying_capacity
    }

    pub fn base_color(self) -> [u8; 3] {
        self.content_def().color
    }
}

pub struct Planet {
    pub elevation: Vec<f32>,
    /// Climatological baseline moisture from terrain generation. This is the
    /// static "where the world is normally wet" field; it is NOT daily weather.
    pub moisture: Vec<f32>,
    pub base_temp: Vec<f32>,
    pub temp: Vec<f32>,
    pub biomass: Vec<f32>,
    pub ore: Vec<f32>,
    /// Dynamic daily rainfall intensity (0..~1), rewritten by WeatherSystem.
    pub rainfall: Vec<f32>,
    /// Plant-available water in the top soil (0..soil capacity).
    pub soil_moisture: Vec<f32>,
    /// Slow-moving soil fertility (0.02..1). Fire, erosion, overgrazing and
    /// prolonged drought reduce it; recovery is intentionally very slow.
    pub soil_fertility: Vec<f32>,
    /// Local flood water depth proxy (0..1), from rainfall/runoff excess.
    pub standing_water: Vec<f32>,
    /// Active fire intensity per tile (0..1). 0 means no fire.
    pub fire: Vec<f32>,
    /// Bounded burnt/char scar per tile (0..255). Fire raises it and weather
    /// slowly weathers it away, so burned ground stays readable after the
    /// flames are gone. Derived visual state, not saved: an old save reloads
    /// with fresh ground rather than a stale scar map, and the world format is
    /// unchanged.
    pub char: Vec<u8>,
    pub road: Vec<u8>,
    /// Pavement class per tile (`RoadSurface as u8`). Kept separate from the
    /// wear byte so ages of road can coexist and be rendered distinctly.
    pub road_surface: Vec<u8>,
    /// Explicit crossing structure per tile (`CrossingKind as u8`, 0 = none).
    /// A bridge/ford tile is water and deliberately carries no ordinary road
    /// wear; the renderer draws the structure from this marker and the span
    /// list instead of painting a road stripe over the sea.
    pub crossing: Vec<u8>,
    /// Bounded world-space bridge/ford spans used by the renderer. Ordering is
    /// deterministic because roads are painted in deterministic simulation
    /// order.
    pub bridges: Vec<BridgeSpan>,
    /// Utility coverage painted by the infrastructure layer (0..255). These
    /// layers are visual/telemetry outputs; the authoritative network graph
    /// lives in `sim::infrastructure`.
    pub water_service: Vec<u8>,
    pub sewer_service: Vec<u8>,
    pub power_service: Vec<u8>,
    pub telecom_service: Vec<u8>,
    pub biome: Vec<Biome>,
    pub river: Vec<bool>,
    pub hillshade: Vec<f32>,
    /// Building id occupying each tile (0 = free). This is the authoritative
    /// multi-tile land reservation used for placement and future interiors.
    pub building_id: Vec<u32>,
    /// Dirty-chunk bitmask.  Terrain consumers (cohorts, future renderers and
    /// minimaps) can skip chunks that have not changed since the last frame.
    pub dirty_chunks: Vec<u64>,
    pub dirty_chunk_count: usize,
    pub land_tiles: usize,
    pub total_biomass: f64,
    pub mean_surface_temp_c: f32,
}

impl Planet {
    pub fn generate(seed: u64) -> Self {
        let len = GRID_W * GRID_H;
        let mut elevation = vec![0.0; len];
        let mut moisture = vec![0.0; len];
        let mut base_temp = vec![0.0; len];
        let mut temp = vec![0.0; len];
        let mut biomass = vec![0.0; len];
        let mut ore = vec![0.0; len];
        let road = vec![0_u8; len];
        let road_surface = vec![0_u8; len];
        let crossing = vec![0_u8; len];
        let water_service = vec![0_u8; len];
        let sewer_service = vec![0_u8; len];
        let power_service = vec![0_u8; len];
        let telecom_service = vec![0_u8; len];
        let mut biome = vec![Biome::DeepOcean; len];
        let mut river = vec![false; len];

        let rows_data: Vec<(usize, Vec<(f32, f32, f32, Biome, f32, f32)>)> = (0..GRID_H)
            .into_par_iter()
            .map(|y| {
                let lat = (y as f32 / (GRID_H - 1) as f32) * 2.0 - 1.0;
                let abs_lat = lat.abs();
                let mut row_vals = Vec::with_capacity(GRID_W);

                for x in 0..GRID_W {
                    let angle = (x as f32 / GRID_W as f32) * 2.0 * PI;
                    let nx = angle.cos() * 1.75;
                    let nz = angle.sin() * 1.75;
                    let ny = lat * 2.15;

                    let e_continent = fbm3(nx, ny, nz, seed, 5);
                    let e_ridge = fbm3(nx * 3.2 + 4.2, ny * 3.2 - 1.7, nz * 3.2, seed ^ 0x55AA, 4);
                    let e_fine = fbm3(nx * 8.5 - 2.1, ny * 8.5 + 3.4, nz * 8.5, seed ^ 0xA11C, 2);
                    let e = (e_continent * 0.70 + e_ridge * 0.22 + e_fine * 0.08).clamp(0.0, 1.0);

                    let m = fbm3(
                        nx * 1.9 + 11.3,
                        ny * 1.9 + 7.1,
                        nz * 1.9 - 3.4,
                        seed ^ 0x9E37_79B9,
                        4,
                    )
                    .clamp(0.0, 1.0);

                    let lat_temp = 32.0 - 54.0 * abs_lat.powf(1.35);
                    let elev_penalty = ((e - 0.44).max(0.0)) * 42.0;
                    let t = lat_temp - elev_penalty;
                    let b = classify_biome(e, m, t);
                    let cap = b.carrying_capacity();

                    let ore_val = if matches!(b, Biome::Mountain | Biome::SnowPeak | Biome::Tundra)
                    {
                        fbm3(nx * 9.0, ny * 9.0, nz * 9.0, seed ^ 0xBEEF, 2)
                    } else if !b.is_water() && e > 0.56 {
                        0.35
                    } else {
                        0.0
                    };

                    row_vals.push((e, m, t, b, cap * 0.74, ore_val));
                }
                (y, row_vals)
            })
            .collect();

        let mut land_tiles = 0;
        for (y, row_vals) in rows_data {
            let row = y * GRID_W;
            for (x, (e, m, t, b, bio, o)) in row_vals.into_iter().enumerate() {
                let idx = row + x;
                elevation[idx] = e;
                moisture[idx] = m;
                base_temp[idx] = t;
                temp[idx] = t;
                biome[idx] = b;
                biomass[idx] = bio;
                ore[idx] = o;
                if !b.is_water() {
                    land_tiles += 1;
                }
            }
        }

        // Carve procedural rivers across continents
        let mut river_starts = Vec::new();
        for y in 40..(GRID_H - 40) {
            for x in 0..GRID_W {
                let idx = y * GRID_W + x;
                if elevation[idx] > 0.67
                    && moisture[idx] > 0.55
                    && hash3(x as i32, y as i32, 7, seed) > 0.985
                {
                    river_starts.push((x, y));
                }
            }
        }
        for (sx, sy) in river_starts.into_iter().take(85) {
            let mut cx = sx as i32;
            let mut cy = sy as i32;
            for _ in 0..260 {
                let cidx = (cy as usize) * GRID_W + (cx.rem_euclid(GRID_W as i32) as usize);
                if biome[cidx].is_water() {
                    break;
                }
                river[cidx] = true;
                moisture[cidx] = (moisture[cidx] + 0.28).min(1.0);
                biomass[cidx] = (biomass[cidx] + 0.22).min(1.0);

                let mut best_nx = cx;
                let mut best_ny = cy;
                let mut best_e = elevation[cidx];
                for &(ox, oy) in &[
                    (-1, 0),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                    (-1, -1),
                    (1, 1),
                    (-1, 1),
                    (1, -1),
                ] {
                    let ny = (cy + oy).clamp(1, (GRID_H - 2) as i32);
                    let nx = cx + ox;
                    let nidx = (ny as usize) * GRID_W + (nx.rem_euclid(GRID_W as i32) as usize);
                    if !river[nidx] && elevation[nidx] < best_e {
                        best_e = elevation[nidx];
                        best_nx = nx;
                        best_ny = ny;
                    }
                }
                if best_nx == cx && best_ny == cy {
                    break;
                }
                cx = best_nx;
                cy = best_ny;
            }
        }

        // Precompute relief hillshade
        let mut hillshade = vec![1.0_f32; len];
        for y in 1..(GRID_H - 1) {
            for x in 0..GRID_W {
                let xl = Self::wrap_x(x as i32 - 1);
                let xr = Self::wrap_x(x as i32 + 1);
                let dx = elevation[y * GRID_W + xr] - elevation[y * GRID_W + xl];
                let dy = elevation[(y + 1) * GRID_W + x] - elevation[(y - 1) * GRID_W + x];
                hillshade[y * GRID_W + x] = (1.0 - (dx + dy) * 2.8).clamp(0.65, 1.26);
            }
        }

        // Initial soil state: moist lowlands start wetter, deserts start dry.
        // These are approximations; WeatherSystem integrates the real balance.
        let mut rainfall = vec![0.0_f32; len];
        let mut soil_moisture = vec![0.0_f32; len];
        let mut soil_fertility = vec![0.0_f32; len];
        let standing_water = vec![0.0_f32; len];
        let fire = vec![0.0_f32; len];
        let char = vec![0_u8; len];
        for i in 0..len {
            let cap = soil_capacity(biome[i], river[i]);
            rainfall[i] = if biome[i].is_water() {
                0.0
            } else {
                (moisture[i] * 0.35).clamp(0.0, 1.0)
            };
            soil_moisture[i] = if biome[i].is_water() {
                1.0
            } else {
                (moisture[i] * 0.80 * cap).clamp(0.0, cap)
            };
            soil_fertility[i] = if biome[i].is_water() {
                0.0
            } else {
                (0.55 + 0.40 * biome[i].carrying_capacity() + if river[i] { 0.05 } else { 0.0 })
                    .clamp(0.35, 0.98)
            };
        }

        let mut planet = Self {
            elevation,
            moisture,
            base_temp,
            temp,
            biomass,
            ore,
            rainfall,
            soil_moisture,
            soil_fertility,
            standing_water,
            fire,
            char,
            road,
            road_surface,
            crossing,
            bridges: Vec::new(),
            water_service,
            sewer_service,
            power_service,
            telecom_service,
            biome,
            river,
            hillshade,
            building_id: vec![0; len],
            dirty_chunks: vec![0; CHUNK_WORDS],
            dirty_chunk_count: 0,
            land_tiles,
            total_biomass: 0.0,
            mean_surface_temp_c: 15.0,
        };
        planet.recompute_aggregates();
        planet
    }

    pub fn update(&mut self, dt_days: f32, season_factor: f32) {
        if dt_days <= 0.0 {
            return;
        }
        let growth_dt = dt_days.min(2.0);
        let base_temp = &self.base_temp;
        let biome = &self.biome;
        let river = &self.river;
        let soil = &self.soil_moisture;
        let fertility = &self.soil_fertility;

        let stats: (f64, f64) = self
            .temp
            .par_chunks_mut(GRID_W)
            .zip(self.biomass.par_chunks_mut(GRID_W))
            .enumerate()
            .map(|(y, (t_row, b_row))| {
                let lat = (y as f32 / (GRID_H - 1) as f32) * 2.0 - 1.0;
                let seasonal_shift = -lat * season_factor * 14.0;
                let row_off = y * GRID_W;
                let mut row_bio = 0.0_f64;
                let mut row_temp = 0.0_f64;

                for x in 0..GRID_W {
                    let idx = row_off + x;
                    let t = base_temp[idx] + seasonal_shift;
                    t_row[x] = t;
                    row_temp += t as f64;

                    let b = biome[idx];
                    if !b.is_water() {
                        // Fertility is the slow "can this land still support
                        // plants" term. Drought/fire/overgrazing lower it.
                        let mut cap = b.carrying_capacity() * (0.32 + 0.68 * fertility[idx]);
                        if river[idx] {
                            cap = (cap + 0.25).min(1.0);
                        }
                        let temp_factor = ((t + 4.0) / 22.0).clamp(0.05, 1.15);
                        // Soil moisture controls how fast the remaining
                        // vegetation can regrow. This is a bulk approximation,
                        // not a per-species water model.
                        let water_factor = (0.18 + 0.95 * soil[idx]).clamp(0.06, 1.10);
                        let cur = b_row[x];
                        if cur < cap {
                            let regen = 0.045
                                * cap
                                * temp_factor
                                * water_factor
                                * growth_dt
                                * (1.0 - cur / cap.max(0.001));
                            b_row[x] = (cur + regen).min(cap);
                        }
                        row_bio += b_row[x] as f64;
                    }
                }
                (row_bio, row_temp)
            })
            .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));

        self.total_biomass = stats.0;
        self.mean_surface_temp_c = (stats.1 / (GRID_W * GRID_H) as f64) as f32;
    }

    fn recompute_aggregates(&mut self) {
        let mut sum_b = 0.0_f64;
        let mut sum_t = 0.0_f64;
        for i in 0..self.biomass.len() {
            sum_b += self.biomass[i] as f64;
            sum_t += self.temp[i] as f64;
        }
        self.total_biomass = sum_b;
        self.mean_surface_temp_c = (sum_t / self.biomass.len() as f64) as f32;
    }

    #[inline]
    pub fn wrap_x(x: i32) -> usize {
        x.rem_euclid(GRID_W as i32) as usize
    }

    #[inline]
    pub fn clamp_y(y: i32) -> usize {
        y.clamp(0, (GRID_H - 1) as i32) as usize
    }

    #[inline]
    pub fn idx_at(&self, x: f32, y: f32) -> usize {
        let gx = Self::wrap_x(x.floor() as i32);
        let gy = Self::clamp_y(y.floor() as i32);
        gy * GRID_W + gx
    }

    /// Small deterministic world used by unit tests that only need valid
    /// arrays (no terrain generation cost).
    #[cfg(test)]
    pub(crate) fn flat_test() -> Self {
        let len = GRID_W * GRID_H;
        Self {
            elevation: vec![0.5; len],
            moisture: vec![0.5; len],
            base_temp: vec![15.0; len],
            temp: vec![15.0; len],
            biomass: vec![0.5; len],
            ore: vec![0.0; len],
            rainfall: vec![0.0; len],
            soil_moisture: vec![0.5; len],
            soil_fertility: vec![0.8; len],
            standing_water: vec![0.0; len],
            fire: vec![0.0; len],
            char: vec![0; len],
            road: vec![0; len],
            road_surface: vec![0; len],
            crossing: vec![0; len],
            bridges: Vec::new(),
            water_service: vec![0; len],
            sewer_service: vec![0; len],
            power_service: vec![0; len],
            telecom_service: vec![0; len],
            biome: vec![Biome::Grassland; len],
            river: vec![false; len],
            hillshade: vec![1.0; len],
            building_id: vec![0; len],
            land_tiles: len,
            total_biomass: len as f64 * 0.5,
            mean_surface_temp_c: 15.0,
            dirty_chunks: vec![0u64; CHUNK_COUNT.div_ceil(64)],
            dirty_chunk_count: 0,
        }
    }

    pub fn is_water_at(&self, x: f32, y: f32) -> bool {
        self.biome[self.idx_at(x, y)].is_water()
    }

    /// Water-holding capacity of the top soil at a world position.
    pub fn soil_capacity_at(&self, x: f32, y: f32) -> f32 {
        let idx = self.idx_at(x, y);
        soil_capacity(self.biome[idx], self.river[idx])
    }

    /// Normalized plant-available water at a world position.
    pub fn soil_water_ratio(&self, x: f32, y: f32) -> f32 {
        let idx = self.idx_at(x, y);
        let cap = self.soil_capacity_at(x, y).max(0.05);
        (self.soil_moisture[idx] / cap).clamp(0.0, 1.0)
    }

    /// Burn/char scar (0..255) at a world position. Feeds
    /// `SpriteAtlas::char_overlay`; 0 means untouched ground.
    #[inline]
    pub fn char_at(&self, x: f32, y: f32) -> u8 {
        self.char[self.idx_at(x, y)]
    }

    /// Raise a tile's burn scar by `amount`, saturating at 255. Used by the
    /// hazard layer for fires that burn without a queued flame cell.
    #[inline]
    pub fn add_char(&mut self, idx: usize, amount: u8) -> u8 {
        let next = self.char[idx].saturating_add(amount);
        self.char[idx] = next;
        next
    }

    /// Apply irrigation to the topsoil, capped by the tile's holding capacity.
    pub fn irrigate_at(&mut self, x: f32, y: f32, amount: f32) -> f32 {
        let idx = self.idx_at(x, y);
        let cap = soil_capacity(self.biome[idx], self.river[idx]).max(0.05);
        let before = self.soil_moisture[idx];
        self.soil_moisture[idx] = (before + amount.max(0.0)).min(cap);
        self.mark_chunk_dirty_at(x, y);
        self.soil_moisture[idx] - before
    }

    /// Slow nutrient/fertility enrichment from fallow, legumes or manure.
    pub fn enrich_soil_at(&mut self, x: f32, y: f32, amount: f32) {
        let idx = self.idx_at(x, y);
        self.soil_fertility[idx] = (self.soil_fertility[idx] + amount.max(0.0)).min(1.0);
    }

    /// Slow nutrient/fertility depletion from cropping, erosion or overgrazing.
    pub fn deplete_soil_at(&mut self, x: f32, y: f32, amount: f32) {
        let idx = self.idx_at(x, y);
        self.soil_fertility[idx] = (self.soil_fertility[idx] - amount.max(0.0)).max(0.02);
    }

    /// Coarse chunk index for a world position (x wraps, y clamps).
    #[inline]
    pub fn chunk_index_at(&self, x: f32, y: f32) -> usize {
        let cx = ((x / CHUNK_TILES as f32).floor() as i32).rem_euclid(CHUNK_COLS as i32) as usize;
        let cy =
            ((y / CHUNK_TILES as f32).floor() as i32).clamp(0, (CHUNK_ROWS - 1) as i32) as usize;
        cy * CHUNK_COLS + cx
    }

    #[inline]
    pub fn is_chunk_dirty(&self, chunk: usize) -> bool {
        if chunk >= CHUNK_COUNT {
            return false;
        }
        (self.dirty_chunks[chunk / 64] & (1u64 << (chunk % 64))) != 0
    }

    #[inline]
    pub fn mark_chunk_dirty(&mut self, chunk: usize) {
        if chunk >= CHUNK_COUNT {
            return;
        }
        let word = chunk / 64;
        let bit = 1u64 << (chunk % 64);
        if (self.dirty_chunks[word] & bit) == 0 {
            self.dirty_chunks[word] |= bit;
            self.dirty_chunk_count += 1;
        }
    }

    #[inline]
    pub fn mark_chunk_dirty_at(&mut self, x: f32, y: f32) {
        let chunk = self.chunk_index_at(x, y);
        self.mark_chunk_dirty(chunk);
    }

    /// Snapshot of dirty chunk indices.  Consumers should clear the map after
    /// processing (or use it as a hint and rely on `last_update_day` for
    /// correctness in the cohort layers).
    pub fn dirty_chunk_indices(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.dirty_chunk_count);
        for word in 0..self.dirty_chunks.len() {
            let mut bits = self.dirty_chunks[word];
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                let idx = word * 64 + bit;
                if idx < CHUNK_COUNT {
                    out.push(idx);
                }
                bits &= bits - 1;
            }
        }
        out
    }

    pub fn clear_dirty_chunks(&mut self) {
        self.dirty_chunks.fill(0);
        self.dirty_chunk_count = 0;
    }

    /// Cheap coarse sample of one statistical region.  Returns
    /// `(land_fraction, mean_carrying_capacity, mean_biomass)` and samples a
    /// bounded grid so even a huge region costs only a few hundred reads.
    pub fn cohort_region_sample(&self, region: usize) -> (f32, f32, f32) {
        let cx = region % CHUNK_COLS;
        let cy = (region / CHUNK_COLS).min(CHUNK_ROWS - 1);
        let x0 = cx * CHUNK_TILES;
        let y0 = cy * CHUNK_TILES;
        let stride = 8usize;
        let mut land = 0usize;
        let mut samples = 0usize;
        let mut cap_sum = 0.0f32;
        let mut bio_sum = 0.0f32;
        let mut y = y0;
        while y < y0 + CHUNK_TILES && y < GRID_H {
            let mut x = x0;
            while x < x0 + CHUNK_TILES && x < GRID_W {
                let idx = y * GRID_W + x;
                samples += 1;
                let b = self.biome[idx];
                if !b.is_water() {
                    land += 1;
                    cap_sum += b.carrying_capacity();
                    bio_sum += self.biomass[idx];
                }
                x += stride;
            }
            y += stride;
        }
        if samples == 0 {
            return (0.0, 0.0, 0.0);
        }
        let land_fraction = land as f32 / samples as f32;
        let mean_cap = if land > 0 { cap_sum / land as f32 } else { 0.0 };
        let mean_bio = if land > 0 { bio_sum / land as f32 } else { 0.0 };
        (land_fraction, mean_cap, mean_bio)
    }

    /// Apply aggregate grazing pressure over a whole region.  This lets
    /// off-camera cohorts affect the same biomass field as nearby agents
    /// without iterating all 6400 tiles at full frequency.
    pub fn graze_region(&mut self, region: usize, amount: f32) -> f32 {
        if amount <= 0.0 {
            return 0.0;
        }
        let cx = region % CHUNK_COLS;
        let cy = (region / CHUNK_COLS).min(CHUNK_ROWS - 1);
        let x0 = cx * CHUNK_TILES;
        let y0 = cy * CHUNK_TILES;
        let stride = 4usize;
        let mut land_tiles: Vec<usize> = Vec::new();
        let mut y = y0;
        while y < y0 + CHUNK_TILES && y < GRID_H {
            let mut x = x0;
            while x < x0 + CHUNK_TILES && x < GRID_W {
                let idx = y * GRID_W + x;
                if !self.biome[idx].is_water() && self.biomass[idx] > 0.0 {
                    land_tiles.push(idx);
                }
                x += stride;
            }
            y += stride;
        }
        if land_tiles.is_empty() {
            return 0.0;
        }
        let per_tile = amount / land_tiles.len() as f32;
        let mut eaten_total = 0.0f32;
        for idx in land_tiles {
            let eaten = self.biomass[idx].min(per_tile);
            self.biomass[idx] -= eaten;
            eaten_total += eaten;
        }
        self.mark_chunk_dirty(region);
        eaten_total
    }

    /// Surface desirability for an underground mine entrance. This is a pure
    /// query used by [`crate::sim::underground::UndergroundWorld::pick_mine_site`]:
    /// high, rocky and ore-bearing land scores best; water and already occupied
    /// building tiles score zero. The actual deposit is still a finite grid of
    /// cells underground, not this surface hint.
    pub fn mining_prospect_score(&self, x: f32, y: f32) -> f32 {
        let idx = self.idx_at(x, y);
        if self.biome[idx].is_water() || self.building_id[idx] != 0 {
            return 0.0;
        }
        let rock = ((self.elevation[idx] - 0.34).max(0.0) * 2.0).min(1.0);
        let ore = self.ore[idx].clamp(0.0, 1.0);
        let rugged = match self.biome[idx] {
            Biome::Mountain | Biome::SnowPeak => 0.30,
            Biome::Tundra | Biome::Taiga => 0.14,
            _ => 0.0,
        };
        (rock * 0.72 + ore * 0.85 + rugged).clamp(0.0, 2.0)
    }

    /// Apply a small, real surface subsidence after a shallow tunnel collapse.
    /// Elevation is lowered and biomass is killed in a 3x3 footprint. The
    /// biome classification is intentionally not changed mid-simulation; the
    /// lowered terrain and dead biomass are the physical consequences.
    pub fn surface_subsidence(&mut self, x: f32, y: f32, severity: f32) {
        let severity = severity.clamp(0.0, 2.0);
        if severity <= 0.0 {
            return;
        }
        let cx = x.floor() as i32;
        let cy = y.floor() as i32;
        let mut lost_biomass = 0.0_f64;
        for oy in -1..=1 {
            for ox in -1..=1 {
                let idx = self.idx_at((cx + ox) as f32, (cy + oy) as f32);
                let dist = ((ox * ox + oy * oy) as f32).sqrt();
                let drop = 0.0022 * severity / (1.0 + dist);
                self.elevation[idx] = (self.elevation[idx] - drop).max(0.28);
                if !self.biome[idx].is_water() {
                    let before = self.biomass[idx];
                    self.biomass[idx] = (before - 0.10 * severity / (1.0 + dist)).max(0.0);
                    lost_biomass += (before - self.biomass[idx]) as f64;
                }
            }
        }
        self.total_biomass = (self.total_biomass - lost_biomass).max(0.0);
    }

    pub fn footprint_blocked(&self, cx: f32, cy: f32, size: f32) -> bool {
        self.footprint_blocked_rect(crate::sim::civilization::TileRect::from_center_size(
            cx, cy, size,
        ))
    }

    /// True when any tile in `rect` already belongs to a building.
    pub fn footprint_blocked_rect(&self, rect: crate::sim::civilization::TileRect) -> bool {
        for oy in 0..rect.h as i32 {
            let ty = Self::clamp_y(rect.y + oy);
            for ox in 0..rect.w as i32 {
                let tx = Self::wrap_x(rect.x + ox);
                if self.building_id[ty * GRID_W + tx] != 0 {
                    return true;
                }
            }
        }
        false
    }

    /// Placement check: inside the map, on land, and free of other buildings.
    pub fn rect_is_buildable(&self, rect: crate::sim::civilization::TileRect) -> bool {
        if rect.y < 0 || rect.bottom() > GRID_H as i32 {
            return false;
        }
        for oy in 0..rect.h as i32 {
            let ty = Self::clamp_y(rect.y + oy);
            for ox in 0..rect.w as i32 {
                let tx = Self::wrap_x(rect.x + ox);
                let idx = ty * GRID_W + tx;
                if self.biome[idx].is_water() || self.building_id[idx] != 0 {
                    return false;
                }
            }
        }
        true
    }

    pub fn occupy_footprint(&mut self, cx: f32, cy: f32, size: f32, id: u32) {
        self.occupy_rect(
            crate::sim::civilization::TileRect::from_center_size(cx, cy, size),
            id,
        );
    }

    /// True when a real road tile (`road >= ROAD_TILE_MIN`) sits inside `rect`
    /// or within `margin` tiles of its edge. Placement uses this to leave a
    /// little clearance between buildings and the road network.
    pub fn road_within_rect(&self, rect: crate::sim::civilization::TileRect, margin: i32) -> bool {
        let m = margin.max(0);
        let y0 = (rect.y - m).max(0);
        let y1 = (rect.bottom() + m).min(GRID_H as i32);
        if y1 <= y0 {
            return false;
        }
        for ty in y0..y1 {
            let row = ty as usize * GRID_W;
            for ox in -m..(rect.w as i32 + m) {
                let tx = Self::wrap_x(rect.x + ox);
                if self.road[row + tx] >= ROAD_TILE_MIN {
                    return true;
                }
            }
        }
        false
    }

    /// Reserve every tile of `rect` for `id` and strip the site.
    ///
    /// A building owns its whole footprint from the moment it is placed, not
    /// only when it is finished. Reserving therefore also clears the things a
    /// construction site cannot contain: road wear/pavement, vegetation
    /// (biomass), fire and standing flood water. The renderer derives ground
    /// details from `building_id`, so the reservation is the single source of
    /// truth for what is inside the footprint.
    pub fn occupy_rect(&mut self, rect: crate::sim::civilization::TileRect, id: u32) {
        let mut cleared_biomass = 0.0_f64;
        for oy in 0..rect.h as i32 {
            let ty = Self::clamp_y(rect.y + oy);
            for ox in 0..rect.w as i32 {
                let tx = Self::wrap_x(rect.x + ox);
                let idx = ty * GRID_W + tx;
                self.building_id[idx] = id;
                self.road[idx] = 0;
                self.road_surface[idx] = 0;
                self.crossing[idx] = 0;
                self.fire[idx] = 0.0;
                self.char[idx] = 0;
                self.standing_water[idx] = 0.0;
                cleared_biomass += self.biomass[idx] as f64;
                self.biomass[idx] = 0.0;
                self.mark_chunk_dirty_at(tx as f32 + 0.5, ty as f32 + 0.5);
            }
        }
        self.total_biomass = (self.total_biomass - cleared_biomass).max(0.0);
    }

    /// Placement-facing name for [`Self::occupy_rect`]: reserve the entire
    /// footprint immediately and clear the site so the reserved rectangle can
    /// never be shared with another building, road or tree.
    pub fn reserve_building_site(&mut self, rect: crate::sim::civilization::TileRect, id: u32) {
        self.occupy_rect(rect, id);
    }

    /// Release all tiles of `rect` (demolition). Prefer
    /// [`Self::clear_footprint_for`] so that a stale rectangle cannot erase a
    /// neighbouring building.
    pub fn clear_footprint(&mut self, rect: crate::sim::civilization::TileRect) {
        for oy in 0..rect.h as i32 {
            let ty = Self::clamp_y(rect.y + oy);
            for ox in 0..rect.w as i32 {
                let tx = Self::wrap_x(rect.x + ox);
                self.building_id[ty * GRID_W + tx] = 0;
            }
        }
    }

    /// Release only the tiles owned by `id`.
    pub fn clear_footprint_for(&mut self, rect: crate::sim::civilization::TileRect, id: u32) {
        for oy in 0..rect.h as i32 {
            let ty = Self::clamp_y(rect.y + oy);
            for ox in 0..rect.w as i32 {
                let tx = Self::wrap_x(rect.x + ox);
                let idx = ty * GRID_W + tx;
                if self.building_id[idx] == id {
                    self.building_id[idx] = 0;
                }
            }
        }
    }

    pub fn graze_at(&mut self, x: f32, y: f32, amount: f32) -> f32 {
        let idx = self.idx_at(x, y);
        let avail = self.biomass[idx];
        let eaten = avail.min(amount);
        self.biomass[idx] = avail - eaten;
        if eaten > 0.0 {
            self.mark_chunk_dirty_at(x, y);
        }
        // Overgrazing pressure is concentrated when the soil is already dry.
        // This is a coarse stocking-pressure proxy, not a herd model, but it
        // gives a slow feedback from heavy foraging to desertification.
        let dryness = ((0.35 - self.soil_moisture[idx]) / 0.35).clamp(0.0, 1.0);
        if dryness > 0.0 {
            self.soil_fertility[idx] =
                (self.soil_fertility[idx] - eaten * 0.0014 * dryness).max(0.02);
            self.soil_moisture[idx] = (self.soil_moisture[idx] - eaten * 0.0005 * dryness).max(0.0);
        }
        eaten
    }

    /// Trample a small patch of ground into a footpath as citizens walk.
    ///
    /// The wear is deliberately ragged: the centre tile always gains wear and
    /// a deterministic neighbour is scuffed too, so popular routes widen into
    /// visible tracks instead of one-pixel threads.
    pub fn wear_road_at(&mut self, x: f32, y: f32) {
        let idx = self.idx_at(x, y);
        if self.biome[idx].is_water() || self.river[idx] || self.building_id[idx] != 0 {
            return;
        }
        self.road[idx] = self.road[idx].saturating_add(6);
        if self.road_surface[idx] < RoadSurface::Trail as u8 {
            self.road_surface[idx] = RoadSurface::Trail as u8;
        }
        self.mark_chunk_dirty_at(x, y);

        // Scuff one adjacent tile so a well-used path becomes 1-2 tiles wide
        // with soft, irregular edges.
        let gx = x.floor() as i32;
        let gy = y.floor() as i32;
        let h = hash3(gx, gy, 17, 0x51A7);
        if h < 0.42 {
            let (ox, oy) = if h < 0.21 { (1, 0) } else { (0, 1) };
            let nx = Self::wrap_x(gx + ox);
            let ny = Self::clamp_y(gy + oy);
            let nidx = ny * GRID_W + nx;
            if !self.biome[nidx].is_water()
                && !self.river[nidx]
                && self.building_id[nidx] == 0
            {
                self.road[nidx] = self.road[nidx].saturating_add(4);
                if self.road_surface[nidx] < RoadSurface::Trail as u8 {
                    self.road_surface[nidx] = RoadSurface::Trail as u8;
                }
                self.mark_chunk_dirty_at(nx as f32 + 0.5, ny as f32 + 0.5);
            }
        }
    }

    #[inline]
    fn elevation_near(&self, x: f32, y: f32) -> f32 {
        self.elevation[self.idx_at(x, y)]
    }

    /// Local steepness: the largest elevation step to a cardinal neighbour.
    fn local_steepness(&self, idx: usize) -> f32 {
        let x = idx % GRID_W;
        let y = idx / GRID_W;
        let e = self.elevation[idx];
        let mut steep = 0.0_f32;
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let nx = Self::wrap_x(x as i32 + dx);
            let ny = Self::clamp_y(y as i32 + dy);
            steep = steep.max((e - self.elevation[ny * GRID_W + nx]).abs());
        }
        steep
    }

    /// Stamp one radial road brush at a world point.
    fn stamp_road(&mut self, cx: f32, cy: f32, surface: RoadSurface, t: f32) {
        let width = surface.width_tiles();
        let r = width * 0.5;
        let core = (r - 0.55).max(0.0);
        let reach = (r + 0.55).ceil() as i32;
        let base_x = cx.floor() as i32;
        let base_y = cy.floor() as i32;
        let seed = 0x51A7_9E37 ^ (surface as u64).wrapping_mul(0x9E37_79B9);
        let near_end = t < 0.035 || t > 0.965;

        for oy in -reach..=reach {
            let ty = Self::clamp_y(base_y + oy);
            for ox in -reach..=reach {
                let tx = Self::wrap_x(base_x + ox);
                let ddx = (tx as f32 + 0.5) - cx;
                let ddy = (ty as f32 + 0.5) - cy;
                let d = (ddx * ddx + ddy * ddy).sqrt();
                if d > r + 0.45 {
                    continue;
                }
                let idx = ty * GRID_W + tx;
                // Never paint over water, rivers, or reserved building tiles.
                if self.biome[idx].is_water()
                    || self.river[idx]
                    || self.building_id[idx] != 0
                {
                    continue;
                }
                // Primitive paths break up on cliffs instead of cutting a
                // straight scar across them. Endpoint tiles are allowed so the
                // path still reaches a hilltop settlement.
                if !near_end && self.local_steepness(idx) > surface.max_slope() {
                    continue;
                }

                let edge = ((d - core) / (r - core + 0.001)).clamp(0.0, 1.0);
                // Ragged fringe: the further out, the more likely a tile is
                // skipped, so edges are dashed rather than a hard rim.
                if edge > 0.0 {
                    let keep = 1.0 - edge * 0.40;
                    if hash3(tx as i32, ty as i32, surface as i32, seed) > keep {
                        continue;
                    }
                }

                let gain = (surface.strength() as f32 * (1.0 - 0.45 * edge)).round() as u8;
                if self.road[idx] < gain {
                    self.road[idx] = gain;
                }
                if self.road_surface[idx] < surface as u8 {
                    self.road_surface[idx] = surface as u8;
                }
                self.mark_chunk_dirty_at(tx as f32 + 0.5, ty as f32 + 0.5);
            }
        }
    }

    /// True when a tile can carry a door connector: dry, river-free and not
    /// reserved by a building.
    pub fn access_tile_open(&self, x: i32, y: i32) -> bool {
        if y < 1 || y >= GRID_H as i32 - 1 {
            return false;
        }
        let idx = y as usize * GRID_W + Self::wrap_x(x);
        !self.biome[idx].is_water() && !self.river[idx] && self.building_id[idx] == 0
    }

    /// True when a real road tile (`road >= ROAD_TILE_MIN`) lies within
    /// `radius` tiles of `(x, y)`, including the tile itself.
    pub fn road_near(&self, x: i32, y: i32, radius: i32) -> bool {
        let r = radius.max(0);
        for dy in -r..=r {
            let ty = y + dy;
            if ty < 0 || ty >= GRID_H as i32 {
                continue;
            }
            let row = ty as usize * GRID_W;
            let span = r - dy.abs();
            for dx in -span..=span {
                let tx = Self::wrap_x(x + dx);
                if self.road[row + tx] >= ROAD_TILE_MIN {
                    return true;
                }
            }
        }
        false
    }

    /// Carve a short, deterministic road from a door to the nearest street or
    /// village centre.
    ///
    /// Only two one-bend (axis-aligned) routes are considered: x first, then
    /// y, and the mirrored order. The first route whose every tile is open
    /// wins, so the connector is cheap, repeatable and never crosses water,
    /// a river or another building's footprint. The route is bounded by
    /// [`ACCESS_ROAD_MAX_TILES`]; longer links are left for a later pass.
    ///
    /// `busy` links are widened by one deterministic lane because several
    /// doors feed the same street. Widening still skips water and occupied
    /// tiles.
    pub fn paint_access_road(
        &mut self,
        from: (i32, i32),
        to: (i32, i32),
        surface: RoadSurface,
        busy: bool,
    ) -> AccessRoadReport {
        let mut report = AccessRoadReport::default();
        let dx = Self::wrapped_dx_i32(from.0, to.0);
        let dy = to.1 - from.1;
        if dx.abs() + dy.abs() > ACCESS_ROAD_MAX_TILES {
            return report;
        }
        let Some(path) = self
            .access_path(from, dx, dy, true)
            .or_else(|| self.access_path(from, dx, dy, false))
        else {
            return report;
        };

        // A busy street widens across its dominant axis. Offsetting the brush
        // sideways keeps the visible road a coherent lane rather than a blob.
        let widen = if dx.abs() >= dy.abs() {
            (0.0, 0.55)
        } else {
            (0.55, 0.0)
        };

        for &(x, y) in &path {
            let idx = y.clamp(0, GRID_H as i32 - 1) as usize * GRID_W + Self::wrap_x(x);
            let before = self.road[idx];
            if self.stamp_access_tile(x, y, surface) && before < surface.strength() {
                report.tiles += 1;
            }
            // The brush adds the ragged shoulder that makes a path read as a
            // real road instead of a one-tile thread.
            self.stamp_road(x as f32 + 0.5, y as f32 + 0.5, surface, 0.5);
            if busy {
                self.stamp_road(
                    x as f32 + 0.5 + widen.0,
                    y as f32 + 0.5 + widen.1,
                    surface,
                    0.5,
                );
            }
        }
        report.reached = true;
        report
    }

    /// Build one deterministic axis-aligned route from `from` to the offset
    /// `(dx, dy)`. Returns `None` when any tile is wet, river or occupied.
    fn access_path(
        &self,
        from: (i32, i32),
        dx: i32,
        dy: i32,
        horizontal_first: bool,
    ) -> Option<Vec<(i32, i32)>> {
        let mut path = Vec::with_capacity((dx.abs() + dy.abs()) as usize + 1);
        path.push(from);
        let mut x = from.0;
        let mut y = from.1;
        let sx = dx.signum();
        let sy = dy.signum();
        if horizontal_first {
            for _ in 0..dx.abs() {
                x += sx;
                path.push((x, y));
            }
            for _ in 0..dy.abs() {
                y += sy;
                path.push((x, y));
            }
        } else {
            for _ in 0..dy.abs() {
                y += sy;
                path.push((x, y));
            }
            for _ in 0..dx.abs() {
                x += sx;
                path.push((x, y));
            }
        }
        if path.iter().all(|&(x, y)| self.access_tile_open(x, y)) {
            Some(path)
        } else {
            None
        }
    }

    /// Stamp one guaranteed connector tile. Unlike the decorative brush this
    /// writes the full surface strength, so the path can never have a gap.
    fn stamp_access_tile(&mut self, x: i32, y: i32, surface: RoadSurface) -> bool {
        if !self.access_tile_open(x, y) {
            return false;
        }
        let tx = Self::wrap_x(x);
        let ty = Self::clamp_y(y);
        let idx = ty * GRID_W + tx;
        if self.road[idx] < surface.strength() {
            self.road[idx] = surface.strength();
        }
        if self.road_surface[idx] < surface as u8 {
            self.road_surface[idx] = surface as u8;
        }
        self.mark_chunk_dirty_at(tx as f32 + 0.5, ty as f32 + 0.5);
        true
    }

    /// Shortest signed x offset between two world tiles, respecting the
    /// wrapped world seam.
    fn wrapped_dx_i32(from: i32, to: i32) -> i32 {
        let mut d = (to - from).rem_euclid(GRID_W as i32);
        if d > GRID_W as i32 / 2 {
            d -= GRID_W as i32;
        }
        d
    }

    /// Paint an era-appropriate road between two world points.
    ///
    /// The path is a winding walk rather than a straight Bresenham line: a
    /// deterministic multi-frequency wave gives it organic meanders, a gentle
    /// valley bias keeps it on flatter ground, and a radial brush stamps a
    /// tile-filling surface whose width follows the road class. Water, rivers,
    /// building tiles and (for primitive roads) cliffs are skipped, so paths
    /// naturally break at the coast instead of crossing an ocean.
    ///
    /// This is the no-crossing entry point. Infrastructure uses
    /// [`Self::paint_road_with_crossings`] so a road may continue over an
    /// explicit, era-appropriate bridge or ford.
    pub fn paint_road(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, surface: RoadSurface) {
        self.paint_road_with_crossings(
            x0,
            y0,
            x1,
            y1,
            surface,
            CrossingPolicy::disabled(),
        );
    }

    /// Paint a road and, where the policy allows, build explicit crossings over
    /// rivers, lakes and straits.
    ///
    /// The road path is sampled first and water runs are classified as a whole,
    /// so a span is only accepted when both banks exist, the gap fits the
    /// era's bridge technology, and the tribe can pay for the crossing. A
    /// rejected run stops the road at the near bank; no ordinary road wear is
    /// ever written onto a water tile.
    pub fn paint_road_with_crossings(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        surface: RoadSurface,
        policy: CrossingPolicy,
    ) -> RoadPaintReport {
        let mut report = RoadPaintReport::default();
        let mut dx = (x1 - x0).rem_euclid(GRID_W as f32);
        if dx > GRID_W as f32 * 0.5 {
            dx -= GRID_W as f32;
        }
        let dy = y1 - y0;
        let len = (dx * dx + dy * dy).sqrt();
        if len < 0.001 {
            // A degenerate road does not cross anything.
            self.stamp_road(x0, y0, surface, 0.5);
            return report;
        }
        let steps = ((len * 1.5).ceil() as i32).clamp(2, 8192);
        let inv = 1.0 / len;
        let px = -dy * inv;
        let py = dx * inv;
        let seed = (x0 as i64 as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (y0 as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (x1 as i64 as u64).rotate_left(17)
            ^ (y1 as i64 as u64).rotate_left(29)
            | 1;
        let phase = hash3(0, 0, 0, seed) * TAU;
        let freq = 1.8 + hash3(1, 0, 0, seed) * 2.2;
        let amp = surface.wander_tiles();
        let y_max = (GRID_H - 2) as f32;

        // Sample the complete path exactly once. Reusing these points for
        // classification, deck marking and the road brush keeps the crossing
        // geometry identical to the visible path.
        let mut pts: Vec<(f32, f32)> = Vec::with_capacity(steps as usize + 1);
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let env = (PI * t).sin();
            let wobble = (t * TAU * freq + phase).sin() * 0.62
                + (t * TAU * freq * 2.17 + phase * 1.7).sin() * 0.38;
            let bx = x0 + dx * t;
            let by = (y0 + dy * t).clamp(1.0, y_max);

            // Nudge toward the lower side of the corridor (valleys and gentle
            // ground) instead of climbing a hillside for no reason.
            let e_l = self.elevation_near(bx + px * 2.0, by + py * 2.0);
            let e_r = self.elevation_near(bx - px * 2.0, by - py * 2.0);
            let bias = ((e_r - e_l) * 22.0).clamp(-1.4, 1.4);

            let off = (wobble * amp + bias) * env;
            let x = bx + px * off;
            let y = (by + py * off).clamp(1.0, y_max);
            pts.push((x, y));
        }

        let wet: Vec<bool> = pts
            .iter()
            .map(|&(x, y)| self.road_water_at_idx(self.idx_at(x, y)))
            .collect();
        let width = surface.width_tiles();
        let era_bridge = CrossingKind::bridge_for_era(policy.era);

        // Last path sample that may still be stamped with ordinary road.
        let mut last_land = steps as usize;
        let mut i = 0usize;
        while i <= steps as usize {
            if !wet[i] {
                i += 1;
                continue;
            }
            let start = i;
            while i <= steps as usize && wet[i] {
                i += 1;
            }
            let end = i - 1;
            // A road needs a bank on both sides. A path that begins or ends
            // in the water cannot use a crossing to justify a stub.
            if start == 0 || end >= steps as usize {
                last_land = start.saturating_sub(1);
                break;
            }
            let (sx, sy) = pts[start - 1];
            let (ex, ey) = pts[end + 1];
            let span_tiles = Self::wrapped_point_distance(sx, sy, ex, ey);

            let mut all_shallow = true;
            for &(x, y) in &pts[start..=end] {
                let idx = self.idx_at(x, y);
                if !self.river[idx] && self.biome[idx] != Biome::ShallowWater {
                    all_shallow = false;
                    break;
                }
            }
            let fordable = policy.allow_fords
                && all_shallow
                && span_tiles <= CrossingKind::Ford.max_span_tiles()
                && matches!(surface, RoadSurface::Trail | RoadSurface::Dirt);
            let kind = if fordable { CrossingKind::Ford } else { era_bridge };

            if !policy.enabled || span_tiles > kind.max_span_tiles() {
                last_land = start - 1;
                break;
            }

            let tiles = self.crossing_tiles_for(&pts, start, end, width);
            if tiles.is_empty() {
                last_land = start - 1;
                break;
            }
            let cost = tiles.len() as f32 * kind.cost_per_tile();
            if cost > (policy.budget - report.spent).max(0.0) + 1e-4 {
                // Not affordable: the road stops at the near bank and can be
                // retried once the settlement has materials.
                last_land = start - 1;
                break;
            }
            if self.bridges.len() >= MAX_BRIDGE_SPANS
                && !self.has_bridge_span(sx, sy, ex, ey)
            {
                last_land = start - 1;
                break;
            }

            self.mark_crossing_tiles(&tiles, kind);
            self.record_bridge_span(sx, sy, ex, ey, kind, surface);
            report.crossing_tiles += tiles.len() as u32;
            report.spent += cost;
            if kind.is_ford() {
                report.fords += 1;
            } else {
                report.bridges += 1;
            }
        }

        for (i, &(x, y)) in pts.iter().enumerate() {
            if i > last_land {
                break;
            }
            if !wet[i] {
                let t = i as f32 / steps as f32;
                self.stamp_road(x, y, surface, t);
            }
        }
        report
    }

    /// Upgrade existing settlement roads one class toward `target`.
    ///
    /// Only tiles that are already roads (`road >= ROAD_TILE_MIN`) are
    /// touched: this pass paves the village, it never cuts new streets. Water,
    /// rivers and building footprints are skipped, so a house is never paved
    /// over. At most `max_upgrades` tiles are rewritten per call, scanned in
    /// fixed row-major order, which keeps the work per tick bounded and makes
    /// repeated ticks idempotent once the disc has reached `target`.
    ///
    /// The pass is a pure function of (tile state, target): it uses no RNG and
    /// is limited to a disc around the calling settlement, so it is
    /// deterministic across save/load and never paves another tribe's roads
    /// outside this settlement's own ground.
    pub fn upgrade_settlement_road_surfaces(
        &mut self,
        cx: f32,
        cy: f32,
        radius: f32,
        target: RoadSurface,
        max_upgrades: usize,
    ) -> u32 {
        if matches!(target, RoadSurface::Trail) || max_upgrades == 0 || radius <= 0.0 {
            return 0;
        }
        let r = radius.ceil().clamp(0.0, 96.0) as i32;
        let cxi = cx.floor() as i32;
        let cyi = cy.floor() as i32;
        let mut upgraded = 0u32;
        for dy in -r..=r {
            let ty = cyi + dy;
            if ty < 1 || ty >= GRID_H as i32 - 1 {
                continue;
            }
            let row = ty as usize * GRID_W;
            for dx in -r..=r {
                if dx * dx + dy * dy > r * r {
                    continue;
                }
                let tx = Self::wrap_x(cxi + dx);
                let idx = row + tx;
                if self.road[idx] < ROAD_TILE_MIN
                    || self.building_id[idx] != 0
                    || self.biome[idx].is_water()
                    || self.river[idx]
                {
                    continue;
                }
                let current = RoadSurface::from_u8(self.road_surface[idx]);
                let next = current.upgraded_toward(target);
                if next == current {
                    continue;
                }
                self.road_surface[idx] = next as u8;
                // Keep the wear byte consistent with the new class so the
                // pavement keeps its strength and stays above the visible-road
                // threshold after a trail is upgraded to stone.
                if self.road[idx] < next.strength() {
                    self.road[idx] = next.strength();
                }
                self.mark_chunk_dirty_at(tx as f32 + 0.5, ty as f32 + 0.5);
                upgraded += 1;
                if upgraded as usize >= max_upgrades {
                    return upgraded;
                }
            }
        }
        upgraded
    }

    /// Ground a planned street may be laid on: dry land, not a river, not a
    /// mountain or snow peak, not reserved by a building, and not steeper than
    /// the pavement class can follow. Settlement streets use this so a lane
    /// never climbs a cliff or cuts a house in half even when terrain noise
    /// pushes the planned line sideways.
    pub fn street_ground_ok_at(&self, x: f32, y: f32, max_slope: f32) -> bool {
        self.street_ground_ok_terrain_at(x, y, max_slope)
            && self.building_id[self.idx_at(x, y)] == 0
    }

    /// The same terrain test as [`Self::street_ground_ok_at`] but ignoring
    /// building reservations. Derived layout layers (settlement districts) use
    /// this so the avenue axis and zone bands do not shift as houses fill the
    /// street lots over the life of a village.
    pub fn street_ground_ok_terrain_at(&self, x: f32, y: f32, max_slope: f32) -> bool {
        if y < 6.0 || y > (GRID_H as f32 - 7.0) {
            return false;
        }
        let idx = self.idx_at(x, y);
        let biome = self.biome[idx];
        if biome.is_water() || self.river[idx] {
            return false;
        }
        if matches!(biome, Biome::Mountain | Biome::SnowPeak) {
            return false;
        }
        self.local_steepness(idx) <= max_slope
    }

    /// Stamp one settlement street brush at a world point.
    ///
    /// The brush is deliberately simpler than [`Self::stamp_road`]: the
    /// organic wander already lives in the planned polyline, so this only
    /// needs to fill a disc, break up its fringe and refuse bad ground.
    fn stamp_street_brush(
        &mut self,
        cx: f32,
        cy: f32,
        surface: RoadSurface,
        radius: f32,
        seed: u64,
    ) {
        let reach = (radius + 0.45).ceil() as i32;
        let core = (radius - 0.55).max(0.0);
        let base_x = cx.floor() as i32;
        let base_y = cy.floor() as i32;
        for oy in -reach..=reach {
            let ty = Self::clamp_y(base_y + oy);
            for ox in -reach..=reach {
                let tx = Self::wrap_x(base_x + ox);
                let ddx = (tx as f32 + 0.5) - cx;
                let ddy = (ty as f32 + 0.5) - cy;
                let d = (ddx * ddx + ddy * ddy).sqrt();
                if d > radius + 0.45 {
                    continue;
                }
                let idx = ty * GRID_W + tx;
                if !self.street_ground_ok_at(tx as f32 + 0.5, ty as f32 + 0.5, surface.max_slope()) {
                    continue;
                }
                let edge = ((d - core) / (radius - core + 0.001)).clamp(0.0, 1.0);
                if edge > 0.0 && hash3(tx as i32, ty as i32, 41, seed) > 1.0 - edge * 0.32 {
                    continue;
                }
                let gain = (surface.strength() as f32 * (1.0 - 0.30 * edge)).round() as u8;
                if self.road[idx] < gain {
                    self.road[idx] = gain;
                }
                if self.road_surface[idx] < surface as u8 {
                    self.road_surface[idx] = surface as u8;
                }
                self.mark_chunk_dirty_at(tx as f32 + 0.5, ty as f32 + 0.5);
            }
        }
    }

    /// Paint an explicitly planned street polyline at a fixed full width.
    ///
    /// Settlement plans ([`crate::sim::streets`]) own the geometry: an avenue,
    /// cross streets, outer lanes and a central plaza. This brush only fills
    /// the line, so it is safe to call repeatedly (repainting after a load or
    /// after an era upgrade is idempotent) and it never lowers an existing
    /// pavement class. Water, rivers, mountains, cliffs and reserved building
    /// footprints are skipped tile by tile.
    pub fn paint_street_path(
        &mut self,
        pts: &[(f32, f32)],
        surface: RoadSurface,
        width_tiles: f32,
    ) {
        if pts.len() < 2 {
            return;
        }
        let width = width_tiles.max(1.0);
        let radius = width * 0.5;
        let seed = 0x51A7_9E37_u64
            ^ (surface as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (pts.len() as u64).rotate_left(13);
        for pair in pts.windows(2) {
            let (x0, y0) = pair[0];
            let (x1, y1) = pair[1];
            let mut dx = (x1 - x0).rem_euclid(GRID_W as f32);
            if dx > GRID_W as f32 * 0.5 {
                dx -= GRID_W as f32;
            }
            let dy = y1 - y0;
            let len = (dx * dx + dy * dy).sqrt();
            let steps = ((len * 1.1).ceil() as i32).clamp(1, 512);
            for i in 0..=steps {
                let t = i as f32 / steps as f32;
                self.stamp_street_brush(x0 + dx * t, y0 + dy * t, surface, radius, seed);
            }
        }
    }

    /// Open a settlement plaza: a ragged paved disc that reads as a central
    /// square. Buildings keep their tiles, so a plaza grows around the hearth
    /// rather than erasing it.
    pub fn paint_street_plaza(
        &mut self,
        cx: f32,
        cy: f32,
        radius: f32,
        surface: RoadSurface,
    ) {
        let r = radius.clamp(1.0, 8.0);
        let seed = 0x0F0F_F0F0_u64 ^ (surface as u64).wrapping_mul(0x9E37_79B9);
        let reach = (r + 1.0).ceil() as i32;
        let base_x = cx.floor() as i32;
        let base_y = cy.floor() as i32;
        for oy in -reach..=reach {
            let ty = Self::clamp_y(base_y + oy);
            for ox in -reach..=reach {
                let tx = Self::wrap_x(base_x + ox);
                let ddx = (tx as f32 + 0.5) - cx;
                let ddy = (ty as f32 + 0.5) - cy;
                let d = (ddx * ddx + ddy * ddy).sqrt();
                if d > r {
                    continue;
                }
                // The rim is scalloped, not a perfect circle.
                let rim = 1.0 - (hash3(tx as i32, ty as i32, 53, seed) - 0.5) * 0.22;
                if d > r * rim {
                    continue;
                }
                let idx = ty * GRID_W + tx;
                if !self.street_ground_ok_at(
                    tx as f32 + 0.5,
                    ty as f32 + 0.5,
                    surface.max_slope(),
                ) {
                    continue;
                }
                let gain = surface.strength();
                if self.road[idx] < gain {
                    self.road[idx] = gain;
                }
                if self.road_surface[idx] < surface as u8 {
                    self.road_surface[idx] = surface as u8;
                }
                self.mark_chunk_dirty_at(tx as f32 + 0.5, ty as f32 + 0.5);
            }
        }
    }

    #[inline]
    fn road_water_at_idx(&self, idx: usize) -> bool {
        self.biome[idx].is_water() || self.river[idx]
    }

    /// True when the same bank-to-bank span is already recorded (repainting a
    /// road must upgrade the existing crossing rather than stack a second one).
    fn has_bridge_span(&self, ax: f32, ay: f32, bx: f32, by: f32) -> bool {
        self.bridges.iter().any(|s| {
            let fwd = Self::wrapped_point_distance(s.ax, s.ay, ax, ay)
                + Self::wrapped_point_distance(s.bx, s.by, bx, by);
            let rev = Self::wrapped_point_distance(s.ax, s.ay, bx, by)
                + Self::wrapped_point_distance(s.bx, s.by, ax, ay);
            fwd.min(rev) < 2.0
        })
    }

    fn record_bridge_span(
        &mut self,
        ax: f32,
        ay: f32,
        bx: f32,
        by: f32,
        kind: CrossingKind,
        surface: RoadSurface,
    ) {
        if let Some(span) = self.bridges.iter_mut().find(|s| {
            let fwd = Self::wrapped_point_distance(s.ax, s.ay, ax, ay)
                + Self::wrapped_point_distance(s.bx, s.by, bx, by);
            let rev = Self::wrapped_point_distance(s.ax, s.ay, bx, by)
                + Self::wrapped_point_distance(s.bx, s.by, ax, ay);
            fwd.min(rev) < 2.0
        }) {
            // A later, better road repaints the same crossing; upgrade the
            // structure instead of stacking a second deck on top.
            if kind > span.kind {
                span.kind = kind;
                span.surface = surface as u8;
            }
            return;
        }
        self.bridges.push(BridgeSpan {
            ax,
            ay,
            bx,
            by,
            kind,
            surface: surface as u8,
        });
    }

    /// Collect the unique water tiles covered by a crossing's brush. Kept
    /// separate from mutation so the material cost is exact before any tile
    /// is committed.
    fn crossing_tiles_for(
        &self,
        pts: &[(f32, f32)],
        start: usize,
        end: usize,
        width: f32,
    ) -> Vec<usize> {
        let r = (width * 0.5).max(0.6);
        let reach = (r + 0.45).ceil() as i32;
        let mut tiles = Vec::new();
        for &(x, y) in &pts[start..=end] {
            let base_x = x.floor() as i32;
            let base_y = y.floor() as i32;
            for oy in -reach..=reach {
                let ty = Self::clamp_y(base_y + oy);
                for ox in -reach..=reach {
                    let tx = Self::wrap_x(base_x + ox);
                    let ddx = (tx as f32 + 0.5) - x;
                    let ddy = (ty as f32 + 0.5) - y;
                    if (ddx * ddx + ddy * ddy).sqrt() > r + 0.45 {
                        continue;
                    }
                    let idx = ty * GRID_W + tx;
                    if self.road_water_at_idx(idx) {
                        tiles.push(idx);
                    }
                }
            }
        }
        tiles.sort_unstable();
        tiles.dedup();
        tiles
    }

    fn mark_crossing_tiles(&mut self, tiles: &[usize], kind: CrossingKind) {
        for &idx in tiles {
            // Crossings are explicit structures, never ordinary road wear.
            self.road[idx] = 0;
            self.crossing[idx] = kind as u8;
            let x = (idx % GRID_W) as f32 + 0.5;
            let y = (idx / GRID_W) as f32 + 0.5;
            self.mark_chunk_dirty_at(x, y);
        }
    }

    #[inline]
    fn wrapped_point_distance(ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
        let mut dx = (bx - ax).rem_euclid(GRID_W as f32);
        if dx > GRID_W as f32 * 0.5 {
            dx -= GRID_W as f32;
        }
        (dx * dx + (by - ay) * (by - ay)).sqrt()
    }

    /// Explicit crossing structure on the tile under `(x, y)`, if any.
    pub fn crossing_at(&self, x: f32, y: f32) -> CrossingKind {
        CrossingKind::from_u8(self.crossing[self.idx_at(x, y)])
    }

    /// Paint utility coverage on a building tile and its immediate neighbours.
    pub fn paint_service(
        &mut self,
        x: f32,
        y: f32,
        water: u8,
        sewer: u8,
        power: u8,
        telecom: u8,
    ) {
        for (ox, oy) in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)] {
            let tx = Self::wrap_x(x.round() as i32 + ox);
            let ty = Self::clamp_y(y.round() as i32 + oy);
            let idx = ty * GRID_W + tx;
            self.water_service[idx] = self.water_service[idx].max(water);
            self.sewer_service[idx] = self.sewer_service[idx].max(sewer);
            self.power_service[idx] = self.power_service[idx].max(power);
            self.telecom_service[idx] = self.telecom_service[idx].max(telecom);
        }
        self.mark_chunk_dirty_at(x, y);
    }

    pub fn service_at(&self, x: f32, y: f32) -> [u8; 4] {
        let idx = self.idx_at(x, y);
        [
            self.water_service[idx],
            self.sewer_service[idx],
            self.power_service[idx],
            self.telecom_service[idx],
        ]
    }

    /// Number of same-class road tiles on the straight cross-section at
    /// `(x, y)`, up to [`road_art::MAX_CROSS_SCAN`] to each side.
    ///
    /// Only the same pavement class counts, so a dirt lane joining a cobbled
    /// avenue does not widen the avenue's cross-section. The scan is hard
    /// bounded: a plaza or a very wide road cannot turn this into an O(width)
    /// render.
    fn road_span_across(
        &self,
        x: usize,
        y: usize,
        vertical: bool,
        surface: RoadSurface,
    ) -> (usize, usize) {
        let mut lo = 0usize;
        while lo < road_art::MAX_CROSS_SCAN {
            let d = lo as i32 + 1;
            let (nx, ny) = if vertical {
                (Self::wrap_x(x as i32 - d), y)
            } else {
                (x, Self::clamp_y(y as i32 - d))
            };
            let idx = ny * GRID_W + nx;
            if self.road[idx] >= ROAD_TILE_MIN
                && RoadSurface::from_u8(self.road_surface[idx]) == surface
            {
                lo += 1;
            } else {
                break;
            }
        }
        let mut hi = 0usize;
        while hi < road_art::MAX_CROSS_SCAN {
            let d = hi as i32 + 1;
            let (nx, ny) = if vertical {
                (Self::wrap_x(x as i32 + d), y)
            } else {
                (x, Self::clamp_y(y as i32 + d))
            };
            let idx = ny * GRID_W + nx;
            if self.road[idx] >= ROAD_TILE_MIN
                && RoadSurface::from_u8(self.road_surface[idx]) == surface
            {
                hi += 1;
            } else {
                break;
            }
        }
        (lo, hi)
    }

    /// Cross-section of the street through a road tile, or `None` on a turn,
    /// cap or isolated dab where there is no through traffic.
    fn street_cross_at(
        &self,
        x: usize,
        y: usize,
        art: crate::sim::terrain_autotile::RoadTile,
        surface: RoadSurface,
    ) -> Option<StreetCross> {
        use crate::sim::terrain_autotile::{SIDE_E, SIDE_N, SIDE_S, SIDE_W};
        let up = art.connects(SIDE_N);
        let down = art.connects(SIDE_S);
        let left = art.connects(SIDE_W);
        let right = art.connects(SIDE_E);
        let v_through = up && down;
        let h_through = left && right;
        if !v_through && !h_through {
            return None;
        }
        let vspan = if v_through {
            Some(self.road_span_across(x, y, true, surface))
        } else {
            None
        };
        let hspan = if h_through {
            Some(self.road_span_across(x, y, false, surface))
        } else {
            None
        };
        let (vertical, (lo, hi)) = match (vspan, hspan) {
            (Some(v), Some(h)) => {
                if v.0 + v.1 >= h.0 + h.1 {
                    (true, v)
                } else {
                    (false, h)
                }
            }
            (Some(v), None) => (true, v),
            (None, Some(h)) => (false, h),
            (None, None) => return None,
        };
        let width = (lo + hi + 1) as f32;
        let first = if vertical {
            x as f32 - lo as f32
        } else {
            y as f32 - lo as f32
        };
        Some(StreetCross {
            first,
            width,
            vertical,
            // The current tile is the low/high edge when the scan stops
            // immediately, i.e. no same-class road lies farther out.
            edge_lo: lo == 0,
            edge_hi: hi == 0,
        })
    }

    /// Count paved tiles among eight compass probes at `radius`. Used to tell
    /// an open central square from a wide straight avenue without storing a
    /// plaza flag: 16 bounded lookups per paved tile.
    fn road_ring_coverage(&self, x: usize, y: usize, radius: i32) -> u8 {
        const RING: [(i32, i32); 8] = [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ];
        let mut paved = 0u8;
        for (dx, dy) in RING {
            let nx = Self::wrap_x(x as i32 + dx * radius);
            let ny = Self::clamp_y(y as i32 + dy * radius);
            if self.road[ny * GRID_W + nx] >= ROAD_TILE_MIN {
                paved += 1;
            }
        }
        paved
    }

    /// One sub-pixel of road surface. `terrain` is the already-shaded biome
    /// colour underneath, so the road is composited into the terrain instead
    /// of replacing it with a flat brown stripe.
    ///
    /// The result is a deterministic function of the tile, sub-pixel, road
    /// class and street cross-section: no RNG state is touched, so re-rendering
    /// the texture is stable. Stone/slab/asphalt patterns are evaluated in
    /// world texel space, which keeps seams continuous across tiles instead of
    /// drawing one little square per tile.
    fn road_pixel(
        &self,
        idx: usize,
        x: usize,
        y: usize,
        sx: usize,
        sy: usize,
        terrain: [u8; 3],
        art: crate::sim::terrain_autotile::RoadTile,
        cross: Option<StreetCross>,
        place: RoadPlacement,
    ) -> [u8; 3] {
        let val = self.road[idx];
        let surface = RoadSurface::from_u8(self.road_surface[idx]);
        let firm = ((val.saturating_sub(ROAD_TILE_MIN)) as f32 / 200.0).clamp(0.0, 1.0);
        let seed = 0x51A7_9E37 ^ (surface as u64).wrapping_mul(0xBF58_476D);
        let tex_x = (x * 2 + sx) as i32;
        let tex_y = (y * 2 + sy) as i32;

        // Two independent deterministic hashes: one for material speckle, one
        // for grass fringe / pebbles.
        let h = hash3(tex_x, tex_y, surface as i32, seed);
        let h2 = hash3(x as i32, y as i32, surface as i32 * 3 + 1, seed ^ 0xA53);

        // Derived road autotile, sampled once per tile by the caller so the
        // four sub-pixels share one lookup. Crossings count as road arms, so
        // the last land tile on each bank opens toward its bridge/ford instead
        // of closing into a dead end. The 15-mask lookup also supplies the
        // corner pieces that round turns, T-junctions and crossroads.
        let up = art.connects(crate::sim::terrain_autotile::SIDE_N);
        let down = art.connects(crate::sim::terrain_autotile::SIDE_S);
        let left = art.connects(crate::sim::terrain_autotile::SIDE_W);
        let right = art.connects(crate::sim::terrain_autotile::SIDE_E);
        let interior = up && down && left && right;
        let vert = up || down;
        let horiz = left || right;
        // One sub-pixel corner of the tile. NE/SE/SW/NW match the screen
        // sub-pixel order (sx east, sy south).
        let corner = match (sx, sy) {
            (1, 0) => crate::sim::terrain_autotile::CORNER_NE,
            (1, 1) => crate::sim::terrain_autotile::CORNER_SE,
            (0, 1) => crate::sim::terrain_autotile::CORNER_SW,
            _ => crate::sim::terrain_autotile::CORNER_NW,
        };
        let corner_fill = art.has_corner(corner);
        let corner_round = art.has_outer(corner);

        let pal = road_art::palette(surface);
        let edge_role = road_edge_role(surface, cross, up, down, left, right, sx, sy);
        let mut rgb = pal.body;
        let mut mix = match surface {
            RoadSurface::Trail => 0.68 + 0.18 * h,
            RoadSurface::Dirt => 0.84 + 0.10 * h,
            RoadSurface::Cart => 0.88 + 0.08 * h,
            RoadSurface::Paved => 0.94 + 0.05 * h,
            RoadSurface::Asphalt => 0.95 + 0.04 * h,
            RoadSurface::Railway => 0.90 + 0.05 * h,
        };
        // Firmer, older roads cover more of the underlying terrain.
        mix = (mix * (0.78 + 0.22 * firm)).clamp(0.0, 1.0);

        // Corner pieces. A connection corner (two arms meeting at a missing
        // diagonal) fills the elbow with material; an outside corner rounds
        // the tile into the verge. Together they remove the rectangular
        // "plus sign" silhouette at every turn, T-junction and crossroads.
        if corner_fill {
            mix = (mix + 0.14 + 0.10 * firm).min(1.0);
        }
        if corner_round {
            mix *= 0.56 + 0.14 * h;
        }

        // Ragged edge: blend harder into the terrain and let grass tufts
        // survive at the verge so the path does not end on a ruler line. A
        // kerb texel keeps most of its opacity so the stone edge still reads.
        if !interior {
            mix *= 0.94 - 0.10 * h;
            if h2 < 0.20 {
                mix *= if edge_role == EdgeTexel::Kerb {
                    0.82
                } else {
                    0.62
                };
            }
        }
        if edge_role == EdgeTexel::Kerb {
            mix = mix.max(0.80);
        }

        // Lateral position inside the real street. Ruts and worn bands follow
        // the pavement's actual width instead of one fixed tile column.
        let lane_t = cross.map(|c| c.t(if c.vertical { x } else { y }, sx, sy));
        let centre = lane_t.map(|t| (1.0 - (2.0 * t - 1.0).abs()).clamp(0.0, 1.0));

        match surface {
            RoadSurface::Trail => {
                // Bare soil with grass still poking through, plus grit.
                if h < 0.08 {
                    rgb = terrain;
                    mix *= 0.60;
                } else if h < 0.20 {
                    rgb = pal.shadow;
                } else if h > 0.93 {
                    rgb = pal.lit;
                }
                if !interior && h2 > 0.80 {
                    // Grass fringe blends one sub-pixel into the biome green.
                    let g = terrain[1].saturating_add(14);
                    rgb = [
                        lerp_u8(rgb[0], terrain[0], 0.50),
                        lerp_u8(rgb[1], g, 0.50),
                        lerp_u8(rgb[2], terrain[2], 0.50),
                    ];
                    mix *= 0.82;
                }
                // Scattered pebbles / hoof grit.
                if h2 > 0.92 {
                    rgb = pal.lit;
                }
                // A worn, darker footfall line down the middle.
                if let Some(c) = centre {
                    if c > 0.55 {
                        rgb = road_art::blend(rgb, pal.shadow, (c - 0.55) * 0.55);
                    }
                } else if interior && ((vert && sx == 0) || (horiz && sy == 0)) {
                    rgb = pal.shadow;
                }
            }
            RoadSurface::Dirt => {
                if h > 0.94 {
                    rgb = pal.lit;
                } else if h < 0.07 {
                    rgb = pal.shadow;
                }
                if let (Some(t), Some(c), Some(span)) = (lane_t, centre, cross) {
                    // Compacted, lighter crown between two soft wheel ruts.
                    if c > 0.58 {
                        rgb = road_art::blend(rgb, pal.worn, (c - 0.58) * 0.28);
                    }
                    if span.width >= 2.4 {
                        let rut = (t - 0.30).abs() < 0.10 || (t - 0.70).abs() < 0.10;
                        if rut {
                            rgb = road_art::blend(rgb, pal.shadow, 0.38);
                        }
                    }
                } else if interior && ((vert && sx == 0) || (horiz && sy == 0)) {
                    rgb = road_art::blend(rgb, pal.shadow, 0.32);
                }
                if h2 > 0.95 {
                    rgb = pal.lit;
                }
            }
            RoadSurface::Cart => {
                if h > 0.94 {
                    rgb = pal.lit;
                } else if h < 0.06 {
                    rgb = pal.shadow;
                }
                if let (Some(t), Some(c), Some(span)) = (lane_t, centre, cross) {
                    // Two deep wheel ruts with a lighter crown between them.
                    if c > 0.55 {
                        rgb = road_art::blend(rgb, pal.worn, (c - 0.55) * 0.40);
                    }
                    if span.width >= 2.2 {
                        let rut = (t - 0.28).abs() < 0.11 || (t - 0.72).abs() < 0.11;
                        if rut {
                            rgb = road_art::blend(rgb, pal.shadow, 0.58);
                        } else if (t - 0.28).abs() < 0.20 || (t - 0.72).abs() < 0.20 {
                            rgb = road_art::blend(rgb, pal.shadow, 0.22);
                        }
                    }
                    if t < 0.07 || t > 0.93 {
                        rgb = road_art::blend(rgb, pal.shadow, 0.30);
                    }
                } else if vert && !horiz {
                    rgb = if sx == 0 { pal.shadow } else { pal.lit };
                } else if horiz && !vert {
                    rgb = if sy == 0 { pal.shadow } else { pal.lit };
                } else if interior {
                    rgb = if ((sx + sy) & 1) == 0 {
                        pal.lit
                    } else {
                        pal.shadow
                    };
                }
            }
            RoadSurface::Paved => {
                // Streets are irregular cobbles; the central square receives
                // warm dressed slabs with continuous seams. Junctions use a
                // cooler, harder sett so a crossroads reads as a joint.
                if place == RoadPlacement::Plaza {
                    let s = road_art::slab_texel(tex_x, tex_y);
                    rgb = if s.seam {
                        pal.mortar
                    } else {
                        stone_face(pal.plaza, pal.kerb, pal.shadow, s.tone, s.bevel)
                    };
                } else {
                    let s = road_art::cobble_texel(tex_x, tex_y);
                    let body = if place == RoadPlacement::Junction {
                        pal.junction
                    } else {
                        pal.body
                    };
                    rgb = if !s.stone {
                        pal.mortar
                    } else {
                        stone_face(body, pal.lit, pal.shadow, s.tone, s.bevel)
                    };
                }
                if let Some(c) = centre {
                    if place == RoadPlacement::Street && c > 0.52 {
                        rgb = road_art::blend(rgb, pal.worn, (c - 0.52) * 0.50);
                    } else if place == RoadPlacement::Plaza && c > 0.62 {
                        rgb = road_art::blend(rgb, pal.worn, (c - 0.62) * 0.25);
                    }
                }
                // A little stone dust catches the light in the mortar-adjacent
                // faces; sparse enough to stay pavement, not gravel.
                if h > 0.975 {
                    rgb = road_art::blend(rgb, pal.lit, 0.35);
                }
            }
            RoadSurface::Asphalt => {
                let base = match place {
                    RoadPlacement::Plaza => pal.plaza,
                    RoadPlacement::Junction => pal.junction,
                    RoadPlacement::Street => pal.body,
                };
                let a = road_art::asphalt_texel(tex_x, tex_y);
                rgb = road_art::blend(base, pal.lit, (a.patch - 0.5).max(0.0) * 0.12);
                rgb = road_art::blend(rgb, pal.shadow, (0.5 - a.patch).max(0.0) * 0.14);
                if a.speck > 0.94 {
                    rgb = road_art::blend(rgb, pal.lit, 0.55);
                } else if a.speck < 0.045 {
                    rgb = road_art::blend(rgb, pal.shadow, 0.50);
                }
                if place == RoadPlacement::Plaza {
                    // Concrete apron of the central square: big seams and a
                    // light bevel over the aggregate.
                    let s = road_art::slab_texel(tex_x, tex_y);
                    if s.seam {
                        rgb = pal.mortar;
                    } else if s.bevel > 0 {
                        rgb = road_art::blend(rgb, pal.kerb, 0.28);
                    } else if s.bevel < 0 {
                        rgb = road_art::blend(rgb, pal.shadow, 0.20);
                    }
                }
                if let (Some(t), Some(c), Some(span)) = (lane_t, centre, cross) {
                    if place == RoadPlacement::Street {
                        // Lighter worn centre and polished wheel bands.
                        if c > 0.55 {
                            rgb = road_art::blend(rgb, pal.worn, (c - 0.55) * 0.55);
                        }
                        let wheel =
                            (t - 0.27).abs() < 0.09 || (t - 0.73).abs() < 0.09;
                        if wheel {
                            rgb = road_art::blend(rgb, pal.worn, 0.30);
                        }
                        let along = if span.vertical { y } else { x };
                        if span.width >= 4.5
                            && along % 8 == 0
                            && (t - 0.5).abs() < 0.055
                            && interior
                        {
                            rgb = [214, 198, 128];
                        }
                    } else if place == RoadPlacement::Plaza && c > 0.64 {
                        rgb = road_art::blend(rgb, pal.worn, (c - 0.64) * 0.25);
                    }
                }
            }
            RoadSurface::Railway => {
                rgb = if h < 0.08 { pal.shadow } else { pal.body };
                if h > 0.90 {
                    rgb = [168, 150, 116]; // sleeper
                }
                // Steel rails run along the dominant direction.
                if vert && !horiz && sx == 0 {
                    rgb = [118, 124, 132];
                } else if horiz && !vert && sy == 0 {
                    rgb = [118, 124, 132];
                }
            }
        }

        // Kerb and gutter on stone/asphalt surfaces. The edge course follows
        // the real pavement width, so the light stone lip traces the ragged
        // street (and the plaza rim) rather than a tile-square boundary.
        match edge_role {
            EdgeTexel::Kerb => {
                rgb = pal.kerb;
                // South/east kerbs sit in half shade, matching the terrain lip.
                if (sy == 1 && !down) || (sx == 1 && !right) {
                    rgb = road_art::blend(rgb, pal.gutter, 0.18);
                }
            }
            EdgeTexel::Gutter => {
                rgb = road_art::blend(rgb, pal.gutter, 0.72);
            }
            EdgeTexel::None => {}
        }

        // A subtle 2.5D lip: the south verge falls into shadow while the
        // north verge catches light. This keeps roads reading as a raised
        // worn surface instead of a flat decal.
        if !interior {
            let south_edge = !down && (up || left || right);
            let north_edge = !up && (down || left || right);
            if south_edge && sy == 1 {
                let t = if edge_role == EdgeTexel::Kerb {
                    0.16
                } else {
                    0.30
                };
                rgb = [
                    lerp_u8(rgb[0], 0, t),
                    lerp_u8(rgb[1], 0, t),
                    lerp_u8(rgb[2], 0, t * 0.9),
                ];
            } else if north_edge && sy == 0 {
                let lift = if edge_role == EdgeTexel::Kerb { 6 } else { 10 };
                rgb = [
                    rgb[0].saturating_add(lift),
                    rgb[1].saturating_add(lift.saturating_sub(1)),
                    rgb[2].saturating_add(lift.saturating_sub(3)),
                ];
            }
        }

        [
            lerp_u8(terrain[0], rgb[0], mix),
            lerp_u8(terrain[1], rgb[1], mix),
            lerp_u8(terrain[2], rgb[2], mix),
        ]
    }

    pub fn render_rgba(
        &self,
        sun_day_angle: f64,
        day_night_strength: f32,
        overlay: MapOverlay,
    ) -> Vec<u8> {
        let mut out = vec![255_u8; TEX_W * TEX_H * 4];
        self.render_rgba_into(sun_day_angle, day_night_strength, overlay, &mut out);
        out
    }

    /// Render into a caller-owned buffer so per-frame callers can reuse one
    /// allocation instead of allocating (and zeroing) 13 MB every refresh.
    /// `out` must already hold at least `TEX_W * TEX_H * 4` bytes; shorter
    /// slices are ignored rather than reallocated.
    pub fn render_rgba_into(
        &self,
        sun_day_angle: f64,
        day_night_strength: f32,
        overlay: MapOverlay,
        out: &mut [u8],
    ) {
        let need = TEX_W * TEX_H * 4;
        if out.len() < need {
            return;
        }
        out[..need].fill(255);
        let sun_lon = sun_day_angle as f32;
        let dn_strength = day_night_strength.clamp(0.0, 1.0);

        out.par_chunks_mut(TEX_W * 4 * TEX_SCALE)
            .enumerate()
            .for_each(|(y, tile_rows)| {
                let row = y * GRID_W;
                let (row0, row1) = tile_rows.split_at_mut(TEX_W * 4);
                for x in 0..GRID_W {
                    let idx = row + x;
                    let b = self.biome[idx];
                    let is_river = self.river[idx];
                    let is_road = self.road[idx] >= ROAD_TILE_MIN;
                    let is_water = b.is_water() && !is_river;
                    let crossing = CrossingKind::from_u8(self.crossing[idx]);
                    let is_ford = crossing.is_ford();
                    let is_bridge_tile = crossing.is_bridge();

                    // Shore/coast autotile: connection, border and corner
                    // mapping derived from the eight neighbours. On water it
                    // marks the land-facing rim; on land it marks the damp
                    // water-facing lip. No state is stored. Only the biome
                    // overlay draws shore art, so other overlays skip it.
                    let shore = if overlay == MapOverlay::Biome {
                        crate::sim::terrain_autotile::coast_border(self, x, y)
                    } else {
                        crate::sim::terrain_autotile::BorderTile::NONE
                    };
                    use crate::sim::terrain_autotile::{SIDE_E, SIDE_N, SIDE_S, SIDE_W};
                    let left_land = shore.is_border(SIDE_W);
                    let right_land = shore.is_border(SIDE_E);
                    let top_land = shore.is_border(SIDE_N);
                    let bot_land = shore.is_border(SIDE_S);

                    let base_rgb = match overlay {
                        MapOverlay::Biome => {
                            // Coherent per-tile grain: a small residual hash on
                            // top of a smooth value-noise lattice. A full hash
                            // per tile made every 2x2 texel block a different
                            // flat colour, which read as a hard checkerboard at
                            // deep zoom. The smooth lattice keeps neighbouring
                            // blocks related instead of alternating.
                            let grain = (smooth_tile_noise(x, y, 3, 0x51A7) - 0.5) * 9.0
                                + (hash3(x as i32, y as i32, 31, 0x51A7) - 0.5) * 2.0;
                            if is_river {
                                if is_ford {
                                    // A ford reads as shallow, broken water: a
                                    // pale gravel bed instead of the deep blue
                                    // river channel.
                                    [96, (162.0 + grain * 0.4) as u8, 186]
                                } else {
                                    [42, (132.0 + grain * 0.4) as u8, 212]
                                }
                            } else {
                                let mut c = b.base_color();
                                if !b.is_water() {
                                    let cap = b.carrying_capacity().max(0.01);
                                    let lush = (self.biomass[idx] / cap).clamp(0.0, 1.0);
                                    if self.temp[idx] < -3.0 && b != Biome::SnowPeak {
                                        let frost =
                                            ((-self.temp[idx] - 3.0) / 14.0).clamp(0.0, 0.75);
                                        c[0] = lerp_u8(c[0], 228, frost);
                                        c[1] = lerp_u8(c[1], 236, frost);
                                        c[2] = lerp_u8(c[2], 244, frost);
                                    } else {
                                        // Keep the baked relief subtle. At
                                        // 1.45x the per-tile hillshade turned
                                        // smooth slopes into a checkerboard of
                                        // strong light/dark rectangles once a
                                        // tile covered dozens of screen pixels.
                                        // The 2.5D walls carry the real relief.
                                        let relief =
                                            1.0 + (self.hillshade[idx] - 1.0) * 0.32;
                                        let shade = (0.80 + 0.24 * lush) * relief;
                                        c[0] = (c[0] as f32 * shade + grain * 0.6).clamp(0.0, 255.0)
                                            as u8;
                                        c[1] = (c[1] as f32 * shade + grain * 0.85)
                                            .clamp(0.0, 255.0)
                                            as u8;
                                        c[2] = (c[2] as f32 * shade + grain * 0.5).clamp(0.0, 255.0)
                                            as u8;
                                    }
                                } else {
                                    let depth = (self.elevation[idx] / 0.44).clamp(0.42, 1.06);
                                    c[0] = (c[0] as f32 * depth + grain * 0.25).clamp(0.0, 255.0)
                                        as u8;
                                    c[1] = (c[1] as f32 * depth + grain * 0.35).clamp(0.0, 255.0)
                                        as u8;
                                    c[2] = (c[2] as f32 * depth + grain * 0.45).clamp(0.0, 255.0)
                                        as u8;
                                    if b == Biome::ShallowWater && !is_ford {
                                        // Shelf water shifts toward turquoise so
                                        // coasts separate from the deep blue.
                                        let shelf = ((self.elevation[idx] - 0.34) / 0.14)
                                            .clamp(0.0, 1.0);
                                        c[0] = lerp_u8(c[0], 78, shelf * 0.42);
                                        c[1] = lerp_u8(c[1], 188, shelf * 0.5);
                                        c[2] = lerp_u8(c[2], 196, shelf * 0.28);
                                    }
                                    if is_ford {
                                        // Shallow gravel bed instead of open
                                        // water, still clearly a crossing.
                                        c[0] = lerp_u8(c[0], 148, 0.52);
                                        c[1] = lerp_u8(c[1], 170, 0.42);
                                        c[2] = lerp_u8(c[2], 178, 0.28);
                                    } else if is_bridge_tile {
                                        // The world-space deck casts a subtle
                                        // shadow on the water beneath it.
                                        c[0] = (c[0] as f32 * 0.74) as u8;
                                        c[1] = (c[1] as f32 * 0.78) as u8;
                                        c[2] = (c[2] as f32 * 0.86) as u8;
                                    }
                                }

                                // Broad regional drift: two smooth noise scales
                                // plus climatology. Wet low ground pulls green,
                                // dry/high ground pulls warm and desaturated, so
                                // adjacent regions differ subtly instead of
                                // repeating one palette.
                                if !b.is_water() {
                                    let macro_a = smooth_tile_noise(x, y, 29, 0x5EED_11) - 0.5;
                                    let macro_b = smooth_tile_noise(x, y, 8, 0x5EED_22) - 0.5;
                                    let wet = (self.moisture[idx] - 0.5).clamp(-0.5, 0.5);
                                    let elev_t =
                                        ((self.elevation[idx] - 0.44) / 0.56).clamp(0.0, 1.0);
                                    let warm = macro_a * 17.0 + macro_b * 7.0 - wet * 9.0;
                                    let green = macro_a * 8.0 + wet * 15.0 - elev_t * 4.0;
                                    let grey = elev_t * elev_t * (8.0 + macro_b * 12.0);
                                    c[0] = (c[0] as f32 + warm + grey).clamp(0.0, 255.0) as u8;
                                    c[1] =
                                        (c[1] as f32 + green + grey * 0.92).clamp(0.0, 255.0) as u8;
                                    c[2] = (c[2] as f32
                                        + macro_b * 6.0
                                        + grey * 1.08
                                        - wet * 3.0)
                                        .clamp(0.0, 255.0) as u8;
                                    if b == Biome::Forest {
                                        c[0] = (c[0] as f32 * 0.9).clamp(0.0, 255.0) as u8;
                                        c[1] = (c[1] as f32 * 1.1).clamp(0.0, 255.0) as u8;
                                    } else if b == Biome::Grassland {
                                        c[1] = (c[1] as f32 * 1.06).clamp(0.0, 255.0) as u8;
                                    }
                                }
                                c
                            }
                        }
                        MapOverlay::Temperature => {
                            let t_norm = ((self.temp[idx] + 25.0) / 60.0).clamp(0.0, 1.0);
                            heat_color(t_norm)
                        }
                        MapOverlay::Biomass => {
                            if b.is_water() {
                                [16, 36, 68]
                            } else {
                                let bm = self.biomass[idx].clamp(0.0, 1.0);
                                [
                                    (35.0 + 30.0 * (1.0 - bm)) as u8,
                                    (45.0 + 195.0 * bm) as u8,
                                    (30.0 + 40.0 * bm) as u8,
                                ]
                            }
                        }
                    };

                    let light = if dn_strength > 0.01 {
                        let lon = (x as f32 / GRID_W as f32) * 2.0 * PI;
                        let solar = (lon - sun_lon).cos();
                        // Night keeps a readable ambient floor (0.55 instead
                        // of the old 0.42) so ground art, roads and shorelines
                        // stay legible after dark.
                        let raw_light = (solar * 0.52 + 0.74).clamp(0.55, 1.0);
                        1.0 - (1.0 - raw_light) * dn_strength
                    } else {
                        1.0
                    };

                    // Neighbouring land biomes for dithered borders. A hard
                    // palette step between adjacent biome tiles is the main
                    // reason the map reads as a checkerboard; blending a band
                    // of edge pixels toward the neighbour breaks that line.
                    let mut edge_mix: [Option<[u8; 3]>; 4] = [None; 4];
                    if overlay == MapOverlay::Biome && !is_water && !is_road && !is_river {
                        let pick = |nb: Biome| {
                            if !nb.is_water() && nb != b {
                                Some(nb.base_color())
                            } else {
                                None
                            }
                        };
                        if x > 0 {
                            edge_mix[0] = pick(self.biome[idx - 1]);
                        }
                        if x + 1 < GRID_W {
                            edge_mix[1] = pick(self.biome[idx + 1]);
                        }
                        if y > 0 {
                            edge_mix[2] = pick(self.biome[idx - GRID_W]);
                        }
                        if y + 1 < GRID_H {
                            edge_mix[3] = pick(self.biome[idx + GRID_W]);
                        }
                    }

                    // Baked cliff faces: drop toward the visible south/east
                    // neighbours darkens the lower/right sub-pixels. This gives
                    // depth even at far zoom where the 2.5D wall pass is off.
                    let south_drop = if !b.is_water() && y + 1 < GRID_H {
                        (self.elevation[idx] - self.elevation[idx + GRID_W]).max(0.0)
                    } else {
                        0.0
                    };
                    let east_drop = if !b.is_water() && x + 1 < GRID_W {
                        (self.elevation[idx] - self.elevation[idx + 1]).max(0.0)
                    } else {
                        0.0
                    };

                    // One autotile lookup per road tile (not per texel).
                    let road_art = if is_road && overlay == MapOverlay::Biome {
                        crate::sim::terrain_autotile::road_tile_at(self, x, y)
                    } else {
                        crate::sim::terrain_autotile::RoadTile::ISOLATED
                    };
                    // One bounded cross-section lookup and (for stone/asphalt)
                    // two 8-probe ring counts per tile, not per texel. This is
                    // what lets ruts, worn bands and kerbs follow the real
                    // street width while keeping the draw count at one quad.
                    let (road_cross, road_place) = if is_road && overlay == MapOverlay::Biome {
                        let surface = RoadSurface::from_u8(self.road_surface[idx]);
                        let cross = self.street_cross_at(x, y, road_art, surface);
                        let place = if matches!(surface, RoadSurface::Paved | RoadSurface::Asphalt)
                        {
                            let inner = self.road_ring_coverage(x, y, 3);
                            let outer = self.road_ring_coverage(x, y, 4);
                            road_art::placement(road_art.connections, inner, outer)
                        } else {
                            RoadPlacement::Street
                        };
                        (cross, place)
                    } else {
                        (None, RoadPlacement::Street)
                    };

                    // Paint 2x2 sub-tile pixel art for sharp zoomed-in terrain detail!
                    for sy in 0..2_usize {
                        let dst_row = if sy == 0 { &mut *row0 } else { &mut *row1 };
                        let py = y * 2 + sy;
                        for sx in 0..2_usize {
                            let px = x * 2 + sx;
                            let mut rgb = base_rgb;
                            // The sub-pixel that faces an autotiled coast
                            // corner gets the same foam/lip treatment as a
                            // cardinal shore edge, so headlands round off.
                            let facing_corner = (sx == 1
                                && sy == 0
                                && shore.has_corner(
                                    crate::sim::terrain_autotile::CORNER_NE,
                                ))
                                || (sx == 1
                                    && sy == 1
                                    && shore.has_corner(
                                        crate::sim::terrain_autotile::CORNER_SE,
                                    ))
                                || (sx == 0
                                    && sy == 1
                                    && shore.has_corner(
                                        crate::sim::terrain_autotile::CORNER_SW,
                                    ))
                                || (sx == 0
                                    && sy == 0
                                    && shore.has_corner(
                                        crate::sim::terrain_autotile::CORNER_NW,
                                    ));

                            if overlay == MapOverlay::Biome {
                                let sh = ((px.wrapping_mul(37) + py.wrapping_mul(17))
                                    ^ (px.wrapping_mul(py).wrapping_mul(13)))
                                    & 31;
                                if is_water {
                                    if is_ford {
                                        // Wet stepping stones / gravel bars.
                                        if sh < 7 {
                                            rgb = [150, 158, 146];
                                        } else if sh < 18 {
                                            rgb = [176, 188, 174];
                                        }
                                    } else {
                                        // Foam belongs on the one texel that
                                        // faces land, so a coast reads as a
                                        // continuous surf line. Scattering
                                        // bright surf texels through the tile
                                        // produced the blue checkerboard
                                        // visible along coasts at deep zoom.
                                        let facing_land = (sx == 0 && left_land)
                                            || (sx == 1 && right_land)
                                            || (sy == 0 && top_land)
                                            || (sy == 1 && bot_land);
                                        let swell = smooth_tile_noise(x, y, 4, 0x0F0A_57);
                                        if b == Biome::ShallowWater
                                            && (facing_land || facing_corner)
                                            && swell > 0.34
                                        {
                                            let t = ((swell - 0.34) * 1.2 + 0.22)
                                                .clamp(0.0, 0.72);
                                            let corner_lift = if facing_corner {
                                                0.18
                                            } else {
                                                0.0
                                            };
                                            rgb[0] = lerp_u8(
                                                rgb[0],
                                                168,
                                                (t * 0.85 + corner_lift).min(0.88),
                                            );
                                            rgb[1] = lerp_u8(
                                                rgb[1],
                                                214,
                                                (t * 0.85 + corner_lift).min(0.88),
                                            );
                                            rgb[2] = lerp_u8(
                                                rgb[2],
                                                232,
                                                (t * 0.85 + corner_lift).min(0.88),
                                            );
                                        } else if b == Biome::ShallowWater
                                            && (facing_land || facing_corner)
                                        {
                                            // Wet-sand lip behind the foam keeps
                                            // the shoreline readable without a
                                            // hard colour step.
                                            rgb[0] = lerp_u8(rgb[0], 96, 0.20);
                                            rgb[1] = lerp_u8(rgb[1], 178, 0.20);
                                            rgb[2] = lerp_u8(rgb[2], 204, 0.20);
                                        } else if swell > 0.70 {
                                            // Very low-contrast open-water swell.
                                            rgb[2] = rgb[2].saturating_add(3);
                                        }
                                    }
                                } else if is_road {
                                    rgb = self.road_pixel(
                                        idx, x, y, sx, sy, rgb, road_art, road_cross, road_place,
                                    );
                                } else if is_river {
                                    if is_ford {
                                        if sh < 9 {
                                            rgb = [156, 166, 150];
                                        } else if sh < 18 {
                                            rgb = [182, 196, 178];
                                        }
                                    } else {
                                        let d = hash3(px as i32, py as i32, 3, 0x0D37);
                                        if d > 0.94 {
                                            rgb[0] = lerp_u8(rgb[0], 92, 0.35);
                                            rgb[1] = lerp_u8(rgb[1], 168, 0.35);
                                            rgb[2] = lerp_u8(rgb[2], 232, 0.35);
                                        }
                                    }
                                } else {
                                    // Per-texel grain breaks up the 2x2 tile
                                    // repeat: tufts, canopy dither, sand
                                    // ripples, rock facets and frost all derive
                                    // from a position hash, so they are stable
                                    // and cost one lookup each. Amplitudes are
                                    // kept small: ground contrast must stay
                                    // below buildings and citizens.
                                    let d = hash3(px as i32, py as i32, 3, 0x0D37);
                                    match b {
                                        Biome::Grassland => {
                                            if d > 0.965 {
                                                // Light grass tuft.
                                                rgb[0] = rgb[0].saturating_add(4);
                                                rgb[1] = rgb[1].saturating_add(10);
                                                rgb[2] = rgb[2].saturating_sub(2);
                                            } else if d < 0.035 {
                                                // Dry dirt patch.
                                                rgb[0] = rgb[0].saturating_add(9);
                                                rgb[1] = rgb[1].saturating_sub(4);
                                                rgb[2] = rgb[2].saturating_sub(6);
                                            } else if self.biomass[idx] > 0.7 && d > 0.90 {
                                                // Sunlit blades. This used to be a
                                                // 2x2 block jumping +34 green,
                                                // which stippled the ground.
                                                rgb[1] = rgb[1].saturating_add(5);
                                            }
                                        }
                                        Biome::Forest | Biome::Taiga => {
                                            // No per-tile canopy checker: the
                                            // smooth base tint now varies
                                            // canopy density across tiles.
                                            if d > 0.955 {
                                                rgb[0] = rgb[0].saturating_add(4);
                                                rgb[1] = rgb[1].saturating_add(9);
                                            } else if d < 0.10 {
                                                rgb[0] = rgb[0].saturating_sub(5);
                                                rgb[1] = rgb[1].saturating_sub(7);
                                                rgb[2] = rgb[2].saturating_sub(2);
                                            }
                                        }
                                        Biome::Desert | Biome::Beach => {
                                            if ((px + py * 2) % 9) == 0 {
                                                // Wind ripple crest.
                                                rgb[0] = rgb[0].saturating_add(6);
                                                rgb[1] = rgb[1].saturating_add(5);
                                                rgb[2] = rgb[2].saturating_add(2);
                                            } else if d < 0.03 {
                                                // Pebble.
                                                rgb[0] = rgb[0].saturating_sub(6);
                                                rgb[1] = rgb[1].saturating_sub(5);
                                                rgb[2] = rgb[2].saturating_sub(3);
                                            } else {
                                                rgb[0] = rgb[0].saturating_sub(2);
                                                rgb[1] = rgb[1].saturating_sub(1);
                                            }
                                        }
                                        Biome::Savanna => {
                                            if d > 0.96 {
                                                rgb[0] = rgb[0].saturating_add(8);
                                                rgb[1] = rgb[1].saturating_add(6);
                                            } else if d < 0.04 {
                                                rgb[0] = rgb[0].saturating_sub(5);
                                                rgb[1] = rgb[1].saturating_sub(4);
                                            }
                                        }
                                        Biome::Mountain | Biome::SnowPeak => {
                                            if self.ore[idx] > 0.56 && d > 0.90 && sh < 8 {
                                                // Ore vein sparkle, blended so it
                                                // does not punch a pure gold
                                                // texel into the rock.
                                                rgb[0] = lerp_u8(rgb[0], 214, 0.45);
                                                rgb[1] = lerp_u8(rgb[1], 186, 0.45);
                                                rgb[2] = lerp_u8(rgb[2], 104, 0.45);
                                            } else if d > 0.94 {
                                                // Lit rock facet.
                                                rgb[0] = rgb[0].saturating_add(8);
                                                rgb[1] = rgb[1].saturating_add(8);
                                                rgb[2] = rgb[2].saturating_add(7);
                                            } else if d < 0.12 {
                                                // Crevice.
                                                rgb[0] = rgb[0].saturating_sub(8);
                                                rgb[1] = rgb[1].saturating_sub(7);
                                                rgb[2] = rgb[2].saturating_sub(6);
                                            }
                                        }
                                        Biome::Tundra => {
                                            if d > 0.95 {
                                                // Frost crystals.
                                                rgb[0] = rgb[0].saturating_add(8);
                                                rgb[1] = rgb[1].saturating_add(9);
                                                rgb[2] = rgb[2].saturating_add(11);
                                            } else if d < 0.06 {
                                                rgb[0] = rgb[0].saturating_sub(4);
                                                rgb[1] = rgb[1].saturating_sub(4);
                                                rgb[2] = rgb[2].saturating_sub(3);
                                            }
                                        }
                                        _ => {}
                                    }
                                    // Damp the beach sub-pixel that faces the
                                    // water, including autotiled headland
                                    // corners. This is the land half of the
                                    // shore border mapping.
                                    if b == Biome::Beach
                                        && shore.border != 0
                                        && ((sx == 0 && left_land)
                                            || (sx == 1 && right_land)
                                            || (sy == 0 && top_land)
                                            || (sy == 1 && bot_land)
                                            || facing_corner)
                                    {
                                        rgb[0] = lerp_u8(rgb[0], 92, 0.18);
                                        rgb[1] = lerp_u8(rgb[1], 118, 0.12);
                                        rgb[2] = lerp_u8(rgb[2], 136, 0.10);
                                    }
                                }
                            }

                            // Soften biome borders: the pixels that face a
                            // different neighbouring biome occasionally take
                            // half its colour, producing a dithered seam.
                            if overlay == MapOverlay::Biome
                                && !is_water
                                && !is_road
                                && !is_river
                            {
                                let dith = hash3(px as i32, py as i32, 7, 0xED9E);
                                let edge = if sx == 0 {
                                    edge_mix[0]
                                } else {
                                    edge_mix[1]
                                };
                                let edge = if sy == 0 {
                                    edge_mix[2].or(edge)
                                } else {
                                    edge_mix[3].or(edge)
                                };
                                if let Some(nc) = edge {
                                    // Keep the seam dither, but weaker: at
                                    // 2 texels/tile a 0.7 blend on half the
                                    // texels was itself a visible checker.
                                    let bias = if (sx == 0 && sy == 0)
                                        || (sx == 1 && sy == 1)
                                    {
                                        0.18
                                    } else {
                                        0.32
                                    };
                                    if dith < bias {
                                        let t = 0.24 + dith * 0.30;
                                        rgb[0] = lerp_u8(rgb[0], nc[0], t);
                                        rgb[1] = lerp_u8(rgb[1], nc[1], t);
                                        rgb[2] = lerp_u8(rgb[2], nc[2], t);
                                    }
                                }

                                // Baked cliff/slope faces. South and east are
                                // the camera-visible faces, so they fall into
                                // shadow while the north/west lip catches light.
                                let mut face = 1.0_f32;
                                if sy == 1 {
                                    face -= (south_drop * 4.2).clamp(0.0, 0.32);
                                } else {
                                    face += (south_drop * 0.9).clamp(0.0, 0.07);
                                }
                                if sx == 1 {
                                    face -= (east_drop * 3.6).clamp(0.0, 0.26);
                                } else {
                                    face += (east_drop * 0.7).clamp(0.0, 0.05);
                                }
                                rgb[0] = (rgb[0] as f32 * face).clamp(0.0, 255.0) as u8;
                                rgb[1] = (rgb[1] as f32 * face).clamp(0.0, 255.0) as u8;
                                rgb[2] = (rgb[2] as f32 * face).clamp(0.0, 255.0) as u8;
                            }

                            let p = px * 4;
                            let lift = (1.0 - light).clamp(0.0, 1.0);
                            dst_row[p] = (rgb[0] as f32 * light
                                + lift * NIGHT_AMBIENT_LIFT[0])
                                .clamp(0.0, 255.0) as u8;
                            dst_row[p + 1] = (rgb[1] as f32 * light
                                + lift * NIGHT_AMBIENT_LIFT[1])
                                .clamp(0.0, 255.0) as u8;
                            dst_row[p + 2] = (rgb[2] as f32 * light
                                + lift * NIGHT_AMBIENT_LIFT[2])
                                .clamp(0.0, 255.0) as u8;
                            dst_row[p + 3] = 255;
                        }
                    }
                }
            });
    }

    /// Re-apply only the day/night lighting to an *unlit* RGBA buffer that was
    /// produced with `day_night_strength = 0.0`.
    ///
    /// The expensive terrain art depends on biomass/roads/elevation, which
    /// change slowly; the baked night term depends on the sun longitude, which
    /// changes every frame. Splitting the two means a per-frame refresh copies
    /// and multiplies instead of recomputing every texel's art.
    pub fn apply_day_night_light(
        base: &[u8],
        out: &mut [u8],
        sun_day_angle: f64,
        day_night_strength: f32,
    ) {
        let need = TEX_W * TEX_H * 4;
        if base.len() < need || out.len() < need {
            return;
        }
        let dn_strength = day_night_strength.clamp(0.0, 1.0);
        if dn_strength <= 0.01 {
            out[..need].copy_from_slice(&base[..need]);
            return;
        }
        let sun_lon = sun_day_angle as f32;
        // Light only varies with the tile column, so compute 2,560 factors once
        // instead of a cosine per texel.
        let mut lights = [(0.0f32, 0.0f32); TEX_W];
        for (px, slot) in lights.iter_mut().enumerate() {
            let x = px / TEX_SCALE;
            let lon = (x as f32 / GRID_W as f32) * 2.0 * PI;
            let solar = (lon - sun_lon).cos();
            let raw_light = (solar * 0.52 + 0.74).clamp(0.55, 1.0);
            let light = 1.0 - (1.0 - raw_light) * dn_strength;
            *slot = (light, (1.0 - light).clamp(0.0, 1.0));
        }
        out[..need]
            .par_chunks_mut(TEX_W * 4)
            .zip(base[..need].par_chunks(TEX_W * 4))
            .for_each(|(dst, src)| {
                for (px, (light, lift)) in lights.iter().copied().enumerate() {
                    let p = px * 4;
                    dst[p] = (src[p] as f32 * light + lift * NIGHT_AMBIENT_LIFT[0])
                        .clamp(0.0, 255.0) as u8;
                    dst[p + 1] = (src[p + 1] as f32 * light + lift * NIGHT_AMBIENT_LIFT[1])
                        .clamp(0.0, 255.0) as u8;
                    dst[p + 2] = (src[p + 2] as f32 * light + lift * NIGHT_AMBIENT_LIFT[2])
                        .clamp(0.0, 255.0) as u8;
                    dst[p + 3] = 255;
                }
            });
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OffworldKind {
    Moon,
    Mars,
    Mercury,
    Venus,
    Europa,
    Titan,
    Io,
}

/// Every offworld surface currently supported. Kept in one place so tests and
/// future mission planners can iterate the whole set without duplicating lists.
pub const ALL_OFFWORLD_KINDS: [OffworldKind; 7] = [
    OffworldKind::Moon,
    OffworldKind::Mars,
    OffworldKind::Mercury,
    OffworldKind::Venus,
    OffworldKind::Europa,
    OffworldKind::Titan,
    OffworldKind::Io,
];

// Per-tile surface feature flags. These are deliberately cheap (one byte per
// tile) so generation can keep a rich terrain vocabulary without inflating the
// texture or save budgets.
pub const FEATURE_CRATER: u8 = 1 << 0;
pub const FEATURE_CRATER_RIM: u8 = 1 << 1;
pub const FEATURE_CANYON: u8 = 1 << 2;
pub const FEATURE_DUNE: u8 = 1 << 3;
pub const FEATURE_VOLCANO: u8 = 1 << 4;
pub const FEATURE_SEA: u8 = 1 << 5;
pub const FEATURE_RIDGE: u8 = 1 << 6;
pub const FEATURE_MARE: u8 = 1 << 7;

/// Fixed RGBA cost of one rendered offworld surface. The UI texture is always
/// this exact size, which keeps uploads and memory predictable.
pub const OFFWORLD_TEX_BYTES: usize = OFFWORLD_TEX_W * OFFWORLD_TEX_H * 4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OffworldSite {
    pub x: f32,
    pub y: f32,
    /// 0..1 suitability / richness score.
    pub quality: f32,
}

/// Terraforming milestones used by the surface shader. The raw fraction is
/// still available; the stage gives art (and tests) stable breakpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerraformStage {
    Barren,
    Outpost,
    Hydrosphere,
    Biosphere,
}

impl TerraformStage {
    pub fn from_fraction(fraction: f32) -> Self {
        let tf = fraction.clamp(0.0, 1.0);
        if tf < 0.12 {
            Self::Barren
        } else if tf < 0.38 {
            Self::Outpost
        } else if tf < 0.72 {
            Self::Hydrosphere
        } else {
            Self::Biosphere
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Barren => "Barren",
            Self::Outpost => "Outpost",
            Self::Hydrosphere => "Hydrosphere",
            Self::Biosphere => "Biosphere",
        }
    }
}

/// Optional cartographic overlays that reuse the same bounded texture budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffworldOverlay {
    Natural,
    Resources,
    LandingSites,
    Tectonics,
}

impl OffworldKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Moon => "Moon",
            Self::Mars => "Mars",
            Self::Mercury => "Mercury",
            Self::Venus => "Venus",
            Self::Europa => "Europa",
            Self::Titan => "Titan",
            Self::Io => "Io",
        }
    }

    /// Relative atmospheric density, 0 (vacuum) .. 1 (crushing).
    pub fn atmosphere_density(self) -> f32 {
        match self {
            Self::Moon => 0.01,
            Self::Mars => 0.14,
            Self::Mercury => 0.01,
            Self::Venus => 1.0,
            Self::Europa => 0.02,
            Self::Titan => 0.62,
            Self::Io => 0.04,
        }
    }

    /// Mean surface temperature in Celsius before latitude/elevation effects.
    pub fn base_temp_c(self) -> f32 {
        match self {
            Self::Moon => -20.0,
            Self::Mars => -63.0,
            Self::Mercury => 167.0,
            Self::Venus => 464.0,
            Self::Europa => -160.0,
            Self::Titan => -179.0,
            Self::Io => -143.0,
        }
    }

    fn params(self) -> SurfaceParams {
        match self {
            Self::Moon => SurfaceParams {
                salt: 0x1100_4433,
                base_freq: 2.0,
                octaves: 4,
                relief: 0.68,
                craters: 72,
                crater_min: 3.0,
                crater_max: 18.0,
                crater_depth: 0.16,
                canyon: 0.0,
                canyon_lat: 0.50,
                dune: 0.0,
                volcanoes: 1,
                volcano_radius: 7.0,
                ridges: 0.0,
                polar_ice: 0.35,
                mare: 0.16,
                temp_swing: 70.0,
                lapse: 16.0,
                ore_scale: 1.05,
                liquid_level: 0.0,
                seed_atmo: 0.0,
            },
            Self::Mars => SurfaceParams {
                salt: 0x4A55_9911,
                base_freq: 2.2,
                octaves: 4,
                relief: 0.55,
                craters: 34,
                crater_min: 3.0,
                crater_max: 13.0,
                crater_depth: 0.12,
                canyon: 0.18,
                canyon_lat: 0.52,
                dune: 0.9,
                volcanoes: 4,
                volcano_radius: 15.0,
                ridges: 0.0,
                polar_ice: 1.0,
                mare: 0.0,
                temp_swing: 55.0,
                lapse: 20.0,
                ore_scale: 0.95,
                liquid_level: 0.0,
                seed_atmo: 0.12,
            },
            Self::Mercury => SurfaceParams {
                salt: 0x4D45_5243,
                base_freq: 2.5,
                octaves: 4,
                relief: 0.72,
                craters: 96,
                crater_min: 2.5,
                crater_max: 21.0,
                crater_depth: 0.18,
                canyon: 0.06,
                canyon_lat: 0.36,
                dune: 0.0,
                volcanoes: 1,
                volcano_radius: 6.0,
                ridges: 0.05,
                polar_ice: 0.55,
                mare: 0.0,
                temp_swing: 125.0,
                lapse: 18.0,
                ore_scale: 1.18,
                liquid_level: 0.0,
                seed_atmo: 0.0,
            },
            Self::Venus => SurfaceParams {
                salt: 0x5645_4E55,
                base_freq: 1.7,
                octaves: 4,
                relief: 0.34,
                craters: 9,
                crater_min: 4.0,
                crater_max: 14.0,
                crater_depth: 0.08,
                canyon: 0.11,
                canyon_lat: 0.32,
                dune: 0.25,
                volcanoes: 9,
                volcano_radius: 13.0,
                ridges: 0.0,
                polar_ice: 0.0,
                mare: 0.0,
                temp_swing: 18.0,
                lapse: 10.0,
                ore_scale: 0.82,
                liquid_level: 0.0,
                seed_atmo: 0.95,
            },
            Self::Europa => SurfaceParams {
                salt: 0x4555_524F,
                base_freq: 1.9,
                octaves: 3,
                relief: 0.24,
                craters: 8,
                crater_min: 2.0,
                crater_max: 7.0,
                crater_depth: 0.05,
                canyon: 0.04,
                canyon_lat: 0.70,
                dune: 0.0,
                volcanoes: 1,
                volcano_radius: 5.0,
                ridges: 0.55,
                polar_ice: 0.9,
                mare: 0.0,
                temp_swing: 24.0,
                lapse: 8.0,
                ore_scale: 0.45,
                liquid_level: 0.0,
                seed_atmo: 0.02,
            },
            Self::Titan => SurfaceParams {
                salt: 0x5449_5441,
                base_freq: 1.5,
                octaves: 3,
                relief: 0.28,
                craters: 6,
                crater_min: 3.0,
                crater_max: 10.0,
                crater_depth: 0.05,
                canyon: 0.06,
                canyon_lat: 0.42,
                dune: 1.0,
                volcanoes: 2,
                volcano_radius: 8.0,
                ridges: 0.0,
                polar_ice: 0.25,
                mare: 0.0,
                temp_swing: 12.0,
                lapse: 6.0,
                ore_scale: 0.72,
                liquid_level: 0.47,
                seed_atmo: 0.62,
            },
            Self::Io => SurfaceParams {
                salt: 0x494F5F5F,
                base_freq: 2.3,
                octaves: 3,
                relief: 0.50,
                craters: 2,
                crater_min: 2.0,
                crater_max: 6.0,
                crater_depth: 0.05,
                canyon: 0.08,
                canyon_lat: 0.48,
                dune: 0.0,
                volcanoes: 14,
                volcano_radius: 11.0,
                ridges: 0.0,
                polar_ice: 0.12,
                mare: 0.0,
                temp_swing: 22.0,
                lapse: 10.0,
                ore_scale: 1.25,
                liquid_level: 0.0,
                seed_atmo: 0.03,
            },
        }
    }
}

struct SurfaceParams {
    salt: u64,
    base_freq: f32,
    octaves: usize,
    relief: f32,
    craters: usize,
    crater_min: f32,
    crater_max: f32,
    crater_depth: f32,
    canyon: f32,
    canyon_lat: f32,
    dune: f32,
    volcanoes: usize,
    volcano_radius: f32,
    ridges: f32,
    polar_ice: f32,
    mare: f32,
    temp_swing: f32,
    lapse: f32,
    ore_scale: f32,
    liquid_level: f32,
    seed_atmo: f32,
}

/// Explorable 2D surface map for Moon, Mars and the other landable worlds.
///
/// The generator writes a compact set of per-tile fields (elevation, lighting,
/// climate, ice, ore, lava and a feature bitmask) and the renderer turns them
/// into a fixed-size RGBA texture with world-specific palettes, atmosphere and
/// terraforming stages.
pub struct OffworldMap {
    pub kind: OffworldKind,
    pub elevation: Vec<f32>,
    pub hillshade: Vec<f32>,
    /// Approximate surface temperature in Celsius.
    pub temperature: Vec<f32>,
    /// 0..1 ice/volatile cover.
    pub ice: Vec<f32>,
    /// 0..1 extractable resource richness.
    pub ore: Vec<f32>,
    /// 0..1 lava / geothermal activity.
    pub lava: Vec<f32>,
    /// Bitmask of `FEATURE_*` flags.
    pub feature: Vec<u8>,
    /// 0..1 atmospheric cloud/haze veil drawn over the surface (Venus, Titan).
    pub cloud: Vec<f32>,
    pub atmosphere: f32,
    /// Deterministic, hazard-aware sites suitable for a first landing.
    pub landing_sites: Vec<OffworldSite>,
    /// Deterministic resource nodes for cartographic overlays.
    pub resources: Vec<OffworldSite>,
}

impl OffworldMap {
    pub fn generate(seed: u64, kind: OffworldKind) -> Self {
        let len = OFFWORLD_W * OFFWORLD_H;
        let p = kind.params();
        let s = seed ^ p.salt;

        let mut elevation = vec![0.5f32; len];
        let mut temperature = vec![0.0f32; len];
        let mut ice = vec![0.0f32; len];
        let mut ore = vec![0.0f32; len];
        let mut lava = vec![0.0f32; len];
        let mut feature = vec![0u8; len];
        let mut cloud = vec![0.0f32; len];

        for y in 0..OFFWORLD_H {
            let lat = (y as f32 / (OFFWORLD_H - 1) as f32) * 2.0 - 1.0;
            let lat_abs = lat.abs();
            for x in 0..OFFWORLD_W {
                let angle = (x as f32 / OFFWORLD_W as f32) * TAU;
                let nx = angle.cos() * 2.2;
                let nz = angle.sin() * 2.2;
                let ny = lat * 2.2;
                let idx = y * OFFWORLD_W + x;

                let base =
                    fbm3(nx * p.base_freq, ny * p.base_freq, nz * p.base_freq, s, p.octaves);
                let detail = fbm3(nx * 6.0, ny * 6.0, nz * 6.0, s ^ 0x771, 3);
                let mut e = 0.5 + (base - 0.5) * p.relief + (detail - 0.5) * p.relief * 0.30;
                let mut f = 0u8;
                let mut lava_v = 0.0f32;
                let mut ice_v = 0.0f32;

                match kind {
                    OffworldKind::Moon => {
                        // Dark basaltic maria pooled in the low basins.
                        let mare = fbm3(nx * 1.15, ny * 1.15, nz * 1.15, s ^ 0x11AA, 2);
                        if mare > 0.54 {
                            let k = ((mare - 0.54) * 3.4).clamp(0.0, 1.0);
                            e -= p.mare * k;
                            f |= FEATURE_MARE;
                        }
                        if e > 0.70 {
                            e += 0.015;
                        }
                    }
                    OffworldKind::Mars => {
                        // Northern lowlands and the Tharsis bulge.
                        if lat > 0.28 {
                            e -= 0.055;
                        }
                        let dx = wrap_delta(x as f32, OFFWORLD_W as f32 * 0.68, OFFWORLD_W as f32);
                        let dy = y as f32 - OFFWORLD_H as f32 * 0.42;
                        let bulge = (-(dx * dx + dy * dy) / (2.0 * 34.0 * 34.0)).exp();
                        e += bulge * 0.13;
                    }
                    OffworldKind::Mercury => {
                        // Caloris-like basin and smooth volcanic plains.
                        let dx = wrap_delta(x as f32, OFFWORLD_W as f32 * 0.57, OFFWORLD_W as f32);
                        let dy = y as f32 - OFFWORLD_H as f32 * 0.46;
                        let basin = (-(dx * dx + dy * dy) / (2.0 * 26.0 * 26.0)).exp();
                        e -= basin * 0.11;
                        if fbm3(nx * 2.1, ny * 2.1, nz * 2.1, s ^ 0x51A, 2) > 0.58 {
                            e += 0.03;
                        }
                    }
                    OffworldKind::Venus => {
                        // Broad volcanic plains punctuated by tesserae highlands.
                        let tess = fbm3(nx * 1.35, ny * 1.35, nz * 1.35, s ^ 0x7E55, 3);
                        if tess > 0.58 {
                            e += (tess - 0.58) * 0.42;
                            f |= FEATURE_RIDGE;
                        }
                        let heat = fbm3(nx * 2.4 + 4.0, ny * 2.4, nz * 2.4, s ^ 0x1A7A, 2);
                        if heat > 0.60 {
                            lava_v = (heat - 0.60) * 1.8;
                            f |= FEATURE_VOLCANO;
                        }
                    }
                    OffworldKind::Europa => {
                        // Smooth ice shell cut by ridge lineae and chaos cracks.
                        let rn = fbm3(nx * 3.0, ny * 3.0, nz * 3.0, s ^ 0x51DE, 3);
                        let line = 1.0 - (2.0 * rn - 1.0).abs();
                        if line > 0.90 {
                            e += (line - 0.90) * p.ridges;
                            f |= FEATURE_RIDGE;
                        }
                        let chaos = fbm3(nx * 4.5, ny * 4.5, nz * 4.5, s ^ 0xC4A0, 2);
                        if chaos > 0.62 {
                            e -= (chaos - 0.62) * 0.22;
                        }
                        ice_v = (0.70 + detail * 0.22).clamp(0.0, 1.0);
                        if f & FEATURE_RIDGE != 0 {
                            ice_v = (ice_v - 0.32).max(0.0);
                        }
                    }
                    OffworldKind::Titan => {
                        // Organic dunes and dark hydrocarbon seas in the lows.
                        let dune = fbm3(nx * 4.0, ny * 4.0, nz * 4.0, s ^ 0xD00D, 3);
                        if dune > 0.48 {
                            let k = ((dune - 0.48) * 2.0).clamp(0.0, 1.0);
                            e += p.dune * k * 0.055;
                            f |= FEATURE_DUNE;
                        }
                        if e < p.liquid_level + detail * 0.035 {
                            f |= FEATURE_SEA;
                        }
                    }
                    OffworldKind::Io => {
                        // Sulfur plains, tectonic mountains and restless hotspots.
                        let heat = fbm3(nx * 2.6 + 7.0, ny * 2.6, nz * 2.6, s ^ 0x10AA, 3);
                        if heat > 0.55 {
                            lava_v = (heat - 0.55) * 1.7;
                            f |= FEATURE_VOLCANO;
                            e += (heat - 0.55) * 0.22;
                        }
                        let ridge = fbm3(nx * 3.8, ny * 3.8, nz * 3.8, s ^ 0x1D6E, 2);
                        if ridge > 0.62 {
                            e += (ridge - 0.62) * 0.28;
                        }
                    }
                }

                // Mars and Titan get wind-driven dune seas outside their basins.
                if p.dune > 0.0 && kind != OffworldKind::Titan {
                    let dune = fbm3(nx * 3.6, ny * 3.6, nz * 3.6, s ^ 0xD00D, 3);
                    if dune > 0.52 {
                        let k = ((dune - 0.52) * 2.4).clamp(0.0, 1.0);
                        e += p.dune * k * 0.045;
                        f |= FEATURE_DUNE;
                    }
                }

                if p.ridges > 0.0 && kind != OffworldKind::Europa {
                    let rn = fbm3(nx * 3.4, ny * 3.4, nz * 3.4, s ^ 0x51DE, 3);
                    let line = 1.0 - (2.0 * rn - 1.0).abs();
                    if line > 0.91 {
                        e += (line - 0.91) * p.ridges;
                        f |= FEATURE_RIDGE;
                    }
                }

                // Polar caps (and the near-global ice shell of Europa).
                let polar = ((lat_abs - 0.72) / 0.28).clamp(0.0, 1.0);
                if p.polar_ice > 0.0 {
                    ice_v = ice_v.max(polar * p.polar_ice * (0.68 + detail * 0.55));
                }
                ice_v = ice_v.clamp(0.0, 1.0);

                let temp = kind.base_temp_c() + p.temp_swing * (0.5 - lat_abs)
                    - (e - 0.5) * p.lapse
                    + lava_v * 38.0;

                let ore_n = fbm3(nx * 5.4, ny * 5.4, nz * 5.4, s ^ 0x0BEE, 3);
                let mut ore_v = (ore_n * 0.62 + e * 0.22 + lava_v * 0.20) * p.ore_scale;
                if kind == OffworldKind::Europa {
                    ore_v *= 0.55;
                }
                if f & FEATURE_CRATER != 0 {
                    ore_v += 0.03;
                }

                elevation[idx] = e.clamp(0.0, 1.0);
                temperature[idx] = temp;
                ice[idx] = ice_v;
                lava[idx] = lava_v.clamp(0.0, 1.0);
                ore[idx] = ore_v.clamp(0.0, 1.0);
                feature[idx] = f;
                cloud[idx] = match kind {
                    OffworldKind::Venus => {
                        // Banded sulfuric-acid deck: bright, slowly swirling.
                        let swirl = fbm3(nx * 1.5, ny * 4.2, nz * 1.5, s ^ 0x0C0D, 3);
                        let band = ((lat * 9.0 + swirl * 3.4).sin() * 0.5 + 0.5)
                            .clamp(0.0, 1.0);
                        (0.42 + 0.48 * (0.5 * band + 0.5 * swirl)).clamp(0.0, 1.0)
                    }
                    OffworldKind::Titan => {
                        // Thick orange photochemical haze, thinner at the poles.
                        (0.30 + detail * 0.30) * (1.0 - lat_abs * 0.35)
                    }
                    OffworldKind::Mars => {
                        // Occasional thin dust veil, mostly equatorial.
                        0.05 + 0.05 * (1.0 - lat_abs)
                    }
                    _ => 0.0,
                };
            }
        }

        // Impact craters: raised rims, depressed floors and a little ejecta.
        for c in 0..p.craters {
            let h1 = hash3(c as i32, 11, 7, s);
            let h2 = hash3(c as i32, 13, 17, s);
            let h3 = hash3(c as i32, 19, 23, s);
            let cx = h1 * OFFWORLD_W as f32;
            let cy = 12.0 + h2 * (OFFWORLD_H - 24) as f32;
            let r = p.crater_min + h3 * (p.crater_max - p.crater_min);
            stamp_crater(&mut elevation, &mut feature, cx, cy, r, p.crater_depth);
        }

        // Shield volcanoes / calderas, with lava staining the flanks.
        for v in 0..p.volcanoes {
            let h1 = hash3(v as i32, 31, 41, s ^ 0x7011);
            let h2 = hash3(v as i32, 43, 47, s ^ 0x7011);
            let h3 = hash3(v as i32, 53, 59, s ^ 0x7011);
            let cx = h1 * OFFWORLD_W as f32;
            let cy = 14.0 + h2 * (OFFWORLD_H - 28) as f32;
            let r = p.volcano_radius * (0.45 + h3 * 0.75);
            stamp_volcano(
                &mut elevation,
                &mut lava,
                &mut feature,
                cx,
                cy,
                r,
                p.seed_atmo.max(0.25) * 0.12,
            );
            // Shield volcanoes often sit on a broad uplift.
            let lift = 0.035 + h3 * 0.03;
            for oy in -(r as i32)..=(r as i32) {
                let ty = cy as i32 + oy;
                if ty <= 1 || ty >= OFFWORLD_H as i32 - 2 {
                    continue;
                }
                for ox in -(r as i32)..=(r as i32) {
                    let tx = (cx as i32 + ox).rem_euclid(OFFWORLD_W as i32) as usize;
                    let d = ((ox * ox + oy * oy) as f32).sqrt();
                    if d < r * 1.25 {
                        let k = (1.0 - d / (r * 1.25)).clamp(0.0, 1.0);
                        let idx = ty as usize * OFFWORLD_W + tx;
                        elevation[idx] = (elevation[idx] + lift * k * k).min(1.0);
                    }
                }
            }
        }

        // A long sinuous rift / canyon system. It is carved after the craters so
        // the canyon visibly cuts through older terrain.
        if p.canyon > 0.0 {
            for y in 0..OFFWORLD_H {
                let fy = y as f32;
                for x in 0..OFFWORLD_W {
                    let wx = x as f32 / OFFWORLD_W as f32;
                    let center = OFFWORLD_H as f32 * p.canyon_lat
                        + (wx * TAU * 1.6).sin() * 7.0
                        + (wx * TAU * 4.1).cos() * 2.6;
                    let half_width = 1.4 + 1.3 * ((wx * TAU * 3.0).sin() * 0.5 + 0.5);
                    let d = (fy - center).abs();
                    if d < half_width {
                        let k = 1.0 - d / half_width;
                        let idx = y * OFFWORLD_W + x;
                        elevation[idx] = (elevation[idx] - p.canyon * k).max(0.0);
                        feature[idx] |= FEATURE_CANYON;
                    }
                    // A narrower tributary makes the canyon read as a system.
                    let branch = center - 12.0 - (wx * TAU * 9.0).sin() * 3.0;
                    let bd = (fy - branch).abs();
                    if bd < 0.8 && (x / 17 + y / 23) % 3 != 0 {
                        let idx = y * OFFWORLD_W + x;
                        elevation[idx] = (elevation[idx] - p.canyon * 0.55).max(0.0);
                        feature[idx] |= FEATURE_CANYON;
                    }
                }
            }
        }

        // Liquid seas: Titan's hydrocarbons and any future flooded basins.
        if p.liquid_level > 0.0 {
            for idx in 0..len {
                if elevation[idx] < p.liquid_level {
                    feature[idx] |= FEATURE_SEA;
                }
            }
        }

        let mut hillshade = vec![1.0f32; len];
        for y in 1..(OFFWORLD_H - 1) {
            for x in 0..OFFWORLD_W {
                let xl = (x as i32 - 1).rem_euclid(OFFWORLD_W as i32) as usize;
                let xr = (x as i32 + 1).rem_euclid(OFFWORLD_W as i32) as usize;
                let dx = elevation[y * OFFWORLD_W + xr] - elevation[y * OFFWORLD_W + xl];
                let dy = elevation[(y + 1) * OFFWORLD_W + x] - elevation[(y - 1) * OFFWORLD_W + x];
                // Light from the upper-left, with a soft ambient floor.
                let dot = (-dx * 7.0) + (-dy * 5.0);
                hillshade[y * OFFWORLD_W + x] = (0.86 + dot * 0.55).clamp(0.58, 1.34);
            }
        }

        let landing_sites = pick_landing_sites(&elevation, &ice, &lava, seed ^ p.salt ^ 0x51E);
        let resources = pick_resources(&ore, seed ^ p.salt ^ 0x0BE);

        Self {
            kind,
            elevation,
            hillshade,
            temperature,
            ice,
            ore,
            lava,
            feature,
            cloud,
            atmosphere: (kind.atmosphere_density() + p.seed_atmo * 0.2).clamp(0.0, 1.0),
            landing_sites,
            resources,
        }
    }

    /// Renders the natural surface. This is the stable entry point used by the
    /// UI for both Moon and Mars; the output is always `OFFWORLD_TEX_BYTES`.
    pub fn render_rgba(&self, terraforming: f32) -> Vec<u8> {
        self.render_impl(terraforming, OffworldOverlay::Natural, 0.55)
    }

    /// Same surface with an explicit sun angle (radians). Useful for day/night
    /// previews without changing the fixed-size contract.
    pub fn render_rgba_lit(&self, terraforming: f32, sun_angle: f32) -> Vec<u8> {
        self.render_impl(terraforming, OffworldOverlay::Natural, sun_angle)
    }

    /// Renders one of the cartographic overlays over the natural surface.
    pub fn render_overlay_rgba(&self, terraforming: f32, overlay: OffworldOverlay) -> Vec<u8> {
        self.render_impl(terraforming, overlay, 0.55)
    }

    /// Nominal terraforming stage for a fraction, exposed for labels/tests.
    pub fn terraform_stage(fraction: f32) -> TerraformStage {
        TerraformStage::from_fraction(fraction)
    }

    fn render_impl(&self, terraforming: f32, overlay: OffworldOverlay, sun_angle: f32) -> Vec<u8> {
        let mut out = vec![255u8; OFFWORLD_TEX_BYTES];
        let tf = terraforming.clamp(0.0, 1.0);

        for y in 0..OFFWORLD_H {
            let lat_abs = ((y as f32 / (OFFWORLD_H - 1) as f32) * 2.0 - 1.0).abs();
            for x in 0..OFFWORLD_W {
                let idx = y * OFFWORLD_W + x;
                let rgb = render_surface_pixel(
                    self.kind,
                    self.elevation[idx],
                    self.hillshade[idx],
                    self.temperature[idx],
                    self.ice[idx],
                    self.lava[idx],
                    self.ore[idx],
                    self.feature[idx],
                    self.cloud[idx],
                    lat_abs,
                    self.atmosphere,
                    tf,
                    sun_angle,
                    x,
                    y,
                    overlay,
                );

                let grain = ((hash3(x as i32, y as i32, 9, 0x999) - 0.5) * 14.0) as i32;
                for sy in 0..TEX_SCALE {
                    let py = y * TEX_SCALE + sy;
                    for sx in 0..TEX_SCALE {
                        let px = x * TEX_SCALE + sx;
                        let sh = ((px * 29 + py * 41) ^ (px * py)) & 15;
                        let nudge = if sh < 3 {
                            7
                        } else if sh > 12 {
                            -7
                        } else {
                            0
                        };
                        let p = (py * OFFWORLD_TEX_W + px) * 4;
                        out[p] = (rgb[0] as i32 + grain + nudge).clamp(0, 255) as u8;
                        out[p + 1] = (rgb[1] as i32 + grain + nudge).clamp(0, 255) as u8;
                        out[p + 2] = (rgb[2] as i32 + grain + nudge).clamp(0, 255) as u8;
                        out[p + 3] = 255;
                    }
                }
            }
        }

        if overlay == OffworldOverlay::LandingSites {
            for site in &self.landing_sites {
                paint_landing_marker(&mut out, site);
            }
        } else if overlay == OffworldOverlay::Resources {
            for site in &self.resources {
                paint_resource_marker(&mut out, site);
            }
        }

        out
    }
}

// ---------------------------------------------------------------------------
// Offworld terrain helpers
// ---------------------------------------------------------------------------

#[inline]
fn wrap_delta(x: f32, target: f32, width: f32) -> f32 {
    let mut d = x - target;
    if d > width * 0.5 {
        d -= width;
    } else if d < -width * 0.5 {
        d += width;
    }
    d
}

fn stamp_crater(
    elevation: &mut [f32],
    feature: &mut [u8],
    cx: f32,
    cy: f32,
    radius: f32,
    depth: f32,
) {
    let r = radius.max(1.0);
    let ri = r.ceil() as i32;
    for oy in -ri..=ri {
        let ty = cy as i32 + oy;
        if ty <= 0 || ty >= OFFWORLD_H as i32 - 1 {
            continue;
        }
        for ox in -ri..=ri {
            let d = ((ox * ox + oy * oy) as f32).sqrt();
            if d > r * 1.22 {
                continue;
            }
            let tx = (cx as i32 + ox).rem_euclid(OFFWORLD_W as i32) as usize;
            let idx = ty as usize * OFFWORLD_W + tx;
            if d <= r {
                let k = d / r;
                if k > 0.74 {
                    let rim = (k - 0.74) / 0.26;
                    elevation[idx] = (elevation[idx] + depth * rim * 1.25).min(1.0);
                    feature[idx] |= FEATURE_CRATER_RIM;
                } else {
                    elevation[idx] = (elevation[idx] - depth * (1.0 - k) * 0.85).max(0.0);
                    feature[idx] |= FEATURE_CRATER;
                }
            } else {
                // Faint radial ejecta blanket around fresh craters.
                let ray = ((tx as f32 * 0.37 + ty as f32 * 0.61).sin() * 0.5 + 0.5).powi(3);
                elevation[idx] = (elevation[idx] + depth * 0.05 * ray).min(1.0);
            }
        }
    }
}

fn stamp_volcano(
    elevation: &mut [f32],
    lava: &mut [f32],
    feature: &mut [u8],
    cx: f32,
    cy: f32,
    radius: f32,
    height: f32,
) {
    let r = radius.max(2.0);
    let ri = r.ceil() as i32;
    for oy in -ri..=ri {
        let ty = cy as i32 + oy;
        if ty <= 0 || ty >= OFFWORLD_H as i32 - 1 {
            continue;
        }
        for ox in -ri..=ri {
            let d = ((ox * ox + oy * oy) as f32).sqrt();
            if d > r {
                continue;
            }
            let tx = (cx as i32 + ox).rem_euclid(OFFWORLD_W as i32) as usize;
            let idx = ty as usize * OFFWORLD_W + tx;
            let k = 1.0 - d / r;
            elevation[idx] = (elevation[idx] + height * k * k).min(1.0);
            if d < r * 0.20 {
                elevation[idx] = (elevation[idx] + height * 0.35).min(1.0);
                feature[idx] |= FEATURE_VOLCANO;
            } else if d < r * 0.62 {
                let flow = (1.0 - d / (r * 0.62)).clamp(0.0, 1.0);
                lava[idx] = lava[idx].max(flow * 0.85);
                feature[idx] |= FEATURE_VOLCANO;
            }
        }
    }
}

fn pick_landing_sites(
    elevation: &[f32],
    ice: &[f32],
    lava: &[f32],
    seed: u64,
) -> Vec<OffworldSite> {
    let cols = 20usize;
    let rows = 10usize;
    let mut candidates: Vec<(f32, usize, f32, f32)> = Vec::with_capacity(cols * rows);
    for gy in 0..rows {
        for gx in 0..cols {
            let cx = (gx as f32 + 0.5) * OFFWORLD_W as f32 / cols as f32;
            let cy = (gy as f32 + 0.5) * OFFWORLD_H as f32 / rows as f32;
            let mut sum = 0.0f32;
            let mut hazard = 0.0f32;
            let mut n = 0.0f32;
            for oy in -5..=5 {
                let ty = (cy as i32 + oy).clamp(1, OFFWORLD_H as i32 - 2) as usize;
                for ox in -5..=5 {
                    let tx = (cx as i32 + ox).rem_euclid(OFFWORLD_W as i32) as usize;
                    let idx = ty * OFFWORLD_W + tx;
                    sum += elevation[idx];
                    hazard += ice[idx] * 0.7 + lava[idx] * 1.2;
                    n += 1.0;
                }
            }
            let mean = sum / n;
            let hazard = hazard / n;
            // Prefer flat mid-elevation ground away from ice and lava.
            let flat = 1.0 - (mean - 0.46).abs() * 2.2;
            let score = flat - hazard * 0.9;
            let jitter = hash3(gx as i32, gy as i32, 3, seed) * 0.10;
            candidates.push((score + jitter, gy * cols + gx, cx, cy));
        }
    }
    candidates.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });

    let mut sites = Vec::with_capacity(6);
    for (score, _, cx, cy) in candidates {
        if sites.len() >= 6 {
            break;
        }
        let spaced = sites.iter().all(|s: &OffworldSite| {
            let dx = wrap_delta(cx, s.x, OFFWORLD_W as f32);
            let dy = cy - s.y;
            dx * dx + dy * dy > 46.0 * 46.0
        });
        if spaced {
            sites.push(OffworldSite {
                x: cx,
                y: cy,
                quality: score.clamp(0.0, 1.0),
            });
        }
    }
    sites
}

fn pick_resources(ore: &[f32], seed: u64) -> Vec<OffworldSite> {
    let cols = 32usize;
    let rows = 16usize;
    let mut candidates: Vec<(f32, usize, f32, f32)> = Vec::with_capacity(cols * rows);
    for gy in 0..rows {
        for gx in 0..cols {
            let x = (gx as f32 + 0.5) * OFFWORLD_W as f32 / cols as f32;
            let y = (gy as f32 + 0.5) * OFFWORLD_H as f32 / rows as f32;
            let idx = (y as usize).min(OFFWORLD_H - 1) * OFFWORLD_W
                + (x as usize).min(OFFWORLD_W - 1);
            let jitter = hash3(gx as i32, gy as i32, 5, seed) * 0.06;
            candidates.push((ore[idx] + jitter, gy * cols + gx, x, y));
        }
    }
    candidates.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });

    let mut nodes = Vec::with_capacity(24);
    for (score, _, x, y) in candidates {
        if nodes.len() >= 24 {
            break;
        }
        if score < 0.42 {
            continue;
        }
        let spaced = nodes.iter().all(|n: &OffworldSite| {
            let dx = wrap_delta(x, n.x, OFFWORLD_W as f32);
            let dy = y - n.y;
            dx * dx + dy * dy > 15.0 * 15.0
        });
        if spaced {
            nodes.push(OffworldSite {
                x,
                y,
                quality: score.clamp(0.0, 1.0),
            });
        }
    }
    nodes
}

fn base_surface_color(kind: OffworldKind, e: f32, feature: u8) -> [u8; 3] {
    match kind {
        OffworldKind::Moon => {
            if feature & FEATURE_MARE != 0 {
                [72, 76, 86]
            } else if e > 0.68 {
                [186, 188, 196]
            } else if e < 0.34 {
                [98, 102, 114]
            } else {
                [150, 154, 164]
            }
        }
        OffworldKind::Mars => {
            if feature & FEATURE_CANYON != 0 {
                [104, 52, 38]
            } else if feature & FEATURE_DUNE != 0 {
                [122, 76, 52]
            } else if e > 0.78 {
                [126, 62, 42]
            } else if e < 0.34 {
                [174, 90, 58]
            } else {
                [202, 106, 64]
            }
        }
        OffworldKind::Mercury => {
            if e > 0.72 {
                [182, 168, 150]
            } else if e < 0.34 {
                [84, 78, 72]
            } else {
                [132, 124, 112]
            }
        }
        OffworldKind::Venus => {
            if feature & FEATURE_RIDGE != 0 {
                [158, 116, 68]
            } else if e > 0.64 {
                [214, 170, 102]
            } else if e < 0.36 {
                [158, 116, 72]
            } else {
                [206, 160, 92]
            }
        }
        OffworldKind::Europa => {
            if feature & FEATURE_RIDGE != 0 {
                [128, 164, 196]
            } else if e > 0.64 {
                [226, 238, 248]
            } else {
                [190, 212, 228]
            }
        }
        OffworldKind::Titan => {
            if feature & FEATURE_SEA != 0 {
                [30, 52, 68]
            } else if feature & FEATURE_DUNE != 0 {
                [126, 92, 58]
            } else if e > 0.64 {
                [188, 148, 92]
            } else {
                [156, 118, 72]
            }
        }
        OffworldKind::Io => {
            if e > 0.68 {
                [214, 194, 110]
            } else if e < 0.34 {
                [138, 118, 56]
            } else {
                [190, 172, 82]
            }
        }
    }
}

fn ice_tint(kind: OffworldKind) -> [u8; 3] {
    match kind {
        OffworldKind::Moon => [208, 220, 234],
        OffworldKind::Mars => [234, 240, 246],
        OffworldKind::Mercury => [220, 214, 204],
        OffworldKind::Venus => [246, 230, 196],
        OffworldKind::Europa => [224, 240, 252],
        OffworldKind::Titan => [214, 200, 174],
        OffworldKind::Io => [238, 232, 202],
    }
}

fn water_tint(kind: OffworldKind) -> [u8; 3] {
    match kind {
        OffworldKind::Moon => [48, 108, 168],
        OffworldKind::Mars => [36, 104, 164],
        OffworldKind::Mercury => [52, 96, 148],
        OffworldKind::Venus => [70, 126, 150],
        OffworldKind::Europa => [24, 82, 138],
        OffworldKind::Titan => [36, 66, 88],
        OffworldKind::Io => [56, 116, 132],
    }
}

fn vegetation_tint(kind: OffworldKind) -> [u8; 3] {
    match kind {
        OffworldKind::Moon => [92, 146, 82],
        OffworldKind::Mars => [72, 148, 78],
        OffworldKind::Mercury => [120, 138, 80],
        OffworldKind::Venus => [112, 146, 74],
        OffworldKind::Europa => [64, 132, 108],
        OffworldKind::Titan => [82, 120, 66],
        OffworldKind::Io => [104, 146, 66],
    }
}

fn haze_tint(kind: OffworldKind) -> [u8; 3] {
    match kind {
        OffworldKind::Moon => [40, 46, 58],
        OffworldKind::Mars => [206, 138, 92],
        OffworldKind::Mercury => [70, 62, 52],
        OffworldKind::Venus => [240, 204, 132],
        OffworldKind::Europa => [112, 148, 182],
        OffworldKind::Titan => [214, 158, 84],
        OffworldKind::Io => [206, 162, 62],
    }
}

#[inline]
fn blend3(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t).clamp(0.0, 255.0) as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t).clamp(0.0, 255.0) as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t).clamp(0.0, 255.0) as u8,
    ]
}

#[inline]
fn scale3(a: [u8; 3], k: f32) -> [u8; 3] {
    [
        (a[0] as f32 * k).clamp(0.0, 255.0) as u8,
        (a[1] as f32 * k).clamp(0.0, 255.0) as u8,
        (a[2] as f32 * k).clamp(0.0, 255.0) as u8,
    ]
}

#[allow(clippy::too_many_arguments)]
fn render_surface_pixel(
    kind: OffworldKind,
    e: f32,
    shade: f32,
    temp: f32,
    ice: f32,
    lava: f32,
    ore: f32,
    feature: u8,
    cloud: f32,
    lat_abs: f32,
    atmosphere: f32,
    tf: f32,
    sun_angle: f32,
    x: usize,
    y: usize,
    overlay: OffworldOverlay,
) -> [u8; 3] {
    let mut base = base_surface_color(kind, e, feature);

    // Craters: dark floors, bright rims.
    if feature & FEATURE_CRATER != 0 {
        base = scale3(base, 0.78);
    }
    if feature & FEATURE_CRATER_RIM != 0 {
        base = scale3(base, 1.16);
    }

    // Dune seas show wind-aligned striations with crest highlights.
    if feature & FEATURE_DUNE != 0 {
        let wave = (x as f32 * 0.92
            + y as f32 * 0.31
            + 1.5 * (x as f32 * 0.08).sin())
        .sin();
        let stripe = (wave * 7.0) as i32;
        base = [
            (base[0] as i32 + stripe).clamp(0, 255) as u8,
            (base[1] as i32 + stripe).clamp(0, 255) as u8,
            (base[2] as i32 + stripe).clamp(0, 255) as u8,
        ];
        if wave > 0.72 {
            base = blend3(base, [230, 196, 150], 0.14);
        }
    }

    // Ice shells, caps and volatile-rich crater floors.
    let ice_eff = (ice * (1.0 - tf * 0.62)).clamp(0.0, 1.0);
    if ice_eff > 0.02 {
        base = blend3(base, ice_tint(kind), ice_eff.min(0.92));
    }

    // Ridge lineae: bright ice ridges and blue exposed ocean on Europa.
    if feature & FEATURE_RIDGE != 0 {
        if kind == OffworldKind::Europa && tf > 0.10 {
            base = blend3(base, water_tint(kind), (0.25 + tf * 0.45).min(0.8));
        } else if kind == OffworldKind::Europa {
            // Double ridge: bright crest with a shadowed fracture beside it.
            base = blend3(base, ice_tint(kind), 0.55);
            if (x * 7 + y * 11) % 9 < 3 {
                base = blend3(base, [96, 126, 158], 0.35);
            }
        } else {
            base = blend3(base, ice_tint(kind), 0.42);
        }
    }

    // Fine chaotic fractures across Europa's ice shell.
    if kind == OffworldKind::Europa {
        let crack = (x as f32 * 0.19 + (y as f32 * 0.27).sin() * 3.1).sin().abs();
        if crack > 0.94 {
            base = blend3(base, [108, 138, 170], 0.30);
        }
    }

    // Canyon floors sit in shadow.
    if feature & FEATURE_CANYON != 0 {
        base = blend3(base, [58, 34, 30], 0.46);
    }

    // Titan's hydrocarbon seas: dark liquid with a faint wind glint.
    if feature & FEATURE_SEA != 0 {
        base = blend3(base, [26, 44, 60], 0.78);
        let glint = (x as f32 * 0.21 + y as f32 * 0.13).sin();
        if glint > 0.96 {
            base = blend3(base, [96, 122, 138], 0.40);
        }
    }

    // Terraforming: water first, then vegetation belts.
    let water_level = 0.30 + tf * 0.17;
    let can_flood = matches!(
        kind,
        OffworldKind::Moon
            | OffworldKind::Mars
            | OffworldKind::Mercury
            | OffworldKind::Venus
            | OffworldKind::Io
    ) && tf > 0.15;
    if can_flood && e < water_level {
        let depth = ((water_level - e) * 4.0).clamp(0.0, 1.0);
        base = blend3(base, water_tint(kind), depth * tf * 0.90);
    }

    let veg = ((tf - 0.38) / 0.62).clamp(0.0, 1.0);
    if veg > 0.0 && e > water_level && e < 0.74 && temp > -28.0 {
        let band = (1.0 - ((e - 0.53).abs() / 0.23)).clamp(0.0, 1.0);
        let cold = ((temp + 28.0) / 48.0).clamp(0.25, 1.0);
        base = blend3(
            base,
            vegetation_tint(kind),
            (veg * band * cold * 0.82).clamp(0.0, 0.82),
        );
    }

    // Atmospheric haze and limb brightening.
    let limb = ((lat_abs - 0.48) / 0.52).clamp(0.0, 1.0);
    let haze = (atmosphere * 0.12 + limb * atmosphere * 0.26).clamp(0.0, 0.55);
    if haze > 0.0 {
        base = blend3(base, haze_tint(kind), haze);
    }

    // Cloud veils: Venus' banded sulfuric deck and Titan's orange haze.
    if cloud > 0.02 {
        let swirl = (x as f32 * 0.035
            + (y as f32 * 0.055).sin() * 2.6
            + cloud * 4.0)
            .sin()
            * 0.5
            + 0.5;
        let veil = (cloud * (0.16 + 0.22 * swirl)).min(0.62);
        base = blend3(base, haze_tint(kind), veil);
        if kind == OffworldKind::Venus && swirl > 0.74 {
            base = blend3(base, [250, 236, 198], 0.20 * cloud);
        }
    }

    // Directional lighting with a very soft terminator.
    let sun = 0.90 + 0.10 * (sun_angle + (x as f32 / OFFWORLD_W as f32) * TAU).cos();
    let light = (shade * sun).clamp(0.48, 1.38);
    base = scale3(base, light);

    // Emissive lava/geothermal glow.
    if lava > 0.08 {
        let glow = ((lava - 0.08) * 1.5).clamp(0.0, 1.0);
        base = blend3(base, [255, 118, 40], glow * 0.82);
    }

    match overlay {
        OffworldOverlay::Natural => {}
        OffworldOverlay::Resources => {
            if ore > 0.52 {
                let k = ((ore - 0.52) * 2.2).clamp(0.0, 1.0);
                base = blend3(base, [255, 206, 92], k * 0.75);
                if (x * 3 + y * 5) % 17 < 2 {
                    base = blend3(base, [255, 244, 176], 0.85);
                }
            }
        }
        OffworldOverlay::Tectonics => {
            if lava > 0.10 {
                let k = ((lava - 0.10) * 1.6).clamp(0.0, 1.0);
                base = blend3(base, [255, 72, 36], k * 0.85);
            }
            if feature & FEATURE_VOLCANO != 0 {
                base = blend3(base, [255, 150, 48], 0.35);
            }
            if feature & FEATURE_CANYON != 0 {
                base = blend3(base, [70, 210, 220], 0.45);
            }
        }
        OffworldOverlay::LandingSites => {
            // Stamped after the main pass; keep the natural surface here.
        }
    }

    base
}

fn paint_landing_marker(out: &mut [u8], site: &OffworldSite) {
    let cx = site.x * TEX_SCALE as f32;
    let cy = site.y * TEX_SCALE as f32;
    let r = 6.0f32;
    let x0 = (cx - r - 3.0).floor().max(0.0) as usize;
    let x1 = (cx + r + 3.0).ceil().min((OFFWORLD_TEX_W - 1) as f32) as usize;
    let y0 = (cy - r - 3.0).floor().max(0.0) as usize;
    let y1 = (cy + r + 3.0).ceil().min((OFFWORLD_TEX_H - 1) as f32) as usize;
    for py in y0..=y1 {
        for px in x0..=x1 {
            let dx = px as f32 - cx;
            let dy = py as f32 - cy;
            let d = (dx * dx + dy * dy).sqrt();
            let (rgb, alpha) = if d < 1.7 {
                ([244, 255, 248], 1.0)
            } else if (d - 2.8).abs() < 0.9 {
                ([120, 255, 166], 0.95)
            } else if (d - r).abs() < 1.15 {
                ([96, 240, 150], 0.90)
            } else if (d - r - 2.4).abs() < 0.7 {
                ([90, 210, 140], 0.35)
            } else if d < r + 3.3 {
                ([90, 210, 140], 0.16)
            } else {
                continue;
            };
            // Small cross-hair ticks make the pad read at a glance.
            let tick = (dx.abs() < 0.6 && dy.abs() < 4.6) || (dy.abs() < 0.6 && dx.abs() < 4.6);
            let (rgb, alpha) = if tick && d > 3.2 {
                ([210, 255, 225], 0.85)
            } else {
                (rgb, alpha)
            };
            let p = (py * OFFWORLD_TEX_W + px) * 4;
            let base = [out[p], out[p + 1], out[p + 2]];
            let mixed = blend3(base, rgb, alpha);
            out[p] = mixed[0];
            out[p + 1] = mixed[1];
            out[p + 2] = mixed[2];
        }
    }
}

/// Amber diamond used by the resource overlay so nodes are readable on any
/// terrain instead of relying on noise sparkles alone.
fn paint_resource_marker(out: &mut [u8], site: &OffworldSite) {
    let cx = site.x * TEX_SCALE as f32;
    let cy = site.y * TEX_SCALE as f32;
    let r = 4.0f32;
    let x0 = (cx - r - 1.5).floor().max(0.0) as usize;
    let x1 = (cx + r + 1.5).ceil().min((OFFWORLD_TEX_W - 1) as f32) as usize;
    let y0 = (cy - r - 1.5).floor().max(0.0) as usize;
    let y1 = (cy + r + 1.5).ceil().min((OFFWORLD_TEX_H - 1) as f32) as usize;
    for py in y0..=y1 {
        for px in x0..=x1 {
            let dx = (px as f32 - cx).abs();
            let dy = (py as f32 - cy).abs();
            let diamond = dx + dy;
            let (rgb, alpha) = if diamond < 1.6 {
                ([255, 250, 214], 0.95)
            } else if (diamond - 3.6).abs() < 0.9 {
                ([255, 200, 76], 0.92)
            } else if diamond < 5.2 {
                ([255, 190, 70], 0.45)
            } else {
                continue;
            };
            let p = (py * OFFWORLD_TEX_W + px) * 4;
            let base = [out[p], out[p + 1], out[p + 2]];
            let mixed = blend3(base, rgb, alpha);
            out[p] = mixed[0];
            out[p + 1] = mixed[1];
            out[p + 2] = mixed[2];
        }
    }
}

/// Approximate water-holding capacity of the top soil for a tile.
/// Rivers and forests hold more; deserts, rock and snow hold less.
pub fn soil_capacity(biome: Biome, river: bool) -> f32 {
    let base: f32 = match biome {
        Biome::DeepOcean | Biome::ShallowWater | Biome::SnowPeak => 0.0,
        Biome::Mountain => 0.30,
        Biome::Desert => 0.34,
        Biome::Beach => 0.40,
        Biome::Tundra => 0.52,
        Biome::Savanna => 0.58,
        Biome::Taiga => 0.76,
        Biome::Grassland => 0.72,
        Biome::Forest => 0.88,
    };
    if river {
        (base + 0.14).min(1.0)
    } else {
        base
    }
}

pub(crate) fn classify_biome(elev: f32, moist: f32, temp: f32) -> Biome {
    if elev < 0.36 {
        Biome::DeepOcean
    } else if elev < 0.44 {
        Biome::ShallowWater
    } else if elev < 0.462 {
        Biome::Beach
    } else if elev > 0.80 || (elev > 0.72 && temp < -4.0) {
        Biome::SnowPeak
    } else if elev > 0.69 {
        Biome::Mountain
    } else if temp < -6.0 {
        Biome::Tundra
    } else if temp < 5.0 {
        if moist > 0.44 {
            Biome::Taiga
        } else {
            Biome::Tundra
        }
    } else if temp > 21.0 && moist < 0.38 {
        Biome::Desert
    } else if moist < 0.48 {
        if temp > 18.0 {
            Biome::Savanna
        } else {
            Biome::Grassland
        }
    } else if moist < 0.62 {
        Biome::Grassland
    } else {
        Biome::Forest
    }
}

/// Shade a stone face from its quantised tone and lit/shadow bevel. Kept
/// separate from the per-surface pattern so palms, cobbles and slabs share one
/// light direction.
#[inline]
fn stone_face(
    body: [u8; 3],
    lit: [u8; 3],
    shadow: [u8; 3],
    tone: f32,
    bevel: i8,
) -> [u8; 3] {
    let mut c = if tone >= 0.0 {
        road_art::blend(body, lit, tone * 0.72)
    } else {
        road_art::blend(body, shadow, -tone * 0.72)
    };
    if bevel > 0 {
        c = road_art::blend(c, lit, 0.45);
    } else if bevel < 0 {
        c = road_art::blend(c, shadow, 0.40);
    }
    c
}

/// Kerb/gutter role of a paved or asphalt texel. A street cross-section is
/// preferred because it knows the real width; on bends and caps the missing
/// autotile sides are capped instead.
fn road_edge_role(
    surface: RoadSurface,
    cross: Option<StreetCross>,
    up: bool,
    down: bool,
    left: bool,
    right: bool,
    sx: usize,
    sy: usize,
) -> EdgeTexel {
    if !road_art::has_kerb(surface) {
        return EdgeTexel::None;
    }
    if let Some(c) = cross {
        return road_art::edge_texel(c.edge_lo, c.edge_hi, c.vertical, sx, sy, c.width);
    }
    // No through cross-section (bend, cap or isolated dab). Cap the actual
    // missing sides so a dead end still ends on stone, not on a cut square.
    if !(up || down || left || right) {
        return EdgeTexel::None;
    }
    if (!left && sx == 0) || (!right && sx == 1) || (!up && sy == 0) || (!down && sy == 1) {
        EdgeTexel::Kerb
    } else {
        EdgeTexel::None
    }
}

#[inline]
pub(crate) fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    (a as f32 + (b as f32 - a as f32) * t).clamp(0.0, 255.0) as u8
}

/// Cheap, seamless large-scale value noise for terrain tinting.
///
/// Bilinearly interpolates four hashes on a `scale`-tile lattice, so the
/// result is smooth (no visible blocks) while still costing only four hash
/// calls and no allocation. Used for the broad regional colour drift that
/// keeps neighbouring biome patches from reading as a flat checkerboard.
#[inline]
fn smooth_tile_noise(x: usize, y: usize, scale: i32, seed: u64) -> f32 {
    let scale = scale.max(1) as f32;
    let fx = x as f32 / scale;
    let fy = y as f32 / scale;
    let xi = fx.floor() as i32;
    let yi = fy.floor() as i32;
    let tx = smooth(fx - xi as f32);
    let ty = smooth(fy - yi as f32);
    let a = hash3(xi, yi, 0, seed);
    let b = hash3(xi + 1, yi, 0, seed);
    let c = hash3(xi, yi + 1, 0, seed);
    let d = hash3(xi + 1, yi + 1, 0, seed);
    let ab = a + (b - a) * tx;
    let cd = c + (d - c) * tx;
    ab + (cd - ab) * ty
}

fn heat_color(t: f32) -> [u8; 3] {
    if t < 0.33 {
        let k = t / 0.33;
        [30, (80.0 + 140.0 * k) as u8, 220]
    } else if t < 0.66 {
        let k = (t - 0.33) / 0.33;
        [(40.0 + 200.0 * k) as u8, 220, (220.0 * (1.0 - k)) as u8]
    } else {
        let k = (t - 0.66) / 0.34;
        [240, (220.0 * (1.0 - k)) as u8, 30]
    }
}

pub(crate) fn fbm3(x: f32, y: f32, z: f32, seed: u64, octaves: usize) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for oct in 0..octaves {
        sum += value_noise3(
            x * freq,
            y * freq,
            z * freq,
            seed.wrapping_add((oct as u64) * 1013),
        ) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.05;
    }
    sum / norm
}

fn value_noise3(x: f32, y: f32, z: f32, seed: u64) -> f32 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let zi = z.floor() as i32;

    let xf = smooth(x - xi as f32);
    let yf = smooth(y - yi as f32);
    let zf = smooth(z - zi as f32);

    let c000 = hash3(xi, yi, zi, seed);
    let c100 = hash3(xi + 1, yi, zi, seed);
    let c010 = hash3(xi, yi + 1, zi, seed);
    let c110 = hash3(xi + 1, yi + 1, zi, seed);
    let c001 = hash3(xi, yi, zi + 1, seed);
    let c101 = hash3(xi + 1, yi, zi + 1, seed);
    let c011 = hash3(xi, yi + 1, zi + 1, seed);
    let c111 = hash3(xi + 1, yi + 1, zi + 1, seed);

    let x00 = c000 + (c100 - c000) * xf;
    let x10 = c010 + (c110 - c010) * xf;
    let x01 = c001 + (c101 - c001) * xf;
    let x11 = c011 + (c111 - c011) * xf;

    let y0 = x00 + (x10 - x00) * yf;
    let y1 = x01 + (x11 - x01) * yf;

    y0 + (y1 - y0) * zf
}

#[inline]
fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub(crate) fn hash3(x: i32, y: i32, z: i32, seed: u64) -> f32 {
    let mut h = seed
        ^ (x as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (z as i64 as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    ((h >> 40) as f32) / ((1u64 << 24) as f32)
}

#[cfg(test)]
mod road_art_tests {
    use super::*;
    use std::collections::BTreeSet;

    /// A primitive path must be a tile-filling, meandering surface: several
    /// tiles wide somewhere along its length, never a single straight row.
    #[test]
    fn primitive_trail_is_tile_filled_and_organic() {
        let mut planet = Planet::flat_test();
        planet.paint_road(70.0, 300.0, 210.0, 300.0, RoadSurface::Trail);

        let mut per_column_max = 0usize;
        let mut occupied_cols = 0usize;
        let mut ys = BTreeSet::new();
        for x in 80..200 {
            let mut count = 0usize;
            for y in 285..316 {
                let idx = y * GRID_W + x;
                if planet.road[idx] >= ROAD_TILE_MIN {
                    count += 1;
                    ys.insert(y);
                }
            }
            if count > 0 {
                occupied_cols += 1;
            }
            per_column_max = per_column_max.max(count);
        }

        assert!(occupied_cols > 60, "path covered only {occupied_cols} columns");
        assert!(
            per_column_max >= 2,
            "footpath is only {per_column_max} tile(s) wide at its widest"
        );
        assert!(
            ys.len() >= 4,
            "path looks like a straight single-row line: {} distinct rows",
            ys.len()
        );
        // Every visible path tile is a real surface class, not bare wear.
        let painted = (285 * GRID_W..316 * GRID_W)
            .flat_map(|row| row..row + GRID_W)
            .filter(|&i| planet.road[i] >= ROAD_TILE_MIN)
            .count();
        assert!(painted > 150, "expected a broad path, got {painted} tiles");
    }

    /// Roads must never be painted over oceans, lakes or rivers.
    #[test]
    fn roads_never_paint_on_water() {
        let mut planet = Planet::flat_test();
        // A deep ocean channel with a river running through it.
        for y in 0..GRID_H {
            for x in 630..650 {
                let idx = y * GRID_W + x;
                planet.biome[idx] = Biome::DeepOcean;
                planet.elevation[idx] = 0.22;
                planet.river[idx] = y == 320;
            }
        }
        planet.paint_road(560.0, 320.0, 720.0, 320.0, RoadSurface::Asphalt);

        for y in 0..GRID_H {
            for x in 630..650 {
                let idx = y * GRID_W + x;
                assert_eq!(
                    planet.road[idx], 0,
                    "road painted on water tile ({x},{y})"
                );
            }
        }
        // The land on either side still receives the road.
        let mut land_tiles = 0;
        for x in 560..630 {
            for y in 300..340 {
                if planet.road[y * GRID_W + x] >= ROAD_TILE_MIN {
                    land_tiles += 1;
                }
            }
        }
        assert!(land_tiles > 40, "road failed to reach the shore");
        // The coast stops the road: no disconnected stub on the far shore.
        let far_shore = (300..340)
            .flat_map(|y| (652..720).map(move |x| y * GRID_W + x))
            .filter(|&i| planet.road[i] >= ROAD_TILE_MIN)
            .count();
        assert_eq!(far_shore, 0, "road leapt the ocean and resumed beyond it");
    }

    /// Rendering is a pure function of the planet state: repeated frames must
    /// be byte-identical, and a road must actually change the texture.
    #[test]
    fn road_rendering_is_deterministic_and_visible() {
        let mut planet = Planet::flat_test();
        let baseline = planet.render_rgba(0.4, 0.0, MapOverlay::Biome);
        planet.paint_road(200.0, 420.0, 360.0, 430.0, RoadSurface::Paved);

        let a = planet.render_rgba(0.4, 0.0, MapOverlay::Biome);
        let b = planet.render_rgba(0.4, 0.0, MapOverlay::Biome);
        assert_eq!(a, b, "road rendering is not deterministic");
        assert_ne!(a, baseline, "painted road did not change the texture");

        // A cobbled surface should contain grayscale stone pixels, not only
        // the grassland base colour.
        let mut stone_like = 0;
        let mut region_road = 0;
        for ty in 400..450 {
            for tx in 195..365 {
                let idx = ty * GRID_W + tx;
                if planet.road[idx] < ROAD_TILE_MIN {
                    continue;
                }
                region_road += 1;
                let p = ((ty * 2) * TEX_W + tx * 2) * 4;
                let (r, g, bl) = (a[p] as i32, a[p + 1] as i32, a[p + 2] as i32);
                // Neutral stone: red and green close, blue close behind.
                if (r - g).abs() < 24 && (g - bl) < 30 {
                    stone_like += 1;
                }
            }
        }
        assert!(
            stone_like > 200,
            "paved road lacks stone texture (stone_like={stone_like}, region_road={region_road})"
        );
    }
}

#[cfg(test)]
mod road_era_tests {
    use super::*;
    use crate::sim::tech::TechEra;

    /// A real main-street tile near the settlement centre. The painted road
    /// meanders, so tests must not assume the exact centre tile is paved.
    fn main_street_tile(planet: &Planet, cx: i32, cy: i32) -> usize {
        let mut best = None;
        for y in cy - 6..=cy + 6 {
            for x in cx - 6..=cx + 6 {
                let idx = y as usize * GRID_W + x as usize;
                if planet.road[idx] >= ROAD_TILE_MIN && planet.building_id[idx] == 0 {
                    best = Some(idx);
                }
            }
        }
        best.expect("no road tile near the settlement centre")
    }

    /// The paving gates are a deliberate, documented ladder: footpath at
    /// Stone & Fire, dirt at Agriculture, cart ruts at Medicine, masonry at
    /// Metallurgy and asphalt once engineering is industrial. New roads use
    /// the same gate, so a settlement never mixes eras by accident.
    #[test]
    fn settlement_target_follows_era_thresholds() {
        assert_eq!(
            RoadSurface::settlement_target(TechEra::StoneAndFire),
            RoadSurface::Trail
        );
        assert_eq!(
            RoadSurface::settlement_target(TechEra::Agriculture),
            RoadSurface::Dirt
        );
        assert_eq!(
            RoadSurface::settlement_target(TechEra::Medicine),
            RoadSurface::Cart
        );
        assert_eq!(
            RoadSurface::settlement_target(TechEra::Metallurgy),
            RoadSurface::Paved
        );
        assert_eq!(
            RoadSurface::settlement_target(TechEra::WritingAndSchools),
            RoadSurface::Paved
        );
        assert_eq!(
            RoadSurface::settlement_target(TechEra::Engineering),
            RoadSurface::Asphalt
        );
        assert_eq!(
            RoadSurface::settlement_target(TechEra::Computing),
            RoadSurface::Asphalt
        );
        assert_eq!(
            RoadSurface::settlement_target(TechEra::Aerospace),
            RoadSurface::Asphalt
        );
        // Road building reads the same ladder.
        for era in [
            TechEra::StoneAndFire,
            TechEra::Agriculture,
            TechEra::Medicine,
            TechEra::Metallurgy,
            TechEra::WritingAndSchools,
            TechEra::Engineering,
            TechEra::Computing,
            TechEra::Aerospace,
        ] {
            assert_eq!(
                RoadSurface::from_era(era),
                RoadSurface::settlement_target(era)
            );
        }
    }

    /// Every step climbs exactly one class and no target can ever downgrade a
    /// road, including a rail bed and a lower-era neighbour's target.
    #[test]
    fn paving_steps_up_one_class_and_never_downgrades() {
        assert_eq!(
            RoadSurface::Trail.upgraded_toward(RoadSurface::Paved),
            RoadSurface::Dirt
        );
        assert_eq!(
            RoadSurface::Dirt.upgraded_toward(RoadSurface::Paved),
            RoadSurface::Cart
        );
        assert_eq!(
            RoadSurface::Cart.upgraded_toward(RoadSurface::Paved),
            RoadSurface::Paved
        );
        assert_eq!(
            RoadSurface::Paved.upgraded_toward(RoadSurface::Asphalt),
            RoadSurface::Asphalt
        );
        for current in RoadSurface::ALL {
            // Settlements never target a rail bed; rails have their own path.
            for target in RoadSurface::ALL
                .into_iter()
                .filter(|t| *t != RoadSurface::Railway)
            {
                let next = current.upgraded_toward(target);
                if current >= target {
                    assert_eq!(next, current, "{current:?} moved toward {target:?}");
                } else {
                    assert!(next > current, "{current:?} stalled toward {target:?}");
                    assert!(next <= target, "{current:?} overshot {target:?}");
                }
            }
        }
        // A rail bed outranks every paved class and is left alone.
        assert_eq!(
            RoadSurface::Railway.upgraded_toward(RoadSurface::Asphalt),
            RoadSurface::Railway
        );
    }

    /// Two identical settlements produce identical pavement, and once a
    /// district has reached its target a repeated tick rewrites nothing.
    #[test]
    fn settlement_paving_is_deterministic_and_idempotent() {
        let mut a = Planet::flat_test();
        let mut b = Planet::flat_test();
        for planet in [&mut a, &mut b] {
            planet.paint_road(95.0, 320.0, 145.0, 320.0, RoadSurface::Trail);
        }
        let first = a.upgrade_settlement_road_surfaces(
            120.0,
            320.0,
            30.0,
            RoadSurface::Paved,
            SETTLEMENT_PAVING_PER_TICK,
        );
        let same = b.upgrade_settlement_road_surfaces(
            120.0,
            320.0,
            30.0,
            RoadSurface::Paved,
            SETTLEMENT_PAVING_PER_TICK,
        );
        assert!(first > 0, "no road tile was paved");
        assert_eq!(first, same, "same state produced a different tile count");
        assert_eq!(a.road_surface, b.road_surface, "paving is not deterministic");

        // Run to convergence, then assert the tick is a no-op.
        for _ in 0..16 {
            a.upgrade_settlement_road_surfaces(
                120.0,
                320.0,
                30.0,
                RoadSurface::Paved,
                SETTLEMENT_PAVING_PER_TICK,
            );
        }
        let converged = a.upgrade_settlement_road_surfaces(
            120.0,
            320.0,
            30.0,
            RoadSurface::Paved,
            SETTLEMENT_PAVING_PER_TICK,
        );
        assert_eq!(converged, 0, "converged settlement still rewrote tiles");
    }

    /// A synthetic settlement's main street walks the whole ladder as the
    /// tribe advances, stops at cobble in Metallurgy, and leaves roads outside
    /// its own disc untouched.
    #[test]
    fn synthetic_settlement_main_road_reaches_paved() {
        let mut planet = Planet::flat_test();
        planet.paint_road(100.0, 320.0, 140.0, 320.0, RoadSurface::Trail);
        let centre = main_street_tile(&planet, 120, 320);
        assert_eq!(planet.road_surface[centre], RoadSurface::Trail as u8);

        // A road far outside this settlement must keep its primitive surface.
        let far = planet.idx_at(700.0, 320.0);
        planet.road[far] = RoadSurface::Trail.strength();
        planet.road_surface[far] = RoadSurface::Trail as u8;

        let pave = |planet: &mut Planet, era: TechEra| {
            for _ in 0..4 {
                planet.upgrade_settlement_road_surfaces(
                    120.0,
                    320.0,
                    30.0,
                    RoadSurface::settlement_target(era),
                    SETTLEMENT_PAVING_PER_TICK * 4,
                );
            }
        };

        pave(&mut planet, TechEra::Agriculture);
        assert_eq!(
            planet.road_surface[centre],
            RoadSurface::Dirt as u8,
            "Agriculture should clear the footpath to dirt"
        );

        pave(&mut planet, TechEra::Medicine);
        assert_eq!(
            planet.road_surface[centre],
            RoadSurface::Cart as u8,
            "Medicine should rut the lane into a cart track"
        );

        pave(&mut planet, TechEra::Metallurgy);
        assert_eq!(
            planet.road_surface[centre],
            RoadSurface::Paved as u8,
            "Metallurgy should pave the main street in stone"
        );
        assert!(
            planet.road[centre] >= RoadSurface::Paved.strength(),
            "paved street kept primitive wear ({})",
            planet.road[centre]
        );

        // An older neighbour's pass cannot strip the stone.
        planet.upgrade_settlement_road_surfaces(
            120.0,
            320.0,
            30.0,
            RoadSurface::Dirt,
            SETTLEMENT_PAVING_PER_TICK,
        );
        assert_eq!(planet.road_surface[centre], RoadSurface::Paved as u8);

        // Asphalt arrives with the industrial era.
        pave(&mut planet, TechEra::Engineering);
        assert_eq!(
            planet.road_surface[centre],
            RoadSurface::Asphalt as u8,
            "Engineering should surface the main street in asphalt"
        );

        assert_eq!(
            planet.road_surface[far], RoadSurface::Trail as u8,
            "a road outside the settlement disc was upgraded"
        );
    }

    /// The pass never paves water, rivers or a building footprint.
    #[test]
    fn settlement_paving_skips_water_and_buildings() {
        let mut planet = Planet::flat_test();
        planet.paint_road(95.0, 320.0, 145.0, 320.0, RoadSurface::Trail);
        let centre = planet.idx_at(120.0, 320.0);
        planet.road[centre] = RoadSurface::Trail.strength();
        planet.biome[centre] = Biome::ShallowWater;
        let river = planet.idx_at(121.0, 321.0);
        planet.road[river] = RoadSurface::Trail.strength();
        planet.river[river] = true;
        let house = planet.idx_at(119.0, 320.0);
        planet.road[house] = RoadSurface::Trail.strength();
        planet.building_id[house] = 7;

        for _ in 0..4 {
            planet.upgrade_settlement_road_surfaces(
                120.0,
                320.0,
                30.0,
                RoadSurface::Paved,
                SETTLEMENT_PAVING_PER_TICK * 4,
            );
        }
        assert_eq!(
            planet.road_surface[centre],
            RoadSurface::Trail as u8,
            "paving wrote onto water"
        );
        assert_eq!(
            planet.road_surface[house],
            RoadSurface::Trail as u8,
            "paving wrote onto a building footprint"
        );
    }
}

#[cfg(test)]
mod bridge_tests {
    use super::*;
    use crate::sim::tech::TechEra;

    fn carve_channel(planet: &mut Planet, x0: usize, x1: usize, biome: Biome, river: bool) {
        for y in 0..GRID_H {
            for x in x0..x1 {
                let idx = y * GRID_W + x;
                planet.biome[idx] = biome;
                planet.elevation[idx] = 0.28;
                planet.river[idx] = river;
            }
        }
    }

    fn road_count(planet: &Planet, x0: usize, x1: usize, y0: usize, y1: usize) -> usize {
        (y0..y1)
            .flat_map(|y| (x0..x1).map(move |x| y * GRID_W + x))
            .filter(|&i| planet.road[i] >= ROAD_TILE_MIN)
            .count()
    }

    #[test]
    fn steel_bridge_continues_road_across_a_strait() {
        let mut planet = Planet::flat_test();
        carve_channel(&mut planet, 640, 652, Biome::ShallowWater, false);
        let report = planet.paint_road_with_crossings(
            560.0,
            320.0,
            720.0,
            320.0,
            RoadSurface::Asphalt,
            CrossingPolicy::for_era(TechEra::Engineering, 4000.0),
        );

        assert!(report.bridges >= 1, "no bridge was built: {report:?}");
        assert!(report.spent > 0.0);
        assert!(
            planet
                .bridges
                .iter()
                .any(|s| s.kind == CrossingKind::SteelBridge),
            "engineering-era road should build a steel span"
        );
        assert!(
            road_count(&planet, 690, 720, 300, 340) > 0,
            "road did not resume on the far bank"
        );

        // Every water tile under the span is an explicit crossing and carries
        // no ordinary road surface.
        let mut crossing_tiles = 0;
        for x in 640..652 {
            for y in 0..GRID_H {
                let idx = y * GRID_W + x;
                assert_eq!(planet.road[idx], 0, "road painted on water ({x},{y})");
                if planet.crossing[idx] != 0 {
                    crossing_tiles += 1;
                }
            }
        }
        assert!(crossing_tiles > 0, "bridge tiles were not marked");
        assert_eq!(
            planet.crossing_at(646.0, 320.0),
            CrossingKind::SteelBridge
        );
    }

    #[test]
    fn bridge_technology_is_era_gated() {
        let mut log = Planet::flat_test();
        carve_channel(&mut log, 640, 646, Biome::ShallowWater, false);
        let log_report = log.paint_road_with_crossings(
            560.0,
            320.0,
            720.0,
            320.0,
            RoadSurface::Trail,
            CrossingPolicy::for_era(TechEra::StoneAndFire, 4000.0),
        );
        assert_eq!(log_report.bridges, 0);
        assert_eq!(road_count(&log, 660, 720, 300, 340), 0);
        assert!(log.bridges.is_empty());

        let mut stone = Planet::flat_test();
        carve_channel(&mut stone, 640, 646, Biome::ShallowWater, false);
        let stone_report = stone.paint_road_with_crossings(
            560.0,
            320.0,
            720.0,
            320.0,
            RoadSurface::Cart,
            CrossingPolicy::for_era(TechEra::Medicine, 4000.0),
        );
        assert!(stone_report.bridges >= 1);
        assert!(stone
            .bridges
            .iter()
            .any(|s| s.kind == CrossingKind::StoneBridge));
        assert!(road_count(&stone, 660, 720, 300, 340) > 0);
    }

    #[test]
    fn shallow_stream_gets_a_ford_not_a_bridge() {
        let mut planet = Planet::flat_test();
        carve_channel(&mut planet, 640, 642, Biome::Grassland, true);
        let report = planet.paint_road_with_crossings(
            560.0,
            320.0,
            720.0,
            320.0,
            RoadSurface::Trail,
            CrossingPolicy::for_era(TechEra::Agriculture, 400.0),
        );
        assert!(report.fords >= 1, "stream was not forded: {report:?}");
        assert_eq!(report.bridges, 0);
        assert!(planet
            .bridges
            .iter()
            .all(|s| s.kind == CrossingKind::Ford));
        assert!(road_count(&planet, 660, 720, 300, 340) > 0);
        assert_eq!(planet.crossing_at(640.0, 320.0), CrossingKind::Ford);
    }

    #[test]
    fn unaffordable_bridge_stops_road_at_the_bank() {
        let mut planet = Planet::flat_test();
        carve_channel(&mut planet, 640, 652, Biome::ShallowWater, false);
        let report = planet.paint_road_with_crossings(
            560.0,
            320.0,
            720.0,
            320.0,
            RoadSurface::Asphalt,
            CrossingPolicy::for_era(TechEra::Engineering, 1.0),
        );
        assert_eq!(report.bridges, 0);
        assert_eq!(report.spent, 0.0);
        assert_eq!(road_count(&planet, 660, 720, 300, 340), 0);
        assert!(planet.bridges.is_empty());
    }

    #[test]
    fn crossing_rendering_is_deterministic_and_visible() {
        let mut planet = Planet::flat_test();
        carve_channel(&mut planet, 640, 646, Biome::ShallowWater, false);
        let before = planet.render_rgba(0.4, 0.0, MapOverlay::Biome);
        planet.paint_road_with_crossings(
            560.0,
            320.0,
            720.0,
            320.0,
            RoadSurface::Asphalt,
            CrossingPolicy::for_era(TechEra::Engineering, 4000.0),
        );
        let a = planet.render_rgba(0.4, 0.0, MapOverlay::Biome);
        let b = planet.render_rgba(0.4, 0.0, MapOverlay::Biome);
        assert_eq!(a, b, "crossing rendering is not deterministic");
        assert_ne!(a, before, "crossing did not change the water texture");
    }
}

#[cfg(test)]
mod offworld_art_tests {
    use super::*;

    fn mean_abs_diff(a: &[u8], b: &[u8]) -> f32 {
        assert_eq!(a.len(), b.len());
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
            sum += (pa[0] as f64 - pb[0] as f64).abs();
            sum += (pa[1] as f64 - pb[1] as f64).abs();
            sum += (pa[2] as f64 - pb[2] as f64).abs();
            count += 3;
        }
        (sum / count as f64) as f32
    }

    fn feature_count(map: &OffworldMap, flag: u8) -> usize {
        map.feature.iter().filter(|f| *f & flag != 0).count()
    }

    fn mean(values: &[f32]) -> f32 {
        values.iter().sum::<f32>() / values.len().max(1) as f32
    }

    #[test]
    fn offworld_generation_is_deterministic() {
        for kind in ALL_OFFWORLD_KINDS {
            let a = OffworldMap::generate(0xC0FF_EE12, kind);
            let b = OffworldMap::generate(0xC0FF_EE12, kind);
            assert_eq!(a.kind, b.kind);
            assert_eq!(a.elevation, b.elevation, "{} elevation", kind.name());
            assert_eq!(a.hillshade, b.hillshade, "{} hillshade", kind.name());
            assert_eq!(a.temperature, b.temperature, "{} temp", kind.name());
            assert_eq!(a.ice, b.ice, "{} ice", kind.name());
            assert_eq!(a.ore, b.ore, "{} ore", kind.name());
            assert_eq!(a.lava, b.lava, "{} lava", kind.name());
            assert_eq!(a.feature, b.feature, "{} features", kind.name());
            assert_eq!(a.cloud, b.cloud, "{} cloud veil", kind.name());
            assert_eq!(a.landing_sites, b.landing_sites, "{} landings", kind.name());
            assert_eq!(a.resources, b.resources, "{} resources", kind.name());
            assert_eq!(
                a.render_rgba(0.3),
                b.render_rgba(0.3),
                "{} texture",
                kind.name()
            );
        }
    }

    #[test]
    fn offworld_worlds_have_distinct_surfaces() {
        let mut images = Vec::new();
        for kind in ALL_OFFWORLD_KINDS {
            images.push((kind, OffworldMap::generate(1234, kind).render_rgba(0.0)));
        }
        for i in 0..images.len() {
            for j in i + 1..images.len() {
                let diff = mean_abs_diff(&images[i].1, &images[j].1);
                assert!(
                    diff > 8.0,
                    "{} and {} surfaces look too similar (diff {:.2})",
                    images[i].0.name(),
                    images[j].0.name(),
                    diff
                );
            }
        }

        // Same world, different seed must still produce different terrain art.
        for kind in ALL_OFFWORLD_KINDS {
            let a = OffworldMap::generate(1, kind).render_rgba(0.0);
            let b = OffworldMap::generate(987_654, kind).render_rgba(0.0);
            let diff = mean_abs_diff(&a, &b);
            assert!(
                diff > 1.5,
                "{} seed variation too small (diff {:.2})",
                kind.name(),
                diff
            );
        }
    }

    #[test]
    fn offworld_features_cover_terrain_vocabulary() {
        let moon = OffworldMap::generate(7, OffworldKind::Moon);
        assert!(feature_count(&moon, FEATURE_CRATER) > 500);
        assert!(feature_count(&moon, FEATURE_CRATER_RIM) > 200);
        assert!(feature_count(&moon, FEATURE_MARE) > 500);

        let mars = OffworldMap::generate(7, OffworldKind::Mars);
        assert!(feature_count(&mars, FEATURE_CANYON) > 100);
        assert!(feature_count(&mars, FEATURE_DUNE) > 500);
        assert!(feature_count(&mars, FEATURE_VOLCANO) > 100);
        assert!(feature_count(&mars, FEATURE_CRATER) > 100);
        assert!(mean(&mars.ice) > 0.005);

        let mercury = OffworldMap::generate(7, OffworldKind::Mercury);
        assert!(feature_count(&mercury, FEATURE_CRATER) > 1000);

        let venus = OffworldMap::generate(7, OffworldKind::Venus);
        assert!(feature_count(&venus, FEATURE_VOLCANO) > 100);
        assert!(feature_count(&venus, FEATURE_RIDGE) > 100);

        let europa = OffworldMap::generate(7, OffworldKind::Europa);
        assert!(feature_count(&europa, FEATURE_RIDGE) > 200);
        assert!(mean(&europa.ice) > 0.5);

        let titan = OffworldMap::generate(7, OffworldKind::Titan);
        assert!(feature_count(&titan, FEATURE_DUNE) > 500);
        assert!(
            feature_count(&titan, FEATURE_SEA) > 100,
            "titan seas {}",
            feature_count(&titan, FEATURE_SEA)
        );

        let io = OffworldMap::generate(7, OffworldKind::Io);
        assert!(feature_count(&io, FEATURE_VOLCANO) > 500);
        assert!(mean(&io.lava) > 0.02);
    }

    #[test]
    fn offworld_texture_budget_is_bounded() {
        assert_eq!(OFFWORLD_TEX_BYTES, 800 * 400 * 4);
        assert!(OFFWORLD_TEX_BYTES <= 2 * 1024 * 1024);

        for kind in ALL_OFFWORLD_KINDS {
            let map = OffworldMap::generate(42, kind);
            let rgba = map.render_rgba(0.5);
            assert_eq!(
                rgba.len(),
                OFFWORLD_TEX_BYTES,
                "{} texture must stay at the fixed budget",
                kind.name()
            );
            assert_eq!(rgba.len() % 4, 0);
            assert!(
                rgba.chunks_exact(4).all(|p| p[3] == 255),
                "{} texture must be opaque",
                kind.name()
            );
            assert!(map.landing_sites.len() <= 6);
            assert!(map.resources.len() <= 24);
            for site in map.landing_sites.iter().chain(map.resources.iter()) {
                assert!(site.x >= 0.0 && site.x < OFFWORLD_W as f32);
                assert!(site.y >= 0.0 && site.y < OFFWORLD_H as f32);
                assert!((0.0..=1.0).contains(&site.quality));
            }

            // Compact terrain state, excluding the fixed texture itself.
            let state_bytes = map.elevation.len() * 4
                + map.hillshade.len() * 4
                + map.temperature.len() * 4
                + map.ice.len() * 4
                + map.ore.len() * 4
                + map.lava.len() * 4
                + map.feature.len()
                + map.landing_sites.len() * 12
                + map.resources.len() * 12;
            assert!(
                state_bytes <= 3 * 1024 * 1024,
                "{} terrain state too large: {} bytes",
                kind.name(),
                state_bytes
            );
        }
    }

    #[test]
    fn offworld_atmospheres_and_ice_read_correctly() {
        let venus = OffworldMap::generate(17, OffworldKind::Venus);
        let titan = OffworldMap::generate(17, OffworldKind::Titan);
        let moon = OffworldMap::generate(17, OffworldKind::Moon);
        assert!(mean(&venus.cloud) > 0.35, "Venus needs a cloud deck");
        assert!(mean(&titan.cloud) > 0.15, "Titan needs its haze");
        assert!(mean(&moon.cloud) < 0.01, "airless Moon has no clouds");

        // Polar ice is concentrated at the caps, not smeared equatorially.
        let mars = OffworldMap::generate(17, OffworldKind::Mars);
        let cap_rows = 20;
        let cap: f32 = (0..cap_rows)
            .map(|y| {
                let row = y * OFFWORLD_W;
                mean(&mars.ice[row..row + OFFWORLD_W])
            })
            .sum::<f32>()
            / cap_rows as f32;
        let mid = OFFWORLD_H / 2 * OFFWORLD_W;
        let equator = mean(&mars.ice[mid..mid + OFFWORLD_W]);
        assert!(cap > equator * 3.0, "Mars caps {cap:.2} vs equator {equator:.2}");
    }

    #[test]
    fn offworld_terraforming_stages_change_art() {
        assert_eq!(OffworldMap::terraform_stage(0.0), TerraformStage::Barren);
        assert_eq!(
            OffworldMap::terraform_stage(0.25),
            TerraformStage::Outpost
        );
        assert_eq!(
            OffworldMap::terraform_stage(0.5),
            TerraformStage::Hydrosphere
        );
        assert_eq!(
            OffworldMap::terraform_stage(0.9),
            TerraformStage::Biosphere
        );

        let mars = OffworldMap::generate(9, OffworldKind::Mars);
        let barren = mars.render_rgba(0.0);
        let hydro = mars.render_rgba(0.55);
        let living = mars.render_rgba(1.0);
        assert!(mean_abs_diff(&barren, &hydro) > 2.0);
        assert!(mean_abs_diff(&hydro, &living) > 2.0);

        // Lighting is deterministic but can be varied for day/night previews.
        let lit_a = mars.render_rgba_lit(0.4, 0.2);
        let lit_b = mars.render_rgba_lit(0.4, 0.2);
        let lit_c = mars.render_rgba_lit(0.4, 2.4);
        assert_eq!(lit_a, lit_b);
        assert!(mean_abs_diff(&lit_a, &lit_c) > 0.2);
    }

    #[test]
    fn offworld_overlays_are_deterministic_and_distinct() {
        let ion = OffworldMap::generate(31, OffworldKind::Io);
        let natural = ion.render_rgba(0.2);
        let resources = ion.render_overlay_rgba(0.2, OffworldOverlay::Resources);
        let landings = ion.render_overlay_rgba(0.2, OffworldOverlay::LandingSites);
        let tectonics = ion.render_overlay_rgba(0.2, OffworldOverlay::Tectonics);

        assert_eq!(resources.len(), OFFWORLD_TEX_BYTES);
        assert_eq!(landings.len(), OFFWORLD_TEX_BYTES);
        assert_eq!(tectonics.len(), OFFWORLD_TEX_BYTES);
        assert!(mean_abs_diff(&natural, &resources) > 0.5);
        assert!(mean_abs_diff(&natural, &landings) > 0.05);
        assert!(mean_abs_diff(&natural, &tectonics) > 0.5);

        assert_eq!(
            resources,
            ion.render_overlay_rgba(0.2, OffworldOverlay::Resources)
        );
        assert_eq!(
            landings,
            ion.render_overlay_rgba(0.2, OffworldOverlay::LandingSites)
        );
    }
}

#[cfg(test)]
mod content_tests {
    use super::*;

    #[test]
    fn biome_tables_come_from_the_content_pack() {
        let content = crate::sim::defs::content();
        assert_eq!(content.biomes.len(), 11);
        for (ordinal, expected) in crate::sim::defs::REQUIRED_BIOMES.iter().enumerate() {
            let def = content.biome(ordinal).expect("biome entry");
            assert_eq!(def.key, *expected);
        }
        assert_eq!(Biome::Forest.carrying_capacity(), 1.0);
        assert_eq!(Biome::Forest.base_color(), [40, 116, 48]);
        assert_eq!(Biome::DeepOcean.name(), "Deep Ocean");
        assert!(Biome::ShallowWater.is_water());
        assert!(!Biome::Beach.is_water());
    }
}

#[cfg(test)]
mod terrain_art_tests {
    use super::*;
    use std::collections::HashSet;

    /// Build a varied but deterministic test world: mixed biomes, rolling
    /// elevation and varying moisture/biomass, so every detail path in
    /// `render_rgba` (borders, cliffs, tufts, canopy, rock, frost) is hit.
    fn varied_planet() -> Planet {
        let mut p = Planet::flat_test();
        for y in 0..GRID_H {
            for x in 0..GRID_W {
                let idx = y * GRID_W + x;
                p.biome[idx] = match ((x / 70) + (y / 45)) % 6 {
                    0 => Biome::Grassland,
                    1 => Biome::Forest,
                    2 => Biome::Desert,
                    3 => Biome::Mountain,
                    4 => Biome::Savanna,
                    _ => Biome::Tundra,
                };
                let fx = x as f32 / GRID_W as f32;
                let fy = y as f32 / GRID_H as f32;
                p.elevation[idx] =
                    0.46 + 0.30 * (fx * 9.0).sin() * (fy * 7.0).cos()
                        + 0.06 * (fx * 41.0).sin();
                p.moisture[idx] = 0.5 + 0.4 * (fx * 13.0 + fy * 5.0).sin();
                p.biomass[idx] = 0.4 + 0.5 * (fy * 11.0).cos().abs();
                p.hillshade[idx] = (1.0 + 0.22 * (fx * 17.0).sin() * (fy * 9.0).cos())
                    .clamp(0.65, 1.26);
            }
        }
        p
    }

    #[test]
    fn planet_biome_texture_is_deterministic_opaque_and_bounded() {
        let planet = varied_planet();
        let a = planet.render_rgba(0.0, 0.0, MapOverlay::Biome);
        let b = planet.render_rgba(0.0, 0.0, MapOverlay::Biome);

        assert_eq!(a.len(), TEX_W * TEX_H * 4, "texture budget must be fixed");
        assert_eq!(a, b, "same planet + parameters must render identically");
        assert!(
            a.chunks_exact(4).all(|px| px[3] == 255),
            "terrain texture must be fully opaque"
        );

        // A flat checkerboard would have a handful of biome colours. Sampling
        // the texture should show dozens: regional drift, micro detail, edge
        // dithering and cliff shading all contribute.
        let mut colours: HashSet<[u8; 3]> = HashSet::new();
        for i in (0..TEX_W * TEX_H).step_by(97) {
            let p = &a[i * 4..i * 4 + 3];
            colours.insert([p[0], p[1], p[2]]);
        }
        assert!(
            colours.len() > 96,
            "expected rich terrain variation, got {} sampled colours",
            colours.len()
        );

        // Relief must actually change brightness: a dark hillshade tile and a
        // light one with the same biome should not render identically.
        let mut dark = varied_planet();
        dark.hillshade[0] = 0.65;
        let mut light = varied_planet();
        light.hillshade[0] = 1.26;
        let d = dark.render_rgba(0.0, 0.0, MapOverlay::Biome);
        let l = light.render_rgba(0.0, 0.0, MapOverlay::Biome);
        assert_ne!(d[..16], l[..16], "hillshade must affect the first tile");
    }

    /// At deep zoom one tile is a 2x2 block of 25 px texels. Those four texels
    /// must not alternate like a checkerboard, and neighbouring tile blocks
    /// must vary gently. Values are compared on a uniform grassland world so
    /// only ground-period art is measured.
    #[test]
    fn close_zoom_ground_variation_is_bounded_and_deterministic() {
        let planet = Planet::flat_test();
        let a = planet.render_rgba(0.0, 0.0, MapOverlay::Biome);
        let b = planet.render_rgba(0.0, 0.0, MapOverlay::Biome);
        assert_eq!(a, b, "ground art must be deterministic frame to frame");

        // Within-tile spread: the 4 texels may carry tufts/pebbles, but the
        // block must stay visually coherent.
        let mut worst_tile = 0i32;
        let mut worst_spread = 0i32;
        for ty in (80..560).step_by(5) {
            for tx in (80..1200).step_by(5) {
                let mut lo = [255i32; 3];
                let mut hi = [0i32; 3];
                for sy in 0..TEX_SCALE {
                    for sx in 0..TEX_SCALE {
                        let p = (((ty * TEX_SCALE + sy) * TEX_W) + tx * TEX_SCALE + sx) * 4;
                        for (c, chan) in [p, p + 1, p + 2].into_iter().enumerate() {
                            lo[c] = lo[c].min(a[chan] as i32);
                            hi[c] = hi[c].max(a[chan] as i32);
                        }
                    }
                }
                let spread = (0..3).map(|c| hi[c] - lo[c]).max().unwrap();
                if spread > worst_spread {
                    worst_spread = spread;
                    worst_tile = (ty * GRID_W + tx) as i32;
                }
            }
        }
        assert!(
            worst_spread <= 16,
            "2x2 ground block alternates by {worst_spread} (tile {worst_tile})"
        );

        // Neighbouring tile means must stay close: a per-tile hash checker
        // would show a large jump here.
        let tile_mean = |tx: usize, ty: usize| -> [f32; 3] {
            let mut sum = [0.0f32; 3];
            for sy in 0..TEX_SCALE {
                for sx in 0..TEX_SCALE {
                    let p = (((ty * TEX_SCALE + sy) * TEX_W) + tx * TEX_SCALE + sx) * 4;
                    sum[0] += a[p] as f32;
                    sum[1] += a[p + 1] as f32;
                    sum[2] += a[p + 2] as f32;
                }
            }
            [
                sum[0] / 4.0,
                sum[1] / 4.0,
                sum[2] / 4.0,
            ]
        };
        let mut worst_step = 0.0f32;
        for ty in (80..560).step_by(9) {
            for tx in (80..1200).step_by(9) {
                let here = tile_mean(tx, ty);
                let right = tile_mean(tx + 1, ty);
                let down = tile_mean(tx, ty + 1);
                for other in [right, down] {
                    let step = (0..3)
                        .map(|c| (here[c] - other[c]).abs())
                        .fold(0.0f32, f32::max);
                    worst_step = worst_step.max(step);
                }
            }
        }
        assert!(
            worst_step <= 14.0,
            "adjacent 2x2 ground blocks jump by {worst_step:.1} channel units"
        );
    }

    /// Night keeps a readable ambient floor and stays neutral-warm instead of
    /// becoming a cold blue wash.
    #[test]
    fn night_tint_stays_readable_and_warm() {
        let planet = Planet::flat_test();
        let day = planet.render_rgba(0.0, 0.0, MapOverlay::Biome);
        let night = planet.render_rgba(0.0, 1.0, MapOverlay::Biome);

        let mean = |img: &[u8], c: usize| -> f32 {
            let mut sum = 0.0f64;
            let mut n = 0usize;
            for px in img.chunks_exact(4) {
                sum += px[c] as f64;
                n += 1;
            }
            (sum / n as f64) as f32
        };
        let lum = |img: &[u8]| (mean(img, 0) + mean(img, 1) + mean(img, 2)) / 3.0;
        let day_lum = lum(&day);
        let night_lum = lum(&night);

        assert!(
            night_lum >= day_lum * 0.45,
            "night is too dark to read (day {day_lum:.1}, night {night_lum:.1})"
        );
        assert!(
            night_lum <= day_lum * 0.85,
            "night is not dark enough to read as night (day {day_lum:.1}, night {night_lum:.1})"
        );

        // Warm lift: red survives relatively more than blue, so the dusk
        // grade is not a cold cast.
        let day_ratio = mean(&day, 0) / mean(&day, 2).max(1.0);
        let night_ratio = mean(&night, 0) / mean(&night, 2).max(1.0);
        assert!(
            night_ratio > day_ratio * 1.03,
            "night tint is not warm/neutral (day r/b {day_ratio:.3}, night r/b {night_ratio:.3})"
        );
    }

    /// The cached bake + cheap relight must be pixel-identical to the old
    /// single-pass render, otherwise the surface would visibly change when a
    /// citizen zooms or the overlay is toggled.
    #[test]
    fn split_day_night_light_matches_full_render() {
        let planet = varied_planet();
        for (angle, dn) in [(0.0_f64, 1.0_f32), (1.3, 0.65), (4.2, 0.0)] {
            let full = planet.render_rgba(angle, dn, MapOverlay::Biome);
            let mut base = vec![0u8; full.len()];
            planet.render_rgba_into(0.0, 0.0, MapOverlay::Biome, &mut base);
            let mut lit = vec![0u8; full.len()];
            Planet::apply_day_night_light(&base, &mut lit, angle, dn);
            assert_eq!(full, lit, "relight diverged at angle {angle} dn {dn}");
        }
    }

    /// In-place bake reuses its buffer and reproduces the allocating wrapper.
    #[test]
    fn render_rgba_into_reuses_and_matches() {
        let planet = varied_planet();
        let expected = planet.render_rgba(2.0, 0.5, MapOverlay::Biome);
        let mut buf = vec![0u8; expected.len()];
        planet.render_rgba_into(2.0, 0.5, MapOverlay::Biome, &mut buf);
        assert_eq!(expected, buf);
        let ptr = buf.as_ptr();
        planet.render_rgba_into(3.0, 0.2, MapOverlay::Biome, &mut buf);
        assert_eq!(buf.as_ptr(), ptr, "buffer must not be reallocated");
    }

    /// Manual probe for the TEX_SCALE decision. Run with:
    /// `cargo test --release bench_ground_render_cost -- --ignored --nocapture`
    #[test]
    #[ignore = "manual perf probe; prints render_rgba cost"]
    fn bench_ground_render_cost() {
        let planet = varied_planet();
        let frames = 5;
        let start = std::time::Instant::now();
        let mut sink = 0usize;
        for i in 0..frames {
            sink += planet.render_rgba(i as f64, 1.0, MapOverlay::Biome)[0] as usize;
        }
        let ms = start.elapsed().as_secs_f64() * 1000.0 / frames as f64;
        println!(
            "render_rgba: {ms:.2} ms/frame at TEX_SCALE={TEX_SCALE}, {:.1} MB RGBA, sink={sink}",
            (TEX_W * TEX_H * 4) as f64 / 1_000_000.0
        );
    }
}

