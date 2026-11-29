//! 2.5D terrain rendering foundation.
//!
//! The simulation remains a top-down tile world; this module adds the small
//! amount of geometry needed to present each tile as an extruded **column**:
//!
//! * a top surface whose brightness follows the local slope and sun direction,
//! * south/east side walls whose class (slope, cliff, shoreline) follows the
//!   height difference to the neighbour tile,
//! * one deterministic depth key shared by terrain walls, vegetation,
//!   buildings, agents and props, so everything is painted back-to-front on
//!   the same ground-contact line,
//! * continuous LOD tiers (planet -> continent -> region -> settlement ->
//!   building -> room) with hard budgets on columns and draw calls.
//!
//! Nothing here rewrites the isometric projection: the world keeps its existing
//! orthographic top-down camera. Columns are extruded *inside* the existing
//! tile footprint, so `Planet` and `WorldMap` remain the source of truth.
//!
//! [`HeightClass`] is a terrain-shape classification, [`ReliefClass`] describes
//! the shape relative to the four neighbours, and [`SideKind`] classifies the
//! south/east wall that is actually visible from the camera.

// The public surface is a small rendering foundation: several accessors are
// exercised by tests and reserved for future camera tiers, so not every entry
// point has a live call site in the current binary yet.
#![allow(dead_code)]

use crate::sim::planet::{Biome, Planet, GRID_H, GRID_W};
use crate::sim::world_map::ZoomTier;

// ---------------------------------------------------------------------------
// Tunables
// ---------------------------------------------------------------------------

/// Elevation at or below which the planet generator treats a tile as water.
pub const SEA_LEVEL: f32 = 0.44;
/// Upper edge of the beach band, matching `planet::classify_biome`.
pub const BEACH_LEVEL: f32 = 0.462;
/// Deep-water cutoff used by `planet::classify_biome`.
pub const DEEP_WATER_LEVEL: f32 = 0.36;
/// Elevation at which terrain becomes bare rock / snow.
pub const PEAK_LEVEL: f32 = 0.80;
/// Elevation at which high, flat terrain becomes a plateau.
pub const PLATEAU_LEVEL: f32 = 0.62;
/// Minimum elevation drop painted as a slope wall.
pub const SLOPE_DROP: f32 = 0.025;
/// Minimum elevation drop painted as a cliff wall.
pub const CLIFF_DROP: f32 = 0.09;
/// How many world tiles of depth a full 0..1 elevation range contributes to
/// the Y-sort key.  Small, because the camera is still top-down.
pub const Y_HEIGHT_SCALE: f32 = 6.0;
/// Fixed-point scale for deterministic float-free sort keys (1/1024 tile).
const Y_DEPTH_SCALE: f32 = 1024.0;

// ---------------------------------------------------------------------------
// Height and relief classification
// ---------------------------------------------------------------------------

/// Broad altitude band of a tile. Water bands mirror the biome generator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HeightClass {
    DeepWater,
    ShallowWater,
    Beach,
    Lowland,
    Hill,
    Plateau,
    Peak,
}

impl HeightClass {
    pub const fn is_water(self) -> bool {
        matches!(self, Self::DeepWater | Self::ShallowWater)
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::DeepWater => "Deep Water",
            Self::ShallowWater => "Shallow Water",
            Self::Beach => "Beach",
            Self::Lowland => "Lowland",
            Self::Hill => "Hill",
            Self::Plateau => "Plateau",
            Self::Peak => "Peak",
        }
    }

    /// Multiplier applied to a terrain top colour before the sun term.
    pub const fn tint(self) -> f32 {
        match self {
            Self::DeepWater => 0.72,
            Self::ShallowWater => 0.88,
            Self::Beach => 1.08,
            Self::Lowland => 1.0,
            Self::Hill => 0.98,
            Self::Plateau => 1.04,
            Self::Peak => 1.14,
        }
    }
}

/// Shape of a tile relative to its four cardinal neighbours.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReliefClass {
    /// Low ground surrounded by higher ground.
    Valley,
    /// Flat or gently varying ground.
    Plain,
    /// Ground that falls away toward at least one neighbour.
    Slope,
    /// High ground that is flat in all four directions.
    Plateau,
    /// Ground that drops sharply toward at least one neighbour.
    Cliff,
}

impl ReliefClass {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Valley => "Valley",
            Self::Plain => "Plain",
            Self::Slope => "Slope",
            Self::Plateau => "Plateau",
            Self::Cliff => "Cliff",
        }
    }
}

/// Classify a tile from elevation, biome and temperature.
///
/// This is deliberately a pure function so the rules can be unit-tested
/// without generating a planet. It agrees with `planet::classify_biome` at the
/// water/beach/peak boundaries.
pub fn classify_height(elev: f32, biome: Biome, temp_c: f32) -> HeightClass {
    if elev < DEEP_WATER_LEVEL {
        HeightClass::DeepWater
    } else if elev < SEA_LEVEL {
        HeightClass::ShallowWater
    } else if elev < BEACH_LEVEL {
        HeightClass::Beach
    } else if elev >= PEAK_LEVEL
        || biome == Biome::SnowPeak
        || (elev >= 0.72 && temp_c <= -4.0)
    {
        HeightClass::Peak
    } else if elev >= PLATEAU_LEVEL || biome == Biome::Mountain {
        HeightClass::Plateau
    } else if elev >= 0.52 {
        HeightClass::Hill
    } else {
        HeightClass::Lowland
    }
}

/// Classify relief from the tile height and its four cardinal neighbours.
///
/// The rule order is intentional: a cliff wins over a valley, a valley wins
/// over a plateau, and a plateau wins over an ordinary slope. This prevents a
/// high flat tile next to one steep edge from being labelled "plateau" when in
/// fact the camera sees a cliff.
pub fn classify_relief(elev: f32, south: f32, east: f32, north: f32, west: f32) -> ReliefClass {
    let neighbours = [south, east, north, west];
    let max_drop = elev - neighbours.iter().copied().fold(f32::INFINITY, f32::min);
    let max_rise = neighbours.iter().copied().fold(f32::NEG_INFINITY, f32::max) - elev;

    if max_drop >= CLIFF_DROP {
        ReliefClass::Cliff
    } else if max_rise >= CLIFF_DROP {
        ReliefClass::Valley
    } else if elev >= PLATEAU_LEVEL && max_drop < SLOPE_DROP && max_rise < SLOPE_DROP {
        ReliefClass::Plateau
    } else if max_rise >= SLOPE_DROP && elev < 0.58 {
        ReliefClass::Valley
    } else if max_drop >= SLOPE_DROP {
        ReliefClass::Slope
    } else if max_rise >= SLOPE_DROP {
        ReliefClass::Valley
    } else {
        ReliefClass::Plain
    }
}

// ---------------------------------------------------------------------------
// Sun and visible side walls
// ---------------------------------------------------------------------------

/// Which vertical wall of a column the camera can see in this projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WallDir {
    South,
    East,
}

impl WallDir {
    /// Outward normal in screen space (x east, y south).
    pub const fn normal(self) -> [f32; 2] {
        match self {
            Self::South => [0.0, 1.0],
            Self::East => [1.0, 0.0],
        }
    }
}

/// Classification of one visible side wall.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SideKind {
    /// No meaningful height difference.
    None,
    /// A gentle elevation drop.
    Slope,
    /// A sharp elevation drop.
    Cliff,
    /// A land/water boundary.
    Shoreline,
    /// Both tiles are under water; the wall is not visible.
    Submerged,
}

impl SideKind {
    pub const fn is_visible(self) -> bool {
        matches!(self, Self::Slope | Self::Cliff | Self::Shoreline)
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Slope => "Slope",
            Self::Cliff => "Cliff",
            Self::Shoreline => "Shoreline",
            Self::Submerged => "Submerged",
        }
    }
}

/// A visible wall on the south or east edge of a column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainSide {
    pub kind: SideKind,
    /// Positive when this column stands above the neighbour, so the wall is
    /// exposed to the camera. Negative values mean the neighbour occludes it.
    pub drop: f32,
    pub exposed: bool,
    /// 0.35..1.0 lighting factor for the wall.
    pub light: f32,
}

impl TerrainSide {
    pub const NONE: Self = Self {
        kind: SideKind::None,
        drop: 0.0,
        exposed: false,
        light: 0.45,
    };
}

/// Directional sunlight in screen space. `dir` points *toward* the sun.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SunLight {
    pub dir: [f32; 2],
    /// 0.0 (night) .. 1.0 (full day).
    pub intensity: f32,
}

impl SunLight {
    pub const DEFAULT: Self = Self {
        // North-west sun, the classic relief-lighting convention.
        dir: [-0.707_106_8, -0.707_106_8],
        intensity: 1.0,
    };

    /// Sun direction around the horizon: 0 = east, PI/2 = south (screen Y
    /// points down), PI = west, 3PI/2 = north.
    pub fn from_angle(angle: f32) -> Self {
        let (sin, cos) = angle.sin_cos();
        Self {
            dir: [cos, sin],
            intensity: 1.0,
        }
    }

    pub fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity.clamp(0.0, 1.0);
        self
    }

    /// Ambient + direct light on a vertical wall with the given normal.
    pub fn wall_light(self, dir: WallDir) -> f32 {
        let n = dir.normal();
        let ndotl = (n[0] * self.dir[0] + n[1] * self.dir[1]).max(0.0);
        let day = 0.42 + 0.58 * ndotl;
        0.42 + (day - 0.42) * self.intensity
    }

    /// Light on a sloped top surface given elevation gradients (east-west,
    /// south-north). Flat ground resolves to the neutral 0.78 factor.
    pub fn top_light(self, grad_x: f32, grad_y: f32) -> f32 {
        const SLOPE_GAIN: f32 = 6.0;
        let nx = -grad_x * SLOPE_GAIN;
        let ny = -grad_y * SLOPE_GAIN;
        let len = (nx * nx + ny * ny + 1.0).sqrt();
        let ndotl = ((nx * self.dir[0] + ny * self.dir[1]) / len).clamp(-1.0, 1.0);
        let day = 0.78 + 0.30 * ndotl;
        0.78 + (day - 0.78) * self.intensity
    }
}

impl Default for SunLight {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Classify the south/east wall between two tiles.
pub fn classify_side(
    self_height: f32,
    other_height: f32,
    self_water: bool,
    other_water: bool,
    sun: SunLight,
    dir: WallDir,
) -> TerrainSide {
    let drop = self_height - other_height;
    let kind = if self_water && other_water {
        SideKind::Submerged
    } else if self_water != other_water {
        SideKind::Shoreline
    } else if drop >= CLIFF_DROP {
        SideKind::Cliff
    } else if drop.abs() >= SLOPE_DROP {
        SideKind::Slope
    } else {
        SideKind::None
    };
    let exposed = !self_water && drop > 0.004 && kind.is_visible();
    TerrainSide {
        kind,
        drop,
        exposed,
        light: sun.wall_light(dir),
    }
}

// ---------------------------------------------------------------------------
// Columns
// ---------------------------------------------------------------------------

/// Fully sampled presentation data for one tile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainColumn {
    pub x: usize,
    pub y: usize,
    pub height: f32,
    pub height_class: HeightClass,
    pub relief: ReliefClass,
    pub south: TerrainSide,
    pub east: TerrainSide,
    /// 0.48..1.08 brightness multiplier for the top surface.
    pub top_light: f32,
}

impl TerrainColumn {
    /// True when the camera sees at least one extruded wall.
    pub fn has_walls(self) -> bool {
        self.south.exposed || self.east.exposed
    }
}

#[inline]
fn sample(x: usize, y: usize) -> usize {
    y * GRID_W + x
}

/// Sample one tile and its four neighbours from the authoritative `Planet`.
///
/// X wraps around the cylinder; Y clamps at the poles.
pub fn sample_column(planet: &Planet, x: usize, y: usize, sun: SunLight) -> TerrainColumn {
    let x = x % GRID_W;
    let y = y.min(GRID_H - 1);
    let idx = sample(x, y);
    let h = planet.elevation[idx];
    let biome = planet.biome[idx];
    let temp = planet.temp[idx];

    let east_x = (x + 1) % GRID_W;
    let west_x = (x + GRID_W - 1) % GRID_W;
    let south_y = (y + 1).min(GRID_H - 1);
    let north_y = y.saturating_sub(1);

    let h_e = planet.elevation[sample(east_x, y)];
    let h_w = planet.elevation[sample(west_x, y)];
    let h_s = planet.elevation[sample(x, south_y)];
    let h_n = planet.elevation[sample(x, north_y)];

    let self_water = biome.is_water();
    let south_water = planet.biome[sample(x, south_y)].is_water();
    let east_water = planet.biome[sample(east_x, y)].is_water();

    let height_class = classify_height(h, biome, temp);
    let relief = classify_relief(h, h_s, h_e, h_n, h_w);
    let south = classify_side(h, h_s, self_water, south_water, sun, WallDir::South);
    let east = classify_side(h, h_e, self_water, east_water, sun, WallDir::East);
    let top_light = sun.top_light(h_e - h_w, h_s - h_n) * height_class.tint();

    TerrainColumn {
        x,
        y,
        height: h,
        height_class,
        relief,
        south,
        east,
        top_light,
    }
}

// ---------------------------------------------------------------------------
// Unified depth ordering
// ---------------------------------------------------------------------------
//
// Every 2.5D drawable uses ONE key. Terrain side-walls, vegetation, structures,
// agents and props all live in the `DepthBand::World` band and are ordered
// purely by their ground-contact line: the screen Y of the object's south/front
// edge, shifted back by elevation. `WorldKind` only breaks *exact* contact-line
// ties, so a wall never paints over the structure that stands on its column.
//
// The app runs its renderers in a fixed pass order (terrain, vegetation,
// structures, actors). A pass that runs after another one re-paints any earlier
// geometry that is in front of the object it just drew, which yields the same
// pixels as one globally sorted list while keeping the per-pass LOD budgets.

/// Coarse painter bands. Lower values are painted first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum DepthBand {
    /// Bare ground texture.
    Ground = 0,
    /// Water surface.
    Water = 1,
    /// Sparse ground cover (grass tufts, rocks): flat decals.
    GroundDetail = 2,
    /// Contact shadows: always under the object that casts them.
    Shadow = 3,
    /// Terrain walls, vegetation, structures, agents and props. `depth`
    /// sorts this band back-to-front; it is the only band with 3D content.
    World = 4,
    /// Selection rings, labels, speech bubbles and markers.
    Overlay = 5,
    /// Rain, embers, haze.
    Weather = 6,
}

impl DepthBand {
    pub const ORDER: [DepthBand; 7] = [
        DepthBand::Ground,
        DepthBand::Water,
        DepthBand::GroundDetail,
        DepthBand::Shadow,
        DepthBand::World,
        DepthBand::Overlay,
        DepthBand::Weather,
    ];
}

/// Kind of world drawable. The rank is a *tie-break only*: it is applied after
/// the ground-contact depth, so it can never move an object in front of
/// something that is genuinely closer to the camera.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum WorldKind {
    /// A terrain side-wall. It is the column's vertical surface, i.e. below
    /// anything standing on the tile, so it paints first on a shared contact
    /// line.
    Wall = 0,
    /// Trees and shrubs rooted at the trunk/ground point.
    Vegetation = 1,
    /// Buildings keyed on the south edge of their footprint.
    Structure = 2,
    /// Citizens and animals keyed on their feet.
    Actor = 3,
    /// Carts, crates and other ground props keyed on their contact point.
    Prop = 4,
}

impl WorldKind {
    pub const fn rank(self) -> u8 {
        self as u8
    }

    /// Bits reserved for stable ids in [`DepthKey::tie`].
    const ID_BITS: u32 = 56;
    const ID_MASK: u64 = (1u64 << Self::ID_BITS) - 1;
}

/// Integer sort key for deterministic back-to-front drawing.
///
/// `depth` is `contact_y + elevation * Y_HEIGHT_SCALE` quantised to 1/1024
/// tile. Quantising before sorting removes platform-dependent float ordering,
/// including the ordering of `-0.0`, NaN and very close values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DepthKey {
    pub band: DepthBand,
    /// Fixed-point ground contact line; larger is closer to the camera.
    pub depth: i64,
    /// Stable tie-break: kind rank in the high byte, then a unique id.
    pub tie: u64,
}

impl DepthKey {
    /// True when `self` must be painted *after* `other`, i.e. `self` is in
    /// front of `other` and occludes it.
    ///
    /// Later render passes use this to decide which already-drawn geometry has
    /// to be re-painted over an object that was drawn just now.
    pub fn paints_after(self, other: Self) -> bool {
        self > other
    }

    /// Alias that reads better at occlusion call sites.
    pub fn occludes(self, other: Self) -> bool {
        self.paints_after(other)
    }

    /// Human-readable contact line in tiles (1/1024 tile precision).
    pub fn contact(self) -> f32 {
        self.depth as f32 / Y_DEPTH_SCALE
    }
}

/// Quantise a float to fixed point without ever producing NaN-dependent order.
#[inline]
fn fixed_depth(value: f32, scale: f32) -> i64 {
    if value.is_finite() {
        (value * scale).round() as i64
    } else {
        0
    }
}

/// Build the shared depth key for a world drawable standing on `contact_y`
/// (its south/front ground edge in tile units) at terrain `height` (0..1).
/// `tie` must be a stable unique id; it is masked to 56 bits.
pub fn world_key(kind: WorldKind, contact_y: f32, height: f32, tie: u64) -> DepthKey {
    let depth = contact_y + height.clamp(0.0, 2.0) * Y_HEIGHT_SCALE;
    DepthKey {
        band: DepthBand::World,
        depth: fixed_depth(depth, Y_DEPTH_SCALE),
        tie: ((kind.rank() as u64) << WorldKind::ID_BITS) | (tie & WorldKind::ID_MASK),
    }
}

/// Back-to-front sort of arbitrary drawables by their shared depth key.
pub fn sort_depth<T>(items: &mut [(DepthKey, T)]) {
    items.sort_by(|a, b| a.0.cmp(&b.0));
}

/// South/front ground-contact line of a south-facing terrain wall.
pub const fn south_wall_contact(tile_y: usize) -> f32 {
    tile_y as f32 + 1.0
}

/// Ground-contact line assigned to an east-facing terrain wall.
///
/// The east wall is the column's east *face*; objects standing on the column
/// are in front of it (west of the face) and must paint over it. Anchoring the
/// wall at the column's north edge keeps it behind every actor and structure
/// that shares the tile while still letting it occlude the column north of it.
pub const fn east_wall_contact(tile_y: usize) -> f32 {
    tile_y as f32
}

/// Shared depth key for one visible wall of a sampled column.
pub fn wall_key(col: &TerrainColumn, dir: WallDir) -> DepthKey {
    let contact = match dir {
        WallDir::South => south_wall_contact(col.y),
        WallDir::East => east_wall_contact(col.y),
    };
    let tile_id = (col.y as u64).wrapping_mul(GRID_W as u64) + col.x as u64;
    let id = tile_id.wrapping_mul(2) + u64::from(matches!(dir, WallDir::East));
    world_key(WorldKind::Wall, contact, col.height, id)
}

/// Cheap, sun-independent test used by the depth-repair pass: does this column
/// expose at least one wall to the camera? Mirrors [`classify_side`] without
/// sampling the lighting terms.
pub fn column_exposes_wall(planet: &Planet, x: usize, y: usize) -> bool {
    let x = x % GRID_W;
    let y = y.min(GRID_H - 1);
    let idx = sample(x, y);
    let h = planet.elevation[idx];
    let self_water = planet.biome[idx].is_water();
    let south_y = (y + 1).min(GRID_H - 1);
    let east_x = (x + 1) % GRID_W;
    let sun = SunLight::DEFAULT;
    let south = classify_side(
        h,
        planet.elevation[sample(x, south_y)],
        self_water,
        planet.biome[sample(x, south_y)].is_water(),
        sun,
        WallDir::South,
    );
    if south.exposed {
        return true;
    }
    classify_side(
        h,
        planet.elevation[sample(east_x, y)],
        self_water,
        planet.biome[sample(east_x, y)].is_water(),
        sun,
        WallDir::East,
    )
    .exposed
}

// ---------------------------------------------------------------------------
// Multi-scale LOD
// ---------------------------------------------------------------------------

/// Continuous presentation tiers. These map one-to-one onto the requested
/// camera ladder and onto the existing `world_map::ZoomTier`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TerrainLod {
    Planet,
    Continent,
    Region,
    Settlement,
    Building,
    Room,
}

impl TerrainLod {
    pub const ALL: [TerrainLod; 6] = [
        TerrainLod::Planet,
        TerrainLod::Continent,
        TerrainLod::Region,
        TerrainLod::Settlement,
        TerrainLod::Building,
        TerrainLod::Room,
    ];

    /// `zoom` is screen pixels per world tile, matching `earth_zoom`.
    pub fn from_zoom(zoom: f32) -> Self {
        if !zoom.is_finite() || zoom < 0.30 {
            Self::Planet
        } else if zoom < 0.90 {
            Self::Continent
        } else if zoom < 3.0 {
            Self::Region
        } else if zoom < 12.0 {
            Self::Settlement
        } else if zoom < 48.0 {
            Self::Building
        } else {
            Self::Room
        }
    }

    /// Representative zoom for HUD buttons and tests.
    pub const fn zoom(self) -> f32 {
        match self {
            Self::Planet => 0.15,
            Self::Continent => 0.6,
            Self::Region => 1.75,
            Self::Settlement => 8.0,
            Self::Building => 24.0,
            Self::Room => 96.0,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Planet => "Planet",
            Self::Continent => "Continent",
            Self::Region => "Region",
            Self::Settlement => "Settlement",
            Self::Building => "Building",
            Self::Room => "Room",
        }
    }

    /// Tiles between sampled columns. The base texture still covers skipped
    /// tiles, so coarse tiers stay visually continuous.
    pub const fn stride(self) -> usize {
        match self {
            Self::Planet => 16,
            Self::Continent => 8,
            Self::Region => 4,
            Self::Settlement => 2,
            Self::Building | Self::Room => 1,
        }
    }

    /// Whether extruded south/east walls are worth drawing at this scale.
    pub const fn draws_side_walls(self) -> bool {
        matches!(
            self,
            Self::Settlement | Self::Building | Self::Room
        )
    }

    /// Whether the top-surface light/shadow tint is drawn at all.
    pub const fn draws_top_tint(self) -> bool {
        !matches!(self, Self::Planet)
    }

    /// Hard cap on sampled columns per frame.
    pub const fn max_columns(self) -> usize {
        match self {
            Self::Planet => 256,
            Self::Continent => 512,
            Self::Region => 1024,
            Self::Settlement => 2048,
            Self::Building => 3072,
            Self::Room => 4096,
        }
    }

    /// Hard cap on painter draw calls. One top quad per column plus at most two
    /// side-wall quads.
    pub const fn max_draw_calls(self) -> usize {
        self.max_columns() * 3
    }

    /// Map onto the existing hierarchical streaming tier.
    pub const fn world_tier(self) -> ZoomTier {
        match self {
            Self::Planet | Self::Continent => ZoomTier::Planet,
            Self::Region => ZoomTier::Region,
            Self::Settlement => ZoomTier::Settlement,
            Self::Building => ZoomTier::Person,
            Self::Room => ZoomTier::Interior,
        }
    }

    pub const fn index(self) -> usize {
        match self {
            Self::Planet => 0,
            Self::Continent => 1,
            Self::Region => 2,
            Self::Settlement => 3,
            Self::Building => 4,
            Self::Room => 5,
        }
    }
}

/// Visible tile rectangle in whole tiles. `max_*` are exclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileView {
    pub min_x: usize,
    pub max_x: usize,
    pub min_y: usize,
    pub max_y: usize,
}

impl TileView {
    /// Clip a screen-space viewport to the map. X does not wrap here: the map
    /// texture is a single cylinder strip, so the visible window is contiguous.
    pub fn from_screen(
        map_left: f32,
        map_top: f32,
        zoom: f32,
        clip_left: f32,
        clip_top: f32,
        clip_right: f32,
        clip_bottom: f32,
    ) -> Option<Self> {
        if !zoom.is_finite() || zoom <= 0.0 {
            return None;
        }
        let x0 = ((clip_left - map_left) / zoom).floor() as i64;
        let x1 = ((clip_right - map_left) / zoom).ceil() as i64;
        let y0 = ((clip_top - map_top) / zoom).floor() as i64;
        let y1 = ((clip_bottom - map_top) / zoom).ceil() as i64;
        let min_x = x0.clamp(0, GRID_W as i64) as usize;
        let max_x = x1.clamp(0, GRID_W as i64) as usize;
        let min_y = y0.clamp(0, GRID_H as i64) as usize;
        let max_y = y1.clamp(0, GRID_H as i64) as usize;
        if min_x >= max_x || min_y >= max_y {
            return None;
        }
        Some(Self {
            min_x,
            max_x,
            min_y,
            max_y,
        })
    }

    pub const fn width(self) -> usize {
        self.max_x.saturating_sub(self.min_x)
    }

    pub const fn height(self) -> usize {
        self.max_y.saturating_sub(self.min_y)
    }
}

/// Bounded list of columns to draw for one frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnPlan {
    pub lod: TerrainLod,
    pub stride: usize,
    /// `(tile_x, tile_y)` pairs, row-major and deterministic.
    pub tiles: Vec<(usize, usize)>,
    /// Columns omitted by the hard cap.
    pub skipped: usize,
}

impl ColumnPlan {
    /// Upper bound on painter calls: one top quad per column, plus two walls
    /// when the tier enables them.
    pub fn estimated_draw_calls(&self) -> usize {
        let per = if self.lod.draws_side_walls() { 3 } else { 1 };
        self.tiles.len() * per
    }

    pub fn within_budget(&self) -> bool {
        self.tiles.len() <= self.lod.max_columns()
            && self.estimated_draw_calls() <= self.lod.max_draw_calls()
    }
}

/// Plan the columns for a viewport. Sampling starts at the tier stride and
/// doubles until the whole visible rectangle fits `lod.max_columns()`. The
/// result therefore covers the whole screen at a coarser density instead of
/// truncating the lower half of a large viewport. The returned list is
/// deterministic and bounded by the tier budget.
pub fn plan_columns(view: TileView, lod: TerrainLod) -> ColumnPlan {
    let max = lod.max_columns().max(1);
    let mut stride = lod.stride().max(1);
    let sampled_count = |s: usize| {
        let sx = (view.width() + s - 1) / s;
        let sy = (view.height() + s - 1) / s;
        sx.saturating_mul(sy)
    };
    while sampled_count(stride) > max && stride < 4096 {
        stride = stride.saturating_mul(2);
    }

    let mut tiles = Vec::with_capacity(sampled_count(stride).min(max));
    let mut total = 0usize;

    let mut y = view.min_y;
    while y < view.max_y {
        let mut x = view.min_x;
        while x < view.max_x {
            total += 1;
            if tiles.len() < max {
                tiles.push((x, y));
            }
            x += stride;
        }
        y += stride;
    }

    ColumnPlan {
        lod,
        stride,
        skipped: total.saturating_sub(tiles.len()),
        tiles,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn height_classification_boundaries() {
        assert_eq!(
            classify_height(0.10, Biome::DeepOcean, 20.0),
            HeightClass::DeepWater
        );
        assert_eq!(
            classify_height(0.40, Biome::ShallowWater, 20.0),
            HeightClass::ShallowWater
        );
        assert_eq!(
            classify_height(0.45, Biome::Beach, 24.0),
            HeightClass::Beach
        );
        assert_eq!(
            classify_height(0.48, Biome::Grassland, 18.0),
            HeightClass::Lowland
        );
        assert_eq!(
            classify_height(0.56, Biome::Forest, 16.0),
            HeightClass::Hill
        );
        assert_eq!(
            classify_height(0.66, Biome::Mountain, 4.0),
            HeightClass::Plateau
        );
        assert_eq!(
            classify_height(0.82, Biome::Mountain, -2.0),
            HeightClass::Peak
        );
        // Cold high ground is snow even before the absolute peak threshold.
        assert_eq!(
            classify_height(0.74, Biome::Taiga, -9.0),
            HeightClass::Peak
        );
        assert!(HeightClass::DeepWater.is_water());
        assert!(!HeightClass::Beach.is_water());
    }

    #[test]
    fn relief_classification_valley_slope_plateau_cliff() {
        // Flat surroundings.
        assert_eq!(
            classify_relief(0.50, 0.50, 0.50, 0.50, 0.50),
            ReliefClass::Plain
        );
        // Local depression below sloping neighbours.
        assert_eq!(
            classify_relief(0.50, 0.54, 0.55, 0.53, 0.54),
            ReliefClass::Valley
        );
        // Ground falling away to the south.
        assert_eq!(
            classify_relief(0.60, 0.56, 0.60, 0.60, 0.60),
            ReliefClass::Slope
        );
        // High and flat.
        assert_eq!(
            classify_relief(0.70, 0.70, 0.705, 0.70, 0.695),
            ReliefClass::Plateau
        );
        // Sharp drop wins over every other label.
        assert_eq!(
            classify_relief(0.72, 0.60, 0.72, 0.72, 0.72),
            ReliefClass::Cliff
        );
    }

    #[test]
    fn side_classification_slope_cliff_shoreline() {
        let sun = SunLight::DEFAULT;
        let flat = classify_side(0.50, 0.49, false, false, sun, WallDir::South);
        assert_eq!(flat.kind, SideKind::None);
        assert!(!flat.exposed);

        let slope = classify_side(0.56, 0.52, false, false, sun, WallDir::East);
        assert_eq!(slope.kind, SideKind::Slope);
        assert!(slope.exposed);
        assert!((slope.drop - 0.04).abs() < 1e-6);

        let cliff = classify_side(0.70, 0.58, false, false, sun, WallDir::South);
        assert_eq!(cliff.kind, SideKind::Cliff);
        assert!(cliff.exposed);

        // A higher neighbour occludes the wall, so nothing is extruded.
        let uphill = classify_side(0.50, 0.62, false, false, sun, WallDir::South);
        assert_eq!(uphill.kind, SideKind::Slope);
        assert!(!uphill.exposed);

        let shore = classify_side(0.50, 0.40, false, true, sun, WallDir::East);
        assert_eq!(shore.kind, SideKind::Shoreline);
        assert!(shore.exposed);

        let submerged = classify_side(0.35, 0.30, true, true, sun, WallDir::South);
        assert_eq!(submerged.kind, SideKind::Submerged);
        assert!(!submerged.exposed);
    }

    #[test]
    fn sun_direction_controls_wall_and_top_light() {
        // Sun in the east lights east walls, not south walls.
        let east_sun = SunLight::from_angle(0.0);
        assert!(east_sun.wall_light(WallDir::East) > east_sun.wall_light(WallDir::South));

        // Sun in the south lights south walls.
        let south_sun = SunLight::from_angle(std::f32::consts::FRAC_PI_2);
        assert!(south_sun.wall_light(WallDir::South) > south_sun.wall_light(WallDir::East));

        // A surface facing the eastern sun is brighter than one facing away.
        let toward = east_sun.top_light(-0.05, 0.0); // falls east, faces east
        let away = east_sun.top_light(0.05, 0.0); // rises east, faces west
        assert!(toward > away);

        // Night removes the directional bonus but keeps a readable ambient.
        let night = SunLight::DEFAULT.with_intensity(0.0);
        let a = night.wall_light(WallDir::South);
        let b = night.wall_light(WallDir::East);
        assert!((a - 0.42).abs() < 1e-5);
        assert!((a - b).abs() < 1e-5);
    }

    #[test]
    fn columns_sample_wrapping_and_consistent_sides() {
        let planet = Planet::flat_test();
        let sun = SunLight::DEFAULT;
        let col = sample_column(&planet, GRID_W, 3, sun);
        assert_eq!(col.x, 0);
        assert_eq!(col.y, 3);
        assert!((col.height - 0.5).abs() < 1e-6);
        assert_eq!(col.relief, ReliefClass::Plain);
        assert!(!col.has_walls());
        // Flat test planet: no shoreline, no cliffs.
        assert_eq!(col.south.kind, SideKind::None);
        assert_eq!(col.east.kind, SideKind::None);
    }

    #[test]
    fn depth_bands_move_from_ground_to_weather() {
        let order = DepthBand::ORDER;
        for pair in order.windows(2) {
            assert!(pair[0] < pair[1], "band order must be strictly increasing");
        }
        assert_eq!(DepthBand::Ground as u8, 0);
        assert_eq!(DepthBand::Water as u8, 1);
        assert_eq!(DepthBand::GroundDetail as u8, 2);
        assert_eq!(DepthBand::Shadow as u8, 3);
        assert_eq!(DepthBand::World as u8, 4);
        assert_eq!(DepthBand::Overlay as u8, 5);
        assert_eq!(DepthBand::Weather as u8, 6);
        // Shadows are ground decals: they must never cover a world object.
        assert!(DepthBand::Shadow < DepthBand::World);
        // A world object is always under its own selection ring / label.
        assert!(DepthBand::World < DepthBand::Overlay);
        assert_eq!(world_key(WorldKind::Actor, 1.0, 0.5, 1).band, DepthBand::World);
    }

    #[test]
    fn world_kind_only_breaks_exact_contact_ties() {
        // Same contact line and height: wall < vegetation < structure < actor
        // < prop, so a wall stays under the structure standing on its column.
        let wall = world_key(WorldKind::Wall, 20.0, 0.5, 1);
        let tree = world_key(WorldKind::Vegetation, 20.0, 0.5, 1);
        let building = world_key(WorldKind::Structure, 20.0, 0.5, 1);
        let actor = world_key(WorldKind::Actor, 20.0, 0.5, 1);
        let prop = world_key(WorldKind::Prop, 20.0, 0.5, 1);
        assert!(wall < tree && tree < building && building < actor && actor < prop);

        // Real depth always wins over the kind rank.
        let far_actor = world_key(WorldKind::Actor, 19.0, 0.5, 1);
        let near_wall = world_key(WorldKind::Wall, 21.0, 0.5, 1);
        assert!(far_actor < near_wall);
        assert!(near_wall.occludes(far_actor));
        assert!(!far_actor.occludes(near_wall));

        // Ids only break ties between objects of the same kind.
        let a = world_key(WorldKind::Structure, 20.0, 0.5, 7);
        let b = world_key(WorldKind::Structure, 20.0, 0.5, 3);
        assert!(b < a);
    }

    #[test]
    fn wall_sorts_between_citizens_behind_and_in_front() {
        let col = TerrainColumn {
            x: 10,
            y: 10,
            height: 0.5,
            height_class: HeightClass::Lowland,
            relief: ReliefClass::Slope,
            south: TerrainSide {
                kind: SideKind::Cliff,
                drop: 0.2,
                exposed: true,
                light: 0.7,
            },
            east: TerrainSide::NONE,
            top_light: 1.0,
        };
        let wall = wall_key(&col, WallDir::South);
        // The wall base is the column's south edge (tile 11).
        assert!((wall.contact() - (11.0 + 0.5 * Y_HEIGHT_SCALE)).abs() < 0.01);

        // A citizen still inside the column, north of the wall base, is behind
        // the wall and must be occluded by it.
        let behind = world_key(WorldKind::Actor, 10.4, 0.5, 7);
        assert!(wall.occludes(behind));
        assert!(!behind.occludes(wall));

        // A citizen on the next row (south of the base) is in front and draws
        // over the wall.
        let front = world_key(WorldKind::Actor, 11.4, 0.5, 8);
        assert!(front.occludes(wall));
        assert!(!wall.occludes(front));

        // The east wall belongs to the column's east face: everything standing
        // on the column stays in front of it.
        let east = wall_key(&col, WallDir::East);
        assert_eq!(east.depth, world_key(WorldKind::Wall, 10.0, 0.5, 0).depth);
        assert!(behind.occludes(east));
    }

    #[test]
    fn building_south_edge_is_its_contact_line() {
        // Footprint y=9, h=2 => contact line 11, shared with the wall base of
        // the tile row above. The building paints after the wall (it stands on
        // the column) but before a citizen south of it.
        let wall = world_key(WorldKind::Wall, 11.0, 0.5, 1);
        let building = world_key(WorldKind::Structure, 9.0 + 2.0, 0.5, 42);
        assert!(building.occludes(wall));
        assert!(building.occludes(world_key(WorldKind::Actor, 10.6, 0.5, 5)));
        assert!(world_key(WorldKind::Actor, 11.4, 0.5, 5).occludes(building));
    }

    #[test]
    fn column_exposure_matches_sampled_walls() {
        let mut planet = Planet::flat_test();
        assert!(!column_exposes_wall(&planet, 5, 5));
        // Drop the southern neighbour: the column now has a visible cliff wall.
        let south = 6 * GRID_W + 5;
        planet.elevation[south] = 0.30;
        assert!(column_exposes_wall(&planet, 5, 5));
        let col = sample_column(&planet, 5, 5, SunLight::DEFAULT);
        assert!(col.has_walls());
        assert!(col.south.exposed);

        // North-facing (higher neighbour) never exposes a wall.
        let mut uphill = Planet::flat_test();
        uphill.elevation[south] = 0.70;
        assert!(!column_exposes_wall(&uphill, 5, 5));
    }

    #[test]
    fn depth_sort_is_deterministic_and_tie_breaks_by_id() {
        let mut items = vec![
            (world_key(WorldKind::Actor, 10.0, 0.2, 7), "a"),
            (world_key(WorldKind::Actor, 10.0, 0.2, 3), "b"),
            (world_key(WorldKind::Actor, 9.0, 0.5, 9), "c"),
            (world_key(WorldKind::Wall, 11.0, 0.9, 1), "d"),
            (world_key(WorldKind::Actor, 10.0, 0.2, 5), "e"),
        ];
        sort_depth(&mut items);
        let first: Vec<_> = items.iter().map(|(_, v)| *v).collect();
        // Contact lines sort first: the same-row actors tie on depth and are
        // resolved by id, the higher actor c is further back, and the wall is
        // closest to the camera.
        assert_eq!(first, vec!["b", "e", "a", "c", "d"]);

        for _ in 0..8 {
            items.reverse();
            sort_depth(&mut items);
            let again: Vec<_> = items.iter().map(|(_, v)| *v).collect();
            assert_eq!(again, first);
        }
    }

    #[test]
    fn depth_sort_uses_terrain_height() {
        let low = world_key(WorldKind::Structure, 20.0, 0.2, 1);
        let high = world_key(WorldKind::Structure, 20.0, 0.9, 2);
        assert!(
            high.depth > low.depth,
            "higher ground should sort behind/after lower ground at the same tile row"
        );
        // A lower object far enough south still paints after a high object.
        let south_low = world_key(WorldKind::Structure, 30.0, 0.2, 3);
        assert!(south_low > high);
    }

    #[test]
    fn lod_ladder_is_monotonic() {
        let tiers = TerrainLod::ALL;
        for (i, tier) in tiers.iter().enumerate() {
            assert_eq!(tier.index(), i);
            assert_eq!(TerrainLod::from_zoom(tier.zoom()), *tier);
        }
        for pair in tiers.windows(2) {
            assert!(
                pair[1].stride() <= pair[0].stride(),
                "stride must shrink as we zoom in"
            );
            assert!(
                pair[1].max_columns() >= pair[0].max_columns(),
                "column budget must grow as we zoom in"
            );
            assert!(pair[0].zoom() < pair[1].zoom());
        }
        assert!(!TerrainLod::Planet.draws_side_walls());
        assert!(!TerrainLod::Region.draws_side_walls());
        assert!(TerrainLod::Settlement.draws_side_walls());
        assert!(TerrainLod::Room.draws_side_walls());

        // Mapping onto the existing streaming tiers.
        assert_eq!(TerrainLod::Planet.world_tier(), ZoomTier::Planet);
        assert_eq!(TerrainLod::Continent.world_tier(), ZoomTier::Planet);
        assert_eq!(TerrainLod::Region.world_tier(), ZoomTier::Region);
        assert_eq!(TerrainLod::Settlement.world_tier(), ZoomTier::Settlement);
        assert_eq!(TerrainLod::Building.world_tier(), ZoomTier::Person);
        assert_eq!(TerrainLod::Room.world_tier(), ZoomTier::Interior);
    }

    #[test]
    fn lod_plans_respect_hard_budgets() {
        let huge = TileView {
            min_x: 0,
            max_x: GRID_W,
            min_y: 0,
            max_y: GRID_H,
        };
        for tier in TerrainLod::ALL {
            let plan = plan_columns(huge, tier);
            assert!(
                plan.stride >= tier.stride(),
                "adaptive stride must not sample finer than the tier"
            );
            assert_eq!(plan.stride % tier.stride(), 0);
            assert!(plan.tiles.len() <= tier.max_columns());
            assert!(plan.estimated_draw_calls() <= tier.max_draw_calls());
            assert!(plan.within_budget());
            // Adaptive stride covers the full viewport instead of truncating.
            assert_eq!(plan.skipped, 0);
            for &(x, y) in &plan.tiles {
                assert_eq!((x - huge.min_x) % plan.stride, 0);
                assert_eq!((y - huge.min_y) % plan.stride, 0);
            }
            // The plan is deterministic.
            assert_eq!(plan_columns(huge, tier), plan);
        }
    }

    #[test]
    fn lod_budget_bounds_a_realistic_viewport() {
        // ~1600x900 window at settlement zoom sees roughly 200x112 tiles.
        let view = TileView::from_screen(
            0.0,
            0.0,
            8.0,
            0.0,
            0.0,
            1600.0,
            900.0,
        )
        .expect("viewport must intersect the map");
        let plan = plan_columns(view, TerrainLod::Settlement);
        assert!(plan.tiles.len() <= TerrainLod::Settlement.max_columns());
        assert!(plan.within_budget());
        // A 200x112-tile viewport does not fit at stride 2, so the planner
        // coarsens instead of leaving the bottom of the screen undetailed.
        assert!(plan.stride > TerrainLod::Settlement.stride());
        assert_eq!(plan.skipped, 0);

        // Off-map viewport yields no work.
        assert!(TileView::from_screen(0.0, 0.0, 8.0, -5000.0, 0.0, -4000.0, 10.0).is_none());
    }

    #[test]
    fn fixed_point_keys_are_nan_safe() {
        let a = world_key(WorldKind::Actor, f32::NAN, f32::INFINITY, 0);
        let b = world_key(WorldKind::Actor, 0.0, 0.0, 0);
        assert_eq!(a.depth, 0);
        assert_eq!(b.depth, 0);
        // Sorting must not panic on non-finite inputs.
        let mut items = vec![(a, 1), (b, 2)];
        sort_depth(&mut items);
        assert_eq!(items.len(), 2);
    }
}

