use crate::sim::beings::{walk_frame_from_phase, BeingsWorld};
use crate::ui::actor_anim::{
    citizen_view, herd_render_offset, wildlife_age_scale, wildlife_desired_pose,
    wildlife_pose_frame, CitizenAnimInput, CitizenPose, Facing4, PoseStabilizer, PoseView,
    WildlifeAnimInput, WildlifePose, WildlifePoseStabilizer,
};
use crate::sim::civilization::{
    Building, BuildingKind, CitizenRole, CivilizationSystem, CultureStyle, FurnitureKind,
    IndoorActivity, PublicEventKind, Room, RoomKind, TechEra, Tribe,
};
use crate::sim::combat_vfx::{vfx_unit, CombatEffectKind, CombatVfxWorld};
use crate::sim::courtship::{
    dance_lean, dance_orbit, heart_pulse, seed_unit, BirthFlash, CourtingPair, CourtshipPose,
    CourtshipSystem, PairKind,
};
use crate::sim::espionage::SpyState;
use crate::sim::family::PregnancyRegistry;
use crate::sim::fauna::{Carcass, CarcassStage, FaunaState, FaunaWorld, Species};
use crate::sim::hazards::HazardsSystem;
use crate::sim::language::CommContext;
use crate::sim::planet::{
    soil_capacity, Biome, BridgeSpan, CrossingKind, Planet, RoadSurface, GRID_H, GRID_W,
    ROAD_TILE_MIN,
};
use crate::sim::Simulation;
use crate::sim::space::{OffworldBldKind, SpaceProgram};
use crate::sim::street_lamps::{lamp_lit, LAMP_NIGHT_MIN};
use crate::sim::terrain_25d::{
    column_exposes_wall, plan_columns, sample_column, DepthKey, SunLight, TerrainColumn,
    TerrainLod, TileView, WallDir, WorldKind,
};
use crate::sim::terrain_autotile::WallTrim;
use crate::sim::weather::WeatherSystem;
use crate::ui::livestock_sprites::{plan_livestock, LivestockAge, LivestockSite};
use crate::ui::free_env::{self, FreeEnvArt, FreeProp};
use crate::ui::outfit_variants::{
    ClimateBand, DisasterOverlay, OutfitEnvironment, OutfitStabilizer, Season,
};
use crate::ui::pixel_sprites::{
    ruin_variant_for_seed, variant_hash, BuildingMaterial, BuildingOverlay, BuildingStage, FrontPose,
    GroundDetail, ReactionEmote, SpriteAtlas, SpriteFrame, WealthTier, HUMAN_CELL_H, HUMAN_CELL_W,
    HUMAN_HEAD_SHAPES, HUMAN_WALK_FRAMES,
};
use crate::ui::space_icons::{SpaceIcon, SpaceIconAtlas};
use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};

const UV_NORMAL: Rect = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0));
const UV_FLIP_X: Rect = Rect::from_min_max(Pos2::new(1.0, 0.0), Pos2::new(0.0, 1.0));

const BUILDING_VOLUME_MIN_ZOOM: f32 = 4.5;
/// Legacy cutaway threshold. The live app passes `open_cutaway = false` to
/// `draw_building_interiors`; the inspector owns the interior plan and the map
/// keeps the finished 2.5D shell closed at every zoom.
const BUILDING_CUTAWAY_ZOOM: f32 = 48.0;
/// Interior wall thickness in world tiles. Everything in the cutaway is
/// expressed in tiles so the plan grows exactly with the camera.
const INTERIOR_WALL_TILES: f32 = 0.11;
/// Indoor occupant silhouette in world tiles, anchored at the sim's seat.
/// There is deliberately no pixel clamp: it is `tiles * zoom` at every zoom.
const INTERIOR_OCCUPANT_TILES: Vec2 = Vec2::new(0.62, 1.06);
/// Hard render budget for one selected interior. The sim layouts are much
/// smaller, but this keeps a malformed save from exploding a frame.
const MAX_INTERIOR_FURNITURE: usize = 32;
const MAX_INTERIOR_OCCUPANTS: usize = 48;
const BUILDING_ROOF_TEXTURE_ZOOM: f32 = 5.6;
const BUILDING_CHIMNEY_ZOOM: f32 = 6.0;
const BUILDING_WINDOW_ZOOM: f32 = 7.5;
const MAX_BUILDING_OVERLAY_DRAWS: usize = 50;
/// Electric night light starts at the same zoom where individual buildings
/// stop being settlement glyphs. Below it the power state is not legible.
const ELECTRIC_LIGHT_MIN_ZOOM: f32 = 2.2;
/// A trace of dusk light is enough to switch the windows on; the alpha still
/// scales linearly with the night factor, so daylight is always dark.
const ELECTRIC_LIGHT_MIN_NIGHT: f32 = 0.06;
/// At most three facade panes per building are ever lit.
const MAX_ELECTRIC_WINDOWS: usize = 3;
/// Hard per-building budget: two rects per window, two for the doorway and
/// two for the porch pool.
const MAX_ELECTRIC_LIGHT_DRAWS: usize = 10;
/// Hard per-frame budget for street pools. Each pool costs at most two rects.
const MAX_STREET_LIGHT_DRAWS: usize = 192;
/// Salt for the stable per-building window pattern.
const ELECTRIC_LIGHT_HASH_SALT: u64 = 0xE1EC_7A1C_0F5D_2026;
const VOLUME_BUILDING_KINDS: [BuildingKind; 8] = [
    BuildingKind::Hut,
    BuildingKind::House,
    BuildingKind::Estate,
    BuildingKind::Clinic,
    BuildingKind::Academy,
    BuildingKind::Workshop,
    BuildingKind::Lab,
    BuildingKind::Market,
];

/// Zoom at which the packed layer atlas becomes legible. Below this the
/// legacy single-texture composite keeps the draw-call count flat: one quad
/// instead of four at mid zoom, where the extra layers are sub-pixel anyway.
const LAYERED_HUMANOID_MIN_ZOOM: f32 = 8.0;

// --- Street lamp pass -------------------------------------------------------
// Lamps are small props, not terrain. Below this zoom their posts would be
// sub-pixel noise, so the whole pass is skipped. The draw cap is global across
// settlements; the simulation already caps lamps per settlement.
pub const STREET_LAMP_MIN_ZOOM: f32 = 2.5;
pub const STREET_LAMP_MAX_DRAWS: usize = 96;
/// Largest ground-pool radius in screen points, so a very close camera cannot
/// turn one lamp into a screen-wide wash.
pub const STREET_LAMP_GLOW_MAX_PX: f32 = 120.0;

// --- Unified depth compositing ---------------------------------------------
//
// Every world object uses `terrain_25d::world_key`. The app runs its passes in
// a fixed order, so a pass re-paints already-drawn terrain geometry (walls,
// trees) that is in front of the object it just drew. Re-painting is limited to
// one tile of slack around the object and a hard tile count, so the repair cost
// stays proportional to the object, not to the map.
const DEPTH_REPAIR_MIN_ZOOM: f32 = 4.0;
/// Hard cap on tiles sampled by one depth-repair pass (16x16).
const MAX_DEPTH_REPAIR_TILES: usize = 256;

thread_local! {
    /// Sun used by the frame's terrain pass. The side-wall pass runs before the
    /// structure/agent passes; the repair pass needs the same lighting so a
    /// re-painted wall matches the wall it replaces pixel for pixel.
    static FRAME_SUN: Cell<SunLight> = const { Cell::new(SunLight::DEFAULT) };
    /// Reused per-frame depth-sort buffers. At deep zoom a forest can hold
    /// hundreds of trees; reallocating the vector every frame is pure churn.
    static TREE_SCRATCH: RefCell<Vec<(DepthKey, Pos2, usize)>> =
        const { RefCell::new(Vec::new()) };
    static TREE_WIND: Cell<f32> = const { Cell::new(0.0) };
    /// Reused visible-agent index list for the citizen pass.
    static AGENT_SCRATCH: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

fn set_frame_sun(sun: SunLight) {
    FRAME_SUN.with(|slot| slot.set(sun));
}

fn frame_sun() -> SunLight {
    FRAME_SUN.with(Cell::get)
}

// --- Agent level of detail -------------------------------------------------
//
// The map has thousands of citizens and fauna. Drawing each one as a dark
// blob at every zoom turns the far view into visual noise, so agents switch
// through three tiers:
//
// * `Aggregate` (< 2.6 px/tile): no individual agents at all; one soft cluster
//   marker per settlement. Villages/buildings stay visible via their own pass.
// * `Markers`   (2.6 .. 4.0 px/tile): simplified 1-2 px dots, deterministically
//   subsampled so a region never draws more than `AGENT_DOT_CAP`.
// * `Sprites`   (>= 4.0 px/tile): the existing full sprite pipeline, still
//   hard-capped at `AGENT_HARD_CAP` per frame.
//
// The selected being/fauna bypasses the cap so the inspector target is never
// hidden.
pub const AGENT_LOD_AGGREGATE_ZOOM: f32 = 2.6;
pub const AGENT_LOD_SPRITE_ZOOM: f32 = 4.0;
pub const AGENT_DOT_CAP: usize = 180;
pub const AGENT_HARD_CAP: usize = 320;
pub const FAUNA_DOT_CAP: usize = 90;
pub const FAUNA_HARD_CAP: usize = 160;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgentLod {
    Aggregate,
    Markers,
    Sprites,
}

impl AgentLod {
    pub fn from_zoom(zoom: f32) -> Self {
        if zoom < AGENT_LOD_AGGREGATE_ZOOM {
            Self::Aggregate
        } else if zoom < AGENT_LOD_SPRITE_ZOOM {
            Self::Markers
        } else {
            Self::Sprites
        }
    }

    pub fn draws_individuals(self) -> bool {
        self != Self::Aggregate
    }
}

/// Per-frame individual draw budget for the current zoom tier.
pub fn agent_draw_cap(zoom: f32, fauna: bool) -> usize {
    match AgentLod::from_zoom(zoom) {
        AgentLod::Aggregate => 0,
        AgentLod::Markers => {
            if fauna {
                FAUNA_DOT_CAP
            } else {
                AGENT_DOT_CAP
            }
        }
        AgentLod::Sprites => {
            if fauna {
                FAUNA_HARD_CAP
            } else {
                AGENT_HARD_CAP
            }
        }
    }
}

/// Screen-space cull test with a margin. Every agent/wildlife pass uses the
/// same rule, so "off screen" is defined in exactly one place.
#[inline]
pub fn point_in_view(pos: Pos2, view: Rect, margin: f32) -> bool {
    pos.x >= view.left() - margin
        && pos.x <= view.right() + margin
        && pos.y >= view.top() - margin
        && pos.y <= view.bottom() + margin
}

/// Deterministic stride that selects at most `cap` of `total` entries while
/// spreading them evenly through the (depth-sorted) list.
pub fn subsample_stride(total: usize, cap: usize) -> usize {
    if cap == 0 {
        return usize::MAX;
    }
    if total <= cap {
        1
    } else {
        total.div_ceil(cap)
    }
}

/// Number of individuals actually drawn for `total` candidates at `zoom`.
/// Pure and deterministic so tests can assert the LOD budget without a painter.
pub fn agent_visible_count(total: usize, zoom: f32, fauna: bool) -> usize {
    let cap = agent_draw_cap(zoom, fauna);
    if cap == 0 || total == 0 {
        0
    } else if total <= cap {
        total
    } else {
        total.div_ceil(subsample_stride(total, cap))
    }
}

// --- Courtship / birth animation level of detail --------------------------
//
// Courtship is rare (a handful of pairs at a time) but must stay legible when
// the camera is close and never turn into noise when zoomed out:
//
// * Full   (>= 4.2 px/tile): dance figures, ring, rising hearts and sparkles.
// * Marker (>= 0.9 px/tile): a pulsing heart/glow over the couple.
// * Hidden (< 0.9):  nothing; the pair still exists in the simulation.
pub const COURTSHIP_FULL_ZOOM: f32 = 4.2;
pub const COURTSHIP_MARKER_ZOOM: f32 = 0.9;
/// Concurrent pairs painted with the full dance. With real sprites drawn by
/// the citizen pass, the full layer only adds a ring, a bond line and hearts,
/// so every recorded pair can stay visible instead of flickering at a cap.
pub const COURTSHIP_FULL_PAIR_CAP: usize = 128;
/// Concurrent pairs painted as heart markers.
pub const COURTSHIP_MARKER_PAIR_CAP: usize = 48;
pub const COURTSHIP_FULL_BURST_CAP: usize = 24;
pub const COURTSHIP_MARKER_BURST_CAP: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CourtshipLod {
    Hidden,
    Marker,
    Full,
}

impl CourtshipLod {
    pub fn from_zoom(zoom: f32) -> Self {
        if zoom >= COURTSHIP_FULL_ZOOM {
            Self::Full
        } else if zoom >= COURTSHIP_MARKER_ZOOM {
            Self::Marker
        } else {
            Self::Hidden
        }
    }
}

/// Number of courting pairs painted for `total` candidates at `zoom`. Pure and
/// deterministic so the per-frame budget is testable without a painter.
pub fn courtship_visible_count(total: usize, zoom: f32) -> usize {
    let cap = match CourtshipLod::from_zoom(zoom) {
        CourtshipLod::Hidden => return 0,
        CourtshipLod::Marker => COURTSHIP_MARKER_PAIR_CAP,
        CourtshipLod::Full => COURTSHIP_FULL_PAIR_CAP,
    };
    if total <= cap {
        total
    } else {
        total.div_ceil(subsample_stride(total, cap))
    }
}

pub fn courtship_burst_cap(zoom: f32) -> usize {
    match CourtshipLod::from_zoom(zoom) {
        CourtshipLod::Hidden => 0,
        CourtshipLod::Marker => COURTSHIP_MARKER_BURST_CAP,
        CourtshipLod::Full => COURTSHIP_FULL_BURST_CAP,
    }
}

// --- Crowd accents ---------------------------------------------------------
//
// Emotes and spoken words are accents on top of the crowd, not wallpaper. At
// 2,000+ citizens any per-citizen overlay turns into a white block of
// overlapping badges, so both are hard-capped, prioritised and collision
// checked. Emotes also need enough pixels to read.

/// Absolute per-frame emote budget. The selected citizen always gets a slot.
pub const MAX_EMOTES: usize = 24;
/// Absolute per-frame spoken-word label budget.
pub const MAX_WORD_LABELS: usize = 8;
/// Below this zoom an emote badge is smaller than a readable glyph.
pub const EMOTE_MIN_ZOOM: f32 = 12.0;
/// Spoken words only appear at true close-up, where the label fits a person.
pub const WORD_LABEL_MIN_ZOOM: f32 = 26.0;
/// Words are only interesting near the camera focus, not across the map.
const WORD_LABEL_FOCUS_PX: f32 = 220.0;

/// How many of `count` emote candidates may be drawn this frame.
pub fn emote_budget(count: usize) -> usize {
    count.min(MAX_EMOTES)
}

/// Simple screen-space collision rejection for labels/emotes. A candidate is
/// accepted only when it does not touch anything already placed.
pub fn label_rect_is_clear(occupied: &[Rect], candidate: Rect) -> bool {
    !occupied
        .iter()
        .any(|r| r.expand(1.0).intersects(candidate.expand(1.0)))
}

/// Score used to pick the few emotes that survive the cap: the selected
/// citizen wins, then important/urgent reactions, then how recently the emote
/// started (`timer` is remaining seconds, so longer means fresher).
pub fn emote_priority(emote: ReactionEmote, timer: f32, selected: bool) -> f32 {
    if selected {
        return 10_000.0;
    }
    let importance = match emote {
        ReactionEmote::Alert => 5.0,
        ReactionEmote::Discovery => 4.0,
        ReactionEmote::Sick => 4.0,
        ReactionEmote::Love => 3.0,
        ReactionEmote::Trade => 2.5,
        ReactionEmote::Build => 2.0,
        ReactionEmote::Harvest => 1.5,
        ReactionEmote::Study => 1.0,
        ReactionEmote::None => 0.0,
    };
    importance * 100.0 + timer.clamp(0.0, 10.0) * 5.0
}

/// Mirror a packed-sheet sub-rect in place. Layered sprites share one texture,
/// so the full-texture `UV_FLIP_X` rect would sample the whole atlas instead
/// of the citizen's own cell.
fn oriented_sheet_uv(uv: Rect, flip_x: bool) -> Rect {
    if flip_x {
        Rect::from_min_max(Pos2::new(uv.max.x, uv.min.y), Pos2::new(uv.min.x, uv.max.y))
    } else {
        uv
    }
}

pub fn context_color(ctx: CommContext) -> Color32 {
    match ctx {
        CommContext::Food => Color32::from_rgb(105, 235, 125),
        CommContext::Predator => Color32::from_rgb(255, 100, 90),
        CommContext::Gather => Color32::from_rgb(130, 200, 255),
        CommContext::Disease => Color32::from_rgb(255, 105, 195),
        CommContext::Disaster => Color32::from_rgb(255, 175, 55),
    }
}

/// Read-only prosperity sampling. It never mutates tribe state; it only turns
/// existing stockpiles, era and building status into a visual wealth band.
fn culture_index(c: CultureStyle) -> usize {
    match c {
        CultureStyle::Timberland => 0,
        CultureStyle::Sunstone => 1,
        CultureStyle::Verdant => 2,
        CultureStyle::Highland => 3,
    }
}

fn building_wealth_tier(t: &Tribe, b: &Building) -> WealthTier {
    let pop = t.member_count.max(1) as f32;
    let stock = (t.food_stock * 0.55
        + t.materials * 1.25
        + t.goods_stock * 2.0
        + t.ore_stock * 0.8
        + t.wood_stock * 0.45)
        / pop;
    let kind_bonus = match b.kind {
        BuildingKind::Estate | BuildingKind::Launchpad | BuildingKind::Lab => 9.0,
        BuildingKind::Academy | BuildingKind::Clinic => 4.0,
        BuildingKind::Workshop | BuildingKind::Market => 2.0,
        _ => 0.0,
    };
    let era_bonus = t.era as u8 as f32 * 0.55;
    WealthTier::from_tribe_score(stock + kind_bonus + era_bonus)
}

fn tribe_at_war(civ: &CivilizationSystem, tribe_id: u32) -> bool {
    civ.relations
        .iter()
        .any(|r| r.at_war && (r.a == tribe_id || r.b == tribe_id))
}

/// Climate/season flavour derived from the tribe's biome culture because the
/// building renderer intentionally has no weather/planet argument. Actual
/// rain/fire/drought stays in `draw_weather_overlay`; this is the static
/// settlement climate (snow belt, dust belt, lush belt).
fn climate_overlay_for(culture: CultureStyle, latitude: f32, seed: u32) -> Option<BuildingOverlay> {
    match culture {
        CultureStyle::Highland => {
            if latitude > 0.18 || seed % 3 == 0 {
                Some(BuildingOverlay::SnowCap)
            } else {
                Some(BuildingOverlay::Moss)
            }
        }
        CultureStyle::Sunstone => {
            if seed % 3 == 0 {
                Some(BuildingOverlay::DustFilm)
            } else {
                None
            }
        }
        CultureStyle::Verdant => {
            if seed % 4 == 0 {
                Some(BuildingOverlay::Flowers)
            } else if seed % 7 == 0 {
                Some(BuildingOverlay::Moss)
            } else {
                None
            }
        }
        CultureStyle::Timberland => {
            if seed % 5 == 0 {
                Some(BuildingOverlay::Moss)
            } else if seed % 9 == 0 {
                Some(BuildingOverlay::Flowers)
            } else {
                None
            }
        }
    }
}

fn bottom_crop(uv: Rect, visible: f32) -> Rect {
    let visible = visible.clamp(0.05, 1.0);
    Rect::from_min_max(
        Pos2::new(uv.left(), uv.bottom() - uv.height() * visible),
        Pos2::new(uv.right(), uv.bottom()),
    )
}

fn bottom_anchored_rect(rect: Rect, visible: f32) -> Rect {
    let visible = visible.clamp(0.05, 1.0);
    Rect::from_min_max(
        Pos2::new(rect.left(), rect.bottom() - rect.height() * visible),
        rect.max,
    )
}

// --- World-space sprite sizing ---------------------------------------------
//
// Every non-building sprite is described in *tiles*, never pixels. One tile is
// `zoom` screen pixels, so a sprite's pixel size is exactly `tiles * zoom`.
// There is deliberately no pixel floor or cap: fixed 7-12 px minimums made
// trees/citizens/animals freeze at a size that no longer matched the map, so
// they appeared to float or shrink relative to their tile as the camera zoomed.
pub mod sprite_tiles {
    use eframe::egui::Vec2;

    /// Tree silhouette: broad canopy, 1.8 tiles tall.
    pub const TREE: Vec2 = Vec2::new(1.45, 1.80);
    /// Ground cover (flowers, tufts, rocks) - a fraction of a tile.
    pub const GROUND_DETAIL: Vec2 = Vec2::new(0.55, 0.69);
    /// Deep-zoom ground cover. Smaller than [`GROUND_DETAIL`] so 1-3 sprites
    /// per tile mask the 2x2-texel ground grid without carpeting the scene.
    pub const GROUND_DETAIL_DENSE: Vec2 = Vec2::new(0.30, 0.36);
    /// Standing citizen, ~1.32 tiles tall so doors and paths line up.
    pub const CITIZEN: Vec2 = Vec2::new(0.95, 1.32);
    /// Quadruped/bird silhouette, wider than tall.
    pub const WILDLIFE: Vec2 = Vec2::new(1.10, 0.95);
    /// Adult farm livestock. The 20 x 16 source cell has the same 1.25:1
    /// aspect, so nearest-neighbour pixels stay square on the ground.
    pub const LIVESTOCK: Vec2 = Vec2::new(1.25, 1.00);
    /// Young stock. The source art is already shorter and narrower, so this
    /// modest cell scale keeps calves/lambs legible instead of shrinking them
    /// into two-pixel dots.
    pub const LIVESTOCK_YOUNG: Vec2 = Vec2::new(0.95, 0.80);
    /// Pack animal plus cart, a little wider than a citizen.
    pub const CARAVAN: Vec2 = Vec2::new(1.65, 1.05);
    /// Street-lamp cell: a slim post with a hooded glass head, taller than a
    /// citizen but much narrower so it reads as street furniture.
    pub const STREET_LAMP: Vec2 = Vec2::new(0.80, 1.35);
    /// Rocket body during a liftoff; the exhaust trail hangs below the base.
    pub const ROCKET: Vec2 = Vec2::new(1.10, 1.65);
    /// Offworld colonist in a suit.
    pub const COLONIST: Vec2 = Vec2::new(0.72, 1.05);
    /// Emote / speech icon above a sprite's head. Kept for other call-sites;
    /// citizen emotes use the compact screen-space badge below instead.
    pub const EMOTE: Vec2 = Vec2::new(0.42, 0.42);
    /// Radius of a covert-agent marker, in tiles.
    pub const SPY_MARKER: f32 = 0.42;
    /// Radius range of a public-event pulse, in tiles.
    pub const EVENT_RADIUS_MIN: f32 = 0.9;
    pub const EVENT_RADIUS_MAX: f32 = 2.6;
}

/// Smallest on-screen radius (points) used only for LOD dots, marker rings and
/// text anchors. Full sprites never use this: they stay strictly `tiles * zoom`.
const MIN_MARKER_PX: f32 = 1.2;

/// Screen pixels covered by a sprite `tiles` tiles wide/tall at `zoom`.
/// Linear on purpose: doubling the zoom must exactly double the sprite.
#[inline]
pub fn sprite_px(tiles: Vec2, zoom: f32) -> Vec2 {
    Vec2::new(tiles.x * zoom, tiles.y * zoom)
}

/// Screen position of the ground point under a tile-space coordinate.
#[inline]
pub fn ground_point(map_rect: Rect, tile: Pos2, zoom: f32) -> Pos2 {
    Pos2::new(
        map_rect.left() + tile.x * zoom,
        map_rect.top() + tile.y * zoom,
    )
}

/// Bottom-centre anchored sprite rect. The bottom edge sits exactly on
/// `ground`, so a sprite's feet never leave its tile at any zoom.
///
/// `lift_tiles` is the height (in tiles) that the 2.5D terrain pass raises a
/// tile by. It is currently zero because the terrain pass only tints/extrudes
/// walls; keeping it in world units means a future column lift stays anchored.
#[inline]
pub fn ground_anchored_rect(ground: Pos2, tiles: Vec2, lift_tiles: f32, zoom: f32) -> Rect {
    let size = sprite_px(tiles, zoom);
    let base_y = ground.y - lift_tiles * zoom;
    Rect::from_min_max(
        Pos2::new(ground.x - size.x * 0.5, base_y - size.y),
        Pos2::new(ground.x + size.x * 0.5, base_y),
    )
}

/// Convenience: anchor a tile-sized sprite at a tile-space ground position.
#[inline]
pub fn tile_sprite_rect(map_rect: Rect, tile: Pos2, tiles: Vec2, zoom: f32) -> Rect {
    ground_anchored_rect(ground_point(map_rect, tile, zoom), tiles, 0.0, zoom)
}

/// Soft contact shadow at the sprite's feet. Its radius is expressed in tiles
/// so it stays glued to the ground while zooming; only the 1 px raster guard
/// is fixed, and it never scales the sprite itself.
#[inline]
fn contact_shadow(painter: &egui::Painter, ground: Pos2, tiles: Vec2, zoom: f32, alpha: u8) {
    let radius = (tiles.x * zoom * 0.30).max(MIN_MARKER_PX);
    painter.circle_filled(ground, radius, Color32::from_black_alpha(alpha));
}

/// Flat ellipse points on the ground plane. Used for the selection ring so it
/// reads as a footprint rather than a bubble around the citizen's chest.
fn ground_ellipse_points(center: Pos2, rx: f32, ry: f32) -> Vec<Pos2> {
    const SEGMENTS: usize = 28;
    (0..=SEGMENTS)
        .map(|k| {
            let a = k as f32 / SEGMENTS as f32 * std::f32::consts::TAU;
            Pos2::new(center.x + a.cos() * rx, center.y + a.sin() * ry)
        })
        .collect()
}

/// Which part of the citizen stack a composited layer belongs to. The world
/// renderer uses this to drop optional decoration in dense crowds while the
/// inspector always draws the full stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HumanoidLayerKind {
    Body,
    Age,
    Garment,
    Head,
    Headwear,
    Tool,
    /// Embedded gesture prop drawn in front of the body (profile crate,
    /// cradle bundle). Skipped at the same budget as the tool.
    Prop,
    Disaster,
}

impl HumanoidLayerKind {
    /// Optional layers are skipped at low detail budgets; identity layers are
    /// always drawn.
    #[inline]
    pub fn visible_at_budget(self, budget: usize) -> bool {
        match self {
            HumanoidLayerKind::Body
            | HumanoidLayerKind::Age
            | HumanoidLayerKind::Garment
            | HumanoidLayerKind::Head => true,
            HumanoidLayerKind::Tool | HumanoidLayerKind::Prop => budget >= 4,
            HumanoidLayerKind::Headwear | HumanoidLayerKind::Disaster => budget >= 7,
        }
    }
}

/// One composited sprite layer (texture + sub-rect + tint). Owned so it can
/// outlive the atlas borrow and be drawn by the inspector portrait card.
pub struct HumanoidLayer {
    pub kind: HumanoidLayerKind,
    pub texture: egui::TextureHandle,
    pub uv: Rect,
    pub tint: Color32,
    /// Whole-cell pixel offset for gesture layers (the dropped head of the
    /// death pose, the forehead touch of a kiss). Expressed in 16 x 22 author
    /// pixels so it scales with the sprite rect and never changes its anchor.
    pub offset: Vec2,
}

/// Front pose selected for a non-walk, south-facing citizen.
fn front_pose_for(view: PoseView) -> FrontPose {
    match view.pose {
        CitizenPose::Death => FrontPose::Slump,
        CitizenPose::Birth => FrontPose::Cradle,
        CitizenPose::Carry => {
            if view.phase == 0 {
                FrontPose::CarryA
            } else {
                FrontPose::CarryB
            }
        }
        CitizenPose::Work | CitizenPose::Build | CitizenPose::Farm | CitizenPose::Fight => {
            if view.phase == 0 {
                FrontPose::WorkUp
            } else {
                FrontPose::WorkDown
            }
        }
        CitizenPose::Idle | CitizenPose::Child | CitizenPose::Elder | CitizenPose::Pregnant => {
            if view.phase == 0 {
                FrontPose::IdleA
            } else {
                FrontPose::IdleB
            }
        }
        // Court is authored in profile (the couple faces each other) and Walk
        // uses the four-cell gait directly.
        CitizenPose::Court | CitizenPose::Walk => FrontPose::IdleA,
    }
}

/// Whole-cell offset for gesture layers, in author pixels.
fn head_offset_for(view: PoseView) -> Vec2 {
    match (view.pose, view.facing) {
        (CitizenPose::Death, _) => Vec2::new(0.0, 4.0),
        (CitizenPose::Birth, _) => Vec2::new(0.0, 1.0),
        (CitizenPose::Court, Facing4::East) => Vec2::new(1.0, 1.0),
        (CitizenPose::Court, Facing4::West) => Vec2::new(-1.0, 1.0),
        _ => Vec2::ZERO,
    }
}

/// Build the exact layer stack the world renderer uses for a citizen, so an
/// inspector portrait shows the same individual: era/culture/role/wealth body,
/// age proportions, climate/season garment, genome head/hair or role hat,
/// profession tool and disaster residue. `view` chooses the authored front,
/// back or side sheet; the inspector passes the same view it would draw in the
/// world (a court portrait uses the profile so the kiss reads).
#[allow(clippy::too_many_arguments)]
pub fn humanoid_layers(
    atlas: &SpriteAtlas,
    era: TechEra,
    cult: CultureStyle,
    role: CitizenRole,
    personal_wealth: f32,
    id: u64,
    age_days: f32,
    skin: [u8; 3],
    hair: [u8; 3],
    has_tool: bool,
    view: PoseView,
    env: OutfitEnvironment,
) -> Vec<HumanoidLayer> {
    let seed = variant_hash(id);
    let role_bonus = match role {
        CitizenRole::Scholar | CitizenRole::Healer => 2.0,
        CitizenRole::Builder => 1.0,
        CitizenRole::Forager => 0.0,
    };
    let wealth = WealthTier::from_personal_wealth(personal_wealth + role_bonus);
    let outfit = env.select(id, age_days);
    let outfit_frames = atlas.outfit_frames(&outfit);
    let mut out = Vec::with_capacity(9);
    let frame = view.frame as usize;

    let mut push = |kind: HumanoidLayerKind,
                    frame: SpriteFrame<'_>,
                    tint: Color32,
                    offset: Vec2| {
        out.push(HumanoidLayer {
            kind,
            texture: frame.texture.clone(),
            uv: frame.uv,
            tint,
            offset,
        });
    };

    // Body: death collapses regardless of heading; every other pose picks the
    // authored sheet for the current facing.
    let body = if view.pose == CitizenPose::Death {
        atlas.humanoid_front_pose(era, cult, role, wealth, FrontPose::Slump)
    } else {
        match view.facing {
            Facing4::South => {
                let walking = matches!(view.pose, CitizenPose::Walk)
                    || (matches!(
                        view.pose,
                        CitizenPose::Pregnant | CitizenPose::Child | CitizenPose::Elder
                    ) && view.frame != 0);
                if walking {
                    atlas.humanoid_body(era, cult, role, wealth, frame)
                } else {
                    atlas.humanoid_front_pose(era, cult, role, wealth, front_pose_for(view))
                }
            }
            Facing4::North => atlas.humanoid_back_body(era, cult, role, wealth, frame),
            Facing4::East | Facing4::West => {
                atlas.humanoid_side_body(era, cult, role, wealth, frame)
            }
        }
    };
    push(HumanoidLayerKind::Body, body, Color32::WHITE, Vec2::ZERO);
    push(
        HumanoidLayerKind::Age,
        outfit_frames.age,
        Color32::WHITE,
        Vec2::ZERO,
    );
    push(
        HumanoidLayerKind::Garment,
        outfit_frames.garment,
        Color32::from_rgba_unmultiplied(
            outfit.garment_tint[0],
            outfit.garment_tint[1],
            outfit.garment_tint[2],
            outfit.garment_tint[3],
        ),
        Vec2::ZERO,
    );

    let older = age_days > 170.0;
    // Four beard levels: clean, moustache/stubble, full, long patriarch. The
    // shape lane is independent so every face can wear every beard.
    let facial = if older {
        3
    } else {
        match (seed >> 3) & 3 {
            1 => 1,
            2 => 2,
            _ => 0,
        }
    };
    let head_style = (seed as usize % HUMAN_HEAD_SHAPES) + facial * HUMAN_HEAD_SHAPES;
    let head = match view.facing {
        Facing4::South => atlas.humanoid_head(head_style),
        Facing4::North => atlas.humanoid_back_head(head_style % HUMAN_HEAD_SHAPES),
        Facing4::East | Facing4::West => atlas.humanoid_side_head(head_style),
    };
    let head_offset = head_offset_for(view);
    push(
        HumanoidLayerKind::Head,
        head,
        Color32::from_rgb(skin[0], skin[1], skin[2]),
        head_offset,
    );

    let hat = atlas.humanoid_hat(era, role, wealth);
    if hat.is_none() {
        let hair_style = ((seed >> 2) as usize) & 7;
        let gray = ((age_days - 170.0) / 110.0).clamp(0.0, 0.78);
        let hair_frame = match view.facing {
            Facing4::South => atlas.humanoid_hair(hair_style),
            Facing4::North => atlas.humanoid_back_hair(hair_style),
            Facing4::East | Facing4::West => atlas.humanoid_side_hair(hair_style),
        };
        push(
            HumanoidLayerKind::Headwear,
            hair_frame,
            mix_rgb(hair, [204, 204, 210], gray),
            head_offset,
        );
    }
    if let Some(hat) = hat {
        push(
            HumanoidLayerKind::Headwear,
            hat,
            Color32::WHITE,
            head_offset,
        );
    }

    // The front work/carry/birth poses hold their prop in the body cell. In
    // profile the near-hand tool is a dedicated cell and a carry crate sits in
    // front of the torso; from behind the tool stays in the visible hand.
    let gesture_prop = matches!(
        view.pose,
        CitizenPose::Carry
            | CitizenPose::Work
            | CitizenPose::Build
            | CitizenPose::Farm
            | CitizenPose::Fight
            | CitizenPose::Birth
            | CitizenPose::Death
    );
    let skip_tool = matches!(
        view.pose,
        CitizenPose::Carry | CitizenPose::Birth | CitizenPose::Death
    ) || (gesture_prop && view.facing == Facing4::South);
    if !skip_tool {
        let tool = if view.facing.side() {
            atlas.humanoid_side_tool(era, role, has_tool, frame)
        } else {
            atlas.humanoid_tool(era, role, has_tool, frame)
        };
        push(HumanoidLayerKind::Tool, tool, Color32::WHITE, Vec2::ZERO);
    }
    if view.pose == CitizenPose::Carry && view.facing.side() {
        push(
            HumanoidLayerKind::Prop,
            atlas.humanoid_carry_prop(),
            Color32::WHITE,
            Vec2::ZERO,
        );
    }
    if let Some(residue) = outfit_frames.disaster {
        push(
            HumanoidLayerKind::Disaster,
            residue,
            Color32::WHITE,
            Vec2::ZERO,
        );
    }
    out
}

/// World-renderer entry point for one citizen: read every identity field from
/// the live being and hand it to [`humanoid_layers`].
pub fn being_layers(
    atlas: &SpriteAtlas,
    beings: &BeingsWorld,
    i: usize,
    view: PoseView,
    env: OutfitEnvironment,
) -> Vec<HumanoidLayer> {
    humanoid_layers(
        atlas,
        beings.era[i],
        beings.culture[i],
        beings.role[i],
        beings.wealth[i],
        beings.ids[i],
        beings.age_days[i],
        beings.genome[i].skin_tone,
        beings.genome[i].hair_color,
        beings.has_tool[i],
        view,
        env,
    )
}

/// Pixel offset of one layer inside its draw rect. The author cell is
/// 16 x 22; using its size keeps the offset stable at every zoom.
#[inline]
fn layer_rect(rect: Rect, offset: Vec2) -> Rect {
    if offset == Vec2::ZERO {
        return rect;
    }
    rect.translate(Vec2::new(
        offset.x * rect.width() / HUMAN_CELL_W as f32,
        offset.y * rect.height() / HUMAN_CELL_H as f32,
    ))
}

fn mix_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    Color32::from_rgb(
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t) as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t) as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t) as u8,
    )
}

/// Deterministic vegetation placement for one tile. Shared by the vegetation
/// pass and the depth-repair pass so a repaired tree is pixel-identical to the
/// tree it replaces.
fn tree_on_tile(planet: &Planet, tx: usize, ty: usize) -> Option<(Pos2, usize)> {
    let idx = ty * GRID_W + tx;
    let b = planet.biome[idx];
    if !matches!(
        b,
        Biome::Forest
            | Biome::Taiga
            | Biome::Savanna
            | Biome::Grassland
            | Biome::Desert
            | Biome::Tundra
    ) || planet.river[idx]
        || planet.road[idx] >= 25
        || planet.building_id[idx] != 0
    {
        return None;
    }

    // Two octaves of grove density keep forests in clusters and clearings.
    // The old single XOR hash produced diagonal tree rows across the map.
    let macro_a = spatial_hash(tx / 7, ty / 7, 0xA11CE) & 0xFF;
    let macro_b = spatial_hash(tx / 19, ty / 19, 0xBEEF) & 0xFF;
    let cluster = (macro_a as f32 * 0.65 + macro_b as f32 * 0.35) / 255.0;
    let base = match b {
        Biome::Forest => 0.24,
        Biome::Taiga => 0.24,
        Biome::Grassland => 0.025,
        Biome::Savanna => 0.030,
        Biome::Desert => 0.012,
        Biome::Tundra => 0.020,
        _ => return None,
    };
    let density = (base * (0.42 + 1.20 * cluster)).clamp(0.0, 0.52);
    let roll = spatial_hash(tx, ty, 0xC0FFEE) % 1000;
    if (roll as f32 / 1000.0) >= density {
        return None;
    }

    let kind_hash = spatial_hash(tx, ty, 0xF00D) % 100;
    let kind = match b {
        Biome::Forest => {
            if kind_hash < 35 {
                4
            } else {
                0
            }
        }
        Biome::Taiga => {
            if kind_hash < 24 {
                3
            } else {
                1
            }
        }
        Biome::Grassland => {
            if kind_hash < 12 {
                7
            } else {
                0
            }
        }
        Biome::Savanna => {
            if kind_hash < 45 {
                2
            } else {
                0
            }
        }
        Biome::Desert => {
            if kind_hash < 50 {
                5
            } else {
                6
            }
        }
        Biome::Tundra => 3,
        _ => return None,
    };

    let off = spatial_hash(tx, ty, 0xBADF00D);
    let ox = (((off & 0xFF) as f32 / 255.0) - 0.5) * 0.54 + 0.5;
    let oy = ((((off >> 8) & 0xFF) as f32 / 255.0) - 0.5) * 0.54 + 0.5;
    // Trunk base in tile space: the sprite grows up from this point.
    Some((Pos2::new(tx as f32 + ox, ty as f32 + oy), kind))
}

/// Shared depth key for a tree: contact line is the trunk base, elevation the
/// tile it is rooted in.
fn tree_depth_key(planet: &Planet, tx: usize, ty: usize, trunk: Pos2) -> DepthKey {
    let id = (ty as u64).wrapping_mul(GRID_W as u64) + tx as u64;
    crate::sim::terrain_25d::world_key(
        WorldKind::Vegetation,
        trunk.y,
        planet.elevation[ty * GRID_W + tx],
        id,
    )
}

fn paint_tree(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    free: &FreeEnvArt,
    map_rect: Rect,
    zoom: f32,
    trunk: Pos2,
    kind: usize,
    anim_time: f32,
) -> Rect {
    let prop = free_env::tree_prop(kind);
    let size = free_env::tree_max_tiles(kind);
    let ground = ground_point(map_rect, trunk, zoom);
    contact_shadow(painter, ground, size, zoom, 46);
    // Wind moves the crown. Palms lean further, pines barely, cacti least.
    let sway_amp = match kind {
        0 => 0.028,
        1 => 0.012,
        2 => 0.018,
        3 => 0.010,
        4 | 7 => 0.016,
        5 | 6 => 0.005,
        _ => 0.014,
    };
    let phase = trunk.x * 0.37 + trunk.y * 0.21;
    let sway = (anim_time * 1.35 + phase).sin() * sway_amp * zoom;
    if let Some(prop) = prop {
        // Authored trees carry their own trunk and canopy. The shadow stays
        // anchored to the trunk even while the crown sways.
        free.draw_prop(painter, prop, ground, size, zoom, sway)
    } else {
        let mut rect = tile_sprite_rect(map_rect, trunk, size, zoom);
        rect.min.x += sway;
        rect.max.x += sway;
        painter.image(atlas.trees[0].id(), rect, UV_NORMAL, Color32::WHITE);
        rect
    }
}

/// Moving glints on open water. Each tile keeps its own phase so a lake does
/// not flash all at once. The pass stops after a fixed number of marks.
pub fn draw_water_shimmer(
    painter: &egui::Painter,
    planet: &Planet,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
) {
    if zoom < 5.0 || !anim_time.is_finite() {
        return;
    }
    let min_tx = (((view_rect.left() - map_rect.left()) / zoom).floor() as i32)
        .clamp(0, GRID_W as i32 - 1) as usize;
    let max_tx = (((view_rect.right() - map_rect.left()) / zoom).ceil() as i32)
        .clamp(0, GRID_W as i32 - 1) as usize;
    let min_ty = (((view_rect.top() - map_rect.top()) / zoom).floor() as i32)
        .clamp(0, GRID_H as i32 - 1) as usize;
    let max_ty = (((view_rect.bottom() - map_rect.top()) / zoom).ceil() as i32)
        .clamp(0, GRID_H as i32 - 1) as usize;
    let mut drawn = 0usize;
    for ty in min_ty..=max_ty {
        for tx in (min_tx..=max_tx).step_by(2) {
            let idx = ty * GRID_W + tx;
            if !planet.biome[idx].is_water() || planet.river[idx] {
                continue;
            }
            let phase = (anim_time * 0.85 + tx as f32 * 0.17 + ty as f32 * 0.11).fract();
            if phase > 0.42 {
                continue;
            }
            let x = map_rect.left() + (tx as f32 + 0.25 + phase) * zoom;
            let y = map_rect.top() + (ty as f32 + 0.55) * zoom;
            let w = (zoom * 0.35).clamp(2.0, 10.0);
            let h = (zoom * 0.08).clamp(1.0, 3.0);
            let alpha = (40.0 + (1.0 - phase / 0.42) * 90.0) as u8;
            painter.rect_filled(
                Rect::from_min_size(Pos2::new(x, y), Vec2::new(w, h)),
                0.0,
                Color32::from_rgba_unmultiplied(186, 220, 236, alpha),
            );
            drawn += 1;
            if drawn >= 220 {
                return;
            }
        }
    }
}

/// Extra marks drawn only when the camera is close enough that a tile is many
/// screen pixels. The baked map stays two texels per tile; these marks break
/// that flat block into grass, sand, frost or a moving ripple.
pub fn draw_close_ground(
    painter: &egui::Painter,
    planet: &Planet,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
) {
    if zoom < 9.0 || !zoom.is_finite() {
        return;
    }
    let min_tx = (((view_rect.left() - map_rect.left()) / zoom).floor() as i32)
        .clamp(0, GRID_W as i32 - 1) as usize;
    let max_tx = (((view_rect.right() - map_rect.left()) / zoom).ceil() as i32)
        .clamp(0, GRID_W as i32 - 1) as usize;
    let min_ty = (((view_rect.top() - map_rect.top()) / zoom).floor() as i32)
        .clamp(0, GRID_H as i32 - 1) as usize;
    let max_ty = (((view_rect.bottom() - map_rect.top()) / zoom).ceil() as i32)
        .clamp(0, GRID_H as i32 - 1) as usize;
    let span = (max_tx + 1 - min_tx).saturating_mul(max_ty + 1 - min_ty);
    let step = if span > 1_600 { 2 } else { 1 };
    let mut drawn = 0usize;
    for ty in (min_ty..=max_ty).step_by(step) {
        for tx in (min_tx..=max_tx).step_by(step) {
            let idx = ty * GRID_W + tx;
            if planet.building_id[idx] != 0 || planet.road[idx] >= 20 {
                continue;
            }
            let biome = planet.biome[idx];
            let h = detail_hash(tx, ty);
            // The authored ground tiles now carry the fine texture. Painting
            // two blades on every single tile made the map read as a carpet of
            // black/brown specks at settlement zoom, so keep only a light
            // scatter of animated close detail.
            if !biome.is_water() && h % 10 != 0 {
                continue;
            }
            let x0 = map_rect.left() + tx as f32 * zoom;
            let y0 = map_rect.top() + ty as f32 * zoom;
            if biome.is_water() {
                let phase = (anim_time * 0.7 + (h % 13) as f32 * 0.15).fract();
                let y = y0 + zoom * (0.25 + phase * 0.5);
                let w = zoom * (0.28 + (h % 3) as f32 * 0.08);
                painter.rect_filled(
                    Rect::from_min_size(Pos2::new(x0 + zoom * 0.15, y), Vec2::new(w, (zoom * 0.06).max(1.0))),
                    0.0,
                    Color32::from_rgba_unmultiplied(176, 214, 232, 70),
                );
                painter.rect_filled(
                    Rect::from_min_size(
                        Pos2::new(x0 + zoom * 0.45, y + zoom * 0.18),
                        Vec2::new(w * 0.45, (zoom * 0.05).max(1.0)),
                    ),
                    0.0,
                    Color32::from_rgba_unmultiplied(120, 170, 210, 55),
                );
                let shore = (tx > 0 && !planet.biome[idx - 1].is_water())
                    || (tx + 1 < GRID_W && !planet.biome[idx + 1].is_water());
                if shore && phase < 0.35 {
                    painter.rect_filled(
                        Rect::from_min_size(
                            Pos2::new(x0, y0 + zoom * 0.08),
                            Vec2::new(zoom * 0.22, (zoom * 0.08).max(1.0)),
                        ),
                        0.0,
                        Color32::from_rgba_unmultiplied(236, 244, 248, 90),
                    );
                }
            } else {
                paint_close_land(painter, biome, h, x0, y0, zoom, anim_time);
            }
            drawn += 1;
            if drawn >= 1_400 {
                return;
            }
        }
    }
}

fn paint_close_land(
    painter: &egui::Painter,
    biome: Biome,
    h: u64,
    x0: f32,
    y0: f32,
    zoom: f32,
    anim_time: f32,
) {
    let lean = if anim_time.is_finite() {
        (anim_time * 1.5 + (h % 11) as f32 * 0.4).sin() * zoom * 0.05
    } else {
        0.0
    };
    let blade = Vec2::new((zoom * 0.07).max(1.0), (zoom * 0.24).max(1.6));
    let ox = ((h % 5) as f32) * zoom * 0.15;
    match biome {
        Biome::Grassland | Biome::Savanna => {
            let green = if biome == Biome::Savanna {
                Color32::from_rgb(150, 132, 58)
            } else {
                Color32::from_rgb(48, 118, 46)
            };
            let hi = if biome == Biome::Savanna {
                Color32::from_rgb(196, 176, 86)
            } else {
                Color32::from_rgb(96, 168, 64)
            };
            painter.rect_filled(
                Rect::from_min_size(Pos2::new(x0 + ox + lean, y0 + zoom * 0.42), blade),
                0.0,
                green,
            );
            painter.rect_filled(
                Rect::from_min_size(Pos2::new(x0 + zoom * 0.5 - lean, y0 + zoom * 0.5), Vec2::new(blade.x, blade.y * 0.75)),
                0.0,
                hi,
            );
            if h % 9 == 0 {
                let petal = if h % 2 == 0 {
                    Color32::from_rgb(220, 72, 78)
                } else {
                    Color32::from_rgb(236, 196, 72)
                };
                painter.rect_filled(
                    Rect::from_center_size(
                        Pos2::new(x0 + zoom * 0.35, y0 + zoom * 0.38),
                        Vec2::splat((zoom * 0.1).max(1.2)),
                    ),
                    0.0,
                    petal,
                );
            }
        }
        Biome::Forest | Biome::Taiga => {
            let moss = Color32::from_rgb(28, 78, 36);
            painter.rect_filled(
                Rect::from_min_size(Pos2::new(x0 + ox, y0 + zoom * 0.55), Vec2::new(zoom * 0.35, zoom * 0.12)),
                0.0,
                moss,
            );
            if h % 7 == 0 {
                painter.rect_filled(
                    Rect::from_min_size(
                        Pos2::new(x0 + zoom * 0.6, y0 + zoom * 0.48),
                        Vec2::new(zoom * 0.16, zoom * 0.1),
                    ),
                    0.0,
                    Color32::from_rgb(168, 64, 58),
                );
            }
        }
        Biome::Desert => {
            painter.rect_filled(
                Rect::from_min_size(
                    Pos2::new(x0 + zoom * 0.1, y0 + zoom * 0.62),
                    Vec2::new(zoom * 0.7, (zoom * 0.06).max(1.0)),
                ),
                0.0,
                Color32::from_rgba_unmultiplied(210, 176, 110, 140),
            );
            painter.rect_filled(
                Rect::from_center_size(
                    Pos2::new(x0 + ox + zoom * 0.2, y0 + zoom * 0.4),
                    Vec2::splat((zoom * 0.1).max(1.2)),
                ),
                0.0,
                Color32::from_rgb(120, 92, 58),
            );
        }
        Biome::Beach => {
            painter.rect_filled(
                Rect::from_min_size(
                    Pos2::new(x0, y0 + zoom * 0.72),
                    Vec2::new(zoom, (zoom * 0.08).max(1.0)),
                ),
                0.0,
                Color32::from_rgba_unmultiplied(160, 140, 96, 90),
            );
            if h % 4 == 0 {
                painter.rect_filled(
                    Rect::from_center_size(
                        Pos2::new(x0 + zoom * 0.4, y0 + zoom * 0.35),
                        Vec2::new(zoom * 0.14, zoom * 0.08),
                    ),
                    0.0,
                    Color32::from_rgb(236, 230, 214),
                );
            }
        }
        Biome::Tundra | Biome::SnowPeak => {
            let twinkle = if anim_time.is_finite() {
                (anim_time * 2.2 + (h % 17) as f32).sin()
            } else {
                0.0
            };
            if twinkle > 0.2 {
                painter.rect_filled(
                    Rect::from_center_size(
                        Pos2::new(x0 + ox + zoom * 0.3, y0 + zoom * 0.35),
                        Vec2::splat((zoom * 0.08).max(1.1)),
                    ),
                    0.0,
                    Color32::from_rgba_unmultiplied(255, 255, 255, 180),
                );
            }
            painter.rect_filled(
                Rect::from_min_size(
                    Pos2::new(x0 + zoom * 0.15, y0 + zoom * 0.6),
                    Vec2::new(zoom * 0.5, (zoom * 0.05).max(1.0)),
                ),
                0.0,
                Color32::from_rgba_unmultiplied(190, 206, 220, 80),
            );
        }
        Biome::Mountain => {
            painter.rect_filled(
                Rect::from_min_size(
                    Pos2::new(x0 + zoom * 0.2, y0 + zoom * 0.25),
                    Vec2::new((zoom * 0.08).max(1.0), zoom * 0.45),
                ),
                0.0,
                Color32::from_rgb(72, 70, 68),
            );
            painter.rect_filled(
                Rect::from_min_size(
                    Pos2::new(x0 + zoom * 0.45, y0 + zoom * 0.2),
                    Vec2::new(zoom * 0.28, (zoom * 0.08).max(1.0)),
                ),
                0.0,
                Color32::from_rgb(168, 166, 160),
            );
        }
        Biome::DeepOcean | Biome::ShallowWater => {}
    }
}

pub fn draw_trees(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    planet: &Planet,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
) {
    // Bridges/fords are map infrastructure, not village decoration: they are
    // visible at every zoom and are drawn before the tree pass so trees never
    // cover a deck.
    TREE_WIND.with(|slot| slot.set(anim_time));
    draw_bridges(painter, planet, map_rect, view_rect, zoom);
    if zoom < 4.5 {
        return;
    }
    let free = FreeEnvArt::get(painter.ctx());
    let min_tx = (((view_rect.left() - map_rect.left()) / zoom).floor() as i32 - 2)
        .clamp(0, GRID_W as i32 - 1) as usize;
    let max_tx = (((view_rect.right() - map_rect.left()) / zoom).ceil() as i32 + 2)
        .clamp(0, GRID_W as i32 - 1) as usize;
    let min_ty = (((view_rect.top() - map_rect.top()) / zoom).floor() as i32 - 2)
        .clamp(0, GRID_H as i32 - 1) as usize;
    let max_ty = (((view_rect.bottom() - map_rect.top()) / zoom).ceil() as i32 + 2)
        .clamp(0, GRID_H as i32 - 1) as usize;

    draw_ground_details(
        painter, atlas, planet, map_rect, zoom, min_tx, max_tx, min_ty, max_ty, anim_time,
    );
    draw_free_env_props(
        painter, &free, planet, map_rect, zoom, min_tx, max_tx, min_ty, max_ty, anim_time,
    );

    // Trees share the unified depth key with walls, buildings and agents, so
    // they sort back-to-front by trunk contact instead of tile row order.
    TREE_SCRATCH.with(|scratch| {
        let mut trees = scratch.borrow_mut();
        trees.clear();
        trees.reserve((max_tx + 1 - min_tx).saturating_mul(max_ty + 1 - min_ty) / 4);
        for ty in min_ty..=max_ty {
            for tx in min_tx..=max_tx {
                if let Some((trunk, kind)) = tree_on_tile(planet, tx, ty) {
                    trees.push((tree_depth_key(planet, tx, ty, trunk), trunk, kind));
                }
            }
        }
        trees.sort_by(|a, b| a.0.cmp(&b.0));

        for &(key, trunk, kind) in trees.iter() {
            let rect = paint_tree(
                painter,
                atlas,
                &free,
                map_rect,
                zoom,
                trunk,
                kind,
                anim_time,
            );
            // A terrain wall between this tree and the camera must cover its
            // trunk. The repair pass is bounded to the tree's own screen rect.
            repaint_world_in_front(
                painter,
                atlas,
                planet,
                map_rect,
                zoom,
                key,
                rect,
                false,
            );
        }
    });
}

/// Tile window sampled by one depth-repair pass. Returns `None` when the area
/// is off-map, degenerate, or would exceed [`MAX_DEPTH_REPAIR_TILES`], which
/// keeps the repair cost bounded no matter how large the caller's rectangle is.
fn depth_repair_tiles(map_rect: Rect, zoom: f32, area: Rect) -> Option<TileView> {
    if !zoom.is_finite() || zoom <= 0.0 {
        return None;
    }
    let area = area.intersect(map_rect);
    if area.width() <= 0.0 || area.height() <= 0.0 {
        return None;
    }
    // One tile of slack: walls rise < 0.5 tile above their base, so a wall
    // anchored more than a tile outside the object rect cannot overlap it.
    let margin = zoom;
    let tiles = TileView::from_screen(
        map_rect.left(),
        map_rect.top(),
        zoom,
        area.left() - margin,
        area.top() - margin,
        area.right() + margin,
        area.bottom() + margin,
    )?;
    if tiles.width().saturating_mul(tiles.height()) > MAX_DEPTH_REPAIR_TILES {
        return None;
    }
    Some(tiles)
}

/// Re-paint already-drawn terrain geometry that is in front of `behind`.
///
/// The app calls its passes in a fixed order (terrain, vegetation, structures,
/// agents). When a later pass draws an object, anything from an earlier pass
/// whose ground contact is further south must cover it. Walls are a handful of
/// rects and a tree is one sprite, so re-painting only the occluders, clipped to
/// the object rect, gives the same pixels as one globally sorted list without
/// touching the expensive building/agent art.
#[allow(clippy::too_many_arguments)]
fn repaint_world_in_front(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    planet: &Planet,
    map_rect: Rect,
    zoom: f32,
    behind: DepthKey,
    area: Rect,
    vegetation: bool,
) {
    if zoom < DEPTH_REPAIR_MIN_ZOOM || !TerrainLod::from_zoom(zoom).draws_side_walls() {
        return;
    }
    let Some(tiles) = depth_repair_tiles(map_rect, zoom, area) else {
        return;
    };
    let clip = area.intersect(map_rect);
    if clip.width() <= 0.0 || clip.height() <= 0.0 {
        return;
    }
    let clipped = painter.with_clip_rect(clip);
    let sun = frame_sun();
    let free = if vegetation {
        Some(FreeEnvArt::get(painter.ctx()))
    } else {
        None
    };
    for ty in tiles.min_y..tiles.max_y {
        for tx in tiles.min_x..tiles.max_x {
            // Cheap sun-independent exposure test first: most tiles have no
            // wall at all, so the expensive column sample stays rare.
            if column_exposes_wall(planet, tx, ty) {
                let col = sample_column(planet, tx, ty, sun);
                for dir in [WallDir::South, WallDir::East] {
                    if crate::sim::terrain_25d::wall_key(&col, dir) > behind {
                        let trim =
                            crate::sim::terrain_autotile::wall_trim(planet, col.x, col.y, dir);
                        paint_column_wall(&clipped, planet, &col, dir, map_rect, zoom, trim);
                    }
                }
            }
            if vegetation {
                if let Some((trunk, kind)) = tree_on_tile(planet, tx, ty) {
                    let key = tree_depth_key(planet, tx, ty, trunk);
                    if key > behind {
                        let wind = TREE_WIND.with(|slot| slot.get());
                        if let Some(free) = free.as_ref() {
                            paint_tree(&clipped, atlas, free, map_rect, zoom, trunk, kind, wind);
                        }
                    }
                }
            }
        }
    }
}

/// Zoom at which the 2x2-texel ground texture is magnified enough that a tile
/// reads as a flat block. From here on ground cover switches from sparse
/// decoration to a bounded per-tile carpet that masks the texel grid.
pub const DENSE_GROUND_DETAIL_ZOOM: f32 = 12.0;
/// Hard cap on ground-detail sprites per visible land tile.
pub const DENSE_GROUND_DETAIL_MAX: usize = 3;

/// Muted tint for dense cover: the ground must not out-shout citizens and
/// buildings, so these sprites blend ~22% into the terrain.
fn dense_detail_tint() -> Color32 {
    Color32::from_rgba_unmultiplied(210, 218, 202, 198)
}

#[inline]
fn spatial_hash(tx: usize, ty: usize, salt: u64) -> u64 {
    let mut x = (tx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (ty as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ salt;
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Stable per-tile hash with good low-bit mixing. The old XOR of two
/// multipliers produced visible diagonal bands in the ground-detail and tree
/// passes; this splitmix-style mix does not.
fn detail_hash(tx: usize, ty: usize) -> u64 {
    spatial_hash(tx, ty, 0xD37A_5EED)
}

/// Deterministic number of ground-detail sprites for one tile. Sparse mode
/// keeps the old occasional decoration; dense mode emits 1..=3 per tile.
#[inline]
pub fn ground_detail_count(tx: usize, ty: usize, dense: bool) -> usize {
    let h = detail_hash(tx, ty);
    if dense {
        1 + (h % DENSE_GROUND_DETAIL_MAX as u64) as usize
    } else if h % 100 < 6 {
        1
    } else {
        0
    }
}

/// Low, ground-hugging detail kinds for the dense close-zoom layer. Landmarks
/// (cacti, big shrubs, flowers) stay in the sparse layer so a tile does not
/// turn into a field of them when zoomed in.
fn dense_detail_kind(b: Biome, h: u64) -> GroundDetail {
    match b {
        Biome::Grassland | Biome::Forest => match h % 6 {
            0 | 3 => GroundDetail::GrassTuftA,
            1 | 4 => GroundDetail::GrassTuftB,
            2 => GroundDetail::GrassLush,
            _ => GroundDetail::GrassDry,
        },
        Biome::Taiga => match h % 3 {
            0 => GroundDetail::GrassTuftB,
            1 => GroundDetail::GrassLush,
            _ => GroundDetail::RockMossy,
        },
        Biome::Savanna => match h % 4 {
            0 | 2 => GroundDetail::GrassDry,
            1 => GroundDetail::GrassTuftA,
            _ => GroundDetail::RockSmall,
        },
        Biome::Desert => match h % 4 {
            0 | 1 | 2 => GroundDetail::DesertShrub,
            _ => GroundDetail::RockSmall,
        },
        Biome::Beach => GroundDetail::RockSmall,
        Biome::Mountain | Biome::SnowPeak => match h % 3 {
            0 => GroundDetail::RockMossy,
            _ => GroundDetail::RockSmall,
        },
        Biome::Tundra => match h % 3 {
            0 => GroundDetail::GrassDry,
            _ => GroundDetail::RockSmall,
        },
        _ => GroundDetail::GrassTuftA,
    }
}

/// Kind of detail a sparse (far/mid zoom) tile would show, or `None` where
/// ground cover should be suppressed (open water).
fn sparse_detail_kind(planet: &Planet, idx: usize, b: Biome, h: u64) -> Option<GroundDetail> {
    if b == Biome::DeepOcean || b == Biome::ShallowWater {
        return None;
    }
    if planet.river[idx] || planet.standing_water[idx] > 0.20 {
        return Some(if planet.soil_moisture[idx] > 0.55 {
            GroundDetail::LilyPad
        } else {
            GroundDetail::Reeds
        });
    }
    Some(match b {
        Biome::Forest | Biome::Grassland => {
            if planet.temp[idx] > 5.0 && planet.rainfall[idx] > 0.22 {
                match h % 4 {
                    0 => GroundDetail::FlowersRed,
                    1 => GroundDetail::FlowersBlue,
                    2 => GroundDetail::FlowersYellow,
                    _ => GroundDetail::FlowersWhite,
                }
            } else if planet.soil_moisture[idx] > 0.35 {
                if h % 2 == 0 {
                    GroundDetail::GrassTuftA
                } else {
                    GroundDetail::GrassLush
                }
            } else {
                GroundDetail::GrassDry
            }
        }
        Biome::Savanna => {
            if planet.rainfall[idx] > 0.42 {
                GroundDetail::FlowersYellow
            } else {
                GroundDetail::GrassDry
            }
        }
        Biome::Taiga => {
            if h % 3 == 0 {
                GroundDetail::MushroomRed
            } else if planet.temp[idx] < 2.0 {
                GroundDetail::GrassDry
            } else {
                GroundDetail::GrassTuftB
            }
        }
        Biome::Desert => {
            if h % 3 == 0 {
                GroundDetail::Cactus
            } else {
                GroundDetail::DesertShrub
            }
        }
        Biome::Mountain | Biome::Tundra | Biome::SnowPeak => {
            if h % 2 == 0 {
                GroundDetail::RockSmall
            } else {
                GroundDetail::RockMossy
            }
        }
        _ => GroundDetail::GrassTuftA,
    })
}

/// Authored FreeEnvironment biome props: desert agave/grass/flower, ocean
/// corals, mountain/tundra rocks. It deliberately samples only a small
/// fraction of visible tiles so the world gains landmarks without becoming a
/// carpet of sprites. Trees and cacti are depth-sorted by the tree pass.
#[allow(clippy::too_many_arguments)]
fn draw_free_env_props(
    painter: &egui::Painter,
    free: &FreeEnvArt,
    planet: &Planet,
    map_rect: Rect,
    zoom: f32,
    min_tx: usize,
    max_tx: usize,
    min_ty: usize,
    max_ty: usize,
    anim_time: f32,
) {
    if zoom < 6.0 {
        return;
    }
    for ty in min_ty..=max_ty {
        for tx in min_tx..=max_tx {
            let idx = ty * GRID_W + tx;
            if planet.building_id[idx] != 0 || planet.road[idx] >= 20 {
                continue;
            }
            let b = planet.biome[idx];
            if planet.river[idx] {
                continue;
            }
            let h = detail_hash(tx, ty);
            let pick = h % 31;
            let (prop, height, sway) = match b {
                Biome::Desert => match pick {
                    0 | 1 | 2 => (FreeProp::DesertGrass, 0.62, true),
                    3 | 4 => (FreeProp::Agave, 0.70, true),
                    5 => (FreeProp::CactusFlower, 0.60, true),
                    _ => continue,
                },
                Biome::ShallowWater => {
                    if pick > 1 {
                        continue;
                    }
                    let coral = match h % 3 {
                        0 => FreeProp::CoralRed,
                        1 => FreeProp::CoralOrange,
                        _ => FreeProp::CoralPurple,
                    };
                    (coral, 0.52, true)
                }
                Biome::Tundra | Biome::SnowPeak => {
                    if pick != 0 {
                        continue;
                    }
                    (FreeProp::IceRock, 1.05, false)
                }
                Biome::Mountain => {
                    if pick != 0 {
                        continue;
                    }
                    (FreeProp::Rock, 1.05, false)
                }
                Biome::Grassland | Biome::Forest => {
                    if pick != 0 {
                        continue;
                    }
                    (FreeProp::DesertGrass, 0.48, true)
                }
                _ => continue,
            };
            let ox = (((h >> 5) % 5) as f32 - 2.0) * 0.10;
            let oy = (((h >> 10) % 5) as f32 - 2.0) * 0.08;
            let ground = ground_point(
                map_rect,
                Pos2::new(tx as f32 + 0.5 + ox, ty as f32 + 0.76 + oy),
                zoom,
            );
            let sway_px = if sway {
                (anim_time * 1.6 + tx as f32 * 0.29 + ty as f32 * 0.17).sin() * 0.025 * zoom
            } else {
                0.0
            };
            free.draw_prop(
                painter,
                prop,
                ground,
                Vec2::new(1.1, height),
                zoom,
                sway_px,
            );
        }
    }
}

/// Sparse, cheap ground cover. It samples the real biome/moisture/temperature
/// fields and only emits one tiny quad for a small fraction of visible tiles.
/// At close zoom it switches to a bounded 1-3 sprites per tile so the 2x2
/// texel ground reads as ground instead of a checkerboard.
fn draw_ground_details(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    planet: &Planet,
    map_rect: Rect,
    zoom: f32,
    min_tx: usize,
    max_tx: usize,
    min_ty: usize,
    max_ty: usize,
    anim_time: f32,
) {
    if zoom < 6.0 {
        return;
    }
    let dense = zoom >= DENSE_GROUND_DETAIL_ZOOM;
    // Ground cover is part of the map, so it scales exactly with the tile.
    let detail_tiles = if dense {
        sprite_tiles::GROUND_DETAIL_DENSE
    } else {
        sprite_tiles::GROUND_DETAIL
    };
    let tint = if dense {
        dense_detail_tint()
    } else {
        Color32::WHITE
    };
    for ty in min_ty..=max_ty {
        let row = ty * GRID_W;
        for tx in min_tx..=max_tx {
            let idx = row + tx;
            if planet.building_id[idx] != 0 || planet.road[idx] >= 20 {
                continue;
            }
            let b = planet.biome[idx];
            let h = detail_hash(tx, ty);
            let mut count = ground_detail_count(tx, ty, dense);
            if dense {
                // The 32x32 biome tiles are the ground texture now; a dense
                // 1-3 sprite carpet on top of them is redundant noise.
                count = usize::from(h % 7 == 0);
            }
            if dense && b == Biome::Desert {
                // A rock every tile turns the desert into a gravel car park.
                // Keep one deliberate detail every third tile instead.
                count = usize::from(h % 3 == 0);
            }
            if count == 0 {
                continue;
            }
            // Dense cover stays on dry, open ground: wetlands and rivers keep
            // their reeds/lilies from the sparse layer only.
            let wet = planet.river[idx] || planet.standing_water[idx] > 0.20;
            if dense && (b.is_water() || wet) {
                continue;
            }
            for k in 0..count {
                let hk = h.wrapping_add((k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let detail = if dense {
                    dense_detail_kind(b, hk)
                } else {
                    match sparse_detail_kind(planet, idx, b, hk) {
                        Some(d) => d,
                        None => continue,
                    }
                };
                let spread = if dense { 0.17 } else { 0.11 };
                let ox = (((hk >> 3) % 5) as f32 - 2.0) * spread;
                let oy = (((hk >> 6) % 5) as f32 - 2.0) * spread;
                let base_y = if dense { 0.58 } else { 0.72 };
                let ground = Pos2::new(tx as f32 + 0.5 + ox, ty as f32 + base_y + oy);
                let frame = atlas.ground_detail(detail);
                let mut rect = tile_sprite_rect(map_rect, ground, detail_tiles, zoom);
                // Grass and reeds lean with the same wind as the trees. Rocks stay put.
                let bends = matches!(
                    detail,
                    GroundDetail::GrassTuftA
                        | GroundDetail::GrassTuftB
                        | GroundDetail::GrassDry
                        | GroundDetail::GrassLush
                        | GroundDetail::Reeds
                        | GroundDetail::Wheat
                        | GroundDetail::Corn
                );
                if bends {
                    let lean = (anim_time * 1.8 + tx as f32 * 0.4 + k as f32).sin() * 0.03 * zoom;
                    rect.min.x += lean;
                    rect.max.x += lean;
                }
                painter.image(frame.texture.id(), rect, frame.uv, tint);
            }
        }
    }
}

/// Screen geometry of one bridge/ford span. Everything is expressed in
/// `tiles * zoom`, so the structure grows and shrinks exactly with the camera.
#[derive(Clone, Debug, PartialEq)]
pub struct BridgeGeometry {
    pub a: Pos2,
    pub b: Pos2,
    pub dir: Vec2,
    pub perp: Vec2,
    pub half_width: f32,
    pub deck: [Pos2; 4],
    pub rail_left: [Pos2; 2],
    pub rail_right: [Pos2; 2],
    pub piers: Vec<Pos2>,
    pub length_tiles: f32,
    /// Flared road aprons that carry the deck surface onto the near/far bank.
    /// They overlap the last land tiles, so no water-coloured seam is left
    /// between the bridge and the road on either side.
    pub approach_a: [Pos2; 4],
    pub approach_b: [Pos2; 4],
    pub approach_len_px: f32,
}

/// Trapezoid road apron from a bank endpoint outward along `outward`.
fn bank_apron(
    end: Pos2,
    outward: Vec2,
    perp: Vec2,
    half_width: f32,
    length: f32,
    flare: f32,
) -> [Pos2; 4] {
    [
        end + perp * half_width,
        end + outward * length + perp * (half_width + flare),
        end + outward * length - perp * (half_width + flare),
        end - perp * half_width,
    ]
}

/// Pure, deterministic bridge geometry for a given span, map rectangle and
/// zoom. No frame time or RNG enters this function, which is what makes the
/// world-space bridge layer reproducible between frames and reloads.
pub fn bridge_screen_geometry(
    span: &BridgeSpan,
    map_rect: Rect,
    zoom: f32,
) -> BridgeGeometry {
    bridge_screen_geometry_shifted(span, map_rect, zoom, 0.0)
}

fn bridge_screen_geometry_shifted(
    span: &BridgeSpan,
    map_rect: Rect,
    zoom: f32,
    x_shift_px: f32,
) -> BridgeGeometry {
    let world_w = GRID_W as f32;
    let ax = span.ax.rem_euclid(world_w);
    let mut bx = span.bx.rem_euclid(world_w);
    let half_world = world_w * 0.5;
    if bx - ax > half_world {
        bx -= world_w;
    } else if ax - bx > half_world {
        bx += world_w;
    }
    let a = Pos2::new(
        map_rect.left() + ax * zoom + x_shift_px,
        map_rect.top() + span.ay * zoom,
    );
    let b = Pos2::new(
        map_rect.left() + bx * zoom + x_shift_px,
        map_rect.top() + span.by * zoom,
    );
    let delta = b - a;
    let len_px = delta.length().max(0.0001);
    let dir = delta / len_px;
    let perp = Vec2::new(-dir.y, dir.x);

    let width_tiles = match span.kind {
        // A ford is a shallow path, not a bridge deck: keep it narrow so it
        // never becomes a wide glass-coloured panel lying over the water.
        CrossingKind::Ford => span.surface_kind().width_tiles().clamp(0.9, 1.5),
        // A paved avenue is 3.2 tiles and asphalt 4.2; projecting that full
        // width onto a short crossing produced a huge floating slab. A bridge
        // deck is narrower than its approach road.
        _ => span.surface_kind().width_tiles().clamp(1.8, 2.4),
    };
    let half_width = (width_tiles * 0.5 * zoom).max(0.65);
    let deck = [
        a + perp * half_width,
        a - perp * half_width,
        b - perp * half_width,
        b + perp * half_width,
    ];
    let rail = half_width + (zoom * 0.10).clamp(0.4, 1.6);
    let rail_left = [a + perp * rail, b + perp * rail];
    let rail_right = [a - perp * rail, b - perp * rail];

    let spacing = match span.kind {
        CrossingKind::Ford => 1.1,
        CrossingKind::LogBridge => 1.6,
        CrossingKind::StoneBridge => 2.2,
        CrossingKind::SteelBridge => 3.4,
        CrossingKind::None => 2.4,
    };
    let interior = span.length_tiles().max(0.0);
    let count = ((interior / spacing).floor() as usize).clamp(0, 24);
    let mut piers = Vec::with_capacity(count);
    for i in 1..=count {
        let t = i as f32 / (count + 1) as f32;
        piers.push(a + delta * t);
    }

    // Bank aprons: the deck surface continues ~0.7..2.6 tiles onto land so
    // the bridge/ford joins the road brush instead of stopping at a hard
    // waterline. Length and flare are bounded and scale with zoom.
    let approach_tiles = (width_tiles * 0.55).clamp(0.7, 2.6);
    let approach_len_px = approach_tiles * zoom;
    let flare = (half_width * 0.28).max(zoom * 0.05);
    let approach_a = bank_apron(
        a,
        -dir,
        perp,
        half_width,
        approach_len_px,
        flare,
    );
    let approach_b = bank_apron(
        b,
        dir,
        perp,
        half_width,
        approach_len_px,
        flare,
    );

    BridgeGeometry {
        a,
        b,
        dir,
        perp,
        half_width,
        deck,
        rail_left,
        rail_right,
        piers,
        length_tiles: interior,
        approach_a,
        approach_b,
        approach_len_px,
    }
}

/// Draw every bridge/ford spanning the visible map. Spans are bounded, so the
/// pass cost is independent of the number of road tiles, and a span is only
/// detailed when it intersects the view.
pub fn draw_bridges(
    painter: &egui::Painter,
    planet: &Planet,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
) {
    if planet.bridges.is_empty() || zoom <= 0.0 {
        return;
    }
    let map_w_px = GRID_W as f32 * zoom;
    let view = view_rect.expand(8.0);
    // Several road passes can record the same crossing at slightly different
    // angles; painting them all stacked two huge decks on one river. Draw one
    // deck per nearby midpoint.
    let mut drawn_mid: Vec<Pos2> = Vec::new();
    for span in &planet.bridges {
        if !span.kind.is_crossing() {
            continue;
        }
        // A corrupt/absurd span must not produce a map-crossing diagonal.
        if !span.ax.is_finite()
            || !span.ay.is_finite()
            || !span.bx.is_finite()
            || !span.by.is_finite()
            || span.length_tiles() > 64.0
        {
            continue;
        }
        // Draw the primary copy and the wrap copies. Only the copy that
        // intersects the view emits geometry, so seam bridges stay seamless.
        for &shift in &[0.0f32, -map_w_px, map_w_px] {
            let g = bridge_screen_geometry_shifted(span, map_rect, zoom, shift);
            let bounds = Rect::from_two_pos(g.a, g.b)
                .expand(g.half_width + g.approach_len_px + 4.0);
            if !view.intersects(bounds) {
                continue;
            }
            let mid = Pos2::new((g.a.x + g.b.x) * 0.5, (g.a.y + g.b.y) * 0.5);
            if drawn_mid.iter().any(|p| p.distance(mid) < zoom * 4.0) {
                continue;
            }
            drawn_mid.push(mid);
            draw_bridge_geometry(painter, span, &g, zoom);
        }
    }
}

fn draw_bridge_geometry(
    painter: &egui::Painter,
    span: &BridgeSpan,
    g: &BridgeGeometry,
    zoom: f32,
) {
    let edge_w = (zoom * 0.09).clamp(0.7, 2.0);
    let rail_w = (zoom * 0.075).clamp(0.7, 2.0);

    // Bank approaches: the same material as the road carried by the span.
    // They overlap the last land tiles on both banks and meet the deck edge
    // exactly, which is the visual half of the bridge/road join.
    let (road_body, road_lit, _) = span.surface_kind().palette();
    let apron_fill = if span.kind == CrossingKind::Ford {
        Color32::from_rgba_unmultiplied(road_body[0], road_body[1], road_body[2], 168)
    } else {
        Color32::from_rgb(road_body[0], road_body[1], road_body[2])
    };
    let apron_edge =
        Color32::from_rgba_unmultiplied(road_lit[0], road_lit[1], road_lit[2], 110);
    for apron in [&g.approach_a, &g.approach_b] {
        painter.add(egui::Shape::convex_polygon(
            apron.to_vec(),
            apron_fill,
            Stroke::new(edge_w * 0.55, apron_edge),
        ));
    }

    if span.kind == CrossingKind::Ford {
        // A translucent wet band plus exposed stepping stones. The terrain
        // texture already tints the tiles pale; this makes the passage legible
        // at close zoom without pretending it is a deck.
        // Very low alpha: the water texture remains visible through the
        // crossing. The old 86-alpha fill read as a sheet of pale glass.
        painter.add(egui::Shape::convex_polygon(
            g.deck.to_vec(),
            Color32::from_rgba_unmultiplied(126, 186, 208, 34),
            Stroke::new(edge_w * 0.5, Color32::from_rgba_unmultiplied(96, 150, 176, 60)),
        ));
        let stone = (zoom * 0.20).clamp(0.8, 3.6);
        for p in &g.piers {
            painter.circle_filled(*p, stone, Color32::from_rgb(112, 116, 106));
            painter.circle_filled(
                *p + Vec2::new(-stone * 0.28, -stone * 0.22),
                stone * 0.48,
                Color32::from_rgb(174, 180, 164),
            );
        }
        return;
    }

    let (deck, edge, rail_col, support) = match span.kind {
        CrossingKind::LogBridge => (
            Color32::from_rgb(116, 82, 50),
            Color32::from_rgb(62, 42, 26),
            Color32::from_rgb(86, 58, 34),
            Color32::from_rgb(58, 40, 24),
        ),
        CrossingKind::StoneBridge => (
            Color32::from_rgb(150, 146, 136),
            Color32::from_rgb(78, 76, 70),
            Color32::from_rgb(122, 118, 108),
            Color32::from_rgb(96, 94, 88),
        ),
        CrossingKind::SteelBridge => (
            Color32::from_rgb(88, 94, 100),
            Color32::from_rgb(42, 46, 52),
            Color32::from_rgb(58, 64, 70),
            Color32::from_rgb(52, 56, 62),
        ),
        CrossingKind::Ford | CrossingKind::None => (
            Color32::from_rgb(116, 82, 50),
            Color32::from_rgb(62, 42, 26),
            Color32::from_rgb(86, 58, 34),
            Color32::from_rgb(58, 40, 24),
        ),
    };

    // A small contact shadow, not a second grey deck. The old 48-alpha polygon
    // offset far enough to read as another floating slab beside the bridge.
    let shadow = g.deck.map(|p| p + Vec2::new(zoom * 0.035, zoom * 0.07));
    painter.add(egui::Shape::convex_polygon(
        shadow.to_vec(),
        Color32::from_black_alpha(22),
        Stroke::NONE,
    ));

    // Supports/piers: transverse bars under the deck. Painted before the deck
    // so their tips read as abutments on both sides.
    let support_w = match span.kind {
        CrossingKind::SteelBridge => (zoom * 0.16).clamp(1.0, 3.4),
        CrossingKind::StoneBridge => (zoom * 0.22).clamp(1.0, 4.0),
        _ => (zoom * 0.18).clamp(1.0, 3.2),
    };
    for p in &g.piers {
        let reach = g.half_width * 1.08;
        painter.line_segment(
            [*p + g.perp * reach, *p - g.perp * reach],
            Stroke::new(support_w, support),
        );
    }
    // Bank abutments.
    for &end in &[g.a, g.b] {
        painter.line_segment(
            [
                end + g.perp * (g.half_width * 1.16),
                end - g.perp * (g.half_width * 1.16),
            ],
            Stroke::new(support_w * 1.15, support),
        );
    }

    painter.add(egui::Shape::convex_polygon(
        g.deck.to_vec(),
        deck,
        Stroke::new(edge_w, edge),
    ));

    // Railings run outside the deck on both sides.
    painter.line_segment(
        [g.rail_left[0], g.rail_left[1]],
        Stroke::new(rail_w, rail_col),
    );
    painter.line_segment(
        [g.rail_right[0], g.rail_right[1]],
        Stroke::new(rail_w, rail_col),
    );

    if zoom < 2.6 {
        return;
    }
    match span.kind {
        CrossingKind::LogBridge => {
            // Cross planks.
            let planks = ((g.length_tiles / 0.55).floor() as usize).clamp(1, 48);
            let plank_w = (zoom * 0.045).clamp(0.5, 1.2);
            for i in 1..planks {
                let t = i as f32 / planks as f32;
                let c = g.a + (g.b - g.a) * t;
                painter.line_segment(
                    [
                        c + g.perp * (g.half_width * 0.92),
                        c - g.perp * (g.half_width * 0.92),
                    ],
                    Stroke::new(plank_w, edge),
                );
            }
        }
        CrossingKind::StoneBridge => {
            // Masonry seams and a lighter parapet highlight.
            let seams = ((g.length_tiles / 1.8).floor() as usize).clamp(1, 16);
            for i in 1..seams {
                let t = i as f32 / seams as f32;
                let c = g.a + (g.b - g.a) * t;
                painter.line_segment(
                    [
                        c + g.perp * (g.half_width * 0.88),
                        c - g.perp * (g.half_width * 0.88),
                    ],
                    Stroke::new((zoom * 0.04).clamp(0.5, 1.0), edge),
                );
            }
        }
        CrossingKind::SteelBridge => {
            // Truss diagonals between the railings.
            let bays = ((g.length_tiles / 1.5).floor() as usize).clamp(1, 24);
            let truss_w = (zoom * 0.045).clamp(0.5, 1.2);
            for i in 0..bays {
                let t0 = i as f32 / bays as f32;
                let t1 = (i + 1) as f32 / bays as f32;
                let p0 = g.a + (g.b - g.a) * t0;
                let p1 = g.a + (g.b - g.a) * t1;
                painter.line_segment(
                    [
                        p0 + g.perp * (g.half_width * 0.96),
                        p1 - g.perp * (g.half_width * 0.96),
                    ],
                    Stroke::new(truss_w, rail_col),
                );
            }
        }
        CrossingKind::Ford | CrossingKind::None => {}
    }

    // A subtle deck highlight follows the upstream rail at close zoom.
    if zoom >= 4.0 {
        painter.line_segment(
            [
                g.rail_left[0] + Vec2::new(0.0, rail_w * 0.6),
                g.rail_left[1] + Vec2::new(0.0, rail_w * 0.6),
            ],
            Stroke::new((rail_w * 0.5).max(0.4), Color32::from_rgba_unmultiplied(255, 255, 255, 38)),
        );
    }
}

/// Result of one 2.5D terrain pass; useful for the HUD and for regression
/// tests that assert the renderer never exceeds its LOD budget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Terrain25dStats {
    pub lod: Option<TerrainLod>,
    pub columns: usize,
    pub walls: usize,
    pub stride: usize,
    pub skipped: usize,
}

#[inline]
fn shade_rgb(rgb: [u8; 3], light: f32) -> Color32 {
    Color32::from_rgb(
        (rgb[0] as f32 * light).clamp(0.0, 255.0) as u8,
        (rgb[1] as f32 * light).clamp(0.0, 255.0) as u8,
        (rgb[2] as f32 * light).clamp(0.0, 255.0) as u8,
    )
}

/// Rise of a wall in screen px per unit of elevation drop, before clamping.
const WALL_RISE_SCALE: f32 = 4.0;
const WALL_SOUTH_MAX_TILE: f32 = 0.42;
const WALL_EAST_MAX_TILE: f32 = 0.30;

/// Screen rect of one visible wall of a sampled column, or `None` when the
/// column does not expose that wall.
fn wall_rect(col: &TerrainColumn, dir: WallDir, map_rect: Rect, tile_px: f32) -> Option<Rect> {
    let (side, max_frac) = match dir {
        WallDir::South => (col.south, WALL_SOUTH_MAX_TILE),
        WallDir::East => (col.east, WALL_EAST_MAX_TILE),
    };
    if !side.exposed {
        return None;
    }
    let x0 = map_rect.left() + col.x as f32 * tile_px;
    let y0 = map_rect.top() + col.y as f32 * tile_px;
    Some(match dir {
        WallDir::South => {
            let h = (side.drop * tile_px * WALL_RISE_SCALE).clamp(1.0, tile_px * max_frac);
            Rect::from_min_size(
                Pos2::new(x0, y0 + tile_px - h),
                Vec2::new(tile_px, h),
            )
        }
        WallDir::East => {
            let w = (side.drop * tile_px * WALL_RISE_SCALE).clamp(1.0, tile_px * max_frac);
            Rect::from_min_size(
                Pos2::new(x0 + tile_px - w, y0),
                Vec2::new(w, tile_px),
            )
        }
    })
}

/// Colour of one wall, matching the terrain pass and the repair pass exactly.
fn wall_colour(planet: &Planet, col: &TerrainColumn, dir: WallDir) -> Color32 {
    use crate::sim::terrain_25d::SideKind;
    let base = planet.biome[col.y * GRID_W + col.x].base_color();
    let (side, shade) = match dir {
        WallDir::South => (col.south, 0.86),
        WallDir::East => (col.east, 0.78),
    };
    if side.kind == SideKind::Shoreline {
        match dir {
            WallDir::South => Color32::from_rgb(
                (base[0] as f32 * 0.55 + 18.0) as u8,
                (base[1] as f32 * 0.62 + 34.0) as u8,
                (base[2] as f32 * 0.72 + 58.0) as u8,
            ),
            WallDir::East => Color32::from_rgb(
                (base[0] as f32 * 0.50 + 14.0) as u8,
                (base[1] as f32 * 0.58 + 30.0) as u8,
                (base[2] as f32 * 0.70 + 52.0) as u8,
            ),
        }
    } else {
        shade_rgb(base, side.light * shade)
    }
}

/// Paint the visible walls of one column. Returns the number of wall quads.
fn paint_column_walls(
    painter: &egui::Painter,
    planet: &Planet,
    col: &TerrainColumn,
    map_rect: Rect,
    tile_px: f32,
) -> usize {
    let mut walls = 0usize;
    for dir in [WallDir::South, WallDir::East] {
        // The wall autotile is derived from the eight neighbours once per
        // column: end caps and the extra corner border are visual only.
        let trim = crate::sim::terrain_autotile::wall_trim(planet, col.x, col.y, dir);
        if paint_column_wall(painter, planet, col, dir, map_rect, tile_px, trim) {
            walls += 1;
        }
    }
    walls
}

/// Paint one wall of a column; `false` when that side is not exposed.
///
/// The rectangle is the wall's body; the autotile trim adds darker end caps
/// where the run stops and a thin border lip at a cliff corner. One column can
/// therefore read as a wall segment, a corner or a complete end instead of a
/// uniform hard box.
fn paint_column_wall(
    painter: &egui::Painter,
    planet: &Planet,
    col: &TerrainColumn,
    dir: WallDir,
    map_rect: Rect,
    tile_px: f32,
    trim: WallTrim,
) -> bool {
    match wall_rect(col, dir, map_rect, tile_px) {
        Some(rect) => {
            painter.rect_filled(rect, 0.0, wall_colour(planet, col, dir));
            let cap = (tile_px * 0.07).clamp(0.6, 2.8);
            let cap_col = Color32::from_rgba_unmultiplied(18, 16, 14, 92);
            match dir {
                WallDir::South => {
                    if trim.start_cap {
                        painter.rect_filled(
                            Rect::from_min_size(rect.min, Vec2::new(cap, rect.height())),
                            0.0,
                            cap_col,
                        );
                    }
                    if trim.end_cap {
                        painter.rect_filled(
                            Rect::from_min_size(
                                Pos2::new(rect.right() - cap, rect.top()),
                                Vec2::new(cap, rect.height()),
                            ),
                            0.0,
                            cap_col,
                        );
                    }
                    if trim.extra_border {
                        painter.rect_filled(
                            Rect::from_min_size(rect.min, Vec2::new(rect.width(), cap * 0.6)),
                            0.0,
                            Color32::from_rgba_unmultiplied(255, 238, 210, 34),
                        );
                    }
                }
                WallDir::East => {
                    if trim.start_cap {
                        painter.rect_filled(
                            Rect::from_min_size(rect.min, Vec2::new(rect.width(), cap)),
                            0.0,
                            cap_col,
                        );
                    }
                    if trim.end_cap {
                        painter.rect_filled(
                            Rect::from_min_size(
                                Pos2::new(rect.left(), rect.bottom() - cap),
                                Vec2::new(rect.width(), cap),
                            ),
                            0.0,
                            cap_col,
                        );
                    }
                    if trim.extra_border {
                        painter.rect_filled(
                            Rect::from_min_size(rect.min, Vec2::new(cap * 0.6, rect.height())),
                            0.0,
                            Color32::from_rgba_unmultiplied(255, 238, 210, 28),
                        );
                    }
                }
            }
            true
        }
        None => false,
    }
}

/// 2.5D terrain pass: top-surface light/shadow plus extruded south/east walls.
///
/// The base map texture already paints ground and water. This pass adds the
/// column geometry on top at settlement scale and closer. Work is bounded by
/// [`TerrainLod::max_columns`] and the visible tile rectangle, so draw calls do
/// not grow when the camera zooms in or a large window is resized.
pub fn draw_terrain_25d(
    painter: &egui::Painter,
    planet: &Planet,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    sun: SunLight,
) -> Terrain25dStats {
    set_frame_sun(sun);
    let lod = TerrainLod::from_zoom(zoom);
    let mut stats = Terrain25dStats {
        lod: Some(lod),
        ..Default::default()
    };
    if !lod.draws_top_tint() {
        return stats;
    }
    let Some(tiles) = TileView::from_screen(
        map_rect.left(),
        map_rect.top(),
        zoom,
        view_rect.left(),
        view_rect.top(),
        view_rect.right(),
        view_rect.bottom(),
    ) else {
        return stats;
    };
    let plan = plan_columns(tiles, lod);
    stats.skipped = plan.skipped;
    stats.stride = plan.stride;
    let tile_px = zoom.max(0.0001);
    // Extruded walls are only coherent per tile; at a coarse stride they would
    // appear as isolated floating blocks instead of a continuous cliff line.
    let draw_walls = lod.draws_side_walls() && tile_px >= 4.0 && plan.stride == 1;

    // No per-tile translucent relief quads. A solid tint per sampled tile is
    // exactly a checkerboard of tile-sized windows on the ground (worse at
    // deep zoom, where one tile fills many screen pixels). The base texture
    // already carries the terrain colour; walls carry the physical relief.
    if draw_walls {
        for &(tx, ty) in &plan.tiles {
            let col = sample_column(planet, tx, ty, sun);
            stats.walls += paint_column_walls(painter, planet, &col, map_rect, tile_px);
        }
    }

    stats.columns = plan.tiles.len();
    stats
}

/// Shared depth key for one building: the south edge of its footprint is the
/// ground contact line the whole 2.5D silhouette is anchored to.
pub fn building_depth_key(planet: &Planet, b: &Building) -> DepthKey {
    crate::sim::terrain_25d::world_key(
        WorldKind::Structure,
        b.footprint.y as f32 + b.footprint.h as f32,
        planet.elevation[planet.idx_at(b.x, b.y)],
        b.id as u64,
    )
}

/// Deterministic depth keys for buildings in one tribe. Used by
/// `draw_villages_and_buildings` to keep occlusion stable frame to frame.
pub fn building_depth_keys(planet: &Planet, buildings: &[Building]) -> Vec<(DepthKey, usize)> {
    buildings
        .iter()
        .enumerate()
        .map(|(i, b)| (building_depth_key(planet, b), i))
        .collect()
}

pub fn draw_disasters(painter: &egui::Painter, hazards: &HazardsSystem, map_rect: Rect, zoom: f32) {
    for d in &hazards.disasters {
        let dx = map_rect.left() + d.x * zoom;
        let dy = map_rect.top() + d.y * zoom;
        let rp = d.radius * zoom;
        let c = d.kind.color();
        let fade = (d.remaining_days / d.total_days.max(1.0)).clamp(0.25, 1.0);
        let pos = Pos2::new(dx, dy);
        painter.circle_filled(
            pos,
            rp,
            Color32::from_rgba_unmultiplied(c[0], c[1], c[2], (34.0 * fade) as u8),
        );
        painter.circle_stroke(
            pos,
            rp,
            Stroke::new(1.5, Color32::from_rgba_unmultiplied(c[0], c[1], c[2], 185)),
        );
        painter.text(
            pos,
            egui::Align2::CENTER_CENTER,
            d.kind.name(),
            egui::FontId::proportional(11.0),
            Color32::from_rgb(c[0], c[1], c[2]),
        );
    }
}

// --- Selected-building cutaway interior -------------------------------------
//
// Everything below is expressed in *world tiles* (then multiplied by `zoom`),
// never in fixed pixels. That keeps a room, a bed or a citizen aligned with the
// footprint at every deep zoom instead of freezing at a screen-space size.

fn cutaway_is_open(selected: Option<u32>, b: &Building, zoom: f32) -> bool {
    selected == Some(b.id)
        && zoom >= BUILDING_CUTAWAY_ZOOM
        && b.construction_left <= 0.0
        && b.is_operational()
}

fn interior_wall_width(zoom: f32) -> f32 {
    INTERIOR_WALL_TILES * zoom
}

/// The plan floor: the authoritative footprint minus the wall ring. There is
/// no percentage shrink or pixel clamp, so deep zoom always shows the whole
/// reserved lot.
fn interior_floor_rect(ground: Rect, zoom: f32) -> Rect {
    ground.shrink(interior_wall_width(zoom))
}

fn interior_room_rect(floor: Rect, room: &Room) -> Rect {
    let x = room.x.clamp(0.0, 1.0);
    let y = room.y.clamp(0.0, 1.0);
    let w = room.w.clamp(0.0, 1.0 - x);
    let h = room.h.clamp(0.0, 1.0 - y);
    Rect::from_min_size(
        Pos2::new(
            floor.left() + floor.width() * x,
            floor.top() + floor.height() * y,
        ),
        Vec2::new(floor.width() * w, floor.height() * h),
    )
}

fn clamp_span(value: f32, lo: f32, hi: f32) -> f32 {
    if hi < lo {
        (lo + hi) * 0.5
    } else {
        value.clamp(lo, hi)
    }
}

fn indoor_occupant_size(zoom: f32) -> Vec2 {
    sprite_px(INTERIOR_OCCUPANT_TILES, zoom)
}

/// Seat -> screen point. The simulation's `local_x/local_y` are normalised to
/// the interior, and the point is snapped into the occupant's declared room and
/// then the plan floor. The head is kept below the floor's north edge so an
/// indoor citizen can never be drawn on top of the removed roof.
fn indoor_occupant_center(floor: Rect, room: Rect, local: Pos2, size: Vec2) -> Pos2 {
    let raw = Pos2::new(
        floor.left() + local.x * floor.width(),
        floor.top() + local.y * floor.height(),
    );
    let hw = size.x * 0.5;
    let hh = size.y * 0.5;
    let x = clamp_span(
        raw.x,
        (room.left() + hw).max(floor.left() + hw),
        (room.right() - hw).min(floor.right() - hw),
    );
    let y = clamp_span(
        raw.y,
        (room.top() + hh).max(floor.top() + hh),
        (room.bottom() - hh).min(floor.bottom() - hh),
    );
    Pos2::new(x, y)
}

/// Furniture footprint in tiles. The simulation stores a normalised anchor and
/// a kind; the physical size belongs to the renderer, keyed by kind so a bed
/// cannot be rendered as a chair-sized dot.
fn furniture_tile_size(kind: FurnitureKind) -> Vec2 {
    use FurnitureKind::*;
    match kind {
        Bed => Vec2::new(1.25, 0.68),
        Cot => Vec2::new(1.05, 0.58),
        Table => Vec2::new(1.00, 0.78),
        Desk => Vec2::new(0.90, 0.58),
        Bench => Vec2::new(1.10, 0.34),
        Shelf => Vec2::new(0.80, 0.30),
        Hearth => Vec2::new(0.85, 0.72),
        Firepit => Vec2::new(0.80, 0.70),
        CookingPot => Vec2::new(0.38, 0.38),
        Anvil => Vec2::new(0.62, 0.46),
        Workbench => Vec2::new(1.20, 0.62),
        Loom => Vec2::new(0.80, 0.56),
        Crate => Vec2::new(0.50, 0.50),
        Blackboard => Vec2::new(1.30, 0.28),
        HerbRack => Vec2::new(0.80, 0.30),
        Counter => Vec2::new(1.35, 0.42),
        Stage => Vec2::new(1.50, 0.80),
        RocketCradle => Vec2::new(1.20, 1.50),
        Plow => Vec2::new(1.10, 0.42),
    }
}

fn furniture_center(floor: Rect, nx: f32, ny: f32, size: Vec2) -> Pos2 {
    let hw = size.x * 0.5;
    let hh = size.y * 0.5;
    Pos2::new(
        clamp_span(
            floor.left() + nx.clamp(0.0, 1.0) * floor.width(),
            floor.left() + hw,
            floor.right() - hw,
        ),
        clamp_span(
            floor.top() + ny.clamp(0.0, 1.0) * floor.height(),
            floor.top() + hh,
            floor.bottom() - hh,
        ),
    )
}

fn shade_color(c: Color32, factor: f32) -> Color32 {
    let f = factor.clamp(0.0, 2.0);
    Color32::from_rgb(
        (c.r() as f32 * f).clamp(0.0, 255.0) as u8,
        (c.g() as f32 * f).clamp(0.0, 255.0) as u8,
        (c.b() as f32 * f).clamp(0.0, 255.0) as u8,
    )
}

fn cutaway_wall_color(kind: BuildingKind) -> Color32 {
    match kind {
        BuildingKind::Hearth => Color32::from_rgb(112, 78, 52),
        BuildingKind::Hut => Color32::from_rgb(108, 86, 60),
        BuildingKind::House => Color32::from_rgb(124, 96, 70),
        BuildingKind::Estate => Color32::from_rgb(136, 112, 88),
        BuildingKind::FarmPlot => Color32::from_rgb(102, 88, 62),
        BuildingKind::Barn => Color32::from_rgb(132, 74, 58),
        BuildingKind::Clinic => Color32::from_rgb(116, 140, 128),
        BuildingKind::Academy => Color32::from_rgb(108, 120, 142),
        BuildingKind::Workshop => Color32::from_rgb(100, 98, 96),
        BuildingKind::Lab => Color32::from_rgb(96, 110, 124),
        BuildingKind::Market => Color32::from_rgb(148, 116, 72),
        BuildingKind::Launchpad => Color32::from_rgb(104, 108, 120),
    }
}

/// Kind-specific furniture silhouettes. Each item costs at most a few small
/// shapes and its size is the tile footprint above multiplied by zoom.
fn draw_indoor_furniture(
    painter: &egui::Painter,
    center: Pos2,
    kind: FurnitureKind,
    size: Vec2,
) {
    use FurnitureKind::*;
    let base = furniture_color(kind);
    let dark = shade_color(base, 0.58);
    let light = shade_color(base, 1.22);
    let rect = Rect::from_center_size(center, size);
    let leg_w = (size.x * 0.08).max(1.0);
    match kind {
        Bed | Cot => {
            painter.rect_filled(rect, size.x * 0.06, dark);
            painter.rect_filled(rect.shrink(size.y * 0.09), size.x * 0.05, base);
            painter.rect_filled(
                Rect::from_min_size(
                    rect.min + Vec2::new(size.x * 0.07, size.y * 0.12),
                    Vec2::new(size.x * 0.24, size.y * 0.52),
                ),
                1.0,
                light,
            );
        }
        Counter => {
            // A market stall: counter body, cloth skirt, striped awning and
            // produce on top. The old plain tan block read as a missing sprite.
            let top = Rect::from_center_size(
                Pos2::new(center.x, center.y + size.y * 0.02),
                Vec2::new(size.x, size.y * 0.46),
            );
            painter.rect_filled(top, 1.0, base);
            painter.rect_stroke(
                top,
                1.0,
                Stroke::new(1.0, dark),
                egui::StrokeKind::Inside,
            );
            let front = Rect::from_min_size(
                Pos2::new(rect.left(), top.bottom()),
                Vec2::new(rect.width(), (size.y * 0.34).max(1.2)),
            );
            painter.rect_filled(front, 0.0, shade_color(base, 0.84));
            painter.line_segment(
                [front.left_top(), front.right_top()],
                Stroke::new(1.0, light),
            );
            let awning_h = (size.y * 0.34).max(1.4);
            let awning = Rect::from_min_size(
                Pos2::new(rect.left(), rect.top() - size.y * 0.66),
                Vec2::new(rect.width(), awning_h),
            );
            let stripe = (awning.width() / 4.0).max(1.0);
            for k in 0..4 {
                let col = if k % 2 == 0 {
                    Color32::from_rgb(192, 84, 62)
                } else {
                    Color32::from_rgb(240, 226, 194)
                };
                painter.rect_filled(
                    Rect::from_min_size(
                        Pos2::new(awning.left() + k as f32 * stripe, awning.top()),
                        Vec2::new(stripe + 0.4, awning.height()),
                    ),
                    0.0,
                    col,
                );
            }
            painter.rect_stroke(
                awning,
                0.0,
                Stroke::new(1.0, shade_color(base, 0.60)),
                egui::StrokeKind::Inside,
            );
            // Scalloped hem.
            for k in 0..4 {
                let x = awning.left() + (k as f32 + 0.5) * stripe;
                painter.add(egui::Shape::convex_polygon(
                    vec![
                        Pos2::new(x - stripe * 0.42, awning.bottom()),
                        Pos2::new(x + stripe * 0.42, awning.bottom()),
                        Pos2::new(x, awning.bottom() + awning_h * 0.34),
                    ],
                    if k % 2 == 0 {
                        Color32::from_rgb(192, 84, 62)
                    } else {
                        Color32::from_rgb(240, 226, 194)
                    },
                    Stroke::NONE,
                ));
            }
            // Produce: a few readable goods on the counter.
            for (k, col) in [
                (0usize, Color32::from_rgb(92, 178, 86)),
                (1, Color32::from_rgb(232, 156, 62)),
                (2, Color32::from_rgb(196, 74, 62)),
            ] {
                painter.circle_filled(
                    Pos2::new(
                        top.left() + top.width() * (0.20 + 0.28 * k as f32),
                        top.center().y,
                    ),
                    (size.y * 0.11).max(1.0),
                    col,
                );
            }
        }
        Table | Desk | Workbench | Stage => {
            let top = Rect::from_center_size(
                Pos2::new(center.x, center.y - size.y * 0.12),
                Vec2::new(size.x, size.y * 0.66),
            );
            painter.rect_filled(top, 1.0, base);
            painter.rect_stroke(top, 1.0, Stroke::new(1.0, dark), egui::StrokeKind::Inside);
            let leg_h = (size.y * 0.34).max(1.0);
            for x in [top.left() + leg_w, top.right() - leg_w * 2.0] {
                painter.rect_filled(
                    Rect::from_min_size(
                        Pos2::new(x, top.bottom() - 1.0),
                        Vec2::new(leg_w, leg_h),
                    ),
                    0.0,
                    dark,
                );
            }
        }
        Bench => {
            painter.rect_filled(rect, 1.0, base);
            painter.rect_filled(
                Rect::from_min_size(
                    Pos2::new(rect.left(), rect.top() - size.y * 0.55),
                    Vec2::new(rect.width(), size.y * 0.34),
                ),
                1.0,
                light,
            );
        }
        Shelf | HerbRack => {
            painter.rect_filled(rect, 1.0, dark);
            for i in 0..2 {
                let y = rect.top() + rect.height() * (0.28 + i as f32 * 0.40);
                painter.line_segment(
                    [
                        Pos2::new(rect.left() + 1.0, y),
                        Pos2::new(rect.right() - 1.0, y),
                    ],
                    Stroke::new((size.y * 0.14).max(1.0), base),
                );
            }
            if kind == HerbRack {
                for i in 0..3 {
                    painter.circle_filled(
                        Pos2::new(
                            rect.left() + rect.width() * (0.22 + i as f32 * 0.28),
                            rect.top() + rect.height() * 0.18,
                        ),
                        (size.y * 0.16).max(0.8),
                        Color32::from_rgb(112, 200, 120),
                    );
                }
            }
        }
        Hearth | Firepit => {
            painter.circle_filled(center, size.x * 0.5, dark);
            painter.circle_filled(center, size.x * 0.34, Color32::from_rgb(120, 58, 32));
            painter.circle_filled(
                center + Vec2::new(0.0, size.y * 0.05),
                size.x * 0.20,
                Color32::from_rgba_unmultiplied(255, 150, 60, 210),
            );
        }
        CookingPot => {
            painter.circle_filled(center, size.x * 0.5, dark);
            painter.circle_filled(center, size.x * 0.36, base);
            painter.circle_stroke(
                center,
                size.x * 0.36,
                Stroke::new((size.x * 0.10).max(1.0), light),
            );
        }
        Anvil => {
            painter.rect_filled(
                Rect::from_center_size(
                    Pos2::new(center.x, center.y + size.y * 0.18),
                    Vec2::new(size.x * 0.52, size.y * 0.56),
                ),
                0.5,
                dark,
            );
            painter.rect_filled(
                Rect::from_center_size(
                    Pos2::new(center.x, center.y - size.y * 0.24),
                    Vec2::new(size.x * 0.92, size.y * 0.38),
                ),
                0.5,
                base,
            );
            painter.add(egui::Shape::convex_polygon(
                vec![
                    Pos2::new(center.x + size.x * 0.42, center.y - size.y * 0.24),
                    Pos2::new(center.x + size.x * 0.68, center.y - size.y * 0.08),
                    Pos2::new(center.x + size.x * 0.42, center.y + size.y * 0.02),
                ],
                base,
                Stroke::NONE,
            ));
        }
        Loom => {
            let frame = Rect::from_center_size(center, Vec2::new(size.x * 0.86, size.y * 0.92));
            painter.rect_stroke(
                frame,
                1.0,
                Stroke::new((size.x * 0.08).max(1.0), dark),
                egui::StrokeKind::Inside,
            );
            for i in 0..3 {
                let x = frame.left() + frame.width() * (0.28 + i as f32 * 0.22);
                painter.line_segment(
                    [Pos2::new(x, frame.top() + 1.0), Pos2::new(x, frame.bottom() - 1.0)],
                    Stroke::new((size.x * 0.05).max(1.0), base),
                );
            }
        }
        Crate => {
            // Slatted wooden box with corner battens. The giant diagonal X
            // read as a "missing texture" placeholder.
            painter.rect_filled(rect, 1.0, shade_color(base, 0.88));
            painter.rect_stroke(
                rect,
                1.0,
                Stroke::new((size.x * 0.07).max(1.0), dark),
                egui::StrokeKind::Inside,
            );
            let plank = Stroke::new((size.y * 0.09).max(1.0), shade_color(base, 1.10));
            for k in 1..4 {
                let y = rect.top() + rect.height() * k as f32 / 4.0;
                painter.line_segment(
                    [Pos2::new(rect.left() + 1.0, y), Pos2::new(rect.right() - 1.0, y)],
                    plank,
                );
            }
            let batten = Stroke::new((size.x * 0.06).max(1.0), dark);
            for x in [rect.left() + 1.5, rect.right() - 1.5] {
                painter.line_segment(
                    [Pos2::new(x, rect.top() + 1.0), Pos2::new(x, rect.bottom() - 1.0)],
                    batten,
                );
            }
            painter.rect_filled(
                Rect::from_min_size(
                    rect.min + Vec2::new(1.0, 1.0),
                    Vec2::new(rect.width() - 2.0, (size.y * 0.14).max(1.0)),
                ),
                0.0,
                light,
            );
        }
        Blackboard => {
            let board = Rect::from_center_size(
                center,
                Vec2::new(size.x, size.y.max(size.x * 0.16)),
            );
            painter.rect_filled(board, 1.0, Color32::from_rgb(52, 66, 62));
            painter.rect_stroke(
                board,
                1.0,
                Stroke::new((size.y * 0.10).max(1.0), Color32::from_rgb(120, 86, 52)),
                egui::StrokeKind::Inside,
            );
            for i in 0..2 {
                let y = board.top() + board.height() * (0.34 + i as f32 * 0.30);
                painter.line_segment(
                    [
                        Pos2::new(board.left() + board.width() * 0.10, y),
                        Pos2::new(board.right() - board.width() * 0.24, y),
                    ],
                    Stroke::new(1.0, Color32::from_rgb(214, 226, 216)),
                );
            }
        }
        RocketCradle => {
            painter.rect_filled(
                Rect::from_center_size(center, Vec2::new(size.x * 0.34, size.y)),
                1.0,
                dark,
            );
            painter.rect_filled(
                Rect::from_center_size(center, Vec2::new(size.x * 0.22, size.y * 0.82)),
                1.0,
                light,
            );
            for side in [-1.0f32, 1.0] {
                painter.rect_filled(
                    Rect::from_center_size(
                        Pos2::new(center.x + side * size.x * 0.34, center.y + size.y * 0.22),
                        Vec2::new(size.x * 0.12, size.y * 0.44),
                    ),
                    0.5,
                    base,
                );
            }
        }
        Plow => {
            painter.rect_filled(
                Rect::from_center_size(center, Vec2::new(size.x * 0.86, size.y * 0.30)),
                0.5,
                base,
            );
            painter.line_segment(
                [
                    Pos2::new(center.x - size.x * 0.40, center.y - size.y * 0.42),
                    Pos2::new(center.x - size.x * 0.40, center.y + size.y * 0.10),
                ],
                Stroke::new((size.x * 0.06).max(1.0), dark),
            );
        }
    }
}

fn draw_indoor_occupant(
    painter: &egui::Painter,
    center: Pos2,
    size: Vec2,
    cloth: Color32,
    skin: Color32,
    covert: bool,
) {
    let hw = size.x * 0.5;
    let hh = size.y * 0.5;
    painter.circle_filled(
        Pos2::new(center.x, center.y + hh * 0.82),
        hw * 0.72,
        Color32::from_black_alpha(64),
    );
    painter.rect_filled(
        Rect::from_center_size(
            Pos2::new(center.x, center.y + hh * 0.52),
            Vec2::new(size.x * 0.52, size.y * 0.34),
        ),
        hw * 0.20,
        shade_color(cloth, 0.62),
    );
    painter.rect_filled(
        Rect::from_center_size(
            Pos2::new(center.x, center.y + hh * 0.06),
            Vec2::new(size.x * 0.82, size.y * 0.50),
        ),
        hw * 0.30,
        cloth,
    );
    for side in [-1.0f32, 1.0] {
        painter.line_segment(
            [
                Pos2::new(center.x + side * hw * 0.40, center.y - hh * 0.06),
                Pos2::new(center.x + side * hw * 0.58, center.y + hh * 0.34),
            ],
            Stroke::new((size.x * 0.10).max(1.0), shade_color(cloth, 0.82)),
        );
    }
    painter.circle_filled(
        Pos2::new(center.x, center.y - hh * 0.52),
        hw * 0.40,
        skin,
    );
    painter.circle_filled(
        Pos2::new(center.x, center.y - hh * 0.66),
        hw * 0.34,
        shade_color(skin, 0.45),
    );
    if covert {
        painter.circle_stroke(
            center,
            hh * 0.78,
            Stroke::new(1.4, Color32::from_rgb(210, 120, 255)),
        );
    }
}

fn draw_interior_walls(
    painter: &egui::Painter,
    b: &Building,
    ground: Rect,
    floor: Rect,
    wall: f32,
    zoom: f32,
) {
    let col = cutaway_wall_color(b.kind);
    let cap = shade_color(col, 1.25);
    let edge = shade_color(col, 0.62);
    for c in [
        Rect::from_min_max(ground.min, Pos2::new(ground.right(), ground.top() + wall)),
        Rect::from_min_max(
            Pos2::new(ground.left(), ground.bottom() - wall),
            Pos2::new(ground.right(), ground.bottom()),
        ),
        Rect::from_min_max(
            Pos2::new(ground.left(), ground.top() + wall),
            Pos2::new(ground.left() + wall, ground.bottom() - wall),
        ),
        Rect::from_min_max(
            Pos2::new(ground.right() - wall, ground.top() + wall),
            Pos2::new(ground.right(), ground.bottom() - wall),
        ),
    ] {
        painter.rect_filled(c, 0.0, cap);
    }
    painter.rect_stroke(
        floor,
        0.0,
        Stroke::new(1.0, edge),
        egui::StrokeKind::Inside,
    );

    // Door: the authoritative entrance tile projected onto the matching edge,
    // with the wall cap cut out so the threshold is a real opening.
    let fw = b.footprint.w.max(1) as f32;
    let fh = b.footprint.h.max(1) as f32;
    let rel_x = ((b.door.0 - b.footprint.x) as f32 + 0.5) / fw;
    let rel_y = ((b.door.1 - b.footprint.y) as f32 + 0.5) / fh;
    let half = 0.5 * zoom;
    let gap = match b.orientation {
        crate::sim::civilization::Orientation::South => Rect::from_min_max(
            Pos2::new(
                ground.left() + rel_x.clamp(0.0, 1.0) * ground.width() - half,
                ground.bottom() - wall,
            ),
            Pos2::new(
                ground.left() + rel_x.clamp(0.0, 1.0) * ground.width() + half,
                ground.bottom(),
            ),
        ),
        crate::sim::civilization::Orientation::North => Rect::from_min_max(
            Pos2::new(
                ground.left() + rel_x.clamp(0.0, 1.0) * ground.width() - half,
                ground.top(),
            ),
            Pos2::new(
                ground.left() + rel_x.clamp(0.0, 1.0) * ground.width() + half,
                ground.top() + wall,
            ),
        ),
        crate::sim::civilization::Orientation::East => Rect::from_min_max(
            Pos2::new(
                ground.right() - wall,
                ground.top() + rel_y.clamp(0.0, 1.0) * ground.height() - half,
            ),
            Pos2::new(
                ground.right(),
                ground.top() + rel_y.clamp(0.0, 1.0) * ground.height() + half,
            ),
        ),
        crate::sim::civilization::Orientation::West => Rect::from_min_max(
            Pos2::new(
                ground.left(),
                ground.top() + rel_y.clamp(0.0, 1.0) * ground.height() - half,
            ),
            Pos2::new(
                ground.left() + wall,
                ground.top() + rel_y.clamp(0.0, 1.0) * ground.height() + half,
            ),
        ),
    };
    painter.rect_filled(gap, 0.0, Color32::from_rgb(124, 96, 62));
    let leaf = gap.shrink2(Vec2::new(
        (gap.width() * 0.20).min(wall * 0.5),
        (gap.height() * 0.20).min(wall * 0.5),
    ));
    painter.rect_filled(leaf, 0.0, Color32::from_rgb(62, 42, 24));
    painter.circle_filled(
        leaf.center(),
        (zoom * 0.035).max(1.0),
        Color32::from_rgb(222, 188, 96),
    );
}

/// Floor treatment per room. Pure drawing: planks, checker tiles, furrows or
/// hazard grids make a sleeping room, kitchen, field and launch bay legible
/// before the furniture is inspected. Geometry stays inside `rr` and scales
/// with zoom; a handful of bounded lines per room keeps the cutaway cheap.
fn draw_room_floor_detail(
    painter: &egui::Painter,
    rr: Rect,
    kind: RoomKind,
    zoom: f32,
    seed: u32,
) {
    let line = Stroke::new(
        (zoom * 0.010).clamp(0.5, 1.2),
        Color32::from_rgba_unmultiplied(28, 24, 20, 70),
    );
    let bright = Stroke::new(
        (zoom * 0.008).clamp(0.4, 0.9),
        Color32::from_rgba_unmultiplied(250, 242, 218, 38),
    );
    let plank_rows = 5;
    match kind {
        RoomKind::Sleeping | RoomKind::Common | RoomKind::Meeting | RoomKind::HearthRoom => {
            for k in 1..plank_rows {
                let y = rr.top() + rr.height() * k as f32 / plank_rows as f32;
                painter.line_segment(
                    [Pos2::new(rr.left() + 1.0, y), Pos2::new(rr.right() - 1.0, y)],
                    line,
                );
            }
            // A soft rug anchors the social rooms.
            if matches!(kind, RoomKind::Common | RoomKind::Meeting | RoomKind::HearthRoom) {
                let rug = Rect::from_center_size(
                    Pos2::new(rr.center().x, rr.top() + rr.height() * 0.66),
                    Vec2::new(rr.width() * 0.40, rr.height() * 0.26),
                );
                painter.rect_filled(rug, 4.0, Color32::from_rgba_unmultiplied(154, 108, 92, 95));
                painter.rect_stroke(
                    rug,
                    4.0,
                    Stroke::new((zoom * 0.012).clamp(0.5, 1.0), Color32::from_rgba_unmultiplied(238, 210, 158, 100)),
                    egui::StrokeKind::Inside,
                );
            }
        }
        RoomKind::Kitchen | RoomKind::Stall => {
            let cells = 4;
            for row in 0..cells {
                for col in 0..cells {
                    if (row + col) % 2 != 0 {
                        continue;
                    }
                    let x = rr.left() + rr.width() * col as f32 / cells as f32;
                    let y = rr.top() + rr.height() * row as f32 / cells as f32;
                    painter.rect_filled(
                        Rect::from_min_size(
                            Pos2::new(x, y),
                            Vec2::new(rr.width() / cells as f32, rr.height() / cells as f32),
                        ),
                        0.0,
                        Color32::from_rgba_unmultiplied(248, 236, 206, 26),
                    );
                }
            }
            painter.line_segment(
                [Pos2::new(rr.left() + 1.0, rr.center().y), Pos2::new(rr.right() - 1.0, rr.center().y)],
                bright,
            );
        }
        RoomKind::WorkshopFloor | RoomKind::Storage | RoomKind::LaunchPad => {
            for k in 1..4 {
                let x = rr.left() + rr.width() * k as f32 / 4.0;
                painter.line_segment(
                    [Pos2::new(x, rr.top() + 1.0), Pos2::new(x, rr.bottom() - 1.0)],
                    line,
                );
            }
            for k in 1..3 {
                let y = rr.top() + rr.height() * k as f32 / 3.0;
                painter.line_segment(
                    [Pos2::new(rr.left() + 1.0, y), Pos2::new(rr.right() - 1.0, y)],
                    line,
                );
            }
        }
        RoomKind::Ward | RoomKind::Apothecary | RoomKind::ControlRoom => {
            for k in 1..5 {
                let x = rr.left() + rr.width() * k as f32 / 5.0;
                painter.line_segment(
                    [Pos2::new(x, rr.top() + 1.0), Pos2::new(x, rr.bottom() - 1.0)],
                    bright,
                );
            }
            painter.line_segment(
                [Pos2::new(rr.left() + 1.0, rr.center().y), Pos2::new(rr.right() - 1.0, rr.center().y)],
                line,
            );
        }
        RoomKind::Field => {
            for k in 0..4 {
                let y = rr.top() + rr.height() * (0.22 + k as f32 * 0.20);
                painter.line_segment(
                    [Pos2::new(rr.left() + 2.0, y), Pos2::new(rr.right() - 2.0, y)],
                    Stroke::new((zoom * 0.012).clamp(0.5, 1.1), Color32::from_rgba_unmultiplied(64, 96, 48, 120)),
                );
            }
            // Deterministic crop tufts avoid a striped-carpet read.
            let h = variant_hash(seed as u64 | 1);
            for k in 0..3 {
                let x = rr.left() + rr.width() * (0.16 + 0.28 * k as f32);
                let y = rr.top() + rr.height() * (0.30 + ((h >> (k * 4)) & 3) as f32 * 0.14);
                painter.line_segment(
                    [Pos2::new(x, y), Pos2::new(x, y - rr.height() * 0.08)],
                    Stroke::new((zoom * 0.012).clamp(0.5, 1.0), Color32::from_rgba_unmultiplied(150, 196, 96, 150)),
                );
            }
        }
        RoomKind::Study | RoomKind::Classroom | RoomKind::Scriptorium => {
            for k in 1..4 {
                let y = rr.top() + rr.height() * k as f32 / 4.0;
                painter.line_segment(
                    [Pos2::new(rr.left() + 1.0, y), Pos2::new(rr.right() - 1.0, y)],
                    line,
                );
            }
            painter.line_segment(
                [Pos2::new(rr.left() + 2.0, rr.top() + rr.height() * 0.18), Pos2::new(rr.right() - 2.0, rr.top() + rr.height() * 0.18)],
                bright,
            );
        }
    }
}

/// Wall-mounted fixtures that name a room at a glance without adding any
/// simulation state: pots in a kitchen, book spines in a study, a pegboard on
/// the workshop floor, crates in storage, screens in a control room, and so on.
fn draw_room_fixture(
    painter: &egui::Painter,
    rr: Rect,
    kind: RoomKind,
    zoom: f32,
    seed: u32,
) -> usize {
    let u = (zoom * 0.020).clamp(1.0, 5.0);
    let anchor = Pos2::new(
        rr.right() - rr.width() * 0.17,
        rr.top() + rr.height() * 0.20,
    );
    let mut draws = 0usize;
    match kind {
        RoomKind::Kitchen => {
            painter.line_segment(
                [Pos2::new(anchor.x - u * 3.0, anchor.y), Pos2::new(anchor.x + u * 3.0, anchor.y)],
                Stroke::new(u * 0.45, Color32::from_rgb(86, 62, 40)),
            );
            draws += 1;
            for k in 0..2 {
                painter.circle_filled(
                    Pos2::new(anchor.x - u * 1.6 + k as f32 * u * 2.2, anchor.y + u * 1.1),
                    u * 0.65,
                    Color32::from_rgb(62, 58, 54),
                );
                draws += 1;
            }
        }
        RoomKind::Study | RoomKind::Classroom | RoomKind::Scriptorium => {
            let shelf = Rect::from_center_size(
                anchor,
                Vec2::new(u * 5.4, u * 2.4),
            );
            painter.rect_filled(shelf, 0.5, Color32::from_rgb(104, 72, 42));
            draws += 1;
            painter.line_segment(
                [Pos2::new(shelf.left() + 0.5, shelf.center().y), Pos2::new(shelf.right() - 0.5, shelf.center().y)],
                Stroke::new(u * 0.35, Color32::from_rgb(58, 40, 24)),
            );
            draws += 1;
            for k in 0..4 {
                let col = match k % 3 {
                    0 => Color32::from_rgb(88, 138, 214),
                    1 => Color32::from_rgb(214, 180, 98),
                    _ => Color32::from_rgb(154, 96, 84),
                };
                painter.rect_filled(
                    Rect::from_min_size(
                        Pos2::new(shelf.left() + u * (0.6 + k as f32 * 1.2), shelf.top() + u * 0.4),
                        Vec2::new(u * 0.65, u * 0.9),
                    ),
                    0.0,
                    col,
                );
                draws += 1;
            }
        }
        RoomKind::WorkshopFloor => {
            let board = Rect::from_center_size(anchor, Vec2::new(u * 5.0, u * 2.2));
            painter.rect_filled(board, 0.5, Color32::from_rgb(120, 94, 58));
            draws += 1;
            for k in 0..3 {
                let x = board.left() + u * (1.0 + k as f32 * 1.4);
                painter.line_segment(
                    [Pos2::new(x, board.top() + u * 0.4), Pos2::new(x, board.bottom() - u * 0.4)],
                    Stroke::new(u * 0.35, Color32::from_rgb(186, 192, 200)),
                );
                draws += 1;
            }
        }
        RoomKind::Storage => {
            for k in 0..2 {
                let box_rect = Rect::from_min_size(
                    Pos2::new(anchor.x - u * 2.8 + k as f32 * u * 1.7, anchor.y - u * (0.4 + k as f32 * 0.6)),
                    Vec2::splat(u * 1.5),
                );
                painter.rect_filled(box_rect, 0.5, Color32::from_rgb(146, 112, 70));
                draws += 1;
                painter.rect_stroke(
                    box_rect,
                    0.5,
                    Stroke::new(u * 0.25, Color32::from_rgb(82, 58, 34)),
                    egui::StrokeKind::Inside,
                );
                draws += 1;
            }
        }
        RoomKind::Ward | RoomKind::Apothecary => {
            let cross = Pos2::new(anchor.x, anchor.y);
            painter.line_segment(
                [Pos2::new(cross.x - u * 1.4, cross.y), Pos2::new(cross.x + u * 1.4, cross.y)],
                Stroke::new(u * 0.9, Color32::from_rgb(220, 84, 88)),
            );
            draws += 1;
            painter.line_segment(
                [Pos2::new(cross.x, cross.y - u * 1.4), Pos2::new(cross.x, cross.y + u * 1.4)],
                Stroke::new(u * 0.9, Color32::from_rgb(220, 84, 88)),
            );
            draws += 1;
            if kind == RoomKind::Apothecary {
                for k in 0..3 {
                    painter.circle_filled(
                        Pos2::new(anchor.x - u * 3.2 + k as f32 * u * 1.2, anchor.y + u * 1.8),
                        u * 0.45,
                        Color32::from_rgb(112, 192, 112),
                    );
                    draws += 1;
                }
            }
        }
        RoomKind::Stall => {
            for k in 0..4 {
                let col = if k % 2 == 0 {
                    Color32::from_rgb(226, 94, 72)
                } else {
                    Color32::from_rgb(242, 230, 186)
                };
                painter.rect_filled(
                    Rect::from_min_size(
                        Pos2::new(anchor.x - u * 3.2 + k as f32 * u * 1.6, anchor.y),
                        Vec2::new(u * 1.55, u * 0.8),
                    ),
                    0.0,
                    col,
                );
                draws += 1;
            }
        }
        RoomKind::Meeting | RoomKind::Common | RoomKind::HearthRoom => {
            let board = Rect::from_center_size(anchor, Vec2::new(u * 4.4, u * 2.2));
            painter.rect_filled(board, 0.5, Color32::from_rgb(168, 136, 92));
            draws += 1;
            painter.rect_stroke(
                board,
                0.5,
                Stroke::new(u * 0.3, Color32::from_rgb(94, 68, 40)),
                egui::StrokeKind::Inside,
            );
            draws += 1;
            painter.rect_filled(
                Rect::from_min_size(
                    Pos2::new(board.left() + u * 0.7, board.top() + u * 0.6),
                    Vec2::new(u * 1.4, u * 0.8),
                ),
                0.0,
                Color32::from_rgb(232, 220, 190),
            );
            draws += 1;
        }
        RoomKind::LaunchPad | RoomKind::ControlRoom => {
            let screen = Rect::from_center_size(anchor, Vec2::new(u * 4.8, u * 2.2));
            painter.rect_filled(screen, 0.5, Color32::from_rgb(38, 56, 66));
            draws += 1;
            painter.rect_stroke(
                screen,
                0.5,
                Stroke::new(u * 0.3, Color32::from_rgb(128, 168, 184)),
                egui::StrokeKind::Inside,
            );
            draws += 1;
            for k in 0..3 {
                let y = screen.top() + u * (0.55 + k as f32 * 0.55);
                painter.line_segment(
                    [Pos2::new(screen.left() + u * 0.6, y), Pos2::new(screen.right() - u * 0.8, y)],
                    Stroke::new(u * 0.25, if k == 1 { Color32::from_rgb(240, 168, 88) } else { Color32::from_rgb(112, 220, 224) }),
                );
                draws += 1;
            }
        }
        RoomKind::Field => {
            painter.rect_filled(
                Rect::from_center_size(anchor, Vec2::new(u * 2.4, u * 1.8)),
                0.5,
                Color32::from_rgb(154, 124, 78),
            );
            draws += 1;
            painter.line_segment(
                [Pos2::new(anchor.x - u * 0.8, anchor.y + u * 0.9), Pos2::new(anchor.x - u * 0.8, anchor.y - u * 0.7)],
                Stroke::new(u * 0.3, Color32::from_rgb(96, 72, 44)),
            );
            draws += 1;
            for k in 0..3 {
                let x = anchor.x - u * 0.8 + (k as f32 - 1.0) * u * 0.5;
                painter.line_segment(
                    [Pos2::new(x, anchor.y - u * 0.7), Pos2::new(x + (k as f32 - 1.0) * u * 0.5, anchor.y - u * 1.3)],
                    Stroke::new(u * 0.25, Color32::from_rgb(154, 198, 92)),
                );
                draws += 1;
            }
        }
        RoomKind::Sleeping => {
            painter.rect_filled(
                Rect::from_center_size(anchor, Vec2::new(u * 3.2, u * 1.8)),
                0.5,
                Color32::from_rgb(88, 76, 118),
            );
            draws += 1;
            painter.circle_filled(
                Pos2::new(anchor.x + u * 0.9, anchor.y),
                u * 0.5,
                Color32::from_rgb(238, 212, 138),
            );
            draws += 1;
            let _ = seed;
        }
    }
    draws
}

/// A tiny room caption at deep zoom. Labels are skipped on cramped rooms so
/// they can never overpaint furniture or leak outside the cutaway.
fn draw_room_caption(painter: &egui::Painter, rr: Rect, kind: RoomKind, zoom: f32) {
    if zoom < 64.0 || rr.width() < 58.0 || rr.height() < 34.0 {
        return;
    }
    let mut name = kind.name();
    if rr.width() < 78.0 {
        name = match kind {
            RoomKind::WorkshopFloor => "Workshop",
            RoomKind::Scriptorium => "Library",
            RoomKind::ControlRoom => "Control",
            RoomKind::HearthRoom => "Hearth",
            _ => name,
        };
    }
    let font = egui::FontId::proportional(8.5);
    let pos = rr.left_top() + Vec2::new(3.0, 2.0);
    let galley = painter.layout_no_wrap(name.to_owned(), font, Color32::from_rgb(238, 230, 210));
    let bg = Rect::from_min_size(pos - Vec2::new(1.5, 0.5), galley.size() + Vec2::new(3.0, 2.0));
    painter.rect_filled(bg, 1.0, Color32::from_rgba_unmultiplied(24, 21, 20, 155));
    painter.galley(pos, galley, Color32::from_rgb(238, 230, 210));
}

// --- 2.5D building volumes --------------------------------------------------
// The packed sprite is still the silhouette/outline layer. These helpers add a
// deterministic roof + south/east facade on top of it so a building reads as a
// solid volume at medium zoom instead of a top-down billboard. All geometry is
// derived from the same rect/style, which keeps doors, banners, chimneys,
// smoke and scaffolding attached to the visible surfaces.

type Rgb = [u8; 3];

fn mix3(a: Rgb, b: Rgb, t: f32) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t) as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t) as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t) as u8,
    ]
}

fn rgb_color(c: Rgb) -> Color32 {
    Color32::from_rgb(c[0], c[1], c[2])
}

fn rgba_color(c: Rgb, a: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c[0], c[1], c[2], a)
}

fn lerp_pos(a: Pos2, b: Pos2, t: f32) -> Pos2 {
    let t = t.clamp(0.0, 1.0);
    Pos2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
}

// --- Electric night lighting -------------------------------------------------
// Electricity is derived state (`civ.power`). A building only receives these
// lights when the grid reports it as powered, so pre-electric and brownout
// settlements keep the current dark night. Geometry is rect-only and bounded:
// windows, a doorway seam and a small porch pool, all keyed on the stable
// building seed. No full-screen wash is ever painted over citizens.

/// Which facade panes a powered building may light. Houses and civic buildings
/// carry three, workshops two; farm plots are fields and carry none.
fn electric_window_slots(kind: BuildingKind) -> usize {
    match kind {
        BuildingKind::FarmPlot => 0,
        BuildingKind::Hut | BuildingKind::Hearth | BuildingKind::Barn => 1,
        BuildingKind::Workshop
        | BuildingKind::Lab
        | BuildingKind::Market
        | BuildingKind::Launchpad => 2,
        BuildingKind::House
        | BuildingKind::Estate
        | BuildingKind::Clinic
        | BuildingKind::Academy => 3,
    }
}

/// Light level relative to a home. Homes are the brightest anchor at night;
/// workshops and barns are visibly dimmer work lighting.
fn electric_light_intensity(kind: BuildingKind) -> f32 {
    match kind {
        BuildingKind::House => 1.0,
        BuildingKind::Estate => 1.08,
        BuildingKind::Clinic => 0.92,
        BuildingKind::Academy => 0.88,
        BuildingKind::Hearth => 0.82,
        BuildingKind::Hut => 0.70,
        BuildingKind::Lab => 0.68,
        BuildingKind::Market => 0.66,
        BuildingKind::Workshop => 0.58,
        BuildingKind::Launchpad => 0.54,
        BuildingKind::Barn => 0.48,
        BuildingKind::FarmPlot => 0.0,
    }
}

/// Window placement fractions across the visible facade, widest count last.
fn electric_window_fractions(count: usize) -> &'static [f32] {
    match count {
        0 => &[],
        1 => &[0.5],
        2 => &[0.30, 0.70],
        _ => &[0.22, 0.50, 0.78],
    }
}

/// One building's electric night plan. Pure and derived so tests can assert
/// power/day/zoom gates without a GPU or a painter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ElectricLightPlan {
    /// Bitmask of lit facade panes.
    windows: u8,
    door: bool,
    pool: bool,
}

impl ElectricLightPlan {
    fn lit_windows(self) -> u32 {
        self.windows.count_ones()
    }

    fn is_dark(self) -> bool {
        self.windows == 0 && !self.door && !self.pool
    }

    fn draws(self) -> usize {
        self.lit_windows() as usize * 2
            + if self.door { 2 } else { 0 }
            + if self.pool { 2 } else { 0 }
    }
}

/// Decide the night lights for one building.
///
/// `powered` must come from the derived grid (`civ.power.powered(id)`), never
/// from an era or a global "electricity researched" flag. The stable seed is
/// used only for window variation, so the same building keeps the same lit
/// pattern across frames and saves.
fn electric_light_plan(
    powered: bool,
    night: f32,
    zoom: f32,
    seed: u32,
    kind: BuildingKind,
) -> ElectricLightPlan {
    if !powered
        || kind == BuildingKind::FarmPlot
        || night <= ELECTRIC_LIGHT_MIN_NIGHT
        || !night.is_finite()
        || zoom < ELECTRIC_LIGHT_MIN_ZOOM
    {
        return ElectricLightPlan::default();
    }

    let slots = electric_window_slots(kind).min(MAX_ELECTRIC_WINDOWS);
    let mut windows = 0u8;
    for slot in 0..slots {
        let h = variant_hash(
            seed as u64
                ^ ELECTRIC_LIGHT_HASH_SALT
                ^ (slot as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        // One pane in four stays off, keyed only by the building seed. A
        // powered structure still lights at least one pane below.
        if h % 4 != 0 {
            windows |= 1 << slot;
        }
    }
    if windows == 0 {
        windows = 1;
    }

    ElectricLightPlan {
        windows,
        door: true,
        pool: true,
    }
}

/// Alpha for a warm electric source. Daylight is exactly zero; the whole pass
/// fades in with the same night factor as the rest of the world grade.
fn electric_light_alpha(base: f32, intensity: f32, night: f32) -> u8 {
    let n = night.clamp(0.0, 1.0);
    (base * intensity.max(0.0) * n)
        .round()
        .clamp(0.0, 255.0) as u8
}

/// Faint cool pool on a powered street. It scales with both real coverage and
/// the night factor and stays below the ground grade so it never glows by day.
fn street_pool_alpha(coverage: f32, night: f32) -> u8 {
    let c = coverage.clamp(0.0, 1.0);
    let n = night.clamp(0.0, 1.0);
    (c * n * 26.0).round().clamp(0.0, 26.0) as u8
}

/// A paved street tile that carries a powered building's service drop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PoweredStreetLight {
    x: i32,
    y: i32,
    junction: bool,
}

/// Find the nearest paved street tile around a building footprint.
///
/// The scan uses the same reach as the power derivation (`ROAD_REACH_TILES`)
/// and accepts only paved/asphalt surfaces, so a dirt-age street stays dark
/// even if a workshop generator exists. It is bounded to the footprint margin
/// and never scans the planet.
fn powered_street_light_for(planet: &Planet, b: &Building) -> Option<PoweredStreetLight> {
    let pad = crate::sim::power_grid::ROAD_REACH_TILES;
    let rect = b.footprint;
    let door_x = b.door.0 as f32;
    let door_y = b.door.1 as f32;
    let min_surface = RoadSurface::Paved as u8;
    let mut best: Option<(f32, i32, i32)> = None;

    for iy in (rect.y - pad)..=(rect.bottom() - 1 + pad) {
        if iy < 0 || iy >= GRID_H as i32 {
            continue;
        }
        for ix in (rect.x - pad)..=(rect.right() - 1 + pad) {
            let inside =
                ix >= rect.x && ix < rect.right() && iy >= rect.y && iy < rect.bottom();
            if inside {
                continue;
            }
            let wx = ix.rem_euclid(GRID_W as i32) as usize;
            let idx = iy as usize * GRID_W + wx;
            if planet.road.get(idx).copied().unwrap_or(0) < ROAD_TILE_MIN
                || planet.road_surface.get(idx).copied().unwrap_or(0) < min_surface
            {
                continue;
            }
            let dx = wrap_tile_dx(ix as f32 - door_x);
            let dy = iy as f32 - door_y;
            let d2 = dx * dx + dy * dy;
            if best.map(|(bd, _, _)| d2 < bd).unwrap_or(true) {
                best = Some((d2, ix, iy));
            }
        }
    }

    let (_, x, y) = best?;
    Some(PoweredStreetLight {
        x,
        y,
        junction: road_tile_is_junction(planet, x, y),
    })
}

/// A junction is a road tile with at least one road neighbour on both axes.
fn road_tile_is_junction(planet: &Planet, x: i32, y: i32) -> bool {
    let is_road = |x: i32, y: i32| {
        if y < 0 || y >= GRID_H as i32 {
            return false;
        }
        let wx = x.rem_euclid(GRID_W as i32) as usize;
        planet
            .road
            .get(y as usize * GRID_W + wx)
            .copied()
            .unwrap_or(0)
            >= ROAD_TILE_MIN
    };
    let horizontal = is_road(x - 1, y) || is_road(x + 1, y);
    let vertical = is_road(x, y - 1) || is_road(x, y + 1);
    horizontal && vertical
}

/// Paint one softly cool street pool. One rect for a straight service drop,
/// two for a paved junction; both are crisp and aligned to the road tile.
fn draw_powered_street_light(
    painter: &egui::Painter,
    light: PoweredStreetLight,
    map_rect: Rect,
    zoom: f32,
    alpha: u8,
) -> usize {
    if alpha == 0 {
        return 0;
    }
    let center = Pos2::new(
        map_rect.left() + (light.x as f32 + 0.5) * zoom,
        map_rect.top() + (light.y as f32 + 0.5) * zoom,
    );
    let size = if light.junction {
        Vec2::splat((zoom * 0.92).max(1.0))
    } else {
        Vec2::new((zoom * 0.72).max(1.0), (zoom * 0.34).max(1.0))
    };
    painter.rect_filled(
        Rect::from_center_size(center, size),
        0.0,
        Color32::from_rgba_unmultiplied(148, 190, 232, alpha),
    );
    if light.junction {
        painter.rect_filled(
            Rect::from_center_size(
                center,
                Vec2::new((size.x * 0.36).max(1.0), (size.y * 0.36).max(1.0)),
            ),
            0.0,
            Color32::from_rgba_unmultiplied(222, 232, 246, alpha.saturating_add(8)),
        );
        2
    } else {
        1
    }
}

#[inline]
fn building_has_volume(kind: BuildingKind) -> bool {
    VOLUME_BUILDING_KINDS.contains(&kind)
}

/// Service buildings whose frontage should be recognisable at normal zoom.
/// The silhouettes are attached to the facade (or the footprint for
/// barn/launchpad), never to a separate floating prop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum FacadeIdentity {
    Home,
    Workshop,
    Market,
    Lab,
    Barn,
    Launchpad,
}

fn facade_identity(kind: BuildingKind) -> Option<FacadeIdentity> {
    match kind {
        BuildingKind::House => Some(FacadeIdentity::Home),
        BuildingKind::Workshop => Some(FacadeIdentity::Workshop),
        BuildingKind::Market => Some(FacadeIdentity::Market),
        BuildingKind::Lab => Some(FacadeIdentity::Lab),
        BuildingKind::Barn => Some(FacadeIdentity::Barn),
        BuildingKind::Launchpad => Some(FacadeIdentity::Launchpad),
        _ => None,
    }
}

/// Exact number of painter primitives emitted by the identity kits. The
/// `building_draw_budget` model uses this so the debug guard stays honest.
fn facade_identity_draw_count(kind: BuildingKind) -> usize {
    match facade_identity(kind) {
        Some(FacadeIdentity::Home) => 8,
        Some(FacadeIdentity::Workshop) => 8,
        Some(FacadeIdentity::Market) => 9,
        Some(FacadeIdentity::Lab) => 6,
        Some(FacadeIdentity::Barn) => 7,
        Some(FacadeIdentity::Launchpad) => 6,
        None => 0,
    }
}

/// Per-building visual size in pixels. This is derived from the authoritative
/// tile footprint, never from a screen-space constant:
///
/// * width  = `footprint.w * zoom` (exactly the reserved tiles)
/// * height = `footprint.h * zoom` plus an explicit pseudo-3D rise that is
///   also expressed in tiles, so the whole silhouette scales linearly with
///   zoom just like terrain.
///
/// The old implementation used `zoom * 2.5 * span^0.6` clamped to `[11, 72]`
/// px. That floor made far-zoom buildings float above (and dwarf) their lot,
/// while the ceiling froze their size at deep zoom.
fn building_visual_size(zoom: f32, b: &Building) -> Vec2 {
    let fw = b.footprint.w.max(1) as f32;
    let fh = b.footprint.h.max(1) as f32;
    let ground_w = fw * zoom;
    let ground_h = fh * zoom;
    Vec2::new(ground_w, ground_h + building_uplift_tiles(b) * zoom)
}

/// Explicit 2.5D height above the ground plane, in tiles. It is intentionally
/// proportional to the footprint depth so every building keeps the same
/// apparent scale as the terrain around it.
fn building_uplift_tiles(b: &Building) -> f32 {
    let depth = b.footprint.h.max(1) as f32;
    let factor = match b.kind {
        BuildingKind::Hearth | BuildingKind::FarmPlot => 0.08,
        BuildingKind::Launchpad => 0.18,
        BuildingKind::Market => 0.32,
        BuildingKind::Hut | BuildingKind::Barn => 0.40,
        BuildingKind::House | BuildingKind::Workshop => 0.52,
        _ => 0.58,
    };
    depth * factor
}

/// Reserved ground rectangle in screen space. Selection, construction plots,
/// shadows and the building base all use this exact rectangle, so the drawing
/// can never drift away from the simulation footprint.
fn building_footprint_rect(map_rect: Rect, zoom: f32, b: &Building) -> Rect {
    let fw = b.footprint.w.max(1) as f32;
    let fh = b.footprint.h.max(1) as f32;
    Rect::from_min_size(
        Pos2::new(
            map_rect.left() + b.footprint.x as f32 * zoom,
            map_rect.top() + b.footprint.y as f32 * zoom,
        ),
        Vec2::new(fw * zoom, fh * zoom),
    )
}

/// Full silhouette rect: same width as the footprint and bottom-anchored on the
/// footprint's south edge (bottom-centre on the ground), extended upward by the
/// explicit 2.5D rise. This removes the old centre-anchored "floating model".
fn building_visual_rect(ground: Rect, zoom: f32, b: &Building) -> Rect {
    let size = building_visual_size(zoom, b);
    Rect::from_min_max(
        Pos2::new(ground.center().x - size.x * 0.5, ground.bottom() - size.y),
        Pos2::new(ground.center().x + size.x * 0.5, ground.bottom()),
    )
}

/// Roof pitch/eave/palette for the visible volume. Material drives the base
/// silhouette, culture and era bend it, wealth adds trim/height, and a stable
/// per-building jitter prevents rows of identical roofs.
#[derive(Clone, Copy, Debug, PartialEq)]
struct RoofStyle {
    pitch: f32,
    eave_overhang: f32,
    facade_depth: f32,
    side_depth: f32,
    side_lift: f32,
    ridge_inset: f32,
    wall: Rgb,
    wall_side: Rgb,
    wall_light: Rgb,
    roof: Rgb,
    roof_side: Rgb,
    roof_shadow: Rgb,
    roof_light: Rgb,
    trim: Rgb,
    door: Rgb,
    glass: Rgb,
    glass_glint: Rgb,
    outline: Rgb,
    /// Workshop roofs gain sawtooth monitors and rooftop machinery once the
    /// material family reaches masonry/industrial construction.
    industrial_roof: bool,
    /// Hide/wattle shelters. The volume shell suppresses glazing, chimneys and
    /// industrial rooftop details for these.
    primitive: bool,
}

fn roof_style_for(
    kind: BuildingKind,
    material: BuildingMaterial,
    culture: CultureStyle,
    wealth: WealthTier,
    era: TechEra,
    seed: u32,
) -> RoofStyle {
    let wealth_i = wealth.index() as f32;
    let era_i = era as u8 as f32;
    let jitter = |salt: u32| -> f32 {
        let h = variant_hash((seed as u64).wrapping_mul(0x9E37_79B9) ^ salt as u64);
        (h & 0xffff) as f32 / 65535.0 - 0.5
    };

    let base_pitch = match material {
        BuildingMaterial::Hide => 0.26,
        BuildingMaterial::Wattle => 0.48,
        BuildingMaterial::Thatch => 0.50,
        BuildingMaterial::Timber => 0.44,
        BuildingMaterial::Brick => 0.38,
        BuildingMaterial::Stone => 0.33,
        BuildingMaterial::Concrete => 0.24,
        BuildingMaterial::SteelGlass => 0.18,
    };
    let culture_pitch = match culture {
        CultureStyle::Timberland => 0.012,
        CultureStyle::Sunstone => -0.045,
        CultureStyle::Verdant => 0.0,
        CultureStyle::Highland => 0.045,
    };
    let kind_pitch = match kind {
        BuildingKind::Estate => 0.02,
        BuildingKind::Market => 0.015,
        BuildingKind::Workshop => 0.01,
        BuildingKind::Academy => -0.01,
        BuildingKind::Lab => -0.03,
        _ => 0.0,
    };
    let pitch = (base_pitch + culture_pitch + kind_pitch - era_i * 0.0025
        + wealth_i * 0.006
        + jitter(0x11) * 0.02)
        .clamp(0.14, 0.58);

    let kind_depth = match kind {
        BuildingKind::Hut => 0.22,
        BuildingKind::House => 0.26,
        BuildingKind::Estate => 0.32,
        BuildingKind::Clinic => 0.28,
        BuildingKind::Academy => 0.31,
        BuildingKind::Workshop => 0.27,
        BuildingKind::Lab => 0.33,
        BuildingKind::Market => 0.25,
        BuildingKind::Launchpad => 0.16,
        BuildingKind::FarmPlot => 0.10,
        BuildingKind::Barn => 0.18,
        BuildingKind::Hearth => 0.12,
    };
    let facade_depth =
        (kind_depth + era_i * 0.004 + wealth_i * 0.012 + jitter(0x22) * 0.012).clamp(0.16, 0.38);

    let eave_overhang = (0.035
        + wealth_i * 0.008
        + match culture {
            CultureStyle::Timberland => 0.010,
            CultureStyle::Sunstone => 0.016,
            CultureStyle::Verdant => 0.012,
            CultureStyle::Highland => 0.006,
        }
        + match kind {
            BuildingKind::Market | BuildingKind::Estate => 0.008,
            _ => 0.0,
        })
    .clamp(0.03, 0.085);

    let side_depth = (0.11
        + wealth_i * 0.018
        + match culture {
            CultureStyle::Timberland => 0.0,
            CultureStyle::Sunstone => -0.012,
            CultureStyle::Verdant => 0.008,
            CultureStyle::Highland => 0.022,
        }
        + match kind {
            BuildingKind::Estate | BuildingKind::Market => 0.025,
            BuildingKind::Lab => 0.015,
            _ => 0.0,
        })
    .clamp(0.07, 0.22);
    let side_lift = (0.035 + side_depth * 0.4).clamp(0.035, 0.11);
    let ridge_inset = (0.13 + (1.0 - pitch) * 0.24 + wealth_i * 0.008).clamp(0.12, 0.34);

    let culture_wall = match culture {
        CultureStyle::Timberland => [150, 106, 64],
        CultureStyle::Sunstone => [222, 190, 136],
        CultureStyle::Verdant => [172, 142, 94],
        CultureStyle::Highland => [146, 148, 152],
    };
    let culture_roof = match culture {
        CultureStyle::Timberland => [92, 64, 42],
        CultureStyle::Sunstone => [196, 136, 76],
        CultureStyle::Verdant => [128, 138, 62],
        CultureStyle::Highland => [80, 96, 118],
    };
    let (wall_base, roof_base) = match material {
        BuildingMaterial::Hide => (
            mix3([198, 170, 132], culture_wall, 0.20),
            mix3([150, 116, 80], culture_roof, 0.24),
        ),
        BuildingMaterial::Wattle => (
            mix3([158, 118, 76], culture_wall, 0.42),
            mix3([182, 148, 84], culture_roof, 0.20),
        ),
        BuildingMaterial::Thatch => (
            mix3(culture_wall, [168, 122, 68], 0.25),
            mix3([178, 146, 84], culture_roof, 0.18),
        ),
        BuildingMaterial::Timber => ([224, 208, 176], mix3(culture_roof, [92, 64, 42], 0.35)),
        BuildingMaterial::Brick => (
            mix3([158, 84, 60], culture_wall, 0.12),
            mix3(culture_roof, [164, 84, 60], 0.48),
        ),
        BuildingMaterial::Stone => (
            mix3([136, 138, 142], culture_wall, 0.13),
            mix3(culture_roof, [102, 106, 114], 0.38),
        ),
        BuildingMaterial::Concrete => (mix3([176, 178, 180], culture_wall, 0.10), [150, 152, 156]),
        BuildingMaterial::SteelGlass => (mix3([92, 106, 120], culture_wall, 0.08), [74, 90, 108]),
    };
    let wall = mix3(wall_base, [242, 232, 212], wealth_i * 0.018);
    let roof = mix3(roof_base, [240, 232, 212], wealth_i * 0.022);
    let trim = if material == BuildingMaterial::SteelGlass {
        [128, 180, 198]
    } else {
        match wealth {
            WealthTier::Humble => [104, 68, 42],
            WealthTier::Comfortable => [214, 180, 92],
            WealthTier::Wealthy => [248, 214, 108],
        }
    };
    let glass = if material.index() >= BuildingMaterial::Concrete.index() {
        [84, 134, 154]
    } else {
        [66, 84, 96]
    };

    RoofStyle {
        pitch,
        eave_overhang,
        facade_depth,
        side_depth,
        side_lift,
        ridge_inset,
        wall,
        wall_side: mix3(wall, [32, 34, 42], 0.30),
        wall_light: mix3(wall, [250, 244, 226], 0.20),
        roof,
        roof_side: mix3(roof, [24, 28, 36], 0.32),
        roof_shadow: mix3(roof, [18, 20, 26], 0.55),
        roof_light: mix3(roof, [246, 240, 224], 0.28 + wealth_i * 0.05),
        trim,
        door: [52, 32, 18],
        glass,
        glass_glint: [196, 230, 238],
        outline: [26, 22, 26],
        industrial_roof: kind == BuildingKind::Workshop
            && material.has_industrial_roof(),
        primitive: material.is_primitive(),
    }
}

/// Pixel-space roof measurements. Kept separate from drawing so geometry can
/// be tested across the whole material/culture/wealth matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
struct RoofGeometry {
    facade_depth_px: f32,
    eave_overhang_px: f32,
    roof_rise_px: f32,
    side_depth_px: f32,
    side_lift_px: f32,
    ridge_inset_px: f32,
}

/// All measurements are pure fractions of the supplied world-space rect, so a
/// building's silhouette keeps scaling linearly with zoom. Absolute pixel
/// floors used to pin the facade/roof to legible sizes at every zoom; that is
/// exactly what made far-zoom buildings look oversized and deep-zoom roofs
/// stop growing.
fn roof_geometry(width: f32, height: f32, style: &RoofStyle) -> RoofGeometry {
    let width = width.max(0.0);
    let height = height.max(0.0);
    RoofGeometry {
        facade_depth_px: height * style.facade_depth,
        eave_overhang_px: width * style.eave_overhang,
        roof_rise_px: width * style.pitch,
        side_depth_px: width * style.side_depth,
        side_lift_px: height * style.side_lift,
        ridge_inset_px: width * style.ridge_inset,
    }
}

#[derive(Clone, Debug, PartialEq)]
struct BuildingVolume {
    style: RoofStyle,
    geom: RoofGeometry,
    rect: Rect,
    left: f32,
    right: f32,
    base_y: f32,
    eave_y: f32,
    ridge_y: f32,
    eave_left: f32,
    eave_right: f32,
    ridge_l: Pos2,
    ridge_r: Pos2,
}

impl BuildingVolume {
    fn new(rect: Rect, style: RoofStyle) -> Self {
        let geom = roof_geometry(rect.width(), rect.height(), &style);
        let left = rect.left() + rect.width() * 0.055;
        let right = rect.right() - rect.width() * 0.055;
        let base_y = rect.bottom() - rect.height() * 0.035;
        let eave_y = base_y - geom.facade_depth_px;
        let ridge_y = eave_y - geom.roof_rise_px;
        let eave_left = left - geom.eave_overhang_px;
        let eave_right = right + geom.eave_overhang_px;
        let shift = geom.side_depth_px * 0.45;
        let mut ridge_lx = left + geom.ridge_inset_px + shift;
        let mut ridge_rx = right - geom.ridge_inset_px + shift;
        if ridge_lx >= ridge_rx - 1.0 {
            let mid = (left + right) * 0.5 + shift;
            ridge_lx = mid - 1.0;
            ridge_rx = mid + 1.0;
        }
        Self {
            style,
            geom,
            rect,
            left,
            right,
            base_y,
            eave_y,
            ridge_y,
            eave_left,
            eave_right,
            ridge_l: Pos2::new(ridge_lx, ridge_y),
            ridge_r: Pos2::new(ridge_rx, ridge_y),
        }
    }

    fn width(&self) -> f32 {
        self.right - self.left
    }

    fn facade(&self) -> Rect {
        Rect::from_min_max(
            Pos2::new(self.left, self.eave_y),
            Pos2::new(self.right, self.base_y),
        )
    }

    fn foundation_shadow(&self) -> Rect {
        let pad = self.width() * 0.04;
        Rect::from_min_max(
            Pos2::new(
                self.eave_left - pad,
                self.base_y - self.rect.height() * 0.005,
            ),
            Pos2::new(
                self.eave_right + self.geom.side_depth_px + pad,
                self.base_y + self.rect.height() * 0.055,
            ),
        )
    }

    /// Dark rear roof/attic plane. It also masks the old flat sprite roof, so
    /// low-pitch material variants never leak a second silhouette above the
    /// new ridge.
    fn roof_underlay(&self) -> [Pos2; 4] {
        let top = self.rect.top() + self.rect.height() * 0.025;
        [
            Pos2::new(self.eave_left, self.eave_y),
            Pos2::new(self.left, top),
            Pos2::new(self.right + self.geom.side_depth_px, top),
            Pos2::new(self.eave_right, self.eave_y),
        ]
    }

    fn south_roof(&self) -> [Pos2; 4] {
        [
            Pos2::new(self.eave_left, self.eave_y),
            Pos2::new(self.eave_right, self.eave_y),
            self.ridge_r,
            self.ridge_l,
        ]
    }

    fn east_roof(&self) -> [Pos2; 3] {
        [
            Pos2::new(self.eave_right, self.eave_y),
            Pos2::new(
                self.eave_right + self.geom.side_depth_px,
                self.eave_y - self.geom.side_lift_px,
            ),
            self.ridge_r,
        ]
    }

    fn east_facade(&self) -> [Pos2; 4] {
        [
            Pos2::new(self.right, self.base_y),
            Pos2::new(
                self.right + self.geom.side_depth_px,
                self.base_y - self.geom.side_lift_px,
            ),
            Pos2::new(
                self.right + self.geom.side_depth_px,
                self.eave_y - self.geom.side_lift_px,
            ),
            Pos2::new(self.right, self.eave_y),
        ]
    }

    fn roof_row(&self, t: f32) -> [Pos2; 2] {
        [
            lerp_pos(Pos2::new(self.eave_left, self.eave_y), self.ridge_l, t),
            lerp_pos(Pos2::new(self.eave_right, self.eave_y), self.ridge_r, t),
        ]
    }

    /// Door stays on the camera-facing south wall even when the simulation
    /// entrance is on the hidden north/west side. Its horizontal tile position
    /// is preserved and clamped inside the facade so it can never clip.
    fn door_rect(&self, b: &Building) -> Rect {
        let fw = b.footprint.w.max(1) as f32;
        let rel = ((b.door.0 - b.footprint.x) as f32 + 0.5) / fw;
        let width = (self.width() / fw * 0.65).min(self.width() * 0.22);
        let height = (self.facade().height() * 0.58).min(self.rect.height() * 0.24);
        // Keep the door on the visible facade, never hugging an outer corner
        // (the simulation entrance can sit on the hidden east/west side).
        let anchor = self.left + rel.clamp(0.28, 0.72) * self.width();
        let cx = anchor.clamp(self.left + width * 0.6, self.right - width * 0.6);
        let bottom = self.base_y - self.rect.height() * 0.012;
        Rect::from_min_max(
            Pos2::new(cx - width * 0.5, bottom - height),
            Pos2::new(cx + width * 0.5, bottom),
        )
    }

    fn banner_rect(&self, seed: u32) -> Rect {
        let fh = self.facade().height();
        let bw = self.width() * 0.11;
        let bh = (fh * 0.52).min(fh * 0.85);
        let x = if seed & 1 == 0 {
            self.left + self.width() * 0.12
        } else {
            self.right - self.width() * 0.12 - bw
        };
        let top = self.eave_y + fh * 0.10;
        let bottom = (top + bh).min(self.base_y - 1.0).max(top + 1.0);
        Rect::from_min_max(Pos2::new(x, top), Pos2::new(x + bw, bottom))
    }

    fn chimney_rect(&self, seed: u32) -> Rect {
        let t = 0.58 + ((seed >> 3) & 3) as f32 * 0.06;
        let x = self.ridge_l.x + (self.ridge_r.x - self.ridge_l.x) * t;
        let w = self.width() * 0.10;
        let top = self.ridge_y - self.rect.height() * 0.12;
        let bottom = self.ridge_y + self.rect.height() * 0.03;
        Rect::from_min_max(Pos2::new(x - w * 0.5, top), Pos2::new(x + w * 0.5, bottom))
    }

    fn chimney_top(&self, seed: u32) -> Pos2 {
        let r = self.chimney_rect(seed);
        Pos2::new(r.center().x, r.top())
    }

    fn bounds(&self) -> Rect {
        Rect::from_min_max(
            Pos2::new(self.eave_left, self.ridge_y - self.rect.height() * 0.10),
            Pos2::new(
                self.eave_right + self.geom.side_depth_px,
                self.base_y + self.rect.height() * 0.05,
            ),
        )
    }
}

/// Door rectangle in screen space. The 2.5D volume owns the facade door; a
/// billboard/close-up building uses the same ground-anchored rectangle as the
/// legacy top-down door so the electric seam lands on the real entrance.
fn electric_door_rect(ground: Rect, b: &Building, volume: Option<&BuildingVolume>) -> Rect {
    if let Some(v) = volume {
        return v.door_rect(b);
    }
    let fw = b.footprint.w.max(1) as f32;
    let rel = ((b.door.0 - b.footprint.x) as f32 + 0.5) / fw;
    let center = Pos2::new(
        ground.left() + rel.clamp(0.28, 0.72) * ground.width(),
        ground.bottom() - ground.height() * 0.16,
    );
    let vertical = matches!(
        b.orientation,
        crate::sim::civilization::Orientation::North
            | crate::sim::civilization::Orientation::South
    );
    let size = if vertical {
        Vec2::new(ground.width() * 0.22, ground.height() * 0.26)
    } else {
        Vec2::new(ground.width() * 0.14, ground.height() * 0.22)
    };
    Rect::from_center_size(center, size)
}

/// Warm porch light on the ground at the door. Painted before the building
/// sprite, so the structure covers its top half and only a crisp pool remains
/// on the lot. Two nested rects, never a radial overlay.
fn draw_electric_ground_pool(
    painter: &egui::Painter,
    ground: Rect,
    b: &Building,
    volume: Option<&BuildingVolume>,
    plan: ElectricLightPlan,
    kind: BuildingKind,
    night: f32,
) -> usize {
    if !plan.pool {
        return 0;
    }
    let intensity = electric_light_intensity(kind);
    let alpha = electric_light_alpha(64.0, intensity, night);
    if alpha == 0 {
        return 0;
    }
    let door = electric_door_rect(ground, b, volume);
    let center = Pos2::new(door.center().x, ground.bottom() - ground.height() * 0.035);
    let outer = Rect::from_center_size(
        center,
        Vec2::new(
            (ground.width() * 0.74).max(1.0),
            (ground.height() * 0.22).max(1.0),
        ),
    );
    painter.rect_filled(
        outer,
        0.0,
        Color32::from_rgba_unmultiplied(255, 176, 72, alpha),
    );
    painter.rect_filled(
        Rect::from_center_size(
            center,
            Vec2::new(
                (outer.width() * 0.48).max(1.0),
                (outer.height() * 0.55).max(1.0),
            ),
        ),
        0.0,
        Color32::from_rgba_unmultiplied(255, 218, 138, alpha.saturating_add(18)),
    );
    2
}

/// Lit windows and glowing doorway. Both reuse the facade geometry already
/// used by the shell and door passes, so they stay attached at every zoom.
fn draw_electric_facade_lights(
    painter: &egui::Painter,
    ground: Rect,
    b_rect: Rect,
    b: &Building,
    volume: Option<&BuildingVolume>,
    plan: ElectricLightPlan,
    kind: BuildingKind,
    night: f32,
    zoom: f32,
) -> usize {
    if plan.is_dark() {
        return 0;
    }
    let intensity = electric_light_intensity(kind);
    if intensity <= 0.0 {
        return 0;
    }
    let mut draws = 0usize;

    let slots = electric_window_slots(kind).min(MAX_ELECTRIC_WINDOWS);
    for (slot, &frac) in electric_window_fractions(slots).iter().enumerate() {
        if plan.windows & (1 << slot) == 0 {
            continue;
        }
        let win = if let Some(v) = volume {
            let facade = v.facade();
            let fh = facade.height();
            let ww = (v.width() * 0.10).max(1.0);
            let wh = (fh * 0.24).max(1.0);
            let cx = v.left + v.width() * frac;
            let top = v.eave_y + fh * 0.12;
            Rect::from_min_size(Pos2::new(cx - ww * 0.5, top), Vec2::new(ww, wh))
        } else {
            let ww = (b_rect.width() * 0.10).max(1.2);
            let wh = (b_rect.height() * 0.10).max(1.5);
            let cx = b_rect.left() + b_rect.width() * frac;
            let top = b_rect.top() + b_rect.height() * 0.26;
            Rect::from_min_size(Pos2::new(cx - ww * 0.5, top), Vec2::new(ww, wh))
        };
        let alpha = electric_light_alpha(206.0, intensity, night);
        if alpha == 0 {
            continue;
        }
        painter.rect_filled(
            win,
            0.0,
            Color32::from_rgba_unmultiplied(255, 188, 86, alpha),
        );
        painter.rect_filled(
            Rect::from_center_size(
                win.center(),
                Vec2::new(win.width() * 0.44, win.height() * 0.62),
            ),
            0.0,
            Color32::from_rgba_unmultiplied(255, 238, 176, alpha.saturating_add(28)),
        );
        draws += 2;
    }

    if plan.door {
        let door = electric_door_rect(ground, b, volume);
        let glow = electric_light_alpha(84.0, intensity, night);
        if glow > 0 {
            // A narrow halo plus a warm seam inside the already-painted door.
            painter.rect_filled(
                door.expand((zoom * 0.09).clamp(0.8, 2.4)),
                0.0,
                Color32::from_rgba_unmultiplied(255, 164, 64, glow),
            );
            painter.rect_filled(
                Rect::from_min_max(
                    Pos2::new(
                        door.left() + door.width() * 0.20,
                        door.top() + door.height() * 0.28,
                    ),
                    Pos2::new(
                        door.right() - door.width() * 0.20,
                        door.bottom() - door.height() * 0.06,
                    ),
                ),
                0.0,
                Color32::from_rgba_unmultiplied(
                    255,
                    206,
                    120,
                    glow.saturating_add(90),
                ),
            );
            draws += 2;
        }
    }

    draws
}

/// Draw-count model used by the tests. Keeping the arithmetic beside the
/// renderer makes accidental shape explosions visible in review.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct BuildingDrawBudget {
    shell: usize,
    finish: usize,
    construction: usize,
    images: usize,
}

impl BuildingDrawBudget {
    fn total(self) -> usize {
        self.shell + self.finish + self.construction + self.images
    }
}

fn volume_shell_draw_count(kind: BuildingKind, zoom: f32, finished: bool) -> usize {
    let mut n = 14; // shadow, 2 walls, plinth, highlight, underlay, 2 roof faces, 2 ridge, 2 eaves
    if zoom >= BUILDING_ROOF_TEXTURE_ZOOM {
        n += 2;
    }
    if zoom >= BUILDING_WINDOW_ZOOM {
        n += 4;
    }
    if zoom >= BUILDING_CHIMNEY_ZOOM && matches!(kind, BuildingKind::House | BuildingKind::Workshop)
    {
        n += 2;
    }
    // Industrial rooftop silhouette: glazed sawtooth monitors and a vent/tank
    // cluster. Only finished workshops pay for it; scaffolding sites stay lean.
    if finished && kind == BuildingKind::Workshop {
        if zoom >= BUILDING_ROOF_TEXTURE_ZOOM {
            n += 3;
        }
        if zoom >= BUILDING_CHIMNEY_ZOOM {
            n += 4;
        }
    }
    n
}

fn building_draw_budget(
    kind: BuildingKind,
    zoom: f32,
    under_construction: bool,
) -> BuildingDrawBudget {
    if !building_has_volume(kind) || zoom < BUILDING_VOLUME_MIN_ZOOM {
        return BuildingDrawBudget::default();
    }
    let shell = volume_shell_draw_count(kind, zoom, !under_construction);
    if under_construction {
        return BuildingDrawBudget {
            shell,
            finish: 0,
            construction: 14,
            images: 1,
        };
    }
    let mut finish = 5 + facade_identity_draw_count(kind); // door (3) + banner (2) + frontage kit
    if zoom >= BUILDING_CHIMNEY_ZOOM && matches!(kind, BuildingKind::House | BuildingKind::Workshop)
    {
        finish += 2; // two smoke puffs
    }
    BuildingDrawBudget {
        shell,
        finish,
        construction: 0,
        images: 2, // damage/climate overlays, at most soot + cracks
    }
}

fn draw_building_volume_shell(
    painter: &egui::Painter,
    volume: &BuildingVolume,
    kind: BuildingKind,
    zoom: f32,
    seed: u32,
    finished: bool,
) -> usize {
    let style = &volume.style;
    let outline = Stroke::new(0.7, rgba_color(style.outline, 210));
    let rect = volume.rect;
    let mut draws = 0usize;

    painter.rect_filled(
        volume.foundation_shadow(),
        (rect.width() * 0.10).max(1.0),
        Color32::from_black_alpha(64),
    );
    draws += 1;

    painter.add(egui::Shape::convex_polygon(
        volume.east_facade().to_vec(),
        rgb_color(style.wall_side),
        outline,
    ));
    draws += 1;

    let facade = volume.facade();
    // The atlas front stays visible. A solid wall fill used to hide the
    // pixel doors, courses and windows under one flat colour.
    painter.rect_filled(facade, 0.0, rgba_color(style.wall, 28));
    painter.rect_stroke(facade, 0.0, outline, egui::StrokeKind::Inside);
    draws += 1;

    let plinth_h = rect.height() * 0.035;
    painter.rect_filled(
        Rect::from_min_max(
            Pos2::new(volume.left, volume.base_y - plinth_h),
            Pos2::new(volume.right + volume.geom.side_depth_px, volume.base_y),
        ),
        0.0,
        rgb_color(style.roof_shadow),
    );
    draws += 1;
    painter.line_segment(
        [
            Pos2::new(volume.left + 0.7, volume.eave_y + 0.7),
            Pos2::new(volume.left + 0.7, volume.base_y - plinth_h),
        ],
        Stroke::new(0.8, rgba_color(style.wall_light, 210)),
    );
    draws += 1;

    painter.add(egui::Shape::convex_polygon(
        volume.roof_underlay().to_vec(),
        rgb_color(style.roof_shadow),
        outline,
    ));
    draws += 1;

    painter.add(egui::Shape::convex_polygon(
        volume.south_roof().to_vec(),
        rgb_color(style.roof),
        outline,
    ));
    draws += 1;
    painter.add(egui::Shape::convex_polygon(
        volume.east_roof().to_vec(),
        rgb_color(style.roof_side),
        outline,
    ));
    draws += 1;

    if zoom >= BUILDING_ROOF_TEXTURE_ZOOM {
        for t in [0.34, 0.68] {
            let [a, b] = volume.roof_row(t);
            painter.line_segment([a, b], Stroke::new(0.7, rgba_color(style.roof_shadow, 115)));
            draws += 1;
        }
    }

    if finished && volume.style.industrial_roof && zoom >= BUILDING_ROOF_TEXTURE_ZOOM {
        // North-light monitors: the sawtooth industrial roof reads clearly
        // even when the sprite is a single flat workshop icon.
        for t in [0.28, 0.48, 0.68] {
            let [a, b] = volume.roof_row(t);
            let p = lerp_pos(a, b, 0.58);
            let w = volume.width() * 0.075;
            let h = volume.rect.height() * 0.035;
            painter.rect_filled(
                Rect::from_center_size(p, Vec2::new(w, h)),
                0.0,
                rgb_color(style.glass),
            );
            draws += 1;
        }
    }

    if finished && volume.style.industrial_roof && zoom >= BUILDING_CHIMNEY_ZOOM {
        // Rooftop tank and vent stack, offset from the masonry chimney.
        let [a, b] = volume.roof_row(0.60);
        let tank_c = lerp_pos(a, b, 0.26);
        let tw = volume.width() * 0.10;
        let th = volume.rect.height() * 0.10;
        let tank = Rect::from_center_size(tank_c, Vec2::new(tw, th));
        painter.rect_filled(tank, 0.0, rgb_color(style.wall_side));
        draws += 1;
        painter.line_segment(
            [tank.left_top(), tank.right_top()],
            Stroke::new(1.0, rgb_color(style.roof_light)),
        );
        draws += 1;
        let vent_c = lerp_pos(a, b, 0.46);
        let vw = volume.width() * 0.035;
        let vent = Rect::from_min_size(
            Pos2::new(vent_c.x - vw * 0.5, vent_c.y - volume.rect.height() * 0.08),
            Vec2::new(vw, volume.rect.height() * 0.08),
        );
        painter.rect_filled(vent, 0.0, rgb_color(style.roof_shadow));
        draws += 1;
        painter.line_segment(
            [vent.left_top(), vent.right_top()],
            Stroke::new(0.8, rgb_color(style.glass_glint)),
        );
        draws += 1;
    }

    painter.line_segment(
        [
            Pos2::new(volume.eave_left, volume.eave_y),
            Pos2::new(volume.eave_right, volume.eave_y),
        ],
        Stroke::new(1.2, rgb_color(mix3(style.trim, style.roof_light, 0.35))),
    );
    draws += 1;
    painter.line_segment(
        [
            Pos2::new(volume.eave_right, volume.eave_y),
            Pos2::new(
                volume.eave_right + volume.geom.side_depth_px,
                volume.eave_y - volume.geom.side_lift_px,
            ),
        ],
        Stroke::new(1.0, rgb_color(style.roof_shadow)),
    );
    draws += 1;

    painter.line_segment(
        [
            volume.ridge_l + Vec2::new(0.0, 1.0),
            volume.ridge_r + Vec2::new(0.0, 1.0),
        ],
        Stroke::new(1.8, rgb_color(style.roof_shadow)),
    );
    draws += 1;
    painter.line_segment(
        [volume.ridge_l, volume.ridge_r],
        Stroke::new(1.0, rgb_color(style.roof_light)),
    );
    draws += 1;

    if zoom >= BUILDING_WINDOW_ZOOM && !style.primitive {
        let fh = facade.height();
        let ww = volume.width() * 0.10;
        let wh = fh * 0.24;
        let top = volume.eave_y + fh * 0.12;
        for side in [0.22_f32, 0.78_f32] {
            let cx = volume.left + volume.width() * side;
            let win = Rect::from_min_size(Pos2::new(cx - ww * 0.5, top), Vec2::new(ww, wh));
            painter.rect_filled(win, 0.0, rgba_color(style.glass, 70));
            draws += 1;
            painter.line_segment(
                [
                    Pos2::new(win.left() + 0.5, win.top() + 0.5),
                    Pos2::new(win.right() - 0.5, win.top() + 0.5),
                ],
                Stroke::new(0.7, rgb_color(style.glass_glint)),
            );
            draws += 1;
        }
    }

    if zoom >= BUILDING_CHIMNEY_ZOOM
        && !style.primitive
        && matches!(kind, BuildingKind::House | BuildingKind::Workshop)
    {
        let chimney = volume.chimney_rect(seed);
        painter.rect_filled(chimney, 0.0, rgb_color(style.wall_side));
        draws += 1;
        painter.line_segment(
            [chimney.left_top(), chimney.right_top()],
            Stroke::new(1.0, rgb_color(style.roof_light)),
        );
        draws += 1;
    }

    debug_assert!(draws <= volume_shell_draw_count(kind, zoom, finished));
    draws
}

fn draw_volume_door(painter: &egui::Painter, volume: &BuildingVolume, b: &Building) -> usize {
    let door = volume.door_rect(b);
    let style = &volume.style;
    painter.rect_filled(door, 0.0, rgba_color(style.outline, 235));
    painter.rect_filled(door.shrink(0.55), 0.0, rgb_color(style.door));
    painter.circle_filled(
        Pos2::new(door.right() - door.width() * 0.25, door.center().y),
        (door.width() * 0.08).clamp(0.6, 1.2),
        rgb_color([230, 196, 96]),
    );
    3
}

fn draw_volume_banner(
    painter: &egui::Painter,
    volume: &BuildingVolume,
    seed: u32,
    faction: Color32,
) -> usize {
    let banner = volume.banner_rect(seed);
    let pole_x = banner.left() - 0.8;
    painter.line_segment(
        [
            Pos2::new(pole_x, banner.top() - 1.5),
            Pos2::new(pole_x, banner.bottom() + 1.0),
        ],
        Stroke::new(1.0, rgb_color(volume.style.door)),
    );
    // Pennant, not a floating cyan bar: a triangle tied to the pole.
    painter.add(egui::Shape::convex_polygon(
        vec![
            Pos2::new(banner.left(), banner.top()),
            Pos2::new(banner.right(), banner.top() + banner.height() * 0.22),
            Pos2::new(banner.left(), banner.bottom()),
        ],
        faction,
        Stroke::NONE,
    ));
    painter.circle_filled(
        Pos2::new(pole_x, banner.top() - 1.5),
        1.1,
        Color32::from_rgb(214, 190, 120),
    );
    3
}

fn draw_chimney_smoke(
    painter: &egui::Painter,
    volume: &BuildingVolume,
    b: &Building,
    anim_time: f32,
    seed: u32,
) -> usize {
    let anchor = volume.chimney_top(seed);
    for k in 0..3 {
        let phase = (anim_time * 0.55 + b.id as f32 * 0.17 + k as f32 * 0.33).fract();
        let drift = (phase * 6.2 + k as f32).sin() * volume.width() * 0.04;
        let p = anchor
            + Vec2::new(
                drift,
                -phase * volume.rect.height() * 0.46 - k as f32 * 1.4,
            );
        let a = ((1.0 - phase) * 120.0) as u8;
        painter.circle_filled(
            p,
            (1.4 + phase * 3.2).min(5.5),
            Color32::from_rgba_unmultiplied(226, 228, 232, a),
        );
    }
    2
}

/// Facade frontage kits for the service buildings. These are silhouette-first
/// marks (porch, hoist, pennants, airlock, barn bracing, pad beacon) so the six
/// kinds read apart before the roof/volume details resolve.
fn draw_volume_facade_identity(
    painter: &egui::Painter,
    volume: &BuildingVolume,
    b: &Building,
    identity: FacadeIdentity,
) -> usize {
    let style = &volume.style;
    let facade = volume.facade();
    let door = volume.door_rect(b);
    let fh = facade.height().max(1.0);
    let fx = facade.left();
    let fw = facade.width().max(1.0);
    let mut draws = 0usize;
    match identity {
        FacadeIdentity::Home => {
            let cw = (door.width() * 2.1).min(fw * 0.55).max(4.0);
            let canopy_top = (door.top() - fh * 0.18).max(facade.top() + 1.0);
            let canopy =
                Rect::from_center_size(Pos2::new(door.center().x, canopy_top), Vec2::new(cw, fh * 0.09));
            painter.rect_filled(canopy, 0.0, rgb_color(style.roof_light));
            draws += 1;
            painter.rect_filled(
                Rect::from_min_max(
                    Pos2::new(canopy.left(), canopy.bottom() - 1.0),
                    Pos2::new(canopy.right(), canopy.bottom()),
                ),
                0.0,
                rgb_color(style.roof_shadow),
            );
            draws += 1;
            for x in [canopy.left() + 1.0, canopy.right() - 1.0] {
                painter.line_segment(
                    [
                        Pos2::new(x, canopy.bottom()),
                        Pos2::new(x, (canopy.bottom() + fh * 0.20).min(facade.bottom() - 1.0)),
                    ],
                    Stroke::new(1.0, rgb_color(style.door)),
                );
                draws += 1;
            }
            painter.circle_filled(
                Pos2::new(canopy.left() - 1.0, canopy.bottom() + 1.0),
                1.2,
                rgb_color([240, 206, 118]),
            );
            draws += 1;
            let plaque = Rect::from_center_size(
                Pos2::new(door.center().x, (canopy_top - fh * 0.11).max(facade.top() + 2.0)),
                Vec2::new(cw * 0.42, (fh * 0.10).max(2.0)),
            );
            painter.rect_filled(plaque, 0.0, rgb_color(style.trim));
            draws += 1;
            painter.line_segment(
                [plaque.center_top(), plaque.center_bottom()],
                Stroke::new(0.8, rgb_color(style.outline)),
            );
            draws += 1;
            painter.line_segment(
                [
                    Pos2::new(door.left(), door.bottom() + 0.5),
                    Pos2::new(door.right(), door.bottom() + 0.5),
                ],
                Stroke::new(1.2, rgb_color(style.wall_light)),
            );
            draws += 1;
        }
        FacadeIdentity::Workshop => {
            let px = (facade.right() - fw * 0.16).max(door.right() + 2.0);
            let top = (facade.top() + fh * 0.10).min(door.top() - 1.0);
            painter.line_segment(
                [Pos2::new(px, top), Pos2::new(px, (door.top() + fh * 0.16).min(facade.bottom()))],
                Stroke::new(1.2, rgb_color(style.roof_shadow)),
            );
            draws += 1;
            let arm_y = (door.top() + fh * 0.16).min(facade.bottom() - 1.0);
            painter.line_segment(
                [Pos2::new(px, arm_y), Pos2::new(door.right() + 1.0, arm_y)],
                Stroke::new(1.0, rgb_color(style.roof_shadow)),
            );
            draws += 1;
            painter.circle_filled(
                Pos2::new(door.right() + 1.0, arm_y + 1.5),
                1.1,
                rgb_color(style.trim),
            );
            draws += 1;
            let sign = Rect::from_center_size(
                Pos2::new(px, (top + fh * 0.17).min(facade.center().y)),
                Vec2::new((fw * 0.13).max(4.0), (fh * 0.16).max(3.0)),
            );
            painter.rect_filled(sign, 0.0, rgb_color(style.wall_side));
            draws += 1;
            painter.rect_stroke(
                sign,
                0.0,
                Stroke::new(0.8, rgb_color(style.trim)),
                egui::StrokeKind::Inside,
            );
            draws += 1;
            painter.circle_filled(sign.center(), (sign.width() * 0.22).max(1.0), rgb_color(style.trim));
            draws += 1;
            painter.line_segment(
                [
                    Pos2::new(sign.center().x - sign.width() * 0.30, sign.center().y),
                    Pos2::new(sign.center().x + sign.width() * 0.30, sign.center().y),
                ],
                Stroke::new(0.8, rgb_color(style.outline)),
            );
            draws += 1;
            painter.line_segment(
                [
                    Pos2::new(sign.center().x, sign.center().y - sign.height() * 0.30),
                    Pos2::new(sign.center().x, sign.center().y + sign.height() * 0.30),
                ],
                Stroke::new(0.8, rgb_color(style.outline)),
            );
            draws += 1;
        }
        FacadeIdentity::Market => {
            let y = facade.top() + fh * 0.22;
            painter.line_segment(
                [Pos2::new(fx, y), Pos2::new(facade.right(), y)],
                Stroke::new(0.9, rgb_color(style.door)),
            );
            draws += 1;
            for k in 0..4 {
                let cx = fx + fw * (0.20 + k as f32 * 0.20);
                painter.add(egui::Shape::convex_polygon(
                    vec![
                        Pos2::new(cx - fw * 0.035, y),
                        Pos2::new(cx + fw * 0.035, y),
                        Pos2::new(cx, y + fh * 0.12),
                    ],
                    rgb_color(match k % 2 {
                        0 => [226, 94, 72],
                        _ => [244, 232, 185],
                    }),
                    Stroke::NONE,
                ));
                draws += 1;
            }
            for side in [0.0_f32, 1.0] {
                let cw = (fw * 0.13).max(3.0);
                let cx = if side == 0.0 {
                    facade.left() + fw * 0.08
                } else {
                    facade.right() - fw * 0.08 - cw
                };
                painter.rect_filled(
                    Rect::from_min_size(Pos2::new(cx, facade.bottom() - fh * 0.26), Vec2::new(cw, fh * 0.26)),
                    0.0,
                    rgb_color(style.door),
                );
                draws += 1;
            }
            for k in 0..2 {
                painter.circle_filled(
                    Pos2::new(fx + fw * (0.33 + k as f32 * 0.34), facade.bottom() - fh * 0.06),
                    1.1,
                    rgb_color(style.trim),
                );
                draws += 1;
            }
        }
        FacadeIdentity::Lab => {
            for x in [door.left() - 1.5, door.right() + 1.5] {
                painter.line_segment(
                    [Pos2::new(x, door.top() - 2.0), Pos2::new(x, door.bottom())],
                    Stroke::new(1.0, rgb_color(style.trim)),
                );
                draws += 1;
            }
            painter.line_segment(
                [
                    Pos2::new(door.left() - 2.0, door.top() - 2.0),
                    Pos2::new(door.right() + 2.0, door.top() - 2.0),
                ],
                Stroke::new(1.0, rgb_color(style.roof_light)),
            );
            draws += 1;
            let porthole = Pos2::new(door.center().x, (door.top() - fh * 0.18).max(facade.top() + 3.0));
            painter.circle_filled(porthole, (door.width() * 0.24).max(1.5), rgb_color(style.wall_side));
            draws += 1;
            painter.circle_filled(porthole, (door.width() * 0.14).max(1.0), rgb_color(style.glass_glint));
            draws += 1;
            painter.circle_filled(
                Pos2::new(door.right() + 1.5, door.top() + 2.0),
                0.9,
                rgb_color([132, 228, 248]),
            );
            draws += 1;
        }
        FacadeIdentity::Barn | FacadeIdentity::Launchpad => {}
    }
    draws
}

/// Flat/mid-zoom frontage kits. Used before the 2.5D shell exists and for barn
/// and launchpad, which are intentionally top-down silhouettes.
fn draw_flat_facade_identity(
    painter: &egui::Painter,
    identity: FacadeIdentity,
    b_rect: Rect,
    ground: Rect,
) -> usize {
    let w = b_rect.width().max(2.0);
    let h = b_rect.height().max(2.0);
    let cx = b_rect.center().x;
    let mut draws = 0usize;
    match identity {
        FacadeIdentity::Home => {
            let gable = Rect::from_center_size(
                Pos2::new(cx, b_rect.top() + h * 0.56),
                Vec2::new(w * 0.30, h * 0.16),
            );
            painter.rect_filled(gable, 1.0, Color32::from_rgb(242, 232, 205));
            draws += 1;
            painter.line_segment([gable.left_top(), gable.center_top()], Stroke::new(1.0, Color32::from_rgb(126, 84, 50)));
            draws += 1;
            painter.line_segment([gable.center_top(), gable.right_top()], Stroke::new(1.0, Color32::from_rgb(126, 84, 50)));
            draws += 1;
            painter.circle_filled(
                Pos2::new(gable.left() - 1.0, gable.bottom() + 1.0),
                1.2,
                Color32::from_rgb(250, 214, 126),
            );
            draws += 1;
        }
        FacadeIdentity::Workshop => {
            let sign = Rect::from_center_size(
                Pos2::new(cx, b_rect.top() + h * 0.58),
                Vec2::splat((w * 0.16).max(4.0)),
            );
            painter.rect_filled(sign, 0.0, Color32::from_rgb(92, 72, 50));
            draws += 1;
            painter.circle_filled(sign.center(), (sign.width() * 0.30).max(1.2), Color32::from_rgb(212, 180, 112));
            draws += 1;
            painter.line_segment(
                [Pos2::new(sign.center().x, sign.top()), Pos2::new(sign.center().x, sign.bottom())],
                Stroke::new(0.8, Color32::from_rgb(46, 42, 38)),
            );
            draws += 1;
            painter.line_segment(
                [Pos2::new(sign.left(), sign.center().y), Pos2::new(sign.right(), sign.center().y)],
                Stroke::new(0.8, Color32::from_rgb(46, 42, 38)),
            );
            draws += 1;
        }
        FacadeIdentity::Market => {
            let y = b_rect.top() + h * 0.50;
            painter.line_segment([Pos2::new(cx - w * 0.22, y), Pos2::new(cx + w * 0.22, y)], Stroke::new(0.9, Color32::from_rgb(92, 66, 40)));
            draws += 1;
            for k in 0..3 {
                let x = cx + w * (-0.16 + k as f32 * 0.16);
                painter.add(egui::Shape::convex_polygon(
                    vec![
                        Pos2::new(x - w * 0.045, y),
                        Pos2::new(x + w * 0.045, y),
                        Pos2::new(x, y + h * 0.12),
                    ],
                    if k % 2 == 0 {
                        Color32::from_rgb(226, 94, 72)
                    } else {
                        Color32::from_rgb(244, 232, 185)
                    },
                    Stroke::NONE,
                ));
                draws += 1;
            }
        }
        FacadeIdentity::Lab => {
            let porthole = Pos2::new(cx, b_rect.top() + h * 0.55);
            painter.circle_filled(porthole, (w * 0.08).max(2.0), Color32::from_rgb(92, 112, 130));
            draws += 1;
            painter.circle_filled(porthole, (w * 0.05).max(1.0), Color32::from_rgb(196, 230, 238));
            draws += 1;
            painter.line_segment(
                [
                    Pos2::new(porthole.x - w * 0.12, porthole.y + h * 0.08),
                    Pos2::new(porthole.x + w * 0.12, porthole.y + h * 0.08),
                ],
                Stroke::new(1.0, Color32::from_rgb(120, 214, 236)),
            );
            draws += 1;
        }
        FacadeIdentity::Barn => {
            let door = Rect::from_center_size(
                Pos2::new(cx, ground.bottom() - ground.height() * 0.22),
                Vec2::new(w * 0.20, h * 0.22),
            );
            painter.rect_filled(door, 0.0, Color32::from_rgb(62, 40, 24));
            draws += 1;
            // Wooden braces, not a bright white X that read as a marker.
            painter.line_segment(
                [door.left_top(), door.right_bottom()],
                Stroke::new(1.0, Color32::from_rgb(122, 86, 52)),
            );
            draws += 1;
            painter.line_segment(
                [door.left_bottom(), door.right_top()],
                Stroke::new(1.0, Color32::from_rgb(122, 86, 52)),
            );
            draws += 1;
            let hay = Rect::from_min_size(
                Pos2::new(door.left() - w * 0.13, door.bottom() - h * 0.08),
                Vec2::new(w * 0.10, h * 0.08),
            );
            painter.rect_filled(hay, 0.0, Color32::from_rgb(212, 178, 96));
            draws += 1;
            painter.line_segment([hay.left_top(), hay.right_top()], Stroke::new(0.8, Color32::from_rgb(242, 218, 148)));
            draws += 1;
            let churn = Rect::from_min_size(
                Pos2::new(door.right() + w * 0.04, door.bottom() - h * 0.10),
                Vec2::new((w * 0.05).max(1.5), h * 0.10),
            );
            painter.rect_filled(churn, 0.0, Color32::from_rgb(176, 184, 190));
            draws += 1;
            painter.line_segment([churn.left_top(), churn.right_top()], Stroke::new(0.8, Color32::from_rgb(224, 230, 236)));
            draws += 1;
        }
        FacadeIdentity::Launchpad => {
            let base_y = ground.bottom() - ground.height() * 0.10;
            for k in 0..3 {
                let x = cx + w * (-0.18 + k as f32 * 0.18);
                painter.line_segment(
                    [Pos2::new(x - 3.0, base_y + 1.0), Pos2::new(x, base_y - 1.5)],
                    Stroke::new(1.4, Color32::from_rgb(246, 206, 92)),
                );
                draws += 1;
            }
            painter.line_segment(
                [Pos2::new(b_rect.right() - w * 0.10, b_rect.top() + h * 0.40), Pos2::new(b_rect.right() - w * 0.10, b_rect.top() + h * 0.20)],
                Stroke::new(1.0, Color32::from_rgb(150, 160, 174)),
            );
            draws += 1;
            painter.circle_filled(
                Pos2::new(b_rect.right() - w * 0.10, b_rect.top() + h * 0.18),
                1.2,
                Color32::from_rgb(240, 76, 66),
            );
            draws += 1;
            painter.line_segment(
                [Pos2::new(cx - w * 0.24, base_y + 2.0), Pos2::new(cx + w * 0.24, base_y + 2.0)],
                Stroke::new(0.9, Color32::from_rgb(196, 200, 206)),
            );
            draws += 1;
        }
    }
    draws
}

/// How much of the finished silhouette is revealed from the ground up during
/// construction. Progress is the authoritative `Building::progress()` value.
/// The first cut is deliberately low: early sites show a foundation and a
/// course or two, not a complete house clipped in half.
fn construction_reveal(progress: f32) -> f32 {
    let p = progress.clamp(0.0, 1.0);
    (0.12 + 0.88 * p.powf(0.85)).clamp(0.05, 1.0)
}

/// Bare-earth lot + growing foundation course, drawn *under* the partially
/// built shell so the reserved footprint is always visible and the building
/// emerges from it instead of appearing finished.
fn draw_construction_plot(painter: &egui::Painter, ground: Rect, progress: f32, seed: u32) {
    let p = progress.clamp(0.0, 1.0);
    painter.rect_filled(
        ground,
        0.0,
        Color32::from_rgba_unmultiplied(86, 66, 44, 190),
    );
    let edge = (ground.height() * 0.035).max(0.5);
    painter.rect_stroke(
        ground,
        0.0,
        Stroke::new(edge, Color32::from_rgba_unmultiplied(52, 38, 24, 200)),
        egui::StrokeKind::Inside,
    );

    // Foundation course: laid first and kept visible along the south edge.
    let inset = ground.width() * 0.06;
    let course_h = ground.height() * (0.10 + 0.16 * p);
    if course_h > 0.25 {
        let course = Rect::from_min_max(
            Pos2::new(
                ground.left() + inset,
                ground.bottom() - ground.height() * 0.05 - course_h,
            ),
            Pos2::new(
                ground.right() - inset,
                ground.bottom() - ground.height() * 0.05,
            ),
        );
        painter.rect_filled(course, 0.0, Color32::from_rgb(118, 110, 96));
        let blocks = (6.0 * p + 2.0).round() as usize;
        let bw = course.width() / blocks.max(1) as f32;
        for i in 1..blocks {
            let x = course.left() + bw * i as f32;
            painter.line_segment(
                [Pos2::new(x, course.top()), Pos2::new(x, course.bottom())],
                Stroke::new(
                    (course.height() * 0.06).max(0.4),
                    Color32::from_rgb(92, 84, 72),
                ),
            );
        }
    }

    // Corner stakes stay until the frame is up, giving the lot a "marked out"
    // read even at progress 0.
    if p < 0.65 {
        let post_w = (ground.width() * 0.045).max(0.5);
        let post_h = ground.height() * 0.30 * (1.0 - p * 0.6);
        let stake = Color32::from_rgb(150, 110, 62);
        for (fx, fy) in [(0.10, 0.12), (0.90, 0.12), (0.10, 0.90), (0.90, 0.90)] {
            let x = ground.left() + ground.width() * fx;
            let y = ground.top() + ground.height() * fy;
            painter.rect_filled(
                Rect::from_min_size(
                    Pos2::new(x - post_w * 0.5, y - post_h),
                    Vec2::new(post_w, post_h),
                ),
                0.0,
                stake,
            );
        }
        if seed & 1 == 0 {
            painter.circle_filled(
                Pos2::new(ground.center().x, ground.center().y),
                (ground.width() * 0.10).max(0.5),
                Color32::from_rgba_unmultiplied(120, 98, 66, 160),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_construction_site(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    b: &Building,
    ground: Rect,
    b_rect: Rect,
    volume: Option<&BuildingVolume>,
    progress: f32,
    mat_progress: f32,
    anim_time: f32,
) {
    // Scaffolding is anchored to the same world rect as the emerging shell, not
    // to a screen-space envelope of its own.
    let frame = b_rect;
    let scaffold = Color32::from_rgb(190, 146, 82);
    let stroke = (ground.width() * 0.012).max(0.6);
    painter.rect_stroke(
        frame,
        0.0,
        Stroke::new(stroke, scaffold),
        egui::StrokeKind::Outside,
    );
    let overlay = atlas.construction_overlay(progress);
    painter.image(overlay.texture.id(), frame, overlay.uv, Color32::WHITE);

    let base = ground.bottom();
    if let Some(v) = volume {
        let top = v.ridge_y - v.rect.height() * 0.04;
        let rail = (ground.width() * 0.012).max(0.5);
        for x in [
            v.eave_left + ground.width() * 0.02,
            v.eave_right - ground.width() * 0.02,
            v.ridge_l.x,
        ] {
            painter.line_segment(
                [Pos2::new(x, base), Pos2::new(x, top)],
                Stroke::new(rail, Color32::from_rgb(146, 102, 58)),
            );
        }
        for y in [base - (base - top) * 0.35, v.eave_y] {
            painter.line_segment(
                [
                    Pos2::new(v.eave_left, y),
                    Pos2::new(v.eave_right + v.geom.side_depth_px, y),
                ],
                Stroke::new(rail * 0.9, Color32::from_rgb(112, 78, 44)),
            );
        }
    } else {
        let top = b_rect.top() + b_rect.height() * 0.18;
        let rail = (ground.width() * 0.012).max(0.5);
        for fx in [0.12, 0.88] {
            let x = ground.left() + ground.width() * fx;
            painter.line_segment(
                [Pos2::new(x, base), Pos2::new(x, top)],
                Stroke::new(rail, Color32::from_rgb(146, 102, 58)),
            );
        }
        let y = base - (base - top) * 0.45;
        painter.line_segment(
            [
                Pos2::new(ground.left() + ground.width() * 0.12, y),
                Pos2::new(ground.right() - ground.width() * 0.12, y),
            ],
            Stroke::new(rail * 0.9, Color32::from_rgb(112, 78, 44)),
        );
    }

    let bar_h = (ground.height() * 0.06).clamp(0.8, 2.5);
    let bar = Rect::from_min_size(
        Pos2::new(ground.left(), ground.bottom() + bar_h * 0.6),
        Vec2::new(ground.width(), bar_h),
    );
    painter.rect_filled(bar, 0.0, Color32::from_rgb(30, 26, 22));
    painter.rect_filled(
        Rect::from_min_size(bar.min, Vec2::new(bar.width() * progress, bar_h)),
        0.0,
        Color32::from_rgb(120, 220, 120),
    );
    let mat_bar = Rect::from_min_size(
        Pos2::new(ground.left(), ground.bottom() + bar_h * 1.8),
        Vec2::new(ground.width(), bar_h),
    );
    painter.rect_filled(mat_bar, 0.0, Color32::from_rgb(26, 30, 38));
    painter.rect_filled(
        Rect::from_min_size(
            mat_bar.min,
            Vec2::new(mat_bar.width() * mat_progress, bar_h),
        ),
        0.0,
        Color32::from_rgb(105, 170, 235),
    );
    let dust_base = Pos2::new(ground.center().x, base);
    for k in 0..3 {
        let phase = (anim_time * 1.7 + k as f32 * 0.37 + b.id as f32 * 0.11).fract();
        let dust = dust_base
            + Vec2::new(
                (k as f32 - 1.0) * ground.width() * 0.18,
                -phase * ground.height() * 0.5,
            );
        painter.circle_filled(
            dust,
            (ground.width() * 0.05 + phase * ground.width() * 0.04).max(0.5),
            Color32::from_rgba_unmultiplied(196, 178, 148, ((1.0 - phase) * 80.0) as u8),
        );
    }
    draw_construction_crew(painter, b, frame, progress, anim_time);
}

/// Animated build crew: little workers that hammer in rhythm, sparks at the
/// point of impact, a bright shimmer riding the edge of the reveal, and a soft
/// pulse each time the build passes a quarter of its progress. Pure drawing:
/// everything derives from the building id, its progress and the clock, so it
/// is deterministic and costs a handful of primitives per site.
fn draw_construction_crew(
    painter: &egui::Painter,
    b: &Building,
    frame: Rect,
    progress: f32,
    anim_time: f32,
) {
    let w = frame.width();
    if w < 14.0 {
        return;
    }
    let seed = b.id as f32 * 0.713;
    let crew = if w > 90.0 {
        4
    } else if w > 46.0 {
        3
    } else {
        2
    };
    let skin = Color32::from_rgb(214, 168, 128);
    let tunic = [
        Color32::from_rgb(206, 92, 70),
        Color32::from_rgb(84, 150, 206),
        Color32::from_rgb(232, 184, 70),
        Color32::from_rgb(112, 178, 98),
    ];
    let unit = (w / 26.0).clamp(1.0, 4.0);
    for k in 0..crew {
        let kf = k as f32;
        // Workers drift slowly along the foot of the site.
        let along = 0.14 + 0.72 * ((kf + 0.5) / crew as f32);
        let sway = (anim_time * 0.9 + seed + kf * 1.7).sin() * w * 0.035;
        let base = Pos2::new(frame.left() + w * along + sway, frame.bottom() + unit * 0.4);
        // Hammer rhythm: a fast downward strike followed by a pause.
        let beat = (anim_time * 3.1 + seed + kf * 0.9).rem_euclid(std::f32::consts::TAU);
        let strike = (beat.sin().max(0.0)).powi(3);
        let body_h = unit * 4.2;
        // legs, body, head
        painter.line_segment(
            [base, base - Vec2::new(0.0, unit * 1.6)],
            Stroke::new(unit * 0.9, Color32::from_rgb(70, 58, 48)),
        );
        painter.rect_filled(
            Rect::from_center_size(
                base - Vec2::new(0.0, unit * 2.6),
                Vec2::new(unit * 1.8, unit * 2.0),
            ),
            unit * 0.3,
            tunic[(k + b.id as usize) % tunic.len()],
        );
        painter.circle_filled(base - Vec2::new(0.0, body_h), unit * 0.95, skin);
        // arm + hammer swinging from shoulder
        let shoulder = base - Vec2::new(0.0, unit * 3.2);
        let angle = -1.9 + strike * 2.3;
        let hand = shoulder + Vec2::new(angle.cos(), angle.sin()) * unit * 2.1;
        painter.line_segment([shoulder, hand], Stroke::new(unit * 0.7, skin));
        let head_pos = hand + Vec2::new(angle.cos(), angle.sin()) * unit * 0.9;
        painter.line_segment(
            [hand, head_pos],
            Stroke::new(unit * 0.55, Color32::from_rgb(112, 78, 44)),
        );
        painter.circle_filled(head_pos, unit * 0.8, Color32::from_rgb(120, 124, 132));
        // sparks on impact
        if strike > 0.82 {
            for sp in 0..4 {
                let a = sp as f32 * 1.57 + beat;
                painter.circle_filled(
                    head_pos + Vec2::new(a.cos(), a.sin() - 0.6) * unit * 1.5,
                    (unit * 0.35).max(0.7),
                    Color32::from_rgb(255, 214, 102),
                );
            }
        }
    }

    // Shimmer riding the top edge of what has been built so far.
    let visible = 0.28 + 0.72 * progress;
    let edge_y = frame.bottom() - frame.height() * visible;
    let glow = ((anim_time * 2.4 + seed).sin() * 0.5 + 0.5) * 0.6 + 0.25;
    painter.line_segment(
        [
            Pos2::new(frame.left(), edge_y),
            Pos2::new(frame.right(), edge_y),
        ],
        Stroke::new(
            1.4,
            Color32::from_rgba_unmultiplied(255, 238, 170, (glow * 150.0) as u8),
        ),
    );

    // Milestone pulse at 25 / 50 / 75 % of the build.
    for m in [0.25_f32, 0.5, 0.75] {
        let d = progress - m;
        if (0.0..0.045).contains(&d) {
            let t = d / 0.045;
            painter.rect_stroke(
                frame.expand(2.0 + t * unit * 3.0),
                unit,
                Stroke::new(
                    1.6,
                    Color32::from_rgba_unmultiplied(255, 226, 140, ((1.0 - t) * 190.0) as u8),
                ),
                egui::StrokeKind::Outside,
            );
        }
    }
}

/// Draw one building in strict world space.
///
/// The authoritative geometry is `b.footprint` (simulation tiles). The ground
/// rectangle is `footprint * zoom`; the sprite and 2.5D volume share its width
/// and are anchored to its south edge, so the structure stands on its lot and
/// scales linearly with the terrain instead of floating at a clamped size.
#[allow(clippy::too_many_arguments)]
fn draw_building(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    civ: &CivilizationSystem,
    t: &Tribe,
    b: &Building,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
    faction: Color32,
    night: f32,
) {
    let ground = building_footprint_rect(map_rect, zoom, b);
    let b_rect = building_visual_rect(ground, zoom, b);
    if !view_rect.expand(64.0).intersects(b_rect) {
        return;
    }

    let wealth = building_wealth_tier(t, b);
    let seed = variant_hash(b.id as u64);
    let material = atlas.building_material(b.kind, t.era, wealth);
    let frame = atlas.building_variant(b.kind, t.era, t.culture, wealth);
    // Derived grid state, never a free era light. A building under construction
    // is not operational, so the power snapshot already reports it unpowered.
    let electric = electric_light_plan(civ.power.powered(b.id), night, zoom, seed, b.kind);

    // Contact shadow follows the ground footprint, not the sprite centre.
    painter.rect_filled(
        Rect::from_center_size(
            Pos2::new(ground.center().x, ground.bottom() - ground.height() * 0.02),
            Vec2::new(ground.width() * 0.96, ground.height() * 0.34),
        ),
        ground.width() * 0.12,
        Color32::from_black_alpha(70),
    );

    let under_construction = b.construction_left > 0.0;
    // Authoritative progress from the simulation (0..1). Never a cosmetic
    // timer, so the stage on screen matches the actual build state.
    let progress = if under_construction {
        b.progress()
    } else {
        1.0
    };

    // The modern-city facades are tied to the tribe's real era and population
    // and only replace completed, standing buildings. Farms, barns and the
    // launchpad keep their specialised silhouettes.
    let modern_skin = crate::ui::modern_city::skin_for_completed(
        b.kind,
        t.era,
        t.member_count,
        under_construction,
        b.condition,
    );

    // Medium and close zoom keep the finished 2.5D shell. The interior lives
    // in the inspector now, so the map never lifts a roof behind the player.
    // A modern facade already carries its own 2.5D mass, so the procedural
    // shell is suppressed for that one building.
    let volume = if modern_skin.is_some() {
        None
    } else if building_has_volume(b.kind) && zoom >= BUILDING_VOLUME_MIN_ZOOM {
        if material.is_primitive() {
            // Tents, lean-tos and round huts are their own volume: a
            // rectangular wall box with a framed gable would be more advanced
            // than the sprite. The stone-age/early agriculture art carries the
            // silhouette instead.
            None
        } else {
            let style = roof_style_for(b.kind, material, t.culture, wealth, t.era, seed);
            Some(BuildingVolume::new(b_rect, style))
        }
    } else {
        None
    };

    // Reserved footprint hint. The selection outline in
    // `draw_building_interiors` uses the same rectangle.
    if zoom >= 9.0 {
        painter.rect_filled(
            ground,
            0.0,
            Color32::from_rgba_unmultiplied(255, 220, 130, 10),
        );
        painter.rect_stroke(
            ground,
            0.0,
            Stroke::new(0.8, Color32::from_rgba_unmultiplied(255, 220, 130, 90)),
            egui::StrokeKind::Inside,
        );
    }

    // Warm porch pool belongs to the lot, so it is painted before the shell
    // and only for a finished, powered building. The sprite covers its top.
    if !under_construction {
        let _ = draw_electric_ground_pool(
            painter,
            ground,
            b,
            volume.as_ref(),
            electric,
            b.kind,
            night,
        );
    }

    if under_construction {
        // Plot/foundation first, then reveal the real silhouette bottom-up.
        // The finished roof therefore only appears once construction reaches
        // it, and the lot around the emerging shell stays visible.
        draw_construction_plot(painter, ground, progress, seed);
        // Dedicated construction-stage art (plot/foundation/frame/walls/roof)
        // so the building visibly rises inside its reserved footprint instead
        // of showing a clipped copy of the finished sprite.
        let stage = BuildingStage::from_progress(progress);
        let culture_idx = culture_index(t.culture);
        let stage_frame = atlas.construction_frame(
            b.kind,
            material,
            culture_idx,
            wealth.index(),
            stage,
        );
        painter.image(stage_frame.texture.id(), b_rect, stage_frame.uv, Color32::WHITE);

        let mat_total = b.materials_required().max(0.1);
        let mat_progress = (b.delivered_materials() / mat_total).clamp(0.0, 1.0);
        draw_construction_site(
            painter,
            atlas,
            b,
            ground,
            b_rect,
            volume.as_ref(),
            progress,
            mat_progress,
            anim_time,
        );
    } else {
        if let Some(skin) = modern_skin {
            let _ = crate::ui::modern_city::draw_building_skin(
                painter,
                skin,
                b_rect,
                ground,
                b.id,
                night,
                civ.power.powered(b.id),
                zoom,
            );
        } else {
            painter.image(frame.texture.id(), b_rect, frame.uv, Color32::WHITE);

            if let Some(v) = volume.as_ref() {
                draw_building_volume_shell(painter, v, b.kind, zoom, seed, true);
            }
        }

        if zoom >= 3.4 {
            if tribe_at_war(civ, t.id) {
                // Real wars leave a deterministic subset of the settlement
                // visibly scorched and cracked.
                if seed % 9 < 2 {
                    let ov = atlas.building_overlay(BuildingOverlay::DamageSoot);
                    painter.image(
                        ov.texture.id(),
                        b_rect,
                        ov.uv,
                        Color32::from_rgba_unmultiplied(255, 255, 255, 220),
                    );
                }
                if seed % 13 < 2 {
                    let ov = atlas.building_overlay(BuildingOverlay::DamageCracks);
                    painter.image(
                        ov.texture.id(),
                        b_rect,
                        ov.uv,
                        Color32::from_rgba_unmultiplied(255, 255, 255, 225),
                    );
                }
            } else {
                let latitude = (b.y / GRID_H as f32 * 2.0 - 1.0).abs();
                if let Some(overlay) = climate_overlay_for(t.culture, latitude, seed) {
                    let ov = atlas.building_overlay(overlay);
                    painter.image(
                        ov.texture.id(),
                        b_rect,
                        ov.uv,
                        Color32::from_rgba_unmultiplied(255, 255, 255, 230),
                    );
                }
            }
        }

        // The inspector panel draws the furnished interior. This per-building
        // path must never reveal a roof on the map, selected or not.

        if let Some(v) = volume.as_ref() {
            draw_volume_door(painter, v, b);
        }

        // Distinct entrance/sign silhouette for the six service buildings.
        // A facade kit is used when the 2.5D volume is present; barn and
        // launchpad are top-down kinds and always use the footprint kit. The
        // modern facades carry their own entrances, so this old kit is skipped.
        if modern_skin.is_none() {
            if let Some(identity) = facade_identity(b.kind) {
                if zoom >= 3.4 {
                    if let Some(v) = volume.as_ref() {
                        draw_volume_facade_identity(painter, v, b, identity);
                    } else {
                        draw_flat_facade_identity(painter, identity, b_rect, ground);
                    }
                }
            }
        }

        // Doors belong to the finished sprite/volume. The old "legacy top-down
        // door" was drawn at the reserved ground rectangle while the visible
        // facade (and its own painted door) sat higher, so it appeared as a
        // brown box hanging off the lower-right corner of every house. It is
        // deliberately gone; the sprite door, volume door and electric facade
        // lights are the single source of truth.

        // Electric facade pass runs after the dark doors and frontage kits so
        // the warm panes and doorway seam sit on the finished facade. It is
        // empty for unpowered, pre-electric, brownout and daylight frames. A
        // modern park has no facade, so its lights stay on the ground.
        if !matches!(
            modern_skin,
            Some(crate::ui::modern_city::ModernSkin::Park)
        ) {
            let _ = draw_electric_facade_lights(
                painter,
                ground,
                b_rect,
                b,
                volume.as_ref(),
                electric,
                b.kind,
                night,
                zoom,
            );
        }
    }

    // Faction banner: the same architecture, visibly owned by a different
    // civilization. Hidden while the scaffold is up.
    if !under_construction && zoom >= 3.6 {
        if let Some(v) = volume.as_ref() {
            draw_volume_banner(painter, v, seed, faction);
        } else {
            let pole = Pos2::new(
                b_rect.right() - b_rect.width() * 0.14,
                b_rect.top() + b_rect.height() * 0.16,
            );
            let pole_base = pole + Vec2::new(0.0, b_rect.height() * 0.22);
            painter.line_segment(
                [pole, pole_base],
                Stroke::new(
                    (b_rect.width() * 0.03).max(0.6),
                    Color32::from_rgb(74, 62, 48),
                ),
            );
            let flag_w = b_rect.width() * 0.22;
            let flag_h = b_rect.height() * 0.10;
            painter.add(egui::Shape::convex_polygon(
                vec![
                    pole + Vec2::new(0.0, 1.0),
                    pole + Vec2::new(flag_w, 1.0 + flag_h * 0.22),
                    pole + Vec2::new(0.0, 1.0 + flag_h),
                ],
                faction,
                Stroke::NONE,
            ));
        }
    }

    // Animated warm firelight on Hearths & drifting chimney smoke on
    // Houses/Workshops.
    if !under_construction && b.kind == BuildingKind::Hearth {
        let pulse = (anim_time * 6.0).sin() * 0.18 + 1.0;
        painter.circle_filled(
            ground.center(),
            ground.width() * 0.45 * pulse,
            Color32::from_rgba_unmultiplied(255, 165, 55, 45),
        );
    } else if !under_construction
        && matches!(b.kind, BuildingKind::House | BuildingKind::Workshop)
        && !material.is_primitive()
        && zoom >= BUILDING_CHIMNEY_ZOOM
    {
        if let Some(v) = volume.as_ref() {
            draw_chimney_smoke(painter, v, b, anim_time, seed);
        } else {
            let phase = (anim_time * 0.9 + b.id as f32 * 0.7).fract();
            let smoke_p = Pos2::new(
                b_rect.center().x + b_rect.width() * 0.18 + phase * b_rect.width() * 0.10,
                b_rect.top() + b_rect.height() * (0.18 - phase * 0.20),
            );
            let a = ((1.0 - phase) * 110.0) as u8;
            painter.circle_filled(
                smoke_p,
                b_rect.width() * (0.07 + phase * 0.07),
                Color32::from_rgba_unmultiplied(215, 220, 230, a),
            );
        }
    }

    debug_assert!(
        building_draw_budget(b.kind, zoom, under_construction).total()
            <= MAX_BUILDING_OVERLAY_DRAWS
    );
    debug_assert!(electric.draws() <= MAX_ELECTRIC_LIGHT_DRAWS);
    debug_assert!(
        building_draw_budget(b.kind, zoom, under_construction).total() + electric.draws()
            <= MAX_BUILDING_OVERLAY_DRAWS + MAX_ELECTRIC_LIGHT_DRAWS
    );
}

/// Screen-space ground-pool radius for one lit lamp.
///
/// Zero in daylight (and for non-finite inputs), so the halo is strictly a
/// night effect. The radius follows zoom but is capped, which keeps a single
/// lamp from becoming a screen-wide glow at deep zoom.
pub fn street_lamp_glow_radius(zoom: f32, night: f32) -> f32 {
    if !night.is_finite() || night < LAMP_NIGHT_MIN || !zoom.is_finite() || zoom <= 0.0 {
        return 0.0;
    }
    let weight = ((night - LAMP_NIGHT_MIN) / (1.0 - LAMP_NIGHT_MIN)).clamp(0.0, 1.0);
    (zoom * (0.75 + 0.55 * weight)).clamp(0.0, STREET_LAMP_GLOW_MAX_PX)
}

/// Powered street lamps and their warm night pools.
///
/// The simulation caps lamps per settlement (`MAX_SETTLEMENT_LAMPS`) and this
/// pass adds a global draw cap plus frustum culling. Halos are painted in a
/// first loop and posts in a second, so the light never washes over a later
/// lamp's sprite. Everything here is drawn before buildings and citizens, so
/// the pools read as ground light and can never cover a person.
pub fn draw_street_lamps(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    civ: &CivilizationSystem,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    night: f32,
) {
    if !night.is_finite() || zoom < STREET_LAMP_MIN_ZOOM || civ.street_lamps.is_empty() {
        return;
    }
    let night = night.clamp(0.0, 1.0);
    let glow = street_lamp_glow_radius(zoom, night);

    let mut visible: Vec<(&crate::sim::street_lamps::StreetLamp, Pos2, Rect, bool)> =
        Vec::with_capacity(STREET_LAMP_MAX_DRAWS.min(civ.street_lamps.len()));
    for lamp in &civ.street_lamps {
        if visible.len() >= STREET_LAMP_MAX_DRAWS {
            break;
        }
        let ground = ground_point(map_rect, Pos2::new(lamp.x, lamp.y), zoom);
        let rect = ground_anchored_rect(ground, sprite_tiles::STREET_LAMP, 0.0, zoom);
        if !view_rect.expand(glow + 8.0).intersects(rect) {
            continue;
        }
        visible.push((lamp, ground, rect, lamp_lit(lamp, night)));
    }

    // Ground pools and a tiny head halo, all under the posts.
    if glow > 0.0 {
        for (_, ground, rect, lit) in &visible {
            if !*lit {
                continue;
            }
            let pool = Color32::from_rgba_unmultiplied(255, 190, 96, (34.0 * night) as u8);
            let core = Color32::from_rgba_unmultiplied(255, 214, 138, (48.0 * night) as u8);
            painter.add(egui::Shape::ellipse_filled(
                *ground,
                Vec2::new(glow, glow * 0.55),
                pool,
            ));
            painter.add(egui::Shape::ellipse_filled(
                *ground,
                Vec2::new(glow * 0.55, glow * 0.30),
                core,
            ));
            let head = Pos2::new(
                rect.left() + rect.width() * (8.0 / 12.0),
                rect.top() + rect.height() * (3.5 / 20.0),
            );
            painter.circle_filled(
                head,
                glow * 0.34,
                Color32::from_rgba_unmultiplied(255, 212, 132, (30.0 * night) as u8),
            );
        }
    }

    for (_, ground, rect, lit) in visible {
        contact_shadow(painter, ground, Vec2::new(0.38, 0.20), zoom, 26);
        let frame = atlas.street_lamp_frame(lit);
        painter.image(frame.texture.id(), rect, frame.uv, Color32::WHITE);
    }
}

pub fn draw_villages_and_buildings(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    civ: &CivilizationSystem,
    _beings: &BeingsWorld,
    planet: &Planet,
    selected_tribe_id: Option<u32>,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
    night: f32,
) {
    // Occupancy is resolved per selected building by
    // `draw_building_interiors`, which only runs for one lot. Do not build an
    // all-settlement occupant map here.

    // Terrain discs are painted first, then every building in one global
    // back-to-front pass keyed on its footprint base. This lets buildings from
    // different tribes occlude each other correctly instead of relying on the
    // order the tribes happen to live in the vector.
    let mut visible_tribes: Vec<(usize, Pos2)> = Vec::new();
    let mut building_draws: Vec<(DepthKey, usize, usize)> = Vec::new();
    let night = night.clamp(0.0, 1.0);
    let street_lights = night > ELECTRIC_LIGHT_MIN_NIGHT && zoom >= ELECTRIC_LIGHT_MIN_ZOOM;
    let mut street_draws = 0usize;
    let mut street_seen: Vec<u32> = Vec::new();
    let mut street_pools: Vec<(PoweredStreetLight, u8)> = Vec::new();

    for (ti, t) in civ.tribes.iter().enumerate() {
        let tx = map_rect.left() + t.center_x * zoom;
        let ty = map_rect.top() + t.center_y * zoom;
        let pos = Pos2::new(tx, ty);
        let rp = t.territory_radius * zoom;

        if pos.x + rp < view_rect.left()
            || pos.x - rp > view_rect.right()
            || pos.y + rp < view_rect.top()
            || pos.y - rp > view_rect.bottom()
        {
            continue;
        }

        // At whole-planet zoom a large tribe's true territory radius becomes a
        // screen-filling neon disc that hides the map. Keep only a thin border
        // there; the filled claim is useful only at settlement/close zoom.
        let far_view = zoom < 1.6;
        let stroke_w = if selected_tribe_id == Some(t.id) {
            2.0
        } else if far_view {
            0.8
        } else {
            1.1
        };
        if !far_view {
            painter.circle_filled(
                pos,
                rp,
                Color32::from_rgba_unmultiplied(t.color[0], t.color[1], t.color[2], 10),
            );
        }
        painter.circle_stroke(
            pos,
            rp,
            Stroke::new(
                stroke_w,
                Color32::from_rgba_unmultiplied(
                    t.color[0],
                    t.color[1],
                    t.color[2],
                    if far_view { 42 } else { 120 },
                ),
            ),
        );
        visible_tribes.push((ti, pos));

        // Roads are baked into the terrain texture (tile-filling dirt, cart,
        // cobble and asphalt surfaces). Do not draw screen-space "threads"
        // between the plaza and buildings on top of them: the simulation's
        // infrastructure links and citizen wear already produce real paths.

        if zoom >= 2.2 {
            let coverage = civ.power.coverage(t.id);
            for (key, b_idx) in building_depth_keys(planet, &t.buildings) {
                let b = &t.buildings[b_idx];
                let ground = building_footprint_rect(map_rect, zoom, b);
                let b_rect = building_visual_rect(ground, zoom, b);
                if !view_rect.expand(64.0).intersects(b_rect) {
                    continue;
                }
                building_draws.push((key, ti, b_idx));

                // Street ambience is anchored to the real paved service drop
                // of a powered building. A brownout, pre-electric era or dirt
                // street therefore gets no free light. Pools paint before the
                // global building pass, so they tint only the road.
                if street_lights
                    && coverage > 0.0
                    && civ.power.powered(b.id)
                    && street_draws < MAX_STREET_LIGHT_DRAWS
                    && street_seen.len() < MAX_STREET_LIGHT_DRAWS
                {
                    if let Some(light) = powered_street_light_for(planet, b) {
                        let street_key = light.y as u32 * GRID_W as u32 + light.x as u32;
                        if !street_seen.contains(&street_key) {
                            street_seen.push(street_key);
                            let alpha = street_pool_alpha(coverage, night);
                            let center = Pos2::new(
                                map_rect.left() + (light.x as f32 + 0.5) * zoom,
                                map_rect.top() + (light.y as f32 + 0.5) * zoom,
                            );
                            let cost = if light.junction { 2 } else { 1 };
                            if alpha > 0
                                && view_rect.expand(32.0).contains(center)
                                && street_draws + cost <= MAX_STREET_LIGHT_DRAWS
                            {
                                street_draws += cost;
                                street_pools.push((light, alpha));
                            }
                        }
                    }
                }
            }
        }
    }

    // Street pools are above every territory tint but still below every
    // building and citizen, so the light stays on the pavement.
    for (light, alpha) in street_pools {
        let _ = draw_powered_street_light(painter, light, map_rect, zoom, alpha);
    }

    building_draws.sort_by(|a, b| a.0.cmp(&b.0));
    for (key, ti, b_idx) in building_draws {
        let t = &civ.tribes[ti];
        let b = &t.buildings[b_idx];
        let faction = Color32::from_rgb(t.color[0], t.color[1], t.color[2]);
        draw_building(
            painter,
            atlas,
            civ,
            t,
            b,
            map_rect,
            view_rect,
            zoom,
            anim_time,
            faction,
            night,
        );
        // Depth repair: terrain walls and trees in front of this structure were
        // drawn by earlier passes, so re-paint them over its silhouette. Later
        // buildings are further forward and paint over them again.
        let ground = building_footprint_rect(map_rect, zoom, b);
        let b_rect = building_visual_rect(ground, zoom, b);
        repaint_world_in_front(painter, atlas, planet, map_rect, zoom, key, b_rect, true);
    }

    // Livestock follow the real herd rows and the tribe's completed barns and
    // farm plots. They paint after the structures so hooves and fleeces stay
    // readable, with their own ground shadows and depth-sorted feet.
    draw_livestock(
        painter,
        atlas,
        civ,
        map_rect,
        view_rect,
        zoom,
        anim_time,
    );

    for (ti, pos) in visible_tribes {
        let t = &civ.tribes[ti];
        let col = Color32::from_rgb(t.color[0], t.color[1], t.color[2]);
        if zoom < 2.2 {
            // Far-zoom aggregate glyph: one marker per settlement, not a
            // floating building sprite.
            let sz = zoom * 1.6;
            painter.rect_filled(Rect::from_center_size(pos, Vec2::splat(sz)), 0.0, col);
            painter.rect_stroke(
                Rect::from_center_size(pos, Vec2::splat(sz)),
                0.0,
                Stroke::new(1.0, Color32::WHITE),
                egui::StrokeKind::Outside,
            );
        }

        let badge = if t.has_launchpad {
            format!("ðŸš€ {} (E{}â€¢{})", t.name, t.era as usize, t.member_count)
        } else {
            format!("{} (E{}â€¢{})", t.name, t.era as usize, t.member_count)
        };
        painter.text(
            pos - Vec2::new(0.0, (zoom * 2.4).clamp(12.0, 26.0)),
            egui::Align2::CENTER_BOTTOM,
            badge,
            egui::FontId::proportional(11.0),
            Color32::WHITE,
        );
    }
}

/// Collect completed barns and farm plots from the real civilization rows.
/// These are the only anchors livestock are allowed to occupy.
fn livestock_sites(civ: &CivilizationSystem) -> Vec<LivestockSite> {
    let mut sites = Vec::new();
    for tribe in &civ.tribes {
        for building in &tribe.buildings {
            if !building.is_operational() {
                continue;
            }
            if !matches!(building.kind, BuildingKind::Barn | BuildingKind::FarmPlot) {
                continue;
            }
            sites.push(LivestockSite {
                tribe_id: tribe.id,
                id: building.id,
                kind: building.kind,
                x: building.x,
                y: building.y,
                footprint_tiles: building.footprint_tiles.max(1.0),
            });
        }
    }
    sites
}

/// Draw the farm herd around its real barns and farm plots.
///
/// The draw list is capped by `livestock_draw_cap`, culled to the viewport,
/// and animated with a gentle four-beat walk plus a sub-pixel bob. Young stock
/// uses the dedicated smaller sprite and silhouette. This pass is read-only:
/// herd positions, counts and products are never changed.
pub fn draw_livestock(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    civ: &CivilizationSystem,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
) {
    let sites = livestock_sites(civ);
    let mut actors = plan_livestock(&civ.agri.herds, &civ.agri.breeds, &sites, zoom);
    if actors.is_empty() {
        return;
    }
    // Feet sorted back-to-front keep overlapping animals readable without a
    // second simulation pass.
    actors.sort_by(|a, b| a.y.total_cmp(&b.y).then_with(|| a.x.total_cmp(&b.x)));

    for actor in actors {
        let age = if actor.young {
            LivestockAge::Young
        } else {
            LivestockAge::Adult
        };
        let tiles = if actor.young {
            sprite_tiles::LIVESTOCK_YOUNG
        } else {
            sprite_tiles::LIVESTOCK
        };
        let ground = Pos2::new(
            map_rect.left() + actor.x * zoom,
            map_rect.top() + actor.y * zoom,
        );
        let bob = (anim_time * 2.1 + actor.phase).sin() * 0.035;
        let rect = ground_anchored_rect(ground, tiles, bob, zoom);
        if !view_rect.expand(40.0).intersects(rect) {
            continue;
        }
        let frame = ((anim_time * 1.4 + actor.phase).floor() as i64).rem_euclid(4) as usize;
        let sprite = atlas.livestock.frame(actor.kind, age, frame);
        let uv = oriented_sheet_uv(sprite.uv, actor.facing_left);
        contact_shadow(painter, ground, tiles, zoom, 48);
        painter.image(sprite.texture.id(), rect, uv, Color32::WHITE);
    }
}

fn room_color(kind: crate::sim::civilization::RoomKind) -> Color32 {
    use crate::sim::civilization::RoomKind;
    match kind {
        RoomKind::Sleeping => Color32::from_rgba_unmultiplied(92, 78, 128, 115),
        RoomKind::Kitchen => Color32::from_rgba_unmultiplied(155, 92, 58, 115),
        RoomKind::Classroom | RoomKind::Scriptorium => {
            Color32::from_rgba_unmultiplied(76, 112, 154, 125)
        }
        RoomKind::Study => Color32::from_rgba_unmultiplied(92, 128, 150, 120),
        RoomKind::WorkshopFloor => Color32::from_rgba_unmultiplied(135, 106, 64, 130),
        RoomKind::Ward | RoomKind::Apothecary => Color32::from_rgba_unmultiplied(92, 142, 112, 120),
        RoomKind::Meeting | RoomKind::Common | RoomKind::HearthRoom => {
            Color32::from_rgba_unmultiplied(145, 118, 84, 105)
        }
        RoomKind::Stall => Color32::from_rgba_unmultiplied(168, 142, 72, 120),
        RoomKind::LaunchPad => Color32::from_rgba_unmultiplied(90, 106, 128, 125),
        RoomKind::ControlRoom => Color32::from_rgba_unmultiplied(70, 134, 142, 120),
        RoomKind::Field => Color32::from_rgba_unmultiplied(78, 130, 66, 120),
        RoomKind::Storage => Color32::from_rgba_unmultiplied(110, 102, 88, 115),
    }
}

fn activity_color(activity: IndoorActivity) -> Color32 {
    match activity {
        IndoorActivity::Sleeping | IndoorActivity::Resting => Color32::from_rgb(150, 170, 230),
        IndoorActivity::Cooking => Color32::from_rgb(240, 160, 80),
        IndoorActivity::Studying | IndoorActivity::Reading => Color32::from_rgb(120, 205, 255),
        IndoorActivity::Researching => Color32::from_rgb(140, 225, 230),
        IndoorActivity::Working | IndoorActivity::Crafting => Color32::from_rgb(235, 184, 92),
        IndoorActivity::Healing => Color32::from_rgb(110, 225, 150),
        IndoorActivity::Shopping | IndoorActivity::Socializing => Color32::from_rgb(245, 200, 120),
        IndoorActivity::Farming => Color32::from_rgb(150, 210, 90),
        IndoorActivity::LaunchPrep => Color32::from_rgb(180, 160, 245),
        IndoorActivity::Observing | IndoorActivity::Stealing => Color32::from_rgb(205, 120, 245),
    }
}

fn furniture_color(kind: FurnitureKind) -> Color32 {
    match kind {
        FurnitureKind::Bed | FurnitureKind::Cot => Color32::from_rgb(170, 145, 200),
        FurnitureKind::Shelf => Color32::from_rgb(180, 140, 92),
        FurnitureKind::Hearth | FurnitureKind::Firepit | FurnitureKind::CookingPot => {
            Color32::from_rgb(235, 128, 62)
        }
        FurnitureKind::Anvil | FurnitureKind::Workbench | FurnitureKind::Loom => {
            Color32::from_rgb(150, 165, 180)
        }
        FurnitureKind::Desk | FurnitureKind::Table | FurnitureKind::Counter => {
            Color32::from_rgb(190, 154, 104)
        }
        FurnitureKind::Blackboard => Color32::from_rgb(60, 88, 84),
        FurnitureKind::HerbRack => Color32::from_rgb(112, 200, 120),
        FurnitureKind::Crate => Color32::from_rgb(146, 118, 78),
        FurnitureKind::RocketCradle => Color32::from_rgb(190, 205, 230),
        FurnitureKind::Plow => Color32::from_rgb(130, 115, 95),
        FurnitureKind::Bench | FurnitureKind::Stage => Color32::from_rgb(168, 136, 92),
    }
}

/// Cutaway interiors at deep zoom. Every room, piece of furniture and
/// occupant is read from the same simulation API the inspector uses.
pub fn draw_building_interiors(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    civ: &CivilizationSystem,
    beings: &BeingsWorld,
    selected_building_id: Option<u32>,
    open_cutaway: bool,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
) {
    // The live app passes `open_cutaway = false`: the building inspector owns
    // interior presentation, so this pass only paints the selection outline.
    // The bounded cutaway code remains available for tests and future modes.
    let Some(selected_id) = selected_building_id else {
        return;
    };
    let Some(b) = civ
        .tribes
        .iter()
        .flat_map(|t| t.buildings.iter())
        .find(|b| b.id == selected_id)
    else {
        return;
    };
    let ground = building_footprint_rect(map_rect, zoom, b);
    if !view_rect.expand(140.0).intersects(ground) {
        return;
    }

    // Selection is painted on the ground rectangle the simulation reserved for
    // this building, never on a floating sprite box.
    let outline = (zoom * 0.04).clamp(1.0, 3.0);
    painter.rect_filled(
        ground,
        0.0,
        Color32::from_rgba_unmultiplied(255, 220, 130, 32),
    );
    painter.rect_stroke(
        ground,
        0.0,
        Stroke::new(outline, Color32::from_rgb(255, 238, 190)),
        egui::StrokeKind::Inside,
    );

    if !open_cutaway || !cutaway_is_open(Some(selected_id), b, zoom) {
        return;
    }
    let Some(interior) = civ.interior(b.id) else {
        return;
    };

    let floor = interior_floor_rect(ground, zoom);
    let wall = interior_wall_width(zoom);
    let visual = building_visual_rect(ground, zoom, b);
    let band = Rect::from_min_max(
        visual.min,
        Pos2::new(visual.right(), ground.top().max(visual.top())),
    );

    // Open the whole silhouette, not just the southern facade. The opaque
    // sprite (and, below the cutaway zoom, the 2.5D shell) is replaced by a
    // cut cavity so the plan on the authoritative footprint is fully visible.
    painter.rect_filled(
        visual,
        (outline * 1.4).min(4.0),
        Color32::from_rgb(20, 18, 20),
    );
    if band.height() > 1.0 {
        painter.rect_filled(band, 0.0, Color32::from_rgb(52, 47, 43));
        for t in [0.34f32, 0.68] {
            let y = band.top() + band.height() * t;
            painter.line_segment(
                [
                    Pos2::new(band.left() + outline, y),
                    Pos2::new(band.right() - outline, y),
                ],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(130, 118, 102, 90)),
            );
        }
    }

    // Wall band, then the full footprint floor. No percentage shrink: the
    // deep-zoom plan covers the whole reserved lot.
    painter.rect_filled(ground, 0.0, cutaway_wall_color(b.kind));
    painter.rect_filled(floor, 0.0, Color32::from_rgb(92, 79, 63));

    for room in &interior.rooms {
        let rr = interior_room_rect(floor, room);
        painter.rect_filled(rr, 0.0, room_color(room.kind));
        painter.rect_stroke(
            rr,
            0.0,
            Stroke::new(
                (zoom * 0.025).max(1.0),
                Color32::from_rgba_unmultiplied(238, 224, 198, 115),
            ),
            egui::StrokeKind::Inside,
        );
        // Purely decorative room legibility: a floor pattern and one wall
        // fixture keyed by the simulation's RoomKind. No new sim state.
        draw_room_floor_detail(painter, rr.shrink(1.0), room.kind, zoom, room.id as u32);
        let _ = draw_room_fixture(painter, rr.shrink(2.0), room.kind, zoom, room.id as u32);
        draw_room_caption(painter, rr, room.kind, zoom);
    }

    draw_interior_walls(painter, b, ground, floor, wall, zoom);

    // Furniture: the sim generates the kind-specific set (beds and tables in a
    // house, desks and a blackboard in an academy, benches and a counter in a
    // market, ...); the renderer gives each piece its tile footprint.
    for f in interior.furniture.iter().take(MAX_INTERIOR_FURNITURE) {
        let size = sprite_px(furniture_tile_size(f.kind), zoom);
        let center = furniture_center(floor, f.x, f.y, size);
        draw_indoor_furniture(painter, center, f.kind, size);
    }

    // Library shelves get visible book spines on the cutaway.
    if let Some(lib) = civ.knowledge.library_at_building(b.id) {
        let book_count = lib.used_shelves().min(18);
        let shelf = interior
            .rooms
            .iter()
            .find(|r| {
                matches!(
                    r.kind,
                    crate::sim::civilization::RoomKind::Scriptorium
                        | crate::sim::civilization::RoomKind::Study
                )
            })
            .or_else(|| interior.rooms.first());
        if let Some(room) = shelf {
            let rr = interior_room_rect(floor, room);
            let bw = (zoom * 0.045).max(1.0);
            let bh = (zoom * 0.11).max(1.5);
            for i in 0..book_count {
                painter.rect_filled(
                    Rect::from_min_size(
                        Pos2::new(
                            rr.left() + rr.width() * (0.10 + (i % 6) as f32 * 0.13),
                            rr.top() + rr.height() * (0.16 + (i / 6) as f32 * 0.10),
                        ),
                        Vec2::new(bw, bh),
                    ),
                    0.3,
                    Color32::from_rgb(216, 180, 110),
                );
            }
        }
    }

    // Occupants come straight from the simulation's interior API. Their seat
    // is snapped into the declared room and floor, and the silhouette is
    // `tiles * zoom`: no fixed pixel clamp, no synthetic population.
    let occupants = civ.interior_occupants(b.id, beings);
    for (i, occ) in occupants.iter().take(MAX_INTERIOR_OCCUPANTS).enumerate() {
        let Some(room) = interior
            .room(occ.room_id)
            .or_else(|| interior.rooms.first())
        else {
            break;
        };
        let rr = interior_room_rect(floor, room);
        let size = indoor_occupant_size(zoom);
        let bob_tiles = (anim_time * 2.4 + i as f32 * 0.7).sin() * 0.012;
        let local = Pos2::new(occ.local_x, occ.local_y + bob_tiles);
        let center = indoor_occupant_center(floor, rr, local, size);
        if let Some(idx) = beings.index_of_id(occ.being_id) {
            let climate = match beings.culture[idx] {
                CultureStyle::Highland => ClimateBand::Cold,
                CultureStyle::Sunstone => ClimateBand::Desert,
                CultureStyle::Verdant => ClimateBand::Tropical,
                CultureStyle::Timberland => ClimateBand::Temperate,
            };
            let env = OutfitEnvironment {
                climate,
                season: Season::Summer,
                disaster: DisasterOverlay::Clean,
            };
            let frame = match occ.activity {
                IndoorActivity::Working
                | IndoorActivity::Crafting
                | IndoorActivity::Farming
                | IndoorActivity::Cooking => {
                    if (anim_time * 1.4 + i as f32).sin() >= 0.0 {
                        0
                    } else {
                        2
                    }
                }
                _ => 0,
            };
            let rect = ground_anchored_rect(center, sprite_tiles::CITIZEN, 0.0, zoom * 0.72);
            let working = matches!(
                occ.activity,
                IndoorActivity::Working
                    | IndoorActivity::Crafting
                    | IndoorActivity::Farming
                    | IndoorActivity::Cooking
            );
            let view = PoseView::new(
                if working {
                    CitizenPose::Work
                } else {
                    CitizenPose::Idle
                },
                frame as u8,
                Facing4::South,
                (frame as u8 / 2) & 1,
            );
            for layer in being_layers(atlas, beings, idx, view, env) {
                painter.image(
                    layer.texture.id(),
                    layer_rect(rect, layer.offset),
                    oriented_sheet_uv(layer.uv, false),
                    layer.tint,
                );
            }
            if occ.covert {
                painter.circle_stroke(
                    center,
                    size.y * 0.55,
                    Stroke::new(1.4, Color32::from_rgb(210, 120, 255)),
                );
            }
        } else {
            draw_indoor_occupant(
                painter,
                center,
                size,
                activity_color(occ.activity),
                Color32::from_rgb(198, 158, 122),
                occ.covert,
            );
        }
    }

    painter.text(
        ground.left_top() + Vec2::new(3.0, -11.0),
        egui::Align2::LEFT_BOTTOM,
        format!("{:?} - {} inside", b.kind, occupants.len()),
        egui::FontId::proportional(11.0),
        Color32::from_rgb(238, 224, 198),
    );
    painter.rect_stroke(
        visual,
        (outline * 1.4).min(4.0),
        Stroke::new(outline, Color32::from_rgb(255, 238, 190)),
        egui::StrokeKind::Outside,
    );
}

pub fn draw_public_life(
    painter: &egui::Painter,
    civ: &CivilizationSystem,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
) {
    for event in civ.active_public_events() {
        let pos = Pos2::new(
            map_rect.left() + event.x * zoom,
            map_rect.top() + event.y * zoom,
        );
        if !view_rect.expand(50.0).contains(pos) {
            continue;
        }
        let pulse = (anim_time * 2.2 + event.id as f32 * 0.9).sin() * 0.5 + 0.5;
        // Pulse radius lives in world tiles, like every other map feature, so
        // it shrinks/grows with the settlement instead of ignoring the camera.
        // A public event is a small marker, not a map-sized magic circle. The
        // old radius grew with attendance and the filled disc covered several
        // tiles, which read as a spell/duel overlay.
        let radius = ((zoom * 0.42).clamp(2.5, 7.0) * (0.92 + pulse * 0.08)).max(2.5);
        let col = match event.kind {
            PublicEventKind::Birth => Color32::from_rgb(255, 190, 210),
            PublicEventKind::Celebration => Color32::from_rgb(255, 212, 105),
            PublicEventKind::Gathering => Color32::from_rgb(140, 220, 255),
            PublicEventKind::Speech => Color32::from_rgb(210, 180, 255),
            PublicEventKind::Festival => Color32::from_rgb(255, 165, 90),
        };
        painter.circle_filled(
            pos,
            radius * 0.55,
            Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 46),
        );
        painter.circle_stroke(
            pos,
            radius,
            Stroke::new(
                1.1,
                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 120),
            ),
        );
        if zoom >= 3.0 {
            painter.text(
                pos - Vec2::new(0.0, radius + 3.0),
                egui::Align2::CENTER_BOTTOM,
                format!(
                    "{} {} ({}Â·{:.0}%)",
                    event.kind.icon(),
                    event.kind.name(),
                    event.attendees,
                    event.joy * 100.0
                ),
                egui::FontId::proportional(9.5),
                col,
            );
        }
    }
}

/// Draw bounded, non-gory combat effects over the earth map. LOD selects a
/// smaller draw budget and skips sub-effect kinds at far zoom; the simulation
/// keeps at most `MAX_COMBAT_EFFECTS` live effects regardless.
pub fn draw_combat_vfx(
    painter: &egui::Painter,
    vfx: &CombatVfxWorld,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
) {
    if zoom < 1.1 || vfx.is_empty() {
        return;
    }
    let max_count = if zoom >= 10.0 {
        160
    } else if zoom >= 5.0 {
        96
    } else if zoom >= 2.5 {
        40
    } else {
        12
    };
    let pad_tiles = 12.0;
    let min_x = (view_rect.left() - map_rect.left()) / zoom - pad_tiles;
    let max_x = (view_rect.right() - map_rect.left()) / zoom + pad_tiles;
    let min_y = (view_rect.top() - map_rect.top()) / zoom - pad_tiles;
    let max_y = (view_rect.bottom() - map_rect.top()) / zoom + pad_tiles;
    let show_small = zoom >= 2.4;
    let show_mid = zoom >= 1.6;

    for effect in vfx.lod_effects(min_x, min_y, max_x, max_y, max_count) {
        let drawable = match effect.kind {
            CombatEffectKind::DustPuff | CombatEffectKind::Spark => show_small,
            CombatEffectKind::ArrowTrail | CombatEffectKind::ShieldFlash => show_mid,
            CombatEffectKind::ImpactRing => zoom >= 1.2,
            CombatEffectKind::MoraleShockwave => true,
        };
        if !drawable {
            continue;
        }
        let base = Pos2::new(
            map_rect.left() + effect.x * zoom,
            map_rect.top() + effect.y * zoom,
        );
        if !view_rect.expand(30.0).contains(base) {
            continue;
        }
        let progress = effect.progress();
        let alpha = (effect.freshness() * (0.45 + effect.intensity * 0.55) * 255.0)
            .clamp(0.0, 255.0) as u8;
        if alpha < 3 {
            continue;
        }
        let seed = effect.seed;

        match effect.kind {
            CombatEffectKind::DustPuff => {
                let col = Color32::from_rgba_unmultiplied(190, 174, 146, alpha);
                for i in 0..3u32 {
                    let a = vfx_unit(seed, 3 + i * 13) * std::f32::consts::TAU;
                    let spread = (0.2 + vfx_unit(seed, 40 + i * 13)) * (0.35 + progress);
                    let center = Pos2::new(
                        base.x + a.cos() * spread * zoom,
                        base.y + a.sin() * spread * zoom,
                    );
                    let r = ((0.26 + progress * 0.8) * zoom
                        * (0.55 + effect.intensity * 0.7))
                        .max(0.7);
                    painter.circle_filled(
                        center,
                        r,
                        Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), alpha / 2),
                    );
                }
            }
            CombatEffectKind::Spark => {
                let col = Color32::from_rgba_unmultiplied(255, 224, 150, alpha);
                let width = (zoom * 0.07).clamp(1.0, 2.0);
                for i in 0..2u32 {
                    let dir = effect.angle + (vfx_unit(seed, 7 + i * 11) - 0.5) * 1.3;
                    let len = ((0.35 + (1.0 - progress) * 1.1) * zoom
                        * (0.5 + effect.intensity))
                        .max(1.0);
                    let tail = Pos2::new(base.x + dir.cos() * len * 0.25, base.y + dir.sin() * len * 0.25);
                    let head = Pos2::new(base.x + dir.cos() * len, base.y + dir.sin() * len);
                    painter.line_segment([tail, head], Stroke::new(width, col));
                }
            }
            CombatEffectKind::ImpactRing => {
                let col = Color32::from_rgba_unmultiplied(236, 207, 158, alpha);
                let r = ((0.42 + progress * 2.3) * zoom * (0.7 + effect.intensity * 0.6))
                    .max(1.0);
                let width = ((1.0 - progress) * zoom * 0.13).clamp(0.8, 2.6);
                painter.circle_stroke(base, r, Stroke::new(width, col));
            }
            CombatEffectKind::ShieldFlash => {
                let col = Color32::from_rgba_unmultiplied(150, 228, 244, alpha);
                let r = ((0.55 + progress * 0.4) * zoom).max(1.0);
                painter.circle_stroke(
                    base,
                    r,
                    Stroke::new((zoom * 0.08).clamp(0.8, 2.0), col),
                );
                let width = (zoom * 0.06).clamp(0.8, 1.6);
                for i in 0..4u32 {
                    let a = effect.angle
                        + i as f32 * std::f32::consts::FRAC_PI_2
                        + vfx_unit(seed, 19 + i) * 0.4;
                    let inner = Pos2::new(
                        base.x + a.cos() * r * 0.55,
                        base.y + a.sin() * r * 0.55,
                    );
                    let outer = Pos2::new(
                        base.x + a.cos() * r * 1.1,
                        base.y + a.sin() * r * 1.1,
                    );
                    painter.line_segment([inner, outer], Stroke::new(width, col));
                }
            }
            CombatEffectKind::ArrowTrail => {
                let col = Color32::from_rgba_unmultiplied(226, 240, 255, alpha);
                let dir = Vec2::new(effect.angle.cos(), effect.angle.sin());
                let len = ((1.1 + effect.intensity * 3.1) * zoom).max(2.0);
                let tail = base - dir * len;
                let width = (zoom * 0.08).clamp(1.0, 2.0);
                painter.line_segment([tail, base], Stroke::new(width, col));
                let perp = Vec2::new(-dir.y, dir.x);
                let wing = (zoom * 0.16).clamp(1.0, 2.6);
                painter.line_segment(
                    [base, base - dir * wing + perp * wing],
                    Stroke::new(width, col),
                );
                painter.line_segment(
                    [base, base - dir * wing - perp * wing],
                    Stroke::new(width, col),
                );
            }
            CombatEffectKind::MoraleShockwave => {
                let col = Color32::from_rgba_unmultiplied(198, 170, 255, alpha);
                let r = ((0.7 + progress * 7.0 * effect.intensity) * zoom).max(1.0);
                painter.circle_filled(
                    base,
                    r * 0.8,
                    Color32::from_rgba_unmultiplied(198, 170, 255, alpha / 10),
                );
                painter.circle_stroke(
                    base,
                    r,
                    Stroke::new((zoom * 0.09).clamp(0.9, 2.4), col),
                );
            }
        }
    }
}

pub fn draw_infiltration_agents(
    painter: &egui::Painter,
    civ: &CivilizationSystem,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
) {
    for agent in civ.espionage.active_agents() {
        let pos = Pos2::new(
            map_rect.left() + agent.x * zoom,
            map_rect.top() + agent.y * zoom,
        );
        if !view_rect.expand(30.0).contains(pos) {
            continue;
        }
        let pulse = (anim_time * 4.0 + agent.id as f32).sin() * 0.5 + 0.5;
        let col = match agent.state {
            SpyState::Traveling => Color32::from_rgb(170, 190, 225),
            SpyState::Observing => Color32::from_rgb(205, 135, 255),
            SpyState::Stealing => Color32::from_rgb(255, 120, 205),
            SpyState::Exfiltrating => Color32::from_rgb(150, 235, 210),
            SpyState::Detected => Color32::from_rgb(255, 90, 90),
        };
        // A covert agent is a small hooded figure, not a purple "no entry"
        // disc with a slash. Height follows the camera like every other actor.
        let h = (zoom * 1.10).clamp(6.0, 52.0);
        let bob = (anim_time * 4.0 + agent.id as f32).sin() * h * 0.015;
        let base = pos + Vec2::new(0.0, bob);
        let cx = base.x;
        let feet = base.y + h * 0.16;
        let shoulder = base.y - h * 0.70;
        let half = h * 0.21;

        painter.circle_filled(
            Pos2::new(cx, feet - h * 0.02),
            half * 0.9,
            Color32::from_black_alpha(38),
        );
        for side in [-1.0f32, 1.0] {
            painter.rect_filled(
                Rect::from_min_size(
                    Pos2::new(cx + side * half * 0.42 - half * 0.14, feet - h * 0.30),
                    Vec2::new(half * 0.28, h * 0.30),
                ),
                0.0,
                Color32::from_rgb(34, 30, 40),
            );
        }
        painter.add(egui::Shape::convex_polygon(
            vec![
                Pos2::new(cx - half * 0.72, feet - h * 0.26),
                Pos2::new(cx + half * 0.72, feet - h * 0.26),
                Pos2::new(cx + half, shoulder),
                Pos2::new(cx - half, shoulder),
            ],
            Color32::from_rgb(46, 41, 56),
            Stroke::NONE,
        ));
        let head = Pos2::new(cx, shoulder - h * 0.10);
        painter.circle_filled(head, h * 0.16, Color32::from_rgb(58, 52, 72));
        painter.circle_filled(head, h * 0.115, Color32::from_rgb(206, 176, 146));
        painter.rect_filled(
            Rect::from_center_size(
                Pos2::new(head.x, head.y - h * 0.035),
                Vec2::new(h * 0.19, h * 0.075),
            ),
            0.0,
            Color32::from_rgb(58, 52, 72),
        );
        painter.line_segment(
            [
                Pos2::new(cx - half * 0.55, shoulder + h * 0.26),
                Pos2::new(cx + half * 0.55, shoulder + h * 0.18),
            ],
            Stroke::new((h * 0.055).max(1.0), col),
        );
        let gem = Pos2::new(cx + half * 0.55, shoulder + h * 0.02);
        painter.circle_filled(gem, (h * 0.045).max(0.9), col);
        if zoom >= 5.0 {
            painter.text(
                Pos2::new(cx, base.y - h * 0.92),
                egui::Align2::CENTER_BOTTOM,
                format!("SPY {}", agent.name),
                egui::FontId::proportional(9.0),
                col,
            );
        }
        if zoom >= 7.0 {
            let bar = Rect::from_min_size(
                Pos2::new(cx - half, feet + 2.0),
                Vec2::new(half * 2.0, 2.0),
            );
            painter.rect_filled(bar, 0.0, Color32::from_rgb(30, 24, 32));
            painter.rect_filled(
                Rect::from_min_size(
                    bar.min,
                    Vec2::new(bar.width() * agent.suspicion.clamp(0.0, 1.0), 2.0),
                ),
                0.0,
                Color32::from_rgb(240, 110, 130),
            );
        }
        let _ = pulse;
    }
}

pub fn draw_earth_liftoffs(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    space: &SpaceProgram,
    map_rect: Rect,
    zoom: f32,
    anim_time: f32,
) {
    for lo in &space.active_liftoffs {
        let bx = map_rect.left() + lo.x * zoom;
        let by = map_rect.top() + (lo.y - lo.altitude) * zoom;
        // `by` is already lifted by the rocket's altitude (world tiles), so the
        // rocket rect grows upward from that point like every other sprite.
        let pos = Pos2::new(bx, by);
        let sz = sprite_px(sprite_tiles::ROCKET, zoom);
        let jitter = (anim_time * 40.0).sin() * 1.2;
        let trail_col = Color32::from_rgba_unmultiplied(lo.color[0], lo.color[1], lo.color[2], 140);
        painter.circle_filled(pos + Vec2::new(jitter, sz.y * 0.08), sz.x * 0.38, trail_col);
        painter.image(
            atlas.rockets[0].id(),
            ground_anchored_rect(
                Pos2::new(pos.x + jitter, pos.y),
                sprite_tiles::ROCKET,
                0.0,
                zoom,
            ),
            UV_NORMAL,
            Color32::WHITE,
        );
        painter.text(
            pos + Vec2::new(sz.x * 0.7, 0.0),
            egui::Align2::LEFT_CENTER,
            format!("ðŸš€ -> {}", lo.target_name),
            egui::FontId::proportional(10.0),
            Color32::from_rgb(255, 225, 120),
        );
    }
}

/// Fraction of a gait quarter that must elapse before the rendered frame is
/// allowed to advance. Together with the per-animal cached previous frame this
/// gives the 4-frame cycle hysteresis: an animal hovering on a phase boundary
/// holds its pose instead of strobing between two sprites.
pub const ANIMAL_GAIT_HYSTERESIS: f32 = 0.12;

/// Deterministic render-side frame picker for a quadruped/bird/swimmer.
///
/// `prev` is the frame drawn last time for this animal, `moving` comes from the
/// simulation's real displacement flag and `phase` only advances while the
/// animal actually moves. Idle animals hold frame 0 and breathe via the render
/// bob, so a standing herd never marches in place.
#[inline]
pub fn animal_walk_frame(prev: u8, moving: bool, phase: f32) -> u8 {
    if !moving || !phase.is_finite() {
        return 0;
    }
    let turn = std::f32::consts::TAU;
    let quarter = turn * 0.25;
    let p = phase.rem_euclid(turn);
    let raw = ((p / quarter).floor() as u32 % 4) as u8;
    if raw == prev {
        return prev;
    }
    let within = p.rem_euclid(quarter) / quarter;
    if within < ANIMAL_GAIT_HYSTERESIS {
        prev
    } else {
        raw
    }
}

/// Same four cells as `animal_walk_frame`, chosen from the animal's real state.
/// A hunter that has stopped holds the wide contact (alert). A forager or
/// herder that has stopped holds the planted frame (graze or rest). Flight
/// keeps the wing cycle even when the displacement flag is clear.
pub fn animal_pose_frame(prev: u8, moving: bool, phase: f32, state: FaunaState) -> u8 {
    match state {
        FaunaState::Hunting if !moving => 2,
        FaunaState::Foraging | FaunaState::Herding if !moving => 0,
        FaunaState::Soaring => animal_walk_frame(prev, true, phase),
        _ => animal_walk_frame(prev, moving, phase),
    }
}

/// Pick the sheet cell for a resolved wildlife pose. Travel keeps the authored
/// four-cell gait; every planted or non-travel pose comes from the pose sheet.
fn wildlife_sprite<'a>(
    atlas: &'a SpriteAtlas,
    sp: Species,
    pose: WildlifePose,
    frame: u8,
) -> SpriteFrame<'a> {
    if pose.uses_gait_sheet() && frame > 0 {
        atlas.wildlife_frame(sp, frame as usize)
    } else {
        atlas.wildlife_pose(sp, pose, frame as usize)
    }
}

pub fn draw_wildlife(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    fauna: &FaunaWorld,
    selected_fauna_id: Option<u64>,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
    poses: &mut WildlifePoseStabilizer,
    drawn: &mut Vec<u64>,
) {
    let lod = AgentLod::from_zoom(zoom);
    // Creatures switch to full sprites a little earlier than humanoids; the
    // LOD caps still control how many individuals get drawn.
    let sprite_mode = zoom >= 3.2;
    let cap = agent_draw_cap(zoom, true);
    let stride = subsample_stride(fauna.active_len(), cap);
    // Wildlife silhouette is a fraction over one tile wide: body + head/antlers.
    let sz = sprite_px(sprite_tiles::WILDLIFE, zoom);

    // Fauna sort by the same shared key as citizens. This pass has no planet
    // reference, so the elevation term is zero: fauna order deterministically
    // on their feet. (Wildlife is drawn before the actor pass; terrain repair
    // for fauna is not possible without the terrain sampler here.)
    let order: Vec<usize> = {
        let mut v: Vec<usize> = (0..fauna.active_len()).collect();
        if lod.draws_individuals() {
            v.sort_by_key(|&i| {
                crate::sim::terrain_25d::world_key(WorldKind::Actor, fauna.y[i], 0.0, fauna.ids[i])
            });
        }
        v
    };

    // Render-only herd spacing memory. The simulation already resolves body
    // overlaps; this only keeps two visible sprites at the same sub-tile spot
    // from stacking into one silhouette.
    let mut placed_herds: Vec<(u32, u64, f32, f32)> =
        Vec::with_capacity(cap.min(fauna.active_len()));

    for i in order {
        let is_selected = selected_fauna_id == Some(fauna.ids[i]);
        // Far zoom draws no individual fauna; the settlement cluster markers
        // from `draw_humanoids` carry the "life" read instead.
        if !is_selected && (!lod.draws_individuals() || i % stride != 0) {
            continue;
        }
        let sx = map_rect.left() + fauna.x[i] * zoom;
        let sy = map_rect.top() + fauna.y[i] * zoom;
        if sx < view_rect.left() - 20.0
            || sx > view_rect.right() + 20.0
            || sy < view_rect.top() - 20.0
            || sy > view_rect.bottom() + 20.0
        {
            continue;
        }
        let sp = fauna.species[i];
        let (herd_dx, herd_dy) = herd_render_offset(
            fauna.ids[i],
            fauna.herd_id[i],
            sp,
            fauna.x[i],
            fauna.y[i],
            &placed_herds,
        );
        let pos = Pos2::new(sx + herd_dx * zoom, sy + herd_dy * zoom);
        if lod == AgentLod::Aggregate {
            // Selected fauna stay findable when zoomed all the way out.
            painter.circle_filled(pos, 3.0, Color32::from_rgb(255, 238, 170));
            painter.circle_stroke(pos, 5.0, Stroke::new(1.5, Color32::WHITE));
            continue;
        }
        drawn.push(fauna.ids[i]);
        // Juveniles read as visibly smaller without a second sprite set. The
        // growth window is the species' real mature age, so a young hare is
        // adult-sized long before a young bear. A newborn also fades in over
        // its first ~0.9 days instead of popping into the world.
        let age = if fauna.age_days[i].is_finite() {
            fauna.age_days[i].max(0.0)
        } else {
            0.0
        };
        let birth_t = (age / 0.9).clamp(0.0, 1.0);
        let age_scale = wildlife_age_scale(sp, age);
        let birth_alpha = (255.0 * (0.28 + 0.72 * birth_t)) as u8;
        let draw_sz = sz * age_scale;
        let draw_tiles = sprite_tiles::WILDLIFE * age_scale;

        if !sprite_mode {
            // LOD marker: still tile-proportional, with a 1 px raster guard.
            let (rgb, radius_tiles) = sp.lod_marker();
            let col = Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], birth_alpha);
            let r = (radius_tiles * zoom).max(MIN_MARKER_PX);
            painter.circle_filled(pos, r * age_scale, col);
        } else {
            // Pose comes from real simulation state; the stabilizer adds a
            // short hold/cross-fade so alert<->graze and walk<->run cannot
            // flicker when state changes for a single tick.
            let moving = fauna.moving[i];
            let input = WildlifeAnimInput {
                species: sp,
                state: fauna.state[i],
                moving,
                age_days: age,
                walk_phase: fauna.walk_phase[i],
                anim_time,
                resting: crate::sim::fauna::resting_now(age, fauna.ids[i]),
                herd_id: fauna.herd_id[i],
                seed: fauna.ids[i],
            };
            let desired = wildlife_desired_pose(&input);
            // The pose stabilizer still snaps/blends the pose, but the old
            // translucent "previous pose" duplicate is not painted: at 8-24 px
            // it read as a second, ghost animal behind the real one.
            let (pose, _ghost) = poses.resolve(fauna.ids[i], desired, anim_time);
            let frame = wildlife_pose_frame(&input, pose);
            let sprite = wildlife_sprite(atlas, sp, pose, frame);
            // Facing comes from the simulation's smoothed heading with
            // hysteresis, never from a per-frame velocity sign test.
            let uv = oriented_sheet_uv(sprite.uv, fauna.facing[i] < 0);
            // Resting animals bob very slightly instead of rotating.
            let bob = if moving {
                0.0
            } else {
                let phase = anim_time * 1.7 + fauna.ids[i] as f32 * 0.61;
                (phase.sin() * 0.03).clamp(-0.03, 0.03)
            };
            // Feet sit on the animal's ground point; a two-layer contact shadow
            // plus a dark backing silhouette keep light-furred animals from
            // hovering and separate them from bright ground/foliage.
            let rect = ground_anchored_rect(pos, draw_tiles, bob, zoom);
            let shadow_r = (draw_tiles.x * zoom * 0.36).max(MIN_MARKER_PX);
            painter.circle_filled(pos, shadow_r, Color32::from_black_alpha(22));
            contact_shadow(painter, pos, draw_tiles, zoom, 52);
            painter.image(
                sprite.texture.id(),
                rect.expand(zoom * 0.04),
                uv,
                Color32::from_black_alpha((30.0 * birth_t) as u8),
            );
            painter.image(
                sprite.texture.id(),
                rect,
                uv,
                Color32::from_rgba_unmultiplied(255, 255, 255, birth_alpha),
            );

            if fauna.state[i] == FaunaState::Fleeing && zoom >= 8.0 {
                // Use the compact vector badge, not the old 10x10 white
                // speech plate: a whole herd used to wear white squares.
                let radius = (zoom * 0.13).clamp(3.0, 6.0);
                draw_emote_badge(
                    painter,
                    Pos2::new(rect.center().x, rect.top() - radius - 1.0),
                    ReactionEmote::Alert,
                    radius,
                );
            }
        }

        if fauna.herd_id[i] != 0 {
            placed_herds.push((fauna.herd_id[i], fauna.ids[i], fauna.x[i], fauna.y[i]));
        }

        if selected_fauna_id == Some(fauna.ids[i]) {
            let center = ground_anchored_rect(pos, draw_tiles, 0.0, zoom).center();
            painter.circle_stroke(center, draw_sz.x * 0.72, Stroke::new(2.0, Color32::WHITE));
        }
    }
}

// --- Carrion --------------------------------------------------------------
//
// Carcasses are drawn as flattened remains, never as gore. The four decay
// stages are distinct silhouettes: hide and haunch (fresh), exposed ribs
// (turning), a dark collapsed stain (rotten), and a pale, clean skeleton
// (bones). Flies orbit only while meat remains. The whole pass is programmatic
// pixel art so it follows zoom exactly and needs no extra atlas cells.

pub const CARCASS_DRAW_CAP: usize = 96;
/// Below this zoom a carcass is a single ground-coloured pixel.
pub const CARCASS_SYMBOL_ZOOM: f32 = 1.4;
/// At and above this zoom the ribs, skull and flies are legible.
pub const CARCASS_DETAIL_ZOOM: f32 = 3.2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CarcassLod {
    Hidden,
    Symbols,
    Detail,
}

impl CarcassLod {
    pub fn from_zoom(zoom: f32) -> Self {
        if !zoom.is_finite() || zoom < CARCASS_SYMBOL_ZOOM {
            Self::Hidden
        } else if zoom < CARCASS_DETAIL_ZOOM {
            Self::Symbols
        } else {
            Self::Detail
        }
    }

    pub fn draws_detail(self) -> bool {
        self == Self::Detail
    }
}

/// Per-frame carcass draw budget. Tight enough that a mass die-off cannot
/// flood the frame, loose enough to show a full kill site.
pub fn carcass_draw_cap(zoom: f32) -> usize {
    match CarcassLod::from_zoom(zoom) {
        CarcassLod::Hidden => 0,
        CarcassLod::Symbols => 48,
        CarcassLod::Detail => CARCASS_DRAW_CAP,
    }
}

/// How many carcasses are painted out of `total` at `zoom`. Pure, so the LOD
/// budget is testable without an egui painter.
pub fn carcass_visible_count(total: usize, zoom: f32) -> usize {
    let cap = carcass_draw_cap(zoom);
    if cap == 0 || total == 0 {
        0
    } else if total <= cap {
        total
    } else {
        total.div_ceil(subsample_stride(total, cap))
    }
}

fn carcass_seed(c: &Carcass) -> u32 {
    let xi = (c.x * 16.0).round() as i32 as u32;
    let yi = (c.y * 16.0).round() as i32 as u32;
    xi.wrapping_mul(0x9E37_79B1) ^ yi.rotate_left(16)
}

fn carcass_stage_colors(stage: CarcassStage) -> ([u8; 3], [u8; 3], [u8; 3]) {
    match stage {
        // hide, shadow/stain, exposed bone
        CarcassStage::Fresh => ([118, 82, 52], [66, 48, 34], [222, 214, 192]),
        CarcassStage::Turning => ([102, 78, 56], [56, 48, 38], [224, 216, 194]),
        CarcassStage::Rotten => ([88, 84, 62], [48, 50, 38], [214, 208, 186]),
        CarcassStage::Bones => ([176, 170, 150], [62, 58, 48], [228, 222, 202]),
    }
}

fn carcass_c(rgb: [u8; 3], alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], alpha)
}

/// Draw all visible carcasses. Call after ground/buildings and before actors
/// so remains sit on the ground and animals stand over them.
pub fn draw_carcasses(
    painter: &egui::Painter,
    carcasses: &[Carcass],
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
) {
    let lod = CarcassLod::from_zoom(zoom);
    if lod == CarcassLod::Hidden || carcasses.is_empty() {
        return;
    }
    let stride = subsample_stride(carcasses.len(), carcass_draw_cap(zoom));
    if stride == usize::MAX {
        return;
    }

    // Cull and depth-sort. The index tie-break keeps equal rows stable and
    // deterministic across frames.
    let mut order: Vec<(f32, usize)> = Vec::with_capacity(carcasses.len().min(64));
    let mut i = 0usize;
    while i < carcasses.len() {
        let c = &carcasses[i];
        if c.x.is_finite() && c.y.is_finite() {
            let pos = Pos2::new(map_rect.left() + c.x * zoom, map_rect.top() + c.y * zoom);
            if point_in_view(pos, view_rect, 40.0) {
                order.push((c.y, i));
            }
        }
        i = i.saturating_add(stride.max(1));
    }
    order.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });

    for (_, idx) in order {
        let c = &carcasses[idx];
        let pos = Pos2::new(map_rect.left() + c.x * zoom, map_rect.top() + c.y * zoom);
        draw_carcass_at(painter, c, pos, zoom, lod, anim_time);
    }
}

fn draw_carcass_at(
    painter: &egui::Painter,
    c: &Carcass,
    ground: Pos2,
    zoom: f32,
    lod: CarcassLod,
    anim_time: f32,
) {
    let stage = c.stage();
    let (hide, stain, bone) = carcass_stage_colors(stage);
    // Smaller kills draw smaller remains; alpha fades as the carcass is
    // stripped so a nearly eaten body disappears instead of popping.
    let size_scale = (0.45 + (c.biomass.max(0.0) / 40.0).sqrt() * 0.55).clamp(0.45, 1.15);
    let body_len = (0.82 * size_scale * zoom).max(3.0);
    let body_h = (body_len * 0.34).max(1.5);
    let fade = (0.35 + 0.65 * (c.biomass / 2.5).clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let alpha = (232.0 * fade) as u8;
    let flesh_alpha = (alpha as f32 * (0.28 + 0.72 * c.freshness())) as u8;

    if !lod.draws_detail() {
        let col = if stage == CarcassStage::Bones {
            carcass_c(bone, alpha)
        } else {
            carcass_c(hide, alpha)
        };
        painter.rect_filled(
            Rect::from_center_size(ground, Vec2::new(3.0, 2.0)),
            0.5,
            col,
        );
        return;
    }

    // Dark flattened apron keeps the body anchored to the ground without any
    // red or glossy "gore" colour.
    painter.rect_filled(
        Rect::from_center_size(
            ground + Vec2::new(0.0, body_h * 0.22),
            Vec2::new(body_len * 1.18, body_h * 0.82),
        ),
        (body_h * 0.28).min(2.0),
        carcass_c(stain, (alpha as f32 * 0.34) as u8),
    );

    if stage != CarcassStage::Bones && flesh_alpha > 4 {
        // Torso and haunch: two flat rectangles read as a fallen animal.
        painter.rect_filled(
            Rect::from_center_size(
                ground + Vec2::new(body_len * 0.04, -body_h * 0.10),
                Vec2::new(body_len * 0.78, body_h),
            ),
            (body_h * 0.22).min(2.0),
            carcass_c(hide, flesh_alpha),
        );
        painter.rect_filled(
            Rect::from_center_size(
                ground + Vec2::new(body_len * 0.30, -body_h * 0.02),
                Vec2::new(body_len * 0.36, body_h * 1.08),
            ),
            (body_h * 0.18).min(2.0),
            carcass_c(hide, (flesh_alpha as f32 * 0.82) as u8),
        );

        // Neck and head, tucked toward the front.
        let head = Rect::from_center_size(
            ground + Vec2::new(-body_len * 0.42, -body_h * 0.06),
            Vec2::new(body_len * 0.22, body_h * 0.56),
        );
        painter.rect_filled(
            head,
            (body_h * 0.18).min(2.0),
            carcass_c(hide, flesh_alpha),
        );
        let eye = (body_len * 0.035).max(1.0);
        painter.rect_filled(
            Rect::from_center_size(
                head.center() + Vec2::new(-head.width() * 0.16, -head.height() * 0.10),
                Vec2::splat(eye),
            ),
            0.0,
            Color32::from_rgba_unmultiplied(28, 24, 20, (flesh_alpha as f32 * 0.7) as u8),
        );
    }

    // Ribs and skull emerge as flesh recedes. Bones always show the full cage.
    let rib_count = match stage {
        CarcassStage::Fresh => 0,
        CarcassStage::Turning => 2,
        CarcassStage::Rotten => 3,
        CarcassStage::Bones => 4,
    };
    let bone_alpha = if stage == CarcassStage::Bones {
        alpha
    } else {
        (alpha as f32 * (0.45 + 0.55 * (1.0 - c.freshness()))) as u8
    };
    let stroke_w = (body_h * 0.16).clamp(1.0, 2.0);
    for k in 0..rib_count {
        let t = if rib_count <= 1 {
            0.5
        } else {
            k as f32 / (rib_count - 1) as f32
        };
        let x = ground.x + body_len * (-0.26 + 0.52 * t);
        let top = ground.y - body_h * (0.46 + 0.10 * remnant_unit(carcass_seed(c), 20 + k));
        let bottom = ground.y + body_h * 0.30;
        painter.line_segment(
            [Pos2::new(x, top), Pos2::new(x, bottom)],
            Stroke::new(stroke_w, carcass_c(bone, bone_alpha)),
        );
    }

    // Skull and, for bare bones, two leg bones.
    let skull = Rect::from_center_size(
        ground + Vec2::new(-body_len * 0.43, -body_h * 0.08),
        Vec2::new((body_len * 0.20).max(2.0), (body_h * 0.52).max(1.5)),
    );
    painter.rect_filled(skull, 0.0, carcass_c(bone, bone_alpha));
    if stage == CarcassStage::Bones {
        for k in 0..2u32 {
            let sx = ground.x - body_len * (0.10 + 0.26 * k as f32);
            painter.line_segment(
                [
                    Pos2::new(sx, ground.y + body_h * 0.18),
                    Pos2::new(sx + body_len * 0.28, ground.y + body_h * 0.62),
                ],
                Stroke::new(stroke_w, carcass_c(bone, bone_alpha)),
            );
        }
    }

    // Flies: two or three one-pixel specks orbiting fresh/turning/rotten
    // remains. They vanish with the meat, so bones stay quiet.
    if stage != CarcassStage::Bones && zoom >= 6.0 {
        let seed = carcass_seed(c);
        let flies = if stage == CarcassStage::Rotten { 3 } else { 2 };
        for k in 0..flies {
            let phase = anim_time * 1.9 + remnant_unit(seed, 40 + k) * std::f32::consts::TAU;
            let fx = ground.x + phase.cos() * body_len * (0.32 + 0.18 * remnant_unit(seed, 50 + k));
            let fy = ground.y - body_h * 0.55
                + phase.sin() * body_h * 0.45
                - remnant_unit(seed, 60 + k) * body_h * 0.3;
            painter.rect_filled(
                Rect::from_center_size(Pos2::new(fx, fy), Vec2::splat(1.0)),
                0.0,
                Color32::from_rgba_unmultiplied(38, 36, 30, 170),
            );
        }
    }
}

/// Shared depth key for a citizen or animal: its feet are the ground contact.
pub fn actor_depth_key(planet: &Planet, x: f32, y: f32, id: u64) -> DepthKey {
    crate::sim::terrain_25d::world_key(
        WorldKind::Actor,
        y,
        planet.elevation[planet.idx_at(x, y)],
        id,
    )
}

/// True when `building` is in front of `actor` and its silhouette covers the
/// actor's feet, i.e. the actor is hidden behind it.
fn structure_hides_actor(
    building: DepthKey,
    actor: DepthKey,
    feet: Pos2,
    silhouette: Rect,
) -> bool {
    building > actor && silhouette.contains(feet)
}

/// Per-frame index of structures that can hide an agent standing behind them.
///
/// Buildings are bucketed by the map tiles their silhouette covers, so the
/// per-agent lookup stays O(1) and the index is bounded by the visible set.
struct BuildingOccluders {
    buckets: HashMap<(i32, i32), Vec<(DepthKey, Rect)>>,
}

impl BuildingOccluders {
    fn collect(
        civ: &CivilizationSystem,
        planet: &Planet,
        map_rect: Rect,
        view_rect: Rect,
        zoom: f32,
    ) -> Self {
        let mut index = Self {
            buckets: HashMap::new(),
        };
        for t in &civ.tribes {
            for b in &t.buildings {
                let ground = building_footprint_rect(map_rect, zoom, b);
                let silhouette = building_visual_rect(ground, zoom, b);
                if !view_rect.expand(64.0).intersects(silhouette) {
                    continue;
                }
                index.insert(
                    building_depth_key(planet, b),
                    silhouette,
                    map_rect,
                    zoom,
                );
            }
        }
        index
    }

    fn insert(&mut self, key: DepthKey, silhouette: Rect, map_rect: Rect, zoom: f32) {
        if !zoom.is_finite() || zoom <= 0.0 {
            return;
        }
        let min_tx = ((silhouette.left() - map_rect.left()) / zoom).floor() as i32;
        let max_tx = ((silhouette.right() - map_rect.left()) / zoom).floor() as i32;
        let min_ty = ((silhouette.top() - map_rect.top()) / zoom).floor() as i32;
        let max_ty = ((silhouette.bottom() - map_rect.top()) / zoom).floor() as i32;
        let cells = (max_tx as i64 - min_tx as i64 + 1).max(0)
            * (max_ty as i64 - min_ty as i64 + 1).max(0);
        // Hard bound: an absurd silhouette (bad zoom) never allocates.
        if cells <= 0 || cells > 64 {
            return;
        }
        for ty in min_ty..=max_ty {
            for tx in min_tx..=max_tx {
                self.buckets
                    .entry((tx, ty))
                    .or_default()
                    .push((key, silhouette));
            }
        }
    }

    fn hides(&self, feet: Pos2, actor: DepthKey, map_rect: Rect, zoom: f32) -> bool {
        if !zoom.is_finite() || zoom <= 0.0 {
            return false;
        }
        let tx = ((feet.x - map_rect.left()) / zoom).floor() as i32;
        let ty = ((feet.y - map_rect.top()) / zoom).floor() as i32;
        self.buckets.get(&(tx, ty)).is_some_and(|list| {
            list.iter()
                .any(|(key, silhouette)| structure_hides_actor(*key, actor, feet, *silhouette))
        })
    }
}

// --- Courtship / birth painting -------------------------------------------
//
// Everything here is built from painter primitives (circles, rounded rects,
// polygons) so the sequence needs no atlas entries. Sizes are expressed in
// tiles or in `zoom` multiples, matching the rest of the world renderer, and
// all motion is a pure function of `anim_time` and the pair's seed.

fn courtship_tint(kind: PairKind) -> Color32 {
    match kind {
        PairKind::Human => Color32::from_rgb(234, 178, 138),
        PairKind::Animal(sp) => match sp {
            Species::Deer => Color32::from_rgb(205, 155, 92),
            Species::Bison => Color32::from_rgb(138, 92, 56),
            Species::Boar => Color32::from_rgb(156, 102, 82),
            Species::Wolf => Color32::from_rgb(190, 200, 215),
            Species::Bear => Color32::from_rgb(112, 68, 42),
            Species::Eagle => Color32::from_rgb(240, 225, 180),
            Species::Fish => Color32::from_rgb(90, 220, 235),
            Species::Hare => Color32::from_rgb(214, 198, 168),
            Species::Elk => Color32::from_rgb(158, 118, 74),
            Species::Fox => Color32::from_rgb(232, 138, 66),
            Species::Cougar => Color32::from_rgb(206, 168, 112),
            Species::Vulture => Color32::from_rgb(132, 106, 88),
            Species::Seal => Color32::from_rgb(150, 164, 176),
            Species::Crab => Color32::from_rgb(226, 104, 72),
        },
    }
}

fn hair_tint(kind: PairKind, seed: u32) -> Color32 {
    let d = seed_unit(seed, 61);
    match kind {
        PairKind::Human => {
            let v = (62.0 + d * 90.0) as u8;
            Color32::from_rgb(v.saturating_add(24), v, v.saturating_sub(14))
        }
        PairKind::Animal(_) => {
            let base = courtship_tint(kind);
            Color32::from_rgb(
                base.r().saturating_sub(30),
                base.g().saturating_sub(30),
                base.b().saturating_sub(30),
            )
        }
    }
}

fn heart_colour(alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(246, 102, 142, alpha)
}

/// Classic heart from two overlapping circles plus a downward triangle.
fn draw_heart(painter: &egui::Painter, center: Pos2, half: f32, colour: Color32) {
    if half <= 0.05 {
        return;
    }
    let r = half * 0.52;
    let cx = half * 0.48;
    painter.circle_filled(
        Pos2::new(center.x - cx, center.y - half * 0.30),
        r,
        colour,
    );
    painter.circle_filled(
        Pos2::new(center.x + cx, center.y - half * 0.30),
        r,
        colour,
    );
    painter.add(egui::Shape::convex_polygon(
        vec![
            Pos2::new(center.x - half * 0.98, center.y - half * 0.02),
            Pos2::new(center.x + half * 0.98, center.y - half * 0.02),
            Pos2::new(center.x, center.y + half * 1.05),
        ],
        colour,
        Stroke::NONE,
    ));
}

/// Four-point sparkle, drawn as two thin diamonds.
fn draw_sparkle(painter: &egui::Painter, center: Pos2, size: f32, colour: Color32) {
    if size <= 0.05 {
        return;
    }
    painter.add(egui::Shape::convex_polygon(
        vec![
            Pos2::new(center.x, center.y - size),
            Pos2::new(center.x + size * 0.26, center.y),
            Pos2::new(center.x, center.y + size),
            Pos2::new(center.x - size * 0.26, center.y),
        ],
        colour,
        Stroke::NONE,
    ));
    painter.add(egui::Shape::convex_polygon(
        vec![
            Pos2::new(center.x - size * 0.74, center.y),
            Pos2::new(center.x, center.y - size * 0.22),
            Pos2::new(center.x + size * 0.74, center.y),
            Pos2::new(center.x, center.y + size * 0.22),
        ],
        colour,
        Stroke::NONE,
    ));
}

fn draw_soft_glow(painter: &egui::Painter, center: Pos2, radius: f32, colour: Color32) {
    let base = colour.a() as f32;
    for k in 0..3 {
        let rr = radius * (1.0 + k as f32 * 0.42);
        let a = (base * (0.50 - k as f32 * 0.14)).max(0.0) as u8;
        painter.circle_filled(
            center,
            rr,
            Color32::from_rgba_unmultiplied(colour.r(), colour.g(), colour.b(), a),
        );
    }
}

/// Flattened ground ellipse (a ring on the ground plane). `Shape::line` has no
/// ellipse primitive, so a short closed polyline is used.
fn draw_ground_ring(
    painter: &egui::Painter,
    center: Pos2,
    rx: f32,
    ry: f32,
    stroke: Stroke,
) {
    let n = 28usize;
    let mut pts = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let a = k as f32 / n as f32 * std::f32::consts::TAU;
        pts.push(Pos2::new(center.x + a.cos() * rx, center.y + a.sin() * ry));
    }
    painter.add(egui::Shape::line(pts, stroke));
}

/// One tiny courting figure. Humans are a head plus a tapered body; animals are
/// a low body plus a head, so a mixed pair still reads at a glance.
fn draw_courtship_figure(
    painter: &egui::Painter,
    ground: Pos2,
    kind: PairKind,
    seed: u32,
    side: usize,
    face: f32,
    pulse: f32,
    lean: f32,
    zoom: f32,
) {
    let height = 0.62 * zoom;
    let body = courtship_tint(kind);
    let dark = hair_tint(kind, seed.wrapping_add(side as u32 * 17));
    match kind {
        PairKind::Human => {
            let head_r = height * 0.17;
            let sway = lean * height * 0.10 * if side == 0 { 1.0 } else { -1.0 };
            let head = Pos2::new(ground.x + sway, ground.y - height + head_r);
            let half_w = height * 0.13;
            let shoulder_y = head.y + head_r * 0.85;
            painter.add(egui::Shape::convex_polygon(
                vec![
                    Pos2::new(head.x - half_w, shoulder_y),
                    Pos2::new(head.x + half_w, shoulder_y),
                    Pos2::new(head.x + half_w * 1.35, ground.y),
                    Pos2::new(head.x - half_w * 1.35, ground.y),
                ],
                body,
                Stroke::NONE,
            ));
            // Arms reaching toward the partner.
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(head.x, shoulder_y + height * 0.05),
                    Pos2::new(head.x + sway * 1.6, shoulder_y + height * 0.20),
                ],
                Stroke::new((height * 0.05).max(0.7), body),
            ));
            painter.circle_filled(head, head_r, body);
            painter.circle_filled(
                Pos2::new(head.x - sway * 0.15, head.y - head_r * 0.35),
                head_r * 0.62,
                dark,
            );
        }
        PairKind::Animal(_) => {
            let h = height * 0.62;
            let body_r = Pos2::new(
                ground.x - side as f32 * zoom * 0.02,
                ground.y - h * 0.55,
            );
            let len = h * 0.75 * (1.0 + pulse * 0.04);
            painter.rect_filled(
                Rect::from_center_size(body_r, Vec2::new(len * 2.0, h * 0.62)),
                h * 0.30,
                body,
            );
            // Head at the end facing the partner.
            let face = if face.abs() < 0.1 { -1.0 } else { face.signum() };
            let head = Pos2::new(body_r.x + face * len * 0.92, body_r.y - h * 0.34);
            painter.circle_filled(head, h * 0.26, body);
            // Ears/antlers keep the silhouette species-ish without an atlas.
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(head.x, head.y - h * 0.20),
                    Pos2::new(head.x + face * h * 0.12, head.y - h * 0.62),
                ],
                Stroke::new((h * 0.09).max(0.6), dark),
            ));
            // Legs.
            for leg in 0..2 {
                let lx = body_r.x + (leg as f32 * 2.0 - 1.0) * len * 0.55;
                painter.add(egui::Shape::line(
                    vec![
                        Pos2::new(lx, body_r.y + h * 0.24),
                        Pos2::new(lx, ground.y),
                    ],
                    Stroke::new((h * 0.10).max(0.6), dark),
                ));
            }
        }
    }
}

fn draw_courtship_marker(
    painter: &egui::Painter,
    center: Pos2,
    kind: PairKind,
    seed: u32,
    anim_time: f32,
    zoom: f32,
) {
    let pulse = heart_pulse(anim_time, seed);
    let size = (zoom * 0.55).max(2.6) * pulse;
    let anchor = Pos2::new(center.x, center.y - (zoom * 0.8).max(3.0));
    let tint = courtship_tint(kind);
    draw_soft_glow(
        painter,
        anchor,
        size * 1.5,
        Color32::from_rgba_unmultiplied(tint.r(), tint.g(), tint.b(), 54),
    );
    draw_heart(painter, anchor, size, heart_colour(238));
}

/// Shortest horizontal delta on the toroidal map, in tiles. A pair at the
/// east/west seam must not draw a line across the whole screen.
fn wrap_tile_dx(dx: f32) -> f32 {
    let w = GRID_W as f32;
    (dx + w * 0.5).rem_euclid(w) - w * 0.5
}

fn draw_courtship_pair(
    painter: &egui::Painter,
    pair: &CourtingPair,
    center: Pos2,
    zoom: f32,
    _anim_time: f32,
) {
    // Deliberately minimal. The real citizens are already posed by
    // `draw_humanoids`; a second ring, glow, arms, bond line, sparks and a
    // column of hearts made the pair look like translucent ghosts. One small
    // heart over two visible people is enough to read as courtship.
    let progress = pair.progress();
    if progress < 0.10 {
        return;
    }
    let in_game_time = progress * pair.duration;
    let pulse = heart_pulse(in_game_time, pair.seed);
    let pos = Pos2::new(center.x, center.y - 0.92 * zoom);
    draw_heart(
        painter,
        pos,
        (0.075 + 0.020 * pulse) * zoom,
        heart_colour((185.0 * (1.0 - progress * 0.30)) as u8),
    );
}
/// A newborn that actually looks born: a rocking cradle for humans, a straw
/// nest for animals, with a swaddled body and closed eyes. The old birth flash
/// drew a tiny standing adult, which read as a second person appearing out of
/// nowhere.
fn draw_newborn_rest(
    painter: &egui::Painter,
    center: Pos2,
    kind: PairKind,
    seed: u32,
    progress: f32,
    zoom: f32,
    fade: f32,
) {
    let rock = ((progress * std::f32::consts::TAU * 1.8)
        + seed_unit(seed, 111) * std::f32::consts::TAU)
        .sin()
        * 0.025
        * zoom;
    let base = Pos2::new(center.x, center.y - 0.10 * zoom + rock);
    let skin = Color32::from_rgba_unmultiplied(242, 204, 176, (235.0 * fade) as u8);
    let wood = Color32::from_rgba_unmultiplied(126, 82, 50, (230.0 * fade) as u8);
    let wood_dark = Color32::from_rgba_unmultiplied(82, 51, 31, (220.0 * fade) as u8);
    let cloth = Color32::from_rgba_unmultiplied(230, 218, 190, (225.0 * fade) as u8);
    let hair = Color32::from_rgba_unmultiplied(92, 64, 42, (220.0 * fade) as u8);

    if kind.is_human() {
        // Rockers (two shallow arcs) and a warm wooden basket.
        let rx = 0.34 * zoom;
        let ry = 0.07 * zoom;
        for side in [-1.0f32, 1.0] {
            let pts = ground_ellipse_points(
                Pos2::new(base.x + side * 0.18 * zoom, base.y + 0.10 * zoom),
                rx * 0.58,
                ry,
            );
            painter.add(egui::Shape::closed_line(
                pts,
                Stroke::new((zoom * 0.035).clamp(0.7, 2.0), wood_dark),
            ));
        }
        let basket = Rect::from_center_size(base, Vec2::new(0.56 * zoom, 0.20 * zoom));
        painter.rect_filled(basket, 0.07 * zoom, wood);
        painter.rect_filled(
            basket.shrink2(Vec2::new(0.05 * zoom, 0.045 * zoom)),
            0.05 * zoom,
            cloth,
        );
        painter.rect_stroke(
            basket,
            0.07 * zoom,
            Stroke::new((zoom * 0.025).clamp(0.6, 1.6), wood_dark),
            egui::StrokeKind::Inside,
        );
        // Swaddled baby: body, head, a tuft of hair and two closed eyes.
        let head = Pos2::new(base.x - 0.06 * zoom, base.y - 0.05 * zoom);
        let body = Rect::from_center_size(
            Pos2::new(base.x + 0.10 * zoom, base.y + 0.01 * zoom),
            Vec2::new(0.24 * zoom, 0.10 * zoom),
        );
        painter.rect_filled(body, 0.05 * zoom, cloth);
        painter.circle_filled(head, (0.072 * zoom).max(1.2), skin);
        painter.circle_filled(
            Pos2::new(head.x - 0.01 * zoom, head.y - 0.045 * zoom),
            (0.036 * zoom).max(0.8),
            hair,
        );
        for eye in [-1.0f32, 1.0] {
            painter.line_segment(
                [
                    Pos2::new(head.x + eye * 0.026 * zoom, head.y + 0.006 * zoom),
                    Pos2::new(head.x + eye * 0.026 * zoom + 0.018 * zoom, head.y + 0.006 * zoom),
                ],
                Stroke::new((zoom * 0.012).clamp(0.5, 1.1), wood_dark),
            );
        }
    } else {
        // Straw nest with a dark centre, then a small curled newborn.
        let nest = ground_ellipse_points(base, 0.34 * zoom, 0.15 * zoom);
        painter.add(egui::Shape::convex_polygon(
            nest.clone(),
            Color32::from_rgba_unmultiplied(170, 135, 74, (225.0 * fade) as u8),
            Stroke::NONE,
        ));
        painter.add(egui::Shape::closed_line(
            nest,
            Stroke::new((zoom * 0.025).clamp(0.5, 1.4), wood_dark),
        ));
        let inner = ground_ellipse_points(
            Pos2::new(base.x, base.y - 0.01 * zoom),
            0.24 * zoom,
            0.09 * zoom,
        );
        painter.add(egui::Shape::convex_polygon(
            inner,
            Color32::from_rgba_unmultiplied(112, 82, 46, (210.0 * fade) as u8),
            Stroke::NONE,
        ));
        let body = ground_ellipse_points(
            Pos2::new(base.x + 0.04 * zoom, base.y - 0.035 * zoom),
            0.18 * zoom,
            0.075 * zoom,
        );
        painter.add(egui::Shape::convex_polygon(
            body,
            Color32::from_rgba_unmultiplied(198, 152, 104, (235.0 * fade) as u8),
            Stroke::NONE,
        ));
        let head = Pos2::new(base.x - 0.13 * zoom, base.y - 0.055 * zoom);
        painter.circle_filled(head, (0.065 * zoom).max(1.1), skin);
        painter.line_segment(
            [
                Pos2::new(head.x - 0.035 * zoom, head.y + 0.008 * zoom),
                Pos2::new(head.x + 0.010 * zoom, head.y + 0.008 * zoom),
            ],
            Stroke::new((zoom * 0.012).clamp(0.5, 1.1), wood_dark),
        );
        painter.circle_filled(
            Pos2::new(head.x + 0.01 * zoom, head.y - 0.05 * zoom),
            (0.024 * zoom).max(0.7),
            hair,
        );
    }
}

fn draw_birth_flash_full(
    painter: &egui::Painter,
    burst: &BirthFlash,
    center: Pos2,
    zoom: f32,
    _anim_time: f32,
) {
    let p = burst.progress();
    let fade = (1.0 - p).clamp(0.0, 1.0);
    if fade <= 0.01 {
        return;
    }
    // A small cradle/nest is the whole effect. The old expanding rings,
    // glow, six hearts and sparkles read as another ghost being born on top
    // of the parents.
    draw_newborn_rest(
        painter,
        Pos2::new(center.x, center.y + 0.02 * zoom),
        burst.kind,
        burst.seed,
        p,
        zoom,
        fade,
    );
    draw_heart(
        painter,
        Pos2::new(center.x, center.y - 0.62 * zoom),
        (0.065 + 0.015 * (1.0 - fade)) * zoom,
        heart_colour((160.0 * fade) as u8),
    );
}
fn draw_birth_flash_marker(
    painter: &egui::Painter,
    burst: &BirthFlash,
    center: Pos2,
    zoom: f32,
) {
    let p = burst.progress();
    let fade = (1.0 - p).clamp(0.0, 1.0);
    if fade <= 0.01 {
        return;
    }
    let nest = ground_ellipse_points(
        center,
        (zoom * 0.26).max(2.0),
        (zoom * 0.10).max(1.0),
    );
    painter.add(egui::Shape::convex_polygon(
        nest,
        Color32::from_rgba_unmultiplied(154, 118, 64, (185.0 * fade) as u8),
        Stroke::NONE,
    ));
    painter.circle_filled(
        Pos2::new(center.x, center.y - zoom * 0.05),
        (zoom * 0.10).max(1.1),
        Color32::from_rgba_unmultiplied(242, 204, 176, (225.0 * fade) as u8),
    );
}
pub fn draw_courtship(
    painter: &egui::Painter,
    courtship: &CourtshipSystem,
    planet: &Planet,
    drawn_people: &[u64],
    drawn_animals: &[u64],
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
) {
    let lod = CourtshipLod::from_zoom(zoom);
    if lod == CourtshipLod::Hidden {
        return;
    }

    let pair_cap = match lod {
        CourtshipLod::Full => COURTSHIP_FULL_PAIR_CAP,
        CourtshipLod::Marker => COURTSHIP_MARKER_PAIR_CAP,
        CourtshipLod::Hidden => return,
    };
    let stride = subsample_stride(courtship.len(), pair_cap);
    if stride != usize::MAX {
        for (idx, pair) in courtship.active().iter().enumerate() {
            if idx % stride != 0 {
                continue;
            }
            // Both members must have been painted this frame. A pair whose
            // partner is indoors, dormant, culled by the LOD budget or just
            // outside the viewport has no visible second person, so a ring or
            // hearts there would read as mating with a ghost.
            let both_visible = if pair.kind.is_human() {
                drawn_people.contains(&pair.a_id) && drawn_people.contains(&pair.b_id)
            } else {
                drawn_animals.contains(&pair.a_id) && drawn_animals.contains(&pair.b_id)
            };
            if !both_visible {
                continue;
            }
            let a = ground_point(map_rect, Pos2::new(pair.ax, pair.ay), zoom);
            let b = ground_point(map_rect, Pos2::new(pair.bx, pair.by), zoom);
            if !view_rect.expand(48.0).contains(a) || !view_rect.expand(48.0).contains(b) {
                continue;
            }
            if (a - b).length() / zoom.max(0.001) > 8.0 {
                continue;
            }
            let center = ground_point(map_rect, Pos2::new(pair.x, pair.y), zoom);
            if !view_rect.expand(64.0).contains(center) {
                continue;
            }
            if lod == CourtshipLod::Full {
                draw_courtship_pair(painter, pair, center, zoom, anim_time);
            } else {
                draw_courtship_marker(painter, center, pair.kind, pair.seed, anim_time, zoom);
            }
        }
    }

    let burst_cap = courtship_burst_cap(zoom);
    let bursts = courtship.active_bursts();
    let burst_stride = subsample_stride(bursts.len(), burst_cap);
    if burst_stride == usize::MAX {
        return;
    }
    for (idx, burst) in bursts.iter().enumerate() {
        if idx % burst_stride != 0 {
            continue;
        }
        let center = ground_point(map_rect, Pos2::new(burst.x, burst.y), zoom);
        if !view_rect.expand(64.0).contains(center) {
            continue;
        }
        // Births inside a home/building are hidden by the cutaway rules; a
        // flash painted on the roof or on empty ground looked like a ghost
        // birth. The family is still visible when the cutaway is open.
        if planet.building_id[planet.idx_at(burst.x, burst.y)] != 0 {
            continue;
        }
        if lod == CourtshipLod::Full {
            draw_birth_flash_full(painter, burst, center, zoom, anim_time);
        } else {
            draw_birth_flash_marker(painter, burst, center, zoom);
        }
    }
}
/// Compact, transparent emote badge. Replaces the baked 10x10 sprite whose
/// solid white speech-bubble plate turned crowds into a wall of white blocks.
/// Glyphs are vector strokes, so there is no halo and the badge can shrink to a
/// few pixels without blurring the face underneath.
fn draw_emote_badge(painter: &egui::Painter, center: Pos2, emote: ReactionEmote, radius: f32) {
    let fg = match emote {
        ReactionEmote::Alert => Color32::from_rgb(240, 76, 82),
        ReactionEmote::Discovery => Color32::from_rgb(255, 208, 72),
        ReactionEmote::Love => Color32::from_rgb(248, 98, 152),
        ReactionEmote::Build => Color32::from_rgb(150, 180, 215),
        ReactionEmote::Sick => Color32::from_rgb(218, 90, 205),
        ReactionEmote::Harvest => Color32::from_rgb(108, 208, 112),
        ReactionEmote::Trade => Color32::from_rgb(246, 200, 64),
        ReactionEmote::Study => Color32::from_rgb(110, 174, 244),
        ReactionEmote::None => return,
    };
    // Near-transparent disc: readable on grass/snow/stone without a white plate.
    painter.circle_filled(center, radius, Color32::from_rgba_unmultiplied(16, 18, 24, 165));
    painter.circle_stroke(
        center,
        radius,
        Stroke::new((radius * 0.22).max(0.8), fg),
    );
    let r = radius * 0.52;
    let stroke = Stroke::new((radius * 0.22).max(0.8), fg);
    match emote {
        ReactionEmote::Alert => {
            painter.line_segment(
                [center + Vec2::new(0.0, -r * 0.85), center + Vec2::new(0.0, r * 0.15)],
                stroke,
            );
            painter.circle_filled(center + Vec2::new(0.0, r * 0.72), (radius * 0.12).max(0.6), fg);
        }
        ReactionEmote::Discovery => {
            painter.circle_stroke(center, r * 0.72, stroke);
            painter.circle_filled(center, (radius * 0.13).max(0.6), fg);
        }
        ReactionEmote::Love => {
            let lobe = (radius * 0.26).max(0.7);
            painter.circle_filled(center + Vec2::new(-lobe, -lobe * 0.4), lobe, fg);
            painter.circle_filled(center + Vec2::new(lobe, -lobe * 0.4), lobe, fg);
            painter.add(egui::Shape::convex_polygon(
                vec![
                    center + Vec2::new(-lobe * 1.85, 0.0),
                    center + Vec2::new(lobe * 1.85, 0.0),
                    center + Vec2::new(0.0, r * 1.15),
                ],
                fg,
                Stroke::new(0.0, Color32::TRANSPARENT),
            ));
        }
        ReactionEmote::Build => {
            painter.line_segment(
                [center + Vec2::new(-r * 0.85, -r * 0.55), center + Vec2::new(r * 0.75, -r * 0.55)],
                stroke,
            );
            painter.line_segment(
                [center + Vec2::new(-r * 0.15, -r * 0.55), center + Vec2::new(-r * 0.15, r * 0.9)],
                stroke,
            );
        }
        ReactionEmote::Sick => {
            painter.line_segment(
                [center + Vec2::new(-r * 0.75, 0.0), center + Vec2::new(r * 0.75, 0.0)],
                stroke,
            );
            painter.line_segment(
                [center + Vec2::new(0.0, -r * 0.75), center + Vec2::new(0.0, r * 0.75)],
                stroke,
            );
        }
        ReactionEmote::Harvest => {
            painter.add(egui::Shape::convex_polygon(
                vec![
                    center + Vec2::new(0.0, -r),
                    center + Vec2::new(r * 0.72, 0.0),
                    center + Vec2::new(0.0, r),
                    center + Vec2::new(-r * 0.72, 0.0),
                ],
                fg,
                Stroke::new(0.0, Color32::TRANSPARENT),
            ));
        }
        ReactionEmote::Trade => {
            painter.circle_stroke(center, r * 0.8, stroke);
            painter.circle_filled(center, (radius * 0.15).max(0.6), fg);
        }
        ReactionEmote::Study => {
            let w = (r * 0.62).max(0.8);
            let h = (r * 0.9).max(1.0);
            painter.rect_filled(
                Rect::from_center_size(center + Vec2::new(-w * 0.58, 0.0), Vec2::new(w, h)),
                0.0,
                fg,
            );
            painter.rect_filled(
                Rect::from_center_size(center + Vec2::new(w * 0.58, 0.0), Vec2::new(w, h)),
                0.0,
                fg,
            );
        }
        ReactionEmote::None => {}
    }
}


/// Five forward rays for the selected citizen, sampled from the real world.
/// This is a visualisation of what the being can actually sense, not a
/// decorative cone: each ray stops at the first food, water, fire or building
/// tile it meets. Green = food, blue = water, red = fire, amber = structure,
/// faint grey = nothing in range.
fn draw_selected_vision(
    painter: &egui::Painter,
    beings: &BeingsWorld,
    planet: &Planet,
    i: usize,
    body: Rect,
    zoom: f32,
    view_rect: Rect,
) {
    if zoom < 5.0 {
        return;
    }
    let origin = Pos2::new(body.center().x, body.top() + body.height() * 0.34);
    let base = beings.angle[i];
    // The sense range can be 14 tiles, which at close zoom produced 400 px
    // "laser" lines across the field. Clamp the *visualisation* to a short
    // local glance; the simulation still senses the full range.
    let max_tiles = beings.genome[i].sensor_range.clamp(3.0, 6.0);
    let step = 0.35_f32;
    let steps = (max_tiles / step).ceil() as usize;
    let clipped = painter.with_clip_rect(view_rect);
    for ray in 0..3 {
        let angle = base + (ray as f32 - 2.0) * 0.26;
        let dx = angle.cos();
        let dy = angle.sin();
        let mut hit: Option<(f32, Color32)> = None;
        for s in 1..=steps {
            let d = s as f32 * step;
            let tx = beings.x[i] + dx * d;
            let ty = beings.y[i] + dy * d;
            let idx = planet.idx_at(tx, ty);
            if planet.fire[idx] > 0.04 {
                hit = Some((d, Color32::from_rgb(255, 105, 88)));
                break;
            }
            if planet.biome[idx].is_water() || planet.standing_water[idx] > 0.08 {
                hit = Some((d, Color32::from_rgb(92, 166, 255)));
                break;
            }
            if planet.building_id[idx] != 0 {
                hit = Some((d, Color32::from_rgb(232, 190, 96)));
                break;
            }
            if planet.biomass[idx] > 0.08 {
                hit = Some((d, Color32::from_rgb(108, 228, 140)));
                break;
            }
        }
        // Empty rays used to draw a faint 14-tile line across the map, which
        // read as a stray laser. Only show a ray when it actually hits
        // something the citizen can sense.
        let Some((dist, color)) = hit else {
            continue;
        };
        let end = Pos2::new(origin.x + dx * dist * zoom, origin.y + dy * dist * zoom);
        clipped.line_segment(
            [origin, end],
            Stroke::new(
                1.0,
                Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 95),
            ),
        );
        clipped.circle_filled(
            end,
            (zoom * 0.05).clamp(1.2, 2.6),
            Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 150),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn draw_humanoids(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    civ: &CivilizationSystem,
    beings: &BeingsWorld,
    planet: &Planet,
    season: Season,
    selected_being_id: Option<u64>,
    show_signals_and_vision: bool,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    outfits: &mut OutfitStabilizer,
    poses: &mut PoseStabilizer,
    anim_time: f32,
    day: f64,
    courtship: &CourtshipSystem,
    pregnancies: &PregnancyRegistry,
    drawn: &mut Vec<u64>,
) {
    let lod = AgentLod::from_zoom(zoom);
    let sprite_mode = lod == AgentLod::Sprites;
    // Above this zoom the three/four-layer humanoid is legible and worth the
    // extra quads. Below it the legacy single composite keeps draw calls flat.
    let layered_mode = zoom >= LAYERED_HUMANOID_MIN_ZOOM;
    let show_words = show_signals_and_vision && zoom >= WORD_LABEL_MIN_ZOOM;
    // Citizen size in world tiles (0.95 x 1.32): scales linearly with zoom and
    // matches main's world-space citizen scale.
    let sz = sprite_px(sprite_tiles::CITIZEN, zoom);
    let mut word_labels_drawn = 0usize;
    let mut speaking_rings_drawn = 0usize;

    if lod == AgentLod::Aggregate {
        // Far zoom: a settlement reads as one soft cluster of dots sized by
        // population, never as hundreds of individual black blobs.
        for t in &civ.tribes {
            let pos = Pos2::new(
                map_rect.left() + t.center_x * zoom,
                map_rect.top() + t.center_y * zoom,
            );
            if !view_rect.expand(32.0).contains(pos) {
                continue;
            }
            let col = Color32::from_rgb(t.color[0], t.color[1], t.color[2]);
            let pop = t.member_count.max(1) as f32;
            let r = (pop.sqrt() * 0.62).clamp(1.1, 3.2) + (zoom * 0.55).clamp(0.6, 2.2);
            painter.circle_filled(pos, r * 2.7, Color32::from_rgba_unmultiplied(
                t.color[0], t.color[1], t.color[2], 26,
            ));
            // A few satellite dots hint at the built-up cluster without
            // enumerating every citizen.
            let n = t.buildings.len().min(6);
            for k in 0..n {
                let a = (k as f32 * 2.399_963) + t.id as f32;
                let rad = r * (1.35 + ((k * 37) % 11) as f32 * 0.09);
                let p = pos + Vec2::new(a.cos(), a.sin()) * rad;
                let dot = (r * 0.34).clamp(0.8, 1.6);
                painter.circle_filled(p, dot, Color32::from_rgba_unmultiplied(
                    t.color[0], t.color[1], t.color[2], 190,
                ));
            }
            painter.circle_filled(pos, r, col);
            painter.circle_stroke(
                pos,
                r * 1.25,
                Stroke::new(0.9, Color32::from_rgba_unmultiplied(255, 255, 255, 110)),
            );
        }
        // The selected citizen is always findable, even at planet zoom.
        if let Some(id) = selected_being_id {
            for i in 0..beings.len() {
                if beings.ids[i] != id {
                    continue;
                }
                let pos = Pos2::new(
                    map_rect.left() + beings.x[i] * zoom,
                    map_rect.top() + beings.y[i] * zoom,
                );
                painter.circle_filled(pos, 3.2, Color32::from_rgb(255, 232, 140));
                painter.circle_stroke(pos, 5.5, Stroke::new(1.6, Color32::WHITE));
                break;
            }
        }
        return;
    }

    let cap = agent_draw_cap(zoom, false).max(1);
    // Count only agents actually on screen. Using the TOTAL population made
    // the stride huge (2200 citizens vs a 320 cap => every 7th), so most
    // visible citizens were silently dropped. The old selection was also by
    // depth-order position, which changes every frame and made citizens pop
    // in and out. We now derive the stride from the visible set and select
    // with a stable per-id hash, so the same citizens stay drawn.
    // Reused across frames: a 2,200-citizen world would otherwise allocate and
    // grow this list 60 times a second.
    let mut order = AGENT_SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut()));
    order.clear();
    let mut visible_count = 0usize;
    for i in 0..beings.len() {
        if beings.inside_building_id(i).is_some() || beings.inside_home[i] {
            continue;
        }
        if civ.espionage.agent_for_being(beings.ids[i]).is_some() {
            continue;
        }
        let pos = Pos2::new(
            map_rect.left() + beings.x[i] * zoom,
            map_rect.top() + beings.y[i] * zoom,
        );
        if !point_in_view(pos, view_rect, 25.0) {
            continue;
        }
        order.push(i);
        visible_count += 1;
    }
    let stride = ((visible_count + cap - 1) / cap).max(1);

    // Deterministic depth order: agents use the shared world key on their feet,
    // the same one that orders walls, trees and buildings. Only the visible
    // citizens are sorted, so the pass stays bounded by the viewport.
    order.sort_by_key(|&i| actor_depth_key(planet, beings.x[i], beings.y[i], beings.ids[i]));

    // Structures in front of an agent must cover it, but buildings were drawn
    // by the previous pass and re-drawing them per citizen would be far too
    // expensive. A citizen whose feet fall inside the silhouette of a nearer
    // building is fully hidden by it (buildings are taller than citizens), so
    // the index lets us skip exactly those citizens.
    let occluders = BuildingOccluders::collect(civ, planet, map_rect, view_rect, zoom);

    // Pick the few emotes that are allowed to draw before walking the depth
    // order, so the selection is global (recency/importance) rather than "first
    // 24 citizens in y-order". The selected citizen always wins a slot.
    let mut emote_indices: Vec<usize> = Vec::new();
    if zoom >= EMOTE_MIN_ZOOM {
        let mut candidates: Vec<(f32, u64, usize)> = Vec::with_capacity(visible_count.min(128));
        for &i in &order {
            if beings.emote[i] == ReactionEmote::None || beings.emote_timer[i] <= 0.0 {
                continue;
            }
            let is_selected = selected_being_id == Some(beings.ids[i]);
            if !is_selected && stride > 1 && beings.ids[i] % stride as u64 != 0 {
                continue;
            }
            candidates.push((
                emote_priority(beings.emote[i], beings.emote_timer[i], is_selected),
                beings.ids[i],
                i,
            ));
        }
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        candidates.truncate(emote_budget(candidates.len()));
        emote_indices = candidates.into_iter().map(|(_, _, i)| i).collect();
    }

    // In dense crowds the optional outfit layers are not readable but still
    // cost a texture draw each. Keep the silhouette/head identity and drop the
    // decorations; sparse crowds keep the full seven-layer look. Mid zoom also
    // drops the decorations: at 8-12 px per citizen a tool or headwear is one
    // ambiguous texel.
    let layer_budget = if visible_count > 240 {
        2
    } else if visible_count > 120 {
        4
    } else {
        7
    };
    let layer_budget = layer_budget.min(if zoom < 12.0 { 4 } else { 7 });
    let mut label_rects: Vec<Rect> = Vec::with_capacity(MAX_WORD_LABELS + MAX_EMOTES);
    let mut face_rects: Vec<Rect> = Vec::with_capacity(visible_count.min(cap + 32));
    let word_focus = view_rect.center();

    // One pose per courting participant for this frame. The old loop called
    // `is_courting` and `pose_for` for every citizen, each scanning all pairs;
    // the lookup turns that O(citizens * pairs) work into O(pairs).
    let mut courtship_poses: HashMap<u64, CourtshipPose> =
        HashMap::with_capacity(courtship.len().saturating_mul(2));
    for pair in courtship.active() {
        if !pair.kind.is_human() {
            continue;
        }
        // Only pose a couple whose *both* sprites are on screen and close
        // together. A partner hidden indoors or outside the viewport must not
        // leave the visible one leaning into empty ground.
        let a = Pos2::new(map_rect.left() + pair.ax * zoom, map_rect.top() + pair.ay * zoom);
        let b = Pos2::new(map_rect.left() + pair.bx * zoom, map_rect.top() + pair.by * zoom);
        if !point_in_view(a, view_rect, 40.0) || !point_in_view(b, view_rect, 40.0) {
            continue;
        }
        let sep_tiles = (a - b).length() / zoom.max(0.001);
        if sep_tiles > 8.0 {
            continue;
        }
        if let Some(pose) = courtship.pose_for_pair(pair, pair.a_id) {
            courtship_poses.insert(pair.a_id, pose);
        }
        if pair.b_id != pair.a_id {
            if let Some(pose) = courtship.pose_for_pair(pair, pair.b_id) {
                courtship_poses.insert(pair.b_id, pose);
            }
        }
    }

    for &i in order.iter() {
        // Citizens who have entered a building are drawn inside its cutaway
        // interior by `draw_villages_and_buildings`.
        if beings.inside_building_id(i).is_some() || beings.inside_home[i] {
            continue;
        }
        // A citizen on a covert itinerary is drawn at the target settlement
        // by draw_infiltration_agents, not twice at home.
        if civ.espionage.agent_for_being(beings.ids[i]).is_some() {
            continue;
        }
        let sx = map_rect.left() + beings.x[i] * zoom;
        let sy = map_rect.top() + beings.y[i] * zoom;
        if !point_in_view(Pos2::new(sx, sy), view_rect, 25.0) {
            continue;
        }
        // Stable subsampling: selection depends only on the citizen's id, not
        // on the frame's depth order, so nobody pops in and out as the camera
        // or the crowd moves. The selected citizen always bypasses the budget.
        let is_selected = selected_being_id == Some(beings.ids[i]);
        // A citizen in a recorded courtship is never subsampled or hidden by a
        // building: the couple is a focal point of the world and `draw_courtship`
        // draws its ring/hearts around these same live sprites.
        let in_courtship = courtship_poses.contains_key(&beings.ids[i]);
        let courting = !is_selected && in_courtship;
        if !is_selected && !courting && stride > 1 && beings.ids[i] % stride as u64 != 0 {
            continue;
        }
        // The couple steps toward each other and faces the partner. The offset
        // is visual only; the simulation position, pathfinding and save file
        // are untouched.
        let pose = courtship_poses.get(&beings.ids[i]).copied();
        let (sx, sy) = if let Some(p) = pose {
            (sx + p.toward_x * zoom, sy + p.toward_y * zoom)
        } else {
            (sx, sy)
        };
        let pos = Pos2::new(sx, sy);
        let key = actor_depth_key(planet, beings.x[i], beings.y[i], beings.ids[i]);
        // Hidden behind a nearer building: the selected citizen always stays
        // visible so the inspector target can never be lost.
        if !is_selected && !courting && occluders.hides(pos, key, map_rect, zoom) {
            continue;
        }
        // Record the ids that really got painted this frame. Courtship markers
        // use this list so a ring can never outlive a partner hidden by the
        // LOD subsample, a building or the viewport edge.
        drawn.push(beings.ids[i]);
        // Feet/base on the citizen's ground point; all overlays use the body
        // rect so heads and labels follow the sprite at every zoom.
        let body = ground_anchored_rect(pos, sprite_tiles::CITIZEN, 0.0, zoom);
        contact_shadow(painter, pos, sprite_tiles::CITIZEN, zoom, 55);

        // A one-pixel clade accent at the feet. It is derived from the same
        // heritable hue as the inspector, so lineages read as colour families
        // without changing the body sprite or its outfit.
        if zoom >= 14.0 {
            let clade = crate::ui::theme::lineage_color(beings.genome[i].hue);
            let half = (body.width() * 0.30).max(2.5);
            let y = body.bottom() - (zoom * 0.025).clamp(0.8, 1.8);
            painter.line_segment(
                [
                    Pos2::new(body.center().x - half, y),
                    Pos2::new(body.center().x + half, y),
                ],
                Stroke::new(
                    (zoom * 0.035).clamp(1.0, 2.0),
                    Color32::from_rgba_unmultiplied(clade.r(), clade.g(), clade.b(), 180),
                ),
            );
        }

        // Real sensor rays (not a decorative cone) for the selected citizen.
        if is_selected && show_signals_and_vision {
            draw_selected_vision(painter, beings, planet, i, body, zoom, view_rect);
        }

        let is_sick = beings.infection_strain[i].is_some();

        if show_signals_and_vision
            && zoom >= 7.0
            && beings.speaking[i]
            && (selected_being_id == Some(beings.ids[i])
                || (zoom >= 18.0 && speaking_rings_drawn < MAX_EMOTES))
        {
            let c_col = context_color(beings.spoken_ctx[i]);
            painter.circle_stroke(
                body.center(),
                sz.x * 0.62,
                Stroke::new(
                    1.0,
                    Color32::from_rgba_unmultiplied(c_col.r(), c_col.g(), c_col.b(), 52),
                ),
            );
            speaking_rings_drawn += 1;

            // Spoken words: close-up only, near the camera focus, capped, and
            // rejected when they would collide with another label/face. No
            // background plate any more; a dark offset shadow keeps the text
            // legible over grass, snow and roofs without a white block.
            if show_words && word_labels_drawn < MAX_WORD_LABELS {
                let near_focus = selected_being_id == Some(beings.ids[i])
                    || (body.center() - word_focus).length() <= WORD_LABEL_FOCUS_PX;
                if near_focus {
                    if let Some(sound) = beings.last_sound[i] {
                        let w_txt = sound.text();
                        let bubble_w = (w_txt.chars().count() as f32 * 5.4 + 4.0).max(14.0);
                        let bubble = Rect::from_center_size(
                            Pos2::new(body.center().x, body.top() - 6.0),
                            Vec2::new(bubble_w, 11.0),
                        );
                        let clear = label_rect_is_clear(&label_rects, bubble)
                            && !face_rects.iter().any(|r| r.expand(1.0).intersects(bubble));
                        if clear && view_rect.expand(2.0).contains(bubble.center()) {
                            let clipped = painter.with_clip_rect(view_rect);
                            clipped.text(
                                bubble.center() + Vec2::new(0.8, 0.8),
                                egui::Align2::CENTER_CENTER,
                                &w_txt,
                                egui::FontId::proportional(9.0),
                                Color32::from_rgba_unmultiplied(10, 12, 16, 200),
                            );
                            clipped.text(
                                bubble.center(),
                                egui::Align2::CENTER_CENTER,
                                &w_txt,
                                egui::FontId::proportional(9.0),
                                c_col,
                            );
                            label_rects.push(bubble);
                            word_labels_drawn += 1;
                        }
                    }
                }
            }
        }

        if is_sick {
            painter.circle_stroke(
                body.center(),
                sz.x * 0.52,
                Stroke::new(1.5, Color32::from_rgb(255, 65, 175)),
            );
        }

        if !sprite_mode {
            // LOD dot marker: half a citizen wide, tile-proportional, with
            // only a 1 px raster guard (no fixed 2-4 px size clamp).
            let r = (zoom * 0.45).max(MIN_MARKER_PX);
            painter.circle_filled(body.center(), r, Color32::from_rgb(255, 210, 85));
        } else {
            let view = citizen_view(&CitizenAnimInput {
                walk_phase: beings.walk_phase[i],
                working: beings.working[i],
                studying: beings.studying_at_school[i],
                carried_mats: beings.carried_mats[i],
                role: beings.role[i],
                age_days: beings.age_days[i],
                health: beings.health[i],
                emote: beings.emote[i],
                courting: pose.is_some(),
                court_phase: pose.map(|p| p.phase).unwrap_or(0.0),
                court_face: pose.map(|p| p.face).unwrap_or(1.0),
                pregnancy: pregnancies.progress_of(beings.ids[i], day),
                angle: beings.angle[i],
                anim_time,
                seed: beings.ids[i],
            });
            // Pose changes snap instead of cross-fading: the translucent
            // "previous pose" copy looked like a ghost citizen standing behind
            // the real one, especially during courtship, and it doubled every
            // body layer at deep zoom.
            let (view, _ghost) = poses.resolve(beings.ids[i], view, anim_time);
            let frame = view.frame as usize;
            debug_assert!(frame < HUMAN_WALK_FRAMES);
            let flip_x = view.facing.flip_x();
            // Legacy composites are single-frame textures, so a full-texture
            // flip is correct for them. Packed layers are sub-rects: each one
            // must flip *inside its own cell* instead of sampling the atlas.
            let legacy_uv = if flip_x { UV_FLIP_X } else { UV_NORMAL };
            let rect = body;
            if layered_mode {
                // The raw environment sample is stabilised per citizen
                // (disaster hysteresis + change cooldown) before anything is
                // drawn, so continuous fire/water/temperature values hovering
                // on a classifier threshold cannot repaint the citizen every
                // frame.
                let raw =
                    OutfitEnvironment::sample_planet(planet, beings.x[i], beings.y[i], season);
                let env = outfits.resolve(beings.ids[i], day, raw);
                // Keep the citizen's feet planted while the age stage changes
                // the rig's proportions; only the height above the ground
                // changes, never the anchor.
                let outfit = env.select(beings.ids[i], beings.age_days[i]);
                let draw_tiles = Vec2::new(
                    sprite_tiles::CITIZEN.x * outfit.width_scale,
                    sprite_tiles::CITIZEN.y * outfit.height_scale,
                );
                let rect = ground_anchored_rect(pos, draw_tiles, 0.0, zoom);
                // One shared function builds the whole stack (body, age,
                // garment, head, headwear, tool, disaster). The inspector
                // portrait calls the same function with the same inputs, so
                // the two views cannot diverge.
                let draw_stack = |stack: PoseView, alpha: f32| {
                    let layers = being_layers(atlas, beings, i, stack, env);
                    for layer in &layers {
                        if !layer.kind.visible_at_budget(layer_budget) {
                            continue;
                        }
                        let tint = if alpha < 1.0 {
                            layer.tint.gamma_multiply(alpha)
                        } else {
                            layer.tint
                        };
                        painter.image(
                            layer.texture.id(),
                            layer_rect(rect, layer.offset),
                            oriented_sheet_uv(layer.uv, stack.facing.flip_x()),
                            tint,
                        );
                    }
                };
                draw_stack(view, 1.0);
            } else {
                let tex = atlas.humanoid_tex(beings.era[i], beings.culture[i], frame);
                painter.image(
                    tex.id(),
                    rect,
                    legacy_uv,
                    Color32::from_rgba_unmultiplied(255, 255, 255, 255),
                );
            }
            crate::ui::pixel_fx::draw_citizen_motion(
                painter,
                Pos2::new(body.center().x, body.bottom()),
                zoom,
                view.pose,
                view.frame,
                beings.culture[i],
                anim_time,
                beings.ids[i],
            );

            // Rare reaction emotes. Only the pre-selected 24 (plus the
            // selected citizen) get a badge, it is a compact transparent disc
            // rather than the old white speech-bubble sprite, and it refuses
            // to cover another citizen's face or another label.
            if zoom >= EMOTE_MIN_ZOOM && emote_indices.contains(&i) {
                let is_selected = selected_being_id == Some(beings.ids[i]);
                let radius = (zoom * 0.13).clamp(3.0, 7.0) * if is_selected { 1.25 } else { 1.0 };
                let e_pos = Pos2::new(body.center().x, body.top() - radius - 1.0);
                let badge = Rect::from_center_size(e_pos, Vec2::splat(radius * 2.0));
                let over_face = face_rects.iter().any(|r| r.expand(1.0).intersects(badge));
                if !over_face
                    && label_rect_is_clear(&label_rects, badge)
                    && view_rect.expand(4.0).contains(e_pos)
                {
                    draw_emote_badge(painter, e_pos, beings.emote[i], radius);
                    label_rects.push(badge);
                }
            }
        }

        // Visible gestation. The bump grows with the real registry progress,
        // and the hands rest on it in the last third. This is the missing
        // middle of the reproduction sequence: conception -> pregnancy ->
        // birth, instead of a heart burst and a stranger appearing later.
        if let Some(pregnancy) = pregnancies.pregnancy_of(beings.ids[i]) {
            let t = pregnancy.progress(day);
            if t > 0.10 {
                let face = if beings.angle[i].cos() < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                let bump = Pos2::new(
                    body.center().x + face * body.width() * 0.16,
                    body.top() + body.height() * 0.62,
                );
                let rx = body.width() * (0.13 + 0.10 * t);
                let ry = body.height() * (0.10 + 0.05 * t);
                let pts = ground_ellipse_points(bump, rx, ry);
                painter.add(egui::Shape::convex_polygon(
                    pts,
                    Color32::from_rgba_unmultiplied(232, 188, 158, 190),
                    Stroke::NONE,
                ));
                draw_soft_glow(
                    painter,
                    bump,
                    rx * 1.7,
                    Color32::from_rgba_unmultiplied(255, 196, 150, (28.0 + 28.0 * t) as u8),
                );
                if t > 0.58 {
                    let hand = Color32::from_rgba_unmultiplied(242, 204, 176, 230);
                    for side in [-1.0f32, 1.0] {
                        painter.circle_filled(
                            Pos2::new(bump.x + side * rx * 0.72, bump.y + ry * 0.30),
                            (zoom * 0.035).clamp(0.6, 1.8),
                            hand,
                        );
                    }
                }
            }
        }

        // Depth repair: a terrain wall or tree in front of this citizen was
        // drawn by an earlier pass; re-paint it over the sprite. The selected
        // citizen is the one exception: its inspector target must never be
        // buried under a roof or canopy, so the front layer is skipped for it.
        if !is_selected {
            repaint_world_in_front(painter, atlas, planet, map_rect, zoom, key, body, true);
        }

        // Remember the head area of everybody already drawn (including the
        // front-most). Later emotes cannot be placed on top of these faces.
        face_rects.push(Rect::from_min_max(
            Pos2::new(body.left() + body.width() * 0.18, body.top()),
            Pos2::new(
                body.right() - body.width() * 0.18,
                body.top() + body.height() * 0.42,
            ),
        ));

        if selected_being_id == Some(beings.ids[i]) {
            // A flat ground ring plus a dark halo. Shape and value carry the
            // selection, so it survives snow, sand and pale roofs without
            // relying on the white colour alone.
            let rx = (sz.x * 0.68).max(4.0);
            let ry = (sz.x * 0.30).max(2.0);
            let halo = ground_ellipse_points(pos, rx + 2.0, ry + 1.4);
            painter.add(egui::Shape::closed_line(
                halo,
                Stroke::new(3.2, Color32::from_rgba_unmultiplied(8, 12, 18, 190)),
            ));
            let ring = ground_ellipse_points(pos, rx, ry);
            painter.add(egui::Shape::convex_polygon(
                ring.clone(),
                Color32::from_rgba_unmultiplied(255, 224, 136, 24),
                Stroke::NONE,
            ));
            painter.add(egui::Shape::closed_line(
                ring,
                Stroke::new(2.0, Color32::WHITE),
            ));
            // The selected citizen's full sensor radius used to be drawn as a
            // multi-tile circle around the sprite, which looked like an aura
            // or a duelling ring. The rays below already show what it senses.
        }
    }
    AGENT_SCRATCH.with(|s| *s.borrow_mut() = order);
}

pub fn draw_offworld_surface(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    space: &SpaceProgram,
    body_idx: usize,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
) {
    let buildings: Vec<_> = space.buildings_on_body(body_idx).collect();
    let colonists: Vec<_> = space.colonists_on_body(body_idx).collect();

    let b_sz = Vec2::splat((zoom * 3.0).clamp(14.0, 40.0));
    let icons = SpaceIconAtlas::get(painter.ctx());
    for b in buildings {
        let pos = Pos2::new(map_rect.left() + b.x * zoom, map_rect.top() + b.y * zoom);
        if !view_rect.expand(45.0).contains(pos) {
            continue;
        }
        let b_col = Color32::from_rgb(b.color[0], b.color[1], b.color[2]);
        let rect = Rect::from_center_size(pos, b_sz);
        icons.paint(
            painter,
            rect,
            SpaceIcon::for_offworld_building(b.kind),
            Color32::WHITE,
        );
        match b.kind {
            OffworldBldKind::Biodome => {
                painter.circle_stroke(pos, b_sz.x * 0.58, Stroke::new(1.3, b_col));
            }
            OffworldBldKind::TerraTower => {
                painter.circle_filled(
                    pos,
                    b_sz.x * 0.75,
                    Color32::from_rgba_unmultiplied(80, 235, 130, 35),
                );
            }
            _ => {}
        }
    }

    let c_sz = sprite_px(sprite_tiles::COLONIST, zoom);
    for c in colonists {
        let pos = Pos2::new(map_rect.left() + c.x * zoom, map_rect.top() + c.y * zoom);
        if !view_rect.expand(25.0).contains(pos) {
            continue;
        }
        let moving = c.vx.abs() > 0.04;
        let frame = if moving {
            if c.walk_phase.sin() >= 0.0 { 0 } else { 1 }
        } else {
            0
        };
        let tex = atlas.astronaut_tex(frame);
        let uv = if c.vx < 0.0 { UV_FLIP_X } else { UV_NORMAL };
        let badge_col = Color32::from_rgb(c.color[0], c.color[1], c.color[2]);
        let rect = ground_anchored_rect(pos, sprite_tiles::COLONIST, 0.0, zoom);
        contact_shadow(painter, pos, sprite_tiles::COLONIST, zoom, 40);
        painter.circle_stroke(rect.center(), c_sz.x * 0.56, Stroke::new(1.3, badge_col));
        painter.image(tex.id(), rect, uv, Color32::WHITE);
    }
}

pub fn draw_caravans(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    civ: &CivilizationSystem,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
) {
    // Props share the world depth key too; ordering by contact point keeps carts
    // back-to-front instead of relying on the simulation's vector order.
    let mut order: Vec<usize> = (0..civ.caravans.len()).collect();
    order.sort_by_key(|&i| {
        let c = &civ.caravans[i];
        crate::sim::terrain_25d::world_key(WorldKind::Prop, c.y, 0.0, i as u64)
    });
    for ci in order {
        let c = &civ.caravans[ci];
        let sx = map_rect.left() + c.x * zoom;
        let sy = map_rect.top() + c.y * zoom;
        if sx < view_rect.left() - 30.0
            || sx > view_rect.right() + 30.0
            || sy < view_rect.top() - 30.0
            || sy > view_rect.bottom() + 30.0
        {
            continue;
        }
        let pos = Pos2::new(sx, sy);
        let moving = c.vx.abs() > 0.04;
        let frame = if moving {
            if c.walk_phase.sin() >= 0.0 { 0 } else { 1 }
        } else {
            0
        };
        let uv = if c.vx < 0.0 { UV_FLIP_X } else { UV_NORMAL };
        // Wheels/hooves sit on the road point; the label floats above the
        // hauler. The sprite depends on the transport stage the tribe has
        // actually invented (porters/travois/pack animal/cart/truck).
        let tex_id = match SpriteAtlas::hauler_index(c.mode) {
            Some(row) => atlas.haulers[row][frame].id(),
            None => atlas.caravan[frame].id(),
        };
        let rect = ground_anchored_rect(pos, sprite_tiles::CARAVAN, 0.0, zoom);
        contact_shadow(painter, pos, sprite_tiles::CARAVAN, zoom, 48);
        painter.image(tex_id, rect, uv, Color32::WHITE);
        if zoom >= 4.0 {
            painter.text(
                Pos2::new(rect.center().x, rect.top() - 2.0),
                egui::Align2::CENTER_BOTTOM,
                format!("{} {}->{}", c.mode.caravan_label(), c.cargo.name(), c.to_name),
                egui::FontId::proportional(9.5),
                Color32::from_rgb(255, 224, 130),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Wildfire rendering
// ---------------------------------------------------------------------------
//
// Burning tiles are simulated as a scalar `planet.fire[idx]` with a fuel
// budget in `planet.biomass[idx]`. Everything below is a *presentation* layer
// over that authoritative state: the flame shapes, embers, smoke and scorch
// marks are derived per tile from (intensity, fuel, tile hash, wind, time), so
// the pass is deterministic, replay-safe and free of simulation state.
//
// Draw model, from the ground up:
//
// 1. scorch/char tile tint + ash specks (also lingers after the fire dies,
//    driven by a short-lived burn memory kept in egui temp storage),
// 2. warm ground light + additive-ish glow halo (layered radial gradients in a
//    single mesh, alpha weighted by the night factor),
// 3. 2-4 tapered flame tongues per tile, base dark red -> orange -> yellow
//    tip, with per-tongue sway from `anim_time`, tile hash and wind,
// 4. rising embers that drift with the wind and fade,
// 5. translucent smoke columns for large fires, darker at the base,
// 6. a whisper of heat shimmer above the tips at close zoom.
//
// Performance: at most `FIRE_TILE_CAP` visible burning tiles are considered,
// with independent caps for embers and smoke. All glow/flame/ember geometry is
// accumulated into two `egui::Mesh`es (one glow layer, one emissive layer) so
// the pass costs two draw shapes regardless of tile count. Below
// `FIRE_FLAME_MIN_ZOOM` the pass degrades to a compact glow marker.
//
// Atlas hook: `draw_fire_overlay` is the only entry point and every per-tile
// flame is built by `flame_params` + `push_tongue`. Swapping in packed flame
// sprite sheets later means replacing the `push_tongue` calls with
// `painter.image(atlas.flame[...], rect, uv, tint)` inside the same loop; the
// LOD, culling, caps, scorch and smoke passes stay unchanged.

/// Zoom (screen px per tile) at and above which burning tiles get full
/// procedural flames. Below it the pass draws a compact glow marker.
pub const FIRE_FLAME_MIN_ZOOM: f32 = 2.4;
/// Hard per-frame caps, independent of how many cells the sim tracks.
pub const FIRE_TILE_CAP: usize = 600;
pub const FIRE_EMBER_CAP: usize = 420;
pub const FIRE_SMOKE_CAP: usize = 300;
/// Smoke only reads once tiles are a few pixels wide; shimmer needs more.
pub const FIRE_SMOKE_MIN_ZOOM: f32 = 3.2;
pub const FIRE_SHIMMER_MIN_ZOOM: f32 = 6.0;
pub const FIRE_SHIMMER_TILE_CAP: usize = 40;
/// Close-zoom threshold for the incandescent white core of each fire.
pub const FIRE_CORE_MIN_ZOOM: f32 = 4.5;
/// Scorch memory: burnt tiles we remember, and how long they stay ashy.
pub const SCORCH_TILE_CAP: usize = 2048;
pub const SCORCH_FADE_SECONDS: f32 = 75.0;

/// Salt so fire hashes never collide with building/citizen hashes.
const FIRE_HASH_SALT: u64 = 0x0F17_7E4A_11CE_5EED;

/// Ambient night factor used to weight fire glow (0 = day, 1 = deep night).
///
/// The world renderer in `ui::mod` owns the sun angle and does not pass it to
/// `draw_weather_overlay`; this static is the one-line hook for the app shell
/// (`render_world::set_fire_night_factor(night)`), and defaults to dusk so fire
/// still glows before the wiring lands.
static FIRE_NIGHT_FACTOR: AtomicU32 = AtomicU32::new(0.5_f32.to_bits());

/// Set the ambient night factor (clamped to 0..=1) used by the fire pass.
///
/// One-line hook for the app shell: `render_world::set_fire_night_factor(night)`
/// where `night` can be derived from the solar day angle. Left unused here
/// because the fire pass defaults to dusk until the shell wires it up.
#[allow(dead_code)]
pub fn set_fire_night_factor(night: f32) {
    FIRE_NIGHT_FACTOR.store(night.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
}

/// Current ambient night factor (0 = day, 1 = deep night).
pub fn fire_night_factor() -> f32 {
    f32::from_bits(FIRE_NIGHT_FACTOR.load(Ordering::Relaxed)).clamp(0.0, 1.0)
}

/// Glow visibility weight: fire reads much stronger at night but never
/// disappears in daylight.
pub fn night_glow_weight(night: f32) -> f32 {
    0.45 + 0.85 * night.clamp(0.0, 1.0)
}

/// Short-lived per-tile burn memory. `planet` has no char field, so the render
/// pass remembers which tiles it recently saw burning and keeps them ashy for
/// `SCORCH_FADE_SECONDS` after the last frame they were alight.
#[derive(Clone, Default)]
pub struct ScorchField {
    seen: HashMap<u32, f32>,
}

impl ScorchField {
    /// Record that `idx` is burning at `now` (seconds, `anim_time`).
    pub fn observe(&mut self, idx: u32, now: f32) {
        if self.seen.len() >= SCORCH_TILE_CAP && !self.seen.contains_key(&idx) {
            self.prune(now);
            // Still full: refuse to grow past the hard cap rather than churn.
            if self.seen.len() >= SCORCH_TILE_CAP {
                return;
            }
        }
        self.seen.insert(idx, now);
    }

    /// Drop entries whose scorch has fully faded.
    pub fn prune(&mut self, now: f32) {
        self.seen
            .retain(|_, t| now - *t <= SCORCH_FADE_SECONDS && now >= *t - 0.001);
    }

    /// 0..1 char amount at `now`, fading after the tile was last seen burning.
    pub fn char_amount(&self, idx: u32, now: f32) -> f32 {
        match self.seen.get(&idx) {
            Some(&t) => {
                let age = (now - t).max(0.0);
                ((1.0 - age / SCORCH_FADE_SECONDS) * 0.9).clamp(0.0, 0.9)
            }
            None => 0.0,
        }
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.seen.len()
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }

    /// Bounded iteration over remembered tiles (idx, last-seen time).
    pub fn iter(&self) -> impl Iterator<Item = (u32, f32)> + '_ {
        self.seen.iter().map(|(&i, &t)| (i, t))
    }
}

/// Per-tile flame shape, derived purely from fire intensity, fuel load, tile
/// hash, wind and time. Sizes are in world tiles; multiply by zoom for pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlameParams {
    /// Clamped `planet.fire` for this tile (0..1).
    pub intensity: f32,
    /// Local fuel fraction (biomass / carrying capacity), 0..1.
    pub fuel: f32,
    /// Number of flame tongues, 2..=4 (0 when not burning).
    pub tongues: u8,
    /// Tallest tongue height in tiles.
    pub height_tiles: f32,
    /// Base width of a tongue in tiles.
    pub width_tiles: f32,
    /// Lateral lean from wind + sway, -0.85..=0.85.
    pub lean: f32,
    /// Glow halo radius in tiles.
    pub glow_tiles: f32,
    /// 0..1 flicker phase for brightness pulsing.
    pub flicker: f32,
    /// Stable per-tile animation offset, 0..1.
    pub phase: f32,
    /// Ember sparks for this tile, 0..=6.
    pub embers: u8,
    /// Smoke puffs for this tile, 0..=5 (0 for small fires).
    pub smoke_puffs: u8,
}

impl FlameParams {
    pub const NONE: Self = Self {
        intensity: 0.0,
        fuel: 0.0,
        tongues: 0,
        height_tiles: 0.0,
        width_tiles: 0.0,
        lean: 0.0,
        glow_tiles: 0.0,
        flicker: 0.0,
        phase: 0.0,
        embers: 0,
        smoke_puffs: 0,
    };
}

/// Deterministic flame shape for one burning tile.
///
/// Grass fires (low fuel) stay small and low; forest fires (high fuel) grow
/// tall, wide tongues. `anim_time` only changes the flicker/sway, never the
/// bounds, so a tile can never produce runaway geometry.
pub fn flame_params(idx: u32, fire: f32, fuel: f32, wind_x: f32, anim_time: f32) -> FlameParams {
    let intensity = if fire.is_finite() {
        fire.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if intensity <= 0.02 {
        return FlameParams::NONE;
    }
    let fuel = if fuel.is_finite() {
        fuel.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let h = variant_hash(FIRE_HASH_SALT ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let r0 = (h & 0xFF) as f32 / 255.0;
    let r1 = ((h >> 8) & 0xFF) as f32 / 255.0;

    let flicker = ((anim_time * 7.3 + r0 * 6.283_185).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
    let tongues = 2 + ((h >> 24) % 3) as u8;
    let size = 0.62 + 0.78 * fuel;
    let height_tiles = (0.40 + 1.12 * intensity) * size * (0.88 + 0.24 * flicker);
    let width_tiles = (0.30 + 0.52 * intensity) * (0.82 + 0.30 * fuel);
    let lean = (wind_x.clamp(-1.0, 1.0) * 0.45
        + 0.30 * (anim_time * 1.31 + r1 * 6.283_185).sin())
    .clamp(-0.85, 0.85);
    let glow_tiles = (0.50 + 1.05 * intensity) * (0.78 + 0.42 * fuel);
    let embers = if intensity < 0.22 {
        0
    } else {
        (((intensity * 4.4) as u8) + ((h >> 26) % 2) as u8 + 1).min(6)
    };
    let smoke_puffs = if intensity < 0.45 || fuel < 0.35 {
        0
    } else {
        2 + ((h >> 28) % 4) as u8
    };

    FlameParams {
        intensity,
        fuel,
        tongues,
        height_tiles,
        width_tiles,
        lean,
        glow_tiles,
        flicker,
        phase: r0,
        embers,
        smoke_puffs,
    }
}

/// Compact far-zoom glow marker radius in screen pixels.
pub fn fire_marker_px(zoom: f32, intensity: f32) -> f32 {
    let i = intensity.clamp(0.0, 1.0);
    ((0.42 + 0.52 * i) * zoom.max(0.0) * 0.55).clamp(0.7, 5.5)
}

fn push_vert(mesh: &mut egui::Mesh, pos: Pos2, color: Color32) -> u32 {
    let i = mesh.vertices.len() as u32;
    mesh.colored_vertex(pos, color);
    i
}

/// Two triangles with one colour per corner: a gradient quad with no visible
/// cell border. Fully transparent quads are skipped.
fn push_weather_quad(mesh: &mut egui::Mesh, corners: [Pos2; 4], colors: [Color32; 4]) {
    if colors.iter().all(|c| c.a() == 0) {
        return;
    }
    let base = mesh.vertices.len() as u32;
    for (pos, color) in corners.into_iter().zip(colors) {
        push_vert(mesh, pos, color);
    }
    mesh.add_triangle(base, base + 1, base + 2);
    mesh.add_triangle(base, base + 2, base + 3);
}

/// Additive-ish radial gradient: bright centre fading to a transparent rim.
fn push_glow(
    mesh: &mut egui::Mesh,
    center: Pos2,
    radius: f32,
    rgb: (u8, u8, u8),
    alpha: f32,
    segments: usize,
) {
    if radius <= 0.05 || !radius.is_finite() {
        return;
    }
    let a = alpha.clamp(0.0, 255.0) as u8;
    if a == 0 {
        return;
    }
    let n = segments.max(3);
    let core = push_vert(
        mesh,
        center,
        Color32::from_rgba_unmultiplied(rgb.0, rgb.1, rgb.2, a),
    );
    let rim = Color32::from_rgba_unmultiplied(rgb.0, rgb.1, rgb.2, 0);
    let mut first = u32::MAX;
    let mut prev = u32::MAX;
    for k in 0..n {
        let ang = (k as f32 / n as f32) * std::f32::consts::TAU;
        let p = center + Vec2::new(ang.cos(), ang.sin()) * radius;
        let idx = push_vert(mesh, p, rim);
        if prev != u32::MAX {
            mesh.add_triangle(core, prev, idx);
        } else {
            first = idx;
        }
        prev = idx;
    }
    if first != u32::MAX && prev != u32::MAX {
        mesh.add_triangle(core, prev, first);
    }
}

/// Small square ember/speck (cheaper than a tessellated circle).
fn push_dot(mesh: &mut egui::Mesh, center: Pos2, radius: f32, color: Color32) {
    let r = radius.max(0.25);
    let v0 = push_vert(mesh, center + Vec2::new(-r, -r), color);
    let v1 = push_vert(mesh, center + Vec2::new(r, -r), color);
    let v2 = push_vert(mesh, center + Vec2::new(r, r), color);
    let v3 = push_vert(mesh, center + Vec2::new(-r, r), color);
    mesh.add_triangle(v0, v1, v2);
    mesh.add_triangle(v0, v2, v3);
}

/// Tapered flame tongue: wide dark base, orange waist, bright tip.
fn push_tongue(
    mesh: &mut egui::Mesh,
    base: Pos2,
    tip: Pos2,
    half_base: f32,
    half_mid: f32,
    base_c: Color32,
    mid_c: Color32,
    tip_c: Color32,
) {
    if !base.x.is_finite() || !base.y.is_finite() || !tip.x.is_finite() || !tip.y.is_finite() {
        return;
    }
    let hb = half_base.max(0.05);
    let hm = half_mid.max(0.03);
    let mid = Pos2::new(
        base.x + (tip.x - base.x) * 0.55,
        base.y + (tip.y - base.y) * 0.55,
    );
    let vb0 = push_vert(mesh, Pos2::new(base.x - hb, base.y), base_c);
    let vb1 = push_vert(mesh, Pos2::new(base.x + hb, base.y), base_c);
    let vm0 = push_vert(mesh, Pos2::new(mid.x - hm, mid.y), mid_c);
    let vm1 = push_vert(mesh, Pos2::new(mid.x + hm, mid.y), mid_c);
    let vt = push_vert(mesh, tip, tip_c);
    mesh.add_triangle(vb0, vb1, vm1);
    mesh.add_triangle(vb0, vm1, vm0);
    mesh.add_triangle(vm0, vm1, vt);
}

/// Blend two RGB stops and apply an alpha, without allocating.
fn mix_alpha(a: [u8; 3], b: [u8; 3], t: f32, alpha: u8) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    Color32::from_rgba_unmultiplied(
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t) as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t) as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t) as u8,
        alpha,
    )
}

/// Ashy tile tint plus a few pale ash specks. `amount` is 0..1 char.
fn draw_char(painter: &egui::Painter, center: Pos2, idx: u32, amount: f32, zoom: f32) {
    let amount = amount.clamp(0.0, 1.0);
    if amount <= 0.02 {
        return;
    }
    // Soft overlapping char blobs, never a tile-sized opaque square: a solid
    // rectangle per burning tile was the dark checkerboard under the flames.
    let h = variant_hash(FIRE_HASH_SALT ^ idx as u64);
    let ox = ((h & 0xFF) as f32 / 255.0 - 0.5) * zoom * 0.24;
    let oy = (((h >> 8) & 0xFF) as f32 / 255.0 - 0.5) * zoom * 0.24;
    let c = center + Vec2::new(ox, oy);
    painter.circle_filled(
        c,
        zoom * 0.62,
        Color32::from_rgba_unmultiplied(30, 25, 22, (amount * 92.0) as u8),
    );
    painter.circle_filled(
        c + Vec2::new(ox * 0.4, oy * 0.4),
        zoom * 0.38,
        Color32::from_rgba_unmultiplied(14, 12, 10, (amount * 78.0) as u8),
    );
    let h = variant_hash(FIRE_HASH_SALT ^ idx as u64);
    let specks = 1 + (h % 3) as usize;
    for k in 0..specks {
        let hk = variant_hash(h as u64 ^ (k as u64 + 1).wrapping_mul(0x9E37_79B9));
        let ox = ((hk & 0xFF) as f32 / 255.0 - 0.5) * zoom * 0.78;
        let oy = (((hk >> 8) & 0xFF) as f32 / 255.0 - 0.5) * zoom * 0.78;
        let r = (zoom * 0.05).clamp(0.35, 1.3);
        painter.circle_filled(
            center + Vec2::new(ox, oy),
            r,
            Color32::from_rgba_unmultiplied(198, 194, 188, (amount * 150.0) as u8),
        );
    }
}

/// Draw layered animated fire for every visible burning tile.
///
/// `night` is the ambient night factor (0 day .. 1 night); `draw_weather_overlay`
/// feeds it from [`fire_night_factor`]. This is the atlas swap point: keep the
/// culling/caps, replace the `push_tongue` calls with flame sprite images.
pub fn draw_fire_overlay(
    painter: &egui::Painter,
    weather: &WeatherSystem,
    planet: &Planet,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
    night: f32,
) {
    let sample = view_rect.intersect(map_rect);
    if sample.width() <= 1.0 || sample.height() <= 1.0 || zoom <= 0.01 {
        return;
    }
    let night = if night.is_finite() {
        night.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let glow_weight = night_glow_weight(night);
    let cull = sample.expand(zoom * 3.2 + 6.0);
    let wind_x = if weather.wind_x.is_finite() {
        weather.wind_x.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let full = zoom >= FIRE_FLAME_MIN_ZOOM;

    // --- bounded gather of visible burning tiles ---------------------------
    // `burning` is a frontier deque that can hold thousands of cells; the scan
    // is a few arithmetic ops per entry and stops at FIRE_TILE_CAP draws.
    let mut tiles: Vec<(u32, FlameParams, Pos2)> = Vec::with_capacity(64);
    for &raw in weather.burning.iter() {
        if tiles.len() >= FIRE_TILE_CAP {
            break;
        }
        let idx = raw as usize;
        let fire = match planet.fire.get(idx) {
            Some(&f) => f,
            None => continue,
        };
        if fire <= 0.02 {
            continue;
        }
        let center = Pos2::new(
            map_rect.left() + (idx % GRID_W) as f32 * zoom + zoom * 0.5,
            map_rect.top() + (idx / GRID_W) as f32 * zoom + zoom * 0.5,
        );
        if !cull.contains(center) {
            continue;
        }
        // Break the one-flame-per-tile lattice: a deterministic sub-tile
        // offset makes neighbouring fires overlap like a real front instead of
        // standing in a perfect grid.
        let jh = variant_hash(FIRE_HASH_SALT ^ idx as u64 ^ 0x9E37_79B9);
        let jx = ((jh & 0xFF) as f32 / 255.0 - 0.5) * zoom * 0.34;
        let jy = (((jh >> 8) & 0xFF) as f32 / 255.0 - 0.5) * zoom * 0.18;
        let center = center + Vec2::new(jx, jy);
        let cap = planet.biome[idx].carrying_capacity().max(0.05);
        let fuel = (planet.biomass[idx] / cap).clamp(0.0, 1.0);
        tiles.push((raw, flame_params(raw, fire, fuel, wind_x, anim_time), center));
    }

    // --- scorch memory (char lingers after the flames die) ----------------
    let mut charred: Vec<(u32, Pos2, f32)> = Vec::with_capacity(64);
    {
        let now = anim_time;
        painter.ctx().data_mut(|d| {
            let field = d
                .get_temp_mut_or_default::<ScorchField>(egui::Id::new("genesis_fire_scorch"));
            for &(idx, _, _) in &tiles {
                field.observe(idx, now);
            }
            field.prune(now);
            for (idx, _last) in field.iter() {
                let p = Pos2::new(
                    map_rect.left() + (idx as usize % GRID_W) as f32 * zoom + zoom * 0.5,
                    map_rect.top() + (idx as usize / GRID_W) as f32 * zoom + zoom * 0.5,
                );
                if !cull.contains(p) {
                    continue;
                }
                let amount = field.char_amount(idx, now);
                if amount > 0.02 {
                    charred.push((idx, p, amount));
                }
            }
        });
    }
    for &(idx, p, amount) in &charred {
        draw_char(painter, p, idx, amount, zoom);
    }

    if tiles.is_empty() {
        return;
    }

    // --- glow + emissive geometry, batched into two meshes ----------------
    let mut glow_mesh = egui::Mesh::default();
    let mut flame_mesh = egui::Mesh::default();
    glow_mesh.vertices.reserve(tiles.len() * 20);
    glow_mesh.indices.reserve(tiles.len() * 60);
    flame_mesh.vertices.reserve(tiles.len() * 40);
    flame_mesh.indices.reserve(tiles.len() * 60);

    let mut embers_drawn = 0usize;
    for &(idx, params, center) in &tiles {
        // Burning fuel is fully charred underneath the flames.
        if full {
            draw_char(painter, center, idx, 0.72 + 0.28 * params.intensity, zoom);
        }

        // Far zoom: compact glow marker instead of flames.
        if !full {
            let r = fire_marker_px(zoom, params.intensity);
            push_glow(
                &mut glow_mesh,
                center,
                r * 2.6,
                (255, 108, 30),
                24.0 * glow_weight * params.intensity,
                6,
            );
            push_glow(
                &mut glow_mesh,
                center,
                r,
                (255, 168, 58),
                70.0 * params.intensity,
                6,
            );
            push_glow(
                &mut glow_mesh,
                center,
                r * 0.48,
                (255, 244, 190),
                (150.0 + 70.0 * params.flicker) * params.intensity,
                6,
            );
            continue;
        }

        // Warm light spilling onto nearby ground, stronger at night.
        let ground_r = zoom * (1.10 + 0.95 * params.intensity);
        push_glow(
            &mut glow_mesh,
            center,
            ground_r,
            (255, 146, 58),
            (8.0 + 22.0 * night) * glow_weight * params.intensity,
            7,
        );
        // Halo: translucent outer firelight, brighter core.
        let halo = params.glow_tiles * zoom;
        push_glow(
            &mut glow_mesh,
            center,
            halo,
            (255, 92, 22),
            14.0 + 26.0 * night,
            7,
        );
        push_glow(
            &mut glow_mesh,
            center,
            halo * 0.62,
            (255, 138, 40),
            (24.0 + 38.0 * night) * params.intensity,
            7,
        );
        push_glow(
            &mut glow_mesh,
            center,
            halo * 0.30,
            (255, 206, 96),
            (36.0 + 56.0 * night) * params.intensity,
            6,
        );

        // Layered flame tongues, base -> mid -> tip.
        let base_y = center.y + zoom * 0.34;
        let count = params.tongues.max(1) as f32;
        for t in 0..params.tongues {
            let ht = variant_hash(
                FIRE_HASH_SALT ^ ((idx as u64) << 8) ^ (t as u64 + 1).wrapping_mul(0x1234_5678),
            );
            let r0 = (ht & 0xFF) as f32 / 255.0;
            let r1 = ((ht >> 8) & 0xFF) as f32 / 255.0;
            let spread =
                (t as f32 / (count - 0.35) - 0.55) * params.width_tiles * zoom * 1.15;
            let h = params.height_tiles * zoom * (0.58 + 0.42 * r0);
            let sway = (params.lean * 0.55
                + (anim_time * (2.1 + r1) + params.phase + t as f32 * 1.7).sin() * 0.22)
                * h;
            let bx = center.x + spread;
            let by = base_y - r1 * zoom * 0.08;
            let half_base = params.width_tiles * zoom * 0.34 * (0.8 + 0.4 * r0);
            let half_mid = half_base * (0.52 + 0.16 * params.flicker);
            let a = (200.0 * (0.55 + 0.45 * params.intensity)) as u8;
            let base_c = Color32::from_rgba_unmultiplied(128, 26, 8, (a as f32 * 0.92) as u8);
            let mid_c =
                Color32::from_rgba_unmultiplied(255, 104 + (r0 * 44.0) as u8, 22, a);
            let tip_c =
                Color32::from_rgba_unmultiplied(255, 242, 198, (a as f32 * 0.95) as u8);
            push_tongue(
                &mut flame_mesh,
                Pos2::new(bx, by),
                Pos2::new(bx + sway, by - h),
                half_base,
                half_mid,
                base_c,
                mid_c,
                tip_c,
            );
        }

        // Hot white core at close zoom so the fire reads as a body, not a decal.
        if zoom >= FIRE_CORE_MIN_ZOOM {
            let h = params.height_tiles * zoom * 0.60;
            let w = (params.width_tiles * zoom * 0.18).max(0.3);
            push_tongue(
                &mut flame_mesh,
                Pos2::new(center.x, base_y),
                Pos2::new(center.x + params.lean * 0.5 * h, base_y - h),
                w,
                w * 0.62,
                Color32::from_rgba_unmultiplied(255, 178, 62, 205),
                Color32::from_rgba_unmultiplied(255, 246, 212, 225),
                Color32::from_rgba_unmultiplied(255, 255, 246, 238),
            );
        }

        // Embers: deterministic sparks rising and drifting with the wind.
        for e in 0..params.embers as usize {
            if embers_drawn >= FIRE_EMBER_CAP {
                break;
            }
            let he = variant_hash(
                FIRE_HASH_SALT ^ ((idx as u64) << 12) ^ (e as u64 + 1).wrapping_mul(0x5BD1_E995),
            );
            let r0 = (he & 0xFF) as f32 / 255.0;
            let r1 = ((he >> 8) & 0xFF) as f32 / 255.0;
            let speed = 0.55 + r1 * 0.85;
            let ph = (anim_time * speed + r0 + e as f32 * 0.37).fract();
            let rise = ph * (1.2 + 1.6 * params.intensity) * zoom;
            let drift = (wind_x * 0.9 + r0 * 0.25 - 0.12) * ph * zoom * 1.5;
            let wobble = (anim_time * 4.0 + r1 * 6.283_185).sin() * zoom * 0.07;
            let p = Pos2::new(
                center.x + drift + wobble,
                base_y - zoom * 0.25 - rise,
            );
            let radius = (zoom * 0.055).clamp(0.4, 1.6) * (1.0 - 0.4 * ph);
            let alpha = ((1.0 - ph).powf(1.3) * 235.0 * params.intensity) as u8;
            push_dot(
                &mut flame_mesh,
                p,
                radius,
                mix_alpha([255, 232, 150], [255, 84, 22], ph, alpha),
            );
            embers_drawn += 1;
        }
    }

    painter.add(egui::Shape::mesh(glow_mesh));
    painter.add(egui::Shape::mesh(flame_mesh));

    // --- smoke columns on top of the flames -------------------------------
    if zoom >= FIRE_SMOKE_MIN_ZOOM {
        let mut smoke_drawn = 0usize;
        'smoke: for &(idx, params, center) in &tiles {
            let puffs = params.smoke_puffs as usize;
            if puffs == 0 {
                continue;
            }
            for s in 0..puffs {
                if smoke_drawn >= FIRE_SMOKE_CAP {
                    break 'smoke;
                }
                let hs = variant_hash(
                    FIRE_HASH_SALT ^ ((idx as u64) << 16) ^ (s as u64 + 3).wrapping_mul(0x27D4_EB2F),
                );
                let r0 = (hs & 0xFF) as f32 / 255.0;
                let ph = ((anim_time * (0.16 + r0 * 0.12)) + r0 + s as f32 / puffs as f32).fract();
                let rise = ph * zoom * (2.0 + 2.6 * params.intensity);
                let drift = (wind_x * 1.4 + params.lean * 0.5) * ph * zoom * 1.1
                    + (anim_time * 0.7 + s as f32 * 1.9).sin() * zoom * 0.16 * ph;
                let p = Pos2::new(
                    center.x + drift,
                    center.y + zoom * 0.1 - zoom * 0.55 - rise,
                );
                let radius = zoom * (0.10 + 0.26 * ph) * (0.8 + 0.4 * r0);
                let alpha =
                    ((1.0 - ph).powf(1.6) * (14.0 + 18.0 * params.intensity)) as u8;
                // One small, dark, fading puff. The old pair of large pale
                // circles read as translucent bubbles floating over the fire.
                painter.circle_filled(
                    p,
                    radius,
                    mix_alpha([58, 52, 48], [150, 150, 148], ph, alpha),
                );
                smoke_drawn += 1;
            }
        }
    }

    // --- heat shimmer, only where individual flames are legible -----------
    if zoom >= FIRE_SHIMMER_MIN_ZOOM {
        for &(_, params, center) in tiles.iter().take(FIRE_SHIMMER_TILE_CAP) {
            if params.intensity < 0.4 {
                continue;
            }
            let h = params.height_tiles * zoom;
            for k in 0..2 {
                let y = center.y + zoom * 0.2 - h - k as f32 * zoom * 0.28;
                let off = (anim_time * 2.6 + params.phase + k as f32 * 1.7).sin() * zoom * 0.14;
                painter.line_segment(
                    [
                        Pos2::new(center.x - zoom * 0.30 + off, y),
                        Pos2::new(center.x + zoom * 0.30 + off, y - zoom * 0.26),
                    ],
                    Stroke::new(
                        (zoom * 0.05).clamp(0.5, 1.4),
                        Color32::from_rgba_unmultiplied(255, 236, 200, 14),
                    ),
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Weather visuals: derived ground response + capped particles
// ---------------------------------------------------------------------------
//
// The climate simulation already owns every real value this renderer uses:
// `rainfall`, `soil_moisture`, `standing_water`, `temp`, the regional pressure
// table and the active front list. Nothing here is stored or serialized, so
// saves keep the existing layout.
//
// Two passes keep the effect legible without a full-screen wash:
// 1. `draw_weather_ground_overlay` runs before sprites and paints per-cell
//    wetness, snow cover, drought tint and flood puddles on the ground.
// 2. `draw_weather_overlay` runs after sprites and draws capped rain/snow/fog
//    particles plus the existing fire pass.

/// Hard per-frame cap on weather particles (rain streaks, snowflakes, fog).
pub const WEATHER_PARTICLE_CAP: usize = 720;
/// Hard cap on ground-response sample cells in one frame.
pub const WEATHER_GROUND_CELL_CAP: usize = 768;
/// Below this zoom no precipitation particles are drawn at all.
pub const WEATHER_MIN_PARTICLE_ZOOM: f32 = 0.12;

const WEATHER_HASH_SALT: u64 = 0x57EA_7E12_9C3B_D4F1;
const WEATHER_RAIN_SEED: u64 = WEATHER_HASH_SALT ^ 0x0000_1111_2222_3333;
const WEATHER_SNOW_SEED: u64 = WEATHER_HASH_SALT ^ 0x4444_5555_6666_7777;
const WEATHER_FOG_SEED: u64 = WEATHER_HASH_SALT ^ 0x8888_9999_AAAA_BBBB;

#[inline]
fn finite01(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn weather_hash01(mut x: u64) -> f32 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^= x >> 33;
    (x & 0x00FF_FFFF) as f32 / 16_777_215.0
}

/// Per-frame particle budget. Far zoom gets a small budget so a whole-world
/// view costs a fraction of a close-up; the result never exceeds the hard cap.
pub fn weather_particle_budget(zoom: f32) -> usize {
    if !zoom.is_finite() || zoom <= WEATHER_MIN_PARTICLE_ZOOM {
        return 0;
    }
    let t = ((zoom - WEATHER_MIN_PARTICLE_ZOOM) / 2.4).clamp(0.0, 1.0);
    let base = 96.0;
    let n = base + (WEATHER_PARTICLE_CAP as f32 - base) * t;
    (n.round() as usize).min(WEATHER_PARTICLE_CAP)
}

/// Ground-response grid. Far zoom uses fewer, larger cells; close zoom spends
/// more cells so wet ground and puddles stay local. Area is always capped.
pub fn weather_ground_grid(zoom: f32) -> (usize, usize) {
    let (cols, rows) = if !zoom.is_finite() || zoom < 0.75 {
        (24, 14)
    } else if zoom < 2.5 {
        (32, 18)
    } else {
        (36, 20)
    };
    debug_assert!(cols * rows <= WEATHER_GROUND_CELL_CAP);
    (cols, rows)
}

/// Split the particle budget between rain, snow and fog. All three counts sum
/// to at most `budget`; hostile or NaN intensities collapse to zero.
pub fn weather_particle_counts(
    budget: usize,
    rain: f32,
    snow: f32,
    fog: f32,
) -> (usize, usize, usize) {
    let budget = budget.min(WEATHER_PARTICLE_CAP);
    if budget == 0 {
        return (0, 0, 0);
    }
    let rain = finite01(rain);
    let snow = finite01(snow);
    let fog = finite01(fog);

    let fog_count = ((budget as f32 * 0.08 * fog).round() as usize).min(budget);
    let precip_budget = budget - fog_count;
    let precip_signal = (rain + snow).clamp(0.0, 1.0);
    let precip_total = ((precip_budget as f32 * precip_signal).round() as usize).min(precip_budget);
    let rain_share = if rain + snow > 1e-4 {
        rain / (rain + snow)
    } else {
        0.0
    };
    let rain_count = ((precip_total as f32 * rain_share).round() as usize).min(precip_total);
    let snow_count = precip_total - rain_count;
    (rain_count, snow_count, fog_count)
}

/// Deterministic particle position inside `rect`. Same inputs always produce
/// the same point; the caller only animates by advancing `time`.
pub fn weather_particle_pos(
    index: usize,
    seed: u64,
    time: f32,
    rect: Rect,
    fall_speed: f32,
) -> Pos2 {
    let w = rect.width().max(1.0);
    let h = rect.height().max(1.0);
    let i = index as u64;
    let hx = weather_hash01(seed ^ i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let hy = weather_hash01(
        seed.rotate_left(17) ^ (i + 1).wrapping_mul(0xD1B5_4A32_D192_ED03),
    );
    let speed = if fall_speed.is_finite() {
        fall_speed.abs()
    } else {
        0.0
    };
    let t = if time.is_finite() { time } else { 0.0 };
    Pos2::new(
        rect.left() + hx * w,
        rect.top() + (t * speed + hy * h).rem_euclid(h),
    )
}

/// Wet-ground darkening alpha (0..34). Local soil water and current rain both
/// contribute; dry ground produces no tint.
pub fn weather_wet_alpha(soil_ratio: f32, rain: f32) -> u8 {
    let wet = ((finite01(soil_ratio) - 0.45) / 0.55).clamp(0.0, 1.0);
    let rain = finite01(rain * 0.75);
    ((wet * 0.70 + rain * 0.30) * 34.0).round() as u8
}

/// Snow-cover alpha (0..92). Cold, moist ground accumulates a visible cover.
pub fn weather_snow_alpha(temp: f32, moisture: f32) -> u8 {
    if !temp.is_finite() || temp >= 1.5 {
        return 0;
    }
    let cold = ((1.5 - temp) / 16.0).clamp(0.18, 1.0);
    let feed = (0.20 + 0.80 * finite01(moisture)).clamp(0.0, 1.0);
    ((cold * feed * 92.0).round() as u8).min(92)
}

/// Drought tint alpha (0..44) from local deficit and the regional pressure.
pub fn weather_drought_alpha(soil_ratio: f32, pressure: f32) -> u8 {
    let deficit = ((0.42 - finite01(soil_ratio)) / 0.42).clamp(0.0, 1.0);
    let pressure = finite01(pressure);
    ((deficit * 0.65 + pressure * 0.35) * 44.0).round() as u8
}

/// Flood-glint alpha (0..112) from local standing water.
pub fn weather_flood_alpha(water: f32) -> u8 {
    let water = finite01(water);
    (((water - 0.10) / 0.90).max(0.0) * 112.0).round() as u8
}

/// Fog density (0..1) from wet ground, storm strength and a mild temperature
/// band. Very cold or very hot air stays clear.
pub fn weather_fog_density(soil_ratio: f32, storm: f32, temp: f32) -> f32 {
    if !temp.is_finite() || !(-8.0..=32.0).contains(&temp) {
        return 0.0;
    }
    let wet = ((finite01(soil_ratio) - 0.55) / 0.45).clamp(0.0, 1.0);
    (wet * 0.55 + finite01(storm) * 0.75).clamp(0.0, 1.0)
}

/// Thin quad used for a rain streak (cheaper than one textured shape each).
fn push_streak(mesh: &mut egui::Mesh, from: Pos2, to: Pos2, width: f32, color: Color32) {
    let d = to - from;
    let len = d.length();
    if !len.is_finite() || len <= 0.01 {
        return;
    }
    let n = Vec2::new(-d.y, d.x) / len * (width * 0.5).max(0.25);
    let v0 = push_vert(mesh, from + n, color);
    let v1 = push_vert(mesh, from - n, color);
    let v2 = push_vert(mesh, to - n, color);
    let v3 = push_vert(mesh, to + n, color);
    mesh.add_triangle(v0, v1, v2);
    mesh.add_triangle(v0, v2, v3);
}

/// Ground response pass. Call before trees/structures/actors so weather tints
/// the land, not the sprites standing on it.
pub fn draw_weather_ground_overlay(
    painter: &egui::Painter,
    weather: &WeatherSystem,
    planet: &Planet,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
) {
    let sample = view_rect.intersect(map_rect);
    if sample.width() <= 1.0 || sample.height() <= 1.0 || !zoom.is_finite() || zoom <= 0.02 {
        return;
    }
    let (cols, rows) = weather_ground_grid(zoom);
    let cw = sample.width() / cols as f32;
    let ch = sample.height() / rows as f32;

    // Sample the weather field at every grid *corner* and paint each cell as a
    // gradient quad. The previous per-cell solid rectangles showed up as a
    // quilt of hard-edged squares (especially snow) all over the landscape.
    let stride = cols + 1;
    let mut cool = vec![Color32::TRANSPARENT; stride * (rows + 1)];
    let mut dry = vec![Color32::TRANSPARENT; stride * (rows + 1)];
    for gy in 0..=rows {
        for gx in 0..=cols {
            let wx = ((sample.left() + gx as f32 * cw - map_rect.left()) / zoom)
                .rem_euclid(GRID_W as f32);
            let wy = ((sample.top() + gy as f32 * ch - map_rect.top()) / zoom)
                .clamp(0.0, (GRID_H - 1) as f32);
            let idx = planet.idx_at(wx, wy);
            let b = planet.biome[idx];
            if b.is_water() {
                continue;
            }
            let rain = planet.rainfall[idx].clamp(0.0, 1.0);
            let temp = planet.temp[idx];
            let cap = soil_capacity(b, planet.river[idx]).max(0.05);
            let soil_ratio = (planet.soil_moisture[idx] / cap).clamp(0.0, 1.0);
            let at = gy * stride + gx;
            if temp < 1.5 {
                let a = weather_snow_alpha(temp, rain.max(soil_ratio));
                if a > 3 {
                    cool[at] = Color32::from_rgba_unmultiplied(236, 244, 252, a);
                }
            } else {
                let wet = weather_wet_alpha(soil_ratio, rain);
                if wet > 2 {
                    cool[at] = Color32::from_rgba_unmultiplied(28, 62, 96, wet);
                }
                let pressure = weather.pressure_at(wx, wy);
                let a = weather_drought_alpha(soil_ratio, pressure.drought);
                if a > 2 {
                    dry[at] = Color32::from_rgba_unmultiplied(176, 132, 52, a);
                }
            }
        }
    }

    let mut cool_mesh = egui::Mesh::default();
    let mut dry_mesh = egui::Mesh::default();
    for gy in 0..rows {
        for gx in 0..cols {
            let x0 = sample.left() + gx as f32 * cw;
            let y0 = sample.top() + gy as f32 * ch;
            let x1 = x0 + cw;
            let y1 = y0 + ch;
            let i00 = gy * stride + gx;
            let i10 = i00 + 1;
            let i01 = i00 + stride;
            let i11 = i01 + 1;
            let corners = [
                Pos2::new(x0, y0),
                Pos2::new(x1, y0),
                Pos2::new(x1, y1),
                Pos2::new(x0, y1),
            ];
            push_weather_quad(
                &mut cool_mesh,
                corners,
                [cool[i00], cool[i10], cool[i11], cool[i01]],
            );
            push_weather_quad(
                &mut dry_mesh,
                corners,
                [dry[i00], dry[i10], dry[i11], dry[i01]],
            );
        }
    }
    if !cool_mesh.vertices.is_empty() {
        painter.add(cool_mesh);
    }
    if !dry_mesh.vertices.is_empty() {
        painter.add(dry_mesh);
    }

    for gy in 0..rows {
        for gx in 0..cols {
            let sx = sample.left() + (gx as f32 + 0.5) * cw;
            let sy = sample.top() + (gy as f32 + 0.5) * ch;
            let wx = ((sx - map_rect.left()) / zoom).rem_euclid(GRID_W as f32);
            let wy = ((sy - map_rect.top()) / zoom).clamp(0.0, (GRID_H - 1) as f32);
            let idx = planet.idx_at(wx, wy);
            if planet.biome[idx].is_water() {
                continue;
            }
            let water = planet.standing_water[idx].clamp(0.0, 1.0);

            if water > 0.10 {
                let a = weather_flood_alpha(water);
                if a > 0 {
                    let h = weather_hash01(idx as u64 ^ WEATHER_HASH_SALT);
                    let h2 = weather_hash01(
                        (idx as u64).wrapping_mul(0x9E37_79B9) ^ WEATHER_HASH_SALT,
                    );
                    let center = Pos2::new(
                        sx + (h - 0.5) * cw * 0.34,
                        sy + (h2 - 0.5) * ch * 0.34,
                    );
                    let size = (cw.min(ch) * (0.34 + 0.90 * water)).clamp(2.0, 16.0);
                    painter.rect_filled(
                        Rect::from_center_size(center, Vec2::new(size * 1.35, size)),
                        1.0,
                        Color32::from_rgba_unmultiplied(66, 142, 214, a),
                    );
                    if water > 0.35 {
                        let w = size * 0.42;
                        painter.line_segment(
                            [
                                Pos2::new(center.x - w, center.y - size * 0.12),
                                Pos2::new(center.x + w, center.y - size * 0.12),
                            ],
                            Stroke::new(
                                0.8,
                                Color32::from_rgba_unmultiplied(190, 226, 255, a / 2),
                            ),
                        );
                    }
                }
            }
        }
    }
}

/// Weather particle + fire pass. Reads real rainfall, temperature and front
/// strength; never invents weather. Particle counts are hard-capped and far
/// zoom uses a smaller budget. With `reduced_motion` the rain/snow/fog particles
/// are skipped entirely; fire keeps drawing because it carries hazard
/// information rather than decorative ambient motion.
pub fn draw_weather_overlay(
    painter: &egui::Painter,
    weather: &WeatherSystem,
    planet: &Planet,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
    reduced_motion: bool,
) {
    let sample = view_rect.intersect(map_rect);
    if !reduced_motion
        && sample.width() > 1.0
        && sample.height() > 1.0
        && zoom.is_finite()
        && zoom > 0.02
    {
        // Small sample grid: enough to follow fronts without touching every
        // tile on the 1280x640 field.
        let cols = 20usize;
        let rows = 12usize;
        let cw = sample.width() / cols as f32;
        let ch = sample.height() / rows as f32;
        let mut rain_sum = 0.0_f32;
        let mut snow_sum = 0.0_f32;
        let mut fog_sum = 0.0_f32;
        let mut rain_peak = 0.0_f32;
        let mut snow_peak = 0.0_f32;
        for gy in 0..rows {
            for gx in 0..cols {
                let sx = sample.left() + (gx as f32 + 0.5) * cw;
                let sy = sample.top() + (gy as f32 + 0.5) * ch;
                let wx = ((sx - map_rect.left()) / zoom).rem_euclid(GRID_W as f32);
                let wy = ((sy - map_rect.top()) / zoom).clamp(0.0, (GRID_H - 1) as f32);
                let idx = planet.idx_at(wx, wy);
                let rain = planet.rainfall[idx].clamp(0.0, 1.0);
                let temp = planet.temp[idx];
                let cap = soil_capacity(planet.biome[idx], planet.river[idx]).max(0.05);
                let soil_ratio = if planet.biome[idx].is_water() {
                    0.5
                } else {
                    (planet.soil_moisture[idx] / cap).clamp(0.0, 1.0)
                };
                let (storm, _) = weather.front_strength_at(wx, wy);
                let fog = weather_fog_density(soil_ratio, storm, temp);
                if temp <= 1.5 {
                    snow_sum += rain;
                    snow_peak = snow_peak.max(rain);
                } else {
                    rain_sum += rain;
                    rain_peak = rain_peak.max(rain);
                }
                fog_sum += fog;
            }
        }
        let inv = 1.0 / (cols * rows) as f32;
        let rain_signal = (rain_sum * inv * 0.60 + rain_peak * 0.40).clamp(0.0, 1.0);
        let snow_signal = (snow_sum * inv * 0.60 + snow_peak * 0.40).clamp(0.0, 1.0);
        let fog_signal = (fog_sum * inv).clamp(0.0, 1.0);
        let budget = weather_particle_budget(zoom);
        let (rain_n, snow_n, fog_n) =
            weather_particle_counts(budget, rain_signal, snow_signal, fog_signal);
        let time = if anim_time.is_finite() { anim_time } else { 0.0 };
        let wind_x = if weather.wind_x.is_finite() {
            weather.wind_x.clamp(-1.0, 1.0)
        } else {
            0.0
        };

        let mut mesh = egui::Mesh::default();
        mesh.vertices
            .reserve((rain_n + snow_n) * 4 + fog_n * 8);
        mesh.indices
            .reserve((rain_n + snow_n) * 6 + fog_n * 42);

        for i in 0..rain_n {
            let p = weather_particle_pos(i, WEATHER_RAIN_SEED, time, sample, 0.85);
            let wx = ((p.x - map_rect.left()) / zoom).rem_euclid(GRID_W as f32);
            let wy = ((p.y - map_rect.top()) / zoom).clamp(0.0, (GRID_H - 1) as f32);
            let idx = planet.idx_at(wx, wy);
            if planet.temp[idx] <= 1.5 {
                continue;
            }
            let rain = planet.rainfall[idx].clamp(0.0, 1.0);
            if rain <= 0.20 {
                continue;
            }
            let len = (ch * 0.34).clamp(4.0, 12.0) * (0.72 + 0.35 * rain);
            let slant = 3.0 + wind_x * 1.6;
            let alpha = (52.0 + 120.0 * rain) as u8;
            push_streak(
                &mut mesh,
                Pos2::new(p.x + slant, p.y),
                Pos2::new(p.x, p.y + len),
                0.9,
                Color32::from_rgba_unmultiplied(158, 202, 246, alpha),
            );
        }

        for i in 0..snow_n {
            let p = weather_particle_pos(i, WEATHER_SNOW_SEED, time, sample, 0.20);
            let wx = ((p.x - map_rect.left()) / zoom).rem_euclid(GRID_W as f32);
            let wy = ((p.y - map_rect.top()) / zoom).clamp(0.0, (GRID_H - 1) as f32);
            let idx = planet.idx_at(wx, wy);
            if planet.temp[idx] > 1.5 {
                continue;
            }
            let rain = planet.rainfall[idx].clamp(0.0, 1.0);
            if rain <= 0.08 {
                continue;
            }
            let drift = ((time * 0.75 + i as f32 * 0.91).sin()) * 3.0;
            let r = (0.8 + rain * 1.2).clamp(0.8, 2.2);
            let alpha = (92.0 + 118.0 * rain) as u8;
            push_dot(
                &mut mesh,
                Pos2::new(p.x + drift, p.y),
                r,
                Color32::from_rgba_unmultiplied(238, 246, 255, alpha),
            );
        }

        for i in 0..fog_n {
            let p = weather_particle_pos(i, WEATHER_FOG_SEED, time * 0.18, sample, 0.05);
            let wx = ((p.x - map_rect.left()) / zoom).rem_euclid(GRID_W as f32);
            let wy = ((p.y - map_rect.top()) / zoom).clamp(0.0, (GRID_H - 1) as f32);
            let idx = planet.idx_at(wx, wy);
            let cap = soil_capacity(planet.biome[idx], planet.river[idx]).max(0.05);
            let soil_ratio = if planet.biome[idx].is_water() {
                0.6
            } else {
                (planet.soil_moisture[idx] / cap).clamp(0.0, 1.0)
            };
            let (storm, _) = weather.front_strength_at(wx, wy);
            let fog = weather_fog_density(soil_ratio, storm, planet.temp[idx]);
            if fog <= 0.10 {
                continue;
            }
            let h = weather_hash01(
                WEATHER_FOG_SEED ^ (i as u64 + 1).wrapping_mul(0x27D4_EB2F),
            );
            let radius = (cw * (1.2 + 1.3 * h) + fog * cw * 0.8).clamp(10.0, 64.0);
            push_glow(
                &mut mesh,
                p,
                radius,
                (208, 222, 230),
                4.0 + fog * 11.0,
                6,
            );
        }
        painter.add(egui::Shape::mesh(mesh));
    }

    // Fire is drawn last so rain, snow and fog can never wash the flames out.
    draw_fire_overlay(
        painter,
        weather,
        planet,
        map_rect,
        view_rect,
        zoom,
        anim_time,
        fire_night_factor(),
    );
}

// ---------------------------------------------------------------------------
// Remnants: what a place leaves behind
// ---------------------------------------------------------------------------
//
// Settlement loss is not an instant texture swap. A place that is emptied by
// famine, plague, war or disaster leaves layered evidence on the map:
//
// * a column of migrants walking out with their bundles and a dust trail,
// * a collapsed silhouette where a finished building used to stand,
// * graves/corpses and the belongings nobody came back for,
// * a quarantine banner over a settlement that is still infected.
//
// These are *visual* remains only. The simulation that owns their lifetime
// (`sim::remnants`) lands separately; `Remnant` is the narrow, self-contained
// interface between the two, so this renderer compiles and can be tested on
// its own. `derive_remnants_from_existing` is a temporary bridge that surfaces
// only what the simulation already exposes today.

/// Below this zoom remnants collapse to a single 2 px symbol.
pub const REMNANT_SYMBOL_ZOOM: f32 = 0.7;
/// At this zoom figures, rubble and bundles become individually legible.
pub const REMNANT_DETAIL_ZOOM: f32 = 2.8;
/// Labels are only worth their pixels once the map is read closely.
pub const REMNANT_LABEL_ZOOM: f32 = 4.6;
/// Per-frame budget so a graveyard-heavy region cannot flood the painter.
pub const REMNANT_HARD_CAP: usize = 120;
const MAX_COHORT_FIGURES: usize = 6;
const MAX_GRAVE_MARKERS: usize = 6;
const MAX_DERIVED_REMNANTS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemnantKind {
    Ruin,
    Grave,
    Corpse,
    Bundle,
    MigrantCohort,
    PlagueMarker,
}

impl RemnantKind {
    /// Base tint used by the far-zoom symbol and by label text.
    pub fn color(self) -> Color32 {
        match self {
            RemnantKind::Ruin => Color32::from_rgb(138, 130, 116),
            RemnantKind::Grave => Color32::from_rgb(176, 172, 158),
            RemnantKind::Corpse => Color32::from_rgb(196, 192, 184),
            RemnantKind::Bundle => Color32::from_rgb(158, 124, 76),
            RemnantKind::MigrantCohort => Color32::from_rgb(232, 206, 150),
            RemnantKind::PlagueMarker => Color32::from_rgb(214, 176, 62),
        }
    }

    pub fn fallback_label(self) -> &'static str {
        match self {
            RemnantKind::Ruin => "ruins",
            RemnantKind::Grave => "graves",
            RemnantKind::Corpse => "remains",
            RemnantKind::Bundle => "left behind",
            RemnantKind::MigrantCohort => "migrants",
            RemnantKind::PlagueMarker => "plague",
        }
    }

    fn default_footprint(self) -> (f32, f32) {
        match self {
            RemnantKind::Ruin => (2.4, 1.8),
            RemnantKind::Grave => (0.8, 0.5),
            RemnantKind::Corpse => (0.6, 0.4),
            RemnantKind::Bundle => (1.2, 0.7),
            RemnantKind::MigrantCohort => (2.0, 0.9),
            RemnantKind::PlagueMarker => (1.8, 1.2),
        }
    }
}

/// One visible trace of loss at a world-tile position. All sizes are tiles;
/// the renderer multiplies them by the current zoom, so remains keep their
/// real footprint instead of being pasted at a fixed pixel size.
#[derive(Clone, Debug)]
pub struct Remnant {
    pub kind: RemnantKind,
    pub x: f32,
    pub y: f32,
    /// World footprint in tiles: width, height.
    pub footprint: (f32, f32),
    /// Deterministic layout seed (rubble, grave spacing, walk order).
    pub seed: u32,
    /// Years since the event. Drives smoke/ash and grave-vs-corpse tone.
    pub age_years: f32,
    /// People buried, infected, displaced or walking, depending on `kind`.
    pub count: u32,
    /// Short player-facing text ("leaving - famine", "plague: Pox").
    pub label: String,
    /// Screen-space travel direction in radians (0 = east, +y = south).
    /// Only meaningful for `MigrantCohort`; carried so integration can pass a
    /// real path direction instead of the renderer guessing one.
    pub heading: f32,
}

impl Remnant {
    /// Sensible footprint defaults plus a coordinate-derived seed.
    pub fn new(kind: RemnantKind, x: f32, y: f32) -> Self {
        let seed = (x.to_bits()
            ^ y.to_bits().rotate_left(16)
            ^ (kind as u32).wrapping_mul(0x9E37_79B9))
            & 0x7FFF_FFFF;
        Self {
            kind,
            x,
            y,
            footprint: kind.default_footprint(),
            seed,
            age_years: 0.0,
            count: 0,
            label: String::new(),
            heading: 0.0,
        }
    }

    fn text(&self) -> &str {
        let t = self.label.trim();
        if t.is_empty() {
            self.kind.fallback_label()
        } else {
            t
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemnantLod {
    /// Far out: no remnants at all.
    Hidden,
    /// A single 2 px glyph per remnant.
    Symbols,
    /// Figures, rubble, bundles and smoke.
    Detail,
    /// Detail plus labels and counts.
    Labelled,
}

impl RemnantLod {
    pub fn from_zoom(zoom: f32) -> Self {
        if !zoom.is_finite() || zoom < REMNANT_SYMBOL_ZOOM {
            Self::Hidden
        } else if zoom < REMNANT_DETAIL_ZOOM {
            Self::Symbols
        } else if zoom < REMNANT_LABEL_ZOOM {
            Self::Detail
        } else {
            Self::Labelled
        }
    }

    fn draws_detail(self) -> bool {
        matches!(self, Self::Detail | Self::Labelled)
    }

    fn draws_labels(self) -> bool {
        self == Self::Labelled
    }
}

/// Per-frame draw budget for the current zoom tier.
pub fn remnant_draw_cap(zoom: f32) -> usize {
    match RemnantLod::from_zoom(zoom) {
        RemnantLod::Hidden => 0,
        RemnantLod::Symbols => 40,
        RemnantLod::Detail => 84,
        RemnantLod::Labelled => REMNANT_HARD_CAP,
    }
}

/// How many remnants are actually painted out of `total` at `zoom`. Pure and
/// deterministic so tests can assert the LOD budget without a painter.
pub fn remnant_visible_count(total: usize, zoom: f32) -> usize {
    let cap = remnant_draw_cap(zoom);
    if cap == 0 || total == 0 {
        0
    } else if total <= cap {
        total
    } else {
        total.div_ceil(subsample_stride(total, cap))
    }
}

/// 3-6 tiny walkers; a cohort with an unknown crew size still reads as a group.
pub fn migrant_figure_count(count: u32) -> usize {
    if count == 0 {
        4
    } else {
        count.clamp(3, MAX_COHORT_FIGURES as u32) as usize
    }
}

/// Grave clusters grow with the death toll but stay readable and bounded.
pub fn grave_marker_count(count: u32) -> usize {
    count.clamp(1, MAX_GRAVE_MARKERS as u32) as usize
}

fn remnant_hash(seed: u32, salt: u32) -> u32 {
    let mut x = seed ^ salt.wrapping_mul(0x9E37_79B9);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

/// Deterministic `[0, 1)` value; the only randomness in this module.
fn remnant_unit(seed: u32, salt: u32) -> f32 {
    (remnant_hash(seed, salt) & 0xFFFF) as f32 / 65_536.0
}

fn remnant_c(color: [u8; 3], alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(color[0], color[1], color[2], alpha)
}

/// Ellipse built from a 12-gon: egui 0.31 has no scaled-circle primitive and
/// remains need wide, flat shapes (mounds, haze, scorch marks).
fn remnant_ellipse(painter: &egui::Painter, center: Pos2, radii: Vec2, color: Color32) {
    if radii.x <= 0.0 || radii.y <= 0.0 || color.a() == 0 {
        return;
    }
    let mut points = Vec::with_capacity(12);
    for i in 0..12 {
        let a = i as f32 / 12.0 * std::f32::consts::TAU;
        points.push(Pos2::new(
            center.x + a.cos() * radii.x,
            center.y + a.sin() * radii.y,
        ));
    }
    painter.add(egui::Shape::convex_polygon(
        points,
        color,
        Stroke::NONE,
    ));
}

/// Dedicated carried-bundle cell.
///
/// `SpriteAtlas` has no bag/bundle sprite yet, so this returns `None` and the
/// caller falls back to deterministic pixel sacks. Adding a bundle cell to the
/// atlas (and returning it here) automatically upgrades every cohort and pile
/// without touching the drawing code below.
fn remnant_bundle_frame<'a>(_atlas: &'a SpriteAtlas) -> Option<SpriteFrame<'a>> {
    None
}

fn remnant_bundle(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    center: Pos2,
    zoom: f32,
    seed: u32,
    salt: u32,
    alpha: u8,
) {
    let w = ((0.12 + 0.05 * remnant_unit(seed, salt)) * zoom).max(1.5);
    let h = ((0.09 + 0.04 * remnant_unit(seed, salt + 1)) * zoom).max(1.5);
    if let Some(frame) = remnant_bundle_frame(atlas) {
        let rect = Rect::from_center_size(center, Vec2::new(w, h));
        painter.image(
            frame.texture.id(),
            rect,
            frame.uv,
            Color32::from_white_alpha(alpha),
        );
        return;
    }
    let rect = Rect::from_center_size(center, Vec2::new(w, h));
    painter.rect_filled(rect, (w * 0.25).min(2.0), remnant_c([124, 94, 54], alpha));
    painter.line_segment(
        [
            Pos2::new(rect.center().x, rect.top()),
            Pos2::new(rect.center().x, rect.top() - 1.0),
        ],
        Stroke::new(1.0, remnant_c([72, 54, 34], alpha)),
    );
}

/// Top-level remnant pass. Call after ground/building passes and before
/// weather/UI so the dust, haze and labels sit on top of the world but under
/// the interface.
pub fn draw_remnants(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    remnants: &[Remnant],
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
) {
    let lod = RemnantLod::from_zoom(zoom);
    if lod == RemnantLod::Hidden || remnants.is_empty() {
        return;
    }
    let stride = subsample_stride(remnants.len(), remnant_draw_cap(zoom));
    if stride == usize::MAX {
        return;
    }

    // Cull by world position, then depth-sort the survivors so a grave in
    // front of a ruin is painted over it. Bounded by the draw cap.
    let mut order: Vec<(f32, usize)> = Vec::with_capacity(remnants.len().min(64));
    let mut i = 0usize;
    while i < remnants.len() {
        let r = &remnants[i];
        if r.x.is_finite() && r.y.is_finite() {
            let sx = map_rect.left() + r.x * zoom;
            let sy = map_rect.top() + r.y * zoom;
            let pad = 48.0 + r.footprint.0.max(r.footprint.1) * zoom;
            if sx >= view_rect.left() - pad
                && sx <= view_rect.right() + pad
                && sy >= view_rect.top() - pad
                && sy <= view_rect.bottom() + pad
            {
                order.push((r.y, i));
            }
        }
        i = i.saturating_add(stride.max(1));
    }
    order.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    for (_, idx) in order {
        let r = &remnants[idx];
        let ground = Pos2::new(map_rect.left() + r.x * zoom, map_rect.top() + r.y * zoom);
        match r.kind {
            RemnantKind::Ruin => draw_ruin(painter, atlas, r, ground, zoom, lod, anim_time),
            RemnantKind::Grave | RemnantKind::Corpse => {
                draw_burial(painter, atlas, r, ground, zoom, lod)
            }
            RemnantKind::Bundle => draw_belongings(painter, atlas, r, ground, zoom, lod),
            RemnantKind::MigrantCohort => {
                draw_migrant_cohort(painter, atlas, r, ground, zoom, lod, anim_time)
            }
            RemnantKind::PlagueMarker => draw_plague_marker(painter, r, ground, zoom, lod, anim_time),
        }
    }
}

fn remnant_symbol(painter: &egui::Painter, ground: Pos2, kind: RemnantKind, labels: bool) {
    let c = kind.color();
    painter.rect_filled(Rect::from_center_size(ground, Vec2::splat(2.0)), 0.5, c);
    if labels {
        painter.circle_stroke(
            ground,
            4.0,
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 120)),
        );
    }
}

fn draw_ruin(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    r: &Remnant,
    ground: Pos2,
    zoom: f32,
    lod: RemnantLod,
    anim_time: f32,
) {
    let fw = r.footprint.0.clamp(0.9, 7.0);
    let fh = r.footprint.1.clamp(0.9, 7.0);
    let size = Vec2::new(fw * zoom, fh * zoom);
    let base = Rect::from_center_size(ground, size);
    if !lod.draws_detail() {
        // Far view: two broken wall stubs read as a ruin without any rubble.
        painter.rect_filled(
            Rect::from_min_size(
                Pos2::new(base.left() + size.x * 0.18, base.top() + size.y * 0.30),
                Vec2::new(size.x * 0.26, size.y * 0.40),
            ),
            0.0,
            Color32::from_rgb(104, 98, 88),
        );
        painter.rect_filled(
            Rect::from_min_size(
                Pos2::new(base.left() + size.x * 0.58, base.top() + size.y * 0.48),
                Vec2::new(size.x * 0.24, size.y * 0.26),
            ),
            0.0,
            Color32::from_rgb(88, 82, 74),
        );
        remnant_symbol(painter, ground, RemnantKind::Ruin, lod.draws_labels());
        return;
    }

    // Sunken, scorched apron where the finished building used to sit.
    remnant_ellipse(
        painter,
        ground + Vec2::new(0.0, size.y * 0.12),
        Vec2::new(size.x * 0.58, size.y * 0.30),
        Color32::from_rgba_unmultiplied(52, 44, 36, 92),
    );

    // Authored ruin sheet: kind x material x culture tone x cause x decay.
    // Deriving the tuple from the remnant seed/age makes neighbouring ruins
    // distinct while a reload reproduces exactly the same frame. The atlas art
    // replaces the old procedural wall stubs, so decay now visibly progresses
    // from standing shell to collapsed mass to foundation + growth.
    let (kind, material, culture, decay, cause) =
        ruin_variant_for_seed(r.seed, r.age_years);
    let victim = atlas.ruin_frame(kind, material, culture, decay, cause);
    let inset = Vec2::new(size.x * 0.035, size.y * 0.035);
    painter.image(
        victim.texture.id(),
        Rect::from_min_max(base.left_top() + inset, base.right_bottom() - inset),
        victim.uv,
        Color32::WHITE,
    );

    // Fallen roof beams.
    for k in 0..2u32 {
        let a = Pos2::new(
            base.left() + size.x * (0.18 + 0.30 * remnant_unit(r.seed, 40 + k)),
            base.top() + size.y * (0.58 + 0.18 * remnant_unit(r.seed, 42 + k)),
        );
        let b = a + Vec2::new(
            size.x * (0.28 + 0.24 * remnant_unit(r.seed, 44 + k)),
            size.y * (0.08 + 0.16 * remnant_unit(r.seed, 46 + k)),
        );
        painter.line_segment([a, b], Stroke::new(1.5, Color32::from_rgb(74, 58, 42)));
    }

    // Rubble field, pixel-sized at close zoom so it never dominates.
    for k in 0..9u32 {
        let px = base.left()
            + size.x * (0.08 + 0.84 * remnant_unit(r.seed, 60 + k * 2));
        let py = base.top()
            + size.y * (0.48 + 0.44 * remnant_unit(r.seed, 61 + k * 2));
        let d = (1.5 + 2.5 * remnant_unit(r.seed, 62 + k * 2)).min(zoom * 0.12);
        painter.rect_filled(
            Rect::from_center_size(Pos2::new(px, py), Vec2::splat(d)),
            0.5,
            remnant_c([116, 108, 94], 210),
        );
    }

    // Overgrowth reclaims old sites; fresh ruins still have bare stone.
    if lod.draws_detail() && r.age_years > 0.5 {
        let grow = (r.age_years / 12.0).clamp(0.0, 1.0);
        let tuft = atlas.ground_detail(GroundDetail::GrassTuftA);
        let n = 2 + (grow * 3.0) as u32;
        for k in 0..n {
            let c = Pos2::new(
                base.left() + size.x * remnant_unit(r.seed, 80 + k * 3),
                base.top() + size.y * (0.62 + 0.34 * remnant_unit(r.seed, 81 + k * 3)),
            );
            let ts = Vec2::new((0.30 * zoom).max(1.5), (0.38 * zoom).max(1.8));
            painter.image(
                tuft.texture.id(),
                Rect::from_center_size(c, ts),
                tuft.uv,
                Color32::from_rgba_unmultiplied(118, 146, 92, (120.0 + grow * 95.0) as u8),
            );
        }
    }

    // Recent destruction: rising ash/smoke wisps, plus embers while it is
    // still fresh. Fades out over ~1.5 years.
    let recency = (1.0 - r.age_years / 1.5).clamp(0.0, 1.0);
    if recency > 0.0 {
        for k in 0..3u32 {
            let phase = (anim_time * 0.28 + k as f32 * 0.31
                + remnant_unit(r.seed, 100 + k))
            .fract();
            let pos = ground
                + Vec2::new(
                    (remnant_unit(r.seed, 104 + k) - 0.5) * size.x * 0.72,
                    -size.y * 0.22 - phase * size.y * 0.95,
                );
            let radius = ((0.045 + 0.07 * phase) * fw * zoom).max(1.0);
            painter.circle_filled(
                pos,
                radius,
                Color32::from_rgba_unmultiplied(
                    124,
                    119,
                    112,
                    (58.0 * recency * (1.0 - phase)) as u8,
                ),
            );
        }
        if r.age_years < 0.25 {
            let ember = (anim_time * 3.4 + r.seed as f32).sin() * 0.5 + 0.5;
            painter.circle_filled(
                ground + Vec2::new(size.x * 0.12, -size.y * 0.06),
                (1.0 + ember * 1.4).max(1.0),
                Color32::from_rgba_unmultiplied(255, 126, 54, (110.0 + ember * 90.0) as u8),
            );
        }
    }

    if lod.draws_labels() {
        painter.text(
            Pos2::new(ground.x, base.top() - 3.0),
            egui::Align2::CENTER_BOTTOM,
            r.text(),
            egui::FontId::proportional(10.0),
            Color32::from_rgba_unmultiplied(198, 190, 176, 220),
        );
    }
}

fn draw_burial(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    r: &Remnant,
    ground: Pos2,
    zoom: f32,
    lod: RemnantLod,
) {
    let corpse = r.kind == RemnantKind::Corpse;
    let markers = if lod.draws_detail() {
        grave_marker_count(r.count.max(1))
    } else {
        1
    };
    let spread = r.footprint.0.max(0.6) * zoom * 0.5;
    for k in 0..markers {
        let angle = remnant_unit(r.seed, k as u32 * 3 + 1) * std::f32::consts::TAU;
        let radius = spread * (0.15 + 0.85 * remnant_unit(r.seed, k as u32 * 3 + 2));
        let offset = Vec2::new(angle.cos() * radius, angle.sin() * radius * 0.5);
        let g = ground + offset;

        if corpse {
            // Shrouded remains, flat on the ground.
            remnant_ellipse(
                painter,
                g,
                Vec2::new((0.20 * zoom).max(2.0), (0.07 * zoom).max(1.2)),
                Color32::from_rgba_unmultiplied(196, 192, 182, 225),
            );
            painter.circle_filled(
                g - Vec2::new((0.15 * zoom).max(1.5), 0.0),
                (0.045 * zoom).max(0.8),
                Color32::from_rgba_unmultiplied(212, 206, 194, 230),
            );
            if lod.draws_detail() {
                for line in 0..2 {
                    let x = g.x - (0.06 * zoom) + line as f32 * (0.10 * zoom);
                    painter.line_segment(
                        [
                            Pos2::new(x, g.y - (0.06 * zoom).max(1.0)),
                            Pos2::new(x, g.y + (0.06 * zoom).max(1.0)),
                        ],
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(148, 142, 132, 170)),
                    );
                }
            }
            continue;
        }

        // Soil mound and a leaning headstone.
        remnant_ellipse(
            painter,
            g + Vec2::new(0.0, 0.5),
            Vec2::new((0.22 * zoom).max(2.0), (0.09 * zoom).max(1.2)),
            Color32::from_rgba_unmultiplied(78, 64, 48, 190),
        );
        if lod.draws_detail() {
            let stone_w = (0.10 * zoom).max(1.5);
            let stone_h = (0.20 * zoom).max(2.0);
            let stone = Rect::from_min_size(
                Pos2::new(g.x - stone_w * 0.5, g.y - stone_h),
                Vec2::new(stone_w, stone_h),
            );
            painter.rect_filled(stone, 0.8, Color32::from_rgb(152, 148, 138));
            painter.line_segment(
                [
                    Pos2::new(stone.center().x, stone.top() + stone.height() * 0.30),
                    Pos2::new(
                        stone.center().x,
                        stone.top() + stone.height() * 0.72,
                    ),
                ],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(96, 92, 84, 190)),
            );
            // Grass reclaiming the mound.
            let tuft = atlas.ground_detail(GroundDetail::GrassTuftB);
            if k % 2 == 0 {
                painter.image(
                    tuft.texture.id(),
                    Rect::from_center_size(
                        g + Vec2::new((0.18 * zoom).max(1.5), 1.0),
                        Vec2::new((0.20 * zoom).max(1.2), (0.26 * zoom).max(1.5)),
                    ),
                    tuft.uv,
                    Color32::from_rgba_unmultiplied(124, 148, 92, 170),
                );
            }
        } else {
            painter.rect_filled(
                Rect::from_center_size(
                    g - Vec2::new(0.0, (0.05 * zoom).max(1.0)),
                    Vec2::splat((0.08 * zoom).max(1.0)),
                ),
                0.0,
                Color32::from_rgb(152, 148, 138),
            );
        }
    }

    if lod.draws_labels() {
        let what = if corpse { "remains" } else { "buried" };
        let text = if r.count > 0 {
            format!("{} {what} Â· {}", r.count, r.text())
        } else {
            r.text().to_string()
        };
        painter.text(
            Pos2::new(ground.x, ground.y - (0.45 * zoom).max(8.0)),
            egui::Align2::CENTER_BOTTOM,
            text,
            egui::FontId::proportional(9.5),
            Color32::from_rgba_unmultiplied(214, 208, 196, 205),
        );
    }
}

fn draw_belongings(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    r: &Remnant,
    ground: Pos2,
    zoom: f32,
    lod: RemnantLod,
) {
    if !lod.draws_detail() {
        remnant_symbol(painter, ground, RemnantKind::Bundle, lod.draws_labels());
        return;
    }
    let n = 3 + (remnant_hash(r.seed, 7) % 3);
    let spread = r.footprint.0.max(0.7) * zoom * 0.42;
    for k in 0..n {
        let off = Vec2::new(
            (remnant_unit(r.seed, 20 + k) - 0.5) * spread * 2.0,
            (remnant_unit(r.seed, 30 + k) - 0.5) * spread,
        );
        remnant_bundle(painter, atlas, ground + off, zoom, r.seed, 40 + k, 210);
    }

    // A cart only when the site really held one (count) or the footprint is
    // large enough to be a yard, not a single dropped sack.
    if r.count >= 3 || r.footprint.0 >= 1.4 {
        let cart = ground + Vec2::new(spread * 0.55, spread * 0.15);
        let bed_w = (0.52 * zoom).max(4.0);
        let bed_h = (0.14 * zoom).max(1.5);
        let bed = Rect::from_center_size(cart - Vec2::new(0.0, bed_h * 0.9), Vec2::new(bed_w, bed_h));
        painter.rect_filled(bed, 1.0, Color32::from_rgba_unmultiplied(96, 74, 46, 215));
        for wheel in 0..2 {
            let wx = bed.left() + bed.width() * (0.22 + 0.56 * wheel as f32);
            let wc = Pos2::new(wx, bed.bottom());
            let wr = (bed_h * 0.85).max(1.5);
            painter.circle_stroke(
                wc,
                wr,
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(70, 54, 34, 220)),
            );
            painter.line_segment(
                [wc - Vec2::new(0.0, wr), wc + Vec2::new(0.0, wr)],
                Stroke::new(0.8, Color32::from_rgba_unmultiplied(70, 54, 34, 160)),
            );
        }
        // Broken shaft, pointing where the owners meant to go.
        painter.line_segment(
            [bed.right_top(), bed.right_top() + Vec2::new((0.30 * zoom).max(3.0), -2.0)],
            Stroke::new(1.2, Color32::from_rgba_unmultiplied(82, 62, 38, 210)),
        );
    }

    if lod.draws_labels() {
        painter.text(
            Pos2::new(ground.x, ground.y - (0.35 * zoom).max(7.0)),
            egui::Align2::CENTER_BOTTOM,
            r.text(),
            egui::FontId::proportional(9.5),
            Color32::from_rgba_unmultiplied(198, 168, 118, 200),
        );
    }
}

fn draw_migrant_cohort(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    r: &Remnant,
    ground: Pos2,
    zoom: f32,
    lod: RemnantLod,
    anim_time: f32,
) {
    let dir = Vec2::new(r.heading.cos(), r.heading.sin() * 0.45);
    if dir.length_sq() < 0.01 {
        return;
    }
    let dir = dir.normalized();
    let span = r.footprint.0.clamp(1.2, 4.0) * 0.45 * zoom;
    let figures = migrant_figure_count(r.count);

    if !lod.draws_detail() {
        // Far view: a short dust smear plus the direction, no figures.
        painter.line_segment(
            [ground - dir * span, ground + dir * span],
            Stroke::new(1.5, Color32::from_rgba_unmultiplied(214, 190, 146, 150)),
        );
        remnant_symbol(painter, ground, RemnantKind::MigrantCohort, lod.draws_labels());
        return;
    }

    // Dust trail behind the column.
    for k in 0..6u32 {
        let back = (k as f32 + 1.0) / 6.0;
        let side = (remnant_unit(r.seed, 200 + k) - 0.5) * 4.0;
        let p = ground - dir * span * 1.5 * back + Vec2::new(-dir.y * side, dir.x * side);
        let r_px = ((0.10 - 0.012 * k as f32) * zoom).max(1.0);
        painter.circle_filled(
            p + Vec2::new(0.0, 1.0),
            r_px,
            Color32::from_rgba_unmultiplied(190, 170, 138, (46.0 * (1.0 - back * 0.6)) as u8),
        );
    }

    // Faint path dashes along the direction of travel.
    for k in 0..3u32 {
        let t = -0.9 + k as f32 * 0.9;
        let p = ground + dir * span * t;
        painter.circle_filled(
            p,
            0.9,
            Color32::from_rgba_unmultiplied(236, 218, 176, 90),
        );
    }

    for i in 0..figures {
        let t = ((anim_time * 0.11 + i as f32 * 0.17) % 1.0) - 0.5;
        let p = ground + dir * (t * span * 1.8);
        let phase = anim_time * 6.5 + i as f32 * 1.7;
        let bob = phase.sin() * 0.5;

        // Contact shadow.
        remnant_ellipse(
            painter,
            p + Vec2::new(0.0, 1.0),
            Vec2::new((0.075 * zoom).max(1.0), (0.030 * zoom).max(0.7)),
            Color32::from_rgba_unmultiplied(40, 32, 24, 70),
        );

        let body_h = (0.30 * zoom).max(3.0);
        let body_w = ((0.095 * zoom).max(1.2)).max(1.0);
        let hip = p - Vec2::new(0.0, body_h * 0.42 + bob);
        let head = hip - Vec2::new(0.0, body_h * 0.62);
        let shoulder = hip - Vec2::new(0.0, body_h * 0.42);

        // Legs: alternating step, in world units.
        let stride = (0.045 * zoom).max(0.9);
        let step = phase.cos() * stride;
        painter.line_segment(
            [hip, hip + Vec2::new(-step, body_h * 0.42)],
            Stroke::new(1.1, Color32::from_rgb(92, 74, 56)),
        );
        painter.line_segment(
            [hip, hip + Vec2::new(step, body_h * 0.42)],
            Stroke::new(1.1, Color32::from_rgb(78, 62, 48)),
        );

        // Torso and head.
        painter.rect_filled(
            Rect::from_min_max(
                Pos2::new(hip.x - body_w * 0.5, shoulder.y),
                Pos2::new(hip.x + body_w * 0.5, hip.y),
            ),
            0.8,
            Color32::from_rgb(176, 150, 112),
        );
        painter.circle_filled(
            head,
            ((0.040 * zoom).max(0.9)).min(body_w * 0.7),
            Color32::from_rgb(206, 172, 134),
        );

        // Bundle slung over the shoulder (atlas cell when one exists).
        let bundle_side = if i % 2 == 0 { -1.0 } else { 1.0 };
        remnant_bundle(
            painter,
            atlas,
            shoulder + Vec2::new(bundle_side * body_w * 0.85, -body_h * 0.12),
            zoom,
            r.seed,
            300 + i as u32,
            235,
        );
    }

    // Subtle direction chevron ahead of the column.
    let tip = ground + dir * (span + (0.45 * zoom).max(3.0));
    let wing = (0.18 * zoom).max(2.0);
    let perp = Vec2::new(-dir.y, dir.x);
    painter.line_segment(
        [tip - dir * wing + perp * wing * 0.6, tip],
        Stroke::new(1.4, Color32::from_rgba_unmultiplied(238, 214, 160, 180)),
    );
    painter.line_segment(
        [tip - dir * wing - perp * wing * 0.6, tip],
        Stroke::new(1.4, Color32::from_rgba_unmultiplied(238, 214, 160, 180)),
    );

    if lod.draws_labels() {
        let text = if r.count > 0 {
            format!("{} Â· {}", r.text(), r.count)
        } else {
            r.text().to_string()
        };
        painter.text(
            Pos2::new(ground.x, ground.y - (0.55 * zoom).max(10.0) - span * 0.2),
            egui::Align2::CENTER_BOTTOM,
            text,
            egui::FontId::proportional(10.0),
            Color32::from_rgb(238, 214, 160),
        );
    }
}

fn draw_plague_marker(
    painter: &egui::Painter,
    r: &Remnant,
    ground: Pos2,
    zoom: f32,
    lod: RemnantLod,
    anim_time: f32,
) {
    let radius = (0.55 * r.footprint.0.max(1.0) * zoom).max(4.0);
    let pulse = (anim_time * 1.7 + r.seed as f32 * 0.013).sin() * 0.5 + 0.5;
    remnant_ellipse(
        painter,
        ground,
        Vec2::new(radius, radius * 0.52),
        Color32::from_rgba_unmultiplied(150, 156, 78, (20.0 + pulse * 14.0) as u8),
    );
    painter.circle_stroke(
        ground,
        radius * 0.82,
        Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(196, 176, 78, (70.0 + pulse * 40.0) as u8),
        ),
    );

    if !lod.draws_detail() {
        remnant_symbol(
            painter,
            ground,
            RemnantKind::PlagueMarker,
            lod.draws_labels(),
        );
        return;
    }

    // Quarantine banner: pole + waving two-tone cloth with a red cross.
    let pole_h = (1.15 * zoom).max(8.0);
    let pole_top = ground - Vec2::new(0.0, pole_h);
    painter.line_segment(
        [ground, pole_top],
        Stroke::new(1.4, Color32::from_rgb(88, 72, 48)),
    );
    let wave = (anim_time * 2.6 + r.seed as f32 * 0.01).sin();
    let fw = (0.52 * zoom).max(5.0);
    let fh = (0.30 * zoom).max(3.0);
    let cloth = vec![
        pole_top,
        pole_top + Vec2::new(fw, wave * fh * 0.18),
        pole_top + Vec2::new(fw * 0.92, fh + wave * fh * 0.22),
        pole_top + Vec2::new(0.0, fh),
    ];
    painter.add(egui::Shape::convex_polygon(
        cloth,
        Color32::from_rgba_unmultiplied(218, 180, 62, 235),
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(92, 70, 30, 220)),
    ));
    // Cross.
    let cross_c = pole_top + Vec2::new(fw * 0.45, fh * 0.5);
    let cross = (fh * 0.22).max(1.0);
    painter.line_segment(
        [cross_c - Vec2::new(cross, 0.0), cross_c + Vec2::new(cross, 0.0)],
        Stroke::new(1.2, Color32::from_rgb(150, 42, 46)),
    );
    painter.line_segment(
        [cross_c - Vec2::new(0.0, cross), cross_c + Vec2::new(0.0, cross)],
        Stroke::new(1.2, Color32::from_rgb(150, 42, 46)),
    );

    // Miasma motes drifting up from the settlement.
    for k in 0..3u32 {
        let phase = (anim_time * 0.22 + k as f32 * 0.29 + remnant_unit(r.seed, 400 + k)).fract();
        let p = ground
            + Vec2::new(
                (remnant_unit(r.seed, 404 + k) - 0.5) * radius * 1.6,
                -phase * radius * 0.9,
            );
        painter.circle_filled(
            p,
            (1.0 + phase * 1.2).max(1.0),
            Color32::from_rgba_unmultiplied(184, 192, 118, (60.0 * (1.0 - phase)) as u8),
        );
    }

    if lod.draws_labels() {
        painter.text(
            Pos2::new(ground.x, pole_top.y - 3.0),
            egui::Align2::CENTER_BOTTOM,
            format!("plague Â· {}", r.text()),
            egui::FontId::proportional(10.0),
            Color32::from_rgb(224, 196, 96),
        );
    }
}

// ---------------------------------------------------------------------------
// Temporary bridge from today's simulation
// ---------------------------------------------------------------------------

/// Derive only remains the simulation can already prove. Everything else is
/// left for `sim::remnants` and the final integration.
///
/// Today this surfaces:
/// * active trade caravans as migrant cohorts (real x/y, velocity heading),
/// * volcano/meteor disasters as fresh ruins,
/// * hazard incidents with a pathogen as plague markers,
/// * destructive incidents as ruins, their casualties as graves and their
///   displaced people as abandoned belongings.
///
/// A fresh world with none of those returns an empty vector: no decorative
/// remains are invented.
pub fn derive_remnants_from_existing(sim: &Simulation) -> Vec<Remnant> {
    let mut out: Vec<Remnant> = Vec::with_capacity(16);

    for c in sim.civ.caravans.iter().take(12) {
        if !c.x.is_finite() || !c.y.is_finite() {
            continue;
        }
        let mut r = Remnant::new(RemnantKind::MigrantCohort, c.x, c.y);
        r.seed = c.id;
        r.count = 0; // crew size is not tracked; renderer uses 4 walkers
        r.heading = c.vy.atan2(c.vx);
        r.footprint = (2.0, 0.9);
        r.label = format!("{} â†’ {}", c.from_name, c.to_name);
        out.push(r);
    }

    for d in sim.hazards.disasters.iter().take(8) {
        if !matches!(
            d.kind,
            crate::sim::hazards::DisasterKind::Volcano | crate::sim::hazards::DisasterKind::Meteor
        ) {
            continue;
        }
        let mut r = Remnant::new(RemnantKind::Ruin, d.x, d.y);
        r.footprint = (
            (d.radius * 1.2).clamp(1.5, 5.0),
            (d.radius * 0.9).clamp(1.2, 4.0),
        );
        r.label = d.kind.name().to_string();
        // Still active, so smoke/ash wisps read as "just destroyed".
        r.age_years = 0.0;
        out.push(r);
    }

    for inc in sim.hazards.incidents.iter().take(24) {
        let elapsed_days = (inc.total_days - inc.remaining_days).max(0.0);
        let age_years = elapsed_days / 365.0;

        if let Some(pathogen_id) = inc.pathogen_id {
            let strain = sim
                .hazards
                .strains
                .iter()
                .find(|s| s.id == pathogen_id);
            let mut r = Remnant::new(RemnantKind::PlagueMarker, inc.x, inc.y);
            r.seed = inc.id;
            r.footprint = (
                inc.radius.clamp(0.9, 3.0),
                (inc.radius * 0.7).clamp(0.7, 2.2),
            );
            r.age_years = age_years;
            r.count = inc.casualties.min(u32::MAX as u64) as u32;
            r.label = strain
                .map(|s| s.name.clone())
                .unwrap_or_else(|| "outbreak".to_string());
            out.push(r);
        }

        if incident_leaves_ruin(inc.kind) {
            let mut r = Remnant::new(RemnantKind::Ruin, inc.x, inc.y);
            r.seed = inc.id.wrapping_add(0x51ED);
            r.footprint = (
                (inc.radius * 1.4).clamp(1.2, 5.0),
                (inc.radius * 1.0).clamp(1.0, 4.0),
            );
            r.age_years = age_years;
            r.count = inc.casualties.min(u32::MAX as u64) as u32;
            r.label = inc.kind.name().to_string();
            out.push(r);
        }

        if inc.casualties > 0 {
            let (gx, gy) = nudge(inc.x, inc.y, inc.id, 0xBEEF, 1.1);
            let mut r = Remnant::new(RemnantKind::Grave, gx, gy);
            r.seed = inc.id.wrapping_add(0xA11E);
            r.footprint = (0.9, 0.6);
            r.age_years = age_years;
            r.count = inc.casualties.min(999) as u32;
            r.label = format!("{} dead", inc.kind.name());
            out.push(r);
        }

        if inc.displaced > 0 {
            let (bx, by) = nudge(inc.x, inc.y, inc.id, 0xF00D, 1.6);
            let mut r = Remnant::new(RemnantKind::Bundle, bx, by);
            r.seed = inc.id.wrapping_add(0xB0B);
            r.footprint = (1.3, 0.8);
            r.age_years = age_years;
            r.count = inc.displaced.min(99) as u32;
            r.label = "abandoned belongings".to_string();
            out.push(r);
        }
    }

    out.truncate(MAX_DERIVED_REMNANTS);
    out
}

fn incident_leaves_ruin(kind: crate::sim::hazards::IncidentKind) -> bool {
    use crate::sim::hazards::IncidentKind;
    kind.is_man_made()
        || matches!(
            kind,
            IncidentKind::Wildfire
                | IncidentKind::Storm
                | IncidentKind::NuclearFallout
        )
}

/// Deterministic offset around an incident so its ruin, grave and bundle do
/// not stack on exactly the same pixel.
fn nudge(x: f32, y: f32, seed: u32, salt: u32, tiles: f32) -> (f32, f32) {
    let angle = remnant_unit(seed, salt) * std::f32::consts::TAU;
    (
        (x + angle.cos() * tiles).clamp(1.0, (GRID_W - 2) as f32),
        (y + angle.sin() * tiles * 0.6).clamp(1.0, (GRID_H - 2) as f32),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::civilization::TileRect;
    use crate::sim::power_grid::{BuildingPower, PowerGrid, TribePower};
    use crate::ui::pixel_sprites::SpriteFrame;

    #[test]
    fn courtship_never_draws_across_the_toroidal_seam() {
        let dx = wrap_tile_dx(5.0 - 1270.0);
        assert!((dx - 15.0).abs() < 1e-4, "shortest dx was {dx}");
        assert!(wrap_tile_dx(-15.0).abs() <= GRID_W as f32 * 0.5);
    }

    #[test]
    fn selection_ground_ring_is_flat_closed_and_finite() {
        let pts = ground_ellipse_points(Pos2::new(10.0, 20.0), 8.0, 3.0);
        assert_eq!(pts.len(), 29);
        assert_eq!(pts.first(), pts.last(), "ground ring must be closed");
        let min_x = pts.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
        let max_x = pts.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max);
        let min_y = pts.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
        let max_y = pts.iter().map(|p| p.y).fold(f32::NEG_INFINITY, f32::max);
        assert!((max_x - min_x - 16.0).abs() < 0.01);
        assert!((max_y - min_y - 6.0).abs() < 0.01);
        assert!(pts.iter().all(|p| p.x.is_finite() && p.y.is_finite()));
    }

    #[test]
    fn flame_params_are_deterministic_and_bounded() {
        // Same inputs must always produce the same shape (replay-safe).
        for idx in 0..64u32 {
            let a = flame_params(idx, 0.75, 0.6, 0.4, 12.5);
            let b = flame_params(idx, 0.75, 0.6, 0.4, 12.5);
            assert_eq!(a, b, "flame params must be deterministic for tile {idx}");
            assert!(a.tongues > 0, "a burning tile always has tongues");
            assert!((2..=4).contains(&a.tongues), "tongues 2..=4, got {}", a.tongues);
            assert!(a.embers <= 6);
            assert!(a.smoke_puffs <= 5);
            assert!(a.height_tiles > 0.0 && a.height_tiles <= 2.6);
            assert!(a.width_tiles > 0.0 && a.width_tiles <= 1.0);
            assert!(a.glow_tiles > 0.0 && a.glow_tiles <= 2.0);
            assert!((-0.85..=0.85).contains(&a.lean));
            assert!((0.0..=1.0).contains(&a.flicker));
            // Flicker moves over time but never changes the bounds.
            let later = flame_params(idx, 0.75, 0.6, 0.4, 12.5 + 0.37);
            assert!(later.height_tiles <= 2.6 && later.width_tiles <= 1.0);
        }
        // Dead or invalid fire collapses to a no-op so nothing is drawn.
        assert_eq!(flame_params(7, 0.0, 1.0, 0.5, 3.0), FlameParams::NONE);
        assert_eq!(flame_params(7, f32::NAN, 1.0, 0.5, 3.0), FlameParams::NONE);
        let clamped = flame_params(7, 9.0, 9.0, -9.0, 3.0);
        assert_eq!(clamped.intensity, 1.0);
        assert_eq!(clamped.fuel, 1.0);
        assert!((-0.85..=0.85).contains(&clamped.lean));
    }

    #[test]
    fn flame_size_scales_with_intensity_fuel_zoom_and_lod() {
        // Intensity: a roaring fire is taller/wider than a smouldering one.
        let low = flame_params(11, 0.2, 0.7, 0.0, 4.0);
        let high = flame_params(11, 1.0, 0.7, 0.0, 4.0);
        assert!(high.height_tiles > low.height_tiles);
        assert!(high.width_tiles > low.width_tiles);
        assert!(high.glow_tiles > low.glow_tiles);

        // Fuel: grass fire (low fuel) stays small, forest fire (high) grows.
        let grass = flame_params(11, 0.9, 0.05, 0.0, 4.0);
        let forest = flame_params(11, 0.9, 1.0, 0.0, 4.0);
        assert!(forest.height_tiles > grass.height_tiles * 1.4);
        assert!(grass.smoke_puffs == 0);
        assert!(forest.smoke_puffs >= 2);

        // Zoom: pixel height is linear in zoom for a fixed tile.
        let p = flame_params(11, 0.8, 0.8, 0.3, 4.0);
        let h4 = p.height_tiles * 4.0;
        let h8 = p.height_tiles * 8.0;
        assert!((h8 - h4 * 2.0).abs() < 0.001);
        assert!(h8 > h4);

        // LOD: below the flame threshold the pass switches to a compact marker.
        let marker = fire_marker_px(2.0, 1.0);
        assert!(marker >= 0.7 && marker <= 5.5);
        assert!(fire_marker_px(3.0, 0.3) < fire_marker_px(3.0, 1.0));
        assert!(FIRE_FLAME_MIN_ZOOM > 0.0);
        assert!(FIRE_FLAME_MIN_ZOOM < FIRE_SHIMMER_MIN_ZOOM);
        // Caps are ordered and finite so the pass can never explode.
        assert_eq!(FIRE_TILE_CAP, 600);
        assert!(FIRE_EMBER_CAP < FIRE_TILE_CAP);
        assert!(FIRE_SMOKE_CAP < FIRE_TILE_CAP);
        assert!(FIRE_SHIMMER_TILE_CAP < FIRE_TILE_CAP);
    }

    #[test]
    fn weather_particle_budget_is_capped_and_drops_at_far_zoom() {
        assert_eq!(weather_particle_budget(f32::NAN), 0);
        assert_eq!(weather_particle_budget(0.05), 0);
        assert_eq!(weather_particle_budget(WEATHER_MIN_PARTICLE_ZOOM), 0);
        let far = weather_particle_budget(0.4);
        let mid = weather_particle_budget(1.2);
        let near = weather_particle_budget(4.0);
        assert!(far > 0 && far < mid && mid <= near);
        assert_eq!(near, WEATHER_PARTICLE_CAP);
        for z in [0.13, 0.2, 0.75, 2.5, 10.0, 1_000.0] {
            assert!(weather_particle_budget(z) <= WEATHER_PARTICLE_CAP);
        }
        // Ground response also has a hard area cap and uses fewer cells far out.
        let (fc, fr) = weather_ground_grid(0.3);
        let (nc, nr) = weather_ground_grid(5.0);
        assert!(fc * fr <= WEATHER_GROUND_CELL_CAP);
        assert!(nc * nr <= WEATHER_GROUND_CELL_CAP);
        assert!(fc * fr < nc * nr);
    }

    #[test]
    fn weather_particle_plan_and_positions_are_capped_and_deterministic() {
        // Hostile intensities must never exceed the hard frame budget.
        for (rain, snow, fog) in [
            (1.0, 1.0, 1.0),
            (9.0, 9.0, 9.0),
            (f32::NAN, f32::INFINITY, -1.0),
            (0.0, 0.0, 0.0),
        ] {
            let (r, s, f) = weather_particle_counts(WEATHER_PARTICLE_CAP, rain, snow, fog);
            assert!(
                r + s + f <= WEATHER_PARTICLE_CAP,
                "plan over cap: {} + {} + {}",
                r,
                s,
                f
            );
        }
        let (r, s, f) = weather_particle_counts(
            WEATHER_PARTICLE_CAP,
            1.0,
            1.0,
            1.0,
        );
        assert_eq!(r + s + f, WEATHER_PARTICLE_CAP);
        assert_eq!(r, s, "rain and snow split evenly at equal intensity");

        let rect = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(400.0, 200.0));
        let p = weather_particle_pos(17, WEATHER_RAIN_SEED, 3.25, rect, 0.85);
        let q = weather_particle_pos(17, WEATHER_RAIN_SEED, 3.25, rect, 0.85);
        assert_eq!(p, q, "same inputs must produce the same particle");
        let other = weather_particle_pos(17, WEATHER_SNOW_SEED, 3.25, rect, 0.85);
        assert_ne!(p, other, "different layers must not overlap exactly");
        assert!(rect.contains(p) && rect.contains(other));
        let nan = weather_particle_pos(3, WEATHER_FOG_SEED, f32::NAN, rect, f32::NAN);
        assert!(nan.x.is_finite() && nan.y.is_finite());
        assert!(rect.contains(nan));
    }

    #[test]
    fn weather_ground_response_is_bounded_and_finite() {
        for (soil, rain) in [(0.0, 0.0), (0.5, 0.4), (1.0, 1.0), (f32::NAN, 2.0)] {
            assert!(weather_wet_alpha(soil, rain) <= 34);
        }
        for temp in [-40.0, -5.0, 0.0, 1.5, 20.0, f32::NAN] {
            assert!(weather_snow_alpha(temp, 1.0) <= 92);
        }
        for (soil, pressure) in [(0.0, 0.0), (0.2, 0.8), (1.0, 1.0), (f32::NAN, f32::NAN)] {
            assert!(weather_drought_alpha(soil, pressure) <= 44);
        }
        for water in [-1.0, 0.0, 0.2, 1.0, f32::NAN] {
            assert!(weather_flood_alpha(water) <= 112);
        }
        for (soil, storm, temp) in [
            (0.0, 0.0, 12.0),
            (1.0, 1.0, 12.0),
            (1.0, 1.0, -30.0),
            (f32::NAN, f32::NAN, f32::NAN),
        ] {
            let fog = weather_fog_density(soil, storm, temp);
            assert!((0.0..=1.0).contains(&fog) && fog.is_finite());
        }
        assert_eq!(weather_wet_alpha(f32::NAN, f32::NAN), 0);
        assert_eq!(weather_flood_alpha(f32::NAN), 0);
        assert_eq!(weather_fog_density(1.0, 1.0, f32::NAN), 0.0);
    }

    #[test]
    fn night_glow_is_stronger_at_night_and_bounded() {
        assert!(night_glow_weight(1.0) > night_glow_weight(0.0));
        assert!(night_glow_weight(0.0) > 0.0, "fire still glows in daylight");
        for n in [-2.0, 0.0, 0.5, 1.0, 4.0] {
            let w = night_glow_weight(n);
            assert!((0.45..=1.3).contains(&w), "weight {w} out of bounds for {n}");
        }
        // The public hook clamps writes so a bad caller cannot blow up glow.
        assert!((0.0..=1.0).contains(&fire_night_factor()));
    }

    #[test]
    fn street_lamp_glow_is_night_only_and_bounded() {
        assert_eq!(street_lamp_glow_radius(20.0, 0.0), 0.0);
        assert_eq!(street_lamp_glow_radius(20.0, LAMP_NIGHT_MIN * 0.5), 0.0);
        assert!(street_lamp_glow_radius(20.0, 1.0) > street_lamp_glow_radius(20.0, 0.3));
        for zoom in [0.5, 1.0, 2.5, 20.0, 400.0] {
            for night in [0.0, 0.15, 0.5, 1.0] {
                let r = street_lamp_glow_radius(zoom, night);
                assert!(r.is_finite() && (0.0..=STREET_LAMP_GLOW_MAX_PX).contains(&r));
            }
        }
        // A very close camera cannot turn one lamp into a screen-wide wash.
        assert_eq!(
            street_lamp_glow_radius(10_000.0, 1.0),
            STREET_LAMP_GLOW_MAX_PX
        );
        assert_eq!(street_lamp_glow_radius(f32::NAN, 1.0), 0.0);
        assert_eq!(street_lamp_glow_radius(10.0, f32::NAN), 0.0);
        // The global pass cap is a hard, documented bound.
        assert!(STREET_LAMP_MAX_DRAWS >= 24 && STREET_LAMP_MAX_DRAWS <= 128);
    }

    #[test]
    fn scorch_memory_fades_and_stays_bounded() {
        let mut field = ScorchField::default();
        field.observe(123, 10.0);
        assert!(field.char_amount(123, 10.0) > 0.8);
        assert_eq!(field.char_amount(124, 10.0), 0.0);
        // Fades monotonically over the memory window, then disappears.
        let mid = field.char_amount(123, 10.0 + SCORCH_FADE_SECONDS * 0.5);
        let late = field.char_amount(123, 10.0 + SCORCH_FADE_SECONDS * 0.9);
        assert!(mid < 0.8 && mid > late);
        assert_eq!(field.char_amount(123, 10.0 + SCORCH_FADE_SECONDS + 1.0), 0.0);
        field.prune(10.0 + SCORCH_FADE_SECONDS + 1.0);
        assert!(field.is_empty());

        // Hard cap: feeding far more tiles than the budget never overflows it.
        for i in 0..(SCORCH_TILE_CAP as u32 * 2) {
            field.observe(i, 100.0 + (i as f32) * 0.001);
        }
        assert!(field.len() <= SCORCH_TILE_CAP);
        field.prune(100.0 + SCORCH_FADE_SECONDS * 2.0);
        assert!(field.len() <= SCORCH_TILE_CAP);
    }

    #[test]
    fn bridge_geometry_is_deterministic_and_scales_with_zoom() {
        use crate::sim::planet::{BridgeSpan, CrossingKind, RoadSurface, GRID_H, GRID_W};
        let span = BridgeSpan {
            ax: 100.0,
            ay: 80.0,
            bx: 108.0,
            by: 80.0,
            kind: CrossingKind::SteelBridge,
            surface: RoadSurface::Paved as u8,
        };
        let map = Rect::from_min_size(
            Pos2::ZERO,
            Vec2::new(GRID_W as f32 * 2.0, GRID_H as f32 * 2.0),
        );
        let a = bridge_screen_geometry(&span, map, 2.0);
        let b = bridge_screen_geometry(&span, map, 2.0);
        assert_eq!(a, b, "bridge geometry must be frame-deterministic");
        assert!(a.piers.len() <= 24, "pier count must stay bounded");
        assert!((a.a.x - 200.0).abs() < 1e-4);
        assert!((a.a.y - 160.0).abs() < 1e-4);

        let zoomed = bridge_screen_geometry(&span, map, 4.0);
        assert!((zoomed.half_width - a.half_width * 2.0).abs() < 1e-3);
        assert!((zoomed.deck[0].y - a.deck[0].y * 2.0).abs() < 1e-2);
        assert!((zoomed.length_tiles - 8.0).abs() < 1e-3);

        // A span drawn across the wrap seam still produces a short deck, not a
        // diagonal across the whole map.
        let seam = BridgeSpan {
            ax: 1279.0,
            bx: 2.0,
            ..span
        };
        let g = bridge_screen_geometry(&seam, map, 2.0);
        assert!(g.length_tiles < 6.0, "seam span length {}", g.length_tiles);
    }

    #[test]
    fn bridge_approaches_join_roads_on_both_banks() {
        use crate::sim::planet::{BridgeSpan, CrossingKind, RoadSurface, GRID_H, GRID_W};
        let map = Rect::from_min_size(
            Pos2::ZERO,
            Vec2::new(GRID_W as f32 * 2.0, GRID_H as f32 * 2.0),
        );
        for surface in RoadSurface::ALL {
            for kind in [
                CrossingKind::Ford,
                CrossingKind::LogBridge,
                CrossingKind::StoneBridge,
                CrossingKind::SteelBridge,
            ] {
                let span = BridgeSpan {
                    ax: 100.0,
                    ay: 80.0,
                    bx: 108.0,
                    by: 80.0,
                    kind,
                    surface: surface as u8,
                };
                let g = bridge_screen_geometry(&span, map, 2.0);
                assert_eq!(g.approach_a.len(), 4);
                assert_eq!(g.approach_b.len(), 4);
                assert!(g.approach_len_px > 0.0);
                // The near edge of each apron is exactly the matching deck
                // edge: no gap, no overlap flicker.
                assert!((g.approach_a[0] - g.deck[0]).length() < 1e-5);
                assert!((g.approach_a[3] - g.deck[1]).length() < 1e-5);
                assert!((g.approach_b[0] - g.deck[3]).length() < 1e-5);
                assert!((g.approach_b[3] - g.deck[2]).length() < 1e-5);

                // A-side extends away from the span, B-side toward the far
                // bank. Both are finite and inside a sane local bound.
                let ca = g.approach_a[1] + (g.approach_a[2] - g.approach_a[1]) * 0.5;
                let cb = g.approach_b[1] + (g.approach_b[2] - g.approach_b[1]) * 0.5;
                assert!((ca - g.a).dot(g.dir) < -0.1);
                assert!((cb - g.b).dot(g.dir) > 0.1);
                assert!(g
                    .approach_a
                    .iter()
                    .chain(g.approach_b.iter())
                    .all(|p| p.x.is_finite()
                        && p.y.is_finite()
                        && (p.x - g.a.x).abs() < 200.0
                        && (p.y - g.a.y).abs() < 200.0));

                // Flare keeps the apron at least as wide as the deck and
                // comfortably narrower than a whole road corridor.
                let near = (g.approach_a[0] - g.approach_a[3]).length();
                let far = (g.approach_a[1] - g.approach_a[2]).length();
                assert!(far >= near);
                assert!(far <= near * 2.0);
            }
        }

        // Aprons scale with zoom just like the deck.
        let span = BridgeSpan {
            ax: 100.0,
            ay: 80.0,
            bx: 108.0,
            by: 80.0,
            kind: CrossingKind::StoneBridge,
            surface: RoadSurface::Paved as u8,
        };
        let base = bridge_screen_geometry(&span, map, 2.0);
        let zoomed = bridge_screen_geometry(&span, map, 4.0);
        assert!((zoomed.approach_len_px - base.approach_len_px * 2.0).abs() < 1e-3);
    }

    #[test]
    fn construction_crop_anchors_to_foundation() {
        let full = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(32.0, 32.0));
        let dst = bottom_anchored_rect(full, 0.5);
        assert!((dst.top() - 16.0).abs() < 0.01);
        assert!((dst.bottom() - 32.0).abs() < 0.01);
        let uv = Rect::from_min_max(Pos2::new(0.25, 0.25), Pos2::new(0.75, 0.75));
        let cropped = bottom_crop(uv, 0.5);
        assert!((cropped.top() - 0.5).abs() < 0.001);
        assert!((cropped.bottom() - 0.75).abs() < 0.001);
    }

    fn assert_same_layers(a: &[HumanoidLayer], b: &[HumanoidLayer]) {
        assert_eq!(a.len(), b.len(), "layer count differs");
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.kind, y.kind);
            assert_eq!(x.uv, y.uv, "uv differs for {:?}", x.kind);
            assert_eq!(x.tint, y.tint, "tint differs for {:?}", x.kind);
            assert_eq!(x.texture.id(), y.texture.id());
        }
    }

    #[test]
    fn portrait_layers_equal_world_layers_for_the_same_snapshot() {
        use crate::sim::planet::Planet;
        use crate::ui::outfit_variants::{ClimateBand, DisasterOverlay};

        let ctx = egui::Context::default();
        let atlas = SpriteAtlas::build(&ctx);
        let planet = Planet::generate(21);
        let beings = BeingsWorld::new(21, &planet, 8);
        assert!(beings.len() > 0, "test needs at least one citizen");
        let i = 0;
        let snap = beings
            .snapshot_by_id(beings.ids[i])
            .expect("snapshot for first citizen");
        let env = OutfitEnvironment {
            climate: ClimateBand::Cold,
            season: Season::Winter,
            disaster: DisasterOverlay::FloodMud,
        };
        let view = PoseView::new(
            CitizenPose::Walk,
            snap.walk_frame,
            Facing4::South,
            0,
        );
        let world = being_layers(&atlas, &beings, i, view, env);
        let portrait = crate::ui::inspector_panels::snapshot_layers(&atlas, &snap, view, env);
        assert_same_layers(&portrait, &world);
        // And both stay identical when the call is repeated (no per-frame RNG).
        let portrait_again =
            crate::ui::inspector_panels::snapshot_layers(&atlas, &snap, view, env);
        assert_same_layers(&portrait, &portrait_again);
    }

    #[test]
    fn walk_frame_only_changes_pose_never_garment_or_disaster() {
        use crate::sim::planet::Planet;
        use crate::ui::outfit_variants::{ClimateBand, DisasterOverlay};

        let ctx = egui::Context::default();
        let atlas = SpriteAtlas::build(&ctx);
        let planet = Planet::generate(22);
        let beings = BeingsWorld::new(22, &planet, 8);
        let i = 0;
        let env = OutfitEnvironment {
            climate: ClimateBand::Tropical,
            season: Season::Summer,
            disaster: DisasterOverlay::SootAsh,
        };
        let view = |frame: u8| PoseView::new(CitizenPose::Walk, frame, Facing4::South, 0);
        let a = being_layers(&atlas, &beings, i, view(0), env);
        for frame in 1..HUMAN_WALK_FRAMES {
            let b = being_layers(&atlas, &beings, i, view(frame as u8), env);
            for kind in [
                HumanoidLayerKind::Garment,
                HumanoidLayerKind::Head,
                HumanoidLayerKind::Headwear,
                HumanoidLayerKind::Disaster,
            ] {
                let la = a.iter().find(|l| l.kind == kind).expect("layer a");
                let lb = b.iter().find(|l| l.kind == kind).expect("layer b");
                assert_eq!(la.uv, lb.uv, "{kind:?} changed with walk frame {frame}");
                assert_eq!(
                    la.tint, lb.tint,
                    "{kind:?} tint changed with walk frame {frame}"
                );
            }
            // Body and carried tool are the animated layers, so every frame
            // must select a different packed cell.
            for kind in [HumanoidLayerKind::Body, HumanoidLayerKind::Tool] {
                let la = a.iter().find(|l| l.kind == kind).expect("layer a");
                let lb = b.iter().find(|l| l.kind == kind).expect("layer b");
                assert_ne!(la.uv, lb.uv, "{kind:?} did not animate on frame {frame}");
            }
        }
    }

    #[test]
    fn every_pose_and_facing_produces_finite_layers_and_an_authored_head() {
        use crate::sim::planet::Planet;
        use crate::ui::outfit_variants::{ClimateBand, DisasterOverlay};

        let ctx = egui::Context::default();
        let atlas = SpriteAtlas::build(&ctx);
        let planet = Planet::generate(23);
        let beings = BeingsWorld::new(23, &planet, 8);
        let i = 0;
        let env = OutfitEnvironment {
            climate: ClimateBand::Temperate,
            season: Season::Spring,
            disaster: DisasterOverlay::Clean,
        };
        let mut head_uvs = [None; 4];
        for pose in CitizenPose::ALL {
            for facing in Facing4::ALL {
                for frame in 0..4u8 {
                    for phase in 0..2u8 {
                        let view = PoseView::new(pose, frame, facing, phase);
                        let layers = being_layers(&atlas, &beings, i, view, env);
                        assert!(layers.len() >= 4, "{pose:?}/{facing:?} lost layers");
                        for layer in &layers {
                            assert!(layer.uv.min.x.is_finite() && layer.uv.min.y.is_finite());
                            assert!(layer.uv.max.x.is_finite() && layer.uv.max.y.is_finite());
                            assert!(layer.uv.min.x >= 0.0 && layer.uv.max.x <= 1.0);
                            assert!(layer.uv.min.y >= 0.0 && layer.uv.max.y <= 1.0);
                            assert!(layer.offset.x.is_finite() && layer.offset.y.is_finite());
                            assert!(layer.offset.x.abs() <= 2.0);
                            assert!(layer.offset.y.abs() <= 5.0);
                        }
                        let head = layers
                            .iter()
                            .find(|l| l.kind == HumanoidLayerKind::Head)
                            .expect("head layer");
                        if matches!(pose, CitizenPose::Idle)
                            && frame == 0
                            && phase == 0
                        {
                            head_uvs[match facing {
                                Facing4::East => 0,
                                Facing4::South => 1,
                                Facing4::West => 2,
                                Facing4::North => 3,
                            }] = Some(head.uv);
                        }
                    }
                }
            }
        }
        // Front, back and both profiles must sample different authored skull
        // cells: north can no longer be the front face under tinted hair.
        let [east, south, west, north] = head_uvs;
        let east = east.expect("east head");
        let south = south.expect("south head");
        let west = west.expect("west head");
        let north = north.expect("north head");
        assert_ne!(south, north, "north still samples the front skull");
        assert_ne!(south, east, "east did not move to the profile skull");
        assert_eq!(east, west, "both profiles share the authored side skull");

        // Gesture props never float: carry/birth/death hide the hand tool and
        // the profile carry adds the crate prop instead.
        for (pose, facing) in [
            (CitizenPose::Carry, Facing4::South),
            (CitizenPose::Carry, Facing4::East),
            (CitizenPose::Birth, Facing4::South),
            (CitizenPose::Death, Facing4::North),
        ] {
            let view = PoseView::new(pose, 0, facing, 0);
            let layers = being_layers(&atlas, &beings, i, view, env);
            assert!(
                !layers.iter().any(|l| l.kind == HumanoidLayerKind::Tool),
                "{pose:?}/{facing:?} kept a floating tool"
            );
        }
        let profile_carry = being_layers(
            &atlas,
            &beings,
            i,
            PoseView::new(CitizenPose::Carry, 0, Facing4::East, 0),
            env,
        );
        assert!(
            profile_carry
                .iter()
                .any(|l| l.kind == HumanoidLayerKind::Prop),
            "profile carry lost its crate"
        );

        // Death drops the head onto the collapsed shoulders; a kiss leans it
        // toward the partner.
        let death = being_layers(
            &atlas,
            &beings,
            i,
            PoseView::new(CitizenPose::Death, 0, Facing4::South, 0),
            env,
        );
        let death_head = death
            .iter()
            .find(|l| l.kind == HumanoidLayerKind::Head)
            .expect("death head");
        assert!(death_head.offset.y >= 3.0);
        let kiss = being_layers(
            &atlas,
            &beings,
            i,
            PoseView::new(CitizenPose::Court, 0, Facing4::East, 1),
            env,
        );
        let kiss_head = kiss
            .iter()
            .find(|l| l.kind == HumanoidLayerKind::Head)
            .expect("kiss head");
        assert!(kiss_head.offset.x > 0.0 && kiss_head.offset.y > 0.0);
    }

    #[test]
    fn walk_phase_quantization_is_deterministic_and_covers_four_frames() {
        use std::f32::consts::TAU;
        assert_eq!(walk_frame_from_phase(0.0), 0);
        assert_eq!(walk_frame_from_phase(TAU * 0.26), 1);
        assert_eq!(walk_frame_from_phase(TAU * 0.51), 2);
        assert_eq!(walk_frame_from_phase(TAU * 0.76), 3);
        assert_eq!(walk_frame_from_phase(TAU), 0);
        assert_eq!(walk_frame_from_phase(-TAU * 0.25), 3);
        assert_eq!(walk_frame_from_phase(f32::NAN), 0);
        for step in 0..400 {
            let phase = step as f32 * 0.037;
            let a = walk_frame_from_phase(phase);
            let b = walk_frame_from_phase(phase);
            assert_eq!(a, b, "phase quantization must be deterministic");
            assert!((a as usize) < HUMAN_WALK_FRAMES);
        }
    }

    #[test]
    fn animal_walk_frames_are_deterministic_and_hysteretic() {
        use std::f32::consts::TAU;
        let quarter = TAU * 0.25;

        // Idle animals hold the rest pose and breathe via the render bob.
        for prev in 0..4 {
            assert_eq!(animal_walk_frame(prev, false, 1.3), 0);
            assert_eq!(animal_walk_frame(prev, false, f32::NAN), 0);
        }

        // A moving animal visits all four poses, deterministically.
        for i in 0..4u32 {
            let phase = i as f32 * quarter + quarter * 0.2;
            assert_eq!(animal_walk_frame(0, true, phase), i as u8);
            assert_eq!(
                animal_walk_frame(0, true, phase),
                animal_walk_frame(0, true, phase)
            );
        }
        for step in 0..400 {
            let phase = step as f32 * 0.037;
            assert_eq!(
                animal_walk_frame(2, true, phase),
                animal_walk_frame(2, true, phase)
            );
        }

        // Hysteresis: a frame that just crossed a quarter boundary holds the
        // previous pose until the cycle is clearly committed.
        assert_eq!(animal_walk_frame(0, true, quarter + quarter * 0.01), 0);
        assert_eq!(animal_walk_frame(0, true, quarter + quarter * 0.20), 1);
        assert_eq!(animal_walk_frame(2, true, quarter * 2.0 + quarter * 0.01), 2);
        assert_eq!(animal_walk_frame(2, true, quarter * 2.0 + quarter * 0.20), 2);

        // Negative / wrapped phases cannot panic or leave the four-frame range.
        for step in -400..400 {
            let phase = step as f32 * 0.083;
            assert!((animal_walk_frame(3, true, phase) as usize) < 4);
        }
        assert_eq!(animal_walk_frame(3, true, f32::NAN), 0);
    }

    #[test]
    fn animal_states_hold_alert_graze_and_flight_inside_four_frames() {
        use std::f32::consts::TAU;
        assert_eq!(animal_pose_frame(0, false, 0.0, FaunaState::Hunting), 2);
        assert_eq!(animal_pose_frame(1, false, 1.0, FaunaState::Foraging), 0);
        assert_eq!(animal_pose_frame(3, false, 0.4, FaunaState::Herding), 0);
        let fleeing = animal_pose_frame(0, true, TAU * 0.3, FaunaState::Fleeing);
        assert!(fleeing < 4);
        let soaring = animal_pose_frame(0, false, TAU * 0.3, FaunaState::Soaring);
        assert_eq!(soaring, animal_walk_frame(0, true, TAU * 0.3));
        assert_eq!(
            animal_pose_frame(0, true, 0.2, FaunaState::Wandering),
            animal_walk_frame(0, true, 0.2)
        );
    }

    #[test]
    fn wildlife_pose_matrix_has_finite_uvs_and_grounded_feet() {
        use crate::ui::pixel_sprites::{
            wildlife_pose_frame_index, WILDLIFE_POSE_FRAMES, WILDLIFE_POSE_SHEET_FRAMES,
        };
        let ctx = egui::Context::default();
        let atlas = SpriteAtlas::build(&ctx);
        let ground = Pos2::new(640.0, 360.0);
        let zoom = 7.5;
        for &sp in &Species::ALL {
            for pose in WildlifePose::ALL {
                for frame in 0..WILDLIFE_POSE_FRAMES {
                    assert!(
                        wildlife_pose_frame_index(sp, pose, frame) < WILDLIFE_POSE_SHEET_FRAMES
                    );
                    let sprite = atlas.wildlife_pose(sp, pose, frame);
                    assert_eq!(
                        sprite.uv,
                        atlas.wildlife_pose(sp, pose, frame).uv,
                        "{sp:?}/{pose:?} UV is not deterministic"
                    );
                    for value in [
                        sprite.uv.left(),
                        sprite.uv.top(),
                        sprite.uv.right(),
                        sprite.uv.bottom(),
                    ] {
                        assert!(
                            value.is_finite() && (0.0..=1.0).contains(&value),
                            "{sp:?}/{pose:?} UV left the sheet: {value}"
                        );
                    }
                    for flip in [false, true] {
                        let uv = oriented_sheet_uv(sprite.uv, flip);
                        assert!(uv.left().is_finite() && uv.right().is_finite());
                        assert!(uv.left() >= 0.0 && uv.right() <= 1.0);
                    }
                    // The same bottom-centre ground rect is used for every
                    // pose, so feet never leave their tile between states.
                    let rect = ground_anchored_rect(
                        ground,
                        sprite_tiles::WILDLIFE,
                        0.0,
                        zoom,
                    );
                    assert!((rect.bottom() - ground.y).abs() < 1e-4);
                    assert!((rect.center().x - ground.x).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn wildlife_draw_budget_stays_bounded_with_pose_sheet() {
        use crate::ui::pixel_sprites::WILDLIFE_POSE_SHEET_FRAMES;
        assert!(WILDLIFE_POSE_SHEET_FRAMES <= 256);
        assert_eq!(agent_draw_cap(3.0, true), FAUNA_DOT_CAP);
        assert_eq!(agent_draw_cap(8.0, true), FAUNA_HARD_CAP);
        assert!(agent_visible_count(10_000, 3.0, true) <= FAUNA_DOT_CAP);
        assert!(agent_visible_count(10_000, 8.0, true) <= FAUNA_HARD_CAP);
        assert!(FAUNA_HARD_CAP <= 160);
    }

    #[test]
    fn climate_overlay_is_deterministic_and_culturally_distinct() {
        let highland = climate_overlay_for(CultureStyle::Highland, 0.8, 3);
        assert_eq!(highland, Some(BuildingOverlay::SnowCap));
        let desert = climate_overlay_for(CultureStyle::Sunstone, 0.2, 3);
        assert_eq!(desert, Some(BuildingOverlay::DustFilm));
        let no_extra = climate_overlay_for(CultureStyle::Timberland, 0.2, 1);
        assert_eq!(no_extra, None);
        assert_eq!(
            climate_overlay_for(CultureStyle::Verdant, 0.2, 4),
            Some(BuildingOverlay::Flowers)
        );
    }

    #[test]
    fn wealth_scores_map_to_expected_bands() {
        assert_eq!(WealthTier::from_tribe_score(0.0), WealthTier::Humble);
        assert_eq!(WealthTier::from_tribe_score(12.0), WealthTier::Comfortable);
        assert_eq!(WealthTier::from_tribe_score(40.0), WealthTier::Wealthy);
        assert_eq!(WealthTier::from_personal_wealth(2.0), WealthTier::Humble);
        assert_eq!(WealthTier::from_personal_wealth(25.0), WealthTier::Wealthy);
    }

    #[test]
    fn layered_humanoid_uvs_come_from_each_packed_cell() {
        let ctx = egui::Context::default();
        let atlas = SpriteAtlas::build(&ctx);
        let sheet = &atlas.humanoid_parts;
        assert_eq!(
            sheet.cols * sheet.cell_w,
            crate::ui::pixel_sprites::HUMAN_SHEET_COLS
                * crate::ui::pixel_sprites::HUMAN_CELL_W
        );
        assert_eq!(
            sheet.rows * sheet.cell_h,
            crate::ui::pixel_sprites::HUMAN_SHEET_ROWS
                * crate::ui::pixel_sprites::HUMAN_CELL_H
        );

        let eras = [
            TechEra::StoneAndFire,
            TechEra::Agriculture,
            TechEra::Metallurgy,
            TechEra::Engineering,
        ];
        let roles = [
            CitizenRole::Forager,
            CitizenRole::Builder,
            CitizenRole::Scholar,
            CitizenRole::Healer,
        ];
        let mut checked = 0usize;
        for era in eras {
            for role in roles {
                for wealth in WealthTier::ALL {
                    for frame in 0..HUMAN_WALK_FRAMES {
                        let body =
                            atlas.humanoid_body(era, CultureStyle::Timberland, role, wealth, frame);
                        let head = atlas.humanoid_head(frame * HUMAN_HEAD_SHAPES);
                        let hair = atlas.humanoid_hair(frame * 3);
                        let tool = atlas.humanoid_tool(era, role, frame % 2 == 0, frame);
                        let mut frames: Vec<&SpriteFrame<'_>> = vec![&body, &head, &hair, &tool];
                        if let Some(hat) = atlas.humanoid_hat(era, role, wealth) {
                            // Hat frames are owned by the atlas; keep the value
                            // alive long enough for the assertion loop.
                            let hat_uv = hat.uv;
                            assert!(hat_uv.width() < 0.05 && hat_uv.height() < 0.1);
                            assert_ne!(hat_uv, UV_NORMAL);
                            checked += 1;
                        }
                        for f in frames.drain(..) {
                            assert!(
                                f.uv.width() > 0.0 && f.uv.width() < 0.05,
                                "layer sampled a horizontal atlas strip instead of one cell: {:?}",
                                f.uv
                            );
                            assert!(
                                f.uv.height() > 0.0 && f.uv.height() < 0.1,
                                "layer sampled a vertical atlas strip instead of one cell: {:?}",
                                f.uv
                            );
                            assert!(
                                f.uv.min.x >= 0.0
                                    && f.uv.min.y >= 0.0
                                    && f.uv.max.x <= 1.0
                                    && f.uv.max.y <= 1.0
                            );
                            assert_ne!(f.uv, UV_NORMAL);
                            assert_eq!(
                                oriented_sheet_uv(f.uv, false),
                                f.uv,
                                "unflipped layers must keep their packed rect"
                            );
                            let flipped = oriented_sheet_uv(f.uv, true);
                            assert!((flipped.min.x - f.uv.max.x).abs() < 1e-6);
                            assert!((flipped.max.x - f.uv.min.x).abs() < 1e-6);
                            assert!((flipped.min.y - f.uv.min.y).abs() < 1e-6);
                            assert!((flipped.max.y - f.uv.max.y).abs() < 1e-6);
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(oriented_sheet_uv(UV_NORMAL, true), UV_FLIP_X);
        assert!(checked > 200);
        assert!(
            LAYERED_HUMANOID_MIN_ZOOM >= 2.8,
            "layering should only take over once sprites are on screen"
        );
    }

    #[test]
    fn layered_mode_starts_after_the_mid_zoom_band() {
        // 6-8 px/tile citizens are 6-11 px tall: the composite is identical at
        // that size and costs one quad instead of four.
        assert!(LAYERED_HUMANOID_MIN_ZOOM >= 8.0);
        assert!(AGENT_LOD_SPRITE_ZOOM < LAYERED_HUMANOID_MIN_ZOOM);
    }

    #[test]
    fn point_in_view_culls_with_a_margin() {
        let view = Rect::from_min_size(Pos2::new(100.0, 100.0), Vec2::new(200.0, 100.0));
        assert!(point_in_view(Pos2::new(200.0, 150.0), view, 0.0));
        assert!(!point_in_view(Pos2::new(99.0, 150.0), view, 0.0));
        assert!(point_in_view(Pos2::new(99.0, 150.0), view, 2.0));
        assert!(!point_in_view(Pos2::new(80.0, 150.0), view, 10.0));
        assert!(point_in_view(Pos2::new(100.0, 100.0), view, 0.0));
        assert!(!point_in_view(Pos2::new(301.0, 150.0), view, 0.0));
    }

    #[test]
    fn agent_lod_aggregates_far_and_caps_close_zoom() {
        let total = 2_000usize;

        // Far zoom: no individual agents at all; settlement markers only.
        assert_eq!(AgentLod::from_zoom(1.0), AgentLod::Aggregate);
        assert_eq!(agent_visible_count(total, 1.0, false), 0);
        assert_eq!(agent_visible_count(total, 1.0, true), 0);

        // Medium zoom: subsampled dots, never above the dot budget.
        assert_eq!(AgentLod::from_zoom(3.0), AgentLod::Markers);
        let humans = agent_visible_count(total, 3.0, false);
        let fauna = agent_visible_count(total, 3.0, true);
        assert!(humans > 0 && humans <= AGENT_DOT_CAP);
        assert!(fauna > 0 && fauna <= FAUNA_DOT_CAP);
        assert_eq!(
            humans,
            agent_visible_count(total, 3.0, false),
            "subsampling must be deterministic"
        );

        // Close zoom: full sprites, still hard-capped for very large worlds.
        assert_eq!(AgentLod::from_zoom(8.0), AgentLod::Sprites);
        assert!(agent_visible_count(total, 8.0, false) <= AGENT_HARD_CAP);
        assert!(agent_visible_count(total, 8.0, true) <= FAUNA_HARD_CAP);

        // Small populations are never dropped.
        assert_eq!(agent_visible_count(25, 8.0, false), 25);
        assert_eq!(agent_visible_count(25, 3.0, false), 25);

        // The cap holds for every size, and the stride never over-draws.
        for n in [1usize, 179, 180, 181, 999, 5_000, 50_000] {
            assert!(agent_visible_count(n, 3.0, false) <= AGENT_DOT_CAP);
            assert!(agent_visible_count(n, 8.0, false) <= AGENT_HARD_CAP);
            assert!(subsample_stride(n, AGENT_HARD_CAP) >= 1);
        }
    }

    #[test]
    fn sprite_sizes_are_in_tiles_and_scale_linearly() {
        // Each entry is (tiles, allowed min/max height in tiles).
        let table = [
            (sprite_tiles::CITIZEN, 0.8, 1.35),
            (sprite_tiles::TREE, 1.5, 2.5),
            (sprite_tiles::WILDLIFE, 0.6, 1.2),
            (sprite_tiles::CARAVAN, 0.8, 1.4),
            (sprite_tiles::COLONIST, 0.6, 1.2),
        ];
        for (tiles, min_t, max_t) in table {
            assert!(
                tiles.y >= min_t && tiles.y <= max_t,
                "height {} tiles outside {}..={}",
                tiles.y,
                min_t,
                max_t
            );
            // Pixel size is exactly tiles * zoom, with no pixel floor/cap.
            for zoom in [2.6f32, 4.0, 8.0, 16.0, 40.0, 120.0, 400.0] {
                let px = sprite_px(tiles, zoom);
                assert!((px.x - tiles.x * zoom).abs() < 1e-4);
                assert!((px.y - tiles.y * zoom).abs() < 1e-4);
                // Doubling the zoom doubles the sprite, at every zoom level.
                let twice = sprite_px(tiles, zoom * 2.0);
                assert!((twice.x - px.x * 2.0).abs() < 1e-3);
                assert!((twice.y - px.y * 2.0).abs() < 1e-3);
            }
        }

        // Above the old fixed pixel caps (~26 px tall) zoom still scales.
        let tall = sprite_px(sprite_tiles::TREE, 200.0);
        assert!(tall.y > 300.0);
    }

    #[test]
    fn sprite_feet_stay_on_the_ground_tile_across_zooms() {
        let map = Rect::from_min_size(Pos2::new(37.0, -11.0), Vec2::new(1280.0, 640.0));
        let tile = Pos2::new(12.5, 30.25);
        for zoom in [1.0f32, 2.6, 4.0, 8.0, 16.0, 40.0, 120.0] {
            let ground = ground_point(map, tile, zoom);
            assert!((ground.x - (map.left() + tile.x * zoom)).abs() < 1e-4);
            assert!((ground.y - (map.top() + tile.y * zoom)).abs() < 1e-4);

            for tiles in [
                sprite_tiles::CITIZEN,
                sprite_tiles::TREE,
                sprite_tiles::WILDLIFE,
                sprite_tiles::CARAVAN,
            ] {
                let rect = ground_anchored_rect(ground, tiles, 0.0, zoom);
                // Bottom edge == ground point: bottom-centre anchoring.
                assert!((rect.bottom() - ground.y).abs() < 1e-4);
                assert!((rect.center().x - ground.x).abs() < 1e-4);
                // Normalise before comparing: at very large zoom the absolute
                // f32 ulp is coarser than 1e-4 px, but the ratio is exact.
                assert!(
                    (rect.height() / zoom - tiles.y).abs() < 1e-4,
                    "zoom={zoom} tiles={tiles:?} height={} expected={}",
                    rect.height(),
                    tiles.y * zoom
                );

                // The 2.5D lift is applied in world units, not pixels.
                let lifted = ground_anchored_rect(ground, tiles, 0.25, zoom);
                assert!((lifted.bottom() - (ground.y - 0.25 * zoom)).abs() < 1e-4);
            }

            // Tile-space convenience must equal the explicit ground point.
            let via_tile = tile_sprite_rect(map, tile, sprite_tiles::TREE, zoom);
            let via_ground = ground_anchored_rect(ground, sprite_tiles::TREE, 0.0, zoom);
            assert!((via_tile.bottom() - via_ground.bottom()).abs() < 1e-4);
            assert!((via_tile.top() - via_ground.top()).abs() < 1e-4);
        }
    }

    #[test]
    fn age_hair_colour_blends_without_overflowing() {
        let c = mix_rgb([20, 30, 40], [210, 210, 220], 0.5);
        assert!((c.r() as i32 - 115).abs() <= 1);
        assert!(mix_rgb([255, 255, 255], [0, 0, 0], 2.0) == Color32::BLACK);
    }

    #[test]
    fn roof_geometry_is_deterministic() {
        let style_a = roof_style_for(
            BuildingKind::House,
            BuildingMaterial::Timber,
            CultureStyle::Timberland,
            WealthTier::Comfortable,
            TechEra::Agriculture,
            77,
        );
        let style_b = roof_style_for(
            BuildingKind::House,
            BuildingMaterial::Timber,
            CultureStyle::Timberland,
            WealthTier::Comfortable,
            TechEra::Agriculture,
            77,
        );
        assert_eq!(style_a, style_b);

        let a = roof_geometry(32.0, 32.0, &style_a);
        let b = roof_geometry(32.0, 32.0, &style_b);
        assert_eq!(a, b);
        assert!(a.facade_depth_px >= 3.0);
        assert!(a.eave_overhang_px > 0.0);
        assert!(a.roof_rise_px > 0.0);
        assert!(a.ridge_inset_px > 0.0);
        assert!(a.side_depth_px > 0.0);
        assert!(a.side_lift_px > 0.0);
    }

    #[test]
    fn roof_pitch_and_colours_vary_with_material_culture_wealth() {
        let thatch = roof_style_for(
            BuildingKind::House,
            BuildingMaterial::Thatch,
            CultureStyle::Timberland,
            WealthTier::Humble,
            TechEra::StoneAndFire,
            1,
        );
        let glass = roof_style_for(
            BuildingKind::House,
            BuildingMaterial::SteelGlass,
            CultureStyle::Timberland,
            WealthTier::Humble,
            TechEra::Aerospace,
            1,
        );
        assert!(thatch.pitch > glass.pitch + 0.15);
        assert_ne!(thatch.roof, glass.roof);

        let highland = roof_style_for(
            BuildingKind::House,
            BuildingMaterial::Timber,
            CultureStyle::Highland,
            WealthTier::Humble,
            TechEra::Agriculture,
            1,
        );
        let sunstone = roof_style_for(
            BuildingKind::House,
            BuildingMaterial::Timber,
            CultureStyle::Sunstone,
            WealthTier::Humble,
            TechEra::Agriculture,
            1,
        );
        assert!(highland.pitch > sunstone.pitch);
        assert_ne!(highland.roof, sunstone.roof);

        let poor = roof_style_for(
            BuildingKind::House,
            BuildingMaterial::Brick,
            CultureStyle::Verdant,
            WealthTier::Humble,
            TechEra::Metallurgy,
            3,
        );
        let rich = roof_style_for(
            BuildingKind::House,
            BuildingMaterial::Brick,
            CultureStyle::Verdant,
            WealthTier::Wealthy,
            TechEra::Metallurgy,
            3,
        );
        assert!(rich.facade_depth > poor.facade_depth);
        assert_ne!(rich.trim, poor.trim);

        let thatch_geo = roof_geometry(32.0, 32.0, &thatch);
        let glass_geo = roof_geometry(32.0, 32.0, &glass);
        assert!(thatch_geo.roof_rise_px > glass_geo.roof_rise_px);
    }

    #[test]
    fn volume_keeps_door_banner_and_roof_inside_visual_bounds() {
        let b = Building::completed(
            7,
            BuildingKind::Estate,
            TileRect::new(10, 10, 3, 3),
            crate::sim::civilization::Orientation::South,
        );
        let style = roof_style_for(
            b.kind,
            BuildingMaterial::Timber,
            CultureStyle::Highland,
            WealthTier::Wealthy,
            TechEra::WritingAndSchools,
            19,
        );
        let rect = Rect::from_center_size(Pos2::new(100.0, 100.0), Vec2::splat(48.0));
        let volume = BuildingVolume::new(rect, style);

        assert!(volume.eave_y < volume.base_y);
        assert!(volume.ridge_y < volume.eave_y);
        assert!(volume.ridge_l.x < volume.ridge_r.x);
        assert!(volume.geom.facade_depth_px >= 3.0);
        assert!(volume.geom.facade_depth_px <= rect.height() * 0.45 + 0.01);
        assert!(volume.geom.roof_rise_px >= 2.0);
        assert!(volume.geom.roof_rise_px <= rect.height() * 0.58 + 0.01);

        let facade = volume.facade();
        let door = volume.door_rect(&b);
        assert!(door.left() >= facade.left() - 0.01);
        assert!(door.right() <= facade.right() + 0.01);
        assert!(door.top() >= facade.top() - 0.01);
        assert!(door.bottom() <= facade.bottom() + 0.01);

        let banner = volume.banner_rect(variant_hash(b.id as u64));
        assert!(banner.left() >= facade.left() - 0.01);
        assert!(banner.right() <= facade.right() + 0.01);
        assert!(banner.top() >= facade.top() - 0.01);
        assert!(banner.bottom() <= facade.bottom() + 0.01);

        let chimney = volume.chimney_rect(variant_hash(b.id as u64));
        assert!(chimney.top() < volume.ridge_y);
        assert!(chimney.center().x >= volume.ridge_l.x);
        assert!(chimney.center().x <= volume.ridge_r.x);

        let expanded = rect.expand2(Vec2::new(rect.width() * 0.22, rect.height() * 0.10));
        for p in volume
            .roof_underlay()
            .iter()
            .chain(volume.south_roof().iter())
            .chain(volume.east_roof().iter())
            .chain(volume.east_facade().iter())
        {
            assert!(
                expanded.contains(*p),
                "roof/facade point escaped bounds: {p:?}"
            );
        }
    }

    #[test]
    fn door_and_banner_stay_inside_every_footprint_and_orientation() {
        let orientations = [
            crate::sim::civilization::Orientation::North,
            crate::sim::civilization::Orientation::South,
            crate::sim::civilization::Orientation::East,
            crate::sim::civilization::Orientation::West,
        ];
        let footprints = [(1, 1), (2, 1), (1, 2), (3, 2), (4, 1), (1, 4), (4, 4)];
        let style = roof_style_for(
            BuildingKind::House,
            BuildingMaterial::Timber,
            CultureStyle::Timberland,
            WealthTier::Comfortable,
            TechEra::Agriculture,
            41,
        );
        for (w, h) in footprints {
            for orientation in orientations {
                let b = Building::completed(
                    9,
                    BuildingKind::House,
                    TileRect::new(5, 5, w, h),
                    orientation,
                );
                let rect = Rect::from_center_size(Pos2::new(64.0, 64.0), Vec2::new(24.0, 30.0));
                let volume = BuildingVolume::new(rect, style);
                let facade = volume.facade();
                let door = volume.door_rect(&b);
                assert!(door.left() >= facade.left() - 0.01);
                assert!(door.right() <= facade.right() + 0.01);
                assert!(door.top() >= facade.top() - 0.01);
                assert!(door.bottom() <= facade.bottom() + 0.01);
                assert!(door.width() >= 2.0);
                assert!(door.height() >= 2.5);

                let banner = volume.banner_rect(variant_hash(b.id as u64));
                assert!(banner.left() >= facade.left() - 0.01);
                assert!(banner.right() <= facade.right() + 0.01);
                assert!(banner.bottom() <= facade.bottom() + 0.01);
                assert!(banner.top() >= facade.top() - 0.01);
            }
        }
    }

    #[test]
    fn multi_tile_visual_size_follows_footprint_aspect() {
        let wide = Building::completed(
            1,
            BuildingKind::Market,
            TileRect::new(4, 4, 4, 1),
            crate::sim::civilization::Orientation::South,
        );
        let tall = Building::completed(
            2,
            BuildingKind::Market,
            TileRect::new(4, 4, 1, 4),
            crate::sim::civilization::Orientation::South,
        );
        let wide_sz = building_visual_size(6.0, &wide);
        let tall_sz = building_visual_size(6.0, &tall);
        assert!(wide_sz.x > tall_sz.x);
        assert!(tall_sz.y > wide_sz.y);
    }

    #[test]
    fn building_pixel_size_scales_linearly_with_zoom() {
        let b = Building::completed(
            1,
            BuildingKind::House,
            TileRect::new(10, 10, 2, 2),
            crate::sim::civilization::Orientation::South,
        );
        let base = building_visual_size(1.0, &b);
        assert!((base.x - 2.0).abs() < 1e-5, "width must be footprint.w");
        assert!(
            (base.y - (2.0 + building_uplift_tiles(&b))).abs() < 1e-5,
            "height must be footprint.h plus the tile-expressed 2.5D rise"
        );

        let zooms = [0.55, 1.0, 2.2, 4.5, 8.0, 16.0, 64.0, 256.0];
        for &zoom in &zooms {
            let sz = building_visual_size(zoom, &b);
            // Pure linear scaling: size(z) == size(1) * z with no clamp.
            assert!((sz.x - base.x * zoom).abs() < 1e-4, "x at {zoom}");
            assert!((sz.y - base.y * zoom).abs() < 1e-4, "y at {zoom}");
        }
    }

    #[test]
    fn building_footprint_is_always_at_least_one_tile() {
        // TileRect normalises zero sizes to one tile; the renderer must keep
        // that guarantee and never produce a sub-tile or clamped rectangle.
        let zero = Building::completed(
            1,
            BuildingKind::Hut,
            TileRect::new(7, 7, 0, 0),
            crate::sim::civilization::Orientation::South,
        );
        assert_eq!(zero.footprint.w, 1);
        assert_eq!(zero.footprint.h, 1);

        let map = Rect::from_min_size(Pos2::new(100.0, 50.0), Vec2::new(1000.0, 500.0));
        for &zoom in &[0.55_f32, 1.0, 3.0, 12.0, 256.0] {
            let ground = building_footprint_rect(map, zoom, &zero);
            assert!((ground.width() - zoom).abs() < 1e-4);
            assert!((ground.height() - zoom).abs() < 1e-4);
            assert!((ground.left() - (map.left() + 7.0 * zoom)).abs() < 1e-4);
            assert!((ground.top() - (map.top() + 7.0 * zoom)).abs() < 1e-4);
            assert!(ground.width() >= zoom - 1e-4);
        }
    }

    #[test]
    fn building_size_has_no_fixed_pixel_clamp() {
        let hut = Building::completed(
            1,
            BuildingKind::Hut,
            TileRect::new(3, 3, 1, 1),
            crate::sim::civilization::Orientation::South,
        );
        // The old clamp floored every building at 11 px and froze it at 72 px.
        let far = building_visual_size(0.55, &hut);
        let deep = building_visual_size(256.0, &hut);
        assert!(far.x < 11.0, "far zoom must shrink past the old floor");
        assert!(deep.x > 72.0, "deep zoom must grow past the old ceiling");
        assert!(deep.x > far.x * 100.0);

        for zoom in [0.5_f32, 1.0, 2.0, 4.0, 8.0, 32.0, 128.0] {
            let next = zoom * 2.0;
            let a = building_visual_size(zoom, &hut);
            let b = building_visual_size(next, &hut);
            assert!((b.x / a.x - 2.0).abs() < 1e-4);
            assert!((b.y / a.y - 2.0).abs() < 1e-4);
        }
    }

    #[test]
    fn visual_rect_is_bottom_anchored_on_the_footprint() {
        let b = Building::completed(
            1,
            BuildingKind::Estate,
            TileRect::new(20, 30, 3, 2),
            crate::sim::civilization::Orientation::South,
        );
        let map = Rect::from_min_size(Pos2::new(0.0, 0.0), Vec2::new(2000.0, 1000.0));
        let zoom = 13.0;
        let ground = building_footprint_rect(map, zoom, &b);
        let visual = building_visual_rect(ground, zoom, &b);
        assert!((visual.bottom() - ground.bottom()).abs() < 1e-4);
        assert!((visual.center().x - ground.center().x).abs() < 1e-4);
        assert!((visual.width() - ground.width()).abs() < 1e-4);
        assert!((ground.width() - 3.0 * zoom).abs() < 1e-4);
        assert!((ground.height() - 2.0 * zoom).abs() < 1e-4);
        assert!(visual.top() < ground.top(), "2.5D rise extends upward");
    }

    #[test]
    fn construction_reveal_is_monotonic_and_never_full_early() {
        assert!(construction_reveal(0.0) < 0.2);
        assert!(construction_reveal(1.0) > 0.99);
        let mut prev = -1.0;
        for step in 0..=20 {
            let p = step as f32 / 20.0;
            let r = construction_reveal(p);
            assert!(r >= prev, "reveal must not go backwards");
            if p < 0.5 {
                assert!(r < 0.8, "no finished roof over a half-built frame");
            }
            prev = r;
        }
    }

    #[test]
    fn electric_light_is_gated_by_power_night_zoom_and_kind() {
        let seed = variant_hash(11);
        let dark = ElectricLightPlan::default();
        assert_eq!(
            electric_light_plan(false, 1.0, 20.0, seed, BuildingKind::House),
            dark,
            "unpowered buildings never get free light"
        );
        assert_eq!(
            electric_light_plan(true, 0.0, 20.0, seed, BuildingKind::House),
            dark,
            "powered windows stay dark in daylight"
        );
        assert_eq!(
            electric_light_plan(
                true,
                1.0,
                ELECTRIC_LIGHT_MIN_ZOOM - 0.1,
                seed,
                BuildingKind::House
            ),
            dark,
            "far-zoom settlement glyphs do not draw windows"
        );
        assert_eq!(
            electric_light_plan(true, 1.0, 20.0, seed, BuildingKind::FarmPlot),
            dark,
            "an open field has no facade to light"
        );

        let night = electric_light_plan(true, 1.0, 20.0, seed, BuildingKind::House);
        assert!(night.lit_windows() >= 1, "a powered house lights a pane");
        assert!(night.door && night.pool, "door and porch stay associated");
        assert_eq!(night.draws(), night.lit_windows() as usize * 2 + 4);
    }

    #[test]
    fn electric_lights_follow_the_derived_power_api() {
        let seed = variant_hash(7);
        let grid = PowerGrid::default();
        assert!(!grid.powered(7), "an empty grid powers nothing");

        let mut power = TribePower::default();
        power.buildings.push(BuildingPower {
            building_id: 7,
            kind: BuildingKind::House,
            demand: 0.0,
            generation: 0.0,
            connected: false,
            powered: false,
            served: 0.0,
        });
        assert!(!power.electrified);
        assert!(!power.powered(7));
        assert_eq!(
            electric_light_plan(power.powered(7), 1.0, 20.0, seed, BuildingKind::House),
            ElectricLightPlan::default(),
            "before electricity every house stays dark"
        );

        power.electrified = true;
        power.buildings[0].demand = 1.0;
        power.buildings[0].served = 1.0;
        power.buildings[0].connected = true;
        power.buildings[0].powered = true;
        assert!(power.powered(7));
        let lit = electric_light_plan(power.powered(7), 1.0, 20.0, seed, BuildingKind::House);
        assert!(lit.lit_windows() >= 1, "the same house lights once powered");
        assert!(lit.door && lit.pool);
    }

    #[test]
    fn electric_window_pattern_is_deterministic_and_varied() {
        use std::collections::HashSet;
        let mut masks = HashSet::new();
        for seed in 0..128u32 {
            let a = electric_light_plan(true, 1.0, 20.0, seed, BuildingKind::House);
            let b = electric_light_plan(true, 1.0, 20.0, seed, BuildingKind::House);
            assert_eq!(a, b, "the same building must keep its lit pattern");
            masks.insert(a.windows);
        }
        assert!(masks.len() > 1, "every house must not share one pattern");
        let slots = electric_window_slots(BuildingKind::House) as u32;
        assert!(
            masks.iter().any(|m| m.count_ones() < slots),
            "deterministic variation must leave some windows off"
        );
        assert!(
            electric_light_intensity(BuildingKind::House)
                > electric_light_intensity(BuildingKind::Workshop),
            "homes read brighter than workshops"
        );
        assert!(
            electric_window_slots(BuildingKind::House)
                > electric_window_slots(BuildingKind::Workshop),
            "homes expose more lit panes than workshops"
        );
    }

    #[test]
    fn electric_light_draws_are_bounded_and_cheap() {
        for kind in [
            BuildingKind::Hearth,
            BuildingKind::Hut,
            BuildingKind::House,
            BuildingKind::Estate,
            BuildingKind::FarmPlot,
            BuildingKind::Clinic,
            BuildingKind::Academy,
            BuildingKind::Workshop,
            BuildingKind::Lab,
            BuildingKind::Launchpad,
            BuildingKind::Market,
            BuildingKind::Barn,
        ] {
            for seed in 0..64u32 {
                let plan = electric_light_plan(true, 1.0, 20.0, seed, kind);
                assert!(
                    plan.draws() <= MAX_ELECTRIC_LIGHT_DRAWS,
                    "{kind:?} seed {seed} spends {} draws",
                    plan.draws()
                );
                assert!(
                    plan.draws() <= MAX_ELECTRIC_WINDOWS * 2 + 4,
                    "window cap and door/pool budget stay in sync"
                );
            }
        }

        // A whole town is replanned every frame; the pure decision must stay
        // trivial. 50k buildings is far beyond a visible settlement.
        let start = std::time::Instant::now();
        let mut draws = 0usize;
        for seed in 0..50_000u32 {
            draws += electric_light_plan(true, 1.0, 20.0, seed, BuildingKind::House).draws();
        }
        assert!(draws > 0);
        assert!(
            start.elapsed() < std::time::Duration::from_secs(2),
            "electric light planning took {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn street_ambience_needs_a_paved_service_drop_and_stays_bounded() {
        let mut planet = Planet::flat_test();
        let b = Building::completed(
            1,
            BuildingKind::House,
            TileRect::new(10, 10, 2, 2),
            crate::sim::civilization::Orientation::South,
        );
        assert!(
            powered_street_light_for(&planet, &b).is_none(),
            "no road means no street light"
        );

        let idx = 12 * GRID_W + 11;
        planet.road[idx] = RoadSurface::Dirt.strength();
        planet.road_surface[idx] = RoadSurface::Dirt as u8;
        assert!(
            powered_street_light_for(&planet, &b).is_none(),
            "a dirt service street stays dark"
        );

        planet.road[idx] = RoadSurface::Paved.strength();
        planet.road_surface[idx] = RoadSurface::Paved as u8;
        let light = powered_street_light_for(&planet, &b).expect("paved service drop");
        assert_eq!((light.x, light.y), (11, 12));
        assert!(!light.junction);

        // A crossing street turns the same drop into a junction pool.
        let vertical = 13 * GRID_W + 11;
        planet.road[vertical] = RoadSurface::Paved.strength();
        planet.road_surface[vertical] = RoadSurface::Paved as u8;
        let horizontal = 12 * GRID_W + 10;
        planet.road[horizontal] = RoadSurface::Paved.strength();
        planet.road_surface[horizontal] = RoadSurface::Paved as u8;
        let light = powered_street_light_for(&planet, &b).expect("junction drop");
        assert!(light.junction);

        assert_eq!(street_pool_alpha(0.0, 1.0), 0, "no coverage, no pool");
        assert_eq!(street_pool_alpha(1.0, 0.0), 0, "no night, no pool");
        assert!(street_pool_alpha(1.0, 1.0) > street_pool_alpha(0.5, 1.0));
        assert!(street_pool_alpha(9.0, 9.0) <= 26);
        assert!(MAX_STREET_LIGHT_DRAWS > 0);
    }

    #[test]
    fn overlay_draw_counts_are_bounded_and_lod_aware() {
        let kinds = [
            BuildingKind::Hearth,
            BuildingKind::Hut,
            BuildingKind::House,
            BuildingKind::Estate,
            BuildingKind::FarmPlot,
            BuildingKind::Clinic,
            BuildingKind::Academy,
            BuildingKind::Workshop,
            BuildingKind::Lab,
            BuildingKind::Launchpad,
            BuildingKind::Market,
        ];
        let cultures = [
            CultureStyle::Timberland,
            CultureStyle::Sunstone,
            CultureStyle::Verdant,
            CultureStyle::Highland,
        ];
        let zooms = [0.0, 2.2, 4.4, 4.5, 5.6, 6.0, 7.5, 11.9, 12.0, 20.0, 48.0, 96.0];

        for kind in kinds {
            for material in BuildingMaterial::ALL {
                for culture in cultures {
                    for wealth in WealthTier::ALL {
                        let style = roof_style_for(
                            kind,
                            material,
                            culture,
                            wealth,
                            TechEra::Engineering,
                            12345,
                        );
                        let geo = roof_geometry(48.0, 42.0, &style);
                        assert!(geo.facade_depth_px > 0.0);
                        assert!(geo.roof_rise_px > 0.0);

                        for zoom in zooms {
                            for under_construction in [false, true] {
                                let budget = building_draw_budget(kind, zoom, under_construction);
                                assert!(
                                    budget.total() <= MAX_BUILDING_OVERLAY_DRAWS,
                                    "{kind:?} z={zoom} construction={under_construction} -> {} draws",
                                    budget.total()
                                );
                                if !building_has_volume(kind) || zoom < BUILDING_VOLUME_MIN_ZOOM {
                                    assert_eq!(budget.total(), 0);
                                }
                                if building_has_volume(kind)
                                    && zoom >= BUILDING_VOLUME_MIN_ZOOM
                                    && under_construction
                                {
                                    assert!(budget.total() > 0);
                                }
                                if building_has_volume(kind)
                                    && !under_construction
                                    && zoom >= BUILDING_CUTAWAY_ZOOM
                                {
                                    // Deep zoom keeps the finished shell now;
                                    // the interior is a panel view.
                                    assert!(budget.total() > 0);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn building_facade_identities_are_distinct_stable_and_budgeted() {
        use std::collections::HashSet;
        let kinds = [
            BuildingKind::House,
            BuildingKind::Workshop,
            BuildingKind::Market,
            BuildingKind::Lab,
            BuildingKind::Barn,
            BuildingKind::Launchpad,
        ];
        let identities: HashSet<_> = kinds.iter().filter_map(|k| facade_identity(*k)).collect();
        assert_eq!(identities.len(), kinds.len(), "two service kinds share a frontage");
        for kind in kinds {
            let identity = facade_identity(kind).expect("service kind has an entrance kit");
            assert_eq!(
                identity,
                facade_identity(kind).expect("stable lookup"),
                "identity must be stable"
            );
            let count = facade_identity_draw_count(kind);
            assert!((6..=9).contains(&count), "{kind:?} identity spends {count} draws");
            let budget = building_draw_budget(kind, 20.0, false);
            if building_has_volume(kind) {
                assert!(
                    budget.finish >= 5 + count,
                    "{kind:?} budget forgot its entrance kit"
                );
                assert!(budget.total() <= MAX_BUILDING_OVERLAY_DRAWS);
            } else {
                // Barn and launchpad are top-down kinds; their flat kit is
                // still drawn, but the volume-shell budget intentionally stays
                // zero so the legacy draw model is unchanged.
                assert_eq!(budget.total(), 0);
            }
        }
        for kind in [
            BuildingKind::Hearth,
            BuildingKind::Hut,
            BuildingKind::Estate,
            BuildingKind::FarmPlot,
            BuildingKind::Clinic,
            BuildingKind::Academy,
        ] {
            assert!(facade_identity(kind).is_none());
            assert_eq!(facade_identity_draw_count(kind), 0);
        }
    }

    #[test]
    fn building_ruin_variants_are_deterministic_and_decay_with_age() {
        let a = ruin_variant_for_seed(4242, 0.2);
        let b = ruin_variant_for_seed(4242, 0.2);
        assert_eq!(a, b, "same remnant must always resolve the same frame");
        assert_eq!(a.3, 0, "fresh ruin should use the standing-shell decay");
        assert_eq!(ruin_variant_for_seed(4242, 3.0).3, 1);
        assert_eq!(ruin_variant_for_seed(4242, 30.0).3, 2);
        assert_eq!(ruin_variant_for_seed(4242, f32::NAN).3, 0);
        // Seed still chooses architecture: not every ruin is the same house.
        let mut kinds = [false; 11];
        let mut materials = [false; 8];
        let mut causes = [false; 4];
        let mut cultures = [false; 4];
        for seed in 0..512u32 {
            let (kind, material, culture, _, cause) = ruin_variant_for_seed(seed, 10.0);
            kinds[kind as usize % kinds.len()] = true;
            materials[material.index()] = true;
            causes[cause.index()] = true;
            cultures[culture as usize % cultures.len()] = true;
        }
        assert!(kinds.iter().filter(|v| **v).count() >= 9);
        assert!(materials.iter().all(|v| *v));
        assert!(causes.iter().all(|v| *v));
        assert!(cultures.iter().all(|v| *v));
    }

    #[test]
    fn building_interior_rooms_stay_inside_1024_and_1280_viewports() {
        for (vw, vh) in [(1024.0_f32, 640.0), (1280.0, 720.0)] {
            let view = Rect::from_min_size(Pos2::ZERO, Vec2::new(vw, vh));
            for (fx, fy) in [(1, 2), (5, 4)] {
                let b = Building::completed(
                    9,
                    BuildingKind::House,
                    TileRect::new(fx, fy, 3, 2),
                    crate::sim::civilization::Orientation::South,
                );
                let ground = building_footprint_rect(view, 64.0, &b);
                assert!(
                    view.contains_rect(ground),
                    "building footprint escapes {vw}x{vh}: {ground:?}"
                );
                let floor = interior_floor_rect(ground, 64.0);
                assert!(ground.contains_rect(floor));
                let room = Room {
                    id: 1,
                    kind: RoomKind::Sleeping,
                    x: 0.0,
                    y: 0.0,
                    w: 1.0,
                    h: 1.0,
                };
                let rr = interior_room_rect(floor, &room);
                // Rect::contains_rect is exact; allow one float ulp at the
                // shared normalized edge.
                assert!(floor.expand(0.001).contains_rect(rr));
                assert!(rr.width() > 0.0 && rr.height() > 0.0);
            }
        }
    }

    #[test]
    fn building_depth_key_uses_footprint_south_edge() {
        let planet = Planet::flat_test();
        let b = Building::completed(
            7,
            BuildingKind::House,
            TileRect::new(10, 20, 2, 3),
            crate::sim::civilization::Orientation::South,
        );
        let key = building_depth_key(&planet, &b);
        assert_eq!(key.band, crate::sim::terrain_25d::DepthBand::World);
        let expected = crate::sim::terrain_25d::world_key(
            WorldKind::Structure,
            23.0,
            planet.elevation[planet.idx_at(b.x, b.y)],
            7,
        );
        assert_eq!(key, expected);
        // The wall of the column the building stands on shares the contact
        // line, so the building (a structure) paints after it.
        let wall = crate::sim::terrain_25d::world_key(WorldKind::Wall, 23.0, 0.5, 1);
        assert!(key.occludes(wall));
    }

    #[test]
    fn actor_uses_feet_and_buildings_occlude_only_the_back() {
        let planet = Planet::flat_test();
        let b = Building::completed(
            7,
            BuildingKind::House,
            TileRect::new(10, 20, 2, 3),
            crate::sim::civilization::Orientation::South,
        );
        let building = building_depth_key(&planet, &b);
        // Feet north of the footprint's south edge (23): behind the house.
        let behind = actor_depth_key(&planet, 10.5, 22.5, 1);
        // Feet south of it: in front, draws over the house.
        let front = actor_depth_key(&planet, 10.5, 23.5, 2);
        assert!(building.occludes(behind));
        assert!(!behind.occludes(building));
        assert!(front.occludes(building));
        assert!(!building.occludes(front));
    }

    #[test]
    fn structure_hides_only_feet_inside_a_nearer_silhouette() {
        let silhouette = Rect::from_min_max(Pos2::new(100.0, 100.0), Pos2::new(140.0, 160.0));
        let feet = Pos2::new(120.0, 150.0);
        let behind = crate::sim::terrain_25d::world_key(WorldKind::Actor, 5.0, 0.5, 1);
        let building = crate::sim::terrain_25d::world_key(WorldKind::Structure, 6.0, 0.5, 2);
        assert!(structure_hides_actor(building, behind, feet, silhouette));
        // Feet outside the silhouette: the citizen is beside the house.
        assert!(!structure_hides_actor(
            building,
            behind,
            Pos2::new(90.0, 150.0),
            silhouette
        ));
        // In front of the house: never hidden, even inside the rect.
        let front = crate::sim::terrain_25d::world_key(WorldKind::Actor, 7.0, 0.5, 3);
        assert!(!structure_hides_actor(building, front, feet, silhouette));
    }

    #[test]
    fn building_occluder_index_is_tile_bucketed_and_bounded() {
        let map = Rect::from_min_size(Pos2::new(0.0, 0.0), Vec2::new(1280.0, 640.0));
        let zoom = 8.0;
        let mut index = BuildingOccluders {
            buckets: HashMap::new(),
        };
        let building = crate::sim::terrain_25d::world_key(WorldKind::Structure, 20.0, 0.5, 5);
        index.insert(
            building,
            Rect::from_min_max(Pos2::new(80.0, 80.0), Pos2::new(120.0, 140.0)),
            map,
            zoom,
        );
        let feet = Pos2::new(100.0, 130.0);
        let behind = crate::sim::terrain_25d::world_key(WorldKind::Actor, 19.0, 0.5, 1);
        let front = crate::sim::terrain_25d::world_key(WorldKind::Actor, 21.0, 0.5, 1);
        assert!(index.hides(feet, behind, map, zoom));
        assert!(!index.hides(feet, front, map, zoom));
        // Bucket count is bounded by the silhouette, never by map size.
        assert!(index.buckets.len() <= 64);
        // Invalid zoom never panics.
        assert!(!index.hides(feet, behind, map, 0.0));
    }

    #[test]
    fn depth_repair_window_is_bounded() {
        let map = Rect::from_min_size(
            Pos2::new(0.0, 0.0),
            Vec2::new(GRID_W as f32 * 8.0, GRID_H as f32 * 8.0),
        );
        // An actor-sized rect samples a handful of tiles.
        let small = Rect::from_min_size(Pos2::new(4000.0, 4000.0), Vec2::new(12.0, 18.0));
        let view = depth_repair_tiles(map, 8.0, small).expect("on-map rect has a window");
        assert!(view.width() * view.height() <= MAX_DEPTH_REPAIR_TILES);
        assert!(view.width() > 0 && view.height() > 0);
        // A whole-map rect is rejected instead of sampling every tile.
        assert!(depth_repair_tiles(map, 1.0, map).is_none());
        assert!(depth_repair_tiles(map, 8.0, Rect::NOTHING).is_none());
        assert!(depth_repair_tiles(map, 0.0, small).is_none());
    }

    #[test]
    fn depth_repair_and_agent_lod_keep_their_limits() {
        assert!(DEPTH_REPAIR_MIN_ZOOM >= 4.0);
        assert!(MAX_DEPTH_REPAIR_TILES <= 256);
        // Walls only exist at settlement scale and closer, so repair follows.
        assert!(!TerrainLod::Region.draws_side_walls());
        assert!(TerrainLod::Settlement.draws_side_walls());
        assert!(TerrainLod::Room.draws_side_walls());
        // The agent caps are untouched by the depth work.
        assert_eq!(agent_draw_cap(8.0, false), AGENT_HARD_CAP);
        assert_eq!(agent_draw_cap(3.0, false), AGENT_DOT_CAP);
        assert_eq!(agent_draw_cap(3.0, true), FAUNA_DOT_CAP);
        assert_eq!(agent_draw_cap(1.0, false), 0);
    }

    #[test]
    fn workshop_volume_adds_bounded_industrial_roof_details() {
        for material in BuildingMaterial::ALL {
            let style = roof_style_for(
                BuildingKind::Workshop,
                material,
                CultureStyle::Highland,
                WealthTier::Wealthy,
                TechEra::Engineering,
                777,
            );
            let geo = roof_geometry(48.0, 42.0, &style);
            assert!(geo.roof_rise_px > 0.0);

            let narrow = volume_shell_draw_count(BuildingKind::Workshop, 5.0, true);
            let detailed = volume_shell_draw_count(BuildingKind::Workshop, 20.0, true);
            let house = volume_shell_draw_count(BuildingKind::House, 20.0, true);
            let scaffold = volume_shell_draw_count(BuildingKind::Workshop, 20.0, false);
            assert!(
                detailed > house,
                "workshop should spend draws on industrial rooftop details"
            );
            assert!(
                detailed > scaffold,
                "scaffolded workshops must skip finished-only roof machinery"
            );
            assert!(narrow <= detailed);
            assert!(
                detailed <= 30,
                "industrial workshop shell grows past its budget: {detailed}"
            );
            assert!(
                building_draw_budget(BuildingKind::Workshop, 20.0, false).total()
                    <= MAX_BUILDING_OVERLAY_DRAWS
            );
            assert!(
                building_draw_budget(BuildingKind::Workshop, 20.0, true).total()
                    <= MAX_BUILDING_OVERLAY_DRAWS
            );
        }
    }

    #[test]
    fn cutaway_opens_only_for_the_selected_finished_building_at_deep_zoom() {
        let b = Building::completed(
            7,
            BuildingKind::House,
            TileRect::new(10, 10, 2, 2),
            crate::sim::civilization::Orientation::South,
        );
        assert!(!cutaway_is_open(None, &b, 256.0), "nothing selected");
        assert!(
            !cutaway_is_open(Some(7), &b, BUILDING_CUTAWAY_ZOOM - 0.1),
            "must stay gated below the interior zoom"
        );
        assert!(cutaway_is_open(Some(7), &b, BUILDING_CUTAWAY_ZOOM));
        assert!(cutaway_is_open(Some(7), &b, 256.0));
        assert!(
            !cutaway_is_open(Some(8), &b, 256.0),
            "only the selected building may open"
        );

        let mut site = Building::new(
            8,
            BuildingKind::House,
            TileRect::new(20, 20, 2, 2),
            crate::sim::civilization::Orientation::South,
        );
        assert!(
            !cutaway_is_open(Some(8), &site, 256.0),
            "an unfinished site must keep its scaffolding"
        );
        site.construction_left = 0.0;
        assert!(cutaway_is_open(Some(8), &site, 256.0));
        site.condition = 0.0;
        assert!(
            !cutaway_is_open(Some(8), &site, 256.0),
            "a ruined building has no inhabited interior"
        );
    }

    #[test]
    fn cutaway_floor_uses_the_full_world_footprint() {
        let map = Rect::from_min_size(Pos2::new(100.0, 50.0), Vec2::new(4000.0, 4000.0));
        let b = Building::completed(
            1,
            BuildingKind::Estate,
            TileRect::new(10, 10, 3, 2),
            crate::sim::civilization::Orientation::South,
        );
        for zoom in [BUILDING_CUTAWAY_ZOOM, 96.0, 256.0] {
            let ground = building_footprint_rect(map, zoom, &b);
            let wall = interior_wall_width(zoom);
            assert!((wall - INTERIOR_WALL_TILES * zoom).abs() < 1e-4);
            let floor = interior_floor_rect(ground, zoom);
            assert!(
                (floor.width() - (ground.width() - 2.0 * wall)).abs() < 1e-3,
                "zoom={zoom} floor={:?} ground={:?} wall={wall}",
                floor,
                ground
            );
            assert!(
                (floor.height() - (ground.height() - 2.0 * wall)).abs() < 1e-3,
                "zoom={zoom} floor={:?} ground={:?} wall={wall}",
                floor,
                ground
            );
            assert!(ground.contains_rect(floor), "floor escaped its footprint");
            assert!(
                floor.width() * floor.height() > 0.80 * ground.width() * ground.height(),
                "deep zoom must open the whole footprint, not a small inset box"
            );

            // Pure linear world scaling: half the zoom is half the plan.
            let half = interior_floor_rect(building_footprint_rect(map, zoom * 0.5, &b), zoom * 0.5);
            assert!((floor.width() * 0.5 - half.width()).abs() < 1e-2);
            assert!((floor.height() * 0.5 - half.height()).abs() < 1e-2);
        }
    }

    #[test]
    fn carcass_lod_is_bounded_and_deterministic() {
        assert_eq!(CarcassLod::from_zoom(0.2), CarcassLod::Hidden);
        assert_eq!(CarcassLod::from_zoom(f32::NAN), CarcassLod::Hidden);
        assert_eq!(CarcassLod::from_zoom(1.5), CarcassLod::Symbols);
        assert_eq!(CarcassLod::from_zoom(3.5), CarcassLod::Detail);
        assert_eq!(carcass_draw_cap(0.2), 0);
        assert_eq!(carcass_visible_count(500, 0.2), 0);
        assert!(carcass_draw_cap(8.0) <= CARCASS_DRAW_CAP);
        for zoom in [1.0_f32, 3.2, 8.0, 40.0] {
            let a = carcass_visible_count(1_000, zoom);
            let b = carcass_visible_count(1_000, zoom);
            assert_eq!(a, b, "carcass LOD must be deterministic");
            assert!(a <= carcass_draw_cap(zoom));
            assert!(a <= 1_000);
        }
    }

    #[test]
    fn remnant_lod_hides_details_when_far_out() {
        assert_eq!(RemnantLod::from_zoom(0.2), RemnantLod::Hidden);
        assert_eq!(RemnantLod::from_zoom(f32::NAN), RemnantLod::Hidden);
        assert_eq!(RemnantLod::from_zoom(1.0), RemnantLod::Symbols);
        assert_eq!(RemnantLod::from_zoom(3.5), RemnantLod::Detail);
        assert_eq!(RemnantLod::from_zoom(8.0), RemnantLod::Labelled);

        assert_eq!(remnant_draw_cap(0.2), 0);
        assert_eq!(remnant_visible_count(500, 0.2), 0);
        assert!(remnant_draw_cap(8.0) <= REMNANT_HARD_CAP);
    }

    #[test]
    fn remnant_visible_count_is_bounded_and_deterministic() {
        for zoom in [1.0_f32, 3.0, 5.0, 20.0] {
            let a = remnant_visible_count(1_000, zoom);
            let b = remnant_visible_count(1_000, zoom);
            assert_eq!(a, b);
            assert!(a <= remnant_draw_cap(zoom));
            assert!(a <= 1_000);
        }
        assert_eq!(remnant_visible_count(0, 10.0), 0);
    }

    #[test]
    fn cohort_and_grave_counts_stay_readable() {
        assert_eq!(migrant_figure_count(0), 4);
        for count in [1_u32, 2, 4, 9, 1_000] {
            let n = migrant_figure_count(count);
            assert!((3..=MAX_COHORT_FIGURES).contains(&n), "figures={n}");
        }
        assert_eq!(grave_marker_count(0), 1);
        for count in [1_u32, 3, 12, 10_000] {
            let n = grave_marker_count(count);
            assert!((1..=MAX_GRAVE_MARKERS).contains(&n), "markers={n}");
        }
    }

    #[test]
    fn indoor_occupant_size_is_world_space_without_pixel_clamp() {
        for zoom in [BUILDING_CUTAWAY_ZOOM, 96.0, 256.0] {
            let s = indoor_occupant_size(zoom);
            assert!((s.x - INTERIOR_OCCUPANT_TILES.x * zoom).abs() < 1e-4);
            assert!((s.y - INTERIOR_OCCUPANT_TILES.y * zoom).abs() < 1e-4);
        }
        assert!(
            indoor_occupant_size(256.0).y > 200.0,
            "occupant sprites must grow past the old 14 px ceiling"
        );
        assert!(indoor_occupant_size(96.0).y > indoor_occupant_size(48.0).y * 1.99);
    }

    #[test]
    fn indoor_occupants_snap_into_their_room_and_never_the_roof() {
        use crate::sim::civilization::{BuildingInterior, RoomKind};

        let ground = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(300.0, 240.0));
        let floor = interior_floor_rect(ground, 96.0);
        let interior = BuildingInterior::generate(1, 1, BuildingKind::House);
        let room = interior
            .rooms
            .iter()
            .find(|r| r.kind == RoomKind::Sleeping)
            .expect("house layout has a sleeping room");
        let rr = interior_room_rect(floor, room);
        let size = indoor_occupant_size(96.0);

        for local in [
            Pos2::ZERO,
            Pos2::new(1.0, 1.0),
            Pos2::new(0.5, 0.5),
            Pos2::new(0.0, 0.9),
        ] {
            let c = indoor_occupant_center(floor, rr, local, size);
            assert!((c.x - size.x * 0.5) >= floor.left() - 1e-3);
            assert!((c.x + size.x * 0.5) <= floor.right() + 1e-3);
            assert!((c.y - size.y * 0.5) >= floor.top() - 1e-3, "head on the roof");
            assert!((c.y + size.y * 0.5) <= floor.bottom() + 1e-3);
            assert!(
                c.x >= rr.left() - 1e-3 && c.x <= rr.right() + 1e-3,
                "occupant drifted out of its declared room"
            );
        }

        // A footprint smaller than the occupant must still yield a finite,
        // in-plan anchor instead of a clamp panic.
        let tiny = Rect::from_min_size(Pos2::ZERO, Vec2::splat(48.0));
        let tiny_floor = interior_floor_rect(tiny, 48.0);
        let c = indoor_occupant_center(
            tiny_floor,
            tiny_floor,
            Pos2::new(0.5, 0.5),
            indoor_occupant_size(48.0),
        );
        assert!(c.x.is_finite() && c.y.is_finite());
    }

    #[test]
    fn furniture_is_kind_specific_and_stays_inside_the_floor() {
        use FurnitureKind::*;
        let kinds = [
            Bed,
            Bench,
            Table,
            Shelf,
            Hearth,
            CookingPot,
            Desk,
            Blackboard,
            Anvil,
            Workbench,
            Loom,
            Crate,
            Cot,
            HerbRack,
            Counter,
            Stage,
            RocketCradle,
            Plow,
            Firepit,
        ];
        assert!(
            furniture_tile_size(Bed).x > furniture_tile_size(Crate).x,
            "beds must read larger than crates"
        );
        assert!(
            furniture_tile_size(Blackboard).x > furniture_tile_size(Blackboard).y * 3.0,
            "blackboards are wide boards"
        );
        assert_eq!(furniture_tile_size(Anvil), furniture_tile_size(Anvil));

        let floor = Rect::from_min_size(Pos2::ZERO, Vec2::new(240.0, 180.0));
        for kind in kinds {
            let size = sprite_px(furniture_tile_size(kind), 96.0);
            assert!(size.x > 0.0 && size.y > 0.0);
            for (nx, ny) in [(0.0, 0.0), (1.0, 1.0), (0.5, 0.5)] {
                let c = furniture_center(floor, nx, ny, size);
                let r = Rect::from_center_size(c, size);
                assert!(
                    floor.expand(1e-3).contains_rect(r),
                    "{kind:?} furniture escaped the plan floor"
                );
            }
        }
    }

    #[test]
    fn courtship_lod_caps_visible_pairs_and_hides_at_far_zoom() {
        // Far zoom: hidden, nothing painted.
        assert_eq!(courtship_visible_count(500, 0.3), 0);
        assert_eq!(courtship_burst_cap(0.3), 0);

        // Mid/far: heart markers, capped well below the sim's 128 pairs.
        assert_eq!(CourtshipLod::from_zoom(2.0), CourtshipLod::Marker);
        let markers = courtship_visible_count(usize::MAX / 2, 2.0);
        assert!(markers <= COURTSHIP_MARKER_PAIR_CAP, "markers {markers}");
        assert_eq!(courtship_visible_count(3, 2.0), 3);

        // Close zoom: full dance, still capped.
        assert_eq!(CourtshipLod::from_zoom(9.0), CourtshipLod::Full);
        let full = courtship_visible_count(1_000, 9.0);
        assert!(full <= COURTSHIP_FULL_PAIR_CAP, "full {full}");
        assert!(full >= 1);
        assert!(courtship_burst_cap(9.0) <= COURTSHIP_FULL_BURST_CAP);

        // Deterministic for the same input.
        assert_eq!(full, courtship_visible_count(1_000, 9.0));
    }

    #[test]
    fn courtship_pair_phase_and_hearts_are_renderer_stable() {
        let mut c = CourtshipSystem::new(5);
        c.record_human(1, 2, 40.0, 60.0);
        c.step(0.5);
        let pair = &c.active()[0];
        // Rendering never mutates the pair, and phase is a pure function of the
        // remaining lifetime.
        let before = pair.progress();
        let _ = heart_pulse(1.25, pair.seed);
        let _ = dance_lean(1.25, pair.seed);
        assert_eq!(before, pair.progress());
        assert_eq!(
            heart_pulse(1.25, pair.seed).to_bits(),
            heart_pulse(1.25, pair.seed).to_bits()
        );
        assert!(c.near(40.0, 60.0, 0.5) == 1);
    }

    #[test]
    fn emote_draw_count_is_hard_capped() {
        assert_eq!(emote_budget(0), 0);
        assert_eq!(emote_budget(5), 5);
        assert_eq!(emote_budget(MAX_EMOTES + 100), MAX_EMOTES);
        assert_eq!(MAX_EMOTES, 24);
        assert!(EMOTE_MIN_ZOOM >= 10.0, "emotes must not render as tiny specks");
    }

    #[test]
    fn emote_priority_prefers_selected_then_urgent_then_fresh() {
        let selected = emote_priority(ReactionEmote::Study, 0.1, true);
        let alert = emote_priority(ReactionEmote::Alert, 0.1, false);
        let study = emote_priority(ReactionEmote::Study, 0.1, false);
        let fresh_study = emote_priority(ReactionEmote::Study, 4.0, false);
        assert!(selected > alert);
        assert!(alert > study);
        assert!(fresh_study > study, "recency must break importance ties");
    }

    #[test]
    fn overlapping_word_labels_are_rejected() {
        let label = Rect::from_min_size(Pos2::new(100.0, 80.0), Vec2::new(40.0, 11.0));
        let same = Rect::from_min_size(Pos2::new(108.0, 82.0), Vec2::new(40.0, 11.0));
        let far = Rect::from_min_size(Pos2::new(220.0, 180.0), Vec2::new(40.0, 11.0));
        let touching = Rect::from_min_size(Pos2::new(139.5, 80.5), Vec2::new(20.0, 11.0));
        let occupied = vec![label];
        assert!(!label_rect_is_clear(&occupied, same));
        assert!(!label_rect_is_clear(&occupied, touching));
        assert!(label_rect_is_clear(&occupied, far));
        assert!(label_rect_is_clear(&[], far));
        assert!(MAX_WORD_LABELS <= 8);
    }
    fn dense_ground_detail_density_is_bounded_and_deterministic() {
        for &(tx, ty) in &[(0usize, 0usize), (17, 321), (639, 999), (1234, 555)] {
            let n = ground_detail_count(tx, ty, true);
            assert!(
                (1..=DENSE_GROUND_DETAIL_MAX).contains(&n),
                "dense ground detail count {n} outside 1..={DENSE_GROUND_DETAIL_MAX}"
            );
            assert_eq!(n, ground_detail_count(tx, ty, true));
        }

        let dense_total: usize = (0..128)
            .map(|i| ground_detail_count(i * 37, i * 53, true))
            .sum();
        let sparse_total: usize = (0..128)
            .map(|i| ground_detail_count(i * 37, i * 53, false))
            .sum();
        assert!(dense_total >= 128, "dense layer misses whole tiles");
        assert!(
            dense_total <= 128 * DENSE_GROUND_DETAIL_MAX,
            "dense layer exceeds its per-tile budget"
        );
        assert!(
            sparse_total < dense_total / 2,
            "sparse and dense ground-cover budgets must stay distinct"
        );
    }

    #[test]
    fn dense_ground_details_stay_ground_hugging() {
        let landmarks = [
            GroundDetail::Cactus,
            GroundDetail::FlowersRed,
            GroundDetail::FlowersBlue,
            GroundDetail::FlowersYellow,
            GroundDetail::FlowersWhite,
            GroundDetail::TreeSnowOak,
            GroundDetail::TreeSnowPine,
            GroundDetail::TreeSnowPalm,
        ];
        for b in [
            Biome::Grassland,
            Biome::Forest,
            Biome::Savanna,
            Biome::Desert,
            Biome::Mountain,
            Biome::Taiga,
            Biome::Tundra,
            Biome::Beach,
        ] {
            for h in 0..64u64 {
                let kind = dense_detail_kind(b, h);
                assert!(
                    !landmarks.contains(&kind),
                    "{:?} dense cover must not emit landmark {kind:?}",
                    b
                );
            }
        }
    }

    #[test]
    fn interiors_carry_kind_specific_furniture() {
        use crate::sim::civilization::BuildingInterior;

        let cases: &[(BuildingKind, &[FurnitureKind])] = &[
            (
                BuildingKind::House,
                &[FurnitureKind::Bed, FurnitureKind::Table],
            ),
            (
                BuildingKind::Academy,
                &[FurnitureKind::Desk, FurnitureKind::Blackboard],
            ),
            (
                BuildingKind::Market,
                &[FurnitureKind::Bench, FurnitureKind::Counter],
            ),
            (
                BuildingKind::Clinic,
                &[FurnitureKind::Cot, FurnitureKind::HerbRack],
            ),
            (
                BuildingKind::Workshop,
                &[FurnitureKind::Anvil, FurnitureKind::Workbench],
            ),
            (BuildingKind::Barn, &[FurnitureKind::Crate]),
            (BuildingKind::Lab, &[FurnitureKind::Workbench]),
            (BuildingKind::Launchpad, &[FurnitureKind::RocketCradle]),
        ];

        for (i, (kind, required)) in cases.iter().enumerate() {
            let interior = BuildingInterior::generate(100 + i as u32, 1, *kind);
            assert!(!interior.rooms.is_empty(), "{kind:?} has no rooms");
            for req in *required {
                assert!(
                    interior.furniture.iter().any(|f| f.kind == *req),
                    "{kind:?} interior is missing {req:?}"
                );
            }
            for f in &interior.furniture {
                assert!(
                    (0.0..=1.0).contains(&f.x) && (0.0..=1.0).contains(&f.y),
                    "{kind:?} furniture anchor outside the layout: {f:?}"
                );
            }
        }
    }

    #[test]
    fn remnant_seed_only_depends_on_position_and_kind() {
        let a = Remnant::new(RemnantKind::Ruin, 12.5, 40.25);
        let b = Remnant::new(RemnantKind::Ruin, 12.5, 40.25);
        let c = Remnant::new(RemnantKind::Grave, 12.5, 40.25);
        assert_eq!(a.seed, b.seed);
        assert_ne!(a.seed, c.seed);
        assert_eq!(a.text(), "ruins");
        assert_eq!(c.text(), "graves");
    }

    #[test]
    fn only_destructive_incidents_leave_a_ruin() {
        use crate::sim::hazards::IncidentKind;
        for kind in IncidentKind::ALL {
            let expected = kind.is_man_made()
                || matches!(
                    kind,
                    IncidentKind::Wildfire
                        | IncidentKind::Storm
                        | IncidentKind::NuclearFallout
                );
            assert_eq!(incident_leaves_ruin(kind), expected, "{kind:?}");
        }
        assert!(!incident_leaves_ruin(IncidentKind::Flood));
        assert!(incident_leaves_ruin(IncidentKind::Arson));
    }
}
