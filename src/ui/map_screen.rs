//! Full-planet strategic map.
//!
//! The normal Earth view is a close camera over a 1280x640 tile world. This
//! module is the cartographer's chair: the whole planet fits on screen, with
//! toggleable strategic layers (biomes, water, roads, settlements, territory,
//! ore, hazards/weather and charted chunks), zoom/pan, label culling and a
//! single cached surface texture.
//!
//! Performance contract:
//! - the expensive RGBA planet image is rebuilt only when the simulation tick
//!   bucket changes (and never more than once per [`TEXTURE_REFRESH_SECS`]);
//! - derived geometry (water/road runs, ore hotspots) is cached beside that
//!   texture instead of being rescanned every frame;
//! - every other layer is a bounded vector pass over tiny simulation lists.
//!
//! Interaction contract:
//! - drag pans, wheel zooms around the cursor;
//! - click selects a tile (and its owning tribe);
//! - click a settlement dot, double-click a tile, or press OPEN ON EARTH to
//!   fly down into the normal Earth view at that location.

use super::theme;
use crate::sim::planet::{Biome, CrossingKind, MapOverlay, Planet, GRID_H, GRID_W, ROAD_TILE_MIN};
use crate::sim::planet::{TEX_H, TEX_W};
use crate::sim::weather::{EpisodeKind, REGION_H, REGION_W};
use crate::sim::Simulation;
use eframe::egui::{
    self, Align2, Color32, ColorImage, Pos2, Rect, Response, RichText, Sense, Stroke, StrokeKind,
    TextureHandle, TextureOptions, Ui, Vec2,
};
use std::f32::consts::TAU;

/// Bucket the simulation tick so a running world refreshes the base texture at
/// a calm cadence instead of once per rendered frame.
const TICK_BUCKET: u64 = 12;
/// Wall-clock floor between texture rebuilds, even at extreme warp speeds.
const TEXTURE_REFRESH_SECS: f32 = 0.75;
/// Maximum map zoom in screen pixels per world tile.
pub const MAX_MAP_ZOOM: f32 = 16.0;
/// Fraction of the viewport the fitted planet occupies.
pub const FIT_MARGIN: f32 = 0.96;
/// How far past a tribe's territory the "charted" frontier extends, in chunks.
const CHART_RADIUS_CHUNKS: i32 = 3;

// ---------------------------------------------------------------------------
// Layers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapLayer {
    Biomes,
    Water,
    Roads,
    Settlements,
    Borders,
    Resources,
    Hazards,
    Chunks,
}

impl MapLayer {
    pub const ALL: [MapLayer; 8] = [
        MapLayer::Biomes,
        MapLayer::Water,
        MapLayer::Roads,
        MapLayer::Settlements,
        MapLayer::Borders,
        MapLayer::Resources,
        MapLayer::Hazards,
        MapLayer::Chunks,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            MapLayer::Biomes => "Biomes",
            MapLayer::Water => "Rivers & Lakes",
            MapLayer::Roads => "Roads & Bridges",
            MapLayer::Settlements => "Settlements",
            MapLayer::Borders => "State Borders",
            MapLayer::Resources => "Ore Deposits",
            MapLayer::Hazards => "Hazards & Weather",
            MapLayer::Chunks => "Charted Chunks",
        }
    }

    pub const fn description(self) -> &'static str {
        match self {
            MapLayer::Biomes => "Terrain relief and biome colour",
            MapLayer::Water => "Rivers, lakes and coast highlights",
            MapLayer::Roads => "Paved routes, fords and bridge decks",
            MapLayer::Settlements => "Village dots and population labels",
            MapLayer::Borders => "Tribe territory discs and borders",
            MapLayer::Resources => "Surface ore concentration hotspots",
            MapLayer::Hazards => "Storms, drought, fire and disasters",
            MapLayer::Chunks => "Surveyed country and unsurveyed frontier",
        }
    }

    pub fn color(self) -> Color32 {
        match self {
            MapLayer::Biomes => theme::GOLD,
            MapLayer::Water => theme::BLUE,
            MapLayer::Roads => Color32::from_rgb(206, 178, 126),
            MapLayer::Settlements => theme::GREEN,
            MapLayer::Borders => theme::VIOLET,
            MapLayer::Resources => theme::AMBER,
            MapLayer::Hazards => theme::RED,
            MapLayer::Chunks => theme::CYAN,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MapLayers {
    biomes: bool,
    water: bool,
    roads: bool,
    settlements: bool,
    borders: bool,
    resources: bool,
    hazards: bool,
    chunks: bool,
}

impl Default for MapLayers {
    fn default() -> Self {
        Self {
            biomes: true,
            water: true,
            roads: true,
            settlements: true,
            borders: true,
            resources: false,
            hazards: true,
            chunks: true,
        }
    }
}

impl MapLayers {
    pub fn get(self, layer: MapLayer) -> bool {
        match layer {
            MapLayer::Biomes => self.biomes,
            MapLayer::Water => self.water,
            MapLayer::Roads => self.roads,
            MapLayer::Settlements => self.settlements,
            MapLayer::Borders => self.borders,
            MapLayer::Resources => self.resources,
            MapLayer::Hazards => self.hazards,
            MapLayer::Chunks => self.chunks,
        }
    }

    pub fn set(&mut self, layer: MapLayer, on: bool) {
        match layer {
            MapLayer::Biomes => self.biomes = on,
            MapLayer::Water => self.water = on,
            MapLayer::Roads => self.roads = on,
            MapLayer::Settlements => self.settlements = on,
            MapLayer::Borders => self.borders = on,
            MapLayer::Resources => self.resources = on,
            MapLayer::Hazards => self.hazards = on,
            MapLayer::Chunks => self.chunks = on,
        }
    }

    #[allow(dead_code)]
    pub fn toggle(&mut self, layer: MapLayer) {
        self.set(layer, !self.get(layer));
    }
    pub fn set_all(&mut self, on: bool) {
        for layer in MapLayer::ALL {
            self.set(layer, on);
        }
    }

    pub fn count_on(self) -> usize {
        MapLayer::ALL.iter().filter(|l| self.get(**l)).count()
    }
}

// ---------------------------------------------------------------------------
// Camera and coordinate transforms
// ---------------------------------------------------------------------------

/// Screen pixels per world tile. A zoom of 1.0 shows 1280x640 at native size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MapCamera {
    /// World-tile point at the centre of the viewport. X wraps at 1280.
    pub center: Vec2,
    /// Screen pixels per world tile.
    pub zoom: f32,
    pub fit_pending: bool,
}

impl Default for MapCamera {
    fn default() -> Self {
        Self {
            center: Vec2::new(GRID_W as f32 * 0.5, GRID_H as f32 * 0.5),
            zoom: 1.0,
            fit_pending: true,
        }
    }
}

/// Fit-to-screen scale with a small cartographic margin.
pub fn fit_zoom(viewport: Vec2) -> f32 {
    if viewport.x <= 1.0 || viewport.y <= 1.0 {
        return 1.0;
    }
    (viewport.x / GRID_W as f32)
        .min(viewport.y / GRID_H as f32)
        .max(0.08)
        * FIT_MARGIN
}

/// Wrapped shortest horizontal distance on the cylindrical world.
pub fn wrap_dx(a: f32, b: f32) -> f32 {
    let width = GRID_W as f32;
    let mut d = a - b;
    if d >= width * 0.5 {
        d -= width;
    } else if d < -width * 0.5 {
        d += width;
    }
    d
}

pub fn world_to_screen(world: Vec2, center: Vec2, zoom: f32, screen_center: Pos2) -> Pos2 {
    Pos2::new(
        screen_center.x + wrap_dx(world.x, center.x) * zoom,
        screen_center.y + (world.y - center.y) * zoom,
    )
}

pub fn screen_to_world(screen: Pos2, center: Vec2, zoom: f32, screen_center: Pos2) -> Vec2 {
    let zoom = zoom.max(0.0001);
    Vec2::new(
        (center.x + (screen.x - screen_center.x) / zoom).rem_euclid(GRID_W as f32),
        (center.y + (screen.y - screen_center.y) / zoom).clamp(0.0, GRID_H as f32),
    )
}

/// Convert a point in world tiles into a valid tile coordinate.
pub fn tile_at(world: Vec2) -> (usize, usize) {
    (
        (world.x.floor() as i32).rem_euclid(GRID_W as i32) as usize,
        (world.y.floor() as i32).clamp(0, GRID_H as i32 - 1) as usize,
    )
}

/// Keep the camera inside the planet. Longitude wraps; latitude clamps so the
/// polar bands cannot be dragged off the viewport at high zoom.
pub fn clamp_center(center: Vec2, zoom: f32, viewport: Vec2) -> Vec2 {
    let zoom = zoom.max(0.0001);
    let half_h = viewport.y * 0.5 / zoom;
    let y = if half_h * 2.0 >= GRID_H as f32 {
        GRID_H as f32 * 0.5
    } else {
        center.y.clamp(half_h, GRID_H as f32 - half_h)
    };
    Vec2::new(center.x.rem_euclid(GRID_W as f32), y)
}

impl MapCamera {
    pub fn world_to_screen(&self, world: Vec2, rect: Rect) -> Pos2 {
        world_to_screen(world, self.center, self.zoom, rect.center())
    }

    pub fn screen_to_world(&self, screen: Pos2, rect: Rect) -> Vec2 {
        screen_to_world(screen, self.center, self.zoom, rect.center())
    }

    pub fn map_rect(&self, rect: Rect) -> Rect {
        Rect::from_center_size(
            rect.center(),
            Vec2::new(GRID_W as f32 * self.zoom, GRID_H as f32 * self.zoom),
        )
    }

    pub fn fit(&mut self, rect: Rect) {
        if rect.width() <= 1.0 || rect.height() <= 1.0 {
            return;
        }
        self.zoom = fit_zoom(rect.size());
        self.center = Vec2::new(GRID_W as f32 * 0.5, GRID_H as f32 * 0.5);
        self.fit_pending = false;
    }

    /// Zoom around a screen anchor, keeping the world point under the cursor
    /// stationary. Returns the clamped zoom.
    pub fn zoom_about(&mut self, anchor: Pos2, factor: f32, rect: Rect) -> f32 {
        let min_zoom = fit_zoom(rect.size()) * 0.85;
        let before = self.zoom.max(0.0001);
        let after = (before * factor).clamp(min_zoom, MAX_MAP_ZOOM);
        if (after - before).abs() < f32::EPSILON {
            return self.zoom;
        }
        let world = self.screen_to_world(anchor, rect);
        self.zoom = after;
        let offset = Vec2::new(
            (anchor.x - rect.center().x) / after,
            (anchor.y - rect.center().y) / after,
        );
        self.center = clamp_center(
            Vec2::new(world.x - offset.x, world.y - offset.y),
            after,
            rect.size(),
        );
        self.zoom
    }

    pub fn pan(&mut self, delta: Vec2, rect: Rect) {
        self.center.x = (self.center.x - delta.x / self.zoom).rem_euclid(GRID_W as f32);
        self.center.y = self.center.y - delta.y / self.zoom;
        self.center = clamp_center(self.center, self.zoom, rect.size());
    }
}

// ---------------------------------------------------------------------------
// Label culling
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct LabelCandidate {
    pub rect: Rect,
}

/// Greedy, order-sensitive label placement. Off-screen labels are dropped and
/// overlapping labels are skipped, so the caller can sort settlements by
/// importance and let the biggest names win the available space.
pub fn cull_labels(candidates: &[LabelCandidate], viewport: Rect, gap: f32) -> Vec<usize> {
    let mut kept: Vec<Rect> = Vec::new();
    let mut out = Vec::new();
    for (i, candidate) in candidates.iter().enumerate() {
        let rect = candidate.rect;
        if !rect.is_finite() || rect.width() <= 0.0 || rect.height() <= 0.0 {
            continue;
        }
        if !viewport.intersects(rect) {
            continue;
        }
        if kept
            .iter()
            .any(|placed| placed.expand(gap).intersects(rect))
        {
            continue;
        }
        kept.push(rect);
        out.push(i);
    }
    out
}

/// A coarse "surveyed country" mask over the planet chunks. Every chunk within
/// [`CHART_RADIUS_CHUNKS`] of a settlement counts as charted. A world with no
/// settlements is shown fully charted rather than as an all-black mystery.
pub fn explored_chunks(
    centers: &[(f32, f32)],
    chunk_tiles: usize,
    cols: usize,
    rows: usize,
) -> Vec<bool> {
    let total = cols.saturating_mul(rows);
    if centers.is_empty() {
        return vec![true; total];
    }
    let reach = chunk_tiles as f32 * (CHART_RADIUS_CHUNKS as f32 + 0.5);
    let mut out = vec![false; total];
    for row in 0..rows {
        for col in 0..cols {
            let cx = (col as f32 + 0.5) * chunk_tiles as f32;
            let cy = (row as f32 + 0.5) * chunk_tiles as f32;
            out[row * cols + col] = centers.iter().any(|(tx, ty)| {
                let dx = wrap_dx(cx, *tx);
                let dy = cy - ty;
                dx * dx + dy * dy <= reach * reach
            });
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Cached derived geometry
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Segment {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
}

#[derive(Clone, Copy, Debug)]
struct OreDot {
    x: f32,
    y: f32,
    richness: f32,
}

/// Round road joint: turns, T-junctions, crossroads and dead ends get a dab
/// of surface so the strategic map does not read as rectangles made of
/// one-pixel threads.
#[derive(Clone, Copy, Debug)]
struct RoadNode {
    x: f32,
    y: f32,
    radius: f32,
}

#[derive(Default)]
struct GeometryCache {
    water: Vec<Segment>,
    roads: Vec<Segment>,
    road_nodes: Vec<RoadNode>,
    bridges: Vec<(f32, f32)>,
    ore: Vec<OreDot>,
}

impl GeometryCache {
    fn build(planet: &Planet) -> Self {
        let mut water = Vec::new();
        let mut roads = Vec::new();
        let mut road_nodes = Vec::new();
        let mut bridges = Vec::new();

        // Horizontal runs are cheap polylines: one segment per contiguous run
        // instead of one primitive per tile.
        for y in 0..GRID_H {
            let row = y * GRID_W;
            let mut run: Option<usize> = None;
            for x in 0..=GRID_W {
                let wet = x < GRID_W && planet.river[row + x];
                if wet && run.is_none() {
                    run = Some(x);
                } else if !wet {
                    if let Some(start) = run.take() {
                        if x - start >= 1 {
                            water.push(Segment {
                                x0: start as f32,
                                y0: y as f32 + 0.5,
                                x1: x as f32,
                                y1: y as f32 + 0.5,
                            });
                        }
                    }
                }
            }
            let mut road_run: Option<usize> = None;
            for x in 0..=GRID_W {
                let paved = x < GRID_W && planet.road[row + x] >= ROAD_TILE_MIN;
                if paved && road_run.is_none() {
                    road_run = Some(x);
                } else if !paved {
                    if let Some(start) = road_run.take() {
                        if x - start >= 1 {
                            roads.push(Segment {
                                x0: start as f32,
                                y0: y as f32 + 0.5,
                                x1: x as f32,
                                y1: y as f32 + 0.5,
                            });
                        }
                    }
                }
            }
        }
        for x in 0..GRID_W {
            let mut run: Option<usize> = None;
            for y in 0..=GRID_H {
                let wet = y < GRID_H && planet.river[y * GRID_W + x];
                if wet && run.is_none() {
                    run = Some(y);
                } else if !wet {
                    if let Some(start) = run.take() {
                        if y - start >= 2 {
                            water.push(Segment {
                                x0: x as f32 + 0.5,
                                y0: start as f32,
                                x1: x as f32 + 0.5,
                                y1: y as f32,
                            });
                        }
                    }
                }
            }
            let mut road_run: Option<usize> = None;
            for y in 0..=GRID_H {
                let paved = y < GRID_H && planet.road[y * GRID_W + x] >= ROAD_TILE_MIN;
                if paved && road_run.is_none() {
                    road_run = Some(y);
                } else if !paved {
                    if let Some(start) = road_run.take() {
                        if y - start >= 2 {
                            roads.push(Segment {
                                x0: x as f32 + 0.5,
                                y0: start as f32,
                                x1: x as f32 + 0.5,
                                y1: y as f32,
                            });
                        }
                    }
                }
            }
        }

        // Rounded road joints from the derived 15-mask autotile. Only
        // non-straight tiles need a node, and the list is bounded so a huge
        // road network can never balloon the strategic draw.
        const ROAD_NODE_CAP: usize = 4_096;
        'tiles: for y in 0..GRID_H {
            for x in 0..GRID_W {
                let idx = y * GRID_W + x;
                if planet.road[idx] < ROAD_TILE_MIN {
                    continue;
                }
                let surface = crate::sim::planet::RoadSurface::from_u8(planet.road_surface[idx]);
                let art = crate::sim::terrain_autotile::road_autotile_at(
                    planet, x, y, surface,
                );
                let tile = art.tile;
                if !(tile.is_turn()
                    || tile.is_t_junction()
                    || tile.is_crossroads()
                    || tile.is_dead_end())
                {
                    continue;
                }
                road_nodes.push(RoadNode {
                    x: x as f32 + 0.5,
                    y: y as f32 + 0.5,
                    radius: (art.surface.width_tiles() * 0.30).clamp(0.5, 1.8),
                });
                if road_nodes.len() >= ROAD_NODE_CAP {
                    break 'tiles;
                }
            }
        }

        // Crossings are sparse and always worth a dedicated marker.
        for (idx, &kind) in planet.crossing.iter().enumerate() {
            let crossing = CrossingKind::from_u8(kind);
            if crossing.is_crossing() {
                bridges.push(((idx % GRID_W) as f32 + 0.5, (idx / GRID_W) as f32 + 0.5));
            }
        }
        bridges.truncate(4_096);

        // Ore hotspots: sample every fourth tile and keep the strongest.
        let mut ore = Vec::new();
        for y in (0..GRID_H).step_by(4) {
            for x in (0..GRID_W).step_by(4) {
                let idx = y * GRID_W + x;
                let richness = planet.ore[idx];
                if richness > 0.52 && !planet.biome[idx].is_water() {
                    ore.push(OreDot {
                        x: x as f32 + 2.0,
                        y: y as f32 + 2.0,
                        richness,
                    });
                }
            }
        }
        ore.sort_by(|a, b| b.richness.total_cmp(&a.richness));
        ore.truncate(900);

        Self {
            water,
            roads,
            road_nodes,
            bridges,
            ore,
        }
    }
}

// ---------------------------------------------------------------------------
// Actions returned to the app
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
pub struct MapAction {
    pub select_tile: Option<(usize, usize)>,
    pub select_tribe: Option<u32>,
    /// Fly into the normal Earth surface camera at this world position.
    pub open_earth: Option<Vec2>,
}

// ---------------------------------------------------------------------------
// Map screen state
// ---------------------------------------------------------------------------

pub struct MapScreen {
    pub layers: MapLayers,
    pub camera: MapCamera,
    texture: Option<TextureHandle>,
    texture_tick: Option<u64>,
    texture_seed: u64,
    texture_age: f32,
    pub texture_builds: u64,
    geometry: GeometryCache,
    /// Last hovered tile, for the coordinate readout under the cursor.
    hover_tile: Option<(usize, usize)>,
}

impl Default for MapScreen {
    fn default() -> Self {
        Self {
            layers: MapLayers::default(),
            camera: MapCamera::default(),
            texture: None,
            texture_tick: None,
            texture_seed: 0,
            texture_age: TEXTURE_REFRESH_SECS,
            texture_builds: 0,
            geometry: GeometryCache::default(),
            hover_tile: None,
        }
    }
}

impl MapScreen {
    fn ensure_texture(&mut self, ctx: &egui::Context, sim: &Simulation, dt: f32) {
        self.texture_age += dt;
        let bucket = sim.total_ticks / TICK_BUCKET;
        let seed_changed = self.texture_seed != sim.seed;
        let due = self.texture_tick != Some(bucket) && self.texture_age >= TEXTURE_REFRESH_SECS;
        if self.texture.is_some() && !seed_changed && !due {
            return;
        }
        self.texture_age = 0.0;
        self.texture_tick = Some(bucket);
        self.texture_seed = sim.seed;
        self.texture_builds += 1;
        self.geometry = GeometryCache::build(&sim.planet);

        // A strategic map is always daylit; the day/night wash belongs to the
        // surface camera, not to the atlas.
        let rgba = sim.planet.render_rgba(0.0, 0.0, MapOverlay::Biome);
        let img = ColorImage::from_rgba_unmultiplied([TEX_W, TEX_H], &rgba);
        match &mut self.texture {
            Some(tex) => tex.set(img, TextureOptions::LINEAR),
            None => {
                self.texture =
                    Some(ctx.load_texture("strategic_planet", img, TextureOptions::LINEAR));
            }
        }
    }

    /// Main viewport render. `rect` is the full central viewport.
    pub fn draw(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        response: &Response,
        sim: &Simulation,
        selected_tile: Option<(usize, usize)>,
        selected_tribe: Option<u32>,
    ) -> MapAction {
        let dt = ui.ctx().input(|i| i.stable_dt).clamp(0.001, 0.1);
        self.ensure_texture(ui.ctx(), sim, dt);
        if self.camera.fit_pending {
            self.camera.fit(rect);
        }

        if response.dragged() {
            self.camera.pan(response.drag_delta(), rect);
        }
        if response.hovered() {
            let scroll = ui.ctx().input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.1 {
                if let Some(ptr) = response.hover_pos() {
                    let factor = (1.0 + scroll * 0.0025).clamp(0.75, 1.35);
                    self.camera.zoom_about(ptr, factor, rect);
                }
            }
            self.hover_tile = response
                .hover_pos()
                .map(|p| tile_at(self.camera.screen_to_world(p, rect)));
        } else {
            self.hover_tile = None;
        }

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, theme::BG_VOID);
        let map_rect = self.camera.map_rect(rect);
        let zoom = self.camera.zoom;

        if let Some(tex) = &self.texture {
            // The planet is cylindrical. Painting the nearest copy (and the
            // two adjacent copies when the viewport straddles the seam) costs
            // at most three draw calls and keeps the map continuous while
            // panning across longitude 0.
            let shift = GRID_W as f32 * zoom;
            for k in -1..=1 {
                let copy = map_rect.translate(Vec2::new(k as f32 * shift, 0.0));
                if !rect.intersects(copy) {
                    continue;
                }
                painter.image(tex.id(), copy, super::UV_NORMAL, Color32::WHITE);
                if !self.layers.biomes {
                    painter.rect_filled(copy, 0.0, Color32::from_rgba_unmultiplied(4, 8, 15, 150));
                }
            }
        } else {
            painter.rect_filled(map_rect, 0.0, theme::BG_INSET);
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "SURVEYING PLANET...",
                theme::pixel_soft_font(9.0),
                theme::TEXT_FAINT,
            );
        }

        if !self.layers.biomes && self.texture.is_none() {
            painter.rect_filled(
                map_rect,
                0.0,
                Color32::from_rgba_unmultiplied(4, 8, 15, 150),
            );
        }

        let chunk_cols = GRID_W / crate::sim::planet::CHUNK_TILES;
        let chunk_rows = GRID_H / crate::sim::planet::CHUNK_TILES;
        let centers: Vec<(f32, f32)> = sim
            .civ
            .tribes
            .iter()
            .map(|t| (t.center_x, t.center_y))
            .collect();
        let explored = explored_chunks(
            &centers,
            crate::sim::planet::CHUNK_TILES,
            chunk_cols,
            chunk_rows,
        );

        if self.layers.chunks {
            self.draw_chunks(
                &painter, rect, map_rect, zoom, &explored, chunk_cols, chunk_rows,
            );
        }
        if self.layers.water {
            self.draw_water(&painter, rect, map_rect, zoom);
        }
        if self.layers.roads {
            self.draw_roads(&painter, rect, map_rect, zoom);
        }
        if self.layers.borders {
            self.draw_borders(&painter, rect, sim, selected_tribe);
        }
        if self.layers.resources {
            self.draw_resources(&painter, rect, map_rect, zoom);
        }
        if self.layers.hazards {
            self.draw_hazards(&painter, rect, sim, ui.ctx());
        }
        if self.layers.settlements {
            self.draw_settlements(&painter, rect, sim, selected_tribe);
        }

        // Selection and hover rings are painted after all dots so they stay
        // readable against dense settlement clusters.
        if let Some((tx, ty)) = selected_tile {
            let pos = self
                .camera
                .world_to_screen(Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5), rect);
            let half = (zoom * 0.75).clamp(3.0, 14.0);
            let r = Rect::from_center_size(pos, Vec2::splat(half * 2.0));
            painter.rect_stroke(r, 0.0, Stroke::new(1.6, theme::GOLD), StrokeKind::Outside);
            painter.circle_stroke(
                pos,
                half,
                Stroke::new(1.0, theme::GOLD.gamma_multiply(0.55)),
            );
        }
        if let Some((tx, ty)) = self.hover_tile {
            if selected_tile != Some((tx, ty)) {
                let pos = self
                    .camera
                    .world_to_screen(Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5), rect);
                let half = (zoom * 0.55).clamp(2.0, 9.0);
                painter.rect_stroke(
                    Rect::from_center_size(pos, Vec2::splat(half * 2.0)),
                    0.0,
                    Stroke::new(1.0, theme::CYAN.gamma_multiply(0.55)),
                    StrokeKind::Outside,
                );
            }
        }

        // Frame, cartographic furniture and readouts.
        painter.rect_stroke(
            rect.shrink(1.0),
            0.0,
            Stroke::new(1.0, theme::STROKE_DIM),
            StrokeKind::Inside,
        );
        self.draw_furniture(&painter, rect, sim, selected_tile);
        self.draw_tile_card(&painter, rect, sim, selected_tile);

        let mut action = MapAction::default();
        let world = response
            .interact_pointer_pos()
            .map(|p| self.camera.screen_to_world(p, rect));

        if response.double_clicked() {
            if let Some(world) = world {
                let (tx, ty) = tile_at(world);
                action.select_tile = Some((tx, ty));
                action.open_earth = Some(Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5));
            }
        } else if response.clicked() {
            if let (Some(world), Some(pointer)) = (world, response.interact_pointer_pos()) {
                // A click close to a settlement flies there immediately; any
                // other click selects the tile and its owning territory.
                let mut nearest: Option<(f32, u32, f32, f32)> = None;
                for tribe in &sim.civ.tribes {
                    let pos = self
                        .camera
                        .world_to_screen(Vec2::new(tribe.center_x, tribe.center_y), rect);
                    let d = pos.distance(pointer);
                    if d <= 13.0 && nearest.map(|(bd, ..)| d < bd).unwrap_or(true) {
                        nearest = Some((d, tribe.id, tribe.center_x, tribe.center_y));
                    }
                }
                if let Some((_, id, x, y)) = nearest {
                    action.select_tribe = Some(id);
                    let (tx, ty) = tile_at(Vec2::new(x, y));
                    action.select_tile = Some((tx, ty));
                    action.open_earth = Some(Vec2::new(x, y));
                } else {
                    let (tx, ty) = tile_at(world);
                    action.select_tile = Some((tx, ty));
                    action.select_tribe = tribe_at(sim, world.x, world.y);
                }
            }
        }
        action
    }

    // -- layer passes -------------------------------------------------------

    fn draw_chunks(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        map_rect: Rect,
        zoom: f32,
        explored: &[bool],
        cols: usize,
        rows: usize,
    ) {
        let chunk = crate::sim::planet::CHUNK_TILES as f32;
        let grid = Stroke::new(1.0, theme::CYAN.gamma_multiply(0.10));
        for row in 0..rows {
            for col in 0..cols {
                let world = Vec2::new(col as f32 * chunk, row as f32 * chunk);
                let min = world_to_screen(world, self.camera.center, zoom, rect.center());
                let max = Pos2::new(min.x + chunk * zoom, min.y + chunk * zoom);
                let r = Rect::from_min_max(min, max).intersect(rect);
                if r.width() <= 0.0 || r.height() <= 0.0 {
                    continue;
                }
                if !explored.get(row * cols + col).copied().unwrap_or(true) {
                    painter.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(3, 6, 12, 92));
                }
                painter.rect_stroke(r, 0.0, grid, StrokeKind::Inside);
            }
        }
        let _ = map_rect;
    }

    fn draw_water(&self, painter: &egui::Painter, rect: Rect, map_rect: Rect, zoom: f32) {
        let stroke = Stroke::new(
            (zoom * 0.55).clamp(1.0, 2.6),
            Color32::from_rgba_unmultiplied(72, 166, 232, 205),
        );
        for seg in &self.geometry.water {
            let a = world_to_screen(
                Vec2::new(seg.x0, seg.y0),
                self.camera.center,
                zoom,
                rect.center(),
            );
            let b = world_to_screen(
                Vec2::new(seg.x1, seg.y1),
                self.camera.center,
                zoom,
                rect.center(),
            );
            if !rect.intersects(Rect::from_two_pos(a, b).expand(2.0)) {
                continue;
            }
            painter.line_segment([a, b], stroke);
        }
        let _ = map_rect;
    }

    fn draw_roads(&self, painter: &egui::Painter, rect: Rect, map_rect: Rect, zoom: f32) {
        let stroke = Stroke::new(
            (zoom * 0.42).clamp(1.0, 2.0),
            Color32::from_rgba_unmultiplied(222, 196, 146, 220),
        );
        for seg in &self.geometry.roads {
            let a = world_to_screen(
                Vec2::new(seg.x0, seg.y0),
                self.camera.center,
                zoom,
                rect.center(),
            );
            let b = world_to_screen(
                Vec2::new(seg.x1, seg.y1),
                self.camera.center,
                zoom,
                rect.center(),
            );
            if !rect.intersects(Rect::from_two_pos(a, b).expand(2.0)) {
                continue;
            }
            painter.line_segment([a, b], stroke);
        }
        // Round the joints so bends and junctions read as a worn path rather
        // than overlapping rectangles. Radius follows the road surface class.
        let node_colour = Color32::from_rgba_unmultiplied(222, 196, 146, 210);
        for node in &self.geometry.road_nodes {
            let p = world_to_screen(
                Vec2::new(node.x, node.y),
                self.camera.center,
                zoom,
                rect.center(),
            );
            let r = (node.radius * zoom).clamp(0.8, 4.5);
            if rect.contains(p) {
                painter.circle_filled(p, r, node_colour);
            }
        }
        let bridge_r = (zoom * 0.55).clamp(1.2, 3.2);
        for &(x, y) in &self.geometry.bridges {
            let p = world_to_screen(Vec2::new(x, y), self.camera.center, zoom, rect.center());
            if !rect.contains(p) {
                continue;
            }
            painter.circle_filled(p, bridge_r, Color32::from_rgb(174, 216, 238));
            painter.circle_stroke(
                p,
                bridge_r,
                Stroke::new(1.0, Color32::from_rgb(58, 100, 132)),
            );
        }
        let _ = map_rect;
    }

    fn draw_borders(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        sim: &Simulation,
        selected_tribe: Option<u32>,
    ) {
        let zoom = self.camera.zoom;
        for tribe in &sim.civ.tribes {
            let center = self
                .camera
                .world_to_screen(Vec2::new(tribe.center_x, tribe.center_y), rect);
            let radius = (tribe.territory_radius * zoom).max(3.0);
            if !rect.intersects(Rect::from_center_size(center, Vec2::splat(radius * 2.0))) {
                continue;
            }
            let color = Color32::from_rgb(tribe.color[0], tribe.color[1], tribe.color[2]);
            painter.circle_filled(
                center,
                radius,
                Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 18),
            );
            painter.circle_stroke(
                center,
                radius,
                Stroke::new(
                    if selected_tribe == Some(tribe.id) {
                        2.2
                    } else {
                        1.1
                    },
                    color.gamma_multiply(if selected_tribe == Some(tribe.id) {
                        0.95
                    } else {
                        0.62
                    }),
                ),
            );
            // Cartographic tick marks every 45 degrees make the disc read as a
            // surveyed border rather than a debug circle.
            if radius > 14.0 {
                for k in 0..8 {
                    let a = k as f32 / 8.0 * TAU;
                    let inner = Vec2::new(a.cos(), a.sin()) * (radius - 3.0);
                    let outer = Vec2::new(a.cos(), a.sin()) * (radius + 3.0);
                    painter.line_segment(
                        [center + inner, center + outer],
                        Stroke::new(1.0, color.gamma_multiply(0.55)),
                    );
                }
            }
        }
    }

    fn draw_resources(&self, painter: &egui::Painter, rect: Rect, map_rect: Rect, zoom: f32) {
        for dot in &self.geometry.ore {
            let p = world_to_screen(
                Vec2::new(dot.x, dot.y),
                self.camera.center,
                zoom,
                rect.center(),
            );
            if !rect.contains(p) {
                continue;
            }
            let t = ((dot.richness - 0.52) / 0.48).clamp(0.0, 1.0);
            let color = Color32::from_rgb(
                (244.0 - 34.0 * t) as u8,
                (190.0 - 50.0 * t) as u8,
                (84.0 + 10.0 * t) as u8,
            );
            let r = (1.0 + t * 1.8 + zoom * 0.10).clamp(1.2, 4.0);
            painter.circle_filled(
                p,
                r,
                Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 195),
            );
        }
        let _ = map_rect;
    }

    fn draw_hazards(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        sim: &Simulation,
        ctx: &egui::Context,
    ) {
        let zoom = self.camera.zoom;
        for episode in &sim.weather.episodes {
            let p = self
                .camera
                .world_to_screen(Vec2::new(episode.x, episode.y), rect);
            let r = (episode.radius * zoom).max(5.0);
            if !rect.intersects(Rect::from_center_size(p, Vec2::splat(r * 2.0))) {
                continue;
            }
            let color = match episode.kind {
                EpisodeKind::Drought => theme::AMBER,
                EpisodeKind::Storm => theme::BLUE,
            };
            let alpha = (episode.intensity.clamp(0.0, 1.0) * 42.0) as u8;
            painter.circle_filled(
                p,
                r,
                Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha.max(10)),
            );
            painter.circle_stroke(p, r, Stroke::new(1.2, color.gamma_multiply(0.65)));
            if zoom >= 1.4 {
                painter.text(
                    p,
                    Align2::CENTER_CENTER,
                    episode.kind.name().to_uppercase(),
                    theme::pixel_soft_font(7.0),
                    color.gamma_multiply(0.85),
                );
            }
        }
        for disaster in &sim.hazards.disasters {
            let c = disaster.kind.color();
            let color = Color32::from_rgb(c[0], c[1], c[2]);
            let p = self
                .camera
                .world_to_screen(Vec2::new(disaster.x, disaster.y), rect);
            let r = (disaster.radius * zoom).max(4.0);
            if !rect.intersects(Rect::from_center_size(p, Vec2::splat(r * 2.0))) {
                continue;
            }
            painter.circle_filled(
                p,
                r,
                Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 34),
            );
            painter.circle_stroke(p, r, Stroke::new(1.6, color));
            painter.circle_filled(p, 2.4, color);
        }
        for incident in &sim.hazards.incidents {
            if !incident.is_active() {
                continue;
            }
            let c = incident.kind.color();
            let color = Color32::from_rgb(c[0], c[1], c[2]);
            let p = self
                .camera
                .world_to_screen(Vec2::new(incident.x, incident.y), rect);
            if !rect.contains(p) {
                continue;
            }
            painter.circle_filled(p, 3.0, color);
            painter.circle_stroke(p, 6.0, Stroke::new(1.0, color.gamma_multiply(0.7)));
        }

        // Active fire fronts: sampled on a fixed stride so this pass stays
        // bounded no matter how many tiles are burning.
        for y in (0..GRID_H).step_by(10) {
            for x in (0..GRID_W).step_by(10) {
                let fire = sim.planet.fire[y * GRID_W + x];
                if fire <= 0.03 {
                    continue;
                }
                let p = self
                    .camera
                    .world_to_screen(Vec2::new(x as f32 + 5.0, y as f32 + 5.0), rect);
                if !rect.contains(p) {
                    continue;
                }
                let a = (fire.clamp(0.0, 1.0) * 210.0) as u8;
                painter.circle_filled(
                    p,
                    (zoom * 0.7).clamp(1.2, 3.0),
                    Color32::from_rgba_unmultiplied(255, 132, 44, a),
                );
            }
        }

        // Rainfall sampling on the 40x20 weather region grid keeps the weather
        // pass at 800 reads per frame.
        let _ = (REGION_W, REGION_H);
        for gy in 0..20 {
            for gx in 0..40 {
                let wx = (gx as f32 + 0.5) / 40.0 * GRID_W as f32;
                let wy = (gy as f32 + 0.5) / 20.0 * GRID_H as f32;
                let idx = sim.planet.idx_at(wx, wy);
                let rain = sim.planet.rainfall[idx];
                if rain <= 0.58 {
                    continue;
                }
                let p = self.camera.world_to_screen(Vec2::new(wx, wy), rect);
                if !rect.contains(p) {
                    continue;
                }
                let a = ((rain - 0.58) * 210.0).clamp(0.0, 120.0) as u8;
                painter.line_segment(
                    [p, p + Vec2::new(-2.0, 5.0)],
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(160, 205, 255, a)),
                );
            }
        }
        let _ = ctx;
    }

    fn draw_settlements(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        sim: &Simulation,
        selected_tribe: Option<u32>,
    ) {
        let zoom = self.camera.zoom;
        let mut labels: Vec<(usize, Pos2, String, Vec2)> = Vec::new();
        for (i, tribe) in sim.civ.tribes.iter().enumerate() {
            let pos = self
                .camera
                .world_to_screen(Vec2::new(tribe.center_x, tribe.center_y), rect);
            if !rect.expand(24.0).contains(pos) {
                continue;
            }
            let color = Color32::from_rgb(tribe.color[0], tribe.color[1], tribe.color[2]);
            let pop = tribe.member_count.max(1) as f32;
            let r = (2.2 + pop.sqrt() * 0.26).clamp(2.6, 7.0);
            painter.circle_filled(pos, r + 1.4, Color32::from_rgba_unmultiplied(4, 7, 12, 210));
            if zoom >= 5.0 {
                let roof = Rect::from_center_size(
                    pos + Vec2::new(0.0, -r * 0.15),
                    Vec2::new(r * 1.7, r * 0.7),
                );
                painter.rect_filled(roof, 1.0, color);
                painter.rect_filled(
                    Rect::from_center_size(pos + Vec2::new(0.0, r * 0.35), Vec2::new(r * 1.15, r * 0.7)),
                    0.0,
                    Color32::from_rgb(
                        tribe.color[0].saturating_sub(30),
                        tribe.color[1].saturating_sub(24),
                        tribe.color[2].saturating_sub(18),
                    ),
                );
            } else {
                painter.circle_filled(pos, r, color);
            }
            painter.circle_stroke(pos, r, Stroke::new(1.0, Color32::from_rgb(8, 13, 20)));
            if selected_tribe == Some(tribe.id) {
                painter.circle_stroke(pos, r + 3.5, Stroke::new(1.8, theme::GOLD));
            }
            let label = format!(
                "{}  {}",
                tribe.name,
                theme::thousands(tribe.member_count as u64)
            );
            let width = label.chars().count() as f32 * 4.7 + 10.0;
            labels.push((i, pos, label, Vec2::new(width, 12.0)));
        }

        // Biggest populations get first claim on label space.
        labels.sort_by(|a, b| {
            let pa = sim.civ.tribes[a.0].member_count;
            let pb = sim.civ.tribes[b.0].member_count;
            pb.cmp(&pa)
        });
        let candidates: Vec<LabelCandidate> = labels
            .iter()
            .map(|(_, pos, _, size)| LabelCandidate {
                rect: Rect::from_center_size(Pos2::new(pos.x, pos.y - 11.0), *size),
            })
            .collect();
        let keep = cull_labels(&candidates, rect.shrink(4.0), 2.0);
        for i in keep {
            let (_, pos, label, size) = &labels[i];
            let r = Rect::from_center_size(Pos2::new(pos.x, pos.y - 11.0), *size);
            painter.rect_filled(r, 2.0, Color32::from_rgba_unmultiplied(5, 9, 16, 205));
            painter.rect_stroke(
                r,
                2.0,
                Stroke::new(1.0, theme::STROKE_DIM),
                StrokeKind::Inside,
            );
            painter.text(
                r.center(),
                Align2::CENTER_CENTER,
                label,
                theme::pixel_soft_font(7.2),
                theme::TEXT,
            );
        }
        let _ = zoom;
    }

    // -- furniture ----------------------------------------------------------

    fn draw_furniture(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        sim: &Simulation,
        _selected_tile: Option<(usize, usize)>,
    ) {
        painter.text(
            rect.left_top() + Vec2::new(12.0, 12.0),
            Align2::LEFT_TOP,
            "PLANETARY ATLAS",
            theme::pixel_font(10.0),
            theme::GOLD,
        );
        painter.text(
            rect.left_top() + Vec2::new(12.0, 26.0),
            Align2::LEFT_TOP,
            format!(
                "{} x {}  ·  {} settlements  ·  {:.0}% land",
                GRID_W,
                GRID_H,
                sim.civ.tribes.len(),
                sim.planet.land_tiles as f32 / (GRID_W * GRID_H) as f32 * 100.0
            ),
            theme::pixel_soft_font(6.8),
            theme::TEXT_FAINT,
        );

        // Compass rose, top right.
        let c = rect.right_top() + Vec2::new(-36.0, 38.0);
        painter.circle_stroke(c, 14.0, Stroke::new(1.0, theme::STROKE));
        painter.text(
            c + Vec2::new(0.0, -18.0),
            Align2::CENTER_CENTER,
            "N",
            theme::pixel_font(8.0),
            theme::GOLD,
        );
        painter.line_segment(
            [c + Vec2::new(0.0, -9.0), c + Vec2::new(0.0, 9.0)],
            Stroke::new(1.0, theme::STROKE_HI),
        );
        painter.line_segment(
            [c + Vec2::new(-6.0, 5.0), c + Vec2::new(0.0, 9.0)],
            Stroke::new(1.0, theme::STROKE_HI),
        );
        painter.line_segment(
            [c + Vec2::new(6.0, 5.0), c + Vec2::new(0.0, 9.0)],
            Stroke::new(1.0, theme::STROKE_HI),
        );

        // Scale bar, bottom right.
        let zoom = self.camera.zoom;
        let bar_tiles = if zoom * 100.0 < rect.width() * 0.32 {
            100.0
        } else if zoom * 50.0 < rect.width() * 0.32 {
            50.0
        } else {
            10.0
        };
        let bar_w = (bar_tiles * zoom).clamp(18.0, rect.width() * 0.5);
        let y = rect.bottom() - 18.0;
        let x1 = rect.right() - 16.0;
        let x0 = x1 - bar_w;
        let stroke = Stroke::new(1.2, theme::TEXT_DIM);
        painter.line_segment([Pos2::new(x0, y), Pos2::new(x1, y)], stroke);
        painter.line_segment([Pos2::new(x0, y - 4.0), Pos2::new(x0, y + 4.0)], stroke);
        painter.line_segment([Pos2::new(x1, y - 4.0), Pos2::new(x1, y + 4.0)], stroke);
        painter.text(
            Pos2::new((x0 + x1) * 0.5, y - 6.0),
            Align2::CENTER_BOTTOM,
            format!("{bar_tiles:.0} TILES"),
            theme::pixel_soft_font(6.6),
            theme::TEXT_FAINT,
        );

        if let Some((tx, ty)) = self.hover_tile {
            painter.text(
                rect.right_top() + Vec2::new(-12.0, 68.0),
                Align2::RIGHT_TOP,
                format!("TILE {tx:04}, {ty:03}"),
                egui::FontId::monospace(9.0),
                theme::TEXT_DIM,
            );
        }
    }

    fn draw_tile_card(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        sim: &Simulation,
        selected_tile: Option<(usize, usize)>,
    ) {
        let Some((tx, ty)) = selected_tile else {
            return;
        };
        let idx = ty.min(GRID_H - 1) * GRID_W + tx.min(GRID_W - 1);
        let biome = sim.planet.biome[idx];
        let owner = tribe_at(sim, tx as f32 + 0.5, ty as f32 + 0.5)
            .and_then(|id| sim.civ.tribes.iter().find(|t| t.id == id));
        let crossing = CrossingKind::from_u8(sim.planet.crossing[idx]);
        let mut bits = vec![
            biome.name().to_string(),
            format!("{:.0} m", sim.planet.elevation[idx] * 3200.0),
            format!("{:.0} C", sim.planet.temp[idx]),
        ];
        if sim.planet.river[idx] {
            bits.push("water".to_string());
        }
        if sim.planet.road[idx] >= ROAD_TILE_MIN {
            bits.push("road".to_string());
        }
        if crossing.is_crossing() {
            bits.push(crossing.name().to_lowercase());
        }
        if sim.planet.ore[idx] > 0.35 {
            bits.push(format!("ore {:.0}%", sim.planet.ore[idx] * 100.0));
        }
        let owner_text = owner
            .map(|t| format!("  ·  {}", t.name))
            .unwrap_or_default();
        let text = format!(
            "TILE {tx:04},{ty:03}  ·  {}{owner_text}",
            bits.join("  ·  ")
        );
        let font = egui::FontId::monospace(9.0);
        let galley = painter.layout_no_wrap(text, font, theme::TEXT);
        let origin = Pos2::new(rect.left() + 12.0, rect.bottom() - 36.0);
        let box_rect = Rect::from_min_size(
            origin - Vec2::new(7.0, 5.0),
            galley.size() + Vec2::new(14.0, 10.0),
        );
        painter.rect_filled(
            box_rect,
            3.0,
            Color32::from_rgba_unmultiplied(6, 10, 18, 224),
        );
        painter.rect_stroke(
            box_rect,
            3.0,
            Stroke::new(1.0, theme::STROKE_DIM),
            StrokeKind::Inside,
        );
        painter.galley(origin, galley, theme::TEXT);
    }

    // -- side panel ---------------------------------------------------------

    /// Left rail for the strategic view: layer switches, planet overview and
    /// navigation. Returns any Earth jump requested by the buttons.
    pub fn controls(
        &mut self,
        ui: &mut Ui,
        sim: &Simulation,
        selected_tile: Option<(usize, usize)>,
        selected_tribe: Option<u32>,
    ) -> MapAction {
        let mut action = MapAction::default();
        super::menu_panel_header(ui, "STRATEGIC MAP", "PLANETARY ATLAS", theme::GOLD);
        ui.add_space(4.0);
        ui.label(
            RichText::new("Whole-planet survey, layers and strategic selection.")
                .font(theme::pixel_soft_font(7.2))
                .color(theme::TEXT_FAINT),
        );
        ui.add_space(6.0);

        theme::section_card(ui, "Layers", theme::CYAN, |ui| {
            ui.horizontal(|ui| {
                if theme::toolbar_button(ui, "ALL", false)
                    .on_hover_text("Show every strategic layer")
                    .clicked()
                {
                    self.layers.set_all(true);
                }
                if theme::toolbar_button(ui, "NONE", false)
                    .on_hover_text("Hide every overlay layer")
                    .clicked()
                {
                    self.layers.set_all(false);
                }
                if theme::toolbar_button(ui, "CORE", false)
                    .on_hover_text("Restore the default cartographic layers")
                    .clicked()
                {
                    self.layers = MapLayers::default();
                }
            });
            ui.add_space(3.0);
            for layer in MapLayer::ALL {
                let mut on = self.layers.get(layer);
                let changed = ui
                    .checkbox(&mut on, layer.label())
                    .on_hover_text(layer.description())
                    .changed();
                if changed {
                    self.layers.set(layer, on);
                }
            }
            theme::caption(ui, format!("{} of 8 layers active", self.layers.count_on()));
        });

        theme::section_card(ui, "Overview", theme::GOLD, |ui| {
            let land_pct = sim.planet.land_tiles as f32 / (GRID_W * GRID_H) as f32 * 100.0;
            theme::stat_row(ui, "Land", &format!("{land_pct:.1}%"), theme::TEAL);
            theme::stat_row(
                ui,
                "Settlements",
                &sim.civ.tribes.len().to_string(),
                theme::GREEN,
            );
            theme::stat_row(
                ui,
                "Population",
                &theme::thousands(sim.beings.len() as u64),
                theme::TEXT,
            );
            let active_hazards = sim.hazards.disasters.len()
                + sim
                    .hazards
                    .incidents
                    .iter()
                    .filter(|i| i.is_active())
                    .count()
                + sim.weather.episodes.len();
            theme::stat_row(
                ui,
                "Hazards",
                &active_hazards.to_string(),
                if active_hazards > 0 {
                    theme::AMBER
                } else {
                    theme::TEXT_DIM
                },
            );
            theme::stat_row(
                ui,
                "Mean rain",
                &format!("{:.0}%", sim.weather.mean_rainfall * 100.0),
                theme::BLUE,
            );
        });

        theme::section_card(ui, "Navigation", theme::BLUE, |ui| {
            ui.horizontal_wrapped(|ui| {
                if theme::toolbar_button(ui, "FIT PLANET", false).clicked() {
                    self.camera.fit_pending = true;
                }
                if theme::toolbar_button(ui, "1:1", false)
                    .on_hover_text("Show the world at native tile size")
                    .clicked()
                {
                    self.camera.zoom = 1.0;
                    self.camera.center = Vec2::new(GRID_W as f32 * 0.5, GRID_H as f32 * 0.5);
                    self.camera.fit_pending = false;
                }
            });
            theme::stat_row(
                ui,
                "Zoom",
                &format!("{:.2} px / tile", self.camera.zoom),
                theme::CYAN,
            );
            theme::stat_row(
                ui,
                "Camera",
                &format!(
                    "x {:04.0}  y {:03.0}",
                    self.camera.center.x, self.camera.center.y
                ),
                theme::TEXT_DIM,
            );
            theme::caption(ui, "Drag to pan · wheel to zoom around the cursor");
            theme::caption(
                ui,
                format!("Base texture rebuilds: {}", self.texture_builds),
            );
        });

        theme::section_card(ui, "Selection", theme::VIOLET, |ui| {
            let tribe = selected_tribe.and_then(|id| sim.civ.tribes.iter().find(|t| t.id == id));
            if let Some(tribe) = tribe {
                ui.label(
                    RichText::new(&tribe.name)
                        .size(theme::FONT_LABEL)
                        .strong()
                        .color(Color32::from_rgb(
                            tribe.color[0],
                            tribe.color[1],
                            tribe.color[2],
                        )),
                );
                theme::stat_row(
                    ui,
                    "People",
                    &theme::thousands(tribe.member_count as u64),
                    theme::GREEN,
                );
                theme::stat_row(
                    ui,
                    "Territory",
                    &format!("{:.0} tiles", tribe.territory_radius * 2.0),
                    theme::VIOLET,
                );
                theme::stat_row(ui, "Era", tribe.era.name(), theme::GOLD);
                if theme::action_button(ui, "OPEN ON EARTH", theme::CYAN).clicked() {
                    action.select_tribe = Some(tribe.id);
                    let (tx, ty) = tile_at(Vec2::new(tribe.center_x, tribe.center_y));
                    action.select_tile = Some((tx, ty));
                    action.open_earth = Some(Vec2::new(tribe.center_x, tribe.center_y));
                }
            } else if let Some((tx, ty)) = selected_tile {
                let idx = ty * GRID_W + tx;
                ui.label(
                    RichText::new(format!("Tile {tx:04}, {ty:03}"))
                        .font(theme::pixel_soft_font(8.0))
                        .color(theme::GOLD),
                );
                theme::stat_row(
                    ui,
                    "Biome",
                    sim.planet.biome[idx].name(),
                    biome_color(sim.planet.biome[idx]),
                );
                theme::stat_row(
                    ui,
                    "Temperature",
                    &format!("{:.1} C", sim.planet.temp[idx]),
                    theme::AMBER,
                );
                theme::stat_row(
                    ui,
                    "Ore",
                    &format!("{:.0}%", sim.planet.ore[idx] * 100.0),
                    theme::AMBER,
                );
                if theme::action_button(ui, "OPEN ON EARTH", theme::CYAN).clicked() {
                    action.open_earth = Some(Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5));
                }
            } else {
                theme::empty_state(
                    ui,
                    "◈",
                    "NOTHING SELECTED",
                    "Click a settlement to fly down, or click any tile to inspect it.",
                );
            }
            ui.add_space(2.0);
            theme::caption(
                ui,
                "Click a settlement to jump · double-click any tile to fly down",
            );
        });

        action
    }

    /// Right-hand inspector: legend + selected feature summary.
    pub fn inspector(
        &self,
        ui: &mut Ui,
        sim: &Simulation,
        selected_tile: Option<(usize, usize)>,
        selected_tribe: Option<u32>,
    ) {
        theme::section_card(ui, "Legend", theme::CYAN, |ui| {
            for layer in MapLayer::ALL {
                ui.horizontal(|ui| {
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(10.0, 10.0), Sense::hover());
                    ui.painter().rect_filled(
                        rect.shrink(1.0),
                        2.0,
                        if self.layers.get(layer) {
                            layer.color()
                        } else {
                            theme::STROKE_DIM
                        },
                    );
                    ui.add(
                        egui::Label::new(
                            RichText::new(layer.label()).size(theme::FONT_BODY).color(
                                if self.layers.get(layer) {
                                    theme::TEXT
                                } else {
                                    theme::TEXT_FAINT
                                },
                            ),
                        )
                        .wrap(),
                    );
                });
            }
        });

        if let Some(tribe) =
            selected_tribe.and_then(|id| sim.civ.tribes.iter().find(|t| t.id == id))
        {
            theme::section_card(ui, "Settlement", theme::GREEN, |ui| {
                ui.label(
                    RichText::new(&tribe.name)
                        .size(theme::FONT_LABEL)
                        .strong()
                        .color(Color32::from_rgb(
                            tribe.color[0],
                            tribe.color[1],
                            tribe.color[2],
                        )),
                );
                theme::stat_row(
                    ui,
                    "People",
                    &theme::thousands(tribe.member_count as u64),
                    theme::GREEN,
                );
                theme::stat_row(ui, "Era", tribe.era.name(), theme::GOLD);
                theme::stat_row(
                    ui,
                    "Buildings",
                    &tribe.buildings.len().to_string(),
                    theme::TEXT_DIM,
                );
                theme::stat_row(
                    ui,
                    "Food",
                    &format!("{:.0}", tribe.food_stock),
                    theme::AMBER,
                );
            });
        } else if let Some((tx, ty)) = selected_tile {
            let idx = ty.min(GRID_H - 1) * GRID_W + tx.min(GRID_W - 1);
            theme::section_card(ui, "Selected Tile", theme::VIOLET, |ui| {
                theme::stat_row(ui, "Coordinates", &format!("{tx:04}, {ty:03}"), theme::TEXT);
                theme::stat_row(
                    ui,
                    "Biome",
                    sim.planet.biome[idx].name(),
                    biome_color(sim.planet.biome[idx]),
                );
                theme::stat_row(
                    ui,
                    "Elevation",
                    &format!("{:.0} m", sim.planet.elevation[idx] * 3200.0),
                    theme::TEXT_DIM,
                );
                theme::stat_row(
                    ui,
                    "Temperature",
                    &format!("{:.1} C", sim.planet.temp[idx]),
                    theme::AMBER,
                );
                theme::stat_row(
                    ui,
                    "Ore",
                    &format!("{:.0}%", sim.planet.ore[idx] * 100.0),
                    theme::AMBER,
                );
                if sim.planet.river[idx] {
                    theme::stat_row(ui, "Water", "River / lake", theme::BLUE);
                }
                if sim.planet.road[idx] >= ROAD_TILE_MIN {
                    theme::stat_row(ui, "Road", "Paved route", theme::GOLD);
                }
            });
        }

        theme::section_card(ui, "Atlas Controls", theme::BLUE, |ui| {
            theme::stat_row(ui, "Drag", "Pan the planet", theme::TEXT_DIM);
            theme::stat_row(ui, "Wheel", "Zoom at cursor", theme::TEXT_DIM);
            theme::stat_row(
                ui,
                "Click",
                "Select tile / fly to settlement",
                theme::TEXT_DIM,
            );
            theme::stat_row(ui, "Double-click", "Fly down to Earth", theme::TEXT_DIM);
            theme::caption(
                ui,
                "Layer switches live in the left rail. The base surface texture is cached between simulation ticks.",
            );
        });
    }
}

fn tribe_at(sim: &Simulation, x: f32, y: f32) -> Option<u32> {
    let mut best: Option<(f32, u32)> = None;
    for tribe in &sim.civ.tribes {
        let dx = wrap_dx(x, tribe.center_x);
        let dy = y - tribe.center_y;
        let d2 = dx * dx + dy * dy;
        if d2 <= tribe.territory_radius * tribe.territory_radius
            && best.map(|(bd, _)| d2 < bd).unwrap_or(true)
        {
            best = Some((d2, tribe.id));
        }
    }
    best.map(|(_, id)| id)
}

fn biome_color(biome: Biome) -> Color32 {
    let c = biome.base_color();
    Color32::from_rgb(c[0], c[1], c[2])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn viewport() -> Rect {
        Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0))
    }

    #[test]
    fn layer_toggles_round_trip_and_count() {
        let mut layers = MapLayers::default();
        for layer in MapLayer::ALL {
            let before = layers.get(layer);
            layers.toggle(layer);
            assert_eq!(layers.get(layer), !before, "{}", layer.label());
            layers.toggle(layer);
            assert_eq!(layers.get(layer), before, "{}", layer.label());
            layers.set(layer, true);
            assert!(layers.get(layer));
            layers.set(layer, false);
            assert!(!layers.get(layer));
        }
        layers.set_all(true);
        assert_eq!(layers.count_on(), MapLayer::ALL.len());
        layers.set_all(false);
        assert_eq!(layers.count_on(), 0);
        let defaults = MapLayers::default();
        assert!(defaults.count_on() >= 5);
        assert!(!defaults.get(MapLayer::Resources));
    }

    #[test]
    fn fit_zoom_keeps_the_whole_planet_on_screen() {
        let z = fit_zoom(Vec2::new(1280.0, 720.0));
        assert!((z - 0.96).abs() < 1e-5, "zoom was {z}");
        assert!(GRID_W as f32 * z <= 1280.0 + 0.01);
        assert!(GRID_H as f32 * z <= 720.0 + 0.01);

        // Narrow viewport is width-constrained.
        let z2 = fit_zoom(Vec2::new(640.0, 640.0));
        assert!((z2 - 0.48).abs() < 1e-5);
        assert!(GRID_W as f32 * z2 <= 640.0 + 0.01);
        // Degenerate sizes must not divide by zero.
        assert_eq!(fit_zoom(Vec2::ZERO), 1.0);
    }

    #[test]
    fn world_screen_transform_round_trips() {
        let rect = viewport();
        let camera = MapCamera {
            center: Vec2::new(640.0, 320.0),
            zoom: 1.25,
            fit_pending: false,
        };
        for world in [
            Vec2::new(0.0, 0.0),
            Vec2::new(640.0, 320.0),
            Vec2::new(1279.5, 639.5),
            Vec2::new(12.0, 44.0),
        ] {
            let screen = camera.world_to_screen(world, rect);
            let back = camera.screen_to_world(screen, rect);
            let dx = wrap_dx(back.x, world.x);
            assert!(dx.abs() < 1e-3, "{world:?} -> {screen:?} -> {back:?}");
            assert!((back.y - world.y).abs() < 1e-3);
        }
        // Longitude wraps across the seam.
        let a = camera.world_to_screen(Vec2::new(0.0, 100.0), rect);
        let b = camera.world_to_screen(Vec2::new(GRID_W as f32, 100.0), rect);
        assert!((a.distance(b)).abs() < 1e-3);
        assert_eq!(tile_at(Vec2::new(-0.2, 640.0)), (GRID_W - 1, GRID_H - 1));
    }

    #[test]
    fn zoom_about_keeps_the_cursor_anchor_fixed() {
        let rect = viewport();
        let mut camera = MapCamera::default();
        camera.fit(rect);
        let anchor = Pos2::new(980.0, 210.0);
        let before = camera.screen_to_world(anchor, rect);
        camera.zoom_about(anchor, 2.2, rect);
        let after = camera.screen_to_world(anchor, rect);
        assert!((wrap_dx(before.x, after.x)).abs() < 0.002);
        assert!((before.y - after.y).abs() < 0.002);
        assert!(camera.zoom > fit_zoom(rect.size()));
        // Zoom is bounded and never collapses the planet to nothing.
        camera.zoom_about(anchor, 1e6, rect);
        assert!(camera.zoom <= MAX_MAP_ZOOM);
        camera.zoom_about(anchor, 1e-6, rect);
        assert!(camera.zoom >= fit_zoom(rect.size()) * 0.85 - 1e-3);
    }

    #[test]
    fn camera_clamps_latitude_and_wraps_longitude() {
        let rect = viewport();
        let zoom = 4.0;
        let north = clamp_center(Vec2::new(-3.0, -50.0), zoom, rect.size());
        assert_eq!(north.x, GRID_W as f32 - 3.0);
        let half_h = rect.height() * 0.5 / zoom;
        assert!(north.y >= half_h - 1e-4);

        let mut camera = MapCamera {
            center: Vec2::new(640.0, 320.0),
            zoom,
            fit_pending: false,
        };
        camera.pan(Vec2::new(10_000.0, 0.0), rect);
        assert!((0.0..GRID_W as f32).contains(&camera.center.x));
    }

    #[test]
    fn label_culling_drops_offscreen_and_overlapping_labels() {
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 300.0));
        let candidates = vec![
            LabelCandidate {
                rect: Rect::from_center_size(Pos2::new(100.0, 100.0), Vec2::new(80.0, 12.0)),
            },
            // Overlaps the first one -> culled.
            LabelCandidate {
                rect: Rect::from_center_size(Pos2::new(120.0, 104.0), Vec2::new(80.0, 12.0)),
            },
            // Clear of the first -> kept.
            LabelCandidate {
                rect: Rect::from_center_size(Pos2::new(300.0, 200.0), Vec2::new(60.0, 12.0)),
            },
            // Fully off-screen -> culled.
            LabelCandidate {
                rect: Rect::from_center_size(Pos2::new(-80.0, 200.0), Vec2::new(40.0, 12.0)),
            },
            // Zero-sized -> culled.
            LabelCandidate {
                rect: Rect::from_center_size(Pos2::new(50.0, 250.0), Vec2::ZERO),
            },
        ];
        assert_eq!(cull_labels(&candidates, viewport, 0.0), vec![0, 2]);
        // A larger gap also rejects the second label even if it is far away.
        assert_eq!(cull_labels(&candidates, viewport, 200.0), vec![0]);
        // First label wins, regardless of later candidates.
        let mut reversed = candidates.clone();
        reversed.reverse();
        let kept = cull_labels(&reversed, viewport, 0.0);
        assert!(kept.contains(&2));
        assert!(!kept.contains(&1));
    }

    #[test]
    fn road_geometry_rounds_junctions_and_stays_bounded() {
        let mut planet = Planet::flat_test();
        let strength = crate::sim::planet::RoadSurface::Paved.strength();
        for x in 95..106 {
            let idx = 100 * GRID_W + x;
            planet.road[idx] = strength;
            planet.road_surface[idx] = crate::sim::planet::RoadSurface::Paved as u8;
        }
        for y in 95..106 {
            let idx = y * GRID_W + 100;
            planet.road[idx] = strength;
            planet.road_surface[idx] = crate::sim::planet::RoadSurface::Paved as u8;
        }
        let cache = GeometryCache::build(&planet);
        assert!(!cache.road_nodes.is_empty());
        assert!(cache.road_nodes.len() <= 4_096);
        // The crossroads centre gets a round joint; a straight run does not.
        assert!(cache
            .road_nodes
            .iter()
            .any(|n| (n.x - 100.5).abs() < 1e-4 && (n.y - 100.5).abs() < 1e-4));
        assert!(!cache
            .road_nodes
            .iter()
            .any(|n| (n.x - 97.5).abs() < 1e-4 && (n.y - 100.5).abs() < 1e-4));

        // Rebuilding from the same planet is byte-for-byte deterministic.
        let again = GeometryCache::build(&planet);
        assert_eq!(cache.road_nodes.len(), again.road_nodes.len());
        for (a, b) in cache.road_nodes.iter().zip(again.road_nodes.iter()) {
            assert_eq!((a.x, a.y, a.radius), (b.x, b.y, b.radius));
        }
    }

    #[test]
    fn explored_chunk_mask_marks_only_the_frontier() {
        let cols = 16;
        let rows = 8;
        let empty = explored_chunks(&[], 80, cols, rows);
        assert_eq!(empty.len(), cols * rows);
        assert!(empty.iter().all(|b| *b));

        let one = explored_chunks(&[(640.0, 320.0)], 80, cols, rows);
        let charted = one.iter().filter(|b| **b).count();
        assert!(charted > 0 && charted < one.len());
        // The chunk containing the settlement is charted.
        let col = (640.0 / 80.0) as usize;
        let row = (320.0 / 80.0) as usize;
        assert!(one[row * cols + col]);
    }
}
