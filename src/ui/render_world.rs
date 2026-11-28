use crate::sim::beings::BeingsWorld;
use crate::sim::civilization::{
    Building, BuildingKind, CitizenRole, CivilizationSystem, CultureStyle, FurnitureKind,
    BuildingRoom, IndoorActivity, PublicEventKind, TechEra, TileRect, Tribe,
};
use crate::sim::espionage::SpyState;
use crate::sim::fauna::{FaunaState, FaunaWorld, Species};
use crate::sim::hazards::HazardsSystem;
use crate::sim::language::CommContext;
use crate::sim::planet::{Biome, Planet, GRID_H, GRID_W};
use crate::sim::space::{OffworldBldKind, SpaceProgram};
use crate::sim::terrain_25d::{
    plan_columns, sample_column, SunLight, TerrainLayer, TerrainLod, TileView, YSortKey,
};
use crate::sim::weather::WeatherSystem;
use crate::ui::pixel_sprites::{
    variant_hash, BuildingOverlay, GroundDetail, SpriteAtlas, WealthTier,
};
use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2};
use std::collections::HashMap;

const UV_NORMAL: Rect = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0));
const UV_FLIP_X: Rect = Rect::from_min_max(Pos2::new(1.0, 0.0), Pos2::new(0.0, 1.0));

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

fn mix_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    Color32::from_rgb(
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t) as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t) as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t) as u8,
    )
}

pub fn draw_trees(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    planet: &Planet,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
) {
    if zoom < 4.5 {
        return;
    }
    let min_tx = (((view_rect.left() - map_rect.left()) / zoom).floor() as i32 - 2)
        .clamp(0, GRID_W as i32 - 1) as usize;
    let max_tx = (((view_rect.right() - map_rect.left()) / zoom).ceil() as i32 + 2)
        .clamp(0, GRID_W as i32 - 1) as usize;
    let min_ty = (((view_rect.top() - map_rect.top()) / zoom).floor() as i32 - 2)
        .clamp(0, GRID_H as i32 - 1) as usize;
    let max_ty = (((view_rect.bottom() - map_rect.top()) / zoom).ceil() as i32 + 2)
        .clamp(0, GRID_H as i32 - 1) as usize;

    draw_ground_details(
        painter, atlas, planet, map_rect, zoom, min_tx, max_tx, min_ty, max_ty,
    );

    let sz = Vec2::new(
        (zoom * 1.45).clamp(7.0, 26.0),
        (zoom * 1.8).clamp(9.0, 32.0),
    );
    for ty in min_ty..=max_ty {
        let row = ty * GRID_W;
        for tx in min_tx..=max_tx {
            let idx = row + tx;
            let b = planet.biome[idx];
            if !matches!(b, Biome::Forest | Biome::Taiga | Biome::Savanna)
                || planet.river[idx]
                || planet.road[idx] >= 25
            {
                continue;
            }
            let h = ((tx as u64).wrapping_mul(73856093) ^ (ty as u64).wrapping_mul(19349663)) & 63;
            let threshold = if b == Biome::Savanna { 3 } else { 14 };
            if h > threshold {
                continue;
            }
            let ox = ((h % 3) as f32 - 1.0) * 0.28 + 0.5;
            let oy = (((h / 3) % 3) as f32 - 1.0) * 0.28 + 0.5;
            let pos = Pos2::new(
                map_rect.left() + (tx as f32 + ox) * zoom,
                map_rect.top() + (ty as f32 + oy) * zoom,
            );
            let tree_kind = match b {
                Biome::Taiga => 1,
                Biome::Savanna => 2,
                _ => 0,
            };
            let tex = &atlas.trees[tree_kind];
            let rect = Rect::from_center_size(pos - Vec2::new(0.0, sz.y * 0.2), sz);
            painter.image(tex.id(), rect, UV_NORMAL, Color32::WHITE);
            // Snow overlays were covering entire trees as white triangles.
            // Keep trees green until a proper layered snow cap is authored.
        }
    }
}

/// Sparse, cheap ground cover. It samples the real biome/moisture/temperature
/// fields and only emits one tiny quad for a small fraction of visible tiles.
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
) {
    if zoom < 6.0 {
        return;
    }
    let sz = (zoom * 0.55).clamp(5.0, 11.0);
    for ty in min_ty..=max_ty {
        let row = ty * GRID_W;
        for tx in min_tx..=max_tx {
            let idx = row + tx;
            if planet.building_id[idx] != 0 || planet.road[idx] >= 20 {
                continue;
            }
            let b = planet.biome[idx];
            let h =
                ((tx as u64).wrapping_mul(83492791) ^ (ty as u64).wrapping_mul(2971215073)) & 127;
            let threshold = match b {
                Biome::Grassland | Biome::Forest => 6,
                Biome::Savanna | Biome::Taiga => 3,
                Biome::Desert => 2,
                Biome::Mountain | Biome::Tundra => 3,
                _ => 0,
            };
            if h as u32 % 100 >= threshold {
                continue;
            }
            let detail = if planet.river[idx] || planet.standing_water[idx] > 0.20 {
                if b == Biome::DeepOcean || b == Biome::ShallowWater {
                    continue;
                }
                if planet.soil_moisture[idx] > 0.55 {
                    GroundDetail::LilyPad
                } else {
                    GroundDetail::Reeds
                }
            } else {
                match b {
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
                }
            };
            let ox = (((h >> 3) % 3) as f32 - 1.0) * 0.22;
            let oy = (((h >> 5) % 3) as f32 - 1.0) * 0.18;
            let pos = Pos2::new(
                map_rect.left() + (tx as f32 + 0.5 + ox) * zoom,
                map_rect.top() + (ty as f32 + 0.72 + oy) * zoom,
            );
            let frame = atlas.ground_detail(detail);
            let rect = Rect::from_center_size(pos, Vec2::new(sz, sz * 1.25));
            painter.image(frame.texture.id(), rect, frame.uv, Color32::WHITE);
        }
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
    let draw_walls = lod.draws_side_walls() && tile_px >= 4.0;
    let wall_scale = 4.0;

    for &(tx, ty) in &plan.tiles {
        let col = sample_column(planet, tx, ty, sun);
        let x0 = map_rect.left() + tx as f32 * tile_px;
        let y0 = map_rect.top() + ty as f32 * tile_px;
        let cell = Rect::from_min_size(Pos2::new(x0, y0), Vec2::splat(tile_px));

        // Top surface: translucent black/white relief tint. The texture keeps
        // its pixel-art detail; the tint only communicates slope lighting.
        let delta = (col.top_light - 1.0).clamp(-0.6, 0.6);
        if delta.abs() > 0.012 {
            let alpha = (delta.abs() * 78.0).clamp(2.0, 46.0) as u8;
            let tint = if delta >= 0.0 {
                Color32::from_rgba_unmultiplied(255, 250, 232, alpha)
            } else {
                Color32::from_rgba_unmultiplied(4, 8, 16, alpha)
            };
            painter.rect_filled(cell, 0.0, tint);
            stats.columns += 1;
        }

        if draw_walls {
            let base = planet.biome[ty * GRID_W + tx].base_color();
            if col.south.exposed {
                let h = (col.south.drop * zoom * wall_scale).clamp(1.0, tile_px * 0.42);
                let wall = Rect::from_min_size(
                    Pos2::new(x0, y0 + tile_px - h),
                    Vec2::new(tile_px, h),
                );
                let colour = if col.south.kind == crate::sim::terrain_25d::SideKind::Shoreline {
                    Color32::from_rgb(
                        (base[0] as f32 * 0.55 + 18.0) as u8,
                        (base[1] as f32 * 0.62 + 34.0) as u8,
                        (base[2] as f32 * 0.72 + 58.0) as u8,
                    )
                } else {
                    shade_rgb(base, col.south.light * 0.86)
                };
                painter.rect_filled(wall, 0.0, colour);
                stats.walls += 1;
            }
            if col.east.exposed {
                let w = (col.east.drop * zoom * wall_scale).clamp(1.0, tile_px * 0.30);
                let wall = Rect::from_min_size(
                    Pos2::new(x0 + tile_px - w, y0),
                    Vec2::new(w, tile_px),
                );
                let colour = if col.east.kind == crate::sim::terrain_25d::SideKind::Shoreline {
                    Color32::from_rgb(
                        (base[0] as f32 * 0.50 + 14.0) as u8,
                        (base[1] as f32 * 0.58 + 30.0) as u8,
                        (base[2] as f32 * 0.70 + 52.0) as u8,
                    )
                } else {
                    shade_rgb(base, col.east.light * 0.78)
                };
                painter.rect_filled(wall, 0.0, colour);
                stats.walls += 1;
            }
        }
    }

    stats.columns = stats.columns.max(plan.tiles.len());
    stats
}

/// Deterministic depth keys for buildings in one tribe. Used by
/// `draw_villages_and_buildings` to keep occlusion stable frame to frame.
pub fn building_depth_keys(
    planet: &Planet,
    buildings: &[Building],
) -> Vec<(YSortKey, usize)> {
    buildings
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let h = planet.elevation[planet.idx_at(b.x, b.y)];
            (
                crate::sim::terrain_25d::y_sort_key(
                    TerrainLayer::Buildings,
                    b.y + b.footprint_tiles * 0.5,
                    h,
                    b.id as u64,
                ),
                i,
            )
        })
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

fn room_screen_rect(body: Rect, footprint: TileRect, room: &BuildingRoom) -> Rect {
    let fw = footprint.w.max(1) as f32;
    let fh = footprint.h.max(1) as f32;
    let rel_x = (room.rect.x - footprint.x) as f32 / fw;
    let rel_y = (room.rect.y - footprint.y) as f32 / fh;
    let rel_w = room.rect.w.max(1) as f32 / fw;
    let rel_h = room.rect.h.max(1) as f32 / fh;
    Rect::from_min_max(
        Pos2::new(
            body.left() + body.width() * rel_x.clamp(0.0, 1.0),
            body.top() + body.height() * rel_y.clamp(0.0, 1.0),
        ),
        Pos2::new(
            body.left() + body.width() * (rel_x + rel_w).clamp(0.0, 1.0),
            body.top() + body.height() * (rel_y + rel_h).clamp(0.0, 1.0),
        ),
    )
}

fn draw_building_interior(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    b: &Building,
    beings: &BeingsWorld,
    occupants: Option<&Vec<usize>>,
    bp: Pos2,
    b_sz: Vec2,
    zoom: f32,
) {
    let body = Rect::from_center_size(bp, b_sz * 0.80);
    painter.rect_filled(body, 1.5, Color32::from_rgb(68, 52, 40));
    painter.rect_stroke(
        body,
        1.5,
        Stroke::new(1.2, Color32::from_rgb(44, 32, 24)),
        egui::StrokeKind::Inside,
    );

    for room in &b.rooms {
        let rr = room_screen_rect(body, b.footprint, room);
        let floor = match room.kind {
            crate::sim::civilization::BuildingRoomKind::Living => Color32::from_rgb(126, 94, 68),
            crate::sim::civilization::BuildingRoomKind::Storage => Color32::from_rgb(88, 76, 62),
            crate::sim::civilization::BuildingRoomKind::Study
            | crate::sim::civilization::BuildingRoomKind::Research => {
                Color32::from_rgb(92, 104, 120)
            }
            crate::sim::civilization::BuildingRoomKind::Healing => Color32::from_rgb(110, 132, 118),
            crate::sim::civilization::BuildingRoomKind::Trade => Color32::from_rgb(138, 112, 70),
            crate::sim::civilization::BuildingRoomKind::Launch => Color32::from_rgb(96, 96, 106),
            _ => Color32::from_rgb(116, 92, 70),
        };
        painter.rect_filled(rr.shrink(0.8), 0.0, floor);
        painter.rect_stroke(
            rr,
            0.0,
            Stroke::new(0.8, Color32::from_rgb(50, 38, 30)),
            egui::StrokeKind::Inside,
        );
    }

    if zoom >= 6.0 {
        if let Some(list) = occupants {
            let mut room_counts = vec![0usize; b.rooms.len().max(1)];
            for &idx in list {
                if idx >= beings.len() {
                    continue;
                }
                let ri = (beings.interior_room[idx] as usize).min(b.rooms.len().saturating_sub(1));
                if b.rooms.is_empty() {
                    break;
                }
                let slot = room_counts[ri];
                room_counts[ri] += 1;
                let rr = room_screen_rect(body, b.footprint, &b.rooms[ri]);
                let col = slot % 3;
                let row = slot / 3;
                let p = Pos2::new(
                    rr.left() + rr.width() * (col as f32 + 0.5) / 3.0,
                    rr.top() + rr.height() * (row as f32 + 0.5) / 2.0,
                );
                let o_sz = Vec2::new(
                    (zoom * 0.72).clamp(3.5, 10.0),
                    (zoom * 1.0).clamp(5.0, 14.0),
                );
                let tex = atlas.humanoid_tex(beings.era[idx], beings.culture[idx], 0);
                painter.image(
                    tex.id(),
                    Rect::from_center_size(p, o_sz),
                    UV_NORMAL,
                    Color32::from_white_alpha(235),
                );
            }
        }
    }
}

pub fn draw_villages_and_buildings(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    civ: &CivilizationSystem,
    beings: &BeingsWorld,
    planet: &Planet,
    selected_tribe_id: Option<u32>,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
) {
    let mut interior_occupants: HashMap<u32, Vec<usize>> = HashMap::new();
    // Dormant cohort rows are statistically simulated and have no meaningful
    // interior position; only the active prefix belongs in a cutaway.
    for i in 0..beings.active_len() {
        if let Some(bid) = beings.inside_building_id(i) {
            interior_occupants.entry(bid).or_default().push(i);
        }
    }

    for t in &civ.tribes {
        let tx = map_rect.left() + t.center_x * zoom;
        let ty = map_rect.top() + t.center_y * zoom;
        let pos = Pos2::new(tx, ty);
        let rp = t.territory_radius * zoom;
        let col = Color32::from_rgb(t.color[0], t.color[1], t.color[2]);

        if pos.x + rp < view_rect.left()
            || pos.x - rp > view_rect.right()
            || pos.y + rp < view_rect.top()
            || pos.y - rp > view_rect.bottom()
        {
            continue;
        }

        let stroke_w = if selected_tribe_id == Some(t.id) {
            2.2
        } else {
            1.1
        };
        painter.circle_stroke(
            pos,
            rp,
            Stroke::new(
                stroke_w,
                Color32::from_rgba_unmultiplied(t.color[0], t.color[1], t.color[2], 130),
            ),
        );

        // Era-appropriate roads: dirt paths grow into cobble, asphalt and
        // finally dark modern avenues. They connect the plaza to each building.
        let road_col = match t.era as u8 {
            0..=1 => Color32::from_rgb(122, 94, 62),
            2..=3 => Color32::from_rgb(112, 108, 98),
            4..=5 => Color32::from_rgb(70, 70, 76),
            _ => Color32::from_rgb(44, 48, 58),
        };
        let road_w = (zoom * 0.32).clamp(1.0, 4.0);
        for b in &t.buildings {
            let bx = map_rect.left() + b.x * zoom;
            let by = map_rect.top() + b.y * zoom;
            let bp = Pos2::new(bx, by);
            if !view_rect.expand(60.0).contains(bp) {
                continue;
            }
            painter.line_segment([pos, bp], Stroke::new(road_w, road_col));
        }

        if zoom >= 2.2 {
            // Back-to-front within the tribe. Height participates in the key,
            // so a house on a hill is drawn after low ground in front of it.
            let mut order = building_depth_keys(planet, &t.buildings);
            order.sort_by(|a, b| a.0.cmp(&b.0));
            for (_, b_idx) in order {
                let b = &t.buildings[b_idx];
                let bx = map_rect.left() + b.x * zoom;
                let by = map_rect.top() + b.y * zoom;
                let bp = Pos2::new(bx, by);
                let b_sz = Vec2::splat(
                    (zoom * 2.5 * b.footprint_tiles.max(1.0).powf(0.6)).clamp(11.0, 72.0),
                );
                if !view_rect.expand(60.0).contains(bp) {
                    continue;
                }
                let wealth = building_wealth_tier(t, b);
                let frame = atlas.building_variant(b.kind, t.era, t.culture, wealth);
                let b_rect = Rect::from_center_size(bp, b_sz);
                painter.rect_filled(
                    Rect::from_center_size(
                        bp + Vec2::new(b_sz.x * 0.04, b_sz.y * 0.42),
                        Vec2::new(b_sz.x * 0.92, b_sz.y * 0.22),
                    ),
                    b_sz.x * 0.16,
                    Color32::from_black_alpha(70),
                );

                let under_construction = b.construction_left > 0.0;
                let progress = if under_construction {
                    (1.0 - b.construction_left / b.construction_total.max(0.1)).clamp(0.0, 1.0)
                } else {
                    1.0
                };

                // Real reserved footprint. This is the tile rectangle that
                // the simulation uses for placement and demolition.
                if zoom >= 9.0 {
                    let fp_rect = Rect::from_min_size(
                        Pos2::new(
                            map_rect.left() + b.footprint.x as f32 * zoom,
                            map_rect.top() + b.footprint.y as f32 * zoom,
                        ),
                        Vec2::new(b.footprint.w as f32 * zoom, b.footprint.h as f32 * zoom),
                    );
                    painter.rect_filled(
                        fp_rect,
                        0.0,
                        Color32::from_rgba_unmultiplied(255, 220, 130, 10),
                    );
                    painter.rect_stroke(
                        fp_rect,
                        0.0,
                        Stroke::new(0.8, Color32::from_rgba_unmultiplied(255, 220, 130, 90)),
                        egui::StrokeKind::Inside,
                    );
                }

                if under_construction {
                    // Grow the composite upward from its foundation instead of
                    // showing a finished roof over a dirt lot.
                    let visible = 0.28 + 0.72 * progress;
                    painter.image(
                        frame.texture.id(),
                        bottom_anchored_rect(b_rect, visible),
                        bottom_crop(frame.uv, visible),
                        Color32::WHITE,
                    );

                    // Settlement scaffolding: outline, scaffold overlay, build
                    // progress, delivered-material progress and dust.
                    let r = Rect::from_center_size(bp, b_sz);
                    let scaffold = Color32::from_rgb(190, 146, 82);
                    painter.rect_stroke(
                        r,
                        0.0,
                        Stroke::new(1.2, scaffold),
                        egui::StrokeKind::Outside,
                    );
                    let scaffold = atlas.construction_overlay(progress);
                    painter.image(scaffold.texture.id(), b_rect, scaffold.uv, Color32::WHITE);

                    let bar = Rect::from_min_size(
                        Pos2::new(b_rect.left(), b_rect.bottom() + 2.0),
                        Vec2::new(b_rect.width(), 2.0),
                    );
                    painter.rect_filled(bar, 0.0, Color32::from_rgb(30, 26, 22));
                    painter.rect_filled(
                        Rect::from_min_size(bar.min, Vec2::new(bar.width() * progress, 2.0)),
                        0.0,
                        Color32::from_rgb(120, 220, 120),
                    );
                    // Second bar: material deliveries already on site.
                    let mat_total = b.materials_required().max(0.1);
                    let mat_progress = (b.delivered_materials() / mat_total).clamp(0.0, 1.0);
                    let mat_bar = Rect::from_min_size(
                        Pos2::new(r.left(), r.bottom() + 5.0),
                        Vec2::new(r.width(), 2.0),
                    );
                    painter.rect_filled(mat_bar, 0.0, Color32::from_rgb(26, 30, 38));
                    painter.rect_filled(
                        Rect::from_min_size(
                            mat_bar.min,
                            Vec2::new(mat_bar.width() * mat_progress, 2.0),
                        ),
                        0.0,
                        Color32::from_rgb(105, 170, 235),
                    );
                    for k in 0..3 {
                        let phase =
                            (anim_time * 1.7 + k as f32 * 0.37 + b.id as f32 * 0.11).fract();
                        let dust = bp
                            + Vec2::new(
                                (k as f32 - 1.0) * b_sz.x * 0.18,
                                b_sz.y * 0.36 - phase * b_sz.y * 0.32,
                            );
                        painter.circle_filled(
                            dust,
                            (1.0 + phase * 2.2).max(1.0),
                            Color32::from_rgba_unmultiplied(
                                196,
                                178,
                                148,
                                ((1.0 - phase) * 80.0) as u8,
                            ),
                        );
                    }
                } else {
                    painter.image(frame.texture.id(), b_rect, frame.uv, Color32::WHITE);

                    if zoom >= 3.4 {
                        let seed = variant_hash(b.id as u64);
                        if tribe_at_war(civ, t.id) {
                            // Real wars leave a deterministic subset of the
                            // settlement visibly scorched and cracked.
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

                    // A completed building is rendered as a cutaway: rooms and
                    // the citizens currently occupying them are visible indoors.
                    // Only reveal the interior at true close-up; at medium zoom
                    // the facade/roof must remain intact instead of a flat box.
                    if b.is_operational() && zoom >= 1000.0 {
                        draw_building_interior(
                            painter,
                            atlas,
                            b,
                            beings,
                            interior_occupants.get(&b.id),
                            bp,
                            b_sz,
                            zoom,
                        );
                    }

                    // Actual door tile from the building footprint/orientation.
                    let door_rel =
                        Vec2::new(
                            (b.door.0 - b.footprint.x) as f32 + 0.5,
                            (b.door.1 - b.footprint.y) as f32 + 0.5,
                        ) / Vec2::new(b.footprint.w.max(1) as f32, b.footprint.h.max(1) as f32);
                    let door_center =
                        bp + Vec2::new((door_rel.x - 0.5) * b_sz.x, (door_rel.y - 0.5) * b_sz.y);
                    let vertical_door = matches!(
                        b.orientation,
                        crate::sim::civilization::Orientation::North
                            | crate::sim::civilization::Orientation::South
                    );
                    let door_sz = if vertical_door {
                        Vec2::new((b_sz.x * 0.22).max(2.0), (b_sz.y * 0.14).max(2.0))
                    } else {
                        Vec2::new((b_sz.x * 0.14).max(2.0), (b_sz.y * 0.22).max(2.0))
                    };
                    let door = Rect::from_center_size(door_center, door_sz);
                    painter.rect_filled(door, 0.0, Color32::from_rgb(52, 32, 18));
                    painter.rect_filled(
                        Rect::from_center_size(
                            door.center() + Vec2::new(door.width() * 0.28, 0.0),
                            Vec2::splat((door.width() * 0.16).max(1.0)),
                        ),
                        0.0,
                        Color32::from_rgb(230, 196, 96),
                    );
                }

                // Faction banner: the same architecture, visibly owned by a
                // different civilization. Hidden while the scaffold is up.
                if !under_construction && zoom >= 3.6 {
                    let pole = bp + Vec2::new(b_sz.x * 0.40, -b_sz.y * 0.48);
                    let pole_base = pole + Vec2::new(0.0, b_sz.y * 0.24);
                    painter.line_segment(
                        [pole, pole_base],
                        Stroke::new(1.2, Color32::from_rgb(74, 62, 48)),
                    );
                    painter.rect_filled(
                        Rect::from_min_size(
                            pole + Vec2::new(0.0, 1.0),
                            Vec2::new((b_sz.x * 0.22).max(3.0), (b_sz.y * 0.12).max(2.0)),
                        ),
                        0.0,
                        col,
                    );
                }

                // Animated warm firelight on Hearths & drifting chimney smoke on Houses/Workshops!
                if !under_construction && b.kind == BuildingKind::Hearth {
                    let pulse = (anim_time * 6.0).sin() * 0.18 + 1.0;
                    painter.circle_filled(
                        bp,
                        b_sz.x * 0.45 * pulse,
                        Color32::from_rgba_unmultiplied(255, 165, 55, 45),
                    );
                } else if !under_construction
                    && matches!(b.kind, BuildingKind::House | BuildingKind::Workshop)
                    && zoom >= 6.0
                {
                    let phase = (anim_time * 0.9 + b.id as f32 * 0.7).fract();
                    let smoke_p =
                        bp + Vec2::new(b_sz.x * 0.18 + phase * 5.0, -b_sz.y * 0.42 - phase * 12.0);
                    let a = ((1.0 - phase) * 110.0) as u8;
                    painter.circle_filled(
                        smoke_p,
                        (2.2 + phase * 3.0).min(6.0),
                        Color32::from_rgba_unmultiplied(215, 220, 230, a),
                    );
                }
            }
        } else {
            let sz = (zoom * 1.6).clamp(5.0, 10.0);
            painter.rect_filled(Rect::from_center_size(pos, Vec2::splat(sz)), 0.0, col);
            painter.rect_stroke(
                Rect::from_center_size(pos, Vec2::splat(sz)),
                0.0,
                Stroke::new(1.0, Color32::WHITE),
                egui::StrokeKind::Outside,
            );
        }

        let badge = if t.has_launchpad {
            format!("🚀 {} (E{}•{})", t.name, t.era as usize, t.member_count)
        } else {
            format!("{} (E{}•{})", t.name, t.era as usize, t.member_count)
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
        RoomKind::Ward | RoomKind::Apothecary => {
            Color32::from_rgba_unmultiplied(92, 142, 112, 120)
        }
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
        IndoorActivity::Shopping | IndoorActivity::Socializing => {
            Color32::from_rgb(245, 200, 120)
        }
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
    civ: &CivilizationSystem,
    beings: &BeingsWorld,
    selected_building_id: Option<u32>,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
) {
    if zoom < 8.5 {
        return;
    }
    let draw_all = zoom >= 13.5;
    let mut drawn = 0usize;
    for t in &civ.tribes {
        for b in &t.buildings {
            if b.construction_left > 0.0 {
                continue;
            }
            if !draw_all && selected_building_id != Some(b.id) {
                continue;
            }
            let Some(interior) = civ.interior(b.id) else {
                continue;
            };
            let pos = Pos2::new(
                map_rect.left() + b.x * zoom,
                map_rect.top() + b.y * zoom,
            );
            if !view_rect.expand(140.0).contains(pos) {
                continue;
            }
            let size = (zoom * b.footprint_tiles.max(1.0) * 2.15).clamp(34.0, 230.0);
            let rect = Rect::from_center_size(
                pos + Vec2::new(0.0, -size * 0.04),
                Vec2::splat(size),
            );

            painter.rect_filled(
                rect.expand(3.0),
                5.0,
                Color32::from_rgba_unmultiplied(24, 22, 28, 225),
            );
            painter.rect_filled(
                rect,
                3.0,
                Color32::from_rgba_unmultiplied(76, 66, 55, 245),
            );

            for room in &interior.rooms {
                let rr = Rect::from_min_size(
                    Pos2::new(
                        rect.left() + room.x * rect.width(),
                        rect.top() + room.y * rect.height(),
                    ),
                    Vec2::new(room.w * rect.width(), room.h * rect.height()),
                );
                painter.rect_filled(rr, 1.5, room_color(room.kind));
                painter.rect_stroke(
                    rr,
                    1.5,
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(235, 220, 196, 95)),
                    egui::StrokeKind::Inside,
                );
            }

            let f_size = (size * 0.034).clamp(1.2, 4.2);
            for f in &interior.furniture {
                let fp = Pos2::new(
                    rect.left() + f.x * rect.width(),
                    rect.top() + f.y * rect.height(),
                );
                let col = furniture_color(f.kind);
                match f.kind {
                    FurnitureKind::Bed | FurnitureKind::Cot => {
                        painter.rect_filled(
                            Rect::from_center_size(fp, Vec2::new(f_size * 2.2, f_size * 1.25)),
                            0.8,
                            col,
                        );
                    }
                    FurnitureKind::Bench | FurnitureKind::Shelf | FurnitureKind::Counter => {
                        painter.rect_filled(
                            Rect::from_center_size(fp, Vec2::new(f_size * 2.4, f_size * 0.8)),
                            0.4,
                            col,
                        );
                    }
                    FurnitureKind::Blackboard | FurnitureKind::Stage => {
                        painter.rect_filled(
                            Rect::from_center_size(fp, Vec2::new(f_size * 2.8, f_size * 1.5)),
                            0.5,
                            col,
                        );
                    }
                    _ => {
                        painter.circle_filled(fp, f_size * 0.85, col);
                    }
                }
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
                    for i in 0..book_count {
                        let bx = rect.left() + (room.x + 0.12 + (i % 6) as f32 * 0.12) * rect.width();
                        let by = rect.top() + (room.y + 0.18 + (i / 6) as f32 * 0.08) * rect.height();
                        painter.rect_filled(
                            Rect::from_center_size(
                                Pos2::new(bx, by),
                                Vec2::new((size * 0.012).max(1.0), (size * 0.030).max(1.5)),
                            ),
                            0.3,
                            Color32::from_rgb(216, 180, 110),
                        );
                    }
                }
            }

            let occupants = civ.interior_occupants(b.id, beings);
            for (i, occ) in occupants.iter().enumerate() {
                let bob = (anim_time * 2.4 + i as f32 * 0.7).sin() * 0.5;
                let op = Pos2::new(
                    rect.left() + occ.local_x * rect.width() + bob,
                    rect.top() + occ.local_y * rect.height(),
                );
                let r = (size * 0.018).clamp(1.6, 4.4);
                painter.circle_filled(op, r, activity_color(occ.activity));
                if occ.covert {
                    painter.circle_stroke(
                        op,
                        r + 1.6,
                        Stroke::new(1.2, Color32::from_rgb(210, 120, 255)),
                    );
                }
            }

            if selected_building_id == Some(b.id) {
                painter.rect_stroke(
                    rect.expand(4.0),
                    5.0,
                    Stroke::new(1.6, Color32::from_rgb(255, 238, 190)),
                    egui::StrokeKind::Outside,
                );
            }
            if zoom >= 12.0 {
                painter.text(
                    rect.left_top() + Vec2::new(3.0, -11.0),
                    egui::Align2::LEFT_BOTTOM,
                    format!(
                        "{:?} · {} inside",
                        b.kind,
                        occupants.len()
                    ),
                    egui::FontId::proportional(9.0),
                    Color32::from_rgb(238, 224, 198),
                );
            }
            drawn += 1;
            if drawn >= 10 {
                return;
            }
        }
    }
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
        let radius = ((6.0 + event.attendees as f32 * 0.35) * zoom.sqrt()).clamp(7.0, 48.0);
        let col = match event.kind {
            PublicEventKind::Birth => Color32::from_rgb(255, 190, 210),
            PublicEventKind::Celebration => Color32::from_rgb(255, 212, 105),
            PublicEventKind::Gathering => Color32::from_rgb(140, 220, 255),
            PublicEventKind::Speech => Color32::from_rgb(210, 180, 255),
            PublicEventKind::Festival => Color32::from_rgb(255, 165, 90),
        };
        painter.circle_filled(
            pos,
            radius * (0.82 + pulse * 0.18),
            Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 28),
        );
        painter.circle_stroke(
            pos,
            radius,
            Stroke::new(1.3, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 180)),
        );
        if zoom >= 3.0 {
            painter.text(
                pos - Vec2::new(0.0, radius + 3.0),
                egui::Align2::CENTER_BOTTOM,
                format!(
                    "{} {} ({}·{:.0}%)",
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
        let r = (zoom * 0.55).clamp(2.4, 7.0);
        painter.circle_filled(
            pos,
            r * (0.9 + pulse * 0.2),
            Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 115),
        );
        painter.circle_stroke(pos, r + 1.0, Stroke::new(1.4, col));
        painter.line_segment(
            [pos + Vec2::new(-r, -r), pos + Vec2::new(r, r)],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(20, 12, 26, 160)),
        );
        if zoom >= 5.0 {
            painter.text(
                pos - Vec2::new(0.0, r + 3.0),
                egui::Align2::CENTER_BOTTOM,
                format!("🕵 {}", agent.name),
                egui::FontId::proportional(9.0),
                col,
            );
        }
        if zoom >= 7.0 {
            let bar = Rect::from_min_size(
                pos + Vec2::new(-r, r + 3.0),
                Vec2::new(r * 2.0, 2.0),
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
        let pos = Pos2::new(bx, by);
        let sz = Vec2::new(
            (zoom * 1.5).clamp(10.0, 24.0),
            (zoom * 2.2).clamp(15.0, 36.0),
        );
        let jitter = (anim_time * 40.0).sin() * 1.2;
        let trail_col = Color32::from_rgba_unmultiplied(lo.color[0], lo.color[1], lo.color[2], 140);
        painter.circle_filled(pos + Vec2::new(jitter, sz.y * 0.45), sz.x * 0.38, trail_col);
        painter.image(
            atlas.rockets[0].id(),
            Rect::from_center_size(pos + Vec2::new(jitter, 0.0), sz),
            UV_NORMAL,
            Color32::WHITE,
        );
        painter.text(
            pos + Vec2::new(sz.x * 0.7, 0.0),
            egui::Align2::LEFT_CENTER,
            format!("🚀 -> {}", lo.target_name),
            egui::FontId::proportional(10.0),
            Color32::from_rgb(255, 225, 120),
        );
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
) {
    let sprite_mode = zoom >= 3.2;
    let sz = Vec2::new(
        (zoom * 1.45).clamp(7.0, 24.0),
        (zoom * 1.3).clamp(6.5, 21.0),
    );

    for i in 0..fauna.active_len() {
        let sx = map_rect.left() + fauna.x[i] * zoom;
        let sy = map_rect.top() + fauna.y[i] * zoom;
        if sx < view_rect.left() - 20.0
            || sx > view_rect.right() + 20.0
            || sy < view_rect.top() - 20.0
            || sy > view_rect.bottom() + 20.0
        {
            continue;
        }
        let pos = Pos2::new(sx, sy);
        let sp = fauna.species[i];
        // Juveniles read as visibly smaller without a second sprite set.
        let growth = (fauna.age_days[i] / 24.0).clamp(0.0, 1.0);
        let age_scale = 0.62 + 0.38 * growth;
        let draw_sz = sz * age_scale;

        if !sprite_mode {
            let (col, r) = match sp {
                Species::Deer => (
                    Color32::from_rgb(205, 155, 92),
                    (zoom * 0.45).clamp(1.5, 3.0),
                ),
                Species::Bison => (
                    Color32::from_rgb(138, 92, 56),
                    (zoom * 0.55).clamp(1.8, 3.5),
                ),
                Species::Boar => (
                    Color32::from_rgb(156, 102, 82),
                    (zoom * 0.42).clamp(1.4, 2.8),
                ),
                Species::Wolf => (
                    Color32::from_rgb(190, 200, 215),
                    (zoom * 0.48).clamp(1.6, 3.2),
                ),
                Species::Bear => (Color32::from_rgb(112, 68, 42), (zoom * 0.6).clamp(1.9, 3.8)),
                Species::Eagle => (
                    Color32::from_rgb(240, 225, 180),
                    (zoom * 0.42).clamp(1.4, 2.8),
                ),
                Species::Fish => (
                    Color32::from_rgb(90, 220, 235),
                    (zoom * 0.36).clamp(1.2, 2.5),
                ),
            };
            painter.circle_filled(pos, r * age_scale, col);
        } else {
            let frame = ((anim_time * 7.0 + fauna.ids[i] as f32 * 0.37) as usize) % 2;
            let tex = atlas.wildlife_tex(sp, frame);
            let uv = if fauna.vx[i] < 0.0 {
                UV_FLIP_X
            } else {
                UV_NORMAL
            };
            painter.image(
                tex.id(),
                Rect::from_center_size(pos, draw_sz),
                uv,
                Color32::WHITE,
            );

            if fauna.state[i] == FaunaState::Fleeing && zoom >= 8.0 {
                let e_sz = Vec2::splat((zoom * 0.72).clamp(7.0, 13.0));
                painter.image(
                    atlas.emotes[0].id(),
                    Rect::from_center_size(pos - Vec2::new(0.0, draw_sz.y * 0.55), e_sz),
                    UV_NORMAL,
                    Color32::WHITE,
                );
            }
        }

        if selected_fauna_id == Some(fauna.ids[i]) {
            painter.circle_stroke(pos, draw_sz.x * 0.72, Stroke::new(2.0, Color32::WHITE));
        }
    }
}

pub fn draw_humanoids(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    civ: &CivilizationSystem,
    beings: &BeingsWorld,
    planet: &Planet,
    selected_being_id: Option<u64>,
    show_signals_and_vision: bool,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
) {
    let sprite_mode = zoom >= 2.8;
    // Above this zoom the three/four-layer humanoid is legible and worth the
    // extra quads. Below it the legacy single composite keeps draw calls flat.
    // URGENT FIX: the packed layered-humanoid sheet currently renders as
    // white boxes in live matches. Keep the proven legacy sprite path until
    // the layer atlas offsets are corrected.
    let layered_mode = false;
    let show_words = show_signals_and_vision && zoom >= 14.0;
    let sz = Vec2::new(
        (zoom * 1.55).clamp(11.0, 32.0),
        (zoom * 2.05).clamp(15.0, 44.0),
    );
    let mut word_labels_drawn = 0usize;

    // Deterministic depth order: agents share the building layer, and their
    // elevation shifts them slightly further back so hills occlude correctly.
    let mut order: Vec<usize> = (0..beings.len()).collect();
    order.sort_by_key(|&i| {
        let height = planet.elevation[planet.idx_at(beings.x[i], beings.y[i])];
        crate::sim::terrain_25d::y_sort_key(
            TerrainLayer::actor_layer(),
            beings.y[i],
            height,
            beings.ids[i],
        )
    });

    for i in order {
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
        if sx < view_rect.left() - 25.0
            || sx > view_rect.right() + 25.0
            || sy < view_rect.top() - 25.0
            || sy > view_rect.bottom() + 25.0
        {
            continue;
        }
        let pos = Pos2::new(sx, sy);
        painter.circle_filled(
            pos + Vec2::new(0.0, sz.y * 0.42),
            (sz.x * 0.32).max(1.5),
            Color32::from_black_alpha(55),
        );
        let is_sick = beings.infection_strain[i].is_some();

        if show_signals_and_vision
            && zoom >= 7.0
            && beings.speaking[i]
            && (selected_being_id == Some(beings.ids[i]) || zoom >= 18.0)
        {
            let c_col = context_color(beings.spoken_ctx[i]);
            painter.circle_stroke(
                pos,
                sz.x * 0.62,
                Stroke::new(
                    1.0,
                    Color32::from_rgba_unmultiplied(c_col.r(), c_col.g(), c_col.b(), 52),
                ),
            );
            if show_words && word_labels_drawn < 10 {
                if let Some(sound) = beings.last_sound[i] {
                    let w_txt = sound.text();
                    let bubble_w = (w_txt.chars().count() as f32 * 6.2 + 8.0).max(18.0);
                    let bubble = Rect::from_center_size(
                        pos - Vec2::new(0.0, sz.y * 0.62 + 5.0),
                        Vec2::new(bubble_w, 13.0),
                    );
                    painter.rect_filled(
                        bubble,
                        3.0,
                        Color32::from_rgba_unmultiplied(8, 12, 18, 205),
                    );
                    painter.text(
                        bubble.center(),
                        egui::Align2::CENTER_CENTER,
                        w_txt,
                        egui::FontId::proportional(9.5),
                        c_col,
                    );
                    word_labels_drawn += 1;
                }
            }
        }

        if is_sick {
            painter.circle_stroke(
                pos,
                sz.x * 0.52,
                Stroke::new(1.5, Color32::from_rgb(255, 65, 175)),
            );
        }

        if !sprite_mode {
            let r = (zoom * 0.6).clamp(2.2, 4.0);
            painter.circle_filled(pos, r, Color32::from_rgb(255, 210, 85));
        } else {
            let frame = if beings.walk_phase[i].sin() >= 0.0 {
                0
            } else {
                1
            };
            let uv = if beings.angle[i].cos() < 0.0 {
                UV_FLIP_X
            } else {
                UV_NORMAL
            };
            let rect = Rect::from_center_size(pos, sz);
            if layered_mode {
                let role = beings.role[i];
                let role_bonus = match role {
                    CitizenRole::Scholar | CitizenRole::Healer => 2.0,
                    CitizenRole::Builder => 1.0,
                    CitizenRole::Forager => 0.0,
                };
                let wealth = WealthTier::from_personal_wealth(beings.wealth[i] + role_bonus);
                let seed = variant_hash(beings.ids[i]);
                let era = beings.era[i];
                let cult = beings.culture[i];

                // Body/outfit layer (era + culture + role + wealth + walk).
                let body = atlas.humanoid_body(era, cult, role, wealth, frame);
                painter.image(body.texture.id(), rect, uv, Color32::WHITE);

                // Skin-tinted head with baked eyes/brows/mouth.
                let older = beings.age_days[i] > 170.0;
                let head_style = (seed as usize & 3) + if older { 4 } else { 0 };
                let head = atlas.humanoid_head(head_style);
                let skin = beings.genome[i].skin_tone;
                painter.image(
                    head.texture.id(),
                    rect,
                    uv,
                    Color32::from_rgb(skin[0], skin[1], skin[2]),
                );

                // Hair is hidden under role headwear. Hair colour fades with
                // age and comes from the citizen's own genome.
                let hat = atlas.humanoid_hat(era, role, wealth);
                if hat.is_none() {
                    let hair_style = ((seed >> 2) as usize) & 7;
                    let hair = atlas.humanoid_hair(hair_style);
                    let gray = ((beings.age_days[i] - 170.0) / 110.0).clamp(0.0, 0.78);
                    let hair_col = mix_rgb(beings.genome[i].hair_color, [204, 204, 210], gray);
                    painter.image(hair.texture.id(), rect, uv, hair_col);
                }
                if let Some(hat) = hat {
                    painter.image(hat.texture.id(), rect, uv, Color32::WHITE);
                }

                // Profession tool: basket, hammer, book or healer's satchel,
                // upgraded by the tribe's material/era tier and [Tool] status.
                let tool = atlas.humanoid_tool(era, role, beings.has_tool[i], frame);
                painter.image(tool.texture.id(), rect, uv, Color32::WHITE);
            } else {
                let tex = atlas.humanoid_tex(beings.era[i], beings.culture[i], frame);
                painter.image(
                    tex.id(),
                    rect,
                    uv,
                    Color32::from_rgba_unmultiplied(255, 255, 255, 255),
                );
            }

            // Smart Reaction Emotes (!, 💡, ♥, ⚒, 🤒, 🌾) above head!
            if zoom >= 9.0 {
                if let Some(em_tex) = atlas.emote_tex(beings.emote[i]) {
                    let e_sz = Vec2::splat((zoom * 0.6).clamp(6.0, 12.0));
                    let e_pos = pos - Vec2::new(0.0, sz.y * 0.58);
                    painter.image(
                        em_tex.id(),
                        Rect::from_center_size(e_pos, e_sz),
                        UV_NORMAL,
                        Color32::WHITE,
                    );
                }
            }
        }

        if selected_being_id == Some(beings.ids[i]) {
            painter.circle_stroke(pos, sz.x * 0.78, Stroke::new(2.2, Color32::WHITE));
            if show_signals_and_vision {
                let sr_px = beings.genome[i].sensor_range * zoom;
                painter.circle_stroke(
                    pos,
                    sr_px,
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 230, 120, 70)),
                );
            }
        }
    }
}

pub fn draw_offworld_surface(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    space: &SpaceProgram,
    is_mars: bool,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
) {
    let buildings = if is_mars {
        &space.mars_buildings
    } else {
        &space.moon_buildings
    };
    let colonists = if is_mars {
        &space.mars_colonists
    } else {
        &space.moon_colonists
    };

    let b_sz = Vec2::splat((zoom * 2.8).clamp(12.0, 42.0));
    for b in buildings {
        let pos = Pos2::new(map_rect.left() + b.x * zoom, map_rect.top() + b.y * zoom);
        if !view_rect.expand(45.0).contains(pos) {
            continue;
        }
        let b_col = Color32::from_rgb(b.color[0], b.color[1], b.color[2]);
        let kind = match b.kind {
            OffworldBldKind::LandingPad => BuildingKind::Launchpad,
            OffworldBldKind::Biodome => BuildingKind::Lab,
            OffworldBldKind::TerraTower => BuildingKind::Workshop,
            OffworldBldKind::ResearchLab => BuildingKind::Academy,
        };
        let frame = atlas.building_variant(
            kind,
            TechEra::Aerospace,
            CultureStyle::Highland,
            WealthTier::Wealthy,
        );
        painter.image(
            frame.texture.id(),
            Rect::from_center_size(pos, b_sz),
            frame.uv,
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

    let c_sz = Vec2::new(
        (zoom * 1.5).clamp(8.0, 24.0),
        (zoom * 2.0).clamp(11.0, 32.0),
    );
    for c in colonists {
        let pos = Pos2::new(map_rect.left() + c.x * zoom, map_rect.top() + c.y * zoom);
        if !view_rect.expand(25.0).contains(pos) {
            continue;
        }
        let frame = if c.walk_phase.sin() >= 0.0 { 0 } else { 1 };
        let tex = atlas.astronaut_tex(frame);
        let uv = if c.vx < 0.0 { UV_FLIP_X } else { UV_NORMAL };
        let badge_col = Color32::from_rgb(c.color[0], c.color[1], c.color[2]);
        painter.circle_stroke(pos, c_sz.x * 0.56, Stroke::new(1.3, badge_col));
        painter.image(
            tex.id(),
            Rect::from_center_size(pos, c_sz),
            uv,
            Color32::WHITE,
        );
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
    let sz = Vec2::new(
        (zoom * 2.0).clamp(12.0, 34.0),
        (zoom * 1.6).clamp(10.0, 28.0),
    );
    for c in &civ.caravans {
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
        let frame = if c.walk_phase.sin() >= 0.0 { 0 } else { 1 };
        let uv = if c.vx < 0.0 { UV_FLIP_X } else { UV_NORMAL };
        painter.image(
            atlas.caravan[frame].id(),
            Rect::from_center_size(pos, sz),
            uv,
            Color32::WHITE,
        );
        if zoom >= 4.0 {
            painter.text(
                pos - Vec2::new(0.0, sz.y * 0.62),
                egui::Align2::CENTER_BOTTOM,
                format!("{}->{}", c.cargo.name(), c.to_name),
                egui::FontId::proportional(9.5),
                Color32::from_rgb(255, 224, 130),
            );
        }
    }
}

/// Pixel-art climate overlay sampled on a bounded grid so it stays cheap even
/// on the full 1280x640 map. Draws rain streaks, flood glints, embers and a
/// dry haze. It reads the simulation state; it never invents weather.
pub fn draw_weather_overlay(
    painter: &egui::Painter,
    weather: &WeatherSystem,
    planet: &Planet,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
) {
    let cols = 34;
    let rows = 20;
    for gy in 0..rows {
        for gx in 0..cols {
            let sx = view_rect.left() + (gx as f32 + 0.5) / cols as f32 * view_rect.width();
            let sy = view_rect.top() + (gy as f32 + 0.5) / rows as f32 * view_rect.height();
            let wx = ((sx - map_rect.left()) / zoom).rem_euclid(GRID_W as f32);
            let wy = ((sy - map_rect.top()) / zoom).clamp(0.0, (GRID_H - 1) as f32);
            let idx = planet.idx_at(wx, wy);

            let rain = planet.rainfall[idx];
            if rain > 0.52 {
                let a = ((rain - 0.52) * 220.0).clamp(0.0, 150.0) as u8;
                let jitter = (gx as f32 * 1.7 + gy as f32 * 0.9).sin() * 2.0;
                painter.line_segment(
                    [
                        Pos2::new(sx + jitter, sy),
                        Pos2::new(sx - 2.0 + jitter, sy + 6.0),
                    ],
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(160, 200, 255, a)),
                );
            }

            // Cold-season snow at the same cheap sample grid. This uses the
            // real per-tile temperature field, not a hard-coded calendar.
            if planet.temp[idx] < 0.5 {
                let cold = ((0.5 - planet.temp[idx]) / 14.0).clamp(0.12, 1.0);
                let jitter = (gx as f32 * 2.1 + gy as f32 * 1.3).sin() * 2.4;
                painter.circle_filled(
                    Pos2::new(sx + jitter, sy + (gx % 3) as f32),
                    (0.7 + cold * 1.4).max(0.7),
                    Color32::from_rgba_unmultiplied(240, 246, 255, (45.0 + cold * 105.0) as u8),
                );
                if gx % 5 == 0 && gy % 3 == 0 {
                    painter.line_segment(
                        [
                            Pos2::new(sx + jitter, sy - 3.0),
                            Pos2::new(sx + jitter - 1.5, sy + 2.0),
                        ],
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(230, 240, 255, 135)),
                    );
                }
            }

            let water = planet.standing_water[idx];
            if water > 0.18 {
                let a = ((water - 0.18) * 150.0).clamp(0.0, 95.0) as u8;
                painter.rect_filled(
                    Rect::from_center_size(Pos2::new(sx, sy), Vec2::splat(4.0)),
                    0.0,
                    Color32::from_rgba_unmultiplied(70, 145, 225, a),
                );
            }
        }
    }

    for &idx in weather.burning.iter().take(220) {
        let wx = (idx as usize % GRID_W) as f32;
        let wy = (idx as usize / GRID_W) as f32;
        let p = Pos2::new(map_rect.left() + wx * zoom, map_rect.top() + wy * zoom);
        if !view_rect.expand(8.0).contains(p) {
            continue;
        }
        let flicker = (anim_time * 8.0 + idx as f32 * 0.37).sin() * 0.5 + 0.5;
        painter.circle_filled(
            p,
            1.5 + flicker * 2.5,
            Color32::from_rgba_unmultiplied(255, 120 + (flicker * 70.0) as u8, 40, 150),
        );
        painter.circle_filled(
            p + Vec2::new(0.0, -3.0 - flicker * 2.0),
            1.0 + flicker,
            Color32::from_rgba_unmultiplied(90, 80, 70, 90),
        );
    }

    if weather.mean_soil_moisture < 0.30 {
        let dry = ((0.30 - weather.mean_soil_moisture) / 0.30).clamp(0.0, 1.0);
        painter.rect_filled(
            view_rect,
            0.0,
            Color32::from_rgba_unmultiplied(200, 150, 70, (dry * 26.0) as u8),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn age_hair_colour_blends_without_overflowing() {
        let c = mix_rgb([20, 30, 40], [210, 210, 220], 0.5);
        assert!((c.r() as i32 - 115).abs() <= 1);
        assert!(mix_rgb([255, 255, 255], [0, 0, 0], 2.0) == Color32::BLACK);
    }
}
