use crate::sim::beings::BeingsWorld;
use crate::sim::civilization::{Building, BuildingKind, CivilizationSystem, Room, TileRect};
use crate::sim::fauna::{FaunaState, FaunaWorld, Species};
use crate::sim::hazards::HazardsSystem;
use crate::sim::language::{CommContext, SYLLABLES};
use crate::sim::planet::{Biome, Planet, GRID_H, GRID_W};
use crate::sim::space::{OffworldBldKind, SpaceProgram};
use crate::sim::weather::WeatherSystem;
use crate::ui::pixel_sprites::SpriteAtlas;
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
            let tex = match b {
                Biome::Taiga => &atlas.trees[1],
                Biome::Savanna => &atlas.trees[2],
                _ => &atlas.trees[0],
            };
            let rect = Rect::from_center_size(pos - Vec2::new(0.0, sz.y * 0.2), sz);
            painter.image(tex.id(), rect, UV_NORMAL, Color32::WHITE);
        }
    }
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

fn room_screen_rect(body: Rect, footprint: TileRect, room: &Room) -> Rect {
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
            crate::sim::civilization::RoomKind::Living => Color32::from_rgb(126, 94, 68),
            crate::sim::civilization::RoomKind::Storage => Color32::from_rgb(88, 76, 62),
            crate::sim::civilization::RoomKind::Study
            | crate::sim::civilization::RoomKind::Research => Color32::from_rgb(92, 104, 120),
            crate::sim::civilization::RoomKind::Healing => Color32::from_rgb(110, 132, 118),
            crate::sim::civilization::RoomKind::Trade => Color32::from_rgb(138, 112, 70),
            crate::sim::civilization::RoomKind::Launch => Color32::from_rgb(96, 96, 106),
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
    selected_tribe_id: Option<u32>,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    anim_time: f32,
) {
    let mut interior_occupants: HashMap<u32, Vec<usize>> = HashMap::new();
    for i in 0..beings.len() {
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

        if zoom >= 2.2 {
            for b in &t.buildings {
                let bx = map_rect.left() + b.x * zoom;
                let by = map_rect.top() + b.y * zoom;
                let bp = Pos2::new(bx, by);
                let b_sz = Vec2::splat(
                    (zoom * 2.5 * b.footprint_tiles.max(1.0).powf(0.6)).clamp(11.0, 72.0),
                );
                if !view_rect.expand(60.0).contains(bp) {
                    continue;
                }
                let tex = atlas.building_tex(b.kind, t.culture);
                painter.rect_filled(
                    Rect::from_center_size(
                        bp + Vec2::new(b_sz.x * 0.04, b_sz.y * 0.42),
                        Vec2::new(b_sz.x * 0.92, b_sz.y * 0.22),
                    ),
                    b_sz.x * 0.16,
                    Color32::from_black_alpha(70),
                );
                painter.image(
                    tex.id(),
                    Rect::from_center_size(bp, b_sz),
                    UV_NORMAL,
                    Color32::WHITE,
                );

                // Faction banner: the same architecture, visibly owned by a
                // different civilization.
                if zoom >= 3.6 {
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

                // A completed building is rendered as a cutaway: rooms and
                // the citizens currently occupying them are visible indoors.
                if b.is_operational() && zoom >= 4.5 {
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

                if b.construction_left > 0.0 {
                    let total = b.construction_total.max(0.1);
                    let progress = (1.0 - b.construction_left / total).clamp(0.0, 1.0);
                    let r = Rect::from_center_size(bp, b_sz);
                    let scaffold = Color32::from_rgb(190, 146, 82);
                    painter.rect_stroke(
                        r,
                        0.0,
                        Stroke::new(1.2, scaffold),
                        egui::StrokeKind::Outside,
                    );
                    for k in 1..4 {
                        let y = r.top() + r.height() * k as f32 / 4.0;
                        painter.line_segment(
                            [Pos2::new(r.left(), y), Pos2::new(r.right(), y)],
                            Stroke::new(1.0, scaffold),
                        );
                    }
                    for k in 1..3 {
                        let x = r.left() + r.width() * k as f32 / 3.0;
                        painter.line_segment(
                            [Pos2::new(x, r.top()), Pos2::new(x, r.bottom())],
                            Stroke::new(1.0, scaffold),
                        );
                    }
                    let bar = Rect::from_min_size(
                        Pos2::new(r.left(), r.bottom() + 2.0),
                        Vec2::new(r.width(), 2.0),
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
                }

                // Animated warm firelight on Hearths & drifting chimney smoke on Houses/Workshops!
                if b.kind == BuildingKind::Hearth {
                    let pulse = (anim_time * 6.0).sin() * 0.18 + 1.0;
                    painter.circle_filled(
                        bp,
                        b_sz.x * 0.45 * pulse,
                        Color32::from_rgba_unmultiplied(255, 165, 55, 45),
                    );
                } else if matches!(b.kind, BuildingKind::House | BuildingKind::Workshop)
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

    for i in 0..fauna.len() {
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
            painter.circle_filled(pos, r, col);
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
                Rect::from_center_size(pos, sz),
                uv,
                Color32::WHITE,
            );

            if fauna.state[i] == FaunaState::Fleeing && zoom >= 8.0 {
                let e_sz = Vec2::splat((zoom * 0.72).clamp(7.0, 13.0));
                painter.image(
                    atlas.emotes[0].id(),
                    Rect::from_center_size(pos - Vec2::new(0.0, sz.y * 0.55), e_sz),
                    UV_NORMAL,
                    Color32::WHITE,
                );
            }
        }

        if selected_fauna_id == Some(fauna.ids[i]) {
            painter.circle_stroke(pos, sz.x * 0.72, Stroke::new(2.0, Color32::WHITE));
        }
    }
}

pub fn draw_humanoids(
    painter: &egui::Painter,
    atlas: &SpriteAtlas,
    beings: &BeingsWorld,
    selected_being_id: Option<u64>,
    show_signals_and_vision: bool,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
) {
    let sprite_mode = zoom >= 2.8;
    let show_words = show_signals_and_vision && zoom >= 10.5;
    let sz = Vec2::new(
        (zoom * 1.45).clamp(8.0, 26.0),
        (zoom * 1.95).clamp(11.0, 34.0),
    );
    let mut word_labels_drawn = 0usize;

    for i in 0..beings.len() {
        // Citizens who have entered a building are drawn inside its cutaway
        // interior by `draw_villages_and_buildings`.
        if beings.inside_building_id(i).is_some() || beings.inside_home[i] {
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

        if show_signals_and_vision && zoom >= 7.0 && beings.speaking[i] {
            let c_col = context_color(beings.spoken_ctx[i]);
            painter.circle_stroke(
                pos,
                sz.x * 0.62,
                Stroke::new(
                    1.0,
                    Color32::from_rgba_unmultiplied(c_col.r(), c_col.g(), c_col.b(), 52),
                ),
            );
            if show_words && word_labels_drawn < 28 {
                let w_txt = SYLLABLES[beings.spoken_word[i] as usize];
                painter.text(
                    pos - Vec2::new(0.0, sz.y * 0.62),
                    egui::Align2::CENTER_BOTTOM,
                    w_txt,
                    egui::FontId::proportional(9.5),
                    c_col,
                );
                word_labels_drawn += 1;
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
            let tex = atlas.humanoid_tex(beings.era[i], beings.culture[i], frame);
            let uv = if beings.angle[i].cos() < 0.0 {
                UV_FLIP_X
            } else {
                UV_NORMAL
            };
            painter.image(
                tex.id(),
                Rect::from_center_size(pos, sz),
                uv,
                Color32::WHITE,
            );

            // Smart Reaction Emotes (!, 💡, ♥, ⚒, 🤒, 🌾) above head!
            if zoom >= 5.5 {
                if let Some(em_tex) = atlas.emote_tex(beings.emote[i]) {
                    let e_sz = Vec2::splat((zoom * 0.9).clamp(8.0, 16.0));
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
        match b.kind {
            OffworldBldKind::LandingPad => {
                let tex = atlas.building_tex(
                    BuildingKind::Launchpad,
                    crate::sim::civilization::CultureStyle::Highland,
                );
                painter.image(
                    tex.id(),
                    Rect::from_center_size(pos, b_sz),
                    UV_NORMAL,
                    Color32::WHITE,
                );
            }
            OffworldBldKind::Biodome => {
                let tex = atlas.building_tex(
                    BuildingKind::Lab,
                    crate::sim::civilization::CultureStyle::Highland,
                );
                painter.image(
                    tex.id(),
                    Rect::from_center_size(pos, b_sz),
                    UV_NORMAL,
                    Color32::WHITE,
                );
                painter.circle_stroke(pos, b_sz.x * 0.58, Stroke::new(1.3, b_col));
            }
            OffworldBldKind::TerraTower => {
                let tex = atlas.building_tex(
                    BuildingKind::Workshop,
                    crate::sim::civilization::CultureStyle::Highland,
                );
                painter.image(
                    tex.id(),
                    Rect::from_center_size(pos, b_sz),
                    UV_NORMAL,
                    Color32::WHITE,
                );
                painter.circle_filled(
                    pos,
                    b_sz.x * 0.75,
                    Color32::from_rgba_unmultiplied(80, 235, 130, 35),
                );
            }
            OffworldBldKind::ResearchLab => {
                let tex = atlas.building_tex(
                    BuildingKind::Academy,
                    crate::sim::civilization::CultureStyle::Highland,
                );
                painter.image(
                    tex.id(),
                    Rect::from_center_size(pos, b_sz),
                    UV_NORMAL,
                    Color32::WHITE,
                );
            }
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
