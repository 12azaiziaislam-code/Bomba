//! Live interior view for the inspector panel.
//!
//! The map never opens a building roof on its own. Selecting a building shows
//! its furnished plan here, drawn from the same authoritative rooms,
//! furniture and indoor occupants as the simulation. The sprite sheets are
//! the authored Top-Down Retro Interior pack; floors and furniture are only
//! presentation, while room membership, activity and occupation come from the
//! running world.

use eframe::egui::{
    self, Align2, Color32, ColorImage, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind,
    TextureHandle, TextureOptions, Ui, Vec2,
};
use std::f32::consts::TAU;

use crate::sim::civilization::{
    Building, BuildingInterior, BuildingKind, FurnitureKind, IndoorActivity, InteriorOccupant,
    Room, RoomKind,
};
use crate::ui::theme;

// ---------------------------------------------------------------------------
// Embedded art
// ---------------------------------------------------------------------------

const FURNITURE_1_PNG: &[u8] =
    include_bytes!("../../assets/Top-Down_Retro_Interior/TopDownHouse_FurnitureState1.png");
const FURNITURE_2_PNG: &[u8] =
    include_bytes!("../../assets/Top-Down_Retro_Interior/TopDownHouse_FurnitureState2.png");
const SMALL_ITEMS_PNG: &[u8] =
    include_bytes!("../../assets/Top-Down_Retro_Interior/TopDownHouse_SmallItems.png");
const FLOORS_PNG: &[u8] =
    include_bytes!("../../assets/Top-Down_Retro_Interior/TopDownHouse_FloorsAndWalls.png");

const SHEET_FURNITURE_1: usize = 0;
const SHEET_FURNITURE_2: usize = 1;
const SHEET_SMALL: usize = 2;
const SHEET_FLOORS: usize = 3;

#[derive(Clone)]
struct Atlases {
    textures: [TextureHandle; 4],
    sizes: [Vec2; 4],
}

impl Atlases {
    fn get(ctx: &egui::Context) -> Self {
        let id = egui::Id::new("genesis_interior_atlases_v1");
        if let Some(found) = ctx.data(|d| d.get_temp::<Self>(id)) {
            return found;
        }
        let loaded = Self::load(ctx);
        ctx.data_mut(|d| d.insert_temp(id, loaded.clone()));
        loaded
    }

    fn load(ctx: &egui::Context) -> Self {
        let (f1, s1) = decode_png(FURNITURE_1_PNG);
        let (f2, s2) = decode_png(FURNITURE_2_PNG);
        let (small, ss) = decode_png(SMALL_ITEMS_PNG);
        let (floors, sf) = decode_png(FLOORS_PNG);
        let textures = [
            ctx.load_texture("interior_furniture_1", f1, TextureOptions::NEAREST),
            ctx.load_texture("interior_furniture_2", f2, TextureOptions::NEAREST),
            ctx.load_texture("interior_small_items", small, TextureOptions::NEAREST),
            ctx.load_texture("interior_floors", floors, TextureOptions::NEAREST),
        ];
        Self {
            textures,
            sizes: [s1, s2, ss, sf],
        }
    }

    fn texture(&self, sheet: usize) -> &TextureHandle {
        &self.textures[sheet.min(3)]
    }

    fn size(&self, sheet: usize) -> Vec2 {
        self.sizes[sheet.min(3)]
    }

    fn uv(&self, sheet: usize, src: [f32; 4]) -> Rect {
        let size = self.size(sheet);
        Rect::from_min_max(
            Pos2::new(src[0] / size.x, src[1] / size.y),
            Pos2::new((src[0] + src[2]) / size.x, (src[1] + src[3]) / size.y),
        )
    }
}

fn decode_png(bytes: &[u8]) -> (ColorImage, Vec2) {
    let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    let mut reader = decoder
        .read_info()
        .expect("embedded interior PNG must have a valid header");
    let mut buffer = vec![0; reader
        .output_buffer_size()
        .expect("PNG output size must be known")];
    let info = reader
        .next_frame(&mut buffer)
        .expect("embedded interior PNG must decode");
    assert_eq!(
        info.color_type,
        png::ColorType::Rgba,
        "interior art ships as RGBA"
    );
    let size = [info.width as usize, info.height as usize];
    let data = &buffer[..info.buffer_size()];
    let image = ColorImage::from_rgba_unmultiplied(size, data);
    (
        image,
        Vec2::new(info.width as f32, info.height as f32),
    )
}

// ---------------------------------------------------------------------------
// Furniture atlas mapping
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Art {
    Sprite { sheet: usize, src: [f32; 4] },
    Bed,
    Cot,
    Blackboard,
    Anvil,
    Loom,
    RocketCradle,
    Plow,
    Firepit,
    Stage,
}

#[derive(Clone, Copy)]
struct FurnitureArt {
    art: Art,
    /// Maximum slot size as a fraction of the room.
    slot: Vec2,
    /// Alternate palette sprite sheet for odd building ids.
    alt_sheet: bool,
}

fn furniture_art(kind: FurnitureKind) -> FurnitureArt {
    use FurnitureKind::*;
    match kind {
        Bed => FurnitureArt {
            art: Art::Bed,
            slot: Vec2::new(0.38, 0.30),
            alt_sheet: false,
        },
        Cot => FurnitureArt {
            art: Art::Cot,
            slot: Vec2::new(0.34, 0.24),
            alt_sheet: false,
        },
        Table => FurnitureArt {
            art: Art::Sprite {
                sheet: SHEET_FURNITURE_1,
                src: [1.0, 32.0, 46.0, 30.0],
            },
            slot: Vec2::new(0.50, 0.40),
            alt_sheet: true,
        },
        Bench => FurnitureArt {
            art: Art::Sprite {
                sheet: SHEET_FURNITURE_1,
                src: [128.0, 4.0, 31.0, 28.0],
            },
            slot: Vec2::new(0.42, 0.34),
            alt_sheet: true,
        },
        Shelf => FurnitureArt {
            art: Art::Sprite {
                sheet: SHEET_FURNITURE_1,
                src: [33.0, 64.0, 46.0, 47.0],
            },
            slot: Vec2::new(0.30, 0.46),
            alt_sheet: true,
        },
        Hearth => FurnitureArt {
            art: Art::Sprite {
                sheet: SHEET_FURNITURE_1,
                src: [148.0, 112.0, 24.0, 41.0],
            },
            slot: Vec2::new(0.30, 0.44),
            alt_sheet: true,
        },
        CookingPot => FurnitureArt {
            art: Art::Sprite {
                sheet: SHEET_SMALL,
                src: [64.0, 64.0, 16.0, 16.0],
            },
            slot: Vec2::new(0.16, 0.20),
            alt_sheet: false,
        },
        Desk => FurnitureArt {
            art: Art::Sprite {
                sheet: SHEET_FURNITURE_1,
                src: [177.0, 262.0, 30.0, 25.0],
            },
            slot: Vec2::new(0.38, 0.32),
            alt_sheet: true,
        },
        Blackboard => FurnitureArt {
            art: Art::Blackboard,
            slot: Vec2::new(0.52, 0.18),
            alt_sheet: false,
        },
        Anvil => FurnitureArt {
            art: Art::Anvil,
            slot: Vec2::new(0.24, 0.20),
            alt_sheet: false,
        },
        Workbench => FurnitureArt {
            art: Art::Sprite {
                sheet: SHEET_FURNITURE_1,
                src: [1.0, 32.0, 46.0, 30.0],
            },
            slot: Vec2::new(0.52, 0.38),
            alt_sheet: true,
        },
        Loom => FurnitureArt {
            art: Art::Loom,
            slot: Vec2::new(0.34, 0.36),
            alt_sheet: false,
        },
        Crate => FurnitureArt {
            art: Art::Sprite {
                sheet: SHEET_SMALL,
                src: [96.0, 32.0, 16.0, 16.0],
            },
            slot: Vec2::new(0.20, 0.22),
            alt_sheet: false,
        },
        HerbRack => FurnitureArt {
            art: Art::Sprite {
                sheet: SHEET_FURNITURE_1,
                src: [97.0, 66.0, 46.0, 45.0],
            },
            slot: Vec2::new(0.30, 0.44),
            alt_sheet: true,
        },
        Counter => FurnitureArt {
            art: Art::Sprite {
                sheet: SHEET_FURNITURE_1,
                src: [96.0, 198.0, 88.0, 36.0],
            },
            slot: Vec2::new(0.66, 0.34),
            alt_sheet: true,
        },
        Stage => FurnitureArt {
            art: Art::Stage,
            slot: Vec2::new(0.58, 0.42),
            alt_sheet: false,
        },
        RocketCradle => FurnitureArt {
            art: Art::RocketCradle,
            slot: Vec2::new(0.44, 0.58),
            alt_sheet: false,
        },
        Plow => FurnitureArt {
            art: Art::Plow,
            slot: Vec2::new(0.44, 0.24),
            alt_sheet: false,
        },
        Firepit => FurnitureArt {
            art: Art::Firepit,
            slot: Vec2::new(0.32, 0.30),
            alt_sheet: false,
        },
    }
}

// ---------------------------------------------------------------------------
// Floors
// ---------------------------------------------------------------------------

const TILE_WOOD: [f32; 4] = [18.0, 84.0, 16.0, 16.0];
const TILE_PALE_WOOD: [f32; 4] = [146.0, 20.0, 16.0, 16.0];
const TILE_DARK_WOOD: [f32; 4] = [82.0, 52.0, 16.0, 16.0];
const TILE_GREEN_CARPET: [f32; 4] = [18.0, 20.0, 16.0, 16.0];
const TILE_ORANGE_CARPET: [f32; 4] = [82.0, 20.0, 16.0, 16.0];
const TILE_BEIGE: [f32; 4] = [82.0, 84.0, 16.0, 16.0];
const TILE_TERRACOTTA: [f32; 4] = [210.0, 84.0, 16.0, 16.0];

fn room_floor(room: &Room) -> ([f32; 4], Color32) {
    match room.kind {
        RoomKind::Common | RoomKind::HearthRoom => {
            (TILE_WOOD, Color32::from_rgba_unmultiplied(255, 196, 120, 14))
        }
        RoomKind::Sleeping => (
            TILE_WOOD,
            Color32::from_rgba_unmultiplied(255, 178, 110, 18),
        ),
        RoomKind::Kitchen | RoomKind::Stall => {
            if room.id % 2 == 0 {
                (TILE_BEIGE, Color32::from_rgba_unmultiplied(255, 244, 212, 12))
            } else {
                (TILE_TERRACOTTA, Color32::from_rgba_unmultiplied(255, 220, 180, 10))
            }
        }
        RoomKind::Study | RoomKind::Scriptorium | RoomKind::Classroom => (
            TILE_DARK_WOOD,
            Color32::from_rgba_unmultiplied(120, 156, 224, 16),
        ),
        RoomKind::WorkshopFloor | RoomKind::Storage | RoomKind::LaunchPad => (
            TILE_TERRACOTTA,
            Color32::from_rgba_unmultiplied(220, 220, 220, 8),
        ),
        RoomKind::ControlRoom => (
            TILE_DARK_WOOD,
            Color32::from_rgba_unmultiplied(80, 200, 220, 18),
        ),
        RoomKind::Ward | RoomKind::Apothecary => (
            TILE_BEIGE,
            Color32::from_rgba_unmultiplied(110, 224, 200, 18),
        ),
        RoomKind::Meeting => (
            TILE_GREEN_CARPET,
            Color32::from_rgba_unmultiplied(160, 200, 120, 12),
        ),
        RoomKind::Field => (
            TILE_WOOD,
            Color32::from_rgba_unmultiplied(120, 90, 48, 0),
        ),
    }
}

// ---------------------------------------------------------------------------
// Public draw entry point
// ---------------------------------------------------------------------------

/// Draw the selected building's live interior. Called only from the building
/// inspector; it never paints over the world map.
pub fn draw_live_interior(
    ui: &mut Ui,
    building: &Building,
    interior: &BuildingInterior,
    occupants: &[InteriorOccupant],
    anim_time: f32,
) {
    ui.horizontal(|ui| {
        let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
        ui.painter()
            .circle_filled(dot_rect.center(), 3.0, theme::GREEN);
        ui.label(
            RichText::new("LIVE INTERIOR")
                .strong()
                .size(11.0)
                .color(theme::GOLD),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                RichText::new(format!(
                    "{} inside",
                    occupants.len()
                ))
                .size(9.5)
                .color(theme::TEXT_DIM),
            );
        });
    });

    if building.construction_left > 0.0 {
        theme::caption(
            ui,
            "The interior opens when the building is finished. The simulation is still raising the shell.",
        );
        return;
    }
    if building.condition <= 0.01 {
        theme::caption(ui, "This building is ruined. No interior can be read.");
        return;
    }
    if interior.rooms.is_empty() {
        theme::caption(ui, "No rooms are recorded for this building.");
        return;
    }

    let atlas = Atlases::get(ui.ctx());
    let available = ui.available_width().clamp(150.0, 330.0) - 2.0;
    let footprint = building.footprint;
    let aspect = (footprint.w.max(1) as f32 / footprint.h.max(1) as f32).clamp(1.05, 1.55);
    // Preserve the footprint's aspect instead of stretching a square house
    // into a wide panel. The height cap keeps the dossier readable at 768 px.
    let mut width = available;
    let mut height = width / aspect;
    if height > 250.0 {
        height = 250.0;
        width = (height * aspect).min(available);
    }
    height = height.max(132.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());

    let painter = ui.painter().clone();
    let hits = paint_scene(
        &painter,
        &atlas,
        rect,
        building,
        interior,
        occupants,
        anim_time,
    );

    // Hovering a figure names it without adding permanent labels to a small
    // plan. A click still selects the citizen through the normal map path.
    for (hit, index) in hits {
        if let Some(occ) = occupants.get(index) {
            ui.interact(
                hit,
                ui.id().with(("interior_occupant", occ.being_id)),
                Sense::hover(),
            )
            .on_hover_text(format!(
                "{} - {} in {}{}",
                occ.name,
                occ.activity.name(),
                occ.room_kind.name(),
                if occ.covert { " (covert)" } else { "" }
            ));
        }
    }

    ui.add_space(5.0);
    if occupants.is_empty() {
        theme::caption(
            ui,
            "Nobody is inside right now. The plan and its furniture are still the building's real layout.",
        );
    } else {
        ui.label(
            RichText::new(format!("Inside now ({})", occupants.len()))
                .size(9.5)
                .color(theme::TEXT_DIM),
        );
        for occ in occupants.iter().take(8) {
            ui.horizontal(|ui| {
                let color = person_color(occ);
                let (dot, _) = ui.allocate_exact_size(Vec2::splat(7.0), Sense::hover());
                ui.painter().circle_filled(dot.center(), 2.5, color);
                let label = if occ.covert {
                    format!(
                        "{} - {} in {} [covert]",
                        occ.name,
                        occ.activity.name(),
                        occ.room_kind.name()
                    )
                } else {
                    format!(
                        "{} - {} in {}",
                        occ.name,
                        occ.activity.name(),
                        occ.room_kind.name()
                    )
                };
                ui.label(
                    RichText::new(label)
                        .size(9.2)
                        .color(if occ.covert { theme::VIOLET } else { theme::TEXT_DIM }),
                );
            });
        }
        if occupants.len() > 8 {
            theme::caption(
                ui,
                &format!("+{} more inside", occupants.len() - 8),
            );
        }
    }
    theme::caption(
        ui,
        "Rooms, furniture and people are read from the simulation. The map keeps the exterior closed.",
    );
}

// ---------------------------------------------------------------------------
// Scene painting
// ---------------------------------------------------------------------------

fn paint_scene(
    painter: &egui::Painter,
    atlas: &Atlases,
    frame: Rect,
    building: &Building,
    interior: &BuildingInterior,
    occupants: &[InteriorOccupant],
    anim_time: f32,
) -> Vec<(Rect, usize)> {
    let (wall_base, wall_light, wall_dark) = wall_palette(building.kind);
    let outer = frame.shrink(1.0);
    painter.rect_filled(frame, 3.0, theme::BG_INSET);
    painter.rect_stroke(
        frame,
        3.0,
        Stroke::new(1.0, theme::STROKE),
        StrokeKind::Inside,
    );
    painter.rect_filled(outer, 2.0, wall_base);

    let wall = (outer.width() * 0.016).clamp(4.0, 6.0);
    let floor = outer.shrink(wall);
    painter.rect_filled(floor, 1.0, Color32::from_rgb(58, 42, 28));
    painter.rect_stroke(
        floor,
        0.0,
        Stroke::new(1.0, wall_dark),
        StrokeKind::Inside,
    );

    // Wall light and shadow: a thin top bevel and a heavier base make the
    // plan read as a room rather than a flat rectangle.
    painter.rect_filled(
        Rect::from_min_size(outer.min, Vec2::new(outer.width(), 1.5)),
        0.0,
        wall_light,
    );
    painter.rect_filled(
        Rect::from_min_size(
            Pos2::new(outer.left(), outer.bottom() - 2.0),
            Vec2::new(outer.width(), 2.0),
        ),
        0.0,
        wall_dark,
    );
    let mut stud_x = outer.left() + 10.0;
    while stud_x < outer.right() - 6.0 {
        painter.line_segment(
            [
                Pos2::new(stud_x, outer.top() + 2.0),
                Pos2::new(stud_x, floor.top() - 1.0),
            ],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(0, 0, 0, 28)),
        );
        stud_x += 17.0;
    }

    // Room floors. The tile pattern is aligned to the whole floor, not to the
    // room, so adjoining rooms share a continuous grain.
    let tile_px = (floor.width() / 14.0).clamp(10.0, 18.0);
    for room in &interior.rooms {
        let room_rect = normalized_rect(floor, room.x, room.y, room.w, room.h);
        let inner = room_rect.shrink(1.0);
        if inner.width() <= 1.0 || inner.height() <= 1.0 {
            continue;
        }
        if room.kind == RoomKind::Field {
            painter.rect_filled(inner, 0.0, Color32::from_rgb(101, 76, 45));
            let furrow = Color32::from_rgb(84, 62, 36);
            let mut y = inner.top() + 3.0;
            while y < inner.bottom() {
                painter.line_segment(
                    [Pos2::new(inner.left(), y), Pos2::new(inner.right(), y)],
                    Stroke::new(1.0, furrow),
                );
                y += 6.0;
            }
        } else {
            let (tile, wash) = room_floor(room);
            draw_floor_tiles(painter, atlas, inner, floor, tile, tile_px);
            if wash.a() > 0 {
                painter.rect_filled(inner, 0.0, wash);
            }
        }
        painter.rect_stroke(
            room_rect,
            0.0,
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(38, 25, 16, 190)),
            StrokeKind::Inside,
        );
    }

    // Rugs sit under the furniture and make the common rooms feel lived in.
    for room in &interior.rooms {
        if !matches!(
            room.kind,
            RoomKind::Common
                | RoomKind::Meeting
                | RoomKind::HearthRoom
                | RoomKind::Sleeping
                | RoomKind::Study
        ) {
            continue;
        }
        let rr = normalized_rect(floor, room.x, room.y, room.w, room.h).shrink(2.0);
        if rr.width() < 48.0 || rr.height() < 34.0 {
            continue;
        }
        let rug = Rect::from_center_size(
            rr.center() + Vec2::new(0.0, rr.height() * 0.06),
            Vec2::new(
                rr.width() * if room.kind == RoomKind::Sleeping { 0.60 } else { 0.50 },
                rr.height() * 0.34,
            ),
        );
        let sheet = furniture_sheet(building.id);
        painter.image(
            atlas.texture(sheet).id(),
            rug,
            atlas.uv(sheet, [133.0, 50.0, 22.0, 12.0]),
            Color32::from_rgba_unmultiplied(255, 255, 255, 225),
        );
    }

    // Furniture, back to front.
    let mut pieces: Vec<_> = interior.furniture.iter().collect();
    pieces.sort_by(|a, b| a.y.total_cmp(&b.y));
    for piece in pieces {
        let Some(room) = interior.rooms.iter().find(|r| r.id == piece.room_id) else {
            continue;
        };
        let rr = normalized_rect(floor, room.x, room.y, room.w, room.h).shrink(2.0);
        if rr.width() < 8.0 || rr.height() < 8.0 {
            continue;
        }
        let art = furniture_art(piece.kind);
        let center = Pos2::new(
            floor.left() + piece.x.clamp(0.0, 1.0) * floor.width(),
            floor.top() + piece.y.clamp(0.0, 1.0) * floor.height(),
        );
        let max = Vec2::new(
            (rr.width() * art.slot.x).max(7.0),
            (rr.height() * art.slot.y).max(7.0),
        );
        match art.art {
            Art::Sprite { sheet, src } => {
                let sheet = if art.alt_sheet {
                    furniture_sheet(building.id)
                } else {
                    sheet
                };
                let aspect = src[2] / src[3].max(1.0);
                let dest_size = fit_aspect(max, aspect);
                let dest = clamp_center(center, dest_size, rr);
                painter.image(
                    atlas.texture(sheet).id(),
                    dest,
                    atlas.uv(sheet, src),
                    Color32::WHITE,
                );
            }
            custom => {
                let dest_size = custom_size(custom, max);
                let dest = clamp_center(center, dest_size, rr);
                draw_custom(painter, custom, dest, building.id, anim_time);
            }
        }
    }

    paint_room_decor(painter, atlas, floor, building, interior);
    paint_door_and_windows(painter, atlas, frame, building, wall_dark, wall_light);

    // Room labels stay small and above the furniture so the plan is readable
    // without a legend.
    for room in &interior.rooms {
        let rr = normalized_rect(floor, room.x, room.y, room.w, room.h);
        if rr.width() < 46.0 || rr.height() < 24.0 || interior.rooms.len() < 2 {
            continue;
        }
        let label = room.kind.name().to_uppercase();
        let pos = Pos2::new(rr.left() + 4.0, rr.top() + 2.0);
        painter.text(
            pos + Vec2::splat(1.0),
            Align2::LEFT_TOP,
            &label,
            FontId::proportional(7.4),
            Color32::from_black_alpha(190),
        );
        painter.text(
            pos,
            Align2::LEFT_TOP,
            &label,
            FontId::proportional(7.4),
            Color32::from_rgba_unmultiplied(246, 232, 204, 220),
        );
    }

    // Occupants are drawn last and sorted by depth.
    let mut order: Vec<usize> = (0..occupants.len()).collect();
    order.sort_by(|&a, &b| {
        occupants[a]
            .local_y
            .total_cmp(&occupants[b].local_y)
    });
    let mut hits = Vec::with_capacity(occupants.len());
    for index in order {
        let occ = &occupants[index];
        let Some(room) = interior.rooms.iter().find(|r| r.id == occ.room_id) else {
            continue;
        };
        let rr = normalized_rect(floor, room.x, room.y, room.w, room.h).shrink(2.0);
        if rr.width() < 6.0 || rr.height() < 6.0 {
            continue;
        }
        let center = occupant_center(floor, room, occ, anim_time, rr);
        let h = (floor.height() * 0.075).clamp(10.0, 18.0);
        draw_person(painter, center, h, occ, anim_time);
        hits.push((
            Rect::from_center_size(center, Vec2::new(h * 0.75, h * 1.25)).expand(2.0),
            index,
        ));
    }

    hits
}

fn draw_floor_tiles(
    painter: &egui::Painter,
    atlas: &Atlases,
    rect: Rect,
    floor: Rect,
    tile: [f32; 4],
    tile_px: f32,
) {
    let clipped = rect.intersect(painter.clip_rect());
    if clipped.width() <= 0.0 || clipped.height() <= 0.0 {
        return;
    }
    let p = painter.with_clip_rect(clipped);
    let uv = atlas.uv(SHEET_FLOORS, tile);
    let x0 = floor.left() + ((rect.left() - floor.left()) / tile_px).floor() * tile_px;
    let y0 = floor.top() + ((rect.top() - floor.top()) / tile_px).floor() * tile_px;
    let mut y = y0;
    while y < rect.bottom() {
        let mut x = x0;
        while x < rect.right() {
            p.image(
                atlas.texture(SHEET_FLOORS).id(),
                Rect::from_min_size(Pos2::new(x, y), Vec2::splat(tile_px)),
                uv,
                Color32::WHITE,
            );
            x += tile_px;
        }
        y += tile_px;
    }
}

fn paint_room_decor(
    painter: &egui::Painter,
    atlas: &Atlases,
    floor: Rect,
    building: &Building,
    interior: &BuildingInterior,
) {
    for room in &interior.rooms {
        let rr = normalized_rect(floor, room.x, room.y, room.w, room.h).shrink(3.0);
        if rr.width() < 40.0 || rr.height() < 34.0 {
            continue;
        }
        let sheet = furniture_sheet(building.id);
        match room.kind {
            RoomKind::Common
            | RoomKind::Meeting
            | RoomKind::HearthRoom
            | RoomKind::Sleeping
            | RoomKind::Study => {
                // A small plant in the corner.
                let plant = Rect::from_min_size(
                    Pos2::new(rr.right() - 13.0, rr.top() + 3.0),
                    Vec2::new(10.0, 14.0),
                );
                painter.image(
                    atlas.texture(SHEET_SMALL).id(),
                    plant,
                    atlas.uv(SHEET_SMALL, [96.0, 16.0, 16.0, 16.0]),
                    Color32::from_rgba_unmultiplied(255, 255, 255, 235),
                );
            }
            _ => {}
        }
        if matches!(
            room.kind,
            RoomKind::Common | RoomKind::Meeting | RoomKind::Study | RoomKind::HearthRoom
        ) {
            // Two small framed pictures above the back wall.
            let frame_a = Rect::from_min_size(
                Pos2::new(rr.left() + rr.width() * 0.34, rr.top() + 1.0),
                Vec2::new(11.0, 8.0),
            );
            painter.image(
                atlas.texture(SHEET_SMALL).id(),
                frame_a,
                atlas.uv(SHEET_SMALL, [16.0, 16.0, 32.0, 16.0]),
                Color32::from_rgba_unmultiplied(255, 255, 255, 230),
            );
            let frame_b = Rect::from_min_size(
                Pos2::new(rr.left() + rr.width() * 0.58, rr.top() + 1.0),
                Vec2::new(8.0, 8.0),
            );
            painter.image(
                atlas.texture(SHEET_SMALL).id(),
                frame_b,
                atlas.uv(SHEET_SMALL, [0.0, 16.0, 16.0, 16.0]),
                Color32::from_rgba_unmultiplied(255, 255, 255, 230),
            );
        }
        let _ = sheet;
    }
}

fn paint_door_and_windows(
    painter: &egui::Painter,
    _atlas: &Atlases,
    frame: Rect,
    building: &Building,
    wall_dark: Color32,
    wall_light: Color32,
) {
    let outer = frame.shrink(1.0);
    let wall = (outer.width() * 0.016).clamp(4.0, 6.0);
    let floor = outer.shrink(wall);

    // The simulation stores the entrance on the footprint edge. Map its
    // position onto the matching wall so the plan and the door on the map agree.
    let fw = building.footprint.w.max(1) as f32;
    let fh = building.footprint.h.max(1) as f32;
    let door_nx = ((building.door.0 - building.footprint.x) as f32 + 0.5) / fw;
    let door_ny = ((building.door.1 - building.footprint.y) as f32 + 0.5) / fh;
    let door_span = (outer.width().min(outer.height()) * 0.12).clamp(9.0, 18.0);
    let wall_band = wall + 1.0;
    let (door, vertical) = match building.orientation {
        crate::sim::civilization::Orientation::North => (
            Rect::from_min_size(
                Pos2::new(
                    outer.left() + outer.width() * door_nx.clamp(0.12, 0.88)
                        - door_span * 0.5,
                    outer.top() - 0.5,
                ),
                Vec2::new(door_span, wall_band),
            ),
            false,
        ),
        crate::sim::civilization::Orientation::South => (
            Rect::from_min_size(
                Pos2::new(
                    outer.left() + outer.width() * door_nx.clamp(0.12, 0.88)
                        - door_span * 0.5,
                    floor.bottom() - 0.5,
                ),
                Vec2::new(door_span, wall_band),
            ),
            false,
        ),
        crate::sim::civilization::Orientation::West => (
            Rect::from_min_size(
                Pos2::new(
                    outer.left() - 0.5,
                    outer.top() + outer.height() * door_ny.clamp(0.12, 0.88)
                        - door_span * 0.5,
                ),
                Vec2::new(wall_band, door_span),
            ),
            true,
        ),
        crate::sim::civilization::Orientation::East => (
            Rect::from_min_size(
                Pos2::new(
                    floor.right() - 0.5,
                    outer.top() + outer.height() * door_ny.clamp(0.12, 0.88)
                        - door_span * 0.5,
                ),
                Vec2::new(wall_band, door_span),
            ),
            true,
        ),
    };
    painter.rect_filled(door, 0.0, Color32::from_rgb(35, 23, 14));
    let threshold = if vertical {
        Rect::from_min_size(
            Pos2::new(door.left(), door.top() + 1.0),
            Vec2::new(1.5, door.height() - 2.0),
        )
    } else {
        Rect::from_min_size(
            Pos2::new(door.left() + 1.0, door.top()),
            Vec2::new(door.width() - 2.0, 1.5),
        )
    };
    painter.rect_filled(threshold, 0.0, wall_light);
    if vertical {
        painter.line_segment(
            [
                Pos2::new(door.left() + 1.0, door.top() + door.height() * 0.5),
                Pos2::new(door.right(), door.top() + door.height() * 0.5),
            ],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(210, 166, 96, 100)),
        );
    } else {
        painter.line_segment(
            [
                Pos2::new(door.left() + door.width() * 0.5, door.top() + 1.0),
                Pos2::new(door.left() + door.width() * 0.5, door.bottom()),
            ],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(210, 166, 96, 100)),
        );
    }

    // Two narrow daylight slots in the back wall.
    for t in [0.30_f32, 0.68] {
        let x = outer.left() + outer.width() * t;
        let win = Rect::from_min_size(
            Pos2::new(x - 5.0, outer.top() - 0.5),
            Vec2::new(10.0, wall + 1.0),
        );
        painter.rect_filled(win, 0.0, Color32::from_rgb(126, 160, 186));
        painter.line_segment(
            [
                Pos2::new(win.center().x, win.top()),
                Pos2::new(win.center().x, win.bottom()),
            ],
            Stroke::new(1.0, wall_dark),
        );
    }
}

// ---------------------------------------------------------------------------
// Custom furniture
// ---------------------------------------------------------------------------

fn draw_custom(
    painter: &egui::Painter,
    art: Art,
    r: Rect,
    building_id: u32,
    anim_time: f32,
) {
    match art {
        Art::Bed => {
            let wood = Color32::from_rgb(92, 58, 34);
            let wood_light = Color32::from_rgb(134, 90, 52);
            let linen = Color32::from_rgb(226, 206, 168);
            let blanket = if building_id % 3 == 0 {
                Color32::from_rgb(112, 72, 58)
            } else if building_id % 3 == 1 {
                Color32::from_rgb(72, 96, 104)
            } else {
                Color32::from_rgb(104, 92, 56)
            };
            let body = Rect::from_center_size(r.center(), r.size() * 0.94);
            painter.rect_filled(body.translate(Vec2::new(1.0, 1.5)), 2.0, Color32::from_black_alpha(55));
            painter.rect_filled(body, 2.0, wood);
            painter.rect_filled(body.shrink(1.2), 1.0, linen);
            let head = Rect::from_min_size(
                body.min + Vec2::new(1.2, 1.2),
                Vec2::new(body.width() * 0.15, body.height() - 2.4),
            );
            painter.rect_filled(head, 1.0, wood_light);
            let pillow = Rect::from_min_size(
                body.min + Vec2::new(body.width() * 0.19, body.height() * 0.16),
                Vec2::new(body.width() * 0.20, body.height() * 0.32),
            );
            painter.rect_filled(pillow, 1.5, Color32::from_rgb(244, 234, 210));
            let cover = Rect::from_min_size(
                body.min + Vec2::new(body.width() * 0.40, body.height() * 0.10),
                Vec2::new(body.width() * 0.57, body.height() * 0.80),
            );
            painter.rect_filled(cover, 1.0, blanket);
            painter.line_segment(
                [
                    Pos2::new(cover.left(), cover.top() + cover.height() * 0.36),
                    Pos2::new(cover.right(), cover.top() + cover.height() * 0.36),
                ],
                Stroke::new(1.0, shade(blanket, 0.82)),
            );
        }
        Art::Cot => {
            let frame = Rect::from_center_size(r.center(), r.size() * 0.92);
            painter.rect_filled(frame.translate(Vec2::new(1.0, 1.0)), 1.0, Color32::from_black_alpha(45));
            painter.rect_filled(frame, 1.0, Color32::from_rgb(110, 76, 42));
            painter.rect_filled(
                frame.shrink(1.0),
                1.0,
                Color32::from_rgb(206, 190, 154),
            );
            painter.rect_filled(
                Rect::from_min_size(
                    frame.min + Vec2::new(1.0, 1.0),
                    Vec2::new(frame.width() * 0.22, frame.height() - 2.0),
                ),
                1.0,
                Color32::from_rgb(232, 218, 188),
            );
        }
        Art::Blackboard => {
            let frame = Rect::from_center_size(r.center(), r.size() * Vec2::new(0.96, 0.90));
            painter.rect_filled(frame.translate(Vec2::new(1.0, 1.5)), 1.0, Color32::from_black_alpha(55));
            painter.rect_filled(frame, 1.0, Color32::from_rgb(104, 70, 38));
            let board = frame.shrink(1.5);
            painter.rect_filled(board, 0.0, Color32::from_rgb(38, 66, 54));
            let chalk = Color32::from_rgba_unmultiplied(226, 238, 218, 170);
            let lines = 3usize;
            for i in 0..lines {
                let y = board.top() + board.height() * (0.24 + i as f32 * 0.22);
                painter.line_segment(
                    [
                        Pos2::new(board.left() + 3.0, y),
                        Pos2::new(
                            board.right() - 3.0 - (i as f32 * 4.0),
                            y,
                        ),
                    ],
                    Stroke::new(1.0, chalk),
                );
            }
        }
        Art::Anvil => {
            let base = Rect::from_center_size(
                Pos2::new(r.center().x, r.bottom() - r.height() * 0.18),
                Vec2::new(r.width() * 0.48, r.height() * 0.34),
            );
            painter.rect_filled(base, 1.0, Color32::from_rgb(88, 58, 34));
            let body = Rect::from_center_size(
                Pos2::new(r.center().x, r.top() + r.height() * 0.34),
                Vec2::new(r.width() * 0.52, r.height() * 0.28),
            );
            painter.rect_filled(body, 1.0, Color32::from_rgb(58, 62, 66));
            painter.rect_filled(
                Rect::from_min_size(
                    Pos2::new(body.left() - r.width() * 0.10, body.top() + body.height() * 0.18),
                    Vec2::new(body.width() * 0.26, body.height() * 0.44),
                ),
                1.0,
                Color32::from_rgb(76, 80, 84),
            );
            painter.rect_filled(
                Rect::from_min_size(
                    Pos2::new(body.right() - body.width() * 0.10, body.top() + body.height() * 0.18),
                    Vec2::new(body.width() * 0.22, body.height() * 0.44),
                ),
                1.0,
                Color32::from_rgb(76, 80, 84),
            );
        }
        Art::Loom => {
            let frame = Rect::from_center_size(r.center(), r.size() * Vec2::new(0.92, 0.94));
            painter.rect_filled(frame, 1.0, Color32::from_rgb(104, 68, 38));
            painter.rect_filled(frame.shrink(1.5), 0.0, Color32::from_rgb(48, 34, 24));
            let threads = 5usize;
            for i in 0..threads {
                let x = frame.left() + frame.width() * (0.16 + i as f32 * 0.17);
                painter.line_segment(
                    [
                        Pos2::new(x, frame.top() + 2.0),
                        Pos2::new(x, frame.bottom() - 2.0),
                    ],
                    Stroke::new(1.0, Color32::from_rgb(206, 178, 118)),
                );
            }
            let cloth = Rect::from_min_size(
                Pos2::new(frame.left() + 2.0, frame.top() + frame.height() * 0.42),
                Vec2::new(frame.width() - 4.0, frame.height() * 0.34),
            );
            painter.rect_filled(cloth, 0.0, Color32::from_rgb(146, 74, 62));
        }
        Art::RocketCradle => {
            let gantry = Rect::from_center_size(r.center(), r.size() * Vec2::new(0.92, 0.96));
            painter.rect_filled(gantry, 1.0, Color32::from_rgb(58, 62, 72));
            painter.rect_stroke(
                gantry,
                1.0,
                Stroke::new(1.0, Color32::from_rgb(118, 128, 142)),
                StrokeKind::Inside,
            );
            let body = Rect::from_center_size(
                Pos2::new(r.center().x, r.top() + r.height() * 0.44),
                Vec2::new(r.width() * 0.28, r.height() * 0.62),
            );
            painter.rect_filled(body, 3.0, Color32::from_rgb(204, 210, 216));
            painter.rect_filled(
                Rect::from_center_size(
                    Pos2::new(body.center().x, body.top() + body.height() * 0.22),
                    Vec2::new(body.width() * 0.52, body.height() * 0.16),
                ),
                1.0,
                Color32::from_rgb(94, 164, 206),
            );
            painter.rect_filled(
                Rect::from_min_size(
                    Pos2::new(body.left() - body.width() * 0.24, body.bottom() - body.height() * 0.22),
                    Vec2::new(body.width() * 0.24, body.height() * 0.22),
                ),
                0.0,
                Color32::from_rgb(196, 92, 64),
            );
            painter.rect_filled(
                Rect::from_min_size(
                    Pos2::new(body.right(), body.bottom() - body.height() * 0.22),
                    Vec2::new(body.width() * 0.24, body.height() * 0.22),
                ),
                0.0,
                Color32::from_rgb(196, 92, 64),
            );
        }
        Art::Plow => {
            let beam = Rect::from_center_size(
                Pos2::new(r.center().x, r.top() + r.height() * 0.34),
                Vec2::new(r.width() * 0.90, r.height() * 0.20),
            );
            painter.rect_filled(beam, 1.0, Color32::from_rgb(116, 78, 40));
            let blade = Rect::from_center_size(
                Pos2::new(r.center().x - r.width() * 0.25, r.bottom() - r.height() * 0.28),
                Vec2::new(r.width() * 0.30, r.height() * 0.32),
            );
            painter.rect_filled(blade, 1.0, Color32::from_rgb(78, 82, 86));
            painter.line_segment(
                [
                    Pos2::new(beam.left() + 1.0, beam.bottom()),
                    Pos2::new(beam.left() + r.width() * 0.12, r.bottom() - 1.0),
                ],
                Stroke::new(2.0, Color32::from_rgb(86, 58, 32)),
            );
        }
        Art::Firepit => {
            let radius = (r.width().min(r.height()) * 0.44).max(3.0);
            painter.circle_filled(
                r.center() + Vec2::new(1.0, 2.0),
                radius,
                Color32::from_black_alpha(55),
            );
            painter.circle_filled(r.center(), radius, Color32::from_rgb(96, 84, 72));
            painter.circle_filled(
                r.center(),
                (radius * 0.72).max(2.0),
                Color32::from_rgb(46, 30, 22),
            );
            let flicker = 0.78 + (anim_time * 5.0 + building_id as f32).sin().abs() * 0.30;
            let flame_h = (radius * 1.10 * flicker).max(3.0);
            let flame_w = (radius * 0.46).max(1.5);
            painter.add(egui::Shape::convex_polygon(
                vec![
                    Pos2::new(r.center().x, r.center().y - flame_h),
                    Pos2::new(r.center().x - flame_w, r.center().y + radius * 0.18),
                    Pos2::new(r.center().x + flame_w, r.center().y + radius * 0.18),
                ],
                Color32::from_rgb(232, 126, 42),
                Stroke::NONE,
            ));
            painter.circle_filled(
                Pos2::new(r.center().x, r.center().y - flame_h * 0.22),
                (flame_w * 0.46).max(1.0),
                Color32::from_rgb(252, 216, 102),
            );
        }
        Art::Stage => {
            let deck = Rect::from_center_size(r.center(), r.size() * Vec2::new(0.92, 0.78));
            painter.rect_filled(deck.translate(Vec2::new(1.0, 1.5)), 1.0, Color32::from_black_alpha(50));
            painter.rect_filled(deck, 1.0, Color32::from_rgb(122, 82, 46));
            painter.rect_filled(deck.shrink(1.0), 0.0, Color32::from_rgb(168, 120, 66));
            let steps = Rect::from_min_size(
                Pos2::new(deck.left() + deck.width() * 0.30, deck.bottom()),
                Vec2::new(deck.width() * 0.40, (r.bottom() - deck.bottom()).max(2.0)),
            );
            painter.rect_filled(steps, 0.0, Color32::from_rgb(96, 62, 34));
            painter.rect_filled(
                Rect::from_center_size(deck.center(), Vec2::new(deck.width() * 0.46, deck.height() * 0.44)),
                0.0,
                Color32::from_rgb(126, 70, 58),
            );
        }
        // Sprite variants never reach here.
        Art::Sprite { .. } => {}
    }
}

fn custom_size(art: Art, max: Vec2) -> Vec2 {
    match art {
        Art::Bed => Vec2::new(max.x, max.y),
        Art::Cot => Vec2::new(max.x, max.y),
        Art::Blackboard => Vec2::new(max.x, max.y),
        Art::Anvil => Vec2::new(max.x, max.y),
        Art::Loom => Vec2::new(max.x, max.y),
        Art::RocketCradle => Vec2::new(max.x, max.y),
        Art::Plow => Vec2::new(max.x, max.y),
        Art::Firepit => Vec2::splat(max.x.min(max.y)),
        Art::Stage => Vec2::new(max.x, max.y),
        Art::Sprite { .. } => max,
    }
}

fn furniture_sheet(building_id: u32) -> usize {
    if building_id % 2 == 0 {
        SHEET_FURNITURE_1
    } else {
        SHEET_FURNITURE_2
    }
}

fn wall_palette(kind: BuildingKind) -> (Color32, Color32, Color32) {
    match kind {
        BuildingKind::Hut | BuildingKind::House | BuildingKind::Barn => (
            Color32::from_rgb(104, 72, 44),
            Color32::from_rgb(142, 100, 60),
            Color32::from_rgb(62, 40, 24),
        ),
        BuildingKind::Estate | BuildingKind::Hearth | BuildingKind::Market => (
            Color32::from_rgb(118, 82, 50),
            Color32::from_rgb(158, 114, 68),
            Color32::from_rgb(70, 46, 28),
        ),
        BuildingKind::Workshop | BuildingKind::Launchpad => (
            Color32::from_rgb(84, 88, 92),
            Color32::from_rgb(122, 128, 134),
            Color32::from_rgb(48, 52, 56),
        ),
        BuildingKind::Clinic | BuildingKind::Lab => (
            Color32::from_rgb(92, 110, 112),
            Color32::from_rgb(138, 160, 158),
            Color32::from_rgb(52, 68, 70),
        ),
        BuildingKind::Academy => (
            Color32::from_rgb(88, 92, 120),
            Color32::from_rgb(126, 132, 168),
            Color32::from_rgb(50, 54, 74),
        ),
        BuildingKind::FarmPlot => (
            Color32::from_rgb(104, 80, 50),
            Color32::from_rgb(140, 110, 66),
            Color32::from_rgb(62, 46, 28),
        ),
    }
}

// ---------------------------------------------------------------------------
// Geometry and people
// ---------------------------------------------------------------------------

fn normalized_rect(floor: Rect, x: f32, y: f32, w: f32, h: f32) -> Rect {
    let x = x.clamp(0.0, 1.0);
    let y = y.clamp(0.0, 1.0);
    let w = w.clamp(0.0, 1.0 - x);
    let h = h.clamp(0.0, 1.0 - y);
    Rect::from_min_size(
        Pos2::new(
            floor.left() + floor.width() * x,
            floor.top() + floor.height() * y,
        ),
        Vec2::new(floor.width() * w, floor.height() * h),
    )
}

fn fit_aspect(max: Vec2, aspect: f32) -> Vec2 {
    if aspect >= max.x / max.y.max(1.0) {
        Vec2::new(max.x, (max.x / aspect).max(1.0))
    } else {
        Vec2::new((max.y * aspect).max(1.0), max.y)
    }
}

fn clamp_center(center: Pos2, size: Vec2, bounds: Rect) -> Rect {
    let hw = size.x * 0.5;
    let hh = size.y * 0.5;
    let x = clamp_span(center.x, bounds.left() + hw, bounds.right() - hw);
    let y = clamp_span(center.y, bounds.top() + hh, bounds.bottom() - hh);
    Rect::from_center_size(Pos2::new(x, y), size)
}

fn clamp_span(value: f32, lo: f32, hi: f32) -> f32 {
    if hi < lo {
        (lo + hi) * 0.5
    } else {
        value.clamp(lo, hi)
    }
}

fn occupant_center(
    floor: Rect,
    room: &Room,
    occ: &InteriorOccupant,
    anim_time: f32,
    room_rect: Rect,
) -> Pos2 {
    let base = Pos2::new(
        floor.left() + occ.local_x.clamp(0.0, 1.0) * floor.width(),
        floor.top() + occ.local_y.clamp(0.0, 1.0) * floor.height(),
    );
    let (amp_x, amp_y) = wander(occ.activity);
    let seed = hash_unit(occ.being_id);
    let phase = seed * TAU;
    let speed = 0.22 + (seed * 0.17);
    let ox = if amp_x <= 0.0 {
        0.0
    } else {
        (anim_time * speed * TAU + phase).sin() * amp_x * room.w * floor.width()
    };
    let oy = if amp_y <= 0.0 {
        0.0
    } else {
        (anim_time * speed * 0.78 * TAU + phase * 1.7).cos() * amp_y * room.h * floor.height()
    };
    let size = Vec2::new(8.0, 15.0);
    Pos2::new(
        clamp_span(
            base.x + ox,
            room_rect.left() + size.x * 0.5,
            room_rect.right() - size.x * 0.5,
        ),
        clamp_span(
            base.y + oy,
            room_rect.top() + size.y * 0.5,
            room_rect.bottom() - size.y * 0.45,
        ),
    )
}

fn wander(activity: IndoorActivity) -> (f32, f32) {
    match activity {
        IndoorActivity::Sleeping => (0.0, 0.0),
        IndoorActivity::Resting => (0.0, 0.0),
        IndoorActivity::Working
        | IndoorActivity::Crafting
        | IndoorActivity::Healing
        | IndoorActivity::Studying
        | IndoorActivity::Reading
        | IndoorActivity::Shopping
        | IndoorActivity::Farming
        | IndoorActivity::LaunchPrep => (0.055, 0.042),
        IndoorActivity::Socializing => (0.085, 0.060),
        IndoorActivity::Cooking => (0.080, 0.052),
        IndoorActivity::Researching => (0.060, 0.042),
        IndoorActivity::Observing | IndoorActivity::Stealing => (0.100, 0.070),
    }
}

fn hash_unit(id: u64) -> f32 {
    let mut x = id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    (x & 0xFFFF) as f32 / 65535.0
}

fn person_color(occ: &InteriorOccupant) -> Color32 {
    if occ.covert {
        return theme::VIOLET;
    }
    match occ.role {
        crate::sim::civilization::CitizenRole::Forager => Color32::from_rgb(146, 184, 98),
        crate::sim::civilization::CitizenRole::Builder => Color32::from_rgb(222, 156, 82),
        crate::sim::civilization::CitizenRole::Scholar => Color32::from_rgb(122, 166, 228),
        crate::sim::civilization::CitizenRole::Healer => Color32::from_rgb(112, 206, 178),
    }
}

fn draw_person(
    painter: &egui::Painter,
    center: Pos2,
    h: f32,
    occ: &InteriorOccupant,
    anim_time: f32,
) {
    let u = h / 15.0;
    let tunic = person_color(occ);
    let trim = shade(tunic, 1.24);
    let skin = Color32::from_rgb(220, 178, 136);
    let hair = Color32::from_rgb(52, 36, 26);
    let dark = Color32::from_rgb(40, 32, 30);
    let seed = hash_unit(occ.being_id) * TAU;

    painter.circle_filled(
        Pos2::new(center.x, center.y + 5.4 * u),
        u * 4.2,
        Color32::from_black_alpha(70),
    );

    if occ.activity == IndoorActivity::Sleeping {
        let body = Rect::from_center_size(
            Pos2::new(center.x, center.y + 2.0 * u),
            Vec2::new(11.0 * u, 5.2 * u),
        );
        painter.rect_filled(body, 2.0 * u, tunic);
        painter.rect_filled(
            Rect::from_min_size(body.min + Vec2::splat(0.7 * u), Vec2::new(4.2 * u, body.height() - 1.4 * u)),
            1.2 * u,
            skin,
        );
        painter.rect_filled(
            Rect::from_min_size(
                Pos2::new(body.left() + 4.8 * u, body.top() + 0.4 * u),
                Vec2::new(body.width() - 5.2 * u, body.height() - 0.8 * u),
            ),
            1.0 * u,
            shade(tunic, 0.74),
        );
        painter.text(
            Pos2::new(center.x + 4.0 * u, center.y - 6.0 * u),
            Align2::LEFT_BOTTOM,
            "z",
            FontId::proportional(8.0),
            Color32::from_rgba_unmultiplied(220, 232, 245, 190),
        );
        return;
    }

    let moving = wander(occ.activity) != (0.0, 0.0);
    let gait = if moving {
        (anim_time * 8.0 + seed).sin()
    } else {
        0.0
    };
    let bob = if moving {
        (anim_time * 16.0 + seed).sin().abs() * 0.45
    } else {
        (anim_time * 2.0 + seed).sin().abs() * 0.18
    };
    let cx = center.x;
    let cy = center.y - bob * u;
    let leg_dy = gait * 0.75 * u;

    // Legs and feet.
    painter.rect_filled(
        Rect::from_min_size(
            Pos2::new(cx - 2.1 * u, cy + 2.6 * u + leg_dy),
            Vec2::new(1.8 * u, 4.0 * u),
        ),
        0.6 * u,
        dark,
    );
    painter.rect_filled(
        Rect::from_min_size(
            Pos2::new(cx + 0.3 * u, cy + 2.6 * u - leg_dy),
            Vec2::new(1.8 * u, 4.0 * u),
        ),
        0.6 * u,
        dark,
    );

    // Torso.
    let torso = Rect::from_min_size(
        Pos2::new(cx - 2.9 * u, cy - 2.4 * u),
        Vec2::new(5.8 * u, 5.4 * u),
    );
    painter.rect_filled(torso, 1.0 * u, tunic);
    painter.rect_filled(
        Rect::from_min_size(
            Pos2::new(torso.left(), torso.top() + torso.height() * 0.56),
            Vec2::new(torso.width(), 0.9 * u),
        ),
        0.0,
        shade(tunic, 0.72),
    );

    // Arms.
    let arm = 1.2 * u;
    painter.rect_filled(
        Rect::from_min_size(
            Pos2::new(torso.left() - arm, torso.top() + 0.5 * u - gait * 0.4 * u),
            Vec2::new(arm, 3.2 * u),
        ),
        0.4 * u,
        skin,
    );
    painter.rect_filled(
        Rect::from_min_size(
            Pos2::new(torso.right(), torso.top() + 0.5 * u + gait * 0.4 * u),
            Vec2::new(arm, 3.2 * u),
        ),
        0.4 * u,
        skin,
    );

    // Head and hair.
    let head = Rect::from_min_size(
        Pos2::new(cx - 1.9 * u, cy - 6.4 * u),
        Vec2::new(3.8 * u, 3.9 * u),
    );
    painter.rect_filled(head, 1.1 * u, skin);
    painter.rect_filled(
        Rect::from_min_size(head.min, Vec2::new(head.width(), 1.3 * u)),
        0.9 * u,
        hair,
    );

    if occ.covert {
        // A hood and a thin violet hem mark the observer without changing the
        // citizen's real role or activity.
        painter.rect_filled(
            Rect::from_min_size(
                Pos2::new(head.left() - 0.5 * u, head.top() - 0.5 * u),
                Vec2::new(head.width() + 1.0 * u, head.height() + 0.8 * u),
            ),
            1.4 * u,
            Color32::from_rgb(66, 42, 94),
        );
        painter.rect_filled(
            Rect::from_min_size(
                Pos2::new(head.left() + 0.8 * u, head.top() + 1.6 * u),
                Vec2::new(head.width() - 1.6 * u, 1.2 * u),
            ),
            0.4 * u,
            skin,
        );
        painter.line_segment(
            [
                Pos2::new(torso.left() + 0.4 * u, torso.top() + 0.8 * u),
                Pos2::new(torso.right() - 0.4 * u, torso.top() + 0.8 * u),
            ],
            Stroke::new(0.9 * u, trim),
        );
        if occ.activity == IndoorActivity::Stealing {
            let spark = 0.6 + (anim_time * 6.0 + seed).sin().abs();
            painter.circle_filled(
                Pos2::new(cx + 3.6 * u, cy + 1.2 * u),
                spark * u,
                Color32::from_rgb(236, 170, 255),
            );
        }
    } else {
        // Role sash.
        painter.line_segment(
            [
                Pos2::new(torso.left() + 0.5 * u, torso.top() + 1.6 * u),
                Pos2::new(torso.right() - 0.5 * u, torso.top() + 1.6 * u),
            ],
            Stroke::new(0.8 * u, trim),
        );
    }
}

fn shade(color: Color32, factor: f32) -> Color32 {
    let f = factor.clamp(0.0, 2.0);
    Color32::from_rgb(
        (color.r() as f32 * f).clamp(0.0, 255.0) as u8,
        (color.g() as f32 * f).clamp(0.0, 255.0) as u8,
        (color.b() as f32 * f).clamp(0.0, 255.0) as u8,
    )
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::civilization::{BuildingInterior, BuildingKind, CitizenRole, IndoorActivity};

    fn test_room() -> Room {
        Room {
            id: 0,
            kind: RoomKind::Common,
            x: 0.05,
            y: 0.05,
            w: 0.60,
            h: 0.55,
        }
    }

    fn test_occupant(activity: IndoorActivity) -> InteriorOccupant {
        InteriorOccupant {
            being_id: 42,
            name: "Mira".to_string(),
            role: CitizenRole::Forager,
            activity,
            room_id: 0,
            room_kind: RoomKind::Common,
            local_x: 0.30,
            local_y: 0.35,
            covert: false,
        }
    }

    #[test]
    fn embedded_interior_atlases_decode() {
        let (f1, s1) = decode_png(FURNITURE_1_PNG);
        let (f2, s2) = decode_png(FURNITURE_2_PNG);
        let (small, ss) = decode_png(SMALL_ITEMS_PNG);
        let (floors, sf) = decode_png(FLOORS_PNG);
        assert_eq!((f1.size[0], f1.size[1]), (208, 288));
        assert_eq!((f2.size[0], f2.size[1]), (208, 288));
        assert_eq!((small.size[0], small.size[1]), (128, 128));
        assert_eq!((floors.size[0], floors.size[1]), (288, 144));
        assert_eq!(s1, Vec2::new(208.0, 288.0));
        assert_eq!(s2, Vec2::new(208.0, 288.0));
        assert_eq!(ss, Vec2::new(128.0, 128.0));
        assert_eq!(sf, Vec2::new(288.0, 144.0));
    }

    #[test]
    fn every_furniture_kind_has_a_positive_slot() {
        use FurnitureKind::*;
        for kind in [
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
        ] {
            let art = furniture_art(kind);
            assert!(
                art.slot.x > 0.0 && art.slot.y > 0.0,
                "{kind:?} has no panel slot"
            );
            assert!(
                art.slot.x <= 0.80 && art.slot.y <= 0.80,
                "{kind:?} would overflow its room"
            );
        }
    }

    #[test]
    fn sprite_sources_stay_inside_their_sheets() {
        use FurnitureKind::*;
        let mut sheets = [false; 4];
        for kind in [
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
        ] {
            if let Art::Sprite { sheet, src } = furniture_art(kind).art {
                sheets[sheet] = true;
                let (w, h) = match sheet {
                    SHEET_FURNITURE_1 | SHEET_FURNITURE_2 => (208.0, 288.0),
                    SHEET_SMALL => (128.0, 128.0),
                    _ => (288.0, 144.0),
                };
                assert!(src[0] >= 0.0 && src[1] >= 0.0);
                assert!(src[0] + src[2] <= w, "{kind:?} x overflow");
                assert!(src[1] + src[3] <= h, "{kind:?} y overflow");
            }
        }
        assert!(sheets[SHEET_FURNITURE_1]);
        assert!(sheets[SHEET_SMALL]);
    }

    #[test]
    fn occupant_wander_is_deterministic_and_room_bounded() {
        let floor = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(240.0, 200.0));
        let room = test_room();
        let rr = normalized_rect(floor, room.x, room.y, room.w, room.h).shrink(2.0);
        let occ = test_occupant(IndoorActivity::Socializing);
        let a = occupant_center(floor, &room, &occ, 3.7, rr);
        let b = occupant_center(floor, &room, &occ, 3.7, rr);
        assert_eq!(a, b);
        for t in [0.0_f32, 1.3, 7.9, 42.0] {
            let c = occupant_center(floor, &room, &occ, t, rr);
            assert!(c.x.is_finite() && c.y.is_finite());
            assert!(c.x >= rr.left() - 0.01 && c.x <= rr.right() + 0.01);
            assert!(c.y >= rr.top() - 0.01 && c.y <= rr.bottom() + 0.01);
        }
    }

    #[test]
    fn sleeping_occupant_does_not_pace() {
        let floor = Rect::from_min_size(Pos2::ZERO, Vec2::new(200.0, 160.0));
        let room = test_room();
        let rr = normalized_rect(floor, room.x, room.y, room.w, room.h).shrink(2.0);
        let occ = test_occupant(IndoorActivity::Sleeping);
        let a = occupant_center(floor, &room, &occ, 0.0, rr);
        let b = occupant_center(floor, &room, &occ, 19.0, rr);
        assert_eq!(a, b);
    }

    #[test]
    fn generated_interiors_have_a_drawable_layout() {
        for kind in [
            BuildingKind::Hut,
            BuildingKind::House,
            BuildingKind::Estate,
            BuildingKind::Clinic,
            BuildingKind::Academy,
            BuildingKind::Workshop,
            BuildingKind::Lab,
            BuildingKind::Market,
            BuildingKind::Hearth,
            BuildingKind::Barn,
            BuildingKind::FarmPlot,
            BuildingKind::Launchpad,
        ] {
            let layout = BuildingInterior::generate(1, 1, kind);
            assert!(!layout.rooms.is_empty(), "{kind:?} has no rooms");
            assert!(
                !layout.furniture.is_empty(),
                "{kind:?} has no furniture"
            );
            for room in &layout.rooms {
                assert!(room.w > 0.0 && room.h > 0.0, "{kind:?} empty room");
                assert!(room.x + room.w <= 1.0001, "{kind:?} room x overflow");
                assert!(room.y + room.h <= 1.0001, "{kind:?} room y overflow");
            }
        }
    }

    #[test]
    fn player_colors_are_distinct_and_covert_is_violet() {
        let roles = [
            CitizenRole::Forager,
            CitizenRole::Builder,
            CitizenRole::Scholar,
            CitizenRole::Healer,
        ];
        let mut colors = Vec::new();
        for role in roles {
            let mut occ = test_occupant(IndoorActivity::Working);
            occ.role = role;
            let c = person_color(&occ);
            assert!(!colors.contains(&c), "{role:?} shares a color");
            colors.push(c);
        }
        let mut spy = test_occupant(IndoorActivity::Observing);
        spy.covert = true;
        assert_eq!(person_color(&spy), theme::VIOLET);
    }
}
