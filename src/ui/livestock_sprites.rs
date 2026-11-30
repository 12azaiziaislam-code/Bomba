//! Procedural pixel art for the five domestic livestock kinds.
//!
//! The world renderer draws one packed texture: five kinds x two ages x four
//! walk frames. Every sprite is authored in a 20 x 16 cell with a transparent
//! margin and a one-pixel warm-dark outline, so it stays readable from 12 to
//! 24 screen pixels. Generation is fully deterministic and uses no external
//! assets.
//!
//! Placement is derived from the real [`Agriculture`] herd rows. A herd's kind
//! comes from its breed catalogue row, its drawn head count comes from
//! `adults + young`, and its animals are arranged around the tribe's nearest
//! completed barns / farm plots. When a tribe has no such building yet the
//! herd's own stored position is used. The renderer never invents fauna and
//! never mutates the simulation.

use crate::sim::agriculture::{Breed, Herd, LivestockKind};
use crate::sim::civilization::BuildingKind;
use crate::ui::pixel_sprites::{PixelCanvas, SpriteFrame, SpriteSheet};
use eframe::egui::{self, ColorImage, TextureOptions};

/// Sprite cell width in source pixels.
pub const LIVESTOCK_CELL_W: usize = 20;
/// Sprite cell height in source pixels.
pub const LIVESTOCK_CELL_H: usize = 16;
/// Frames per kind and age: a four-beat walk cycle.
pub const LIVESTOCK_WALK_FRAMES: usize = 4;
/// Two age variants: adult and young.
pub const LIVESTOCK_AGES: usize = 2;
/// Packed sheet columns. Eight cells hold both ages of one kind per row.
pub const LIVESTOCK_COLS: usize = 8;
/// One row per livestock kind.
pub const LIVESTOCK_ROWS: usize = 5;
/// Total packed frames: 5 kinds x 2 ages x 4 frames.
pub const LIVESTOCK_FRAMES: usize = LIVESTOCK_COLS * LIVESTOCK_ROWS;

/// Warm ink used for the one-pixel silhouette ring. Pure black would swallow
/// small animals, especially young stock, at world zoom.
pub const LIVESTOCK_OUTLINE: [u8; 4] = [42, 32, 36, 255];

/// Stable order used by the sheet, tests and renderer.
pub const LIVESTOCK_KINDS: [LivestockKind; 5] = [
    LivestockKind::Cattle,
    LivestockKind::Sheep,
    LivestockKind::Goat,
    LivestockKind::Pig,
    LivestockKind::Chicken,
];

/// Adult or young sprite variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LivestockAge {
    Adult,
    Young,
}

impl LivestockAge {
    #[inline]
    pub fn index(self) -> usize {
        match self {
            LivestockAge::Adult => 0,
            LivestockAge::Young => 1,
        }
    }

    pub const ALL: [LivestockAge; 2] = [LivestockAge::Adult, LivestockAge::Young];
}

/// Index of a kind inside the packed sheet.
#[inline]
pub fn livestock_kind_index(kind: LivestockKind) -> usize {
    match kind {
        LivestockKind::Cattle => 0,
        LivestockKind::Sheep => 1,
        LivestockKind::Goat => 2,
        LivestockKind::Pig => 3,
        LivestockKind::Chicken => 4,
    }
}

/// Packed cell index for (kind, age, walk frame).
#[inline]
pub fn livestock_frame_index(kind: LivestockKind, age: LivestockAge, frame: usize) -> usize {
    livestock_kind_index(kind) * (LIVESTOCK_AGES * LIVESTOCK_WALK_FRAMES)
        + age.index() * LIVESTOCK_WALK_FRAMES
        + frame % LIVESTOCK_WALK_FRAMES
}

/// A completed barn or farm plot that can anchor a herd on screen.
#[derive(Clone, Copy, Debug)]
pub struct LivestockSite {
    pub tribe_id: u32,
    pub id: u32,
    pub kind: BuildingKind,
    pub x: f32,
    pub y: f32,
    pub footprint_tiles: f32,
}

/// One animal the renderer may draw. Counts, kind and tame/young split come
/// from the agriculture rows; positions are render-only and never written
/// back to the simulation.
#[derive(Clone, Copy, Debug)]
pub struct LivestockActor {
    pub kind: LivestockKind,
    pub young: bool,
    pub x: f32,
    pub y: f32,
    /// Deterministic animation offset in radians.
    pub phase: f32,
    pub facing_left: bool,
}

/// Per-herd drawing cap. Large herds are represented by a bounded sample so a
/// single row cannot carpet the screen.
pub const LIVESTOCK_PER_HERD_DRAWS: u32 = 10;
/// Absolute cap for the whole livestock pass.
pub const LIVESTOCK_MAX_DRAWS: usize = 48;
/// Below this zoom the settlement marker already carries the population read.
pub const LIVESTOCK_MIN_ZOOM: f32 = 4.0;

/// Number of livestock sprites allowed at a given zoom. This is the same
/// budget the renderer uses, exposed for tests.
#[inline]
pub fn livestock_draw_cap(zoom: f32) -> usize {
    if !zoom.is_finite() || zoom < LIVESTOCK_MIN_ZOOM {
        0
    } else if zoom < 8.0 {
        24
    } else {
        LIVESTOCK_MAX_DRAWS
    }
}

#[inline]
fn stable_hash(a: u32, b: u32) -> u32 {
    let mut x = ((a as u64) << 32) | b as u64;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^= x >> 33;
    (x as u32) ^ ((x >> 32) as u32)
}

#[inline]
fn hash_unit(a: u32, b: u32) -> f32 {
    stable_hash(a, b) as f32 / u32::MAX as f32
}

/// Plan the visible livestock draw list from real herd and building rows.
///
/// * `kind` and the adult/young split come from the herd's breed row.
/// * At most [`LIVESTOCK_PER_HERD_DRAWS`] animals per herd and
///   [`livestock_draw_cap`] overall are returned.
/// * Animals are placed around up to three real barns/farm plots belonging to
///   the herd's tribe, nearest first. With no such building the herd's stored
///   coordinates are the anchor.
/// * All jitter, facing and animation phases are deterministic from the herd
///   id and slot.
pub fn plan_livestock(
    herds: &[Herd],
    breeds: &[Breed],
    sites: &[LivestockSite],
    zoom: f32,
) -> Vec<LivestockActor> {
    let cap = livestock_draw_cap(zoom);
    if cap == 0 || herds.is_empty() {
        return Vec::new();
    }

    let mut ordered: Vec<&Herd> = herds.iter().collect();
    ordered.sort_by_key(|h| (h.id, h.tribe_id));

    let mut out: Vec<LivestockActor> = Vec::new();
    for herd in ordered {
        let Some(breed) = breeds.get(herd.breed_id as usize) else {
            continue;
        };
        let head = herd.head();
        if head == 0 || !herd.x.is_finite() || !herd.y.is_finite() {
            continue;
        }

        let draw = head.min(LIVESTOCK_PER_HERD_DRAWS);
        let young_draw = if herd.young == 0 {
            0
        } else {
            let rounded = (herd.young as u64 * draw as u64 + head as u64 / 2) / head as u64;
            let mut n = rounded.min(draw as u64) as u32;
            if draw > 1 && n == 0 {
                n = 1;
            }
            n
        };
        let adult_draw = draw - young_draw;

        // Nearest completed barn/farm anchors for this tribe. Three sites keep
        // one herd from smearing across an entire farm district while still
        // populating both the barn yard and nearby plots.
        let mut tribe_sites: Vec<&LivestockSite> = sites
            .iter()
            .filter(|s| {
                s.tribe_id == herd.tribe_id
                    && matches!(s.kind, BuildingKind::Barn | BuildingKind::FarmPlot)
            })
            .collect();
        tribe_sites.sort_by(|a, b| {
            let da = (a.x - herd.x) * (a.x - herd.x) + (a.y - herd.y) * (a.y - herd.y);
            let db = (b.x - herd.x) * (b.x - herd.x) + (b.y - herd.y) * (b.y - herd.y);
            da.total_cmp(&db).then_with(|| a.id.cmp(&b.id))
        });
        tribe_sites.truncate(3);

        let count = draw as usize;
        for slot in 0..count {
            let young = slot as u32 >= adult_draw;
            let site = if tribe_sites.is_empty() {
                None
            } else {
                Some(tribe_sites[slot % tribe_sites.len()])
            };
            let (anchor_x, anchor_y, spread) = match site {
                Some(s) => {
                    let footprint = s.footprint_tiles.max(1.0);
                    (s.x, s.y, footprint * 0.72 + 0.55)
                }
                None => (herd.x, herd.y, 1.55),
            };

            let slot_u = slot as u32;
            let phase = hash_unit(herd.id ^ 0x9e37_79b9, slot_u) * std::f32::consts::TAU;
            let angle = (slot as f32 / count as f32) * std::f32::consts::TAU
                + hash_unit(herd.id, slot_u ^ 0x51ed) * 0.75;
            let young_scale = if young { 0.72 } else { 1.0 };
            let radius = spread
                * (0.82 + 0.36 * hash_unit(herd.id ^ 0x85eb_ca6b, slot_u))
                * young_scale;
            let jitter = (hash_unit(herd.id ^ 0xc2b2_ae35, slot_u) - 0.5) * 0.55;
            let x = anchor_x + angle.cos() * (radius + jitter);
            let y = anchor_y + angle.sin() * (radius * 0.66 + jitter * 0.4);

            out.push(LivestockActor {
                kind: breed.kind,
                young,
                x,
                y,
                phase,
                facing_left: angle.cos() < 0.0,
            });
        }
    }

    if out.len() > cap {
        // Evenly resample so later herds and all five kinds still get a share
        // instead of the first few rows filling the entire budget.
        let stride = out.len() as f32 / cap as f32;
        let mut sampled = Vec::with_capacity(cap);
        for k in 0..cap {
            let idx = ((k as f32 * stride).floor() as usize).min(out.len() - 1);
            sampled.push(out[idx]);
        }
        out = sampled;
    }
    out
}

/// Packed atlas of every livestock kind, age and walk frame.
pub struct LivestockAtlas {
    pub sheet: SpriteSheet,
}

impl LivestockAtlas {
    /// Build the texture once. Call this from `SpriteAtlas::build`, never per
    /// frame.
    pub fn build(ctx: &egui::Context) -> Self {
        let sheet_data = build_sheet_data();
        let texture = ctx.load_texture(
            "packed_livestock",
            ColorImage::from_rgba_unmultiplied(
                [sheet_data.width, sheet_data.height],
                &sheet_data.data,
            ),
            TextureOptions::NEAREST,
        );
        Self {
            sheet: SpriteSheet::new(
                texture,
                LIVESTOCK_CELL_W,
                LIVESTOCK_CELL_H,
                LIVESTOCK_COLS,
                LIVESTOCK_ROWS,
            ),
        }
    }

    #[inline]
    pub fn frame(&self, kind: LivestockKind, age: LivestockAge, frame: usize) -> SpriteFrame<'_> {
        self.sheet
            .frame(livestock_frame_index(kind, age, frame))
    }
}

pub(crate) struct LivestockSheetData {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

pub(crate) fn build_sheet_data() -> LivestockSheetData {
    let width = LIVESTOCK_COLS * LIVESTOCK_CELL_W;
    let height = LIVESTOCK_ROWS * LIVESTOCK_CELL_H;
    let mut data = vec![0_u8; width * height * 4];
    for kind in LIVESTOCK_KINDS {
        for age in LivestockAge::ALL {
            for frame in 0..LIVESTOCK_WALK_FRAMES {
                let canvas = make_livestock_sprite(kind, age, frame);
                blit_livestock_cell(
                    &mut data,
                    width,
                    height,
                    livestock_frame_index(kind, age, frame),
                    &canvas,
                );
            }
        }
    }
    LivestockSheetData {
        width,
        height,
        data,
    }
}

fn blit_livestock_cell(
    dst: &mut [u8],
    sheet_w: usize,
    sheet_h: usize,
    index: usize,
    src: &PixelCanvas,
) {
    let cols = sheet_w / LIVESTOCK_CELL_W;
    let rows = sheet_h / LIVESTOCK_CELL_H;
    if index >= cols * rows || src.w > LIVESTOCK_CELL_W || src.h > LIVESTOCK_CELL_H {
        return;
    }
    let ox = (index % cols) * LIVESTOCK_CELL_W
        + (LIVESTOCK_CELL_W.saturating_sub(src.w)) / 2;
    let oy = (index / cols) * LIVESTOCK_CELL_H
        + (LIVESTOCK_CELL_H.saturating_sub(src.h)) / 2;
    for y in 0..src.h {
        for x in 0..src.w {
            let si = (y * src.w + x) * 4;
            if src.data[si + 3] == 0 {
                continue;
            }
            let dx = ox + x;
            let dy = oy + y;
            if dx >= sheet_w || dy >= sheet_h {
                continue;
            }
            let di = (dy * sheet_w + dx) * 4;
            dst[di..di + 4].copy_from_slice(&src.data[si..si + 4]);
        }
    }
}

#[derive(Clone, Copy)]
struct Gait {
    bob: i32,
    fore: i32,
    hind: i32,
    tail: i32,
}

fn gait(frame: usize) -> Gait {
    let f = frame & (LIVESTOCK_WALK_FRAMES - 1);
    Gait {
        bob: [0, -1, 0, -1][f],
        fore: [0, 1, 0, -1][f],
        hind: [0, -1, 0, 1][f],
        tail: [0, 1, 0, -1][f],
    }
}

#[inline]
fn rgba(r: u8, g: u8, b: u8) -> [u8; 4] {
    [r, g, b, 255]
}

#[inline]
fn shade(c: [u8; 4], f: f32) -> [u8; 4] {
    [
        (c[0] as f32 * f).clamp(0.0, 255.0) as u8,
        (c[1] as f32 * f).clamp(0.0, 255.0) as u8,
        (c[2] as f32 * f).clamp(0.0, 255.0) as u8,
        c[3],
    ]
}

fn round_body(
    c: &mut PixelCanvas,
    x0: i32,
    x1: i32,
    y0: i32,
    y1: i32,
    body: [u8; 4],
) {
    if x1 - x0 < 2 || y1 - y0 < 2 {
        c.fill_rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1, body);
        return;
    }
    c.hline(x0 + 1, x1 - 1, y0, body);
    c.fill_rect(x0, y0 + 1, x1 - x0 + 1, y1 - y0 - 1, body);
    c.hline(x0 + 1, x1 - 1, y1, body);
}

fn leg(
    c: &mut PixelCanvas,
    x: i32,
    top: i32,
    leg: [u8; 4],
    hoof: [u8; 4],
) {
    if top < 13 {
        c.fill_rect(x, top.min(12), 1, 13 - top.min(12), leg);
    }
    c.set(x, 13, hoof);
}

fn draw_cattle(c: &mut PixelCanvas, young: bool, frame: usize) {
    let g = gait(frame);
    let bob = g.bob;
    let body = rgba(148, 88, 58);
    let hi = rgba(194, 126, 86);
    let rim = rgba(226, 164, 118);
    let dk = rgba(104, 58, 40);
    let belly = rgba(190, 128, 92);
    let muzzle = rgba(220, 168, 134);
    let horn = rgba(242, 230, 198);
    let hoof = rgba(54, 40, 34);
    let eye = rgba(30, 24, 20);

    if young {
        let (x0, x1, y0, y1) = (5, 10, 8 + bob, 11 + bob);
        let hind = 6 + g.hind;
        let fore = 9 + g.fore;
        c.set(4, y0 + 1, body);
        c.set(4, y0 + 2, body);
        c.set(3, y0 + 2, dk);
        leg(c, hind, y1 + 1, shade(dk, 0.9), hoof);
        leg(c, fore, y1 + 1, dk, hoof);
        round_body(c, x0, x1, y0, y1, body);
        c.hline(x0 + 1, x1 - 1, y0, rim);
        c.hline(x0 + 1, x1 - 1, y1, belly);
        c.hline(6, 7, y0 + 2, shade(body, 0.82));
        c.set(8, y0 + 2, shade(body, 0.82));

        let hy = 7 + bob;
        c.fill_rect(9, hy, 2, y1 - hy, body);
        c.fill_rect(11, hy, 4, 4, body);
        c.hline(12, 14, hy, hi);
        c.hline(14, 15, hy + 2, muzzle);
        c.set(15, hy + 2, shade(muzzle, 0.86));
        c.set(13, hy + 1, eye);
        c.set(10, hy, dk);
        c.set(12, hy - 1, shade(horn, 0.92));
        c.set(13, hy - 2, horn);
        c.set(14, hy - 1, horn);
    } else {
        let (x0, x1, y0, y1) = (3, 11, 6 + bob, 10 + bob);
        let hind = 4 + g.hind;
        let fore = 9 + g.fore;
        c.set(2, y0 + 1, body);
        c.set(2, y0 + 2, body);
        c.set(2, y0 + 3, dk);
        c.set(3 + g.tail, y0 + 4, dk);
        leg(c, hind, y1 + 1, shade(dk, 0.9), hoof);
        leg(c, hind + 2, y1 + 1, shade(dk, 0.78), hoof);
        leg(c, fore, y1 + 1, dk, hoof);
        leg(c, fore + 2, y1 + 1, shade(dk, 0.78), hoof);
        round_body(c, x0, x1, y0, y1, body);
        c.hline(x0 + 1, x1 - 1, y0, rim);
        c.hline(x0 + 1, x1 - 1, y0 + 1, hi);
        c.hline(x0 + 1, x1 - 1, y1, belly);
        c.hline(5, 6, y0 + 2, shade(body, 0.78));
        c.hline(8, 9, y0 + 3, shade(body, 0.78));
        c.set(6, y0 + 3, shade(body, 0.78));

        let hy = 5 + bob;
        c.fill_rect(10, hy, 3, 5, body);
        c.fill_rect(12, hy, 4, 4, body);
        c.hline(12, 15, hy, rim);
        c.hline(13, 15, hy + 1, hi);
        c.hline(14, 16, hy + 3, muzzle);
        c.set(16, hy + 2, shade(muzzle, 0.9));
        c.set(15, hy + 3, eye);
        c.set(14, hy + 2, eye);
        c.set(12, hy, dk);
        c.set(16, hy, dk);
        c.set(13, hy - 1, horn);
        c.set(12, hy - 2, shade(horn, 0.96));
        c.set(15, hy - 1, horn);
        c.set(16, hy - 2, horn);
        c.set(11, y1 - 1, shade(body, 0.8));
        c.set(12, y1 - 1, shade(body, 0.8));
    }
}

fn draw_sheep(c: &mut PixelCanvas, young: bool, frame: usize) {
    let g = gait(frame);
    let bob = g.bob;
    let wool = rgba(232, 224, 204);
    let hi = rgba(252, 248, 234);
    let dk = rgba(190, 178, 154);
    let face = rgba(92, 78, 70);
    let face_hi = rgba(128, 110, 98);
    let leg_col = rgba(78, 66, 58);
    let hoof = rgba(46, 40, 36);
    let eye = rgba(26, 22, 20);

    let (x0, x1, y0, y1, hx, hy, head_w, head_h) = if young {
        (5, 10, 9 + bob, 11 + bob, 10, 8 + bob, 4, 3)
    } else {
        (3, 11, 6 + bob, 11 + bob, 11, 5 + bob, 4, 5)
    };

    let hind = x0 + 2 + g.hind;
    let fore = x1 - 2 + g.fore;
    leg(c, hind, y1 + 1, leg_col, hoof);
    leg(c, fore, y1 + 1, shade(leg_col, 0.86), hoof);
    if !young {
        leg(c, hind + 2, y1 + 1, shade(leg_col, 0.78), hoof);
    }

    // Curly tail behind the fleece. Sway only to the right so the outline
    // keeps a transparent pixel on the left edge at every gait frame.
    c.set(x0 - 1, y0 + 2, dk);
    c.set(x0 - 1 + g.tail.max(0), y0 + 3, wool);
    c.set(x0, y0 + 3, dk);

    // Fleece: a rounded cloud with scalloped shoulders.
    c.hline(x0 + 2, x1 - 2, y0, wool);
    c.hline(x0 + 1, x1 - 1, y0 + 1, wool);
    c.fill_rect(x0, y0 + 2, x1 - x0 + 1, y1 - y0 - 2, wool);
    c.hline(x0 + 1, x1 - 1, y1, wool);
    for x in [x0 + 2, x0 + 5, x1 - 2] {
        c.set(x, y0 - 1, wool);
        c.set(x, y0, hi);
    }
    c.hline(x0 + 1, x1 - 1, y0, hi);
    c.set(x0 + 2, y0 + 2, hi);
    c.set(x0 + 4, y0 + 3, hi);
    c.set(x0 + 1, y0 + 4, dk);
    c.set(x0 + 5, y0 + 4, dk);
    c.set(x1 - 2, y0 + 2, dk);
    c.set(x1 - 4, y1 - 1, dk);

    // Dark face and woolly forelock.
    c.fill_rect(hx, hy, head_w, head_h, face);
    c.hline(hx, hx + 2, hy - 1, wool);
    c.hline(hx + 1, hx + head_w - 1, hy, face_hi);
    c.set(hx + head_w - 1, hy + 1, face_hi);
    c.set(hx + 2, hy + 2, eye);
    c.set(hx + head_w, hy + 1, dk);
    c.set(hx + head_w - 1, hy + head_h - 1, shade(face, 0.72));
}

fn draw_goat(c: &mut PixelCanvas, young: bool, frame: usize) {
    let g = gait(frame);
    let bob = g.bob;
    let body = rgba(198, 174, 142);
    let hi = rgba(232, 210, 178);
    let rim = rgba(246, 228, 198);
    let dk = rgba(142, 118, 94);
    let belly = rgba(226, 208, 182);
    let horn = rgba(122, 106, 88);
    let hoof = rgba(52, 44, 38);
    let eye = rgba(30, 26, 22);

    if young {
        let (x0, x1, y0, y1) = (5, 10, 9 + bob, 11 + bob);
        let hind = 6 + g.hind;
        let fore = 9 + g.fore;
        leg(c, hind, y1 + 1, dk, hoof);
        leg(c, fore, y1 + 1, shade(dk, 0.86), hoof);
        c.set(4, y0 - 1, body);
        c.set(4, y0 - 2, dk);
        round_body(c, x0, x1, y0, y1, body);
        c.hline(x0 + 1, x1 - 1, y0, rim);
        c.hline(x0 + 1, x1 - 1, y1, belly);

        let hy = 7 + bob;
        c.fill_rect(9, hy, 2, 4, body);
        c.fill_rect(10, hy, 4, 3, body);
        c.hline(11, 13, hy, rim);
        c.hline(13, 14, hy + 2, belly);
        c.set(12, hy + 1, eye);
        c.set(11, hy - 1, horn);
        c.set(10, hy - 2, horn);
        c.set(13, hy - 1, shade(horn, 0.84));
        c.set(12, hy + 3, belly);
        c.set(12, hy + 4, shade(belly, 0.92));
    } else {
        let (x0, x1, y0, y1) = (4, 11, 7 + bob, 10 + bob);
        let hind = 5 + g.hind;
        let fore = 10 + g.fore;
        leg(c, hind, y1 + 1, dk, hoof);
        leg(c, hind + 2, y1 + 1, shade(dk, 0.78), hoof);
        leg(c, fore, y1 + 1, shade(dk, 0.9), hoof);
        c.set(3, y0 - 1, body);
        c.set(3, y0 - 2, dk);
        c.set(3 + g.tail, y0 - 3, dk);
        round_body(c, x0, x1, y0, y1, body);
        c.hline(x0 + 1, x1 - 1, y0, rim);
        c.hline(x0 + 1, x1 - 1, y0 + 1, hi);
        c.hline(x0 + 1, x1 - 1, y1, belly);
        c.set(6, y0 + 2, shade(body, 0.84));
        c.set(8, y0 + 1, shade(body, 0.84));

        let hy = 5 + bob;
        c.fill_rect(10, hy + 1, 3, 4, body);
        c.fill_rect(12, hy, 4, 3, body);
        c.hline(12, 15, hy, rim);
        c.hline(13, 15, hy + 1, hi);
        c.set(14, hy + 1, eye);
        c.set(16, hy + 2, belly);
        c.set(15, hy + 2, shade(belly, 0.86));
        c.set(12, hy, dk);
        c.set(13, hy - 1, horn);
        c.set(12, hy - 2, horn);
        c.set(11, hy - 2, horn);
        c.set(15, hy - 1, shade(horn, 0.85));
        c.set(16, hy - 1, horn);
        // Beard.
        c.set(14, hy + 3, belly);
        c.set(14, hy + 4, shade(belly, 0.92));
        c.set(13, hy + 4, belly);
    }
}

fn draw_pig(c: &mut PixelCanvas, young: bool, frame: usize) {
    let g = gait(frame);
    let bob = g.bob;
    let body = rgba(224, 148, 140);
    let hi = rgba(246, 184, 174);
    let rim = rgba(252, 208, 198);
    let dk = rgba(174, 100, 96);
    let snout = rgba(240, 174, 166);
    let hoof = rgba(82, 56, 50);
    let eye = rgba(32, 24, 22);

    if young {
        let (x0, x1, y0, y1) = (5, 10, 9 + bob, 11 + bob);
        let hind = 6 + g.hind;
        let fore = 9 + g.fore;
        leg(c, hind, y1 + 1, dk, hoof);
        leg(c, fore, y1 + 1, shade(dk, 0.84), hoof);
        c.set(4, y0 + 1, dk);
        c.set(4, y0 + 2, body);
        c.set(3, y0 + 1, body);
        round_body(c, x0, x1, y0, y1, body);
        c.hline(x0 + 1, x1 - 1, y0, rim);
        c.hline(x0 + 1, x1 - 1, y1, shade(body, 0.86));

        let hy = 8 + bob;
        c.fill_rect(10, hy, 4, 3, body);
        c.hline(11, 13, hy, hi);
        c.set(14, hy + 1, snout);
        c.set(14, hy + 2, shade(snout, 0.9));
        c.set(12, hy + 1, eye);
        c.set(10, hy - 1, dk);
        c.set(11, hy - 1, dk);
    } else {
        let (x0, x1, y0, y1) = (3, 12, 7 + bob, 11 + bob);
        let hind = 5 + g.hind;
        let fore = 10 + g.fore;
        leg(c, hind, y1 + 1, dk, hoof);
        leg(c, hind + 2, y1 + 1, shade(dk, 0.76), hoof);
        leg(c, fore, y1 + 1, shade(dk, 0.9), hoof);
        // Curly tail.
        c.set(2, y0 + 1, dk);
        c.set(2, y0 + 2, body);
        c.set(2, y0 + 3, body);
        c.set(3, y0 + 4, dk);
        round_body(c, x0, x1, y0, y1, body);
        c.hline(x0 + 1, x1 - 1, y0, rim);
        c.hline(x0 + 1, x1 - 1, y0 + 1, hi);
        c.hline(x0 + 1, x1 - 1, y1, shade(body, 0.86));
        c.hline(5, 6, y0 + 2, shade(body, 0.78));
        c.set(8, y0 + 3, shade(body, 0.78));

        let hy = 7 + bob;
        c.fill_rect(11, hy, 5, 4, body);
        c.hline(11, 15, hy, rim);
        c.hline(12, 15, hy + 1, hi);
        c.hline(15, 17, hy + 2, snout);
        c.set(16, hy + 2, shade(snout, 0.82));
        c.set(17, hy + 2, shade(snout, 0.9));
        c.hline(16, 17, hy + 3, shade(snout, 0.92));
        c.set(14, hy + 1, eye);
        c.set(12, hy - 1, dk);
        c.set(13, hy - 1, dk);
        c.set(12, hy + 1, dk);
        c.set(13, hy + 1, dk);
    }
}

fn draw_chicken(c: &mut PixelCanvas, young: bool, frame: usize) {
    let g = gait(frame);
    let bob = g.bob;
    let body = rgba(210, 170, 112);
    let hi = rgba(246, 216, 160);
    let rim = rgba(252, 232, 184);
    let dk = rgba(162, 118, 72);
    let wing = rgba(188, 142, 86);
    let comb = rgba(202, 62, 52);
    let beak = rgba(238, 184, 72);
    let leg_col = rgba(214, 166, 62);
    let eye = rgba(40, 30, 26);

    if young {
        let (x0, x1, y0, y1) = (7, 11, 9 + bob, 11 + bob);
        let back = 9 + g.hind;
        let front = 10 + g.fore;
        leg(c, back, y1 + 1, leg_col, shade(leg_col, 0.72));
        leg(c, front, y1 + 1, shade(leg_col, 0.86), shade(leg_col, 0.7));
        // Tail fan.
        c.set(5, y0, dk);
        c.set(6, y0 - 1, dk);
        c.set(6, y0, wing);
        c.set(5, y0 + 1, dk);
        round_body(c, x0, x1, y0, y1, body);
        c.hline(x0 + 1, x1 - 1, y0, rim);
        c.hline(x0 + 1, x1 - 1, y1, shade(body, 0.88));
        c.set(9, y0 + 1, wing);
        c.set(10, y0 + 1, shade(wing, 0.86));

        let hy = 8 + bob;
        c.fill_rect(11, hy, 3, 3, body);
        c.hline(11, 12, hy, hi);
        c.set(12, hy - 1, comb);
        c.set(11, hy - 2, comb);
        c.set(14, hy + 1, beak);
        c.set(12, hy + 1, eye);
        c.set(12, hy + 3, comb);
    } else {
        let (x0, x1, y0, y1) = (5, 11, 8 + bob, 11 + bob);
        let back = 8 + g.hind;
        let front = 10 + g.fore;
        leg(c, back, y1 + 1, leg_col, shade(leg_col, 0.72));
        leg(c, front, y1 + 1, shade(leg_col, 0.86), shade(leg_col, 0.7));
        // Three swept tail feathers, with the cycle swaying the fan.
        c.hline(2, 4, y0 - 2, dk);
        c.hline(2, 4, y0 - 1, wing);
        c.hline(3, 5, y0, dk);
        c.set(2 + g.tail.max(0), y0 - 3, rim);
        c.set(3 + g.tail.max(0), y0 - 3, dk);
        c.set(5, y0 - 3, wing);
        round_body(c, x0, x1, y0, y1, body);
        c.hline(x0 + 1, x1 - 1, y0, rim);
        c.hline(x0 + 1, x1 - 1, y0 + 1, hi);
        c.hline(x0 + 1, x1 - 1, y1, shade(body, 0.88));
        // Folded wing.
        c.fill_rect(7, y0 + 1, 4, 2, wing);
        c.hline(8, 10, y0 + 2, shade(wing, 0.82));
        c.set(10, y0 + 1, hi);

        let hy = 5 + bob;
        c.fill_rect(10, hy + 2, 2, 3, body);
        c.fill_rect(11, hy, 4, 4, body);
        c.hline(11, 14, hy, rim);
        c.hline(12, 14, hy + 1, hi);
        c.set(13, hy + 1, eye);
        c.set(12, hy - 1, comb);
        c.set(13, hy - 2, comb);
        c.set(14, hy - 1, comb);
        c.set(15, hy + 1, beak);
        c.set(15, hy + 2, shade(beak, 0.86));
        c.set(13, hy + 3, comb);
        c.set(12, hy + 3, shade(comb, 0.86));
    }
}

fn paint_livestock_accent(c: &mut PixelCanvas, kind: LivestockKind, frame: usize) {
    let f = frame & 3;
    match kind {
        LivestockKind::Cattle => {
            let x = (6 + (f % 3)) as i32;
            c.set(x, 8, rgba(226, 164, 118));
            c.set(x + 1, 9, rgba(104, 58, 40));
        }
        LivestockKind::Sheep => {
            let x = (7 + (f % 2)) as i32;
            c.set(x, 7, rgba(255, 252, 246));
            c.set(x, 8, rgba(220, 214, 200));
            c.set(x + 1, 8, rgba(255, 252, 246));
        }
        LivestockKind::Goat => {
            c.set((5 + (f % 2)) as i32, 8, rgba(236, 228, 210));
            c.set(11, (6 + (f % 2)) as i32, rgba(92, 64, 46));
        }
        LivestockKind::Pig => {
            c.set((8 + (f % 2)) as i32, 9, rgba(236, 168, 160));
            c.set(7, (8 + (f % 2)) as i32, rgba(186, 102, 98));
        }
        LivestockKind::Chicken => {
            if f % 2 == 1 {
                c.set(6, 7, rgba(252, 232, 184));
                c.set(7, 6, rgba(188, 142, 86));
                c.set(8, 6, rgba(162, 118, 72));
            } else {
                c.set(7, 9, rgba(188, 142, 86));
                c.set(8, 9, rgba(252, 232, 184));
                c.set(9, 8, rgba(162, 118, 72));
            }
        }
    }
}

fn make_livestock_sprite(
    kind: LivestockKind,
    age: LivestockAge,
    frame: usize,
) -> PixelCanvas {
    let mut c = PixelCanvas::new(LIVESTOCK_CELL_W, LIVESTOCK_CELL_H);
    let young = age == LivestockAge::Young;
    match kind {
        LivestockKind::Cattle => draw_cattle(&mut c, young, frame),
        LivestockKind::Sheep => draw_sheep(&mut c, young, frame),
        LivestockKind::Goat => draw_goat(&mut c, young, frame),
        LivestockKind::Pig => draw_pig(&mut c, young, frame),
        LivestockKind::Chicken => draw_chicken(&mut c, young, frame),
    }
    paint_livestock_accent(&mut c, kind, frame);
    c.apply_outline(LIVESTOCK_OUTLINE);
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::agriculture::Agriculture;

    fn test_agriculture() -> Agriculture {
        Agriculture::new(0x1A75_0C4)
    }

    fn add_herd(
        agri: &mut Agriculture,
        kind: LivestockKind,
        adults: u32,
        young: u32,
        x: f32,
        y: f32,
    ) {
        let id = agri
            .add_herd(1, kind, adults, x, y)
            .expect("default breed exists for every kind");
        if let Some(herd) = agri.herds.iter_mut().find(|h| h.id == id) {
            herd.young = young;
        }
    }

    fn sites_for(kind: BuildingKind, x: f32, y: f32) -> Vec<LivestockSite> {
        vec![LivestockSite {
            tribe_id: 1,
            id: 7,
            kind,
            x,
            y,
            footprint_tiles: 3.0,
        }]
    }

    #[test]
    fn livestock_atlas_dimensions_and_frame_count_are_exact() {
        assert_eq!(LIVESTOCK_CELL_W, 20);
        assert_eq!(LIVESTOCK_CELL_H, 16);
        assert_eq!(LIVESTOCK_FRAMES, 40);
        assert_eq!(LIVESTOCK_FRAMES, 5 * 4 * 2);

        let sheet = build_sheet_data();
        assert_eq!(sheet.width, 160);
        assert_eq!(sheet.height, 80);
        assert_eq!(sheet.data.len(), sheet.width * sheet.height * 4);

        assert_eq!(
            livestock_frame_index(LivestockKind::Cattle, LivestockAge::Adult, 0),
            0
        );
        assert_eq!(
            livestock_frame_index(LivestockKind::Chicken, LivestockAge::Young, 3),
            39
        );
    }

    #[test]
    fn livestock_every_kind_frame_and_age_has_alpha_and_one_px_outline() {
        let outline = LIVESTOCK_OUTLINE;
        for kind in LIVESTOCK_KINDS {
            for age in LivestockAge::ALL {
                for frame in 0..LIVESTOCK_WALK_FRAMES {
                    let sprite = make_livestock_sprite(kind, age, frame);
                    let (x0, y0, x1, y1) = sprite.content_bounds().unwrap_or_else(|| {
                        panic!("empty livestock sprite: {kind:?} {age:?} frame {frame}")
                    });
                    assert!(
                        x0 >= 1 && y0 >= 1,
                        "{kind:?} {age:?} frame {frame} lost its transparent ring: ({x0},{y0})"
                    );
                    assert!(
                        x1 <= LIVESTOCK_CELL_W - 2 && y1 <= LIVESTOCK_CELL_H - 2,
                        "{kind:?} {age:?} frame {frame} outline clipped: ({x1},{y1})"
                    );

                    let mut outline_pixels = 0usize;
                    let mut opaque_pixels = 0usize;
                    for p in sprite.data.chunks_exact(4) {
                        assert!(
                            p[3] == 0 || p[3] == 255,
                            "livestock sprite uses partial alpha"
                        );
                        if p[3] == 0 {
                            continue;
                        }
                        opaque_pixels += 1;
                        if p[0] == outline[0] && p[1] == outline[1] && p[2] == outline[2] {
                            outline_pixels += 1;
                        }
                    }
                    assert!(opaque_pixels > 40, "sprite silhouette too small");
                    assert!(outline_pixels >= 8, "sprite is missing its dark outline");
                }
            }
        }
    }

    #[test]
    fn livestock_atlas_generation_is_deterministic() {
        let a = build_sheet_data();
        let b = build_sheet_data();
        assert_eq!(a.width, b.width);
        assert_eq!(a.height, b.height);
        assert_eq!(a.data, b.data);
    }

    #[test]
    fn livestock_placement_respects_cap_and_uses_all_five_kinds() {
        let mut agri = test_agriculture();
        for (i, kind) in LIVESTOCK_KINDS.iter().enumerate() {
            add_herd(
                &mut agri,
                *kind,
                40 + i as u32,
                6,
                20.0 + i as f32,
                18.0,
            );
        }
        let actors = plan_livestock(&agri.herds, &agri.breeds, &[], 20.0);
        assert_eq!(actors.len(), LIVESTOCK_MAX_DRAWS);
        for kind in LIVESTOCK_KINDS {
            assert!(
                actors.iter().any(|a| a.kind == kind),
                "kind {kind:?} disappeared under the cap"
            );
        }
        assert!(actors.iter().any(|a| a.young));
        assert!(actors.iter().any(|a| !a.young));
    }

    #[test]
    fn livestock_placement_anchors_on_real_barn_and_farm_rows() {
        let mut agri = test_agriculture();
        add_herd(&mut agri, LivestockKind::Cattle, 4, 2, 10.0, 10.0);
        let sites = sites_for(BuildingKind::Barn, 40.0, 30.0);
        let actors = plan_livestock(&agri.herds, &agri.breeds, &sites, 12.0);
        assert_eq!(actors.len(), 6);
        for a in &actors {
            let dx = a.x - 40.0;
            let dy = a.y - 30.0;
            assert!(dx * dx + dy * dy < 36.0, "actor left the barn yard");
        }

        let farm_sites = vec![LivestockSite {
            tribe_id: 1,
            id: 9,
            kind: BuildingKind::FarmPlot,
            x: 42.0,
            y: 32.0,
            footprint_tiles: 2.0,
        }];
        let farm_actors = plan_livestock(&agri.herds, &agri.breeds, &farm_sites, 12.0);
        assert_eq!(farm_actors.len(), 6);
        assert!(farm_actors
            .iter()
            .all(|a| (a.x - 42.0).abs() < 5.0 && (a.y - 32.0).abs() < 5.0));
    }

    #[test]
    fn livestock_empty_agriculture_is_empty_and_safe() {
        let actors = plan_livestock(&[], &[], &[], 20.0);
        assert!(actors.is_empty());

        let agri = test_agriculture();
        let actors = plan_livestock(&agri.herds, &agri.breeds, &[], 20.0);
        assert!(actors.is_empty());

        // Below the sprite threshold no plan is produced at all.
        let mut busy = test_agriculture();
        add_herd(&mut busy, LivestockKind::Goat, 5, 1, 12.0, 12.0);
        assert!(plan_livestock(&busy.herds, &busy.breeds, &[], 3.9).is_empty());
    }

    #[test]
    fn livestock_unknown_breed_is_skipped_without_panic() {
        let mut agri = test_agriculture();
        add_herd(&mut agri, LivestockKind::Sheep, 3, 0, 12.0, 12.0);
        let mut herds = agri.herds.clone();
        herds[0].breed_id = u16::MAX;
        let actors = plan_livestock(&herds, &agri.breeds, &[], 20.0);
        assert!(actors.is_empty());
    }
}
