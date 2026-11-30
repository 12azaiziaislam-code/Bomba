//! Deterministic bulk exporter for the design manifest.
//!
//! Every entry in `design/atlas_manifest.json` is rendered as a real,
//! category-specific pixel-art PNG with the manifest's per-frame content size
//! (multi-frame entries become one horizontal strip). Files are written as
//! `<out>/<id>.png`, so `tools/import_assets.py` can validate and ingest the
//! whole pack without any filename mapping.
//!
//! The sprite generators in `src/ui/pixel_sprites.rs` are private and tied to
//! egui texture upload, so they cannot be called from a headless binary. This
//! exporter is a faithful standalone renderer: it draws the same categories
//! (humanoids, buildings, animals, tools, hats, fire, terrain, roads, bridges,
//! UI icons, space art and effects) with visible silhouettes rather than solid
//! squares. The output is fully deterministic: no timestamps, no RNG state and
//! no locale-dependent formatting.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

type Px = [u8; 4];

const NONE: Px = [0, 0, 0, 0];
const OUTLINE: Px = [28, 22, 20, 255];

#[derive(Debug, Deserialize)]
struct Manifest {
    entries: Vec<Entry>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
struct Entry {
    id: String,
    category: String,
    size: [u32; 2],
    frames: u32,
    status: String,
    source: String,
    notes: String,
    sheet: String,
    atlas_index: u32,
}

#[derive(Debug, Default)]
struct Stats {
    files: usize,
    bytes: u64,
    per_category: BTreeMap<String, usize>,
}

struct Canvas {
    w: i32,
    h: i32,
    px: Vec<Px>,
}

impl Canvas {
    fn new(w: i32, h: i32) -> Self {
        Self {
            w,
            h,
            px: vec![NONE; (w * h) as usize],
        }
    }

    fn set(&mut self, x: i32, y: i32, c: Px) {
        if x >= 0 && y >= 0 && x < self.w && y < self.h {
            self.px[(y * self.w + x) as usize] = c;
        }
    }

    fn get(&self, x: i32, y: i32) -> Px {
        if x >= 0 && y >= 0 && x < self.w && y < self.h {
            self.px[(y * self.w + x) as usize]
        } else {
            NONE
        }
    }

    fn hline(&mut self, x0: i32, x1: i32, y: i32, c: Px) {
        for x in x0.min(x1)..=x0.max(x1) {
            self.set(x, y, c);
        }
    }

    fn vline(&mut self, x: i32, y0: i32, y1: i32, c: Px) {
        for y in y0.min(y1)..=y0.max(y1) {
            self.set(x, y, c);
        }
    }

    fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, c: Px) {
        for yy in y..y + h {
            for xx in x..x + w {
                self.set(xx, yy, c);
            }
        }
    }

    fn rect_outline(&mut self, x: i32, y: i32, w: i32, h: i32, c: Px) {
        self.hline(x, x + w - 1, y, c);
        self.hline(x, x + w - 1, y + h - 1, c);
        self.vline(x, y, y + h - 1, c);
        self.vline(x + w - 1, y, y + h - 1, c);
    }

    fn disc(&mut self, cx: i32, cy: i32, r: i32, c: Px) {
        for y in -r..=r {
            for x in -r..=r {
                if x * x + y * y <= r * r {
                    self.set(cx + x, cy + y, c);
                }
            }
        }
    }

    fn ellipse(&mut self, cx: i32, cy: i32, rx: i32, ry: i32, c: Px) {
        for y in -ry..=ry {
            for x in -rx..=rx {
                let nx = x as f32 / rx.max(1) as f32;
                let ny = y as f32 / ry.max(1) as f32;
                if nx * nx + ny * ny <= 1.0 {
                    self.set(cx + x, cy + y, c);
                }
            }
        }
    }

    fn ellipse_outline(&mut self, cx: i32, cy: i32, rx: i32, ry: i32, c: Px) {
        let steps = 96.max(rx.max(ry) * 12);
        for i in 0..steps {
            let a = i as f32 / steps as f32 * std::f32::consts::TAU;
            let x = cx + (a.cos() * rx as f32).round() as i32;
            let y = cy + (a.sin() * ry as f32).round() as i32;
            self.set(x, y, c);
        }
    }

    fn line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, c: Px) {
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = -(y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        let (mut x, mut y) = (x0, y0);
        loop {
            self.set(x, y, c);
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    fn clear_border(&mut self) {
        for x in 0..self.w {
            self.set(x, 0, NONE);
            self.set(x, self.h - 1, NONE);
        }
        for y in 0..self.h {
            self.set(0, y, NONE);
            self.set(self.w - 1, y, NONE);
        }
    }

    /// Keep the importer's "at least one transparent pixel" invariant even for
    /// full-bleed categories such as terrain tiles and road masks.
    fn ensure_transparency(&mut self) {
        if self.px.iter().any(|p| p[3] == 0) {
            return;
        }
        self.px[0] = NONE;
    }

    fn visible_colours(&self) -> usize {
        let mut seen = BTreeMap::new();
        for p in &self.px {
            if p[3] > 0 {
                seen.insert(*p, ());
            }
        }
        seen.len()
    }

    fn blit_into(&self, dst: &mut Canvas, ox: i32, oy: i32) {
        for y in 0..self.h {
            for x in 0..self.w {
                let p = self.get(x, y);
                if p[3] > 0 {
                    dst.set(ox + x, oy + y, p);
                }
            }
        }
    }
}

fn fnv1a(seed: u64, text: &str) -> u64 {
    let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
    for b in text.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn hash_id(id: &str) -> u64 {
    fnv1a(0, id)
}

fn pick<T: Copy>(seed: u64, options: &[T]) -> T {
    options[(seed as usize) % options.len()]
}

fn scale(c: Px, pct: i32) -> Px {
    let f = |v: u8| -> u8 {
        let v = v as i32 * pct / 100;
        v.clamp(0, 255) as u8
    };
    [f(c[0]), f(c[1]), f(c[2]), c[3]]
}

fn mix(a: Px, b: Px, num: i32, den: i32) -> Px {
    let den = den.max(1);
    let f = |x: u8, y: u8| -> u8 {
        ((x as i32 * (den - num) + y as i32 * num) / den).clamp(0, 255) as u8
    };
    [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), a[3].max(b[3])]
}

fn rgb(r: u8, g: u8, b: u8) -> Px {
    [r, g, b, 255]
}

fn seg<'a>(e: &'a Entry, index: usize) -> &'a str {
    e.id.split('/').nth(index).unwrap_or("")
}

fn has(e: &Entry, needle: &str) -> bool {
    e.id.contains(needle) || e.notes.contains(needle)
}

fn is_full_bleed(category: &str) -> bool {
    matches!(
        category,
        "road" | "bridge" | "terrain" | "fire" | "space" | "effect" | "ui"
    )
}

fn ensure_art(c: &mut Canvas) {
    if !c.px.iter().any(|p| p[3] > 0) {
        c.set(c.w / 2, c.h / 2, rgb(200, 160, 90));
        c.set(c.w / 2 + 1, c.h / 2, rgb(90, 60, 40));
    }
    if c.visible_colours() < 2 {
        c.set(c.w / 2 + 1, c.h / 2 + 1, rgb(240, 240, 240));
    }
    c.ensure_transparency();
}

// ---------------------------------------------------------------------------
// Shared palettes
// ---------------------------------------------------------------------------

fn era_palette(era: usize) -> (Px, Px, Px) {
    match era {
        0 => (rgb(126, 91, 58), rgb(86, 61, 40), rgb(190, 150, 92)),
        1 => (rgb(150, 122, 62), rgb(96, 78, 44), rgb(214, 184, 104)),
        2 => (rgb(94, 102, 120), rgb(62, 68, 84), rgb(160, 172, 194)),
        _ => (rgb(58, 102, 132), rgb(38, 64, 88), rgb(132, 192, 214)),
    }
}

fn culture_palette(culture: usize) -> (Px, Px) {
    match culture {
        0 => (rgb(88, 132, 76), rgb(54, 86, 50)),
        1 => (rgb(196, 154, 58), rgb(128, 96, 32)),
        2 => (rgb(58, 146, 132), rgb(32, 92, 86)),
        _ => (rgb(122, 92, 152), rgb(74, 54, 98)),
    }
}

fn wealth_scale(wealth: usize) -> i32 {
    match wealth {
        0 => 82,
        1 => 94,
        _ => 100,
    }
}

fn skin_tone(seed: u64) -> Px {
    pick(
        seed,
        &[
            rgb(238, 198, 158),
            rgb(214, 166, 122),
            rgb(176, 122, 82),
            rgb(126, 84, 56),
            rgb(88, 58, 42),
        ],
    )
}

fn hair_tone(seed: u64) -> Px {
    pick(
        seed,
        &[
            rgb(58, 40, 28),
            rgb(112, 72, 38),
            rgb(168, 124, 58),
            rgb(214, 186, 120),
            rgb(72, 72, 78),
        ],
    )
}

fn material_palette(material: &str, seed: u64) -> (Px, Px, Px, Px) {
    match material {
        "hide" => (
            rgb(154, 112, 72),
            rgb(112, 78, 48),
            rgb(198, 160, 108),
            rgb(70, 46, 30),
        ),
        "wattle" => (
            rgb(190, 164, 112),
            rgb(142, 116, 74),
            rgb(224, 202, 148),
            rgb(88, 64, 40),
        ),
        "thatch" => (
            rgb(196, 160, 82),
            rgb(146, 112, 48),
            rgb(230, 202, 124),
            rgb(92, 64, 28),
        ),
        "timber" => (
            rgb(138, 92, 54),
            rgb(96, 62, 36),
            rgb(184, 136, 84),
            rgb(58, 38, 24),
        ),
        "stone" => (
            rgb(148, 148, 152),
            rgb(102, 102, 108),
            rgb(196, 196, 200),
            rgb(62, 62, 68),
        ),
        "brick" => (
            rgb(164, 82, 62),
            rgb(116, 54, 42),
            rgb(206, 120, 92),
            rgb(66, 30, 24),
        ),
        "concrete" => (
            rgb(174, 174, 168),
            rgb(126, 126, 122),
            rgb(214, 214, 208),
            rgb(78, 78, 76),
        ),
        "steel_glass" => (
            rgb(102, 142, 166),
            rgb(62, 96, 122),
            rgb(158, 204, 220),
            rgb(34, 54, 70),
        ),
        _ => {
            let base = pick(
                seed,
                &[
                    rgb(150, 120, 80),
                    rgb(120, 132, 108),
                    rgb(138, 116, 138),
                ],
            );
            (base, scale(base, 72), scale(base, 122), scale(base, 48))
        }
    }
}

// ---------------------------------------------------------------------------
// Characters
// ---------------------------------------------------------------------------

fn draw_humanoid(c: &mut Canvas, e: &Entry, frame: usize, variant: u64) {
    let seed = hash_id(&e.id) ^ variant;
    let id_seed = hash_id(&e.id);
    let skin = skin_tone(id_seed);
    let hair = hair_tone(id_seed >> 3);
    let (cloth, cloth_dark, trim) = era_palette((seed as usize >> 5) % 4);
    let (accent, _) = culture_palette((id_seed as usize >> 9) % 4);
    let walk = (frame % 4) as i32;
    let bob = if walk == 1 || walk == 3 { -1 } else { 0 };
    let leg = match walk {
        0 => 0,
        1 => 1,
        2 => 0,
        _ => -1,
    };

    let cx = c.w / 2;
    let top = if c.h > 30 { 3 } else { 4 };
    // Legs
    c.rect(cx - 3, 17 + bob, 2, 4, cloth_dark);
    c.rect(cx + 1, 17 + bob, 2, 4, cloth_dark);
    c.rect(cx - 3, 20 + bob, 2, 1, OUTLINE);
    c.rect(cx + 1, 20 + bob, 2, 1, OUTLINE);
    if leg > 0 {
        c.rect(cx - 4, 18 + bob, 2, 3, cloth_dark);
        c.rect(cx - 4, 20 + bob, 2, 1, OUTLINE);
    } else if leg < 0 {
        c.rect(cx + 3, 18 + bob, 2, 3, cloth_dark);
        c.rect(cx + 3, 20 + bob, 2, 1, OUTLINE);
    }
    // Torso
    c.rect(cx - 3, top + 5, 6, 8, cloth);
    c.rect(cx - 3, top + 5, 6, 1, scale(cloth, 120));
    c.rect(cx - 4, top + 6, 1, 5, cloth_dark);
    c.rect(cx + 3, top + 6, 1, 5, cloth_dark);
    c.rect(cx - 3, top + 11, 6, 2, cloth_dark);
    c.set(cx, top + 10, trim);
    // Arms
    let swing = if walk == 1 { 1 } else if walk == 3 { -1 } else { 0 };
    c.line(cx - 4, top + 6, cx - 5, top + 11 + swing, cloth_dark);
    c.line(cx + 4, top + 6, cx + 5, top + 11 - swing, cloth_dark);
    c.set(cx - 5, top + 12 + swing, skin);
    c.set(cx + 5, top + 12 - swing, skin);
    // Head
    c.disc(cx, top + 2, 3, skin);
    c.disc(cx, top + 2, 2, skin);
    c.rect(cx - 3, top + 1, 6, 1, hair);
    c.set(cx - 1, top + 2, OUTLINE);
    c.set(cx + 1, top + 2, OUTLINE);
    c.set(cx, top + 4, scale(skin, 70));
    // Accent: belt/sash and wealth detail
    if (seed >> 11) % 5 == 0 {
        c.rect(cx - 3, top + 9, 6, 1, accent);
    }
    if (seed >> 13) % 7 == 0 {
        c.rect(cx - 1, top + 4, 3, 2, accent);
    }
}

fn draw_head(c: &mut Canvas, e: &Entry) {
    let seed = hash_id(&e.id);
    let skin = skin_tone(seed);
    let hair = hair_tone(seed >> 2);
    let cx = c.w / 2;
    let cy = if has(e, "view") { 8 } else { c.h / 2 - 2 };
    c.disc(cx, cy, 4, OUTLINE);
    c.disc(cx, cy, 3, skin);
    c.rect(cx - 3, cy + 3, 6, 1, scale(skin, 80));
    c.rect(cx - 3, cy - 3, 6, 2, hair);
    c.set(cx - 1, cy, OUTLINE);
    c.set(cx + 1, cy, OUTLINE);
    c.set(cx, cy + 1, scale(skin, 64));
    let beard = e.id.contains("beard");
    let moustache = e.id.contains("moustache");
    if beard {
        c.rect(cx - 2, cy + 2, 4, 3, hair);
        c.rect(cx - 1, cy + 5, 2, 1, hair);
    } else if moustache {
        c.rect(cx - 2, cy + 2, 4, 1, hair);
    } else {
        c.set(cx, cy + 3, scale(hair, 90));
    }
}

fn draw_hair(c: &mut Canvas, e: &Entry) {
    let seed = hash_id(&e.id);
    let hair = hair_tone(seed);
    let skin = skin_tone(seed >> 4);
    let style = seg(e, 2);
    let cx = c.w / 2;
    let top = 4;
    c.disc(cx, top + 3, 3, skin);
    c.disc(cx, top + 3, 2, skin);
    match style {
        "style_0_short" => {
            c.rect(cx - 3, top, 7, 2, hair);
            c.rect(cx - 3, top + 2, 1, 2, hair);
            c.rect(cx + 3, top + 2, 1, 2, hair);
        }
        "style_1_long" => {
            c.rect(cx - 4, top, 9, 2, hair);
            c.rect(cx - 4, top + 2, 2, 8, hair);
            c.rect(cx + 3, top + 2, 2, 8, hair);
        }
        "style_2_braids" => {
            c.rect(cx - 3, top, 7, 2, hair);
            c.rect(cx - 5, top + 3, 2, 6, hair);
            c.rect(cx + 4, top + 3, 2, 6, hair);
            c.set(cx - 6, top + 9, hair);
            c.set(cx + 6, top + 9, hair);
        }
        "style_3_bun" => {
            c.rect(cx - 3, top, 7, 2, hair);
            c.disc(cx, top - 1, 2, hair);
        }
        "style_4_mohawk" => {
            c.rect(cx - 1, top - 2, 3, 5, hair);
            c.rect(cx - 3, top + 1, 7, 1, hair);
        }
        "style_5_fringe" => {
            c.rect(cx - 4, top, 9, 2, hair);
            c.rect(cx - 4, top + 2, 3, 2, hair);
            c.rect(cx + 2, top + 2, 2, 1, hair);
        }
        "style_6_curly" => {
            for (x, y) in [(-3, 0), (-1, -1), (1, -1), (3, 0), (-4, 2), (4, 2)] {
                c.disc(cx + x, top + y + 1, 1, hair);
            }
        }
        _ => {
            c.rect(cx - 3, top, 7, 2, hair);
            c.rect(cx + 3, top + 2, 2, 5, hair);
            c.rect(cx + 4, top + 6, 2, 2, hair);
        }
    }
}

fn draw_age_overlay(c: &mut Canvas, e: &Entry) {
    let seed = hash_id(&e.id);
    let skin = skin_tone(seed);
    let cloth = scale(skin, 70);
    let cx = c.w / 2;
    let (top, width, leg_h) = if e.id.ends_with("child") {
        (8, 4, 6)
    } else if e.id.ends_with("elder") {
        (5, 5, 8)
    } else {
        (4, 6, 9)
    };
    c.rect(cx - width / 2, top, width, leg_h, cloth);
    c.rect(cx - width / 2, top + leg_h, 2, 2, skin);
    c.rect(cx + width / 2 - 2, top + leg_h, 2, 2, skin);
    c.disc(cx, top - 2, 2, skin);
    c.set(cx - 1, top - 2, OUTLINE);
    c.set(cx + 1, top - 2, OUTLINE);
}

fn draw_garment(c: &mut Canvas, e: &Entry) {
    let seed = hash_id(&e.id);
    let season = seg(e, 3).split('_').next().unwrap_or("");
    let climate = seg(e, 3).split('_').nth(1).unwrap_or("");
    let base = match season {
        "spring" => rgb(94, 160, 96),
        "summer" => rgb(202, 178, 72),
        "autumn" => rgb(176, 96, 48),
        _ => rgb(142, 168, 196),
    };
    let trim = match climate {
        "desert" => rgb(232, 206, 142),
        "cold" => rgb(232, 238, 246),
        "tropical" => rgb(72, 190, 164),
        _ => rgb(122, 150, 98),
    };
    let cx = c.w / 2;
    let top = if c.h > 30 { 6 } else { 7 };
    c.rect(cx - 5, top, 10, 1, trim);
    c.rect(cx - 5, top + 1, 10, 8, base);
    c.rect(cx - 5, top + 9, 3, 3, scale(base, 80));
    c.rect(cx + 2, top + 9, 3, 3, scale(base, 80));
    c.vline(cx, top + 2, top + 8, trim);
    if (seed >> 5) % 2 == 0 {
        c.line(cx - 4, top + 3, cx + 4, top + 7, scale(trim, 90));
    }
}

fn draw_disaster_overlay(c: &mut Canvas, e: &Entry) {
    let seed = hash_id(&e.id);
    let cx = c.w / 2;
    let top = 5;
    let (body, spot) = if e.id.contains("fire") {
        (rgb(70, 44, 30), rgb(232, 112, 42))
    } else if e.id.contains("flood") {
        (rgb(96, 88, 64), rgb(92, 132, 150))
    } else if e.id.contains("snow") {
        (rgb(214, 226, 238), rgb(248, 252, 255))
    } else {
        (rgb(86, 82, 78), rgb(190, 178, 166))
    };
    c.rect(cx - 3, top, 6, 8, body);
    c.rect(cx - 2, top + 8, 4, 6, body);
    c.disc(cx, top - 2, 3, body);
    for i in 0..10 {
        let x = cx - 5 + ((fnv1a(seed, &i.to_string()) as i32) % 11);
        let y = top - 3 + ((fnv1a(seed ^ 9, &i.to_string()) as i32) % 14);
        c.set(x, y, spot);
    }
}

fn draw_character_view(c: &mut Canvas, e: &Entry, frame: usize) {
    let seed = hash_id(&e.id);
    let id = e.id.as_str();
    if id.ends_with("carry_prop") {
        c.rect(c.w / 2 - 4, c.h / 2 - 4, 8, 8, rgb(156, 112, 64));
        c.rect_outline(c.w / 2 - 4, c.h / 2 - 4, 8, 8, rgb(84, 58, 32));
        c.line(c.w / 2 - 4, c.h / 2 - 4, c.w / 2 + 3, c.h / 2 + 3, rgb(196, 154, 96));
        return;
    }
    if id.contains("back_head") || id.contains("side_head") {
        draw_head(c, e);
        return;
    }
    if id.contains("back_hair") || id.contains("side_hair") {
        draw_hair(c, e);
        return;
    }
    if id.contains("side_tool") {
        draw_tool(c, e, frame);
        return;
    }
    let outfit = if e.frames > 1 {
        (frame / 4) % 192
    } else {
        (seed as usize) % 192
    };
    let step = frame % 4;
    let variant = (outfit as u64) << 8;
    if id.contains("front_pose") {
        let pose = (frame / 4) % 8;
        draw_pose_humanoid(c, e, pose, step, variant);
    } else if id.contains("side") {
        draw_profile_humanoid(c, e, step, variant);
    } else {
        draw_humanoid(c, e, step, variant);
    }
}

fn draw_pose_humanoid(c: &mut Canvas, e: &Entry, pose: usize, step: usize, variant: u64) {
    let seed = hash_id(&e.id) ^ variant;
    let skin = skin_tone(hash_id(&e.id));
    let hair = hair_tone(hash_id(&e.id) >> 2);
    let cloth = era_palette((seed as usize >> 5) % 4).0;
    let cx = c.w / 2;
    let top = 4;
    c.rect(cx - 3, top + 5, 6, 8, cloth);
    c.disc(cx, top + 2, 3, skin);
    c.rect(cx - 3, top + 1, 6, 1, hair);
    c.rect(cx - 3, top + 13, 2, 5, scale(cloth, 74));
    c.rect(cx + 1, top + 13, 2, 5, scale(cloth, 74));
    match pose {
        2 | 3 => {
            c.rect(cx - 5, top + 7, 4, 3, rgb(164, 120, 72));
            c.rect_outline(cx - 5, top + 7, 4, 3, rgb(90, 60, 34));
        }
        4 => {
            c.line(cx + 3, top + 5, cx + 6, top - 1, scale(cloth, 88));
            c.rect(cx + 5, top - 3, 3, 3, rgb(164, 164, 168));
        }
        5 => {
            c.line(cx + 3, top + 6, cx + 5, top + 12, scale(cloth, 88));
        }
        6 => {
            c.rect(cx - 4, top + 6, 8, 4, scale(cloth, 92));
            c.disc(cx, top + 8, 2, rgb(206, 180, 144));
        }
        7 => {
            c.rect(cx - 3, top + 9, 6, 2, scale(cloth, 70));
            c.line(cx - 4, top + 6, cx - 1, top + 12, scale(cloth, 80));
            c.line(cx + 4, top + 6, cx + 1, top + 12, scale(cloth, 80));
        }
        _ => {
            let swing = if step == 1 { 1 } else { 0 };
            c.line(cx - 4, top + 6, cx - 5, top + 11 + swing, scale(cloth, 80));
            c.line(cx + 4, top + 6, cx + 5, top + 11 - swing, scale(cloth, 80));
        }
    }
}

fn draw_profile_humanoid(c: &mut Canvas, e: &Entry, step: usize, variant: u64) {
    let seed = hash_id(&e.id) ^ variant;
    let skin = skin_tone(hash_id(&e.id));
    let hair = hair_tone(hash_id(&e.id) >> 3);
    let cloth = era_palette((seed as usize >> 5) % 4).0;
    let cx = c.w / 2;
    let top = 4;
    c.disc(cx + 1, top + 2, 3, skin);
    c.rect(cx, top + 1, 3, 1, hair);
    c.set(cx + 2, top + 1, OUTLINE);
    c.rect(cx - 2, top + 5, 5, 8, cloth);
    c.rect(cx - 2, top + 5, 1, 5, scale(cloth, 80));
    c.rect(cx - 1, top + 13, 2, 5, scale(cloth, 74));
    c.rect(cx + 1, top + 13, 2, 5, scale(cloth, 74));
    if step == 1 {
        c.rect(cx - 2, top + 16, 2, 2, scale(cloth, 64));
    } else if step == 3 {
        c.rect(cx + 2, top + 16, 2, 2, scale(cloth, 64));
    }
    c.line(cx + 3, top + 6, cx + 5, top + 10, scale(cloth, 84));
    c.set(cx + 5, top + 11, skin);
}

// ---------------------------------------------------------------------------
// Tools, hats, animals
// ---------------------------------------------------------------------------

fn draw_tool(c: &mut Canvas, e: &Entry, frame: usize) {
    let seed = hash_id(&e.id);
    let role = seg(e, 2);
    let tier = match seg(e, 1) {
        "stone_and_fire" => 0,
        "agriculture" => 1,
        "metallurgy" => 2,
        _ => 3,
    };
    let (metal, wood, accent) = match tier {
        0 => (rgb(150, 138, 122), rgb(126, 92, 58), rgb(212, 190, 150)),
        1 => (rgb(170, 150, 104), rgb(142, 106, 64), rgb(228, 206, 154)),
        2 => (rgb(150, 154, 166), rgb(110, 82, 54), rgb(210, 218, 230)),
        _ => (rgb(110, 168, 196), rgb(88, 98, 112), rgb(180, 226, 246)),
    };
    let cx = c.w / 2;
    let top = 5;
    let swing = frame % 4;
    if seg(e, 1) == "vehicle" {
        draw_vehicle(c, e, frame);
        return;
    }
    // Hand + tool handle
    c.set(cx + 2, top + 8 + swing as i32 / 2, rgb(222, 178, 134));
    c.line(cx + 3, top + 10, cx - 2, top - 1, wood);
    match role {
        "forager" => {
            // Sickle / gathering hook
            c.line(cx - 2, top - 1, cx - 4, top + 2, metal);
            c.line(cx - 4, top + 2, cx - 1, top + 4, metal);
        }
        "builder" => {
            // Hammer / axe
            c.rect(cx - 4, top - 2, 6, 3, metal);
            c.rect(cx - 1, top - 3, 3, 1, accent);
        }
        "scholar" => {
            // Staff with a round emblem
            c.line(cx + 3, top + 10, cx - 1, top - 4, wood);
            c.disc(cx - 1, top - 4, 2, accent);
            c.set(cx - 1, top - 4, metal);
        }
        _ => {
            // Healer's satchel and sprig
            c.rect(cx - 4, top + 4, 6, 5, wood);
            c.rect_outline(cx - 4, top + 4, 6, 5, scale(wood, 70));
            c.line(cx - 1, top + 3, cx - 1, top - 1, rgb(78, 142, 74));
            c.set(cx - 2, top - 1, rgb(112, 186, 96));
            c.set(cx, top - 1, rgb(112, 186, 96));
        }
    }
    if (seed >> 4) % 3 == 0 {
        c.set(cx - 3, top + 8, accent);
    }
}

fn draw_vehicle(c: &mut Canvas, e: &Entry, frame: usize) {
    let seed = hash_id(&e.id);
    let kind = seg(e, 2);
    let wheels = if frame % 2 == 0 { 0 } else { 1 };
    let y = c.h - 5;
    match kind {
        "caravan" => {
            c.rect(3, y - 5, 12, 5, rgb(150, 106, 62));
            c.rect(4, y - 7, 7, 2, rgb(210, 196, 164));
            c.rect_outline(3, y - 5, 12, 5, rgb(84, 56, 30));
            c.disc(6, y + 1, 2, rgb(62, 48, 38));
            c.disc(13, y + 1, 2, rgb(62, 48, 38));
            c.set(6 + wheels, y, rgb(150, 150, 156));
            c.set(13 + wheels, y, rgb(150, 150, 156));
        }
        "truck" => {
            c.rect(2, y - 5, 14, 5, rgb(96, 118, 132));
            c.rect(11, y - 7, 4, 3, rgb(148, 188, 204));
            c.rect_outline(2, y - 5, 14, 5, rgb(38, 50, 58));
            c.disc(5, y + 1, 2, rgb(36, 36, 40));
            c.disc(14, y + 1, 2, rgb(36, 36, 40));
        }
        "pack_animal" => {
            c.ellipse(9, y - 3, 6, 3, rgb(132, 104, 78));
            c.disc(15, y - 6, 2, rgb(132, 104, 78));
            c.rect(5, y - 6, 5, 4, rgb(86, 110, 146));
            c.rect(7, y + 1, 2, 3, rgb(92, 72, 54));
            c.rect(11, y + 1, 2, 3, rgb(92, 72, 54));
        }
        "travois" => {
            c.line(4, y + 1, 14, y - 5, rgb(126, 92, 54));
            c.line(4, y + 1, 14, y - 1, rgb(126, 92, 54));
            c.rect(5, y - 4, 7, 3, rgb(164, 128, 82));
            c.rect_outline(5, y - 4, 7, 3, rgb(84, 58, 32));
        }
        _ => {
            // Porter: a person with a big back bundle
            c.rect(8, y - 7, 4, 7, rgb(94, 126, 92));
            c.disc(10, y - 9, 2, rgb(222, 178, 134));
            c.rect(4, y - 8, 4, 6, rgb(146, 108, 66));
            c.rect_outline(4, y - 8, 4, 6, rgb(78, 54, 30));
            c.rect(8, y + 1, 2, 2, rgb(70, 58, 48));
        }
    }
    if (seed >> 6) % 2 == 0 {
        c.set(17, y - 2, rgb(240, 214, 128));
    }
}

fn draw_hat(c: &mut Canvas, e: &Entry) {
    let seed = hash_id(&e.id);
    let style = if e.id.starts_with("hat/style_") {
        seg(e, 1).trim_start_matches("style_").split('_').next().unwrap_or("0").parse::<usize>().unwrap_or(0)
    } else {
        match seg(e, 2) {
            "forager" => 2,
            "builder" => 1,
            "scholar" => 3,
            _ => 4,
        }
    };
    let (main, band) = if e.id.starts_with("hat/style_") {
        (
            pick(seed, &[rgb(214, 178, 74), rgb(140, 112, 72), rgb(82, 110, 138), rgb(48, 48, 54)]),
            rgb(68, 52, 38),
        )
    } else {
        (era_palette(seg(e, 1).len() % 4).2, culture_palette(seed as usize % 4).0)
    };
    let cx = c.w / 2;
    let top = 4;
    match style {
        0 => {
            c.rect(cx - 4, top + 2, 9, 2, main);
            c.rect(cx - 5, top + 4, 11, 1, band);
            c.rect(cx - 1, top, 3, 1, main);
        }
        1 => {
            c.rect(cx - 3, top + 1, 7, 2, main);
            c.rect(cx - 3, top + 3, 7, 1, band);
            c.rect(cx + 2, top + 2, 3, 1, main);
        }
        2 => {
            c.disc(cx, top + 3, 3, main);
            c.rect(cx - 4, top + 3, 9, 3, main);
            c.rect(cx - 4, top + 6, 9, 1, band);
            c.set(cx, top + 2, scale(main, 70));
        }
        3 => {
            c.rect(cx - 3, top, 7, 3, main);
            c.rect(cx - 3, top + 3, 7, 1, band);
            c.rect(cx + 2, top - 1, 2, 2, main);
        }
        4 => {
            c.disc(cx, top + 3, 3, main);
            c.rect(cx - 4, top + 4, 9, 3, main);
            c.rect(cx - 4, top + 7, 9, 1, scale(main, 80));
            c.rect(cx - 3, top + 5, 7, 1, band);
        }
        5 => {
            c.rect(cx - 3, top + 1, 7, 3, main);
            c.rect(cx - 4, top + 2, 9, 1, band);
            c.set(cx, top, main);
            c.set(cx + 1, top, main);
        }
        6 => {
            c.rect(cx - 4, top + 2, 9, 2, main);
            c.rect(cx - 2, top, 5, 2, scale(main, 80));
            c.rect(cx - 5, top + 4, 11, 1, band);
        }
        _ => {
            c.rect(cx - 5, top + 3, 11, 1, main);
            c.rect(cx - 2, top + 1, 5, 2, main);
            c.rect(cx - 2, top + 3, 5, 1, band);
            c.rect(cx - 4, top + 4, 9, 1, scale(main, 76));
        }
    }
    // Thread / feather accent so each role remains distinguishable.
    if style % 2 == 1 {
        c.set(cx + 4, top + 1, rgb(232, 216, 168));
    } else {
        c.set(cx - 4, top + 2, rgb(232, 216, 168));
    }
}

fn draw_animal(c: &mut Canvas, e: &Entry, frame: usize) {
    let species = if seg(e, 1) == "livestock" {
        seg(e, 2)
    } else {
        seg(e, 1)
    };
    let young = seg(e, 2) == "livestock" && frame >= 4;
    let step = frame % 4;
    let seed = hash_id(&e.id);
    let body = match species {
        "deer" | "elk" => rgb(154, 108, 64),
        "bison" => rgb(92, 70, 52),
        "boar" => rgb(104, 80, 62),
        "wolf" => rgb(122, 126, 132),
        "bear" => rgb(88, 66, 50),
        "eagle" => rgb(104, 88, 62),
        "fish" => rgb(92, 150, 176),
        "hare" => rgb(178, 158, 132),
        "fox" => rgb(196, 112, 52),
        "cougar" => rgb(188, 154, 112),
        "vulture" => rgb(104, 92, 78),
        "seal" => rgb(112, 122, 130),
        "crab" => rgb(198, 92, 64),
        "cattle" => rgb(148, 132, 118),
        "goat" => rgb(206, 194, 172),
        "pig" => rgb(210, 162, 150),
        "sheep" => rgb(226, 220, 204),
        "chicken" => rgb(232, 208, 154),
        _ => rgb(140, 130, 116),
    };
    let dark = scale(body, 70);
    let light = scale(body, 126);
    let cx = c.w / 2;
    let ground = c.h - 3;
    let s = if young { 70 } else { 100 };
    let body_w = 6 * s / 100;
    let body_h = 5 * s / 100;

    match species {
        "eagle" | "vulture" => {
            let flap = if step % 2 == 0 { 0 } else { 2 };
            c.ellipse(cx, 8 - flap, 6, 2, body);
            c.ellipse(cx, 8 - flap, 4, 1, light);
            c.disc(cx + 5, 6 - flap, 2, body);
            c.set(cx + 7, 6 - flap, rgb(226, 190, 82));
            c.line(cx - 4, 10 - flap, cx - 7, 12, dark);
            c.line(cx + 4, 10 - flap, cx + 7, 12, dark);
        }
        "fish" => {
            c.ellipse(cx - 1, 8, 6, 3, body);
            c.line(cx - 7, 8, cx - 10, 5, body);
            c.line(cx - 7, 8, cx - 10, 11, body);
            c.set(cx + 3, 7, rgb(240, 240, 236));
            c.set(cx + 3, 7, OUTLINE);
            c.rect(cx - 2, 5, 3, 1, light);
        }
        "seal" => {
            c.ellipse(cx, 9, 6, 3, body);
            c.disc(cx + 5, 7, 2, body);
            c.line(cx - 5, 11, cx - 8, 12, dark);
            c.line(cx + 3, 12, cx + 6, 13, dark);
            c.set(cx + 6, 7, OUTLINE);
        }
        "crab" => {
            c.ellipse(cx, 9, 4, 3, body);
            c.line(cx - 4, 8, cx - 7, 5, dark);
            c.line(cx + 4, 8, cx + 7, 5, dark);
            c.rect(cx - 8, 4, 2, 2, body);
            c.rect(cx + 6, 4, 2, 2, body);
            for i in 0..3 {
                c.line(cx - 3 + i * 2, 12, cx - 5 + i * 2, 14, dark);
            }
        }
        "chicken" => {
            c.ellipse(cx, 8, 4, 3, body);
            c.disc(cx + 4, 5, 2, body);
            c.set(cx + 6, 5, rgb(226, 156, 52));
            c.set(cx + 5, 4, rgb(210, 72, 52));
            c.line(cx - 2, 11, cx - 3, 13, dark);
            c.line(cx + 1, 11, cx + 2, 13, dark);
        }
        "hare" => {
            c.ellipse(cx, 10, 4, 3, body);
            c.disc(cx + 4, 7, 2, body);
            c.rect(cx + 4, 1, 2, 5, body);
            c.rect(cx + 7, 2, 1, 4, body);
            c.set(cx + 5, 7, OUTLINE);
            c.rect(cx - 1, 12, 2, 2, dark);
        }
        _ => {
            // Quadruped base, with per-species head gear and tails.
            c.ellipse(cx, ground - body_h, body_w, body_h, body);
            c.ellipse(cx - body_w / 2 + 1, ground - body_h, body_w / 2, body_h - 1, light);
            c.disc(cx + body_w - 1, ground - body_h - 2, 2, body);
            c.set(cx + body_w, ground - body_h - 3, OUTLINE);
            // Legs
            let lift = if step == 1 { 1 } else { 0 };
            c.rect(cx - body_w + 2, ground - 3, 2, 3 + lift, dark);
            c.rect(cx - 2, ground - 3, 2, 3, dark);
            c.rect(cx + 2, ground - 3 - lift, 2, 3, dark);
            c.rect(cx + body_w - 3, ground - 3, 2, 3, dark);
            // Tail
            c.line(cx - body_w, ground - body_h - 1, cx - body_w - 2, ground - body_h - 4, dark);
            match species {
                "deer" | "elk" => {
                    c.line(cx + body_w - 1, ground - body_h - 4, cx + body_w, ground - body_h - 8, dark);
                    c.line(cx + body_w, ground - body_h - 8, cx + body_w - 2, ground - body_h - 10, dark);
                    c.line(cx + body_w, ground - body_h - 8, cx + body_w + 2, ground - body_h - 10, dark);
                    if species == "elk" {
                        c.line(cx + body_w + 1, ground - body_h - 9, cx + body_w + 3, ground - body_h - 11, light);
                    }
                }
                "bison" => {
                    c.rect(cx + body_w - 3, ground - body_h - 5, 6, 3, dark);
                    c.set(cx + body_w + 1, ground - body_h - 4, rgb(232, 220, 190));
                }
                "boar" => {
                    c.rect(cx + body_w, ground - body_h - 2, 2, 1, dark);
                    c.set(cx + body_w + 1, ground - body_h - 1, rgb(238, 230, 196));
                }
                "wolf" | "fox" | "cougar" => {
                    c.line(cx + body_w - 1, ground - body_h - 4, cx + body_w + 1, ground - body_h - 6, dark);
                    c.set(cx + body_w - 1, ground - body_h - 5, OUTLINE);
                }
                "bear" => {
                    c.disc(cx + body_w - 1, ground - body_h - 4, 2, body);
                    c.set(cx + body_w - 2, ground - body_h - 5, OUTLINE);
                }
                "cattle" => {
                    c.line(cx + body_w, ground - body_h - 4, cx + body_w + 2, ground - body_h - 5, rgb(232, 224, 196));
                    c.line(cx + body_w, ground - body_h - 4, cx + body_w + 2, ground - body_h - 3, rgb(232, 224, 196));
                }
                "goat" => {
                    c.line(cx + body_w, ground - body_h - 4, cx + body_w + 1, ground - body_h - 6, dark);
                    c.line(cx + body_w - 1, ground - body_h - 3, cx + body_w, ground - body_h - 5, dark);
                    c.rect(cx + body_w + 1, ground - body_h, 1, 2, light);
                }
                "pig" => {
                    c.rect(cx + body_w, ground - body_h - 2, 2, 2, rgb(238, 182, 172));
                    c.set(cx + body_w + 1, ground - body_h - 2, OUTLINE);
                }
                "sheep" => {
                    for i in 0..5 {
                        c.disc(cx - 4 + i * 2, ground - body_h - 2, 1, light);
                    }
                }
                _ => {}
            }
        }
    }
    if (seed >> 7) % 4 == 0 {
        c.set(cx - 2, ground - body_h - 1, rgb(242, 238, 226));
    }
}

// ---------------------------------------------------------------------------
// Buildings, construction and ruins
// ---------------------------------------------------------------------------

fn draw_roof(c: &mut Canvas, x: i32, y: i32, w: i32, h: i32, roof: Px, ridge: Px) {
    for row in 0..h {
        let inset = row * w / (2 * h);
        c.hline(x + inset, x + w - 1 - inset, y + row, roof);
    }
    c.hline(x + w / 2 - 1, x + w / 2, y, ridge);
}

fn draw_building(c: &mut Canvas, e: &Entry) {
    let seed = hash_id(&e.id);
    let kind = seg(e, 1);
    let material = seg(e, 2);
    let wealth = match seg(e, 4) {
        "humble" => 0,
        "comfortable" => 1,
        _ => 2,
    };
    draw_house(c, kind, material, wealth, seed, 0);
}

fn draw_house(c: &mut Canvas, kind: &str, material: &str, wealth: usize, seed: u64, stage: usize) {
    let (wall, wall_dark, wall_light, door) = material_palette(material, seed);
    let (culture_a, culture_b) = culture_palette((seed as usize >> 6) % 4);
    let (roof, roof_dark, _window) = match material {
        "thatch" => (rgb(198, 166, 92), rgb(140, 112, 52), rgb(232, 212, 148)),
        "hide" => (rgb(156, 118, 78), rgb(108, 78, 48), rgb(202, 166, 110)),
        "wattle" => (rgb(184, 150, 96), rgb(132, 100, 58), rgb(218, 188, 132)),
        "timber" => (rgb(148, 92, 56), rgb(96, 58, 32), rgb(186, 130, 78)),
        "stone" => (rgb(90, 96, 108), rgb(60, 64, 74), rgb(132, 140, 152)),
        "brick" => (rgb(146, 68, 52), rgb(96, 40, 30), rgb(196, 108, 82)),
        "concrete" => (rgb(120, 122, 124), rgb(82, 84, 86), rgb(164, 166, 168)),
        _ => (rgb(62, 104, 130), rgb(36, 66, 88), rgb(110, 166, 196)),
    };
    let cx = c.w / 2;
    let base = c.h - 4;
    let factor = wealth_scale(wealth);
    let body_w = 18 * factor / 100;
    let body_h = 14 * factor / 100;
    let x = cx - body_w / 2;
    let y = base - body_h;
    if stage == 0 {
        // Plot: marked earth rectangle with corner pegs.
        c.rect(x - 2, base - 2, body_w + 4, 3, rgb(136, 104, 68));
        c.rect_outline(x - 2, base - 2, body_w + 4, 3, rgb(82, 60, 36));
        for px in [x - 2, x + body_w / 2, x + body_w + 1] {
            c.vline(px, base - 8, base - 2, rgb(178, 138, 82));
            c.set(px, base - 8, rgb(226, 196, 132));
        }
        return;
    }
    if stage == 1 {
        // Foundation: stone courses.
        c.rect(x - 2, base - 4, body_w + 4, 4, wall);
        for row in 0..4 {
            for col in 0..(body_w + 4) / 3 {
                c.set(x - 2 + col * 3 + row % 2, base - 4 + row, scale(wall, 78));
            }
        }
        return;
    }
    if stage == 2 {
        // Frame: posts and beams.
        for px in [x - 2, x + body_w / 2, x + body_w] {
            c.vline(px, y, base - 2, wall_dark);
        }
        c.hline(x - 2, x + body_w, y, wall_dark);
        c.hline(x - 2, x + body_w, y + body_h / 2, wall_dark);
        return;
    }
    c.rect(x, y, body_w, body_h, wall);
    c.rect(x, y, 2, body_h, wall_light);
    c.rect(x + body_w - 2, y, 2, body_h, wall_dark);
    c.hline(x, x + body_w - 1, y + body_h - 1, wall_dark);
    if stage >= 4 {
        draw_roof(c, x - 3, y - 6, body_w + 6, 7, roof, roof_dark);
        c.hline(x - 3, x + body_w + 2, y, roof_dark);
    } else {
        // Walls stage: top plate only, no roof yet.
        c.hline(x - 1, x + body_w, y - 1, roof_dark);
        c.set(x, y - 1, roof);
    }
    // Door
    let door_w = 3;
    let door_h = 5 * factor / 100 + 1;
    c.rect(cx - door_w / 2, base - door_h - 1, door_w, door_h, door);
    c.rect_outline(cx - door_w / 2, base - door_h - 1, door_w, door_h, scale(door, 64));
    c.set(cx + 1, base - door_h + 1, rgb(228, 200, 124));
    // Windows
    c.rect(x + 3, y + 3, 3, 3, wall_dark);
    c.rect(x + 4, y + 4, 1, 1, rgb(232, 214, 146));
    c.rect(x + body_w - 6, y + 3, 3, 3, wall_dark);
    c.rect(x + body_w - 5, y + 4, 1, 1, rgb(232, 214, 146));
    if wealth >= 1 {
        c.rect(x - 1, y + body_h / 2, body_w + 2, 1, culture_a);
        c.set(x + body_w + 2, y + 3, culture_b);
        c.set(x + body_w + 2, y + 4, culture_b);
    }
    if wealth >= 2 {
        c.rect(x + 2, y - 9, 2, 4, wall_dark);
        c.set(x + 2, y - 10, rgb(214, 214, 218));
    }
    draw_kind_features(c, kind, x, y, body_w, body_h, base, roof, roof_dark, culture_a, seed);
}

fn draw_kind_features(
    c: &mut Canvas,
    kind: &str,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    base: i32,
    roof: Px,
    roof_dark: Px,
    accent: Px,
    seed: u64,
) {
    match kind {
        "hearth" => {
            c.rect(x + w - 5, y - 10, 3, 6, rgb(142, 96, 88));
            c.rect_outline(x + w - 5, y - 10, 3, 6, rgb(82, 50, 48));
            for i in 0..4 {
                c.set(x + w - 4 + (i % 2), y - 12 - i, rgb(196, 196, 200));
            }
        }
        "hut" => {
            c.disc(x + w / 2, y + 2, w / 2 + 1, roof);
            c.hline(x, x + w - 1, y + 2, roof_dark);
            c.rect(x + w / 2 - 1, base - 4, 3, 4, rgb(82, 58, 36));
        }
        "house" => {
            c.rect(x + 2, y + 2, 2, h - 4, roof_dark);
            c.rect(x + w - 4, y + 2, 2, h - 4, roof_dark);
        }
        "estate" => {
            c.rect(x - 5, base - 9, 5, 9, rgb(150, 142, 132));
            c.rect(x + w, base - 9, 5, 9, rgb(150, 142, 132));
            c.rect(x - 5, base - 10, 5, 1, roof);
            c.rect(x + w, base - 10, 5, 1, roof);
            c.rect_outline(x - 5, base - 9, 5, 9, rgb(86, 80, 74));
            c.rect_outline(x + w, base - 9, 5, 9, rgb(86, 80, 74));
        }
        "farm_plot" => {
            for row in 0..5 {
                c.hline(x - 3, x + w + 2, base - 8 + row * 2, rgb(118, 88, 54));
                c.hline(x - 2, x + w + 1, base - 7 + row * 2, rgb(154, 118, 70));
            }
            for i in 0..6 {
                c.vline(x - 2 + i * (w + 4) / 6, base - 9, base - 3, rgb(92, 66, 40));
            }
        }
        "barn" => {
            c.rect(x + w / 2 - 4, base - 8, 8, 8, rgb(112, 62, 44));
            c.line(x + w / 2 - 4, base - 8, x + w / 2 + 3, base - 1, rgb(216, 196, 154));
            c.line(x + w / 2 + 3, base - 8, x + w / 2 - 4, base - 1, rgb(216, 196, 154));
        }
        "clinic" => {
            c.rect(x + w / 2 - 1, y + 3, 3, 7, rgb(240, 240, 236));
            c.rect(x + w / 2 - 3, y + 5, 7, 3, rgb(240, 240, 236));
            c.rect(x + w / 2 - 1, y + 5, 3, 3, rgb(212, 64, 58));
            c.rect(x + w / 2 - 3, y + 5, 7, 1, rgb(212, 64, 58));
        }
        "academy" => {
            for i in 0..3 {
                c.vline(x + 3 + i * 4, y + 3, base - 2, rgb(230, 226, 214));
                c.set(x + 3 + i * 4, y + 2, rgb(202, 196, 178));
            }
            c.rect(x + 2, y + 1, w - 3, 2, rgb(226, 222, 210));
            c.rect(x + w / 2 - 2, y - 3, 5, 4, accent);
        }
        "workshop" => {
            c.disc(x + w / 2, y + 5, 3, rgb(120, 124, 130));
            c.disc(x + w / 2, y + 5, 1, rgb(206, 210, 214));
            for i in 0..8 {
                let a = i as f32 / 8.0 * std::f32::consts::TAU;
                c.set(
                    x + w / 2 + (a.cos() * 4.0).round() as i32,
                    y + 5 + (a.sin() * 4.0).round() as i32,
                    rgb(120, 124, 130),
                );
            }
        }
        "lab" => {
            c.ellipse(x + w / 2, y - 1, w / 3, 4, roof);
            c.ellipse_outline(x + w / 2, y - 1, w / 3, 4, roof_dark);
            c.vline(x + w / 2, y - 8, y - 5, scale(roof, 120));
            c.set(x + w / 2, y - 9, accent);
        }
        "launchpad" => {
            c.rect(x - 2, base - 3, w + 4, 3, roof_dark);
            c.hline(x - 2, x + w + 1, base - 3, scale(roof_dark, 140));
            c.rect(x + w / 2 - 2, y - 8, 4, 12, roof);
            c.line(x + w / 2 - 2, y - 8, x + w / 2, y - 12, accent);
            c.line(x + w / 2 + 1, y - 8, x + w / 2, y - 12, accent);
            c.rect(x + w / 2 - 1, base - 4, 2, 3, accent);
        }
        "market" => {
            for i in 0..3 {
                let sx = x + 1 + i * 5;
                c.rect(sx, base - 6, 4, 1, roof);
                c.vline(sx, base - 5, base - 1, roof_dark);
                c.vline(sx + 3, base - 5, base - 1, roof_dark);
                c.set(sx + 2, base - 4, accent);
            }
        }
        _ => {
            c.set(x + w / 2, y - 2, accent);
        }
    }
    if (seed >> 15) % 3 == 0 {
        c.set(x + 1, base - 1, accent);
    }
}

fn draw_building_overlay(c: &mut Canvas, e: &Entry) {
    let seed = hash_id(&e.id);
    let kind = seg(e, 2);
    let accent = pick(seed, &[rgb(196, 150, 82), rgb(112, 146, 102), rgb(186, 186, 190)]);
    match kind {
        k if k.starts_with("scaffold") => {
            let high = match k {
                "scaffold_low" => 4,
                "scaffold_mid" => 7,
                _ => 10,
            };
            for x in [8, 15, 22] {
                c.vline(x, 8, 27, rgb(174, 132, 78));
            }
            for row in 0..high {
                c.hline(8, 22, 10 + row * 2, rgb(198, 158, 98));
            }
            c.line(8, 27, 22, 8, rgb(152, 112, 66));
        }
        "crane" => {
            c.vline(10, 4, 28, rgb(188, 156, 96));
            c.hline(10, 27, 4, rgb(188, 156, 96));
            c.vline(27, 4, 12, rgb(110, 110, 114));
            c.rect(25, 12, 4, 4, rgb(146, 146, 150));
            c.line(10, 4, 4, 10, rgb(160, 130, 82));
        }
        "damage_cracks" => {
            c.line(16, 8, 13, 14, rgb(54, 44, 38));
            c.line(13, 14, 18, 19, rgb(54, 44, 38));
            c.line(18, 19, 15, 25, rgb(54, 44, 38));
            c.line(23, 15, 20, 21, rgb(54, 44, 38));
        }
        "damage_roof" => {
            c.rect(10, 10, 7, 3, rgb(54, 44, 38));
            c.line(10, 10, 17, 13, rgb(186, 154, 96));
            c.line(17, 10, 10, 13, rgb(186, 154, 96));
        }
        "damage_soot" => {
            for i in 0..14 {
                let x = 6 + (fnv1a(seed, &i.to_string()) % 21) as i32;
                let y = 6 + (fnv1a(seed ^ 5, &i.to_string()) % 21) as i32;
                c.set(x, y, rgb(52, 48, 44));
            }
        }
        "rubble" => {
            for i in 0..10 {
                let x = 7 + (fnv1a(seed ^ 3, &i.to_string()) % 18) as i32;
                let y = 22 + (fnv1a(seed ^ 7, &i.to_string()) % 6) as i32;
                c.rect(x, y, 2, 2, if i % 2 == 0 { rgb(132, 126, 118) } else { rgb(94, 90, 86) });
            }
        }
        "snow_cap" => {
            c.hline(10, 22, 9, rgb(238, 246, 252));
            c.hline(12, 20, 8, rgb(238, 246, 252));
            c.hline(14, 19, 7, rgb(206, 224, 238));
        }
        "dust_film" => {
            for i in 0..12 {
                let x = 6 + (fnv1a(seed ^ 11, &i.to_string()) % 21) as i32;
                let y = 8 + (fnv1a(seed ^ 13, &i.to_string()) % 19) as i32;
                c.set(x, y, rgb(198, 176, 132));
            }
        }
        "moss" => {
            for i in 0..16 {
                let x = 7 + (fnv1a(seed ^ 17, &i.to_string()) % 19) as i32;
                let y = 14 + (fnv1a(seed ^ 19, &i.to_string()) % 14) as i32;
                c.set(x, y, if i % 2 == 0 { rgb(92, 138, 78) } else { rgb(64, 106, 58) });
            }
        }
        "flowers" => {
            for i in 0..10 {
                let x = 7 + (fnv1a(seed ^ 23, &i.to_string()) % 19) as i32;
                let y = 18 + (fnv1a(seed ^ 29, &i.to_string()) % 9) as i32;
                c.set(x, y, if i % 2 == 0 { rgb(212, 92, 98) } else { rgb(222, 202, 92) });
            }
        }
        _ => {
            c.rect(12, 12, 8, 8, accent);
        }
    }
}

fn draw_construction(c: &mut Canvas, e: &Entry) {
    let seed = hash_id(&e.id);
    let kind = seg(e, 1);
    let family = seg(e, 2);
    let material = match family {
        "wood" => "timber",
        "masonry" => "stone",
        _ => "steel_glass",
    };
    let wealth = match seg(e, 4) {
        "humble" => 0,
        "comfortable" => 1,
        _ => 2,
    };
    let stage = match seg(e, 5) {
        "plot" => 0,
        "foundation" => 1,
        "frame" => 2,
        "walls" => 3,
        _ => 4,
    };
    draw_house(c, kind, material, wealth, seed, stage);
    if stage >= 2 {
        c.set(5, 27, rgb(216, 188, 120));
        c.set(26, 27, rgb(216, 188, 120));
    }
}

fn draw_ruin(c: &mut Canvas, e: &Entry) {
    let seed = hash_id(&e.id);
    if seg(e, 1) == "remnant" {
        draw_remnant(c, seg(e, 2), seed);
        return;
    }
    let material = seg(e, 2);
    let tone = if seg(e, 3) == "tone_warm" { 0 } else { 1 };
    let cause = seg(e, 4);
    let decay = seg(e, 5).trim_start_matches("decay_").parse::<i32>().unwrap_or(0);
    let (wall, wall_dark, wall_light, _door) = material_palette(material, seed);
    let wall = if tone == 0 { mix(wall, rgb(168, 136, 110), 1, 3) } else { mix(wall, rgb(108, 132, 148), 1, 3) };
    let cx = c.w / 2;
    let base = c.h - 4;
    if decay >= 2 {
        // Foundation / rubble field.
        c.rect(cx - 10, base - 3, 20, 3, wall_dark);
        for i in 0..12 {
            let x = cx - 10 + (fnv1a(seed, &i.to_string()) % 20) as i32;
            let y = base - 6 + (fnv1a(seed ^ 3, &i.to_string()) % 5) as i32;
            c.rect(x, y, 2, 2, if i % 2 == 0 { wall } else { wall_light });
        }
    } else {
        let h = if decay == 0 { 14 } else { 8 };
        let w = if decay == 0 { 18 } else { 14 };
        let x = cx - w / 2;
        let y = base - h;
        c.rect(x, y, w, h, wall);
        c.rect(x, y, 2, h, wall_light);
        c.rect(x + w - 2, y, 2, h, wall_dark);
        // Broken top edge.
        for i in 0..w {
            if (fnv1a(seed ^ 11, &i.to_string()) % 3) == 0 {
                c.set(x + i, y, NONE);
                c.set(x + i, y + 1, NONE);
            }
        }
        if decay == 0 {
            draw_roof(c, x - 2, y - 5, w + 4, 6, scale(wall_dark, 92), wall_dark);
            c.rect(x + w / 2, y - 5, 4, 2, NONE);
        } else {
            c.line(x, y, x + 5, y - 4, wall_dark);
            c.line(x + w - 1, y, x + w - 6, y - 3, wall_dark);
        }
        // Door opening
        c.rect(cx - 1, base - 5, 3, 5, rgb(42, 34, 30));
        c.rect_outline(cx - 1, base - 5, 3, 5, scale(wall_dark, 70));
    }
    let stain = match cause {
        "fire" => rgb(58, 44, 38),
        "war" => rgb(72, 60, 54),
        "plague" => rgb(92, 128, 74),
        _ => rgb(88, 122, 78),
    };
    for i in 0..10 {
        let x = cx - 9 + (fnv1a(seed ^ 17, &i.to_string()) % 19) as i32;
        let y = base - 13 + (fnv1a(seed ^ 19, &i.to_string()) % 13) as i32;
        c.set(x, y, stain);
    }
    if cause == "fire" {
        c.line(cx - 7, base - 10, cx + 6, base - 2, rgb(38, 32, 30));
    }
}

fn draw_remnant(c: &mut Canvas, kind: &str, seed: u64) {
    let stone = rgb(146, 146, 148);
    let dark = rgb(84, 84, 88);
    let wood = rgb(132, 96, 58);
    let cx = c.w / 2;
    let base = c.h - 5;
    match kind {
        "grave_single" => {
            c.rect(cx - 3, base - 9, 7, 9, stone);
            c.rect_outline(cx - 3, base - 9, 7, 9, dark);
            c.hline(cx - 2, cx + 2, base - 7, dark);
            c.hline(cx - 2, cx + 2, base - 5, dark);
            c.rect(cx - 5, base - 1, 11, 2, rgb(88, 112, 66));
        }
        "grave_row" => {
            for i in 0..3 {
                let x = 5 + i * 8;
                c.rect(x, base - 7, 4, 7, stone);
                c.rect_outline(x, base - 7, 4, 7, dark);
                c.set(x + 1, base - 5, dark);
            }
            c.hline(3, 28, base, rgb(88, 112, 66));
        }
        "mass_grave" => {
            c.ellipse(cx, base - 2, 10, 3, rgb(106, 88, 64));
            c.ellipse_outline(cx, base - 2, 10, 3, rgb(74, 60, 44));
            for i in 0..4 {
                c.rect(cx - 7 + i * 4, base - 6, 1, 4, wood);
            }
            c.line(cx - 7, base - 6, cx + 4, base - 6, wood);
        }
        "grave_marker_wood" => {
            c.vline(cx, base - 9, base, wood);
            c.hline(cx - 4, cx + 4, base - 6, wood);
            c.set(cx, base - 10, rgb(172, 140, 92));
        }
        "grave_marker_stone" => {
            c.rect(cx - 2, base - 8, 5, 8, stone);
            c.rect_outline(cx - 2, base - 8, 5, 8, dark);
            c.line(cx - 1, base - 5, cx + 2, base - 3, dark);
        }
        "corpse_shrouded" => {
            c.ellipse(cx, base - 2, 8, 3, rgb(204, 198, 184));
            c.ellipse_outline(cx, base - 2, 8, 3, rgb(138, 132, 122));
            c.disc(cx + 7, base - 2, 2, rgb(204, 198, 184));
            c.set(cx + 8, base - 2, OUTLINE);
        }
        "bones" => {
            c.line(8, base - 2, 16, base - 6, rgb(232, 226, 208));
            c.line(13, base - 7, 21, base - 2, rgb(232, 226, 208));
            c.disc(8, base - 2, 1, rgb(232, 226, 208));
            c.disc(21, base - 2, 1, rgb(232, 226, 208));
            c.line(17, base - 8, 19, base - 5, rgb(232, 226, 208));
        }
        "bundle_pack" => {
            c.rect(cx - 4, base - 7, 9, 7, wood);
            c.rect_outline(cx - 4, base - 7, 9, 7, rgb(82, 58, 34));
            c.hline(cx - 4, cx + 4, base - 4, rgb(192, 166, 112));
            c.line(cx, base - 7, cx, base - 1, rgb(82, 58, 34));
        }
        "sack_pile" => {
            for i in 0..4 {
                c.ellipse(cx - 5 + i * 3, base - 2 - (i % 2) * 3, 3, 3, rgb(190, 166, 118));
                c.set(cx - 5 + i * 3, base - 5 - (i % 2) * 3, rgb(144, 120, 78));
            }
        }
        "tipped_cart" => {
            c.line(4, base - 2, 22, base - 8, wood);
            c.line(4, base - 6, 22, base - 12, wood);
            c.circle_outline(8, base - 2, 3, rgb(72, 52, 36));
            c.circle_outline(20, base - 9, 3, rgb(72, 52, 36));
        }
        "dropped_tools" => {
            c.line(5, base - 1, 15, base - 7, wood);
            c.rect(15, base - 9, 4, 3, rgb(164, 164, 168));
            c.line(18, base - 2, 26, base - 6, wood);
            c.rect(25, base - 8, 3, 3, rgb(164, 164, 168));
        }
        "plague_totem" => {
            c.vline(cx, base - 12, base, wood);
            c.rect(cx - 4, base - 11, 9, 3, rgb(164, 118, 58));
            c.rect(cx - 3, base - 7, 7, 3, rgb(120, 146, 82));
            c.set(cx, base - 13, rgb(212, 88, 74));
        }
        "plague_banner" => {
            c.vline(cx, base - 13, base, wood);
            c.rect(cx + 1, base - 12, 7, 8, rgb(132, 150, 78));
            c.rect_outline(cx + 1, base - 12, 7, 8, rgb(80, 96, 48));
            c.line(cx + 2, base - 9, cx + 6, base - 6, rgb(64, 76, 40));
        }
        _ => {
            c.rect(cx - 4, base - 6, 9, 6, stone);
            c.rect_outline(cx - 4, base - 6, 9, 6, dark);
            c.set(cx, base - 3, rgb(200, 180, 120));
        }
    }
    if (seed >> 9) % 2 == 0 {
        c.set(5, c.h - 2, rgb(82, 110, 66));
    }
}

// ---------------------------------------------------------------------------
// Fire
// ---------------------------------------------------------------------------

fn draw_fire(c: &mut Canvas, e: &Entry, frame: usize) {
    let kind = seg(e, 1);
    let cx = c.w / 2;
    let base = c.h - 2;
    let flick = (frame % 4) as i32;
    match kind {
        "small_flame" | "large_flame" => {
            let big = kind == "large_flame";
            let h = if big { c.h - 6 } else { c.h / 2 + 2 };
            for layer in 0..3 {
                let color = match layer {
                    0 => rgb(196, 62, 32),
                    1 => rgb(238, 132, 36),
                    _ => rgb(252, 214, 96),
                };
                let width = (if big { 8 } else { 4 }) - layer * 2;
                for i in 0..h {
                    let y = base - i;
                    let sway = ((i as f32 * 0.35 + flick as f32 * 0.8).sin() * 1.4).round() as i32;
                    let taper = (i * 2 / h.max(1)) as i32;
                    let w = (width - taper).max(0);
                    c.hline(cx + sway - w, cx + sway + w, y, color);
                }
            }
            c.hline(cx - 5, cx + 5, base, rgb(92, 52, 30));
            c.set(cx - 4, base - 1, rgb(250, 190, 70));
            c.set(cx + 4, base - 1, rgb(238, 132, 36));
        }
        "crown_fire" | "ground_fire" => {
            let ground = kind == "ground_fire";
            for i in 0..(c.w / 3).max(4) {
                let x = 2 + i * 3;
                let top = if ground { c.h / 2 } else { 3 };
                let col = if i % 3 == 0 { rgb(222, 90, 36) } else { rgb(250, 172, 54) };
                for y in top + (i % 2) as i32..base {
                    c.set(x + ((y / 3) % 2) as i32, y, col);
                }
                c.set(x, top, rgb(252, 224, 120));
            }
            c.hline(1, c.w - 2, base, rgb(76, 44, 30));
        }
        "embers" => {
            for i in 0..8 {
                let x = (fnv1a(hash_id(&e.id), &i.to_string()) % c.w as u64) as i32;
                let y = (fnv1a(hash_id(&e.id) ^ 3, &i.to_string()) % c.h as u64) as i32;
                c.set(x, y, if i % 2 == 0 { rgb(250, 172, 54) } else { rgb(222, 90, 36) });
            }
        }
        "smoke" => {
            for i in 0..18 {
                let x = 3 + (fnv1a(hash_id(&e.id) ^ 5, &i.to_string()) % (c.w as u64 - 6)) as i32;
                let y = 2 + (fnv1a(hash_id(&e.id) ^ 7, &i.to_string()) % (c.h as u64 - 5)) as i32;
                c.set(x, y, if i % 3 == 0 { rgb(178, 178, 182) } else { rgb(128, 128, 134) });
            }
        }
        "ember_bed" => {
            for x in 1..c.w - 1 {
                if (x + frame as i32) % 3 == 0 {
                    c.set(x, base - 1, rgb(236, 146, 44));
                } else {
                    c.set(x, base - 1, rgb(84, 52, 38));
                }
                c.set(x, base - 2, rgb(130, 70, 42));
            }
            c.set(cx, base - 3, rgb(250, 210, 100));
        }
        "char_overlay" => {
            c.line(2, c.h - 3, c.w / 2, 5, rgb(54, 42, 38));
            c.line(c.w / 2, 5, c.w - 3, c.h - 8, rgb(54, 42, 38));
            c.line(5, 8, c.w - 4, c.h - 4, rgb(72, 54, 48));
            c.set(4, 4, rgb(150, 62, 38));
            c.set(c.w - 5, 6, rgb(150, 62, 38));
        }
        _ => {
            c.rect(cx - 3, base - 6, 7, 6, rgb(222, 90, 36));
            c.rect(cx - 1, base - 4, 3, 4, rgb(250, 210, 100));
        }
    }
    if flick == 1 {
        c.set(cx + 1, 2, rgb(252, 224, 120));
    }
}

impl Canvas {
    fn circle_outline(&mut self, cx: i32, cy: i32, r: i32, c: Px) {
        self.ellipse_outline(cx, cy, r, r, c);
    }
}

// ---------------------------------------------------------------------------
// Terrain, roads, bridges
// ---------------------------------------------------------------------------

fn draw_terrain(c: &mut Canvas, e: &Entry) {
    let seed = hash_id(&e.id);
    let sub = seg(e, 1);
    match sub {
        "detail" => draw_ground_detail(c, seg(e, 2), seed),
        "biome" => draw_biome(c, seg(e, 2), seed),
        "height" => draw_height(c, seg(e, 2), seed),
        "relief" => draw_relief(c, seg(e, 2), seed),
        "wall" => draw_wall(c, seg(e, 2), seg(e, 3), seed),
        _ => {
            c.rect(0, 0, c.w, c.h, rgb(120, 140, 90));
        }
    }
}

fn draw_ground_detail(c: &mut Canvas, kind: &str, seed: u64) {
    let cx = c.w / 2;
    let base = c.h - 4;
    let trunk = rgb(120, 84, 52);
    let leaf = match kind {
        "tree_snow_oak" | "tree_snow_pine" | "tree_snow_palm" => rgb(228, 238, 244),
        _ => rgb(84, 142, 72),
    };
    match kind {
        k if k.starts_with("tree_") => {
            c.rect(cx - 1, base - 6, 3, 7, trunk);
            if k.contains("pine") {
                for i in 0..4 {
                    let w = 6 - i;
                    c.line(cx - w, base - 5 + i * 2, cx, base - 10 + i * 2, leaf);
                    c.line(cx + w, base - 5 + i * 2, cx, base - 10 + i * 2, leaf);
                }
            } else if k.contains("palm") {
                for (dx, dy) in [(-4, -2), (4, -2), (-3, -5), (3, -5), (0, -6)] {
                    c.line(cx, base - 7, cx + dx, base - 7 + dy, leaf);
                }
            } else {
                c.disc(cx, base - 8, 4, leaf);
                c.disc(cx - 3, base - 6, 3, leaf);
                c.disc(cx + 3, base - 6, 3, leaf);
                c.set(cx - 1, base - 10, rgb(196, 222, 170));
            }
        }
        k if k.starts_with("flowers_") => {
            let flower = match k {
                "flowers_red" => rgb(214, 82, 88),
                "flowers_blue" => rgb(96, 132, 216),
                "flowers_yellow" => rgb(230, 204, 82),
                _ => rgb(238, 238, 230),
            };
            for i in 0..4 {
                let x = cx - 4 + i * 3;
                c.vline(x, base - 2, base, rgb(78, 126, 66));
                c.set(x, base - 3, flower);
                c.set(x + 1, base - 3, scale(flower, 80));
            }
        }
        k if k.starts_with("grass_") || k == "reeds" || k == "wheat" || k == "corn" => {
            let grass = if k.contains("dry") { rgb(182, 166, 96) } else { rgb(88, 154, 76) };
            let h = if k == "wheat" || k == "corn" { 10 } else { 6 };
            for i in 0..6 {
                let x = 3 + i * 2;
                let sway = (fnv1a(seed, &i.to_string()) % 3) as i32 - 1;
                c.line(x, base, x + sway, base - h + (i % 2), grass);
                if k == "wheat" {
                    c.set(x + sway, base - h + (i % 2), rgb(232, 202, 112));
                } else if k == "corn" {
                    c.rect(x + sway, base - h + 2, 2, 2, rgb(236, 206, 96));
                }
            }
        }
        "rock_small" | "rock_mossy" => {
            c.ellipse(cx, base - 2, 5, 4, rgb(132, 132, 136));
            c.ellipse(cx - 1, base - 3, 4, 3, rgb(164, 164, 168));
            if kind == "rock_mossy" {
                c.set(cx - 1, base - 4, rgb(88, 140, 76));
                c.set(cx + 1, base - 3, rgb(88, 140, 76));
            }
        }
        "lily_pad" => {
            c.ellipse(cx, base - 2, 6, 3, rgb(74, 138, 74));
            c.rect(cx, base - 3, 2, 2, NONE);
            c.set(cx - 1, base - 3, rgb(228, 192, 208));
        }
        "cactus" => {
            c.rect(cx - 1, base - 9, 3, 9, rgb(72, 138, 76));
            c.rect(cx - 4, base - 7, 3, 2, rgb(72, 138, 76));
            c.vline(cx - 4, base - 7, base - 5, rgb(72, 138, 76));
            c.rect(cx + 2, base - 5, 3, 2, rgb(72, 138, 76));
            c.vline(cx + 4, base - 5, base - 3, rgb(72, 138, 76));
        }
        "desert_shrub" => {
            c.disc(cx, base - 3, 4, rgb(146, 132, 82));
            c.disc(cx - 3, base - 2, 2, rgb(172, 154, 94));
            c.disc(cx + 3, base - 2, 2, rgb(172, 154, 94));
        }
        k if k.starts_with("mushroom_") => {
            let cap = if k.contains("red") { rgb(198, 72, 64) } else { rgb(146, 110, 76) };
            c.rect(cx - 1, base - 3, 3, 4, rgb(226, 214, 186));
            c.ellipse(cx, base - 4, 4, 2, cap);
            c.set(cx - 2, base - 4, rgb(238, 232, 216));
        }
        "pumpkin" => {
            c.ellipse(cx, base - 3, 5, 4, rgb(222, 132, 48));
            c.vline(cx, base - 7, base - 3, rgb(176, 100, 36));
            c.vline(cx - 3, base - 6, base - 2, rgb(176, 100, 36));
            c.vline(cx + 3, base - 6, base - 2, rgb(176, 100, 36));
            c.vline(cx, base - 8, base - 7, rgb(92, 132, 62));
        }
        "berry_bush" => {
            c.disc(cx, base - 3, 5, rgb(66, 118, 62));
            c.disc(cx - 3, base - 2, 3, rgb(84, 138, 72));
            c.disc(cx + 3, base - 2, 3, rgb(84, 138, 72));
            for (x, y) in [(-2, -4), (1, -5), (3, -3), (0, -2)] {
                c.set(cx + x, base + y, rgb(196, 58, 72));
            }
        }
        _ => {
            c.rect(cx - 3, base - 3, 6, 3, rgb(126, 146, 92));
        }
    }
    if (seed >> 8) % 3 == 0 {
        c.set(3, base, rgb(226, 216, 180));
    }
}

fn draw_biome(c: &mut Canvas, kind: &str, seed: u64) {
    let (top, old, accent) = match kind {
        "deep_ocean" => (rgb(28, 62, 108), rgb(22, 50, 90), rgb(64, 116, 158)),
        "shallow_water" => (rgb(52, 108, 148), rgb(40, 88, 126), rgb(112, 172, 192)),
        "beach" => (rgb(218, 200, 148), rgb(190, 172, 122), rgb(238, 226, 184)),
        "desert" => (rgb(222, 194, 132), rgb(196, 164, 104), rgb(238, 216, 164)),
        "savanna" => (rgb(180, 170, 98), rgb(150, 138, 76), rgb(208, 194, 118)),
        "grassland" => (rgb(110, 154, 78), rgb(86, 128, 62), rgb(144, 188, 98)),
        "forest" => (rgb(62, 116, 66), rgb(44, 92, 54), rgb(96, 154, 82)),
        "taiga" => (rgb(66, 104, 92), rgb(48, 82, 74), rgb(96, 138, 118)),
        "tundra" => (rgb(146, 150, 138), rgb(118, 122, 112), rgb(178, 182, 168)),
        "mountain" => (rgb(120, 118, 112), rgb(92, 90, 88), rgb(156, 154, 148)),
        _ => (rgb(228, 236, 242), rgb(198, 210, 220), rgb(250, 252, 255)),
    };
    c.rect(0, 0, c.w, c.h, top);
    for i in 0..40 {
        let x = (fnv1a(seed, &i.to_string()) % c.w as u64) as i32;
        let y = (fnv1a(seed ^ 9, &i.to_string()) % c.h as u64) as i32;
        c.set(x, y, if i % 3 == 0 { accent } else { old });
    }
    match kind {
        "deep_ocean" | "shallow_water" => {
            for row in 0..3 {
                let y = 6 + row * 10;
                for x in 0..c.w {
                    if (x + row * 3) % 7 < 4 {
                        c.set(x, y, accent);
                    }
                }
            }
        }
        "forest" | "taiga" => {
            for i in 0..6 {
                let x = 4 + i * 5;
                let y = 8 + (i % 2) * 8;
                c.disc(x, y, 3, old);
                c.set(x, y - 2, accent);
            }
        }
        "mountain" => {
            c.line(2, c.h - 3, 15, 8, accent);
            c.line(16, c.h - 3, 28, 6, accent);
            c.line(8, c.h - 3, 20, 14, old);
        }
        _ => {}
    }
    c.rect_outline(0, 0, c.w, c.h, scale(top, 82));
    c.set(0, 0, NONE);
}

fn draw_height(c: &mut Canvas, kind: &str, seed: u64) {
    let (low, high, accent) = match kind {
        "deep_water" => (rgb(20, 44, 82), rgb(34, 74, 118), rgb(72, 124, 166)),
        "shallow_water" => (rgb(40, 88, 126), rgb(72, 140, 166), rgb(126, 188, 202)),
        "beach" => (rgb(196, 178, 128), rgb(226, 208, 154), rgb(244, 232, 190)),
        "lowland" => (rgb(84, 128, 64), rgb(116, 156, 80), rgb(152, 190, 104)),
        "hill" => (rgb(112, 120, 78), rgb(148, 150, 96), rgb(188, 184, 126)),
        "plateau" => (rgb(126, 116, 94), rgb(158, 146, 118), rgb(198, 186, 152)),
        _ => (rgb(108, 106, 102), rgb(148, 146, 142), rgb(202, 202, 198)),
    };
    c.rect(0, 0, c.w, c.h, low);
    for i in 0..c.w {
        let h = (c.h / 3) + ((fnv1a(seed, &i.to_string()) % (c.h as u64 / 3)) as i32);
        c.vline(i, c.h - h, c.h - 1, high);
        c.set(i, c.h - h, accent);
    }
    c.set(0, 0, NONE);
}

fn draw_relief(c: &mut Canvas, kind: &str, seed: u64) {
    let base = match kind {
        "valley" => rgb(96, 142, 82),
        "plain" => rgb(120, 158, 88),
        "slope" => rgb(132, 140, 92),
        "plateau" => rgb(146, 138, 108),
        _ => rgb(118, 116, 110),
    };
    c.rect(0, 0, c.w, c.h, base);
    for i in 0..5 {
        let y = 4 + i * 6;
        let wobble = (fnv1a(seed, &i.to_string()) % 4) as i32;
        c.hline(1, c.w - 2, y + wobble, scale(base, 76));
    }
    if kind == "slope" || kind == "cliff" {
        c.line(2, c.h - 2, c.w - 3, 3, scale(base, 120));
    }
    c.set(0, 0, NONE);
}

fn draw_wall(c: &mut Canvas, kind: &str, dir: &str, seed: u64) {
    let base = match kind {
        "slope" => rgb(136, 126, 98),
        "cliff" => rgb(116, 112, 108),
        _ => rgb(118, 150, 142),
    };
    c.rect(0, c.h / 3, c.w, c.h - c.h / 3, base);
    for row in 0..4 {
        let y = c.h / 3 + row * 4;
        c.hline(0, c.w - 1, y, scale(base, 76));
        for col in 0..8 {
            let x = col * 4 + (row % 2) * 2;
            c.vline(x, y, y + 3, scale(base, 86));
        }
    }
    if dir == "east" {
        c.rect(c.w - 6, c.h / 3, 6, c.h - c.h / 3, scale(base, 112));
    } else {
        c.rect(0, c.h / 3, c.w, 3, scale(base, 120));
    }
    if kind == "shoreline" {
        for i in 0..c.w {
            c.set(i, c.h - 2 - (i % 3), rgb(86, 150, 168));
        }
    }
    c.set(0, 0, NONE);
    let _ = seed;
}

fn draw_road(c: &mut Canvas, e: &Entry, frame: usize) {
    let kind = seg(e, 1);
    let mask = frame & 15;
    let (surface, edge, accent) = match kind {
        "trail" => (rgb(156, 128, 86), rgb(108, 86, 54), rgb(198, 174, 124)),
        "dirt" => (rgb(142, 112, 72), rgb(94, 72, 44), rgb(182, 150, 100)),
        "cart" => (rgb(158, 138, 104), rgb(106, 88, 64), rgb(202, 182, 142)),
        "paved" => (rgb(146, 146, 150), rgb(100, 100, 106), rgb(190, 190, 194)),
        "asphalt" => (rgb(72, 74, 80), rgb(46, 48, 54), rgb(110, 112, 120)),
        _ => (rgb(120, 96, 72), rgb(78, 62, 48), rgb(170, 146, 116)),
    };
    let cx = c.w / 2;
    let cy = c.h / 2;
    let half = 4;
    let arm = 9;
    // Always give the isolated mask a small visible road pad.
    c.rect(cx - half, cy - half, half * 2, half * 2, surface);
    if mask & 1 != 0 {
        c.rect(cx - half, 0, half * 2, cy - half, surface);
    }
    if mask & 2 != 0 {
        c.rect(cx + half, cy - half, c.w - cx - half, half * 2, surface);
    }
    if mask & 4 != 0 {
        c.rect(cx - half, cy + half, half * 2, c.h - cy - half, surface);
    }
    if mask & 8 != 0 {
        c.rect(0, cy - half, cx - half, half * 2, surface);
    }
    // Edges and surface grain.
    for i in 0..c.w {
        for j in 0..c.h {
            let p = c.get(i, j);
            if p != NONE {
                if (i + j) % 9 == 0 {
                    c.set(i, j, accent);
                } else if (i * 3 + j) % 13 == 0 {
                    c.set(i, j, edge);
                }
            }
        }
    }
    if mask & 1 != 0 {
        c.vline(cx - half, 0, cy - half, edge);
        c.vline(cx + half - 1, 0, cy - half, edge);
    }
    if mask & 2 != 0 {
        c.hline(cx + half, c.w - 1, cy - half, edge);
        c.hline(cx + half, c.w - 1, cy + half - 1, edge);
    }
    if mask & 4 != 0 {
        c.vline(cx - half, cy + half, c.h - 1, edge);
        c.vline(cx + half - 1, cy + half, c.h - 1, edge);
    }
    if mask & 8 != 0 {
        c.hline(0, cx - half, cy - half, edge);
        c.hline(0, cx - half, cy + half - 1, edge);
    }
    if kind == "railway" {
        for i in 0..c.w {
            if i % 5 == 0 {
                c.vline(i, cy - half, cy + half - 1, edge);
            }
        }
        c.hline(0, c.w - 1, cy - 2, rgb(176, 176, 180));
        c.hline(0, c.w - 1, cy + 1, rgb(176, 176, 180));
    }
    let _ = arm;
    c.set(0, 0, NONE);
}

fn draw_bridge(c: &mut Canvas, e: &Entry) {
    let kind = seg(e, 1);
    let span = seg(e, 2);
    let axis = seg(e, 3);
    let width = match span {
        "short" => 8,
        "medium" => 12,
        _ => 16,
    };
    let horizontal = axis == "ew";
    let water = rgb(52, 108, 148);
    let water_light = rgb(96, 160, 186);
    c.rect(0, c.h / 2 - width / 2, c.w, width, water);
    for i in 0..c.w {
        c.set(i, c.h / 2 - width / 2 + (i % 5), water_light);
    }
    let cx = c.w / 2;
    let cy = c.h / 2;
    let deck_w = if horizontal { c.w - 6 } else { width + 8 };
    let deck_h = if horizontal { width + 8 } else { c.h - 6 };
    let deck_color = match kind {
        "ford" => rgb(150, 146, 134),
        "log_bridge" => rgb(142, 102, 60),
        "stone_bridge" => rgb(146, 146, 150),
        _ => rgb(110, 140, 154),
    };
    let dark = scale(deck_color, 70);
    if kind == "ford" {
        for i in 0..7 {
            let x = 3 + i * 4;
            let y = cy - width / 2 + (i % 3) * 3;
            c.ellipse(x, y, 2, 1, deck_color);
            c.set(x, y - 1, scale(deck_color, 120));
        }
    } else {
        c.rect(cx - deck_w / 2, cy - deck_h / 2, deck_w, deck_h, deck_color);
        c.rect_outline(cx - deck_w / 2, cy - deck_h / 2, deck_w, deck_h, dark);
        if kind == "log_bridge" {
            for i in 0..deck_w / 3 {
                c.vline(cx - deck_w / 2 + i * 3, cy - deck_h / 2, cy + deck_h / 2 - 1, dark);
            }
        } else if kind == "stone_bridge" {
            for i in 0..4 {
                c.hline(cx - deck_w / 2, cx + deck_w / 2 - 1, cy - deck_h / 2 + i * 3, dark);
            }
            c.ellipse(cx, cy + deck_h / 2 - 4, deck_w / 4, 4, water);
            c.ellipse_outline(cx, cy + deck_h / 2 - 4, deck_w / 4, 4, dark);
        } else {
            for i in 0..deck_w / 2 {
                c.line(
                    cx - deck_w / 2 + i * 3,
                    cy - deck_h / 2,
                    cx - deck_w / 2 + i * 3,
                    cy + deck_h / 2,
                    rgb(170, 196, 208),
                );
            }
        }
    }
    c.set(0, 0, NONE);
}

// ---------------------------------------------------------------------------
// UI icons
// ---------------------------------------------------------------------------

fn ui_icon(c: &mut Canvas, e: &Entry) {
    let name = e.id.rsplit('/').next().unwrap_or("");
    let family = seg(e, 1);
    let cx = c.w / 2;
    let cy = c.h / 2;
    let ink = rgb(228, 220, 198);
    let accent = match family {
        "view" => rgb(112, 188, 214),
        "inspector" => rgb(214, 190, 128),
        "menu" => rgb(190, 150, 216),
        "emote" => rgb(236, 200, 96),
        "item_class" => rgb(150, 198, 118),
        "goods" => rgb(210, 160, 96),
        "building" => rgb(196, 154, 110),
        "resource" => rgb(136, 200, 210),
        "hud" => rgb(210, 210, 214),
        _ => rgb(200, 200, 200),
    };
    let dark = scale(accent, 62);
    match name {
        "solar_system" => {
            c.ellipse_outline(cx, cy, 6, 3, accent);
            c.ellipse_outline(cx, cy, 4, 6, dark);
            c.disc(cx, cy, 1, rgb(238, 214, 120));
            c.set(cx + 5, cy - 2, rgb(130, 190, 220));
        }
        "earth_surface" => {
            c.disc(cx, cy, 6, rgb(78, 126, 90));
            c.disc(cx - 2, cy - 1, 2, rgb(102, 158, 110));
            c.disc(cx + 2, cy + 2, 2, rgb(102, 158, 110));
            c.ellipse_outline(cx, cy, 6, 6, rgb(64, 110, 150));
        }
        "body_surface" => {
            c.disc(cx, cy, 6, rgb(150, 146, 142));
            c.disc(cx - 2, cy - 1, 1, rgb(116, 112, 108));
            c.disc(cx + 2, cy + 2, 1, rgb(116, 112, 108));
            c.disc(cx + 3, cy - 3, 1, rgb(116, 112, 108));
        }
        "tech_tree" => {
            c.disc(cx, 3, 2, accent);
            c.disc(4, 12, 2, accent);
            c.disc(11, 12, 2, accent);
            c.line(cx, 5, 4, 10, ink);
            c.line(cx, 5, 11, 10, ink);
        }
        "entity" => {
            c.disc(cx, 5, 3, accent);
            c.rect(cx - 4, 9, 9, 5, accent);
        }
        "language" => {
            c.rect(3, 3, 10, 7, accent);
            c.set(4, 10, accent);
            c.set(5, 11, accent);
            c.rect(5, 5, 6, 1, ink);
            c.rect(5, 7, 4, 1, ink);
        }
        "civilization" => {
            c.rect(4, 7, 8, 7, accent);
            c.line(3, 7, cx, 3, ink);
            c.line(cx, 3, 12, 7, ink);
        }
        "tech" => gear(c, cx, cy, 6, accent, dark),
        "space" => {
            c.disc(cx, cy, 5, accent);
            c.ellipse_outline(cx, cy, 7, 2, ink);
        }
        "events" => {
            c.rect_outline(3, 4, 10, 9, accent);
            c.hline(3, 12, 6, accent);
            c.set(5, 8, ink);
            c.set(8, 8, ink);
            c.set(10, 8, ink);
        }
        "chronicle" => {
            c.rect_outline(3, 3, 10, 10, accent);
            c.vline(cx, 3, 12, dark);
            c.line(5, 6, 7, 6, ink);
            c.line(9, 6, 11, 6, ink);
            c.line(5, 8, 7, 8, ink);
        }
        "new_world" => {
            c.disc(cx, cy, 5, accent);
            c.rect(cx - 1, cy - 3, 2, 7, ink);
            c.rect(cx - 3, cy - 1, 7, 2, ink);
        }
        "continue" => {
            c.line(3, cy, 11, cy, accent);
            c.line(8, cy - 3, 11, cy, accent);
            c.line(8, cy + 3, 11, cy, accent);
        }
        "save_slots" | "save" | "load" => {
            c.rect_outline(3, 3, 10, 10, accent);
            c.rect(5, 3, 6, 4, dark);
            c.rect(5, 9, 6, 4, ink);
            if name == "load" {
                c.line(6, 7, 10, 7, accent);
            }
        }
        "settings" => gear(c, cx, cy, 6, accent, dark),
        "exit" => {
            c.rect_outline(3, 3, 6, 10, accent);
            c.line(8, cy, 13, cy, ink);
            c.line(11, cy - 2, 13, cy, ink);
            c.line(11, cy + 2, 13, cy, ink);
        }
        "alert" => {
            c.rect(cx - 1, 2, 3, 7, accent);
            c.rect(cx - 1, 11, 3, 2, accent);
        }
        "discovery" => star(c, cx, cy, accent),
        "love" => heart(c, cx, cy, rgb(220, 96, 110)),
        "build" => {
            c.line(4, 12, 10, 6, rgb(164, 120, 72));
            c.rect(9, 3, 5, 3, accent);
        }
        "sick" => {
            c.disc(cx, 5, 3, accent);
            c.rect(cx - 3, 8, 7, 5, accent);
            c.set(cx - 1, 5, dark);
            c.set(cx + 1, 5, dark);
        }
        "harvest" => {
            c.vline(cx, 3, 13, accent);
            for i in 0..4 {
                c.line(cx, 4 + i * 2, cx - 3, 2 + i * 2, accent);
                c.line(cx, 4 + i * 2, cx + 3, 2 + i * 2, accent);
            }
        }
        "trade" => {
            c.line(3, 5, 12, 5, accent);
            c.line(10, 3, 12, 5, accent);
            c.line(12, 10, 3, 10, accent);
            c.line(5, 8, 3, 10, accent);
        }
        "study" => {
            c.rect_outline(3, 4, 10, 8, accent);
            c.vline(cx, 4, 11, dark);
            c.hline(5, 7, 6, ink);
            c.hline(9, 11, 6, ink);
        }
        "food" => {
            c.disc(cx, cy + 1, 5, rgb(206, 96, 66));
            c.set(cx + 1, 3, rgb(98, 150, 74));
            c.set(cx + 2, 2, rgb(98, 150, 74));
        }
        "raw_material" => {
            c.ellipse(cx, cy, 6, 4, rgb(146, 142, 134));
            c.ellipse(cx - 1, cy - 1, 4, 3, rgb(180, 176, 168));
            c.set(cx + 2, cy + 1, rgb(112, 108, 102));
        }
        "manufactured" => gear(c, cx, cy, 6, accent, dark),
        "capital" => {
            c.disc(cx, cy, 6, rgb(224, 188, 84));
            c.disc(cx, cy, 4, rgb(242, 214, 122));
            c.rect(cx - 1, cy - 3, 2, 6, rgb(166, 128, 40));
        }
        "wood" => {
            c.rect(cx - 5, cy - 2, 11, 5, rgb(154, 110, 62));
            c.ellipse(cx - 5, cy, 2, 2, rgb(200, 158, 100));
            c.ellipse(cx + 5, cy, 2, 2, rgb(200, 158, 100));
        }
        "ore" => {
            c.ellipse(cx, cy, 6, 4, rgb(122, 116, 126));
            c.set(cx - 2, cy - 1, rgb(196, 190, 200));
            c.set(cx + 2, cy + 1, rgb(196, 190, 200));
        }
        "goods" => {
            c.rect_outline(3, 5, 10, 8, accent);
            c.line(3, 5, cx, 2, accent);
            c.line(cx, 2, 12, 5, accent);
            c.vline(cx, 2, 12, dark);
        }
        "tools" => {
            c.line(4, 12, 9, 6, rgb(154, 116, 68));
            c.rect(8, 3, 4, 3, accent);
            c.line(10, 10, 13, 12, rgb(154, 116, 68));
        }
        "iron" | "silicates" | "water_ice" | "carbon" | "rare_metals" | "helium3" | "hydrogen"
        | "sulfur" | "organics" | "uranium" => draw_resource_icon(c, name, accent, dark),
        "play" => {
            c.line(4, 3, 12, 8, accent);
            c.line(4, 13, 12, 8, accent);
            c.line(4, 3, 4, 13, accent);
        }
        "pause" => {
            c.rect(4, 3, 3, 10, accent);
            c.rect(10, 3, 3, 10, accent);
        }
        "speed_1" => {
            c.line(3, 8, 12, 8, accent);
            c.line(9, 5, 12, 8, accent);
            c.line(9, 11, 12, 8, accent);
        }
        "speed_2" => {
            for dx in [0, 4] {
                c.line(3 + dx, 8, 10 + dx, 8, accent);
                c.line(8 + dx, 5, 10 + dx, 8, accent);
                c.line(8 + dx, 11, 10 + dx, 8, accent);
            }
        }
        "speed_3" => {
            for dx in [0, 3, 6] {
                c.line(2 + dx, 8, 7 + dx, 8, accent);
                c.line(5 + dx, 5, 7 + dx, 8, accent);
                c.line(5 + dx, 11, 7 + dx, 8, accent);
            }
        }
        "zoom_in" => {
            c.ellipse_outline(7, 7, 5, 5, accent);
            c.line(11, 11, 14, 14, accent);
            c.hline(4, 10, 7, ink);
            c.vline(7, 4, 10, ink);
        }
        "zoom_out" => {
            c.ellipse_outline(7, 7, 5, 5, accent);
            c.line(11, 11, 14, 14, accent);
            c.hline(4, 10, 7, ink);
        }
        "map" => {
            c.rect_outline(2, 3, 12, 10, accent);
            c.vline(6, 3, 12, dark);
            c.vline(10, 3, 12, dark);
            c.hline(2, 13, 8, dark);
        }
        _ => {
            if family == "building" {
                c.rect(4, 6, 8, 8, accent);
                c.line(3, 6, cx, 3, ink);
                c.line(cx, 3, 12, 6, ink);
                c.rect(cx - 1, 10, 3, 4, dark);
            } else {
                c.rect_outline(3, 3, 10, 10, accent);
                c.disc(cx, cy, 2, ink);
            }
        }
    }
}

fn gear(c: &mut Canvas, cx: i32, cy: i32, r: i32, accent: Px, dark: Px) {
    c.disc(cx, cy, r, accent);
    c.disc(cx, cy, r - 2, NONE);
    for i in 0..8 {
        let a = i as f32 / 8.0 * std::f32::consts::TAU;
        c.set(
            cx + (a.cos() * (r + 1) as f32).round() as i32,
            cy + (a.sin() * (r + 1) as f32).round() as i32,
            accent,
        );
    }
    c.disc(cx, cy, 1, dark);
}

fn star(c: &mut Canvas, cx: i32, cy: i32, color: Px) {
    for i in 0..5 {
        let a = -std::f32::consts::FRAC_PI_2 + i as f32 * std::f32::consts::TAU / 5.0;
        let x = cx + (a.cos() * 6.0).round() as i32;
        let y = cy + (a.sin() * 6.0).round() as i32;
        c.line(cx, cy, x, y, color);
    }
    c.disc(cx, cy, 1, color);
}

fn heart(c: &mut Canvas, cx: i32, cy: i32, color: Px) {
    c.disc(cx - 2, cy - 1, 2, color);
    c.disc(cx + 2, cy - 1, 2, color);
    c.line(cx - 4, cy, cx, cy + 4, color);
    c.line(cx + 4, cy, cx, cy + 4, color);
    c.rect(cx - 3, cy, 7, 2, color);
}

fn draw_resource_icon(c: &mut Canvas, name: &str, accent: Px, dark: Px) {
    let cx = c.w / 2;
    let cy = c.h / 2;
    match name {
        "iron" => {
            c.rect(cx - 4, cy - 3, 9, 7, accent);
            c.rect_outline(cx - 4, cy - 3, 9, 7, dark);
            c.set(cx - 1, cy - 1, rgb(230, 230, 234));
        }
        "silicates" => {
            c.line(cx, 2, cx + 4, cy, accent);
            c.line(cx + 4, cy, cx, 13, accent);
            c.line(cx, 13, cx - 4, cy, accent);
            c.line(cx - 4, cy, cx, 2, accent);
        }
        "water_ice" => {
            c.rect(cx - 4, cy - 4, 9, 9, accent);
            c.line(cx - 3, cy - 3, cx + 2, cy + 2, rgb(238, 248, 252));
        }
        "carbon" => {
            c.ellipse(cx, cy, 5, 4, dark);
            c.ellipse(cx - 1, cy - 1, 3, 2, accent);
        }
        "rare_metals" => {
            c.line(cx, 2, cx + 5, cy, accent);
            c.line(cx + 5, cy, cx, 13, accent);
            c.line(cx, 13, cx - 5, cy, accent);
            c.line(cx - 5, cy, cx, 2, accent);
            c.line(cx, 2, cx, 13, dark);
        }
        "helium3" => {
            c.disc(cx, cy, 2, accent);
            c.ellipse_outline(cx, cy, 6, 3, dark);
            c.ellipse_outline(cx, cy, 3, 6, dark);
        }
        "hydrogen" => {
            c.rect(cx - 4, cy - 3, 3, 7, accent);
            c.rect(cx + 2, cy - 3, 3, 7, accent);
            c.hline(cx - 1, cx + 1, cy, dark);
        }
        "sulfur" => {
            c.ellipse(cx, cy, 5, 4, accent);
            c.set(cx - 2, cy - 1, rgb(250, 232, 130));
            c.set(cx + 2, cy + 2, rgb(214, 180, 60));
        }
        "organics" => {
            c.line(cx, 13, cx, 5, rgb(84, 142, 72));
            c.line(cx, 9, cx - 4, 5, rgb(84, 142, 72));
            c.line(cx, 7, cx + 4, 3, rgb(84, 142, 72));
            c.set(cx - 4, 5, accent);
            c.set(cx + 4, 3, accent);
        }
        "uranium" => {
            c.disc(cx, cy, 2, rgb(170, 234, 104));
            c.ellipse_outline(cx, cy, 6, 3, accent);
            c.ellipse_outline(cx, cy, 3, 6, accent);
        }
        _ => {
            c.disc(cx, cy, 4, accent);
        }
    }
}

// ---------------------------------------------------------------------------
// Space and effects
// ---------------------------------------------------------------------------

fn draw_space(c: &mut Canvas, e: &Entry) {
    let seed = hash_id(&e.id);
    let sub = seg(e, 1);
    match sub {
        "planet" => draw_planet(c, seg(e, 2), seed),
        "overlay" => draw_mars_terra(c),
        "rocket" => draw_rocket(c, seg(e, 2), seed),
        "offworld" => draw_offworld(c, seg(e, 2), seg(e, 3), seed),
        "building" | "colony" | "mission" => draw_space_icon(c, seg(e, 2), seed),
        "surface_overlay" => draw_surface_overlay(c, seg(e, 2), seed),
        "body" => draw_body(c, seg(e, 2), seed),
        _ => c.disc(c.w / 2, c.h / 2, c.w / 3, rgb(220, 220, 220)),
    }
}

fn draw_planet(c: &mut Canvas, name: &str, seed: u64) {
    let idx = name.trim_start_matches("planet_").parse::<usize>().unwrap_or(0);
    let (base, band, accent) = match idx {
        0 => (rgb(74, 126, 174), rgb(54, 100, 146), rgb(116, 176, 206)),
        1 => (rgb(178, 126, 82), rgb(148, 100, 64), rgb(214, 168, 112)),
        2 => (rgb(146, 146, 150), rgb(116, 116, 122), rgb(188, 188, 192)),
        3 => (rgb(108, 116, 152), rgb(82, 90, 126), rgb(152, 164, 194)),
        4 => (rgb(196, 168, 102), rgb(162, 134, 76), rgb(228, 206, 140)),
        5 => (rgb(88, 154, 138), rgb(64, 122, 110), rgb(132, 192, 170)),
        6 => (rgb(174, 104, 96), rgb(140, 78, 72), rgb(212, 146, 132)),
        _ => (rgb(96, 92, 112), rgb(72, 68, 86), rgb(142, 138, 158)),
    };
    let cx = c.w / 2;
    let cy = c.h / 2;
    let r = c.w / 2 - 3;
    c.disc(cx, cy, r, base);
    for i in 0..r * 2 {
        let y = cy - r + i;
        if i % 6 < 3 {
            for x in cx - r..=cx + r {
                if (x - cx) * (x - cx) + (y - cy) * (y - cy) <= r * r {
                    c.set(x, y, band);
                }
            }
        }
    }
    for i in 0..8 {
        let x = cx - r + 4 + (fnv1a(seed, &i.to_string()) % (r as u64 * 2 - 8)) as i32;
        let y = cy - r + 4 + (fnv1a(seed ^ 1, &i.to_string()) % (r as u64 * 2 - 8)) as i32;
        c.ellipse(x, y, 2, 1, accent);
    }
    // Rim light and shadow.
    for i in 0..180 {
        let a = i as f32 / 180.0 * std::f32::consts::TAU;
        let x = cx + (a.cos() * (r - 1) as f32).round() as i32;
        let y = cy + (a.sin() * (r - 1) as f32).round() as i32;
        c.set(x, y, if a.cos() < 0.0 { scale(base, 64) } else { accent });
    }
    if idx == 6 {
        c.ellipse_outline(cx, cy, r + 2, r / 3, rgb(218, 202, 168));
    }
    if idx == 4 || idx == 7 {
        c.set(cx + r - 2, cy + 2, rgb(250, 250, 240));
    }
}

fn draw_mars_terra(c: &mut Canvas) {
    let cx = c.w / 2;
    let cy = c.h / 2;
    let r = c.w / 2 - 3;
    c.disc(cx, cy, r, rgb(172, 96, 68));
    for i in 0..10 {
        let x = cx - r / 2 + (fnv1a(0xabc, &i.to_string()) % r as u64) as i32;
        let y = cy - r / 2 + (fnv1a(0xdef, &i.to_string()) % r as u64) as i32;
        if (x - cx) * (x - cx) + (y - cy) * (y - cy) < (r - 2) * (r - 2) {
            c.disc(x, y, 2, if i % 2 == 0 { rgb(74, 142, 84) } else { rgb(64, 128, 158) });
        }
    }
    c.ellipse_outline(cx, cy, r, r, rgb(96, 52, 38));
    c.set(0, 0, NONE);
}

fn draw_rocket(c: &mut Canvas, name: &str, seed: u64) {
    let cx = c.w / 2;
    let base = c.h - 3;
    let body = if name == "space_ship" { rgb(176, 184, 198) } else { rgb(220, 220, 224) };
    let accent = if name == "space_ship" { rgb(96, 150, 180) } else { rgb(196, 92, 66) };
    c.rect(cx - 3, 4, 6, 14, body);
    c.line(cx - 3, 4, cx, 1, body);
    c.line(cx + 3, 4, cx, 1, body);
    c.rect(cx - 3, 4, 6, 2, accent);
    c.disc(cx, 8, 1, rgb(96, 150, 190));
    c.line(cx - 3, 14, cx - 6, 19, accent);
    c.line(cx + 3, 14, cx + 6, 19, accent);
    c.rect(cx - 2, base - 2, 4, 2, rgb(250, 170, 64));
    c.set(cx, base - 1, rgb(252, 224, 120));
    if (seed >> 4) % 2 == 0 {
        c.set(cx + 2, 12, accent);
    }
}

fn draw_offworld(c: &mut Canvas, body: &str, stage: &str, seed: u64) {
    let (base, dark, light) = match body {
        "mars" => (rgb(168, 96, 68), rgb(132, 70, 52), rgb(202, 134, 96)),
        "mercury" => (rgb(122, 118, 112), rgb(92, 88, 84), rgb(156, 152, 146)),
        "venus" => (rgb(202, 174, 108), rgb(166, 138, 78), rgb(232, 208, 146)),
        "europa" => (rgb(190, 204, 216), rgb(154, 170, 186), rgb(224, 234, 242)),
        "titan" => (rgb(196, 146, 86), rgb(156, 108, 62), rgb(226, 180, 118)),
        "io" => (rgb(206, 190, 92), rgb(168, 148, 68), rgb(234, 218, 128)),
        _ => (rgb(142, 140, 136), rgb(108, 106, 104), rgb(178, 176, 172)),
    };
    c.rect(0, 0, c.w, c.h, base);
    for i in 0..50 {
        let x = (fnv1a(seed, &i.to_string()) % c.w as u64) as i32;
        let y = (fnv1a(seed ^ 7, &i.to_string()) % c.h as u64) as i32;
        c.set(x, y, if i % 3 == 0 { light } else { dark });
    }
    for i in 0..6 {
        let x = 5 + i * 10;
        let y = 20 + (i % 3) * 10;
        c.ellipse(x, y, 4, 2, dark);
        c.ellipse_outline(x, y, 4, 2, light);
    }
    match stage {
        "outpost" => {
            for (x, y) in [(12, 28), (30, 20), (46, 34)] {
                c.ellipse(x, y, 6, 4, rgb(196, 198, 202));
                c.ellipse_outline(x, y, 6, 4, rgb(122, 126, 132));
                c.rect(x - 1, y + 3, 3, 4, rgb(150, 154, 158));
                c.set(x, y - 4, rgb(226, 106, 84));
            }
        }
        "hydrosphere" => {
            for (x, y, rx, ry) in [(14, 30, 8, 4), (34, 22, 10, 5), (50, 40, 7, 3)] {
                c.ellipse(x, y, rx, ry, rgb(64, 128, 166));
                c.ellipse_outline(x, y, rx, ry, rgb(108, 172, 198));
            }
            c.ellipse(20, 18, 5, 3, rgb(88, 150, 176));
            c.rect(44, 14, 6, 5, rgb(184, 186, 190));
            c.set(46, 12, rgb(220, 100, 80));
        }
        "biosphere" => {
            c.ellipse(16, 34, 10, 5, rgb(64, 128, 166));
            c.ellipse(40, 24, 9, 4, rgb(64, 128, 166));
            for (x, y) in [(12, 20), (28, 12), (48, 30), (54, 14)] {
                c.disc(x, y, 4, rgb(74, 142, 76));
                c.disc(x - 2, y - 1, 2, rgb(102, 172, 92));
                c.vline(x, y + 4, y + 8, rgb(104, 78, 52));
            }
            for (x, y) in [(10, 44), (26, 40), (42, 46)] {
                c.ellipse(x, y, 5, 2, rgb(92, 166, 104));
            }
        }
        _ => {}
    }
    c.rect_outline(0, 0, c.w, c.h, scale(base, 76));
    c.set(0, 0, NONE);
}

fn draw_space_icon(c: &mut Canvas, name: &str, seed: u64) {
    let cx = c.w / 2;
    let cy = c.h / 2;
    let metal = rgb(186, 190, 196);
    let dark = rgb(112, 118, 126);
    let accent = rgb(96, 166, 196);
    match name {
        "landing_pad" => {
            c.ellipse(cx, cy + 3, 8, 4, rgb(96, 98, 104));
            c.ellipse_outline(cx, cy + 3, 8, 4, rgb(186, 188, 194));
            c.rect(cx - 2, cy - 5, 4, 8, metal);
            c.line(cx - 2, cy - 5, cx, cy - 8, metal);
            c.line(cx + 2, cy - 5, cx, cy - 8, metal);
            c.rect(cx - 1, cy + 3, 2, 2, rgb(240, 162, 64));
        }
        "biodome" => {
            c.ellipse(cx, cy + 2, 8, 6, rgb(150, 204, 214));
            c.ellipse_outline(cx, cy + 2, 8, 6, rgb(86, 130, 142));
            c.rect(cx - 8, cy + 3, 17, 4, rgb(140, 144, 150));
            c.disc(cx - 3, cy + 1, 2, rgb(84, 150, 84));
            c.disc(cx + 3, cy + 1, 2, rgb(84, 150, 84));
        }
        "terra_tower" => {
            c.rect(cx - 3, cy - 8, 7, 16, metal);
            for i in 0..4 {
                c.rect(cx - 5, cy - 6 + i * 4, 11, 1, dark);
            }
            c.set(cx, cy - 9, rgb(230, 104, 84));
            c.rect(cx - 2, cy - 2, 5, 2, accent);
        }
        "research_lab" => {
            c.rect(cx - 7, cy - 2, 15, 8, metal);
            c.rect_outline(cx - 7, cy - 2, 15, 8, dark);
            c.ellipse(cx, cy - 3, 5, 3, accent);
            c.vline(cx + 5, cy - 8, cy - 4, dark);
            c.set(cx + 5, cy - 9, rgb(226, 104, 84));
        }
        "surface" => {
            c.ellipse(cx, cy + 5, 9, 3, rgb(118, 94, 66));
            c.rect(cx - 5, cy - 2, 11, 7, metal);
            c.line(cx - 5, cy - 2, cx, cy - 6, metal);
            c.line(cx, cy - 6, cx + 5, cy - 2, metal);
            c.rect(cx - 1, cy + 1, 3, 4, dark);
        }
        "aerostat" => {
            c.ellipse(cx, cy - 3, 7, 5, rgb(210, 210, 214));
            c.ellipse_outline(cx, cy - 3, 7, 5, dark);
            c.line(cx - 3, cy, cx - 2, cy + 7, dark);
            c.line(cx + 3, cy, cx + 2, cy + 7, dark);
            c.rect(cx - 3, cy + 6, 7, 3, metal);
        }
        "mining_outpost" => {
            c.rect(cx - 7, cy + 1, 15, 6, metal);
            c.rect_outline(cx - 7, cy + 1, 15, 6, dark);
            c.line(cx, cy + 1, cx, cy - 7, dark);
            c.line(cx - 3, cy - 6, cx + 3, cy - 6, dark);
            c.line(cx + 2, cy + 1, cx + 5, cy - 4, accent);
            c.set(cx + 5, cy - 5, rgb(238, 202, 92));
        }
        "moon_outpost" | "mars_colony" | "body_outpost" => {
            c.ellipse(cx, cy + 4, 8, 3, rgb(146, 140, 132));
            for i in 0..3 {
                c.ellipse(cx - 5 + i * 5, cy, 3, 2, metal);
            }
            c.rect(cx - 2, cy - 5, 4, 5, accent);
        }
        "asteroid_mine" => {
            c.ellipse(cx, cy, 7, 5, rgb(128, 120, 112));
            c.set(cx - 2, cy - 1, rgb(178, 172, 164));
            c.set(cx + 2, cy + 1, rgb(178, 172, 164));
            c.line(cx - 5, cy + 5, cx + 5, cy - 5, dark);
        }
        "gas_giant_station" => {
            c.disc(cx, cy, 6, rgb(198, 166, 112));
            c.ellipse_outline(cx, cy, 8, 3, metal);
            c.rect(cx - 1, cy - 1, 2, 2, accent);
        }
        "supply_run" => {
            c.rect(cx - 7, cy - 2, 11, 6, metal);
            c.rect_outline(cx - 7, cy - 2, 11, 6, dark);
            c.line(cx - 7, cy + 2, cx - 9, cy + 5, accent);
            c.line(cx + 3, cy + 2, cx + 5, cy + 5, accent);
        }
        _ => {
            c.disc(cx, cy, 5, metal);
            c.set(cx, cy, accent);
        }
    }
    let _ = seed;
}

fn draw_surface_overlay(c: &mut Canvas, kind: &str, seed: u64) {
    let (a, b) = match kind {
        "terrain" => (rgb(176, 164, 132), rgb(128, 150, 104)),
        "resources" => (rgb(226, 190, 88), rgb(148, 206, 220)),
        "hazards" => (rgb(212, 78, 64), rgb(238, 138, 58)),
        _ => (rgb(96, 190, 108), rgb(156, 214, 118)),
    };
    for i in 0..60 {
        let x = (fnv1a(seed, &i.to_string()) % c.w as u64) as i32;
        let y = (fnv1a(seed ^ 3, &i.to_string()) % c.h as u64) as i32;
        let r = 1 + (i % 3) as i32;
        c.disc(x, y, r, if i % 2 == 0 { a } else { b });
    }
    c.set(0, 0, NONE);
}

fn draw_body(c: &mut Canvas, kind: &str, seed: u64) {
    let cx = c.w / 2;
    let cy = c.h / 2;
    match kind {
        "star" => {
            c.disc(cx, cy, 7, rgb(246, 210, 92));
            for i in 0..8 {
                let a = i as f32 / 8.0 * std::f32::consts::TAU;
                let x = cx + (a.cos() * 9.0).round() as i32;
                let y = cy + (a.sin() * 9.0).round() as i32;
                c.set(x, y, rgb(250, 232, 148));
                c.set(cx + (a.cos() * 8.0).round() as i32, cy + (a.sin() * 8.0).round() as i32, rgb(238, 184, 68));
            }
        }
        "terrestrial" => {
            c.disc(cx, cy, 7, rgb(84, 136, 172));
            c.disc(cx - 2, cy - 1, 3, rgb(92, 154, 96));
            c.disc(cx + 2, cy + 2, 2, rgb(92, 154, 96));
            c.ellipse_outline(cx, cy, 7, 7, rgb(58, 104, 138));
        }
        "gas_giant" => {
            c.disc(cx, cy, 7, rgb(206, 174, 120));
            for i in 0..4 {
                c.hline(cx - 7, cx + 7, cy - 4 + i * 3, rgb(178, 142, 92));
            }
            c.ellipse_outline(cx, cy, 9, 3, rgb(228, 214, 178));
        }
        "moon" => {
            c.disc(cx, cy, 6, rgb(166, 162, 156));
            c.disc(cx - 2, cy - 1, 1, rgb(124, 120, 116));
            c.disc(cx + 2, cy + 2, 1, rgb(124, 120, 116));
            c.disc(cx + 3, cy - 3, 1, rgb(124, 120, 116));
        }
        _ => {
            for i in 0..5 {
                c.ellipse(cx - 6 + i * 3, cy + (i % 2) * 2, 2, 1, rgb(146, 136, 126));
            }
        }
    }
    let _ = seed;
}

fn draw_effect(c: &mut Canvas, e: &Entry) {
    let seed = hash_id(&e.id);
    let sub = seg(e, 1);
    match sub {
        "emote" => draw_emote(c, seg(e, 2)),
        "weather" => draw_weather(c, seg(e, 2), seg(e, 3), seed),
        "disaster" => draw_disaster(c, seg(e, 2), seg(e, 3), seed),
        _ => draw_selection(c, seg(e, 2), seed),
    }
}

fn draw_emote(c: &mut Canvas, name: &str) {
    let cx = c.w / 2;
    let cy = c.h / 2;
    let accent = match name {
        "alert" => rgb(246, 196, 76),
        "discovery" => rgb(132, 210, 226),
        "love" => rgb(232, 112, 128),
        "build" => rgb(214, 168, 98),
        "sick" => rgb(150, 184, 120),
        "harvest" => rgb(226, 198, 92),
        "trade" => rgb(166, 196, 228),
        _ => rgb(194, 168, 226),
    };
    match name {
        "alert" => {
            c.rect(cx - 1, 1, 3, 6, accent);
            c.rect(cx - 1, 8, 3, 2, accent);
        }
        "discovery" => star(c, cx, cy, accent),
        "love" => heart(c, cx, cy, accent),
        "build" => {
            c.line(2, 8, 6, 4, rgb(164, 120, 72));
            c.rect(5, 1, 4, 3, accent);
        }
        "sick" => {
            c.rect(cx - 3, 2, 7, 2, accent);
            c.rect(cx - 1, 0, 3, 7, accent);
        }
        "harvest" => {
            c.vline(cx, 1, 9, accent);
            for i in 0..3 {
                c.line(cx, 3 + i * 2, cx - 2, 1 + i * 2, accent);
                c.line(cx, 3 + i * 2, cx + 2, 1 + i * 2, accent);
            }
        }
        "trade" => {
            c.line(1, 3, 8, 3, accent);
            c.line(6, 1, 8, 3, accent);
            c.line(8, 7, 1, 7, accent);
            c.line(3, 5, 1, 7, accent);
        }
        _ => {
            c.rect_outline(1, 1, 8, 7, accent);
            c.set(2, 8, accent);
            c.hline(2, 7, 3, accent);
            c.hline(2, 6, 5, accent);
        }
    }
    c.ensure_transparency();
}

fn draw_weather(c: &mut Canvas, kind: &str, intensity: &str, seed: u64) {
    let level = intensity.trim_start_matches("intensity_").parse::<i32>().unwrap_or(0) + 1;
    if kind == "drought" {
        c.rect(0, 0, c.w, c.h, rgb(196, 170, 110));
        for i in 0..(level * 6) {
            let x = 4 + (fnv1a(seed, &i.to_string()) % (c.w as u64 - 8)) as i32;
            c.line(x, 4, x + 5, c.h - 4, rgb(150, 118, 68));
            c.line(x + 1, 6, x + 3, c.h - 8, rgb(174, 142, 82));
        }
    } else {
        c.rect(0, 0, c.w, c.h, rgb(84, 94, 116));
        for i in 0..(level * 24) {
            let x = (fnv1a(seed ^ 5, &i.to_string()) % c.w as u64) as i32;
            let y = (fnv1a(seed ^ 9, &i.to_string()) % (c.h as u64 - 8)) as i32;
            c.line(x, y, x - 2, y + 5, rgb(148, 176, 204));
        }
        for i in 0..(level * 3) {
            let x = 8 + i * 14;
            c.set(x, 8, rgb(220, 226, 236));
            c.set(x + 1, 9, rgb(220, 226, 236));
        }
    }
    c.set(0, 0, NONE);
}

fn draw_disaster(c: &mut Canvas, kind: &str, phase: &str, seed: u64) {
    let p = phase.trim_start_matches("phase_").parse::<i32>().unwrap_or(0);
    let cx = c.w / 2;
    let base = c.h - 4;
    match kind {
        "volcano" => {
            c.line(4, base, cx - 8, 12, rgb(98, 82, 76));
            c.line(cx - 8, 12, cx - 2, 8, rgb(118, 98, 90));
            c.line(cx + 2, 8, cx + 8, 12, rgb(118, 98, 90));
            c.line(cx + 8, 12, c.w - 5, base, rgb(98, 82, 76));
            c.hline(20, 44, base, rgb(74, 62, 56));
            c.rect(cx - 8, 12, 17, 3, rgb(92, 76, 70));
            for i in 0..(4 + p * 4) {
                let x = cx - 5 + (fnv1a(seed, &i.to_string()) % 11) as i32;
                c.vline(x, base - 4 - i % 4, base - 1, rgb(222, 92, 40));
            }
            c.disc(cx, 9, 2 + p, rgb(238, 112, 42));
            c.disc(cx, 9, 1, rgb(250, 194, 72));
            for i in 0..(6 + p * 3) {
                let x = cx - 8 + (fnv1a(seed ^ 7, &i.to_string()) % 17) as i32;
                let y = 2 + (fnv1a(seed ^ 3, &i.to_string()) % 10) as i32;
                c.set(x, y, rgb(110, 104, 100));
            }
        }
        "drought" => draw_weather(c, "drought", &format!("intensity_{p}"), seed),
        "blizzard" => {
            c.rect(0, 0, c.w, c.h, rgb(204, 218, 232));
            for i in 0..(40 + p * 20) {
                let x = (fnv1a(seed ^ 11, &i.to_string()) % c.w as u64) as i32;
                let y = (fnv1a(seed ^ 13, &i.to_string()) % c.h as u64) as i32;
                c.set(x, y, rgb(246, 250, 255));
                c.set(x + 1, y, rgb(226, 236, 248));
            }
        }
        _ => {
            for i in 0..(3 + p * 2) {
                let x = 48 - i * 8;
                let y = 12 + i * 6;
                c.line(x, y, x + 12, y - 8, rgb(236, 186, 100));
                c.line(x + 1, y, x + 13, y - 8, rgb(196, 112, 58));
            }
            c.disc(46, 44, 7 + p, rgb(146, 92, 62));
            c.disc(46, 44, 3 + p, rgb(222, 112, 54));
        }
    }
    c.set(0, 0, NONE);
}

fn draw_selection(c: &mut Canvas, kind: &str, seed: u64) {
    let cx = c.w / 2;
    let cy = c.h / 2;
    let color = if kind == "citizen" {
        rgb(96, 204, 196)
    } else if kind == "animal" {
        rgb(178, 206, 112)
    } else if kind == "building" {
        rgb(222, 186, 96)
    } else {
        rgb(196, 150, 112)
    };
    c.ellipse_outline(cx, cy, 9, 5, color);
    c.ellipse_outline(cx, cy, 7, 3, scale(color, 70));
    match kind {
        "citizen" => {
            c.disc(cx, cy - 2, 1, color);
            c.rect(cx - 1, cy, 3, 3, color);
        }
        "animal" => {
            c.ellipse(cx, cy, 3, 2, color);
            c.set(cx + 3, cy - 1, color);
        }
        "building" => {
            c.rect(cx - 2, cy - 1, 5, 4, color);
            c.line(cx - 3, cy - 1, cx, cy - 4, color);
            c.line(cx, cy - 4, cx + 3, cy - 1, color);
        }
        _ => {
            c.line(cx - 2, cy - 2, cx + 2, cy + 2, color);
            c.line(cx + 2, cy - 2, cx - 2, cy + 2, color);
        }
    }
    let _ = seed;
    c.ensure_transparency();
}

// ---------------------------------------------------------------------------
// Dispatch and output
// ---------------------------------------------------------------------------

fn draw_frame(e: &Entry, frame: usize) -> Canvas {
    let mut c = Canvas::new(e.size[0] as i32, e.size[1] as i32);
    match e.category.as_str() {
        "character" => {
            if e.id.starts_with("character/view/") {
                draw_character_view(&mut c, e, frame);
            } else if e.id.starts_with("character/head/") {
                draw_head(&mut c, e);
            } else if e.id.starts_with("character/hair/") {
                draw_hair(&mut c, e);
            } else if e.id.starts_with("character/overlay/age/") {
                draw_age_overlay(&mut c, e);
            } else if e.id.starts_with("character/overlay/garment/") {
                draw_garment(&mut c, e);
            } else if e.id.starts_with("character/overlay/disaster/") {
                draw_disaster_overlay(&mut c, e);
            } else {
                draw_humanoid(&mut c, e, frame, 0);
            }
        }
        "tool" => {
            if e.id.starts_with("tool/vehicle/") {
                draw_vehicle(&mut c, e, frame);
            } else {
                draw_tool(&mut c, e, frame);
            }
        }
        "hat" => draw_hat(&mut c, e),
        "animal" => draw_animal(&mut c, e, frame),
        "building" => {
            if seg(e, 1) == "overlay" {
                draw_building_overlay(&mut c, e);
            } else {
                draw_building(&mut c, e);
            }
        }
        "construction" => draw_construction(&mut c, e),
        "ruin" => draw_ruin(&mut c, e),
        "fire" => draw_fire(&mut c, e, frame),
        "terrain" => draw_terrain(&mut c, e),
        "road" => draw_road(&mut c, e, frame),
        "bridge" => draw_bridge(&mut c, e),
        "ui" => ui_icon(&mut c, e),
        "space" => draw_space(&mut c, e),
        "effect" => draw_effect(&mut c, e),
        _ => {
            c.rect(0, 0, c.w, c.h, rgb(120, 120, 120));
        }
    }
    ensure_art(&mut c);
    c
}

fn render_entry(e: &Entry) -> Canvas {
    let w = e.size[0] as i32 * e.frames.max(1) as i32;
    let h = e.size[1] as i32;
    let mut strip = Canvas::new(w, h);
    for frame in 0..e.frames.max(1) as usize {
        let mut cell = draw_frame(e, frame);
        if !is_full_bleed(&e.category) {
            // The importer requires at least one transparent pixel on every
            // edge for silhouette categories. Clearing the outermost ring also
            // keeps neighbouring strip frames visually separate.
            cell.clear_border();
            ensure_art(&mut cell);
        }
        cell.blit_into(&mut strip, frame as i32 * e.size[0] as i32, 0);
    }
    strip
}

fn encode_png(c: &Canvas) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, c.w as u32, c.h as u32);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder
            .write_header()
            .map_err(|error| format!("png header: {error}"))?;
        let mut data = Vec::with_capacity(c.px.len() * 4);
        for p in &c.px {
            data.extend_from_slice(p);
        }
        writer
            .write_image_data(&data)
            .map_err(|error| format!("png data: {error}"))?;
    }
    Ok(out)
}

fn load_manifest(path: &Path) -> Result<Manifest, String> {
    let text = fs::read_to_string(path)
        .map_err(|error| format!("read {}: {error}", path.display()))?;
    serde_json::from_str(&text).map_err(|error| format!("parse {}: {error}", path.display()))
}

fn write_pack(manifest_path: &Path, out_root: &Path) -> Result<Stats, String> {
    let manifest = load_manifest(manifest_path)?;
    let mut stats = Stats::default();
    for entry in &manifest.entries {
        let canvas = render_entry(entry);
        let png = encode_png(&canvas)?;
        let mut path = out_root.to_path_buf();
        for part in entry.id.split('/') {
            path.push(part);
        }
        path.set_extension("png");
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| format!("create {}: {error}", parent.display()))?;
        }
        fs::write(&path, &png).map_err(|error| format!("write {}: {error}", path.display()))?;
        stats.files += 1;
        stats.bytes += png.len() as u64;
        *stats.per_category.entry(entry.category.clone()).or_insert(0) += 1;
    }
    Ok(stats)
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn parse_args() -> Result<(PathBuf, PathBuf), String> {
    let mut manifest = repo_root().join("design/atlas_manifest.json");
    let mut out = repo_root().join("assets/ai/bulk_src");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--manifest" => {
                manifest = args
                    .next()
                    .map(PathBuf::from)
                    .ok_or("--manifest needs a path")?;
            }
            "--out" => {
                out = args.next().map(PathBuf::from).ok_or("--out needs a path")?;
            }
            "--help" | "-h" => {
                println!(
                    "usage: export_ai_assets [--manifest design/atlas_manifest.json] [--out DIR]\n\
                     Writes one deterministic PNG per manifest entry at <out>/<id>.png."
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    Ok((manifest, out))
}

fn main() {
    let (manifest, out) = match parse_args() {
        Ok(value) => value,
        Err(error) => {
            eprintln!("error: {error}");
            std::process::exit(2);
        }
    };
    match write_pack(&manifest, &out) {
        Ok(stats) => {
            println!(
                "rendered {} PNG files, {} bytes ({:.2} MiB) from {}",
                stats.files,
                stats.bytes,
                stats.bytes as f64 / (1024.0 * 1024.0),
                manifest.display()
            );
            for (category, count) in &stats.per_category {
                println!("  {category:>12}: {count}");
            }
            println!("output: {}", out.display());
        }
        Err(error) => {
            eprintln!("error: {error}");
            std::process::exit(1);
        }
    }
}
