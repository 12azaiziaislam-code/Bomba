//! Procedural 16x16 UI icon atlas.
//!
//! Every icon is generated once at startup from deterministic pixel geometry:
//! transparent background, one-pixel dark outline and theme-coloured fills.
//! The stable ids match `design/atlas_manifest.json::ui_icons_planned`; the
//! families are also exposed through small key/name helpers so panels can map
//! simulation enums without hard-coding manifest strings in every call site.

// The public lookup helpers are exercised directly by the atlas tests and are
// kept available for panels that only need one family.
#![allow(dead_code)]

use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};

use super::pixel_sprites::{PixelCanvas, ReactionEmote};

pub const ICON_PX: usize = 16;

pub const VIEW_IDS: [&str; 4] = [
    "ui/view/solar_system",
    "ui/view/earth_surface",
    "ui/view/body_surface",
    "ui/view/tech_tree",
];

pub const INSPECTOR_IDS: [&str; 7] = [
    "ui/inspector/entity",
    "ui/inspector/language",
    "ui/inspector/civilization",
    "ui/inspector/tech",
    "ui/inspector/space",
    "ui/inspector/events",
    "ui/inspector/chronicle",
];

pub const MENU_IDS: [&str; 5] = [
    "ui/menu/new_world",
    "ui/menu/continue",
    "ui/menu/save_slots",
    "ui/menu/settings",
    "ui/menu/exit",
];

pub const EMOTE_IDS: [&str; 8] = [
    "ui/emote/alert",
    "ui/emote/discovery",
    "ui/emote/love",
    "ui/emote/build",
    "ui/emote/sick",
    "ui/emote/harvest",
    "ui/emote/trade",
    "ui/emote/study",
];

pub const ITEM_CLASS_IDS: [&str; 4] = [
    "ui/item_class/food",
    "ui/item_class/raw_material",
    "ui/item_class/manufactured",
    "ui/item_class/capital",
];

pub const GOODS_IDS: [&str; 5] = [
    "ui/goods/food",
    "ui/goods/wood",
    "ui/goods/ore",
    "ui/goods/goods",
    "ui/goods/tools",
];

pub const BUILDING_IDS: [&str; 12] = [
    "ui/building/hearth",
    "ui/building/hut",
    "ui/building/house",
    "ui/building/estate",
    "ui/building/farm_plot",
    "ui/building/barn",
    "ui/building/clinic",
    "ui/building/academy",
    "ui/building/workshop",
    "ui/building/lab",
    "ui/building/market",
    "ui/building/launchpad",
];

pub const RESOURCE_IDS: [&str; 10] = [
    "ui/resource/iron",
    "ui/resource/silicates",
    "ui/resource/water_ice",
    "ui/resource/carbon",
    "ui/resource/rare_metals",
    "ui/resource/helium3",
    "ui/resource/hydrogen",
    "ui/resource/sulfur",
    "ui/resource/organics",
    "ui/resource/uranium",
];

pub const HUD_IDS: [&str; 10] = [
    "ui/hud/play",
    "ui/hud/pause",
    "ui/hud/speed_1",
    "ui/hud/speed_2",
    "ui/hud/speed_3",
    "ui/hud/zoom_in",
    "ui/hud/zoom_out",
    "ui/hud/map",
    "ui/hud/save",
    "ui/hud/load",
];

/// All 65 manifest ids in atlas order.
pub const ICON_IDS: [&str; 65] = [
    "ui/view/solar_system",
    "ui/view/earth_surface",
    "ui/view/body_surface",
    "ui/view/tech_tree",
    "ui/inspector/entity",
    "ui/inspector/language",
    "ui/inspector/civilization",
    "ui/inspector/tech",
    "ui/inspector/space",
    "ui/inspector/events",
    "ui/inspector/chronicle",
    "ui/menu/new_world",
    "ui/menu/continue",
    "ui/menu/save_slots",
    "ui/menu/settings",
    "ui/menu/exit",
    "ui/emote/alert",
    "ui/emote/discovery",
    "ui/emote/love",
    "ui/emote/build",
    "ui/emote/sick",
    "ui/emote/harvest",
    "ui/emote/trade",
    "ui/emote/study",
    "ui/item_class/food",
    "ui/item_class/raw_material",
    "ui/item_class/manufactured",
    "ui/item_class/capital",
    "ui/goods/food",
    "ui/goods/wood",
    "ui/goods/ore",
    "ui/goods/goods",
    "ui/goods/tools",
    "ui/building/hearth",
    "ui/building/hut",
    "ui/building/house",
    "ui/building/estate",
    "ui/building/farm_plot",
    "ui/building/barn",
    "ui/building/clinic",
    "ui/building/academy",
    "ui/building/workshop",
    "ui/building/lab",
    "ui/building/market",
    "ui/building/launchpad",
    "ui/resource/iron",
    "ui/resource/silicates",
    "ui/resource/water_ice",
    "ui/resource/carbon",
    "ui/resource/rare_metals",
    "ui/resource/helium3",
    "ui/resource/hydrogen",
    "ui/resource/sulfur",
    "ui/resource/organics",
    "ui/resource/uranium",
    "ui/hud/play",
    "ui/hud/pause",
    "ui/hud/speed_1",
    "ui/hud/speed_2",
    "ui/hud/speed_3",
    "ui/hud/zoom_in",
    "ui/hud/zoom_out",
    "ui/hud/map",
    "ui/hud/save",
    "ui/hud/load",
];

/// Runtime owner of the 65 icon textures. Built once by `GenesisApp::new`.
pub struct IconAtlas {
    textures: std::collections::HashMap<&'static str, TextureHandle>,
}

impl IconAtlas {
    /// Generate and upload every icon. Deterministic across runs and machines.
    pub fn build(ctx: &egui::Context) -> Self {
        let mut textures = std::collections::HashMap::with_capacity(ICON_IDS.len());
        for &id in ICON_IDS.iter() {
            let image = render_icon(id).expect("manifest icon id must have a generator");
            let handle = ctx.load_texture(texture_name(id), image, TextureOptions::NEAREST);
            textures.insert(id, handle);
        }
        Self { textures }
    }

    /// Look up a texture by stable manifest id. Unknown ids return `None`, so
    /// callers keep their text/glyph fallback instead of drawing a wrong icon.
    pub fn icon(&self, id: &str) -> Option<TextureHandle> {
        self.textures.get(id).cloned()
    }

    /// Borrowed lookup for immediate-mode painting.
    pub fn icon_ref(&self, id: &str) -> Option<&TextureHandle> {
        self.textures.get(id)
    }

    pub fn contains(&self, id: &str) -> bool {
        self.textures.contains_key(id)
    }

    pub fn len(&self) -> usize {
        self.textures.len()
    }

    pub fn is_empty(&self) -> bool {
        self.textures.is_empty()
    }

    /// Texture dimensions, useful for layout and regression tests.
    pub fn texture_size(&self, id: &str) -> Option<[usize; 2]> {
        self.icon_ref(id).map(|tex| {
            let size = tex.size();
            [size[0], size[1]]
        })
    }
}

/// Render one icon to CPU pixels. Unknown ids return `None`.
pub fn render_icon(id: &str) -> Option<ColorImage> {
    let canvas = paint_icon(id)?;
    Some(ColorImage::from_rgba_unmultiplied(
        [canvas.w, canvas.h],
        &canvas.data,
    ))
}

/// Category prefix for a stable id.
pub fn category(id: &str) -> Option<&str> {
    let rest = id.strip_prefix("ui/")?;
    Some(rest.split('/').next().unwrap_or(rest))
}

pub fn goods_id(key: &str) -> Option<&'static str> {
    match key {
        "food" => Some("ui/goods/food"),
        "wood" => Some("ui/goods/wood"),
        "ore" => Some("ui/goods/ore"),
        "goods" => Some("ui/goods/goods"),
        "tools" => Some("ui/goods/tools"),
        _ => None,
    }
}

pub fn item_class_id(key: &str) -> Option<&'static str> {
    match key {
        "food" => Some("ui/item_class/food"),
        "raw_material" => Some("ui/item_class/raw_material"),
        "manufactured" => Some("ui/item_class/manufactured"),
        "capital" => Some("ui/item_class/capital"),
        _ => None,
    }
}

pub fn resource_id(name: &str) -> Option<&'static str> {
    match name {
        "Iron" => Some("ui/resource/iron"),
        "Silicates" => Some("ui/resource/silicates"),
        "Water Ice" => Some("ui/resource/water_ice"),
        "Carbon" => Some("ui/resource/carbon"),
        "Rare Metals" => Some("ui/resource/rare_metals"),
        "Helium-3" => Some("ui/resource/helium3"),
        "Hydrogen" => Some("ui/resource/hydrogen"),
        "Sulfur" => Some("ui/resource/sulfur"),
        "Organics" => Some("ui/resource/organics"),
        "Uranium" => Some("ui/resource/uranium"),
        _ => None,
    }
}

/// Exact ReactionEmote mapping for the eight emote ids. Emote art is
/// semantically shared with the world emotes; ids without a match are not
/// invented.
pub fn emote_reaction(id: &str) -> Option<ReactionEmote> {
    match id {
        "ui/emote/alert" => Some(ReactionEmote::Alert),
        "ui/emote/discovery" => Some(ReactionEmote::Discovery),
        "ui/emote/love" => Some(ReactionEmote::Love),
        "ui/emote/build" => Some(ReactionEmote::Build),
        "ui/emote/sick" => Some(ReactionEmote::Sick),
        "ui/emote/harvest" => Some(ReactionEmote::Harvest),
        "ui/emote/trade" => Some(ReactionEmote::Trade),
        "ui/emote/study" => Some(ReactionEmote::Study),
        _ => None,
    }
}

pub fn building_id(key: &str) -> Option<&'static str> {
    match key {
        "hearth" => Some("ui/building/hearth"),
        "hut" => Some("ui/building/hut"),
        "house" => Some("ui/building/house"),
        "estate" => Some("ui/building/estate"),
        "farm_plot" => Some("ui/building/farm_plot"),
        "barn" => Some("ui/building/barn"),
        "clinic" => Some("ui/building/clinic"),
        "academy" => Some("ui/building/academy"),
        "workshop" => Some("ui/building/workshop"),
        "lab" => Some("ui/building/lab"),
        "market" => Some("ui/building/market"),
        "launchpad" => Some("ui/building/launchpad"),
        _ => None,
    }
}

fn texture_name(id: &str) -> String {
    let mut name = String::with_capacity(id.len() + 9);
    name.push_str("ui_icon_");
    for ch in id.chars() {
        name.push(if ch == '/' { '_' } else { ch });
    }
    name
}

// ---------------------------------------------------------------------------
// Pixel palette (kept byte-exact with `theme` so the atlas reads consistently)
// ---------------------------------------------------------------------------

const INK: [u8; 4] = [7, 10, 18, 255];
const GOLD: [u8; 4] = [250, 209, 116, 255];
const GOLD_DIM: [u8; 4] = [188, 145, 64, 255];
const CYAN: [u8; 4] = [118, 214, 248, 255];
const CYAN_DIM: [u8; 4] = [54, 118, 150, 255];
const TEAL: [u8; 4] = [104, 229, 192, 255];
const GREEN: [u8; 4] = [122, 232, 158, 255];
const GREEN_DIM: [u8; 4] = [52, 138, 78, 255];
const BLUE: [u8; 4] = [118, 171, 244, 255];
const BLUE_DIM: [u8; 4] = [46, 88, 148, 255];
const VIOLET: [u8; 4] = [195, 152, 252, 255];
const AMBER: [u8; 4] = [244, 176, 88, 255];
const RED: [u8; 4] = [240, 120, 114, 255];
const WHITE: [u8; 4] = [242, 247, 255, 255];
const STEEL: [u8; 4] = [170, 184, 202, 255];
const STEEL_DIM: [u8; 4] = [96, 110, 132, 255];
const WOOD: [u8; 4] = [150, 104, 62, 255];
const WOOD_LIGHT: [u8; 4] = [199, 150, 94, 255];
const SOIL: [u8; 4] = [104, 74, 52, 255];
const LEAF: [u8; 4] = [108, 196, 104, 255];
const WATER: [u8; 4] = [80, 150, 224, 255];
const ICE: [u8; 4] = [170, 224, 250, 255];
const PINK: [u8; 4] = [242, 118, 166, 255];
const COAL: [u8; 4] = [58, 62, 74, 255];
const STONE: [u8; 4] = [138, 146, 162, 255];
const STONE_DIM: [u8; 4] = [86, 94, 110, 255];
const CLEAR: [u8; 4] = [0, 0, 0, 0];

// ---------------------------------------------------------------------------
// Drawing helpers
// ---------------------------------------------------------------------------

fn px(c: &mut PixelCanvas, x: i32, y: i32, col: [u8; 4]) {
    c.set(x, y, col);
}

fn rect(c: &mut PixelCanvas, x: i32, y: i32, w: i32, h: i32, col: [u8; 4]) {
    c.fill_rect(x, y, w, h, col);
}

fn hline(c: &mut PixelCanvas, x: i32, y: i32, w: i32, col: [u8; 4]) {
    rect(c, x, y, w, 1, col);
}

fn vline(c: &mut PixelCanvas, x: i32, y: i32, h: i32, col: [u8; 4]) {
    rect(c, x, y, 1, h, col);
}

fn disc(c: &mut PixelCanvas, cx: i32, cy: i32, r: i32, col: [u8; 4]) {
    for y in (cy - r)..=(cy + r) {
        for x in (cx - r)..=(cx + r) {
            let dx = x - cx;
            let dy = y - cy;
            if dx * dx + dy * dy <= r * r {
                px(c, x, y, col);
            }
        }
    }
}

fn clear_disc(c: &mut PixelCanvas, cx: i32, cy: i32, r: i32) {
    disc(c, cx, cy, r, CLEAR);
}

fn ring(c: &mut PixelCanvas, cx: i32, cy: i32, r: i32, col: [u8; 4]) {
    let inner = (r - 1).max(0);
    for y in (cy - r)..=(cy + r) {
        for x in (cx - r)..=(cx + r) {
            let dx = x - cx;
            let dy = y - cy;
            let d = dx * dx + dy * dy;
            if d <= r * r && d > inner * inner {
                px(c, x, y, col);
            }
        }
    }
}

fn line(c: &mut PixelCanvas, mut x0: i32, mut y0: i32, x1: i32, y1: i32, col: [u8; 4]) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        px(c, x0, y0, col);
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = err * 2;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

fn thick_line(c: &mut PixelCanvas, x0: i32, y0: i32, x1: i32, y1: i32, col: [u8; 4]) {
    line(c, x0, y0, x1, y1, col);
    line(c, x0 + 1, y0, x1 + 1, y1, col);
}

/// Add a one-pixel dark outline around the opaque silhouette. Orthogonal
/// neighbours keep the border crisp instead of thickening diagonal corners.
fn outline(c: &mut PixelCanvas) {
    let src = c.data.clone();
    let w = c.w as i32;
    let h = c.h as i32;
    let opaque = |x: i32, y: i32| -> bool {
        if x < 0 || y < 0 || x >= w || y >= h {
            return false;
        }
        src[((y * w + x) as usize) * 4 + 3] != 0
    };
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) as usize) * 4;
            if src[i + 3] != 0 {
                continue;
            }
            if opaque(x - 1, y) || opaque(x + 1, y) || opaque(x, y - 1) || opaque(x, y + 1) {
                c.data[i..i + 4].copy_from_slice(&INK);
            }
        }
    }
}

fn chevron(c: &mut PixelCanvas, x: i32, y: i32, col: [u8; 4]) {
    line(c, x, y, x + 3, y + 4, col);
    line(c, x + 3, y + 4, x, y + 8, col);
    line(c, x + 1, y, x + 4, y + 4, col);
    line(c, x + 4, y + 4, x + 1, y + 8, col);
}

fn little_house(c: &mut PixelCanvas, wall: [u8; 4], roof: [u8; 4], wide: bool) {
    let left = if wide { 2 } else { 3 };
    let right = if wide { 13 } else { 12 };
    // Roof rows taper into a ridge.
    hline(c, 7, 3, 2, roof);
    hline(c, 6, 4, 4, roof);
    hline(c, 5, 5, 6, roof);
    hline(c, 4, 6, 8, roof);
    hline(c, left, 7, right - left + 1, roof);
    rect(c, left, 7, right - left + 1, 6, wall);
    rect(c, left - 1, 12, right - left + 3, 1, STONE_DIM);
    // Door and one lit window.
    rect(c, 7, 9, 2, 4, INK);
    px(c, 5, 9, CYAN);
    px(c, 10, 9, CYAN);
}

fn flask(c: &mut PixelCanvas, liquid: [u8; 4], glass: [u8; 4]) {
    rect(c, 7, 2, 2, 4, glass);
    hline(c, 6, 2, 4, glass);
    disc(c, 8, 10, 4, glass);
    clear_disc(c, 8, 10, 2);
    disc(c, 8, 11, 2, liquid);
    px(c, 6, 8, WHITE);
    px(c, 5, 5, CYAN);
    px(c, 12, 4, CYAN);
}

// ---------------------------------------------------------------------------
// Icon painters
// ---------------------------------------------------------------------------

fn paint_icon(id: &str) -> Option<PixelCanvas> {
    let mut c = PixelCanvas::new(ICON_PX, ICON_PX);
    if let Some(emote) = emote_reaction(id) {
        paint_emote(&mut c, emote);
        outline(&mut c);
        return Some(c);
    }
    match id {
        // ---- Views -------------------------------------------------------
        "ui/view/solar_system" => {
            hline(&mut c, 2, 8, 12, CYAN_DIM);
            vline(&mut c, 8, 2, 12, CYAN_DIM);
            disc(&mut c, 8, 8, 3, GOLD);
            disc(&mut c, 8, 8, 1, AMBER);
            disc(&mut c, 12, 4, 1, BLUE);
            px(&mut c, 13, 3, WHITE);
            px(&mut c, 3, 12, CYAN);
            px(&mut c, 13, 12, CYAN);
        }
        "ui/view/earth_surface" => {
            disc(&mut c, 8, 8, 5, WATER);
            rect(&mut c, 5, 5, 3, 2, GREEN);
            px(&mut c, 4, 7, GREEN);
            rect(&mut c, 9, 9, 3, 2, GREEN_DIM);
            px(&mut c, 6, 11, LEAF);
            px(&mut c, 10, 5, LEAF);
            hline(&mut c, 6, 3, 4, ICE);
            px(&mut c, 5, 4, ICE);
            hline(&mut c, 6, 13, 4, ICE);
        }
        "ui/view/body_surface" => {
            disc(&mut c, 8, 8, 5, STONE);
            px(&mut c, 6, 6, STONE_DIM);
            px(&mut c, 10, 5, STONE_DIM);
            ring(&mut c, 6, 7, 1, STONE_DIM);
            ring(&mut c, 10, 10, 1, STONE_DIM);
            px(&mut c, 5, 10, WHITE);
            px(&mut c, 12, 7, STONE_DIM);
            px(&mut c, 8, 12, STONE_DIM);
        }
        "ui/view/tech_tree" => {
            line(&mut c, 8, 12, 4, 9, CYAN);
            line(&mut c, 8, 12, 12, 9, CYAN);
            line(&mut c, 4, 8, 3, 5, CYAN_DIM);
            line(&mut c, 4, 8, 8, 5, CYAN_DIM);
            line(&mut c, 12, 8, 8, 5, CYAN_DIM);
            line(&mut c, 12, 8, 13, 5, CYAN_DIM);
            disc(&mut c, 8, 12, 1, GOLD);
            disc(&mut c, 4, 9, 1, BLUE);
            disc(&mut c, 12, 9, 1, BLUE);
            disc(&mut c, 3, 4, 1, TEAL);
            disc(&mut c, 8, 4, 1, TEAL);
            disc(&mut c, 13, 4, 1, TEAL);
        }

        // ---- Inspector ---------------------------------------------------
        "ui/inspector/entity" => {
            disc(&mut c, 8, 5, 2, BLUE);
            rect(&mut c, 7, 7, 2, 2, BLUE_DIM);
            rect(&mut c, 5, 9, 6, 4, BLUE);
            rect(&mut c, 4, 10, 1, 3, BLUE_DIM);
            rect(&mut c, 11, 10, 1, 3, BLUE_DIM);
            hline(&mut c, 6, 9, 4, CYAN);
        }
        "ui/inspector/language" => {
            rect(&mut c, 2, 3, 12, 8, CYAN);
            px(&mut c, 5, 11, CYAN);
            px(&mut c, 4, 12, CYAN);
            px(&mut c, 4, 13, CYAN);
            hline(&mut c, 3, 4, 10, WHITE);
            hline(&mut c, 4, 6, 3, CYAN_DIM);
            hline(&mut c, 8, 6, 4, CYAN_DIM);
            hline(&mut c, 4, 8, 6, CYAN_DIM);
        }
        "ui/inspector/civilization" => {
            hline(&mut c, 7, 2, 2, GOLD);
            hline(&mut c, 6, 3, 4, GOLD);
            hline(&mut c, 5, 4, 6, GOLD);
            hline(&mut c, 3, 5, 10, GOLD);
            for x in [4, 7, 10] {
                vline(&mut c, x, 6, 6, GOLD_DIM);
                vline(&mut c, x + 1, 6, 6, GOLD);
            }
            rect(&mut c, 3, 12, 10, 2, GOLD);
            rect(&mut c, 6, 9, 4, 4, INK);
        }
        "ui/inspector/tech" => {
            rect(&mut c, 7, 1, 2, 3, GOLD);
            rect(&mut c, 7, 12, 2, 3, GOLD);
            rect(&mut c, 1, 7, 3, 2, GOLD);
            rect(&mut c, 12, 7, 3, 2, GOLD);
            disc(&mut c, 8, 8, 5, GOLD);
            clear_disc(&mut c, 8, 8, 2);
            disc(&mut c, 8, 8, 1, CYAN);
        }
        "ui/inspector/space" => {
            hline(&mut c, 7, 1, 2, WHITE);
            hline(&mut c, 6, 2, 4, WHITE);
            rect(&mut c, 6, 3, 4, 7, BLUE);
            rect(&mut c, 7, 3, 2, 1, CYAN);
            disc(&mut c, 8, 5, 1, CYAN);
            hline(&mut c, 4, 8, 2, RED);
            hline(&mut c, 10, 8, 2, RED);
            px(&mut c, 4, 9, RED);
            px(&mut c, 11, 9, RED);
            rect(&mut c, 7, 10, 2, 2, RED);
            px(&mut c, 7, 12, AMBER);
            px(&mut c, 8, 13, AMBER);
            px(&mut c, 7, 14, GOLD);
        }
        "ui/inspector/events" => {
            rect(&mut c, 3, 3, 10, 10, AMBER);
            hline(&mut c, 3, 3, 10, GOLD);
            hline(&mut c, 4, 2, 2, GOLD);
            hline(&mut c, 10, 2, 2, GOLD);
            rect(&mut c, 4, 5, 8, 7, WHITE);
            hline(&mut c, 4, 7, 8, AMBER);
            vline(&mut c, 7, 5, 7, AMBER);
            rect(&mut c, 9, 8, 2, 3, RED);
            px(&mut c, 9, 12, RED);
        }
        "ui/inspector/chronicle" => {
            rect(&mut c, 2, 2, 12, 12, BLUE_DIM);
            rect(&mut c, 3, 3, 5, 10, WHITE);
            rect(&mut c, 8, 3, 5, 10, WHITE);
            vline(&mut c, 7, 2, 12, GOLD);
            vline(&mut c, 8, 2, 12, GOLD_DIM);
            hline(&mut c, 4, 5, 3, BLUE);
            hline(&mut c, 4, 7, 3, BLUE);
            hline(&mut c, 9, 5, 3, BLUE);
            hline(&mut c, 9, 7, 3, BLUE);
            rect(&mut c, 10, 2, 1, 4, RED);
        }

        // ---- Menu --------------------------------------------------------
        "ui/menu/new_world" => {
            disc(&mut c, 7, 9, 5, BLUE);
            rect(&mut c, 4, 6, 3, 2, GREEN);
            px(&mut c, 3, 8, GREEN);
            rect(&mut c, 8, 10, 3, 2, GREEN_DIM);
            px(&mut c, 5, 12, LEAF);
            px(&mut c, 11, 6, LEAF);
            hline(&mut c, 13, 2, 2, GOLD);
            vline(&mut c, 13, 1, 1, GOLD);
            vline(&mut c, 13, 4, 1, GOLD);
            px(&mut c, 12, 3, GOLD);
            px(&mut c, 14, 3, GOLD);
        }
        "ui/menu/continue" => {
            disc(&mut c, 8, 8, 6, BLUE_DIM);
            disc(&mut c, 8, 8, 5, BLUE);
            for row in 0..9 {
                let half = if row <= 4 { row } else { 8 - row };
                hline(&mut c, 7 - half, 4 + row, half * 2 + 1, GREEN);
            }
            hline(&mut c, 4, 3, 8, CYAN_DIM);
        }
        "ui/menu/save_slots" => {
            rect(&mut c, 2, 2, 12, 4, GOLD);
            rect(&mut c, 2, 5, 12, 9, VIOLET);
            hline(&mut c, 3, 6, 10, CYAN_DIM);
            rect(&mut c, 4, 8, 8, 4, BLUE_DIM);
            hline(&mut c, 5, 9, 6, WHITE);
            hline(&mut c, 5, 11, 4, CYAN);
            px(&mut c, 11, 3, INK);
            px(&mut c, 4, 3, INK);
        }
        "ui/menu/settings" => {
            rect(&mut c, 7, 1, 2, 3, CYAN);
            rect(&mut c, 7, 12, 2, 3, CYAN);
            rect(&mut c, 1, 7, 3, 2, CYAN);
            rect(&mut c, 12, 7, 3, 2, CYAN);
            disc(&mut c, 8, 8, 5, CYAN);
            clear_disc(&mut c, 8, 8, 2);
            disc(&mut c, 8, 8, 1, BLUE);
        }
        "ui/menu/exit" => {
            rect(&mut c, 3, 2, 7, 12, BLUE_DIM);
            rect(&mut c, 4, 3, 5, 10, BLUE);
            rect(&mut c, 6, 6, 2, 2, GOLD);
            hline(&mut c, 9, 8, 4, RED);
            hline(&mut c, 11, 6, 2, RED);
            hline(&mut c, 11, 10, 2, RED);
            hline(&mut c, 10, 7, 2, RED);
            hline(&mut c, 10, 9, 2, RED);
        }

        // Emotes are generated up front from the exact ReactionEmote mapping
        // in `paint_emote`; they never reach this match.

        // ---- Item classes ------------------------------------------------
        "ui/item_class/food" => {
            disc(&mut c, 8, 9, 4, RED);
            hline(&mut c, 6, 5, 4, RED);
            rect(&mut c, 8, 3, 1, 3, WOOD);
            hline(&mut c, 9, 3, 3, LEAF);
            px(&mut c, 12, 2, GREEN);
            px(&mut c, 5, 7, WHITE);
        }
        "ui/item_class/raw_material" => {
            hline(&mut c, 6, 5, 4, STONE);
            hline(&mut c, 5, 6, 6, STONE);
            hline(&mut c, 4, 7, 8, STONE);
            hline(&mut c, 3, 8, 10, STONE_DIM);
            hline(&mut c, 3, 9, 10, STONE);
            hline(&mut c, 4, 10, 8, STONE_DIM);
            hline(&mut c, 5, 11, 6, STONE);
            px(&mut c, 6, 8, GOLD);
            px(&mut c, 10, 9, GOLD);
            px(&mut c, 8, 7, AMBER);
        }
        "ui/item_class/manufactured" => {
            disc(&mut c, 8, 8, 5, GOLD);
            clear_disc(&mut c, 8, 8, 2);
            hline(&mut c, 4, 4, 8, GOLD_DIM);
            rect(&mut c, 7, 2, 2, 2, GOLD);
            rect(&mut c, 7, 12, 2, 2, GOLD);
            rect(&mut c, 2, 7, 2, 2, GOLD);
            rect(&mut c, 12, 7, 2, 2, GOLD);
            disc(&mut c, 8, 8, 1, CYAN);
        }
        "ui/item_class/capital" => {
            disc(&mut c, 8, 8, 5, GOLD);
            ring(&mut c, 8, 8, 5, GOLD_DIM);
            ring(&mut c, 8, 8, 3, GOLD_DIM);
            vline(&mut c, 8, 4, 9, GOLD_DIM);
            hline(&mut c, 6, 6, 5, WHITE);
            px(&mut c, 5, 5, WHITE);
        }

        // ---- Goods -------------------------------------------------------
        "ui/goods/food" => {
            hline(&mut c, 5, 5, 6, WOOD_LIGHT);
            hline(&mut c, 4, 6, 8, AMBER);
            hline(&mut c, 3, 7, 10, AMBER);
            rect(&mut c, 3, 8, 10, 4, WOOD_LIGHT);
            hline(&mut c, 4, 12, 8, WOOD);
            hline(&mut c, 5, 9, 3, GOLD);
            hline(&mut c, 8, 10, 4, GOLD);
            px(&mut c, 4, 7, WHITE);
        }
        "ui/goods/wood" => {
            rect(&mut c, 2, 5, 11, 7, WOOD);
            hline(&mut c, 3, 6, 9, WOOD_LIGHT);
            hline(&mut c, 3, 10, 9, WOOD_LIGHT);
            disc(&mut c, 4, 8, 3, WOOD_LIGHT);
            ring(&mut c, 4, 8, 2, WOOD);
            px(&mut c, 4, 8, WOOD);
            px(&mut c, 12, 4, LEAF);
            px(&mut c, 13, 3, LEAF);
        }
        "ui/goods/ore" => {
            hline(&mut c, 6, 4, 4, STONE);
            hline(&mut c, 4, 5, 8, STONE);
            hline(&mut c, 3, 6, 10, STONE_DIM);
            hline(&mut c, 2, 7, 12, STONE);
            hline(&mut c, 2, 8, 12, STONE);
            hline(&mut c, 3, 9, 10, STONE_DIM);
            hline(&mut c, 4, 10, 8, STONE);
            px(&mut c, 5, 7, GOLD);
            px(&mut c, 8, 8, GOLD);
            px(&mut c, 10, 6, AMBER);
            px(&mut c, 6, 10, CYAN);
        }
        "ui/goods/goods" => {
            rect(&mut c, 2, 4, 12, 10, WOOD);
            rect(&mut c, 3, 5, 10, 8, WOOD_LIGHT);
            hline(&mut c, 2, 8, 12, WOOD);
            line(&mut c, 3, 5, 12, 12, WOOD);
            line(&mut c, 12, 5, 3, 12, WOOD);
            px(&mut c, 3, 5, STEEL);
            px(&mut c, 12, 5, STEEL);
            px(&mut c, 3, 12, STEEL);
            px(&mut c, 12, 12, STEEL);
        }
        "ui/goods/tools" => {
            line(&mut c, 4, 12, 10, 5, STEEL);
            thick_line(&mut c, 4, 12, 10, 5, STEEL);
            line(&mut c, 9, 2, 11, 2, STEEL_DIM);
            line(&mut c, 9, 3, 9, 4, STEEL_DIM);
            line(&mut c, 11, 3, 12, 4, STEEL_DIM);
            line(&mut c, 12, 4, 12, 6, STEEL_DIM);
            disc(&mut c, 5, 11, 2, STEEL_DIM);
            clear_disc(&mut c, 5, 11, 1);
            px(&mut c, 12, 2, GOLD);
        }

        // ---- Buildings ---------------------------------------------------
        "ui/building/hearth" => {
            rect(&mut c, 4, 12, 8, 2, STONE);
            hline(&mut c, 3, 13, 10, STONE_DIM);
            hline(&mut c, 7, 4, 2, RED);
            hline(&mut c, 6, 5, 4, RED);
            hline(&mut c, 5, 6, 6, RED);
            hline(&mut c, 5, 7, 6, AMBER);
            hline(&mut c, 6, 8, 4, AMBER);
            hline(&mut c, 6, 9, 4, GOLD);
            hline(&mut c, 7, 10, 2, GOLD);
            px(&mut c, 7, 6, GOLD);
            px(&mut c, 8, 5, AMBER);
        }
        "ui/building/hut" => {
            hline(&mut c, 6, 4, 4, WOOD_LIGHT);
            hline(&mut c, 5, 5, 6, WOOD_LIGHT);
            hline(&mut c, 4, 6, 8, AMBER);
            hline(&mut c, 3, 7, 10, AMBER);
            rect(&mut c, 3, 8, 10, 5, WOOD);
            rect(&mut c, 7, 9, 2, 4, INK);
            px(&mut c, 5, 9, GOLD);
            px(&mut c, 10, 9, GOLD);
        }
        "ui/building/house" => little_house(&mut c, AMBER, RED, false),
        "ui/building/estate" => little_house(&mut c, GOLD, BLUE, true),
        "ui/building/farm_plot" => {
            rect(&mut c, 2, 9, 12, 4, SOIL);
            hline(&mut c, 2, 9, 12, WOOD);
            for x in [4, 7, 10] {
                vline(&mut c, x, 5, 4, GREEN_DIM);
                px(&mut c, x - 1, 6, LEAF);
                px(&mut c, x + 1, 7, LEAF);
                px(&mut c, x, 4, GREEN);
            }
            hline(&mut c, 3, 12, 10, WOOD_LIGHT);
            px(&mut c, 3, 8, WOOD_LIGHT);
            px(&mut c, 12, 8, WOOD_LIGHT);
        }
        "ui/building/barn" => {
            hline(&mut c, 6, 2, 4, RED);
            hline(&mut c, 5, 3, 6, RED);
            hline(&mut c, 4, 4, 8, RED);
            hline(&mut c, 3, 5, 10, RED);
            hline(&mut c, 2, 6, 12, RED);
            rect(&mut c, 2, 7, 12, 6, RED);
            rect(&mut c, 5, 8, 6, 5, WHITE);
            line(&mut c, 5, 8, 10, 12, RED);
            line(&mut c, 10, 8, 5, 12, RED);
            hline(&mut c, 1, 12, 14, STONE_DIM);
        }
        "ui/building/clinic" => {
            little_house(&mut c, WHITE, CYAN, false);
            rect(&mut c, 7, 8, 2, 5, RED);
            rect(&mut c, 5, 10, 6, 2, RED);
            px(&mut c, 10, 4, RED);
        }
        "ui/building/academy" => {
            hline(&mut c, 7, 2, 2, GOLD);
            hline(&mut c, 5, 3, 6, GOLD);
            hline(&mut c, 4, 4, 8, GOLD);
            rect(&mut c, 3, 5, 10, 2, BLUE_DIM);
            for x in [4, 7, 10] {
                vline(&mut c, x, 7, 5, CYAN);
            }
            rect(&mut c, 2, 12, 12, 2, STONE);
            rect(&mut c, 6, 8, 4, 4, WHITE);
            vline(&mut c, 8, 8, 4, BLUE_DIM);
        }
        "ui/building/workshop" => {
            rect(&mut c, 3, 7, 10, 2, STEEL);
            hline(&mut c, 2, 8, 12, STEEL_DIM);
            rect(&mut c, 5, 9, 6, 1, STEEL_DIM);
            rect(&mut c, 4, 10, 8, 1, STEEL);
            rect(&mut c, 5, 11, 6, 2, STEEL_DIM);
            hline(&mut c, 4, 13, 8, INK);
            line(&mut c, 10, 2, 13, 5, WOOD);
            hline(&mut c, 9, 2, 3, STEEL);
            px(&mut c, 13, 2, GOLD);
        }
        "ui/building/lab" => flask(&mut c, GREEN, CYAN),
        "ui/building/market" => {
            for x in 2..14 {
                let stripe = if (x / 2) % 2 == 0 { RED } else { WHITE };
                vline(&mut c, x, 3, 4, stripe);
            }
            hline(&mut c, 2, 3, 12, GOLD_DIM);
            vline(&mut c, 3, 7, 6, WOOD);
            vline(&mut c, 12, 7, 6, WOOD);
            rect(&mut c, 3, 9, 10, 4, WOOD_LIGHT);
            hline(&mut c, 4, 10, 8, GOLD);
            px(&mut c, 5, 11, RED);
            px(&mut c, 8, 11, GREEN);
            px(&mut c, 11, 11, GOLD);
        }
        "ui/building/launchpad" => {
            rect(&mut c, 2, 12, 12, 2, STONE);
            hline(&mut c, 3, 11, 10, STONE_DIM);
            hline(&mut c, 7, 2, 2, WHITE);
            rect(&mut c, 6, 3, 4, 6, BLUE);
            disc(&mut c, 8, 5, 1, CYAN);
            hline(&mut c, 5, 8, 1, RED);
            hline(&mut c, 10, 8, 1, RED);
            px(&mut c, 7, 9, AMBER);
            px(&mut c, 8, 10, AMBER);
            px(&mut c, 7, 11, GOLD);
        }

        // ---- Planetary resources ----------------------------------------
        "ui/resource/iron" => {
            hline(&mut c, 5, 6, 6, STEEL);
            hline(&mut c, 4, 7, 8, STEEL);
            rect(&mut c, 3, 8, 10, 4, STEEL_DIM);
            hline(&mut c, 3, 11, 10, STEEL);
            hline(&mut c, 5, 7, 3, WHITE);
            px(&mut c, 11, 9, GOLD);
        }
        "ui/resource/silicates" => {
            hline(&mut c, 6, 3, 1, ICE);
            hline(&mut c, 5, 4, 3, CYAN);
            hline(&mut c, 4, 5, 5, CYAN);
            hline(&mut c, 4, 6, 5, CYAN_DIM);
            hline(&mut c, 3, 7, 7, CYAN);
            hline(&mut c, 3, 8, 7, CYAN_DIM);
            hline(&mut c, 2, 9, 9, CYAN);
            hline(&mut c, 2, 10, 9, CYAN_DIM);
            hline(&mut c, 3, 11, 7, CYAN);
            hline(&mut c, 10, 5, 2, VIOLET);
            hline(&mut c, 11, 6, 2, VIOLET);
            hline(&mut c, 10, 7, 3, VIOLET);
            px(&mut c, 5, 5, WHITE);
        }
        "ui/resource/water_ice" => {
            rect(&mut c, 3, 5, 10, 8, ICE);
            hline(&mut c, 4, 4, 8, ICE);
            hline(&mut c, 5, 3, 6, CYAN);
            hline(&mut c, 3, 5, 10, CYAN);
            rect(&mut c, 5, 7, 2, 2, WHITE);
            line(&mut c, 9, 6, 11, 10, CYAN_DIM);
            line(&mut c, 11, 6, 9, 10, CYAN_DIM);
            hline(&mut c, 4, 12, 8, BLUE_DIM);
        }
        "ui/resource/carbon" => {
            hline(&mut c, 6, 4, 4, COAL);
            hline(&mut c, 5, 5, 6, COAL);
            hline(&mut c, 4, 6, 8, COAL);
            hline(&mut c, 3, 7, 10, COAL);
            hline(&mut c, 3, 8, 10, COAL);
            hline(&mut c, 4, 9, 8, COAL);
            hline(&mut c, 5, 10, 6, COAL);
            hline(&mut c, 6, 11, 4, COAL);
            px(&mut c, 6, 6, STONE_DIM);
            px(&mut c, 9, 8, STONE_DIM);
            px(&mut c, 5, 9, STONE);
            px(&mut c, 10, 6, STONE_DIM);
        }
        "ui/resource/rare_metals" => {
            hline(&mut c, 8, 2, 1, VIOLET);
            hline(&mut c, 7, 3, 3, VIOLET);
            hline(&mut c, 6, 4, 5, VIOLET);
            hline(&mut c, 5, 5, 7, VIOLET);
            hline(&mut c, 4, 6, 9, VIOLET);
            hline(&mut c, 4, 7, 9, VIOLET);
            hline(&mut c, 5, 8, 7, VIOLET);
            hline(&mut c, 6, 9, 5, VIOLET);
            hline(&mut c, 7, 10, 3, VIOLET);
            hline(&mut c, 8, 11, 1, VIOLET);
            line(&mut c, 8, 3, 8, 10, PINK);
            line(&mut c, 5, 6, 10, 6, CYAN);
            px(&mut c, 6, 5, WHITE);
        }
        "ui/resource/helium3" => {
            disc(&mut c, 8, 8, 1, GOLD);
            ring(&mut c, 8, 8, 4, CYAN_DIM);
            line(&mut c, 3, 11, 13, 5, CYAN_DIM);
            line(&mut c, 3, 5, 13, 11, CYAN_DIM);
            put_dot(&mut c, 12, 5, TEAL);
            put_dot(&mut c, 4, 11, TEAL);
            put_dot(&mut c, 4, 5, BLUE);
            put_dot(&mut c, 12, 11, BLUE);
        }
        "ui/resource/hydrogen" => {
            disc(&mut c, 6, 7, 3, CYAN);
            disc(&mut c, 11, 10, 2, BLUE);
            disc(&mut c, 11, 4, 2, BLUE_DIM);
            px(&mut c, 5, 6, WHITE);
            px(&mut c, 10, 9, CYAN);
            px(&mut c, 12, 3, CYAN);
            px(&mut c, 4, 12, CYAN_DIM);
        }
        "ui/resource/sulfur" => {
            hline(&mut c, 6, 3, 1, GOLD);
            hline(&mut c, 5, 4, 3, GOLD);
            hline(&mut c, 4, 5, 5, AMBER);
            hline(&mut c, 3, 6, 7, GOLD);
            hline(&mut c, 2, 7, 9, GOLD);
            hline(&mut c, 2, 8, 9, AMBER);
            hline(&mut c, 3, 9, 7, GOLD);
            hline(&mut c, 4, 10, 5, GOLD);
            hline(&mut c, 5, 11, 3, AMBER);
            px(&mut c, 6, 5, WHITE);
            px(&mut c, 10, 7, GOLD_DIM);
        }
        "ui/resource/organics" => {
            line(&mut c, 8, 13, 8, 5, GREEN_DIM);
            line(&mut c, 5, 4, 11, 8, GREEN);
            line(&mut c, 11, 4, 5, 8, LEAF);
            hline(&mut c, 5, 4, 7, GREEN);
            hline(&mut c, 6, 8, 5, GREEN);
            hline(&mut c, 7, 10, 3, GREEN_DIM);
            line(&mut c, 8, 9, 6, 11, GREEN);
            line(&mut c, 8, 11, 10, 13, GREEN);
        }
        "ui/resource/uranium" => {
            disc(&mut c, 8, 8, 2, GREEN);
            disc(&mut c, 8, 8, 1, WHITE);
            disc(&mut c, 8, 3, 2, GREEN);
            disc(&mut c, 3, 11, 2, GREEN);
            disc(&mut c, 13, 11, 2, GREEN);
            px(&mut c, 6, 5, GREEN_DIM);
            px(&mut c, 5, 10, GREEN_DIM);
            px(&mut c, 11, 10, GREEN_DIM);
        }

        // ---- HUD ---------------------------------------------------------
        "ui/hud/play" => {
            for row in 0..9 {
                let half = if row <= 4 { row + 1 } else { 9 - row };
                hline(&mut c, 5, 4 + row, half, GREEN);
            }
            hline(&mut c, 5, 4, 1, LEAF);
        }
        "ui/hud/pause" => {
            rect(&mut c, 4, 3, 3, 10, AMBER);
            rect(&mut c, 9, 3, 3, 10, AMBER);
            hline(&mut c, 4, 3, 3, GOLD);
            hline(&mut c, 9, 3, 3, GOLD);
        }
        "ui/hud/speed_1" => chevron(&mut c, 5, 3, CYAN),
        "ui/hud/speed_2" => {
            chevron(&mut c, 3, 3, CYAN);
            chevron(&mut c, 8, 3, TEAL);
        }
        "ui/hud/speed_3" => {
            chevron(&mut c, 1, 3, CYAN);
            chevron(&mut c, 6, 3, TEAL);
            chevron(&mut c, 11, 3, GOLD);
        }
        "ui/hud/zoom_in" => {
            disc(&mut c, 7, 7, 4, STEEL);
            clear_disc(&mut c, 7, 7, 3);
            thick_line(&mut c, 10, 10, 13, 13, WOOD);
            hline(&mut c, 4, 7, 7, CYAN);
            vline(&mut c, 7, 4, 7, CYAN);
            px(&mut c, 5, 4, WHITE);
        }
        "ui/hud/zoom_out" => {
            disc(&mut c, 7, 7, 4, STEEL);
            clear_disc(&mut c, 7, 7, 3);
            thick_line(&mut c, 10, 10, 13, 13, WOOD);
            hline(&mut c, 4, 7, 7, CYAN);
            px(&mut c, 5, 4, WHITE);
        }
        "ui/hud/map" => {
            rect(&mut c, 2, 3, 4, 10, GREEN_DIM);
            rect(&mut c, 6, 3, 4, 10, TEAL);
            rect(&mut c, 10, 3, 4, 10, BLUE);
            hline(&mut c, 2, 3, 12, GOLD_DIM);
            hline(&mut c, 2, 12, 12, GOLD_DIM);
            line(&mut c, 5, 3, 6, 12, GOLD_DIM);
            line(&mut c, 9, 3, 10, 12, GOLD_DIM);
            line(&mut c, 4, 9, 7, 6, GOLD);
            px(&mut c, 8, 6, RED);
            px(&mut c, 9, 6, RED);
        }
        "ui/hud/save" => {
            rect(&mut c, 3, 3, 10, 10, BLUE);
            rect(&mut c, 5, 3, 6, 3, STEEL);
            rect(&mut c, 6, 4, 4, 1, INK);
            rect(&mut c, 5, 8, 6, 4, WHITE);
            hline(&mut c, 6, 9, 4, BLUE_DIM);
            hline(&mut c, 6, 11, 3, BLUE_DIM);
            px(&mut c, 11, 4, GOLD);
        }
        "ui/hud/load" => {
            rect(&mut c, 2, 4, 5, 2, GOLD_DIM);
            rect(&mut c, 2, 5, 12, 8, GOLD);
            rect(&mut c, 3, 6, 10, 2, AMBER);
            rect(&mut c, 3, 7, 10, 5, GOLD_DIM);
            vline(&mut c, 8, 8, 4, CYAN);
            line(&mut c, 8, 12, 6, 10, CYAN);
            line(&mut c, 8, 12, 10, 10, CYAN);
            hline(&mut c, 5, 12, 7, INK);
        }

        _ => return None,
    }

    outline(&mut c);
    Some(c)
}

fn put_dot(c: &mut PixelCanvas, x: i32, y: i32, col: [u8; 4]) {
    px(c, x, y, col);
    px(c, x + 1, y, col);
    px(c, x, y + 1, col);
    px(c, x + 1, y + 1, col);
}

/// Native 16x16 emote glyphs keyed by the exact world `ReactionEmote`.
/// The low-resolution 10x10 speech badges are not stretched here; each enum
/// whose id appears in the manifest gets a purpose-drawn HUD-sized glyph.
fn paint_emote(c: &mut PixelCanvas, emote: ReactionEmote) {
    match emote {
        ReactionEmote::None => {}
        ReactionEmote::Alert => {
            disc(c, 8, 7, 5, RED);
            px(c, 6, 12, RED);
            px(c, 5, 13, RED);
            px(c, 5, 14, RED);
            rect(c, 7, 3, 2, 5, WHITE);
            px(c, 7, 10, WHITE);
        }
        ReactionEmote::Discovery => {
            disc(c, 8, 6, 4, GOLD);
            rect(c, 6, 10, 4, 2, AMBER);
            rect(c, 7, 12, 2, 1, GOLD_DIM);
            hline(c, 2, 3, 2, CYAN);
            hline(c, 12, 3, 2, CYAN);
            hline(c, 1, 6, 2, CYAN);
            hline(c, 13, 6, 2, CYAN);
            px(c, 8, 5, WHITE);
            vline(c, 8, 6, 2, WHITE);
        }
        ReactionEmote::Love => {
            hline(c, 4, 3, 2, PINK);
            hline(c, 10, 3, 2, PINK);
            hline(c, 3, 4, 4, PINK);
            hline(c, 9, 4, 4, PINK);
            hline(c, 2, 5, 12, PINK);
            hline(c, 2, 6, 12, PINK);
            hline(c, 3, 7, 10, PINK);
            hline(c, 4, 8, 8, PINK);
            hline(c, 5, 9, 6, PINK);
            hline(c, 6, 10, 4, PINK);
            hline(c, 7, 11, 2, PINK);
            px(c, 4, 4, WHITE);
        }
        ReactionEmote::Build => {
            rect(c, 7, 2, 6, 3, STEEL);
            hline(c, 8, 3, 4, WHITE);
            line(c, 6, 12, 11, 5, WOOD);
            line(c, 7, 12, 12, 5, WOOD_LIGHT);
            px(c, 4, 12, GOLD);
            px(c, 3, 11, GOLD);
            px(c, 5, 13, GOLD);
        }
        ReactionEmote::Sick => {
            rect(c, 6, 2, 4, 11, GREEN);
            rect(c, 2, 5, 12, 4, GREEN);
            rect(c, 7, 3, 2, 9, WHITE);
            rect(c, 3, 6, 10, 2, WHITE);
            px(c, 7, 7, GREEN);
        }
        ReactionEmote::Harvest => {
            vline(c, 8, 4, 10, GOLD_DIM);
            for y in [4, 6, 8] {
                hline(c, 5, y, 3, GOLD);
                hline(c, 9, y, 3, GOLD);
                px(c, 4, y, AMBER);
                px(c, 12, y, AMBER);
            }
            line(c, 8, 12, 6, 14, LEAF);
            line(c, 8, 11, 10, 13, LEAF);
        }
        ReactionEmote::Trade => {
            hline(c, 2, 5, 11, CYAN);
            px(c, 10, 3, CYAN);
            px(c, 11, 4, CYAN);
            px(c, 10, 7, CYAN);
            px(c, 11, 6, CYAN);
            hline(c, 3, 11, 11, GREEN);
            px(c, 4, 9, GREEN);
            px(c, 5, 10, GREEN);
            px(c, 4, 13, GREEN);
            px(c, 5, 12, GREEN);
        }
        ReactionEmote::Study => {
            rect(c, 1, 4, 6, 8, BLUE);
            rect(c, 9, 4, 6, 8, BLUE);
            hline(c, 2, 5, 4, WHITE);
            hline(c, 10, 5, 4, WHITE);
            hline(c, 2, 7, 4, CYAN_DIM);
            hline(c, 10, 7, 4, CYAN_DIM);
            vline(c, 7, 3, 10, GOLD);
            vline(c, 8, 3, 10, GOLD_DIM);
            rect(c, 11, 2, 1, 4, RED);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::Color32;
    use std::collections::HashSet;

    #[test]
    fn manifest_ids_are_unique_and_complete() {
        assert_eq!(ICON_IDS.len(), 65);
        let unique: HashSet<&str> = ICON_IDS.iter().copied().collect();
        assert_eq!(unique.len(), 65, "icon ids must not repeat");
        let total = VIEW_IDS.len()
            + INSPECTOR_IDS.len()
            + MENU_IDS.len()
            + EMOTE_IDS.len()
            + ITEM_CLASS_IDS.len()
            + GOODS_IDS.len()
            + BUILDING_IDS.len()
            + RESOURCE_IDS.len()
            + HUD_IDS.len();
        assert_eq!(total, 65);
        for id in ICON_IDS {
            assert!(unique.contains(id));
        }
    }

    #[test]
    fn all_manifest_categories_have_the_planned_counts() {
        let counts = [
            ("view", 4),
            ("inspector", 7),
            ("menu", 5),
            ("emote", 8),
            ("item_class", 4),
            ("goods", 5),
            ("building", 12),
            ("resource", 10),
            ("hud", 10),
        ];
        for (category_name, expected) in counts {
            let found = ICON_IDS
                .iter()
                .filter(|id| category(id) == Some(category_name))
                .count();
            assert_eq!(found, expected, "category {category_name}");
        }
        assert_eq!(category("ui/view/solar_system"), Some("view"));
        assert_eq!(category("ui/unknown/nope"), Some("unknown"));
        assert_eq!(category("not-a-ui-id"), None);
    }

    #[test]
    fn every_icon_is_sixteen_pixels_with_non_empty_alpha() {
        for id in ICON_IDS {
            let image = render_icon(id).expect("every manifest id renders");
            assert_eq!(image.size, [ICON_PX, ICON_PX]);
            assert_eq!(image.pixels.len(), ICON_PX * ICON_PX);
            let transparent = image.pixels.iter().filter(|p| p.a() == 0).count();
            let opaque = image.pixels.iter().filter(|p| p.a() != 0).count();
            assert!(transparent > 20, "{id} should have transparent margin");
            assert!(opaque > 20, "{id} should draw a real glyph");
            // The generated layers are fully opaque or fully clear; the dark
            // outline never leaves half-transparent fringes.
            assert!(
                image.pixels.iter().all(|p| p.a() == 0 || p.a() == 255),
                "{id} has an antialiased pixel"
            );
        }
    }

    #[test]
    fn every_icon_has_a_dark_outline() {
        let ink = Color32::from_rgba_unmultiplied(INK[0], INK[1], INK[2], INK[3]);
        for id in ICON_IDS {
            let image = render_icon(id).expect("icon");
            assert!(
                image.pixels.iter().any(|p| *p == ink),
                "{id} should carry the 1px dark outline"
            );
        }
    }

    #[test]
    fn rendering_is_deterministic() {
        for id in ICON_IDS {
            let a = render_icon(id).expect("icon");
            let b = render_icon(id).expect("icon");
            assert_eq!(a.pixels, b.pixels, "{id} must not depend on time or RNG");
        }
    }

    #[test]
    fn atlas_lookup_covers_every_id_and_reports_sizes() {
        let ctx = egui::Context::default();
        let atlas = IconAtlas::build(&ctx);
        assert_eq!(atlas.len(), 65);
        for id in ICON_IDS {
            assert!(atlas.contains(id), "{id} missing from atlas");
            let tex = atlas.icon(id).expect("every id has a texture");
            assert_eq!(tex.size(), [ICON_PX, ICON_PX]);
            assert_eq!(atlas.texture_size(id), Some([ICON_PX, ICON_PX]));
        }
    }

    #[test]
    fn unknown_ids_fall_back_cleanly() {
        let ctx = egui::Context::default();
        let atlas = IconAtlas::build(&ctx);
        assert!(atlas.icon("ui/hud/does_not_exist").is_none());
        assert!(atlas.icon_ref("ui/goods/nope").is_none());
        assert!(render_icon("ui/menu/nope").is_none());
        // The UI uses `icon(id).map(...).unwrap_or(fallback_label)`; missing
        // textures must never panic or return a placeholder texture.
        let fallback = atlas
            .icon("ui/hud/does_not_exist")
            .map(|_| "icon")
            .unwrap_or("text");
        assert_eq!(fallback, "text");
    }

    #[test]
    fn geometry_and_theme_values_are_finite() {
        let px = ICON_PX as f32;
        assert!(px.is_finite() && px > 0.0);
        for id in ICON_IDS {
            let image = render_icon(id).expect("icon");
            let w = image.size[0] as f32;
            let h = image.size[1] as f32;
            assert!(w.is_finite() && h.is_finite());
            assert!((w - h).abs() < f32::EPSILON);
        }
        for color in [GOLD, CYAN, TEAL, GREEN, BLUE, VIOLET, AMBER, RED, WHITE] {
            assert!(color[3] == 255);
        }
    }

    #[test]
    fn emote_ids_map_exactly_to_reaction_emotes() {
        let pairs = [
            ("ui/emote/alert", ReactionEmote::Alert),
            ("ui/emote/discovery", ReactionEmote::Discovery),
            ("ui/emote/love", ReactionEmote::Love),
            ("ui/emote/build", ReactionEmote::Build),
            ("ui/emote/sick", ReactionEmote::Sick),
            ("ui/emote/harvest", ReactionEmote::Harvest),
            ("ui/emote/trade", ReactionEmote::Trade),
            ("ui/emote/study", ReactionEmote::Study),
        ];
        assert_eq!(pairs.len(), EMOTE_IDS.len());
        for (id, emote) in pairs {
            assert_eq!(emote_reaction(id), Some(emote), "{id}");
        }
        assert_eq!(emote_reaction("ui/emote/surprise"), None);
        assert_eq!(emote_reaction("ui/emote/idea"), None);
    }

    #[test]
    fn key_helpers_map_simulation_names() {
        assert_eq!(goods_id("food"), Some("ui/goods/food"));
        assert_eq!(goods_id("tools"), Some("ui/goods/tools"));
        assert_eq!(goods_id("silver"), None);
        assert_eq!(item_class_id("raw_material"), Some("ui/item_class/raw_material"));
        assert_eq!(resource_id("Water Ice"), Some("ui/resource/water_ice"));
        assert_eq!(resource_id("Helium-3"), Some("ui/resource/helium3"));
        assert_eq!(resource_id("Gold"), None);
        assert_eq!(building_id("farm_plot"), Some("ui/building/farm_plot"));
        assert_eq!(building_id("space_elevator"), None);
    }
}
