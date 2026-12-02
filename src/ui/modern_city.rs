//! Modern-era city art.
//!
//! The uploaded `assets/galletcity/galletcity.png` sheet contains the modern
//! city reference: concrete towers, brick mid-rises, glass offices, factories,
//! parks and the transit corridor. This module extracts the clean building
//! facades from that sheet and pairs them with small procedural factory/retail/
//! park lots. The renderer uses them only when a tribe has actually reached the
//! modern eras and has enough population to support urban density.
//!
//! Nothing here changes simulation state, save data or footprint authority.

use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, Sense, TextureHandle, TextureOptions, Ui, Vec2};
use std::f32::consts::TAU;

use crate::sim::civilization::BuildingKind;
use crate::sim::tech::TechEra;
use crate::ui::pixel_sprites::PixelCanvas;
use crate::ui::theme;

const GALLETCITY_PNG: &[u8] = include_bytes!("../../assets/galletcity/galletcity.png");
const GALLETCITY_CITY_Y: usize = 208;
const GALLETCITY_CITY_H: usize = 304;

/// Visual density of the modern city. Mid-rise concrete/brick appears first;
/// glass towers need a larger, computing-era population.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModernTier {
    Midrise,
    Highrise,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModernSkin {
    GlassTower,
    BrickTower,
    Office,
    Factory,
    Retail,
    Park,
}

/// Era and population gate. Engineering societies with at least 20 citizens
/// begin to look urban; a computing-era settlement of 50+ gets glass towers.
/// Small high-tech villages keep their earlier architecture.
pub fn modern_tier(era: TechEra, population: usize) -> Option<ModernTier> {
    if era < TechEra::Engineering || population < 20 {
        return None;
    }
    if era >= TechEra::Computing && population >= 50 {
        Some(ModernTier::Highrise)
    } else {
        Some(ModernTier::Midrise)
    }
}

/// Which modern facade belongs on an actual, completed building. Farms, barns
/// and launchpads keep their specialised silhouettes; the rest of the urban
/// fabric modernises with the tribe.
pub fn skin_for(kind: BuildingKind, era: TechEra, population: usize) -> Option<ModernSkin> {
    let tier = modern_tier(era, population)?;
    match kind {
        BuildingKind::Hearth => Some(ModernSkin::Park),
        BuildingKind::Hut | BuildingKind::House | BuildingKind::Estate => {
            Some(if tier == ModernTier::Highrise {
                ModernSkin::GlassTower
            } else {
                ModernSkin::BrickTower
            })
        }
        BuildingKind::Clinic | BuildingKind::Academy | BuildingKind::Lab => {
            Some(ModernSkin::Office)
        }
        BuildingKind::Workshop => Some(ModernSkin::Factory),
        BuildingKind::Market => Some(ModernSkin::Retail),
        BuildingKind::FarmPlot | BuildingKind::Barn | BuildingKind::Launchpad => None,
    }
}

/// Same selector with the renderer's completion gates. Unfinished or ruined
/// buildings keep their construction/ruin art; only standing, complete
/// structures receive a modern facade.
pub fn skin_for_completed(
    kind: BuildingKind,
    era: TechEra,
    population: usize,
    under_construction: bool,
    condition: f32,
) -> Option<ModernSkin> {
    if under_construction || condition <= 0.01 {
        return None;
    }
    skin_for(kind, era, population)
}

// ---------------------------------------------------------------------------
// Texture ownership
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct ModernArt {
    glass: TextureHandle,
    brick: TextureHandle,
    office: TextureHandle,
    factory: TextureHandle,
    retail: TextureHandle,
    park: TextureHandle,
    portrait: TextureHandle,
    portrait_size: Vec2,
}

impl ModernArt {
    pub fn get(ctx: &egui::Context) -> Self {
        let id = egui::Id::new("genesis_modern_city_art_v1");
        if let Some(found) = ctx.data(|d| d.get_temp::<Self>(id)) {
            return found;
        }
        let loaded = Self::load(ctx);
        ctx.data_mut(|d| d.insert_temp(id, loaded.clone()));
        loaded
    }

    fn load(ctx: &egui::Context) -> Self {
        let (sheet, _) = decode_png(GALLETCITY_PNG);
        // Clean facade crops from the reference sheet. They include the
        // building's own plinth/sidewalk, which reads as a modern lot.
        let glass = crop_image(&sheet, 64, 296, 42, 58);
        let brick = crop_image(&sheet, 32, 424, 44, 56);
        let office = crop_image(&sheet, 96, 424, 34, 56);
        let portrait = crop_image(&sheet, 0, GALLETCITY_CITY_Y, 512, GALLETCITY_CITY_H);

        let factory = make_factory_canvas(0x0FAC_7001).to_texture(ctx, "modern_factory");
        let retail = make_retail_canvas(0x0FAC_7002).to_texture(ctx, "modern_retail");
        let park = make_park_canvas(0x0FAC_7003).to_texture(ctx, "modern_park");

        Self {
            glass: ctx.load_texture("modern_glass_tower", glass, TextureOptions::NEAREST),
            brick: ctx.load_texture("modern_brick_tower", brick, TextureOptions::NEAREST),
            office: ctx.load_texture("modern_office", office, TextureOptions::NEAREST),
            factory,
            retail,
            park,
            portrait_size: Vec2::new(512.0, GALLETCITY_CITY_H as f32),
            portrait: ctx.load_texture("modern_city_portrait", portrait, TextureOptions::NEAREST),
        }
    }

    fn texture(&self, skin: ModernSkin) -> &TextureHandle {
        match skin {
            ModernSkin::GlassTower => &self.glass,
            ModernSkin::BrickTower => &self.brick,
            ModernSkin::Office => &self.office,
            ModernSkin::Factory => &self.factory,
            ModernSkin::Retail => &self.retail,
            ModernSkin::Park => &self.park,
        }
    }
}

fn decode_png(bytes: &[u8]) -> (ColorImage, Vec2) {
    let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    let mut reader = decoder
        .read_info()
        .expect("galletcity PNG must have a valid header");
    let mut buffer = vec![0; reader
        .output_buffer_size()
        .expect("galletcity PNG output size")];
    let info = reader
        .next_frame(&mut buffer)
        .expect("galletcity PNG must decode");
    assert_eq!(info.color_type, png::ColorType::Rgba);
    let size = [info.width as usize, info.height as usize];
    let image = ColorImage::from_rgba_unmultiplied(size, &buffer[..info.buffer_size()]);
    (
        image,
        Vec2::new(info.width as f32, info.height as f32),
    )
}

fn crop_image(src: &ColorImage, x: usize, y: usize, w: usize, h: usize) -> ColorImage {
    let mut pixels = Vec::with_capacity(w * h);
    for py in y..(y + h) {
        for px in x..(x + w) {
            let index = py * src.size[0] + px;
            pixels.push(src.pixels.get(index).copied().unwrap_or(Color32::TRANSPARENT));
        }
    }
    ColorImage {
        size: [w, h],
        pixels,
    }
}

// ---------------------------------------------------------------------------
// World drawing
// ---------------------------------------------------------------------------

/// Draw a modern skin on a completed building. Returns the destination rect so
/// the caller can keep its existing night/facade passes aligned.
pub fn draw_building_skin(
    painter: &egui::Painter,
    skin: ModernSkin,
    b_rect: Rect,
    ground: Rect,
    building_id: u32,
    night: f32,
    powered: bool,
    zoom: f32,
) -> Rect {
    let art = ModernArt::get(painter.ctx());
    let tex = art.texture(skin);

    if skin == ModernSkin::Park {
        let park = ground.shrink(ground.width() * 0.015);
        painter.rect_filled(
            park.translate(Vec2::new(1.0, 1.5)),
            2.0,
            Color32::from_black_alpha(55),
        );
        painter.image(tex.id(), park, full_uv(), Color32::WHITE);
        painter.rect_stroke(
            park,
            2.0,
            egui::Stroke::new(1.0, Color32::from_rgba_unmultiplied(235, 226, 198, 130)),
            egui::StrokeKind::Inside,
        );
        if night > 0.25 && powered {
            painter.circle_filled(
                park.center(),
                (park.width() * 0.08).max(1.0),
                Color32::from_rgba_unmultiplied(255, 210, 120, 120),
            );
        }
        return park;
    }

    let size = tex.size_vec2();
    let aspect = size.x / size.y.max(1.0);
    let max = Vec2::new(b_rect.width(), b_rect.height());
    let dest_size = if max.x / max.y.max(1.0) > aspect {
        Vec2::new(max.y * aspect, max.y)
    } else {
        Vec2::new(max.x, max.x / aspect)
    };
    let dest = Rect::from_min_max(
        Pos2::new(
            b_rect.center().x - dest_size.x * 0.5,
            b_rect.bottom() - dest_size.y,
        ),
        Pos2::new(
            b_rect.center().x + dest_size.x * 0.5,
            b_rect.bottom(),
        ),
    );

    // Concrete plinth at the foot of the lot.
    painter.rect_filled(
        Rect::from_min_size(
            Pos2::new(dest.left(), dest.bottom() - (dest.height() * 0.035).max(1.0)),
            Vec2::new(dest.width(), (dest.height() * 0.035).max(1.0)),
        ),
        0.0,
        Color32::from_rgba_unmultiplied(28, 30, 38, 190),
    );
    painter.image(tex.id(), dest, full_uv(), Color32::WHITE);

    // Night windows are deterministic and only appear when the building is
    // actually powered. They are an illumination overlay, not simulated rooms.
    // Far zoom keeps the texture clean and the draw count bounded.
    if zoom >= 6.0 && night > 0.15 && powered {
        draw_window_glow(painter, dest, building_id, night);
    }
    dest
}

fn draw_window_glow(painter: &egui::Painter, dest: Rect, building_id: u32, night: f32) {
    let cols = 3usize;
    let rows = 5usize;
    // Keep the glow on the facade, below the roof plant and above the plinth.
    let inner = Rect::from_min_max(
        Pos2::new(
            dest.left() + dest.width() * 0.14,
            dest.top() + dest.height() * 0.16,
        ),
        Pos2::new(
            dest.right() - dest.width() * 0.14,
            dest.bottom() - dest.height() * 0.10,
        ),
    );
    let cell_w = inner.width() / cols as f32;
    let cell_h = inner.height() / rows as f32;
    let lit = (night.clamp(0.0, 1.0) * 0.72).clamp(0.0, 0.72);
    for row in 0..rows {
        for col in 0..cols {
            let h = hash32(
                building_id
                    .wrapping_mul(0x9E37_79B9)
                    .wrapping_add((row as u32) * 131)
                    .wrapping_add(col as u32 * 17),
            );
            if (h & 0xFF) as f32 / 255.0 > lit {
                continue;
            }
            let win = Rect::from_min_size(
                Pos2::new(
                    inner.left() + col as f32 * cell_w + cell_w * 0.24,
                    inner.top() + row as f32 * cell_h + cell_h * 0.20,
                ),
                Vec2::new(
                    (cell_w * 0.42).max(1.0),
                    (cell_h * 0.34).max(1.0),
                ),
            );
            painter.rect_filled(
                win,
                0.0,
                Color32::from_rgba_unmultiplied(255, 214, 138, 105),
            );
        }
    }
}

fn full_uv() -> Rect {
    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0))
}

fn hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

// ---------------------------------------------------------------------------
// Inspector card
// ---------------------------------------------------------------------------

/// Compact reference card in the SOCIETY tab for a modern tribe. It shows the
/// authored city sheet that drives the in-world skins.
pub fn draw_city_card(ui: &mut Ui, era: TechEra, population: usize) {
    let Some(tier) = modern_tier(era, population) else {
        return;
    };
    let art = ModernArt::get(ui.ctx());
    ui.separator();
    theme::content_heading(ui, "Modern city fabric");
    let width = ui.available_width().clamp(150.0, 420.0);
    let height = width * art.portrait_size.y / art.portrait_size.x.max(1.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    ui.painter()
        .rect_filled(rect, 2.0, Color32::from_rgb(10, 15, 27));
    ui.painter()
        .image(art.portrait.id(), rect, full_uv(), Color32::WHITE);
    ui.painter().rect_stroke(
        rect,
        2.0,
        egui::Stroke::new(1.0, theme::STROKE),
        egui::StrokeKind::Inside,
    );
    theme::caption(
        ui,
        match tier {
            ModernTier::Midrise => {
                "Concrete and brick mid-rises replace the old town fabric. Parks and offices appear as the settlement modernises."
            }
            ModernTier::Highrise => {
                "Glass towers, offices, factories, retail frontage and green civic space now define the settlement skyline."
            }
        },
    );
    theme::caption(
        ui,
        "The reference sheet is the design source for the in-world modern facades; actual buildings, jobs and residents still come from the simulation.",
    );
}

// ---------------------------------------------------------------------------
// Procedural lots
// ---------------------------------------------------------------------------

fn make_factory_canvas(seed: u32) -> PixelCanvas {
    let mut c = PixelCanvas::new(64, 48);
    let pavement = rgba(198, 192, 174, 255);
    let pavement_dark = rgba(162, 158, 146, 255);
    let wall = rgba(112, 116, 124, 255);
    let wall_dark = rgba(74, 78, 88, 255);
    let roof = rgba(56, 60, 72, 255);
    let roof_hi = rgba(108, 112, 122, 255);
    let glass = rgba(52, 92, 120, 255);
    let glass_hi = rgba(116, 186, 206, 255);
    let orange = rgba(214, 92, 44, 255);
    let white = rgba(226, 222, 204, 255);

    c.fill_rect(0, 38, 64, 10, pavement);
    c.hline(0, 63, 38, pavement_dark);
    c.fill_rect(3, 12, 58, 27, wall);
    c.fill_rect(3, 12, 58, 2, roof_hi);
    c.fill_rect(3, 36, 58, 3, wall_dark);
    // Sawtooth roof monitors.
    for i in 0..4 {
        let x = 5 + i * 14;
        c.fill_rect(x, 7, 11, 5, roof);
        c.hline(x, x + 10, 7, roof_hi);
        c.fill_rect(x + 9, 8, 2, 4, wall_dark);
        c.fill_rect(x + 2, 9, 6, 2, glass);
        c.set(x + 3, 9, glass_hi);
    }
    // Window bands.
    for row in 0..3 {
        let y = 16 + row * 6;
        for col in 0..8 {
            let x = 6 + col * 7;
            c.fill_rect(x, y, 4, 2, if (hash32(seed ^ ((row * 8 + col) as u32)) & 3) == 0 {
                glass_hi
            } else {
                glass
            });
        }
    }
    // Loading bay and hazard stripes.
    c.fill_rect(24, 30, 18, 8, roof);
    c.fill_rect(25, 31, 16, 6, wall_dark);
    for i in 0..4 {
        c.fill_rect(26 + i * 4, 28, 2, 2, orange);
    }
    // Chimneys and roof machinery.
    for x in [9u32, 52u32] {
        c.fill_rect(x as i32, 2, 5, 12, wall_dark);
        c.fill_rect(x as i32 + 1, 1, 3, 2, white);
        c.fill_rect(x as i32, 6, 5, 1, orange);
    }
    c.fill_rect(38, 8, 9, 4, wall_dark);
    c.fill_rect(39, 9, 3, 2, glass_hi);
    // Sign.
    c.fill_rect(6, 13, 13, 2, white);
    c.fill_rect(8, 13, 6, 1, orange);
    c
}

fn make_retail_canvas(seed: u32) -> PixelCanvas {
    let mut c = PixelCanvas::new(64, 40);
    let pavement = rgba(202, 196, 178, 255);
    let pavement_dark = rgba(166, 162, 148, 255);
    let wall = rgba(168, 154, 128, 255);
    let wall_dark = rgba(94, 80, 62, 255);
    let trim = rgba(228, 220, 198, 255);
    let glass = rgba(54, 96, 128, 255);
    let glass_hi = rgba(126, 196, 214, 255);
    let orange = rgba(216, 96, 44, 255);
    let blue = rgba(38, 54, 88, 255);

    c.fill_rect(0, 33, 64, 7, pavement);
    c.hline(0, 63, 33, pavement_dark);
    c.fill_rect(2, 8, 60, 26, wall);
    c.fill_rect(2, 8, 60, 2, trim);
    c.fill_rect(2, 30, 60, 4, wall_dark);
    // Sign band and awning.
    c.fill_rect(4, 10, 56, 6, blue);
    c.fill_rect(6, 11, 18, 2, trim);
    c.fill_rect(6, 13, 12, 1, orange);
    for i in 0..10 {
        let x = 4 + i * 6;
        c.fill_rect(x, 17, 4, 3, if i % 2 == 0 { orange } else { trim });
    }
    // Glass shopfront.
    c.fill_rect(5, 21, 54, 9, glass);
    for i in 0..9 {
        let x = 7 + i * 6;
        c.fill_rect(x, 21, 1, 9, trim);
        c.fill_rect(x + 1, 22, 3, 3, glass_hi);
        if (hash32(seed ^ i as u32) & 1) == 0 {
            c.fill_rect(x + 1, 26, 3, 2, rgba(232, 226, 196, 255));
        }
    }
    // Doors and roof units.
    c.fill_rect(29, 25, 8, 5, blue);
    c.fill_rect(30, 26, 6, 4, glass_hi);
    c.fill_rect(10, 4, 12, 4, wall_dark);
    c.fill_rect(44, 4, 8, 4, wall_dark);
    c.hline(10, 21, 4, trim);
    c.hline(44, 51, 4, trim);
    c
}

fn make_park_canvas(seed: u32) -> PixelCanvas {
    let mut c = PixelCanvas::new(64, 56);
    let grass = rgba(74, 124, 52, 255);
    let grass_hi = rgba(96, 148, 62, 255);
    let grass_dark = rgba(54, 98, 42, 255);
    let path = rgba(198, 190, 166, 255);
    let path_dark = rgba(160, 152, 130, 255);
    let water = rgba(54, 86, 164, 255);
    let water_hi = rgba(92, 138, 210, 255);
    let stone = rgba(156, 152, 142, 255);
    let stone_hi = rgba(210, 204, 188, 255);
    let tree = rgba(44, 104, 46, 255);
    let tree_hi = rgba(82, 156, 66, 255);
    let trunk = rgba(78, 54, 34, 255);

    c.fill_rect(0, 0, 64, 56, grass);
    for y in (0..56).step_by(4) {
        for x in (0..64).step_by(4) {
            let h = hash32(seed ^ (x as u32 * 131) ^ (y as u32 * 17));
            if h & 3 == 0 {
                c.fill_rect(x, y, 2, 1, grass_hi);
            } else if h & 3 == 1 {
                c.fill_rect(x, y, 1, 1, grass_dark);
            }
        }
    }
    // Cross paths.
    c.fill_rect(26, 0, 10, 56, path);
    c.fill_rect(0, 23, 64, 9, path);
    c.hline(0, 63, 23, path_dark);
    c.hline(0, 63, 31, path_dark);
    c.fill_rect(26, 0, 1, 56, path_dark);
    c.fill_rect(35, 0, 1, 56, path_dark);
    // Pond.
    c.fill_rect(4, 5, 19, 14, stone);
    c.fill_rect(5, 6, 17, 12, water);
    c.fill_rect(7, 8, 8, 3, water_hi);
    c.fill_rect(14, 14, 5, 2, water_hi);
    // Trees.
    for (x, y) in [(3u32, 40u32), (18, 42), (44, 6), (54, 38), (8, 18)] {
        c.fill_rect(x as i32 + 2, y as i32 + 7, 2, 4, trunk);
        c.fill_rect(x as i32, y as i32, 6, 7, tree);
        c.fill_rect(x as i32 + 1, y as i32 + 1, 3, 3, tree_hi);
    }
    // Central fountain.
    c.fill_circle(32, 27, 6, stone);
    c.fill_circle(32, 27, 4, stone_hi);
    c.fill_circle(32, 27, 3, water);
    c.fill_rect(31, 21, 2, 5, stone_hi);
    c.fill_circle(32, 20, 2, water_hi);
    // Benches.
    for (x, y) in [(21u32, 36u32), (38, 36), (21, 16), (38, 16)] {
        c.fill_rect(x as i32, y as i32, 5, 2, trunk);
        c.fill_rect(x as i32, y as i32 - 1, 5, 1, stone_hi);
    }
    c
}

fn rgba(r: u8, g: u8, b: u8, a: u8) -> [u8; 4] {
    [r, g, b, a]
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modern_tier_needs_era_and_population() {
        assert_eq!(modern_tier(TechEra::StoneAndFire, 500), None);
        assert_eq!(modern_tier(TechEra::Engineering, 19), None);
        assert_eq!(
            modern_tier(TechEra::Engineering, 20),
            Some(ModernTier::Midrise)
        );
        assert_eq!(
            modern_tier(TechEra::Computing, 49),
            Some(ModernTier::Midrise)
        );
        assert_eq!(
            modern_tier(TechEra::Computing, 50),
            Some(ModernTier::Highrise)
        );
        assert_eq!(
            modern_tier(TechEra::Aerospace, 500),
            Some(ModernTier::Highrise)
        );
    }

    #[test]
    fn urban_buildings_map_to_modern_skins() {
        assert_eq!(
            skin_for(BuildingKind::House, TechEra::Computing, 80),
            Some(ModernSkin::GlassTower)
        );
        assert_eq!(
            skin_for(BuildingKind::House, TechEra::Engineering, 30),
            Some(ModernSkin::BrickTower)
        );
        assert_eq!(
            skin_for(BuildingKind::Workshop, TechEra::Engineering, 30),
            Some(ModernSkin::Factory)
        );
        assert_eq!(
            skin_for(BuildingKind::Market, TechEra::Engineering, 30),
            Some(ModernSkin::Retail)
        );
        assert_eq!(
            skin_for(BuildingKind::Hearth, TechEra::Engineering, 30),
            Some(ModernSkin::Park)
        );
        assert_eq!(
            skin_for(BuildingKind::FarmPlot, TechEra::Engineering, 300),
            None
        );
        assert_eq!(skin_for(BuildingKind::House, TechEra::Medicine, 300), None);

        // Construction and ruin gates are part of the same selector so the
        // renderer cannot accidentally skin a scaffold or a dead shell.
        assert_eq!(
            skin_for_completed(BuildingKind::House, TechEra::Computing, 80, true, 1.0),
            None
        );
        assert_eq!(
            skin_for_completed(BuildingKind::House, TechEra::Computing, 80, false, 0.0),
            None
        );
        assert_eq!(
            skin_for_completed(BuildingKind::House, TechEra::Computing, 80, false, 0.9),
            Some(ModernSkin::GlassTower)
        );
    }

    #[test]
    fn facade_crops_stay_inside_the_sheet() {
        let (sheet, _) = decode_png(GALLETCITY_PNG);
        assert_eq!(sheet.size, [512, 512]);
        for (x, y, w, h) in [
            (64usize, 296usize, 42usize, 58usize),
            (32, 424, 44, 56),
            (96, 424, 34, 56),
            (0, GALLETCITY_CITY_Y, 512, GALLETCITY_CITY_H),
        ] {
            assert!(x + w <= sheet.size[0]);
            assert!(y + h <= sheet.size[1]);
            let crop = crop_image(&sheet, x, y, w, h);
            assert_eq!(crop.size, [w, h]);
            assert_eq!(crop.pixels.len(), w * h);
        }
    }

    #[test]
    fn procedural_lots_are_deterministic_and_nontrivial() {
        let a = make_factory_canvas(7);
        let b = make_factory_canvas(7);
        assert_eq!(a.data, b.data);
        assert!(a.opaque_count() > 500);
        let p = make_park_canvas(7);
        assert!(p.opaque_count() > 1_000);
        assert_ne!(p.data, make_park_canvas(8).data);
        let r = make_retail_canvas(7);
        assert!(r.opaque_count() > 500);
    }

    #[test]
    fn skin_fits_inside_the_building_rect_and_stays_bottom_anchored() {
        let b_rect = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(120.0, 180.0));
        for (aspect_w, aspect_h) in [(42.0_f32, 58.0_f32), (44.0, 56.0), (64.0, 48.0)] {
            let aspect = aspect_w / aspect_h;
            let max = b_rect.size();
            let size = if max.x / max.y > aspect {
                Vec2::new(max.y * aspect, max.y)
            } else {
                Vec2::new(max.x, max.x / aspect)
            };
            let dest = Rect::from_min_max(
                Pos2::new(b_rect.center().x - size.x * 0.5, b_rect.bottom() - size.y),
                Pos2::new(b_rect.center().x + size.x * 0.5, b_rect.bottom()),
            );
            assert!(b_rect.contains_rect(dest));
            assert!((dest.bottom() - b_rect.bottom()).abs() < 1e-4);
            assert!(dest.width() > 1.0 && dest.height() > 1.0);
        }
    }

    #[test]
    fn city_portrait_crop_is_the_city_fraction() {
        let (sheet, _) = decode_png(GALLETCITY_PNG);
        let portrait = crop_image(&sheet, 0, GALLETCITY_CITY_Y, 512, GALLETCITY_CITY_H);
        assert_eq!(portrait.size, [512, 304]);
        let opaque = portrait.pixels.iter().filter(|p| p.a() > 0).count();
        assert!(opaque > 512 * 200, "portrait lost the city content");
    }
}
