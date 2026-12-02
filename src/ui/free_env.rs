//! Authored FreeEnvironment props.
//!
//! The uploaded `FreeEnvironment/FreePack.png` is a single pixel-art atlas:
//! pines, snow pines, a teal pine, a dead tree, cacti, desert grass/agave,
//! corals, mountain/ice rocks and six produce icons. The world renderer uses
//! the vegetation/rock/coral cells as real biome props, the produce cells in
//! the market/farm inspector, and the trees in the depth-sorted tree pass.
//!
//! The atlas has no animal or path frames; the simulation's existing animated
//! wildlife and terrain-derived roads remain the authority for those.

use eframe::egui::{
    self, Color32, ColorImage, Pos2, Rect, TextureHandle, TextureOptions, Vec2,
};

const FREEPACK_PNG: &[u8] =
    include_bytes!("../../assets/FreeEnvironment/FreeEnvironment/FreePack.png");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreeProp {
    CactusTall,
    CactusSmall,
    DesertGrass,
    Agave,
    CactusFlower,
    Apple,
    Carrot,
    Grapes,
    Corn,
    Tomato,
    Pine,
    Rock,
    CoralRed,
    CoralOrange,
    CoralPurple,
    IceRock,
    SnowPine,
    GreenPine,
    TealPine,
    DeadTree,
}

impl FreeProp {
    pub const ALL: [FreeProp; 20] = [
        FreeProp::CactusTall,
        FreeProp::CactusSmall,
        FreeProp::DesertGrass,
        FreeProp::Agave,
        FreeProp::CactusFlower,
        FreeProp::Apple,
        FreeProp::Carrot,
        FreeProp::Grapes,
        FreeProp::Corn,
        FreeProp::Tomato,
        FreeProp::Pine,
        FreeProp::Rock,
        FreeProp::CoralRed,
        FreeProp::CoralOrange,
        FreeProp::CoralPurple,
        FreeProp::IceRock,
        FreeProp::SnowPine,
        FreeProp::GreenPine,
        FreeProp::TealPine,
        FreeProp::DeadTree,
    ];

    pub fn name(self) -> &'static str {
        match self {
            FreeProp::CactusTall => "cactus",
            FreeProp::CactusSmall => "small cactus",
            FreeProp::DesertGrass => "desert grass",
            FreeProp::Agave => "agave",
            FreeProp::CactusFlower => "flowering cactus",
            FreeProp::Apple => "apple",
            FreeProp::Carrot => "carrot",
            FreeProp::Grapes => "grapes",
            FreeProp::Corn => "corn",
            FreeProp::Tomato => "tomato",
            FreeProp::Pine => "pine",
            FreeProp::Rock => "rock",
            FreeProp::CoralRed => "red coral",
            FreeProp::CoralOrange => "orange coral",
            FreeProp::CoralPurple => "purple coral",
            FreeProp::IceRock => "ice rock",
            FreeProp::SnowPine => "snow pine",
            FreeProp::GreenPine => "green pine",
            FreeProp::TealPine => "teal pine",
            FreeProp::DeadTree => "dead tree",
        }
    }

    /// Exact source rectangle in the 512 x 384 FreePack atlas.
    fn source(self) -> [f32; 4] {
        match self {
            FreeProp::CactusTall => [15.0, 11.0, 39.0, 117.0],
            FreeProp::CactusSmall => [78.0, 8.0, 35.0, 120.0],
            FreeProp::DesertGrass => [130.0, 47.0, 93.0, 81.0],
            FreeProp::Agave => [226.0, 59.0, 92.0, 69.0],
            FreeProp::CactusFlower => [325.0, 66.0, 57.0, 62.0],
            FreeProp::Apple => [421.0, 68.0, 20.0, 25.0],
            FreeProp::Carrot => [483.0, 70.0, 26.0, 58.0],
            FreeProp::Grapes => [457.0, 72.0, 14.0, 18.0],
            FreeProp::Corn => [458.0, 101.0, 12.0, 22.0],
            FreeProp::Tomato => [423.0, 104.0, 17.0, 19.0],
            FreeProp::Pine => [7.0, 137.0, 88.0, 119.0],
            FreeProp::Rock => [400.0, 171.0, 101.0, 69.0],
            FreeProp::CoralRed => [130.0, 199.0, 57.0, 57.0],
            FreeProp::CoralOrange => [197.0, 211.0, 56.0, 45.0],
            FreeProp::CoralPurple => [262.0, 216.0, 50.0, 40.0],
            FreeProp::IceRock => [390.0, 271.0, 118.0, 102.0],
            FreeProp::SnowPine => [5.0, 273.0, 56.0, 111.0],
            FreeProp::GreenPine => [105.0, 272.0, 47.0, 112.0],
            FreeProp::TealPine => [202.0, 272.0, 47.0, 112.0],
            FreeProp::DeadTree => [294.0, 276.0, 59.0, 108.0],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FreeSprite {
    pub texture: egui::TextureId,
    pub uv: Rect,
    pub source: Vec2,
}

#[derive(Clone)]
pub struct FreeEnvArt {
    texture: TextureHandle,
}

impl FreeEnvArt {
    pub fn get(ctx: &egui::Context) -> Self {
        let id = egui::Id::new("genesis_free_environment_v1");
        if let Some(found) = ctx.data(|d| d.get_temp::<Self>(id)) {
            return found;
        }
        let image = decode_rgba(FREEPACK_PNG);
        let loaded = Self {
            texture: ctx.load_texture("free_environment_atlas", image, TextureOptions::NEAREST),
        };
        ctx.data_mut(|d| d.insert_temp(id, loaded.clone()));
        loaded
    }

    pub fn sprite(&self, prop: FreeProp) -> FreeSprite {
        let src = prop.source();
        let atlas = Vec2::new(512.0, 384.0);
        FreeSprite {
            texture: self.texture.id(),
            uv: Rect::from_min_max(
                Pos2::new(src[0] / atlas.x, src[1] / atlas.y),
                Pos2::new((src[0] + src[2]) / atlas.x, (src[1] + src[3]) / atlas.y),
            ),
            source: Vec2::new(src[2], src[3]),
        }
    }

    /// Draw a prop with its feet on `ground`. The maximum height is in world
    /// tiles; the width follows the source aspect and may be capped by `max`.
    /// Returns the exact screen rectangle for depth repair.
    pub fn draw_prop(
        &self,
        painter: &egui::Painter,
        prop: FreeProp,
        ground: Pos2,
        max_tiles: Vec2,
        zoom: f32,
        sway_px: f32,
    ) -> Rect {
        let sprite = self.sprite(prop);
        let max_w = (max_tiles.x * zoom).max(1.0);
        let max_h = (max_tiles.y * zoom).max(1.0);
        let aspect = sprite.source.x / sprite.source.y.max(1.0);
        let mut h = max_h;
        let mut w = h * aspect;
        if w > max_w {
            w = max_w;
            h = w / aspect.max(0.01);
        }
        let center_x = ground.x + sway_px;
        let rect = Rect::from_min_max(
            Pos2::new(center_x - w * 0.5, ground.y - h),
            Pos2::new(center_x + w * 0.5, ground.y),
        );
        painter.image(
            sprite.texture,
            rect,
            sprite.uv,
            Color32::WHITE,
        );
        rect
    }
}

/// Tree visuals 1..=7 use the authored atlas; kind 0 stays the broadleaf oak
/// already embedded in the sprite atlas.
pub fn tree_prop(kind: usize) -> Option<FreeProp> {
    match kind {
        1 => Some(FreeProp::Pine),
        2 => Some(FreeProp::DeadTree),
        3 => Some(FreeProp::SnowPine),
        4 => Some(FreeProp::TealPine),
        5 => Some(FreeProp::CactusTall),
        6 => Some(FreeProp::CactusSmall),
        7 => Some(FreeProp::GreenPine),
        _ => None,
    }
}

pub fn tree_max_tiles(kind: usize) -> Vec2 {
    match kind {
        1 => Vec2::new(1.90, 3.05),
        2 => Vec2::new(1.35, 2.75),
        3 => Vec2::new(1.50, 2.90),
        4 => Vec2::new(1.35, 2.90),
        5 => Vec2::new(0.80, 2.40),
        6 => Vec2::new(0.75, 2.30),
        7 => Vec2::new(1.35, 2.90),
        _ => Vec2::new(1.45, 1.80),
    }
}

/// Market/farm produce row used by the inspector card. Returns the five
/// authored crop icons in a stable order.
pub fn produce_props() -> [FreeProp; 5] {
    [
        FreeProp::Apple,
        FreeProp::Carrot,
        FreeProp::Grapes,
        FreeProp::Corn,
        FreeProp::Tomato,
    ]
}

fn decode_rgba(bytes: &[u8]) -> ColorImage {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::ALPHA);
    let mut reader = decoder.read_info().expect("FreePack PNG header");
    let mut buffer = vec![0; reader
        .output_buffer_size()
        .expect("FreePack output size")];
    let info = reader.next_frame(&mut buffer).expect("FreePack PNG decode");
    let w = info.width as usize;
    let h = info.height as usize;
    let data = &buffer[..info.buffer_size()];
    match info.color_type {
        png::ColorType::Rgba => ColorImage::from_rgba_unmultiplied([w, h], data),
        png::ColorType::Rgb => {
            let mut pixels = Vec::with_capacity(w * h);
            for px in data.chunks_exact(3) {
                pixels.push(Color32::from_rgb(px[0], px[1], px[2]));
            }
            ColorImage {
                size: [w, h],
                pixels,
            }
        }
        png::ColorType::Grayscale => {
            let mut pixels = Vec::with_capacity(w * h);
            for &g in data {
                pixels.push(Color32::from_gray(g));
            }
            ColorImage {
                size: [w, h],
                pixels,
            }
        }
        png::ColorType::GrayscaleAlpha => {
            let mut pixels = Vec::with_capacity(w * h);
            for px in data.chunks_exact(2) {
                pixels.push(Color32::from_rgba_unmultiplied(px[0], px[0], px[0], px[1]));
            }
            ColorImage {
                size: [w, h],
                pixels,
            }
        }
        other => panic!("unsupported FreePack colour type: {other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_freepack_cell_is_mapped_inside_the_atlas() {
        let image = decode_rgba(FREEPACK_PNG);
        assert_eq!(image.size, [512, 384]);
        let mut seen = std::collections::HashSet::new();
        for prop in FreeProp::ALL {
            let src = prop.source();
            assert!(src[2] > 0.0 && src[3] > 0.0, "{prop:?}");
            assert!(src[0] >= 0.0 && src[1] >= 0.0, "{prop:?}");
            assert!(src[0] + src[2] <= 512.0, "{prop:?} x overflow");
            assert!(src[1] + src[3] <= 384.0, "{prop:?} y overflow");
            assert!(seen.insert((
                src[0] as i32,
                src[1] as i32,
                src[2] as i32,
                src[3] as i32
            )));
        }
        assert_eq!(seen.len(), FreeProp::ALL.len());
    }

    #[test]
    fn tree_kinds_cover_every_uploaded_tree() {
        let props: Vec<_> = (1..=7).filter_map(tree_prop).collect();
        assert_eq!(props.len(), 7);
        assert!(props.contains(&FreeProp::Pine));
        assert!(props.contains(&FreeProp::SnowPine));
        assert!(props.contains(&FreeProp::GreenPine));
        assert!(props.contains(&FreeProp::TealPine));
        assert!(props.contains(&FreeProp::DeadTree));
        assert!(props.contains(&FreeProp::CactusTall));
        assert!(props.contains(&FreeProp::CactusSmall));
        for kind in 1..=7 {
            let max = tree_max_tiles(kind);
            assert!(max.x > 0.0 && max.y > 0.0);
            assert!(tree_prop(kind).is_some());
        }
    }

    #[test]
    fn produce_row_uses_all_five_authored_crops() {
        let row = produce_props();
        assert_eq!(row.len(), 5);
        for prop in row {
            assert!(matches!(
                prop,
                FreeProp::Apple
                    | FreeProp::Carrot
                    | FreeProp::Grapes
                    | FreeProp::Corn
                    | FreeProp::Tomato
            ));
        }
    }

    #[test]
    fn atlas_has_authoring_transparency() {
        let image = decode_rgba(FREEPACK_PNG);
        assert!(image.pixels.iter().any(|p| p.a() == 0));
        assert!(image.pixels.iter().filter(|p| p.a() > 0).count() > 10_000);
    }
}
