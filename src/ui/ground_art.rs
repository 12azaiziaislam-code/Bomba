//! Authored 32 x 32 ground tiles from the bulk terrain pack.
//!
//! The map's baked texture is only 2 x 2 texels per tile. At settlement and
//! close zoom that reads as noise, so this pass draws the authored biome tiles
//! as one batched mesh over land interiors. Roads, buildings, rivers and
//! shoreline blends stay on the baked terrain; only clean land interiors are
//! covered. The tiles are flipped deterministically per location so a single
//! authored tile does not become a visible repeated stamp.

use eframe::egui::{
    self, Color32, ColorImage, Pos2, Rect, TextureHandle, TextureOptions, Vec2,
};
use crate::sim::planet::{Biome, Planet, GRID_H, GRID_W};

const ATLAS_PNG: &[u8] = include_bytes!("../../assets/ground/biome_atlas.png");
const CELL: usize = 30;
const COLS: usize = 4;

#[derive(Clone)]
pub struct GroundArt {
    texture: TextureHandle,
}

impl GroundArt {
    pub fn get(ctx: &egui::Context) -> Self {
        let id = egui::Id::new("genesis_ground_art_v1");
        if let Some(found) = ctx.data(|d| d.get_temp::<Self>(id)) {
            return found;
        }
        let texture = ctx.load_texture(
            "ground_biome_atlas",
            decode_rgba(ATLAS_PNG),
            TextureOptions::NEAREST,
        );
        let loaded = Self { texture };
        ctx.data_mut(|d| d.insert_temp(id, loaded.clone()));
        loaded
    }

    fn uv(&self, biome: Biome) -> Rect {
        biome_uv(biome)
    }
}

fn biome_uv(biome: Biome) -> Rect {
    let cell = match biome {
        Biome::DeepOcean => 0,
        Biome::ShallowWater => 1,
        Biome::Beach => 2,
        Biome::Desert => 3,
        Biome::Savanna => 4,
        Biome::Grassland => 5,
        Biome::Forest => 6,
        Biome::Taiga => 7,
        Biome::Tundra => 8,
        Biome::Mountain => 9,
        Biome::SnowPeak => 10,
    };
    let col = cell % COLS;
    let row = cell / COLS;
    let w = 1.0 / COLS as f32;
    let h = 1.0 / 3.0;
    Rect::from_min_size(
        Pos2::new(col as f32 * w, row as f32 * h),
        Vec2::new(w, h),
    )
}

/// Cover clean land interiors with the authored biome tiles. One mesh keeps
/// this to a single draw call even when thousands of tiles are visible.
pub fn draw_ground_tiles(
    painter: &egui::Painter,
    planet: &Planet,
    map_rect: Rect,
    view_rect: Rect,
    zoom: f32,
    night: f32,
) {
    if !zoom.is_finite() || zoom < 10.0 {
        return;
    }
    let min_tx = (((view_rect.left() - map_rect.left()) / zoom).floor() as i32 - 1)
        .clamp(0, GRID_W as i32 - 1) as usize;
    let max_tx = (((view_rect.right() - map_rect.left()) / zoom).ceil() as i32 + 1)
        .clamp(0, GRID_W as i32 - 1) as usize;
    let min_ty = (((view_rect.top() - map_rect.top()) / zoom).floor() as i32 - 1)
        .clamp(0, GRID_H as i32 - 1) as usize;
    let max_ty = (((view_rect.bottom() - map_rect.top()) / zoom).ceil() as i32 + 1)
        .clamp(0, GRID_H as i32 - 1) as usize;

    let art = GroundArt::get(painter.ctx());
    let n = night.clamp(0.0, 1.0);
    let tint = Color32::from_rgba_unmultiplied(
        (255.0 - n * 118.0) as u8,
        (255.0 - n * 98.0) as u8,
        (255.0 - n * 48.0) as u8,
        228,
    );
    let mut mesh = egui::Mesh::default();
    mesh.texture_id = art.texture.id();
    mesh.vertices.reserve((max_tx + 1 - min_tx) * (max_ty + 1 - min_ty) / 2 * 4);
    mesh.indices.reserve((max_tx + 1 - min_tx) * (max_ty + 1 - min_ty) / 2 * 6);

    for ty in min_ty..=max_ty {
        for tx in min_tx..=max_tx {
            let idx = ty * GRID_W + tx;
            let b = planet.biome[idx];
            if b.is_water()
                || planet.river[idx]
                || planet.standing_water[idx] > 0.15
                || planet.road[idx] >= 20
                || planet.building_id[idx] != 0
            {
                continue;
            }
            // Leave biome, road and building boundaries to the baked texture.
            let left = if tx > 0 { planet.biome[idx - 1] } else { b };
            let right = if tx + 1 < GRID_W {
                planet.biome[idx + 1]
            } else {
                b
            };
            let up = if ty > 0 {
                planet.biome[idx - GRID_W]
            } else {
                b
            };
            let down = if ty + 1 < GRID_H {
                planet.biome[idx + GRID_W]
            } else {
                b
            };
            if left != b || right != b || up != b || down != b {
                continue;
            }
            if (tx > 0 && planet.road[idx - 1] >= 20)
                || (tx + 1 < GRID_W && planet.road[idx + 1] >= 20)
                || (ty > 0 && planet.road[idx - GRID_W] >= 20)
                || (ty + 1 < GRID_H && planet.road[idx + GRID_W] >= 20)
            {
                continue;
            }

            let h = hash(tx, ty);
            let cell = art.uv(b);
            let (u0, u1) = if h & 1 == 0 {
                (cell.left(), cell.right())
            } else {
                (cell.right(), cell.left())
            };
            let (v0, v1) = if h & 2 == 0 {
                (cell.top(), cell.bottom())
            } else {
                (cell.bottom(), cell.top())
            };
            let rect = Rect::from_min_size(
                Pos2::new(
                    map_rect.left() + tx as f32 * zoom,
                    map_rect.top() + ty as f32 * zoom,
                ),
                Vec2::splat(zoom),
            );
            if !view_rect.intersects(rect) {
                continue;
            }
            let base = mesh.vertices.len() as u32;
            mesh.vertices.push(egui::epaint::Vertex {
                pos: rect.left_top(),
                uv: Pos2::new(u0, v0),
                color: tint,
            });
            mesh.vertices.push(egui::epaint::Vertex {
                pos: rect.right_top(),
                uv: Pos2::new(u1, v0),
                color: tint,
            });
            mesh.vertices.push(egui::epaint::Vertex {
                pos: rect.right_bottom(),
                uv: Pos2::new(u1, v1),
                color: tint,
            });
            mesh.vertices.push(egui::epaint::Vertex {
                pos: rect.left_bottom(),
                uv: Pos2::new(u0, v1),
                color: tint,
            });
            mesh.add_triangle(base, base + 1, base + 2);
            mesh.add_triangle(base, base + 2, base + 3);
        }
    }
    if !mesh.indices.is_empty() {
        painter.add(egui::Shape::mesh(mesh));
    }
}

fn hash(tx: usize, ty: usize) -> u64 {
    let mut x = (tx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (ty as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn decode_rgba(bytes: &[u8]) -> ColorImage {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::ALPHA);
    let mut reader = decoder.read_info().expect("ground atlas PNG header");
    let mut buffer = vec![0; reader
        .output_buffer_size()
        .expect("ground atlas output size")];
    let info = reader.next_frame(&mut buffer).expect("ground atlas decode");
    let data = &buffer[..info.buffer_size()];
    let w = info.width as usize;
    let h = info.height as usize;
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
        other => panic!("unsupported ground atlas colour type: {other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atlas_decodes_and_covers_every_land_biome() {
        let image = decode_rgba(ATLAS_PNG);
        assert_eq!(image.size, [COLS * CELL, 3 * CELL]);
        for biome in [
            Biome::DeepOcean,
            Biome::ShallowWater,
            Biome::Beach,
            Biome::Desert,
            Biome::Savanna,
            Biome::Grassland,
            Biome::Forest,
            Biome::Taiga,
            Biome::Tundra,
            Biome::Mountain,
            Biome::SnowPeak,
        ] {
            let uv = biome_uv(biome);
            assert!(uv.width() > 0.0 && uv.height() > 0.0);
            assert!(uv.min.x >= 0.0 && uv.max.x <= 1.0);
            assert!(uv.min.y >= 0.0 && uv.max.y <= 1.0);
        }
    }

    #[test]
    fn biome_cells_are_distinct_and_inside_the_atlas() {
        let grass = biome_uv(Biome::Grassland);
        let forest = biome_uv(Biome::Forest);
        let desert = biome_uv(Biome::Desert);
        assert_ne!(grass, forest);
        assert_ne!(grass, desert);
        assert_ne!(forest, desert);
        assert!((grass.width() - forest.width()).abs() < 1e-6);
        assert!((grass.height() - forest.height()).abs() < 1e-6);
    }
}
