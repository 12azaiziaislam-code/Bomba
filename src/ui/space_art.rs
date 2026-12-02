//! Authored solar-system art.
//!
//! The upload contains five pixel-art worlds and a 60-frame lunar rotation.
//! This module packs the lunar frames into one atlas, owns the five planet
//! textures, and maps real simulation bodies onto authored art. It is purely a
//! renderer: orbits, radii, temperatures, habitability and saves stay in the
//! simulation.

use eframe::egui::{
    self, Color32, ColorImage, Pos2, Rect, TextureHandle, TextureOptions, Vec2,
};

const TERRAN_PNG: &[u8] = include_bytes!("../../assets/Planets/Terran.png");
const LAVA_PNG: &[u8] = include_bytes!("../../assets/Planets/Lava.png");
const ICE_PNG: &[u8] = include_bytes!("../../assets/Planets/Ice.png");
const BAREN_PNG: &[u8] = include_bytes!("../../assets/Planets/Baren.png");
const BLACK_HOLE_PNG: &[u8] = include_bytes!("../../assets/Planets/Black_hole.png");
const MOON_ATLAS_PNG: &[u8] = include_bytes!("../../assets/Moon/moon_atlas.png");

const MOON_FRAMES: usize = 60;
const MOON_COLS: usize = 8;
const MOON_ROWS: usize = 8;

#[derive(Clone)]
pub struct SpaceArt {
    terran: TextureHandle,
    lava: TextureHandle,
    ice: TextureHandle,
    baren: TextureHandle,
    black_hole: TextureHandle,
    moon_atlas: TextureHandle,
}

#[derive(Clone, Copy, Debug)]
pub struct BodyArt {
    pub texture: egui::TextureId,
    pub uv: Rect,
    pub tint: Color32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum BodyPlan {
    Sun,
    Terran,
    Lava,
    Ice,
    Baren(Color32),
    Moon { frame: usize, tint: Color32 },
    Fallback,
}

impl SpaceArt {
    pub fn get(ctx: &egui::Context) -> Self {
        let id = egui::Id::new("genesis_space_art_v1");
        if let Some(found) = ctx.data(|d| d.get_temp::<Self>(id)) {
            return found;
        }
        let loaded = Self::load(ctx);
        ctx.data_mut(|d| d.insert_temp(id, loaded.clone()));
        loaded
    }

    fn load(ctx: &egui::Context) -> Self {
        let terran = decode_rgba(TERRAN_PNG);
        let lava = decode_rgba(LAVA_PNG);
        let ice = decode_rgba(ICE_PNG);
        let baren = decode_rgba(BAREN_PNG);
        let black_hole = decode_rgba(BLACK_HOLE_PNG);
        let moon = decode_rgba(MOON_ATLAS_PNG);
        Self {
            terran: ctx.load_texture("space_terran", terran, TextureOptions::NEAREST),
            lava: ctx.load_texture("space_lava", lava, TextureOptions::NEAREST),
            ice: ctx.load_texture("space_ice", ice, TextureOptions::NEAREST),
            baren: ctx.load_texture("space_baren", baren, TextureOptions::NEAREST),
            black_hole: ctx.load_texture("space_black_hole", black_hole, TextureOptions::NEAREST),
            moon_atlas: ctx.load_texture("space_moon_atlas", moon, TextureOptions::NEAREST),
        }
    }

    pub fn body_art(
        &self,
        body_idx: usize,
        name: &str,
        kind: crate::sim::solar_system::BodyKind,
        anim_time: f32,
    ) -> Option<BodyArt> {
        let plan = body_plan(body_idx, name, kind, anim_time);
        self.art_for_plan(plan)
    }

    fn art_for_plan(&self, plan: BodyPlan) -> Option<BodyArt> {
        match plan {
            BodyPlan::Sun => Some(BodyArt {
                texture: self.lava.id(),
                uv: full_uv(),
                // Lava cracks become solar granulation under a warm tint.
                tint: Color32::from_rgb(255, 222, 146),
            }),
            BodyPlan::Terran => Some(BodyArt {
                texture: self.terran.id(),
                uv: full_uv(),
                tint: Color32::WHITE,
            }),
            BodyPlan::Lava => Some(BodyArt {
                texture: self.lava.id(),
                uv: full_uv(),
                tint: Color32::WHITE,
            }),
            BodyPlan::Ice => Some(BodyArt {
                texture: self.ice.id(),
                uv: full_uv(),
                tint: Color32::WHITE,
            }),
            BodyPlan::Baren(tint) => Some(BodyArt {
                texture: self.baren.id(),
                uv: full_uv(),
                tint,
            }),
            BodyPlan::Moon { frame, tint } => Some(BodyArt {
                texture: self.moon_atlas.id(),
                uv: moon_uv(frame),
                tint,
            }),
            BodyPlan::Fallback => None,
        }
    }

    /// Celestial scenery: a distant black hole, drawn behind the orbital lines
    /// and bodies. It is not a simulated object and carries no click target.
    pub fn draw_black_hole(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        parallax: Vec2,
        zoom: f32,
        anim_time: f32,
    ) {
        let drift = Vec2::new(
            (parallax.x * 0.0018).rem_euclid(90.0),
            (parallax.y * 0.0015).rem_euclid(60.0),
        );
        let center = Pos2::new(
            rect.left() + rect.width() * 0.84 - drift.x,
            rect.top() + rect.height() * 0.24 + drift.y,
        );
        if !rect.expand(40.0).contains(center) {
            return;
        }
        let pulse = 1.0 + 0.035 * (anim_time * 0.45).sin();
        let size = ((34.0 + zoom * 0.028).clamp(34.0, 62.0) * pulse).max(30.0);
        painter.circle_filled(
            center,
            size * 0.68,
            Color32::from_rgba_unmultiplied(58, 106, 210, 12),
        );
        painter.circle_filled(
            center,
            size * 0.48,
            Color32::from_rgba_unmultiplied(112, 178, 255, 18),
        );
        painter.image(
            self.black_hole.id(),
            Rect::from_center_size(center, Vec2::splat(size)),
            full_uv(),
            Color32::from_rgba_unmultiplied(255, 255, 255, 196),
        );
    }

    /// A real asteroid from the belt: the Baren texture at a small scale reads
    /// as a cratered rock instead of three loose rectangles.
    pub fn draw_asteroid(
        &self,
        painter: &egui::Painter,
        center: Pos2,
        size: f32,
        angle: f64,
    ) {
        let s = (size * 2.7).clamp(2.0, 14.0);
        let tint = if (angle * 7.0).sin() > 0.0 {
            Color32::from_rgb(198, 188, 172)
        } else {
            Color32::from_rgb(150, 142, 130)
        };
        painter.image(
            self.baren.id(),
            Rect::from_center_size(center, Vec2::splat(s)),
            full_uv(),
            tint,
        );
    }

    pub fn moon_texture(&self) -> egui::TextureId {
        self.moon_atlas.id()
    }
}

fn body_plan(
    body_idx: usize,
    name: &str,
    kind: crate::sim::solar_system::BodyKind,
    anim_time: f32,
) -> BodyPlan {
    use crate::sim::solar_system::BodyKind;
    if kind == BodyKind::Star {
        return BodyPlan::Sun;
    }
    let frame = moon_frame(body_idx, anim_time);
    match name {
        "Mercury" => BodyPlan::Baren(Color32::from_rgb(208, 202, 190)),
        // Venus and the gas giants keep their procedural banded art: the upload
        // has no Venus/Jupiter/Saturn sheet.
        "Venus" | "Jupiter" | "Saturn" => BodyPlan::Fallback,
        "Earth" => BodyPlan::Terran,
        "Moon" => BodyPlan::Moon {
            frame,
            tint: Color32::WHITE,
        },
        "Mars" => BodyPlan::Baren(Color32::from_rgb(238, 150, 116)),
        "Io" => BodyPlan::Lava,
        "Europa" => BodyPlan::Ice,
        "Ganymede" => BodyPlan::Baren(Color32::from_rgb(212, 198, 170)),
        "Callisto" => BodyPlan::Baren(Color32::from_rgb(150, 144, 138)),
        "Titan" => BodyPlan::Moon {
            frame,
            tint: Color32::from_rgb(255, 194, 108),
        },
        "Rhea" => BodyPlan::Ice,
        _ => BodyPlan::Fallback,
    }
}

fn moon_frame(body_idx: usize, anim_time: f32) -> usize {
    let tick = (anim_time.max(0.0) * 4.0) as usize;
    (tick.wrapping_add(body_idx.wrapping_mul(9))) % MOON_FRAMES
}

pub fn moon_uv(frame: usize) -> Rect {
    let frame = frame % MOON_FRAMES;
    let col = frame % MOON_COLS;
    let row = (frame / MOON_COLS) % MOON_ROWS;
    let w = 1.0 / MOON_COLS as f32;
    let h = 1.0 / MOON_ROWS as f32;
    Rect::from_min_size(
        Pos2::new(col as f32 * w, row as f32 * h),
        Vec2::new(w, h),
    )
}

fn full_uv() -> Rect {
    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0))
}

fn decode_rgba(bytes: &[u8]) -> ColorImage {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::ALPHA);
    let mut reader = decoder.read_info().expect("solar art PNG header");
    let mut buffer = vec![0; reader
        .output_buffer_size()
        .expect("solar art output size")];
    let info = reader.next_frame(&mut buffer).expect("solar art PNG decode");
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
        other => panic!("unsupported solar art colour type: {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::solar_system::BodyKind;

    #[test]
    fn planet_assets_decode_at_their_authored_size() {
        for (name, bytes) in [
            ("Terran", TERRAN_PNG),
            ("Lava", LAVA_PNG),
            ("Ice", ICE_PNG),
            ("Baren", BAREN_PNG),
            ("Black hole", BLACK_HOLE_PNG),
            ("Moon atlas", MOON_ATLAS_PNG),
        ] {
            let image = decode_rgba(bytes);
            if name == "Moon atlas" {
                assert_eq!(image.size, [384, 384], "{name}");
            } else {
                assert_eq!(image.size, [48, 48], "{name}");
            }
            assert!(
                image.pixels.iter().any(|p| p.a() > 0),
                "{name} decoded fully transparent"
            );
        }
    }

    #[test]
    fn terran_palette_transparency_is_expanded() {
        let image = decode_rgba(TERRAN_PNG);
        // The authored Earth sits inside a transparent corner ring.
        assert_eq!(image.pixels[0].a(), 0);
        assert!(image
            .pixels
            .iter()
            .filter(|p| p.a() > 0)
            .count()
            > 48 * 48 / 3);
    }

    #[test]
    fn real_bodies_map_to_the_uploaded_art() {
        assert_eq!(body_plan(0, "Sun", BodyKind::Star, 0.0), BodyPlan::Sun);
        assert_eq!(body_plan(3, "Earth", BodyKind::Terrestrial, 0.0), BodyPlan::Terran);
        assert_eq!(
            body_plan(4, "Moon", BodyKind::Moon, 0.0),
            BodyPlan::Moon {
                frame: 36,
                tint: Color32::WHITE
            }
        );
        assert_eq!(body_plan(8, "Io", BodyKind::Moon, 0.0), BodyPlan::Lava);
        assert_eq!(body_plan(9, "Europa", BodyKind::Moon, 0.0), BodyPlan::Ice);
        assert_eq!(
            body_plan(5, "Mars", BodyKind::Terrestrial, 0.0),
            BodyPlan::Baren(Color32::from_rgb(238, 150, 116))
        );
        assert_eq!(
            body_plan(2, "Venus", BodyKind::Terrestrial, 0.0),
            BodyPlan::Fallback
        );
        assert_eq!(
            body_plan(6, "Jupiter", BodyKind::GasGiant, 0.0),
            BodyPlan::Fallback
        );
    }

    #[test]
    fn moon_frames_are_all_inside_the_atlas_and_change() {
        let mut seen = std::collections::HashSet::new();
        for frame in 0..MOON_FRAMES {
            let uv = moon_uv(frame);
            assert!(uv.min.x >= 0.0 && uv.min.y >= 0.0);
            assert!(uv.max.x <= 1.0 + 1e-6 && uv.max.y <= 1.0 + 1e-6);
            seen.insert((
                (uv.min.x * 1000.0) as i32,
                (uv.min.y * 1000.0) as i32,
            ));
        }
        assert_eq!(seen.len(), MOON_FRAMES);
        assert_ne!(moon_uv(0), moon_uv(30));
        assert_eq!(moon_uv(MOON_FRAMES), moon_uv(0));
    }

    #[test]
    fn moon_animation_frame_advances_with_time() {
        let a = moon_frame(4, 0.0);
        let b = moon_frame(4, 1.0);
        assert_ne!(a, b);
        assert!(a < MOON_FRAMES && b < MOON_FRAMES);
    }
}
