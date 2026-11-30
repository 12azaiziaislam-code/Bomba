//! Live pixel motion drawn on top of the authored sprites.
//!
//! The atlases stay four gait cells wide. This pass adds the motions that do
//! not belong in a packed sheet: footfall dust, tool chips, a breath wisp,
//! an alert tick, court sparks and a birth glow. Colour comes from the
//! citizen's culture, and the phase comes from the pose plus a per-person
//! offset, so a crowd does not pulse in lockstep.

use eframe::egui::{Color32, Painter, Pos2, Rect, Stroke};

use crate::sim::civilization::CultureStyle;
use crate::ui::actor_anim::CitizenPose;

/// Which overlay a pose asks for. `None` is death and the poses that already
/// carry their own particles elsewhere.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotionKind {
    Footfall,
    WorkChips,
    Breath,
    Alert,
    Court,
    Birth,
    None,
}

impl MotionKind {
    pub const ALL: [MotionKind; 7] = [
        MotionKind::Footfall,
        MotionKind::WorkChips,
        MotionKind::Breath,
        MotionKind::Alert,
        MotionKind::Court,
        MotionKind::Birth,
        MotionKind::None,
    ];
}

/// Map every authored citizen pose onto one live motion.
pub fn motion_kind(pose: CitizenPose) -> MotionKind {
    match pose {
        CitizenPose::Walk | CitizenPose::Carry | CitizenPose::Pregnant => MotionKind::Footfall,
        CitizenPose::Work | CitizenPose::Build | CitizenPose::Farm | CitizenPose::Fight => {
            // Fight has its own sharper tick; the tool poses throw chips.
            if pose == CitizenPose::Fight {
                MotionKind::Alert
            } else {
                MotionKind::WorkChips
            }
        }
        CitizenPose::Idle | CitizenPose::Child | CitizenPose::Elder => MotionKind::Breath,
        CitizenPose::Court => MotionKind::Court,
        CitizenPose::Birth => MotionKind::Birth,
        CitizenPose::Death => MotionKind::None,
    }
}

/// Dust and thread colours. One triple per culture so a mixed village does
/// not share a single grey puff.
pub fn culture_tint(culture: CultureStyle) -> [u8; 3] {
    match culture {
        CultureStyle::Timberland => [132, 96, 58],
        CultureStyle::Sunstone => [206, 138, 64],
        CultureStyle::Verdant => [86, 150, 78],
        CultureStyle::Highland => [156, 174, 196],
    }
}

fn phase(anim_time: f32, seed: u64) -> f32 {
    if !anim_time.is_finite() {
        return 0.0;
    }
    let offset = ((seed % 997) as f32) * 0.017;
    anim_time + offset
}

fn dot(painter: &Painter, center: Pos2, radius: f32, rgb: [u8; 3], alpha: u8) {
    if radius < 0.4 || alpha == 0 {
        return;
    }
    painter.circle_filled(
        center,
        radius,
        Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], alpha),
    );
}

/// Draw the overlay for one on-screen citizen. Below 11 px/tile the marks are
/// smaller than a pixel and are skipped.
pub fn draw_citizen_motion(
    painter: &Painter,
    feet: Pos2,
    zoom: f32,
    pose: CitizenPose,
    frame: u8,
    culture: CultureStyle,
    anim_time: f32,
    seed: u64,
) {
    if !zoom.is_finite() || zoom < 11.0 || !feet.x.is_finite() || !feet.y.is_finite() {
        return;
    }
    let kind = motion_kind(pose);
    if kind == MotionKind::None {
        return;
    }
    let tint = culture_tint(culture);
    let t = phase(anim_time, seed);
    let px = (zoom * 0.045).clamp(1.1, 3.2);
    let step = (frame % 4) as f32;
    match kind {
        MotionKind::Footfall => {
            // Dust kicks off the trailing foot. Contacts (even frames) plant
            // a wider pair; passing frames lift one side.
            let side = if frame % 2 == 0 { -1.0 } else { 1.0 };
            let lift = if frame % 2 == 0 { 0.0 } else { px * 1.6 };
            let puff = ((t * 6.0).sin().abs() * 90.0) as u8 + 40;
            dot(
                painter,
                Pos2::new(feet.x + side * px * (1.2 + step * 0.15), feet.y - lift),
                px * 0.85,
                tint,
                puff,
            );
            dot(
                painter,
                Pos2::new(feet.x - side * px * 0.4, feet.y + px * 0.2),
                px * 0.45,
                [tint[0], tint[1], (tint[2] as u16 + 30).min(255) as u8],
                puff / 2,
            );
        }
        MotionKind::WorkChips => {
            let swing = if frame % 2 == 0 { -1.0 } else { 1.0 };
            let hand = Pos2::new(feet.x + swing * px * 2.2, feet.y - px * 7.5);
            for i in 0..3 {
                let along = (t * 9.0 + i as f32).sin();
                let chip = Pos2::new(hand.x + along * px * 1.4, hand.y - i as f32 * px * 0.9);
                let alpha = (150.0 - i as f32 * 40.0) as u8;
                dot(painter, chip, px * (0.7 - i as f32 * 0.12), tint, alpha);
            }
        }
        MotionKind::Breath => {
            let rise = (t * 1.6).sin().max(0.0);
            let wisp = Pos2::new(feet.x + px * 0.3, feet.y - px * (8.2 + rise * 1.4));
            dot(painter, wisp, px * (0.55 + rise * 0.35), tint, (50.0 + rise * 70.0) as u8);
        }
        MotionKind::Alert => {
            let tick = (t * 10.0).sin().abs();
            let mark = Pos2::new(feet.x, feet.y - px * 9.0);
            painter.line_segment(
                [
                    Pos2::new(mark.x - px, mark.y),
                    Pos2::new(mark.x + px, mark.y - px * tick),
                ],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(232, 86, 64, 180)),
            );
            dot(painter, mark, px * 0.4, [232, 196, 96], (80.0 + tick * 120.0) as u8);
        }
        MotionKind::Court => {
            for i in 0..3 {
                let a = t * 2.2 + i as f32 * 2.1;
                let spark = Pos2::new(
                    feet.x + a.cos() * px * 2.4,
                    feet.y - px * 8.0 + a.sin() * px * 1.1,
                );
                dot(
                    painter,
                    spark,
                    px * 0.45,
                    [236, 150, 170],
                    (90.0 + (a.sin().abs() * 80.0)) as u8,
                );
            }
        }
        MotionKind::Birth => {
            let glow = Rect::from_center_size(
                Pos2::new(feet.x, feet.y - px * 4.0),
                eframe::egui::Vec2::new(px * 3.2, px * (1.2 + (t * 3.0).sin().abs())),
            );
            painter.rect_filled(
                glow,
                px,
                Color32::from_rgba_unmultiplied(255, 228, 186, 70),
            );
        }
        MotionKind::None => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_pose_has_one_motion_and_the_four_cultures_differ() {
        let mut seen = [false; 7];
        for pose in CitizenPose::ALL {
            let kind = motion_kind(pose);
            seen[kind as usize] = true;
            assert!(MotionKind::ALL.contains(&kind));
        }
        assert!(seen.iter().all(|on| *on), "a motion kind is unused");
        let mut tints = std::collections::HashSet::new();
        for culture in [
            CultureStyle::Timberland,
            CultureStyle::Sunstone,
            CultureStyle::Verdant,
            CultureStyle::Highland,
        ] {
            tints.insert(culture_tint(culture));
        }
        assert_eq!(tints.len(), 4);
    }
}
