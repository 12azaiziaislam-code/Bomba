//! Pixel icon set for the space program.
//!
//! The design manifest reserved eighteen slots for off-world buildings, colony
//! markers, mission profiles and solar-body glyphs. This module authors them as
//! real pixel art: one deterministic 20x20 RGBA cell each, packed into a single
//! 120x60 atlas texture and drawn at integer sizes by the space panel and the
//! off-world surface view.
//!
//! Every icon keeps a transparent one-pixel margin, a dark one-pixel outline
//! and a silhouette that stays readable without colour: a pad with a rocket, a
//! dome, a tower, a dish, a balloon, a derrick, a crescent and so on. The
//! [`SpaceIcon::id`] strings match `design/atlas_manifest.json` one for one.

use super::pixel_sprites::PixelCanvas;
use crate::sim::solar_system::BodyKind;
use crate::sim::space::{ColonyKind, MissionKind, OffworldBldKind};
use eframe::egui::{self, pos2, Color32, ColorImage, Rect, TextureHandle, TextureOptions, Vec2};

/// Edge length of one icon cell, in pixels.
pub const ICON_SIZE: usize = 20;
/// Icon columns in the packed atlas.
pub const ATLAS_COLS: usize = 6;
/// Icon rows in the packed atlas.
pub const ATLAS_ROWS: usize = 3;
/// Packed atlas width, in pixels.
pub const ATLAS_WIDTH: usize = ICON_SIZE * ATLAS_COLS;
/// Packed atlas height, in pixels.
pub const ATLAS_HEIGHT: usize = ICON_SIZE * ATLAS_ROWS;
/// Number of authored icons; also the number of atlas cells.
pub const ICON_COUNT: usize = ATLAS_COLS * ATLAS_ROWS;

const INK: [u8; 4] = [17, 16, 23, 255];
const WHITE: [u8; 4] = [238, 244, 252, 255];
const LIGHT: [u8; 4] = [184, 198, 218, 255];
const STEEL: [u8; 4] = [116, 132, 156, 255];
const DARK_STEEL: [u8; 4] = [64, 76, 98, 255];
const GOLD: [u8; 4] = [232, 190, 92, 255];
const AMBER: [u8; 4] = [220, 150, 66, 255];
const GREEN: [u8; 4] = [92, 208, 140, 255];
const DARK_GREEN: [u8; 4] = [42, 122, 88, 255];
const CYAN: [u8; 4] = [104, 204, 238, 255];
const BLUE: [u8; 4] = [76, 144, 228, 255];
const RED: [u8; 4] = [216, 92, 78, 255];
const RUST: [u8; 4] = [188, 104, 66, 255];
const VIOLET: [u8; 4] = [172, 136, 232, 255];
const PALE: [u8; 4] = [208, 210, 198, 255];
const ROCK: [u8; 4] = [134, 126, 116, 255];
const DARK_ROCK: [u8; 4] = [92, 86, 82, 255];
const CREAM: [u8; 4] = [240, 224, 184, 255];

/// The eighteen authored space icons, in atlas order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum SpaceIcon {
    // Off-world buildings (4).
    LandingPad = 0,
    Biodome = 1,
    TerraTower = 2,
    ResearchLab = 3,
    // Colony kinds (3).
    ColonySurface = 4,
    ColonyAerostat = 5,
    ColonyMining = 6,
    // Mission profiles (6).
    MissionMoonOutpost = 7,
    MissionMarsColony = 8,
    MissionAsteroidMine = 9,
    MissionGasGiantStation = 10,
    MissionBodyOutpost = 11,
    MissionSupplyRun = 12,
    // Solar bodies (5).
    BodyStar = 13,
    BodyTerrestrial = 14,
    BodyGasGiant = 15,
    BodyMoon = 16,
    BodyAsteroidBelt = 17,
}

/// Coarse grouping used by the design inventory and by the panel legends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpaceIconCategory {
    Building,
    Colony,
    Mission,
    Body,
}

impl SpaceIcon {
    /// Atlas order. Index in this array is the atlas cell index.
    pub const ALL: [Self; ICON_COUNT] = [
        Self::LandingPad,
        Self::Biodome,
        Self::TerraTower,
        Self::ResearchLab,
        Self::ColonySurface,
        Self::ColonyAerostat,
        Self::ColonyMining,
        Self::MissionMoonOutpost,
        Self::MissionMarsColony,
        Self::MissionAsteroidMine,
        Self::MissionGasGiantStation,
        Self::MissionBodyOutpost,
        Self::MissionSupplyRun,
        Self::BodyStar,
        Self::BodyTerrestrial,
        Self::BodyGasGiant,
        Self::BodyMoon,
        Self::BodyAsteroidBelt,
    ];

    /// Stable identifier, matching the design manifest.
    pub fn id(self) -> &'static str {
        match self {
            Self::LandingPad => "space/building/landing_pad",
            Self::Biodome => "space/building/biodome",
            Self::TerraTower => "space/building/terra_tower",
            Self::ResearchLab => "space/building/research_lab",
            Self::ColonySurface => "space/colony/surface",
            Self::ColonyAerostat => "space/colony/aerostat",
            Self::ColonyMining => "space/colony/mining_outpost",
            Self::MissionMoonOutpost => "space/mission/moon_outpost",
            Self::MissionMarsColony => "space/mission/mars_colony",
            Self::MissionAsteroidMine => "space/mission/asteroid_mine",
            Self::MissionGasGiantStation => "space/mission/gas_giant_station",
            Self::MissionBodyOutpost => "space/mission/body_outpost",
            Self::MissionSupplyRun => "space/mission/supply_run",
            Self::BodyStar => "space/body/star",
            Self::BodyTerrestrial => "space/body/terrestrial",
            Self::BodyGasGiant => "space/body/gas_giant",
            Self::BodyMoon => "space/body/moon",
            Self::BodyAsteroidBelt => "space/body/asteroid_belt",
        }
    }

    pub fn category(self) -> SpaceIconCategory {
        match self {
            Self::LandingPad | Self::Biodome | Self::TerraTower | Self::ResearchLab => {
                SpaceIconCategory::Building
            }
            Self::ColonySurface | Self::ColonyAerostat | Self::ColonyMining => {
                SpaceIconCategory::Colony
            }
            Self::MissionMoonOutpost
            | Self::MissionMarsColony
            | Self::MissionAsteroidMine
            | Self::MissionGasGiantStation
            | Self::MissionBodyOutpost
            | Self::MissionSupplyRun => SpaceIconCategory::Mission,
            Self::BodyStar
            | Self::BodyTerrestrial
            | Self::BodyGasGiant
            | Self::BodyMoon
            | Self::BodyAsteroidBelt => SpaceIconCategory::Body,
        }
    }

    /// English tooltip / fallback label.
    pub fn label(self) -> &'static str {
        match self {
            Self::LandingPad => "Landing pad",
            Self::Biodome => "Biodome",
            Self::TerraTower => "Terraforming tower",
            Self::ResearchLab => "Research lab",
            Self::ColonySurface => "Surface colony",
            Self::ColonyAerostat => "Aerostat cloud city",
            Self::ColonyMining => "Belt mining outpost",
            Self::MissionMoonOutpost => "Lunar outpost",
            Self::MissionMarsColony => "Mars colony",
            Self::MissionAsteroidMine => "Belt mining rig",
            Self::MissionGasGiantStation => "Orbital habitat",
            Self::MissionBodyOutpost => "Surface expedition",
            Self::MissionSupplyRun => "Supply run",
            Self::BodyStar => "Star",
            Self::BodyTerrestrial => "Terrestrial planet",
            Self::BodyGasGiant => "Gas giant",
            Self::BodyMoon => "Moon",
            Self::BodyAsteroidBelt => "Asteroid belt",
        }
    }

    /// Atlas cell index. Kept in sync with the declared discriminants.
    pub fn index(self) -> usize {
        self as usize
    }

    pub fn for_offworld_building(kind: OffworldBldKind) -> Self {
        match kind {
            OffworldBldKind::LandingPad => Self::LandingPad,
            OffworldBldKind::Biodome => Self::Biodome,
            OffworldBldKind::TerraTower => Self::TerraTower,
            OffworldBldKind::ResearchLab => Self::ResearchLab,
        }
    }

    pub fn for_colony_kind(kind: ColonyKind) -> Self {
        match kind {
            ColonyKind::Surface => Self::ColonySurface,
            ColonyKind::Aerostat => Self::ColonyAerostat,
            ColonyKind::MiningOutpost => Self::ColonyMining,
        }
    }

    pub fn for_mission_kind(kind: MissionKind) -> Self {
        match kind {
            MissionKind::MoonOutpost => Self::MissionMoonOutpost,
            MissionKind::MarsColony => Self::MissionMarsColony,
            MissionKind::AsteroidMine => Self::MissionAsteroidMine,
            MissionKind::GasGiantStation => Self::MissionGasGiantStation,
            MissionKind::BodyOutpost => Self::MissionBodyOutpost,
            MissionKind::SupplyRun => Self::MissionSupplyRun,
        }
    }

    pub fn for_body_kind(kind: BodyKind) -> Self {
        match kind {
            BodyKind::Star => Self::BodyStar,
            BodyKind::Terrestrial => Self::BodyTerrestrial,
            BodyKind::GasGiant => Self::BodyGasGiant,
            BodyKind::Moon => Self::BodyMoon,
            BodyKind::AsteroidBelt => Self::BodyAsteroidBelt,
        }
    }
}

/// Text shown when an icon is unavailable. The space panel keeps its written
/// labels, so a missing atlas degrades to words rather than an empty row.
pub fn tooltip_or(icon: Option<SpaceIcon>, fallback: &'static str) -> &'static str {
    icon.map(SpaceIcon::label).unwrap_or(fallback)
}

// ---------------------------------------------------------------------------
// Authoring helpers
// ---------------------------------------------------------------------------

fn vline(c: &mut PixelCanvas, x: i32, y0: i32, y1: i32, color: [u8; 4]) {
    for y in y0..=y1 {
        c.set(x, y, color);
    }
}

fn line(c: &mut PixelCanvas, mut x0: i32, mut y0: i32, x1: i32, y1: i32, color: [u8; 4]) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        c.set(x0, y0, color);
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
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

fn disc(c: &mut PixelCanvas, cx: i32, cy: i32, r: i32, color: [u8; 4]) {
    c.fill_circle(cx, cy, r, color);
}

fn carve_disc(c: &mut PixelCanvas, cx: i32, cy: i32, r: i32) {
    let r2 = r * r;
    for y in (cy - r)..=(cy + r) {
        for x in (cx - r)..=(cx + r) {
            if (x - cx) * (x - cx) + (y - cy) * (y - cy) <= r2 {
                c.set(x, y, [0, 0, 0, 0]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Individual designs
// ---------------------------------------------------------------------------

fn draw_landing_pad(c: &mut PixelCanvas) {
    // Wide deck on three legs: unmistakable launch infrastructure.
    c.fill_rect(2, 12, 16, 3, STEEL);
    c.hline(3, 16, 12, LIGHT);
    c.hline(5, 14, 13, GOLD);
    c.fill_rect(4, 15, 2, 3, DARK_STEEL);
    c.fill_rect(9, 15, 2, 3, DARK_STEEL);
    c.fill_rect(14, 15, 2, 3, DARK_STEEL);
    // Landed rocket.
    c.fill_rect(9, 2, 2, 1, WHITE);
    c.fill_rect(8, 3, 4, 9, WHITE);
    c.fill_rect(8, 3, 1, 8, LIGHT);
    c.fill_rect(6, 8, 2, 4, RED);
    c.fill_rect(12, 8, 2, 4, RED);
    c.fill_rect(9, 5, 2, 2, CYAN);
    c.hline(8, 11, 11, STEEL);
    c.fill_rect(9, 12, 2, 1, DARK_STEEL);
}

fn draw_biodome(c: &mut PixelCanvas) {
    // Glass dome with a heavy airlock base. The dome is drawn row by row so it
    // ends exactly on the foundation instead of bulging below it.
    for (y, x0, x1) in [
        (4, 8, 11),
        (5, 7, 12),
        (6, 6, 13),
        (7, 5, 14),
        (8, 4, 15),
        (9, 4, 15),
        (10, 3, 16),
        (11, 3, 16),
        (12, 3, 16),
    ] {
        c.hline(x0, x1, y, GREEN);
    }
    vline(c, 6, 7, 11, LIGHT);
    vline(c, 12, 7, 11, LIGHT);
    c.hline(6, 12, 6, LIGHT);
    c.fill_rect(2, 13, 16, 3, STEEL);
    c.hline(3, 16, 13, LIGHT);
    c.fill_rect(4, 15, 2, 1, DARK_STEEL);
    c.fill_rect(8, 10, 3, 3, DARK_STEEL);
    c.fill_rect(9, 11, 1, 2, CYAN);
    c.fill_rect(13, 15, 2, 1, DARK_STEEL);
    // Pressure vent.
    c.fill_rect(12, 4, 2, 1, LIGHT);
}

fn draw_terra_tower(c: &mut PixelCanvas) {
    // Tall tapered tower: silhouette alone reads as terraforming.
    c.fill_rect(9, 2, 1, 3, LIGHT);
    c.set(9, 2, GOLD);
    c.fill_rect(8, 5, 4, 4, LIGHT);
    c.fill_rect(7, 9, 6, 3, STEEL);
    c.fill_rect(6, 12, 8, 3, DARK_STEEL);
    c.hline(8, 11, 6, GREEN);
    c.hline(7, 12, 9, GREEN);
    c.hline(6, 13, 12, GREEN);
    c.fill_rect(4, 15, 12, 2, STEEL);
    c.hline(5, 14, 15, LIGHT);
    line(c, 6, 12, 3, 15, STEEL);
    line(c, 13, 12, 16, 15, STEEL);
    c.set(7, 10, CYAN);
    c.set(12, 10, CYAN);
}

fn draw_research_lab(c: &mut PixelCanvas) {
    // Squat lab block with a telescope dish; low and wide versus the tower.
    c.fill_rect(3, 9, 14, 6, STEEL);
    c.hline(4, 15, 9, LIGHT);
    c.fill_rect(3, 14, 14, 1, DARK_STEEL);
    c.fill_rect(5, 11, 2, 2, CYAN);
    c.fill_rect(8, 11, 2, 2, CYAN);
    c.fill_rect(12, 12, 3, 3, DARK_STEEL);
    c.set(13, 13, GOLD);
    // Dish mast and curved receiver.
    vline(c, 13, 5, 8, LIGHT);
    line(c, 11, 3, 15, 3, WHITE);
    c.set(10, 4, WHITE);
    c.set(16, 4, WHITE);
    line(c, 11, 5, 12, 4, CYAN);
    line(c, 15, 5, 14, 4, CYAN);
    c.fill_rect(6, 7, 2, 2, VIOLET);
    c.set(6, 7, WHITE);
}

fn draw_colony_surface(c: &mut PixelCanvas) {
    // A cluster of domes on a shared foundation.
    c.fill_rect(2, 13, 16, 3, STEEL);
    c.hline(3, 16, 13, LIGHT);
    disc(c, 4, 13, 2, GREEN);
    disc(c, 15, 13, 2, GREEN);
    disc(c, 9, 10, 5, GREEN);
    vline(c, 6, 7, 11, LIGHT);
    vline(c, 12, 7, 11, LIGHT);
    c.set(8, 11, CYAN);
    c.set(10, 11, CYAN);
    c.set(4, 12, CYAN);
    c.set(15, 12, CYAN);
    c.fill_rect(8, 14, 3, 2, DARK_STEEL);
    c.set(9, 15, CYAN);
    // Settlement flag.
    vline(c, 9, 2, 4, LIGHT);
    c.fill_rect(10, 2, 4, 3, GOLD);
}

fn draw_colony_aerostat(c: &mut PixelCanvas) {
    // Floating envelope over a gondola: nothing touches the ground.
    disc(c, 9, 6, 4, VIOLET);
    c.fill_rect(3, 6, 14, 2, VIOLET);
    c.hline(4, 14, 4, LIGHT);
    c.hline(4, 14, 6, CYAN);
    vline(c, 5, 8, 11, LIGHT);
    vline(c, 13, 8, 11, LIGHT);
    c.fill_rect(6, 11, 8, 4, STEEL);
    c.hline(6, 13, 14, DARK_STEEL);
    c.fill_rect(7, 12, 2, 2, CYAN);
    c.fill_rect(11, 12, 2, 2, CYAN);
    c.fill_rect(9, 15, 2, 1, GOLD);
}

fn draw_colony_mining(c: &mut PixelCanvas) {
    // Anchored asteroid plus a timber derrick.
    disc(c, 7, 12, 5, ROCK);
    disc(c, 4, 10, 2, ROCK);
    disc(c, 10, 14, 3, ROCK);
    c.set(5, 11, GOLD);
    c.set(8, 13, GOLD);
    c.set(9, 9, CYAN);
    c.set(6, 14, DARK_ROCK);
    line(c, 11, 16, 13, 5, STEEL);
    line(c, 16, 16, 15, 5, STEEL);
    line(c, 12, 7, 15, 7, LIGHT);
    line(c, 11, 11, 16, 11, LIGHT);
    vline(c, 14, 6, 15, LIGHT);
    c.set(14, 4, GOLD);
    c.hline(10, 17, 16, DARK_STEEL);
}

fn draw_mission_moon_outpost(c: &mut PixelCanvas) {
    // Crescent moon with a small planted outpost.
    disc(c, 8, 8, 6, PALE);
    carve_disc(c, 12, 6, 5);
    c.set(4, 9, DARK_ROCK);
    c.set(6, 12, DARK_ROCK);
    c.set(3, 7, DARK_ROCK);
    c.fill_rect(12, 14, 4, 2, STEEL);
    disc(c, 14, 14, 2, GREEN);
    c.set(14, 14, CYAN);
    vline(c, 17, 10, 15, LIGHT);
    c.fill_rect(14, 10, 3, 2, GOLD);
}

fn draw_mission_mars_colony(c: &mut PixelCanvas) {
    // Rust planet with two pressurised domes on the lit limb.
    disc(c, 9, 9, 6, RUST);
    disc(c, 7, 7, 2, AMBER);
    c.hline(8, 13, 4, CREAM);
    line(c, 13, 5, 15, 8, AMBER);
    c.fill_rect(5, 6, 2, 2, DARK_GREEN);
    disc(c, 6, 11, 2, WHITE);
    disc(c, 12, 12, 2, LIGHT);
    c.set(6, 11, CYAN);
    c.set(12, 12, CYAN);
    c.fill_rect(5, 13, 2, 1, STEEL);
    c.fill_rect(11, 14, 2, 1, STEEL);
}

fn draw_mission_asteroid_mine(c: &mut PixelCanvas) {
    // Pickaxe striking an ore-bearing rock.
    line(c, 11, 3, 16, 3, LIGHT);
    c.set(10, 4, LIGHT);
    c.set(17, 4, LIGHT);
    line(c, 12, 5, 5, 14, AMBER);
    line(c, 13, 5, 6, 14, AMBER);
    disc(c, 13, 14, 3, ROCK);
    disc(c, 10, 15, 2, ROCK);
    c.set(13, 13, GOLD);
    c.set(15, 15, GOLD);
    c.set(11, 15, CYAN);
    c.set(14, 16, DARK_ROCK);
}

fn draw_mission_gas_giant_station(c: &mut PixelCanvas) {
    // Banded giant with a ring and a small orbital station.
    disc(c, 9, 11, 5, [150, 188, 232, 255]);
    c.hline(5, 13, 9, BLUE);
    c.hline(5, 13, 11, LIGHT);
    c.hline(6, 12, 13, BLUE);
    line(c, 2, 14, 17, 8, CREAM);
    line(c, 2, 13, 16, 7, [200, 186, 150, 255]);
    c.fill_rect(14, 3, 3, 3, LIGHT);
    c.hline(11, 13, 4, CYAN);
    c.set(15, 2, WHITE);
    c.set(14, 4, GOLD);
}

fn draw_mission_body_outpost(c: &mut PixelCanvas) {
    // Generic expedition: flag, mound and a small shelter.
    c.hline(3, 15, 16, DARK_ROCK);
    c.hline(5, 13, 15, ROCK);
    c.hline(7, 11, 14, ROCK);
    vline(c, 9, 3, 14, LIGHT);
    c.fill_rect(10, 3, 5, 3, GOLD);
    c.set(14, 4, AMBER);
    disc(c, 5, 13, 3, GREEN);
    c.set(5, 13, CYAN);
    c.set(6, 12, LIGHT);
    c.fill_rect(3, 15, 2, 1, STEEL);
}

fn draw_mission_supply_run(c: &mut PixelCanvas) {
    // Downward delivery arrow above a strapped cargo crate.
    c.fill_rect(9, 2, 2, 4, GOLD);
    c.fill_rect(7, 6, 6, 1, GOLD);
    c.fill_rect(8, 7, 4, 1, GOLD);
    c.fill_rect(9, 8, 2, 1, GOLD);
    c.fill_rect(4, 10, 12, 7, AMBER);
    c.hline(4, 15, 10, GOLD);
    vline(c, 9, 10, 16, DARK_STEEL);
    vline(c, 10, 10, 16, DARK_STEEL);
    c.hline(4, 15, 13, DARK_STEEL);
    c.set(5, 11, LIGHT);
    c.set(14, 11, LIGHT);
    c.set(5, 15, LIGHT);
    c.set(14, 15, LIGHT);
}

fn draw_body_star(c: &mut PixelCanvas) {
    // Radiant core with eight short rays.
    disc(c, 9, 9, 5, GOLD);
    disc(c, 9, 9, 3, [255, 244, 186, 255]);
    c.set(8, 7, WHITE);
    vline(c, 9, 2, 4, GOLD);
    vline(c, 9, 14, 16, GOLD);
    c.hline(2, 4, 9, GOLD);
    c.hline(14, 16, 9, GOLD);
    line(c, 4, 4, 6, 6, GOLD);
    line(c, 12, 12, 14, 14, GOLD);
    line(c, 14, 4, 12, 6, GOLD);
    line(c, 6, 12, 4, 14, GOLD);
}

fn draw_body_terrestrial(c: &mut PixelCanvas) {
    // Ocean world with continents, ice cap and an atmosphere highlight.
    disc(c, 9, 9, 6, BLUE);
    disc(c, 6, 7, 2, GREEN);
    disc(c, 11, 11, 2, GREEN);
    c.set(12, 6, GREEN);
    c.hline(7, 10, 4, WHITE);
    c.set(6, 5, WHITE);
    c.set(11, 5, WHITE);
    line(c, 13, 4, 15, 7, CYAN);
    c.set(13, 4, WHITE);
    c.set(5, 12, DARK_GREEN);
    c.set(4, 10, CYAN);
}

fn draw_body_gas_giant(c: &mut PixelCanvas) {
    // Banded giant plus a bright ring; silhouette differs from the plain globe.
    disc(c, 9, 9, 6, [214, 170, 104, 255]);
    c.hline(4, 13, 6, [180, 130, 78, 255]);
    c.hline(4, 13, 9, [236, 196, 128, 255]);
    c.hline(5, 12, 12, [180, 130, 78, 255]);
    line(c, 2, 14, 17, 8, CREAM);
    line(c, 2, 13, 16, 7, [208, 192, 158, 255]);
    c.set(6, 5, [240, 214, 166, 255]);
    c.set(10, 14, [150, 110, 68, 255]);
}

fn draw_body_moon(c: &mut PixelCanvas) {
    // Crescent with craters; no atmosphere arc.
    disc(c, 9, 9, 6, PALE);
    carve_disc(c, 12, 7, 5);
    c.set(4, 9, DARK_ROCK);
    c.set(6, 12, DARK_ROCK);
    c.set(3, 7, DARK_ROCK);
    c.set(5, 13, [160, 160, 152, 255]);
}

fn draw_body_asteroid_belt(c: &mut PixelCanvas) {
    // Dotted orbit with several irregular rocks and a trace of ore.
    for x in (2..18).step_by(3) {
        c.set(x, 10, [120, 132, 152, 255]);
    }
    disc(c, 5, 12, 2, ROCK);
    disc(c, 10, 7, 2, ROCK);
    disc(c, 15, 12, 2, ROCK);
    disc(c, 9, 15, 1, DARK_ROCK);
    disc(c, 16, 6, 1, DARK_ROCK);
    c.set(4, 13, GOLD);
    c.set(10, 8, CYAN);
    c.set(15, 11, GOLD);
}

fn draw_icon(icon: SpaceIcon) -> PixelCanvas {
    let mut canvas = PixelCanvas::new(ICON_SIZE, ICON_SIZE);
    match icon {
        SpaceIcon::LandingPad => draw_landing_pad(&mut canvas),
        SpaceIcon::Biodome => draw_biodome(&mut canvas),
        SpaceIcon::TerraTower => draw_terra_tower(&mut canvas),
        SpaceIcon::ResearchLab => draw_research_lab(&mut canvas),
        SpaceIcon::ColonySurface => draw_colony_surface(&mut canvas),
        SpaceIcon::ColonyAerostat => draw_colony_aerostat(&mut canvas),
        SpaceIcon::ColonyMining => draw_colony_mining(&mut canvas),
        SpaceIcon::MissionMoonOutpost => draw_mission_moon_outpost(&mut canvas),
        SpaceIcon::MissionMarsColony => draw_mission_mars_colony(&mut canvas),
        SpaceIcon::MissionAsteroidMine => draw_mission_asteroid_mine(&mut canvas),
        SpaceIcon::MissionGasGiantStation => draw_mission_gas_giant_station(&mut canvas),
        SpaceIcon::MissionBodyOutpost => draw_mission_body_outpost(&mut canvas),
        SpaceIcon::MissionSupplyRun => draw_mission_supply_run(&mut canvas),
        SpaceIcon::BodyStar => draw_body_star(&mut canvas),
        SpaceIcon::BodyTerrestrial => draw_body_terrestrial(&mut canvas),
        SpaceIcon::BodyGasGiant => draw_body_gas_giant(&mut canvas),
        SpaceIcon::BodyMoon => draw_body_moon(&mut canvas),
        SpaceIcon::BodyAsteroidBelt => draw_body_asteroid_belt(&mut canvas),
    }
    // Every icon gets the same deterministic one-pixel ink outline.
    canvas.apply_outline(INK);
    canvas
}

/// Raw RGBA pixels of one 20x20 icon, transparent outside the content margin.
pub fn icon_rgba(icon: SpaceIcon) -> [u8; ICON_SIZE * ICON_SIZE * 4] {
    let canvas = draw_icon(icon);
    let mut out = [0u8; ICON_SIZE * ICON_SIZE * 4];
    out.copy_from_slice(&canvas.data);
    out
}

/// Packed, deterministic RGBA atlas: six columns by three rows of 20x20 cells.
pub fn atlas_rgba() -> Vec<u8> {
    let mut out = vec![0u8; ATLAS_WIDTH * ATLAS_HEIGHT * 4];
    for icon in SpaceIcon::ALL {
        let cell = icon_rgba(icon);
        let col = icon.index() % ATLAS_COLS;
        let row = icon.index() / ATLAS_COLS;
        for y in 0..ICON_SIZE {
            let src = y * ICON_SIZE * 4;
            let dst = ((row * ICON_SIZE + y) * ATLAS_WIDTH + col * ICON_SIZE) * 4;
            out[dst..dst + ICON_SIZE * 4].copy_from_slice(&cell[src..src + ICON_SIZE * 4]);
        }
    }
    out
}

/// Single-texture icon atlas shared through egui's temporary data store.
#[derive(Clone)]
pub struct SpaceIconAtlas {
    texture: TextureHandle,
}

impl SpaceIconAtlas {
    pub fn build(ctx: &egui::Context) -> Self {
        let image = ColorImage::from_rgba_unmultiplied([ATLAS_WIDTH, ATLAS_HEIGHT], &atlas_rgba());
        Self {
            texture: ctx.load_texture("space_icons", image, TextureOptions::NEAREST),
        }
    }

    /// Build once per egui context, then clone the cheap texture handle.
    pub fn get(ctx: &egui::Context) -> Self {
        let id = egui::Id::new("space_icon_atlas_v1");
        if let Some(atlas) = ctx.data(|d| d.get_temp::<Self>(id)) {
            return atlas;
        }
        let atlas = Self::build(ctx);
        ctx.data_mut(|d| d.insert_temp(id, atlas.clone()));
        atlas
    }

    pub fn texture(&self) -> &TextureHandle {
        &self.texture
    }

    /// Normalised source rectangle for one icon cell.
    pub fn uv(&self, icon: SpaceIcon) -> Rect {
        let col = icon.index() % ATLAS_COLS;
        let row = icon.index() / ATLAS_COLS;
        let x0 = (col * ICON_SIZE) as f32 / ATLAS_WIDTH as f32;
        let y0 = (row * ICON_SIZE) as f32 / ATLAS_HEIGHT as f32;
        let x1 = ((col + 1) * ICON_SIZE) as f32 / ATLAS_WIDTH as f32;
        let y1 = ((row + 1) * ICON_SIZE) as f32 / ATLAS_HEIGHT as f32;
        Rect::from_min_max(pos2(x0, y0), pos2(x1, y1))
    }

    /// Paint an icon into an existing rectangle.
    pub fn paint(&self, painter: &egui::Painter, rect: Rect, icon: SpaceIcon, tint: Color32) {
        painter.image(self.texture.id(), rect, self.uv(icon), tint);
    }

    /// Allocate a square icon slot and show its English label on hover.
    pub fn show(&self, ui: &mut egui::Ui, icon: SpaceIcon, size: f32) -> egui::Response {
        let (rect, response) = ui.allocate_exact_size(Vec2::splat(size), egui::Sense::hover());
        if ui.is_rect_visible(rect) {
            self.paint(ui.painter(), rect, icon, Color32::WHITE);
        }
        response.on_hover_text(icon.label())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn space_icon_ids_are_unique_and_categorized() {
        assert_eq!(SpaceIcon::ALL.len(), 18);
        assert_eq!(ICON_COUNT, 18);
        let ids: BTreeSet<&str> = SpaceIcon::ALL.iter().map(|i| i.id()).collect();
        assert_eq!(ids.len(), 18, "every icon needs a unique manifest id");

        let mut buildings = 0;
        let mut colonies = 0;
        let mut missions = 0;
        let mut bodies = 0;
        for icon in SpaceIcon::ALL {
            match icon.category() {
                SpaceIconCategory::Building => buildings += 1,
                SpaceIconCategory::Colony => colonies += 1,
                SpaceIconCategory::Mission => missions += 1,
                SpaceIconCategory::Body => bodies += 1,
            }
            assert!(
                icon.label().is_ascii(),
                "{} needs an English label",
                icon.id()
            );
            assert!(!icon.label().is_empty());
        }
        assert_eq!((buildings, colonies, missions, bodies), (4, 3, 6, 5));
    }

    #[test]
    fn space_icon_cells_are_outlined_and_margin_clear() {
        let mut silhouettes = BTreeSet::new();
        for icon in SpaceIcon::ALL {
            let pixels = icon_rgba(icon);
            assert_eq!(pixels.len(), 20 * 20 * 4, "{} wrong cell size", icon.id());

            let alpha = |x: usize, y: usize| pixels[(y * 20 + x) * 4 + 3];
            for i in 0..20 {
                assert_eq!(alpha(i, 0), 0, "{} top margin", icon.id());
                assert_eq!(alpha(i, 19), 0, "{} bottom margin", icon.id());
                assert_eq!(alpha(0, i), 0, "{} left margin", icon.id());
                assert_eq!(alpha(19, i), 0, "{} right margin", icon.id());
            }

            let opaque = pixels.chunks_exact(4).filter(|p| p[3] == 255).count();
            assert!(opaque >= 40, "{} too sparse ({opaque} px)", icon.id());
            let ink = pixels
                .chunks_exact(4)
                .filter(|p| p[3] == 255 && p[0] == INK[0] && p[1] == INK[1] && p[2] == INK[2])
                .count();
            assert!(ink >= 12, "{} has no 1px outline ({ink} px)", icon.id());

            assert!(
                silhouettes.insert(pixels.to_vec()),
                "{} is a duplicate silhouette",
                icon.id()
            );
        }
        assert_eq!(silhouettes.len(), 18);
    }

    #[test]
    fn space_icon_atlas_is_deterministic_and_aligned() {
        let first = atlas_rgba();
        let second = atlas_rgba();
        assert_eq!(first, second, "atlas must be deterministic");
        assert_eq!(first.len(), ATLAS_WIDTH * ATLAS_HEIGHT * 4);
        assert_eq!((ATLAS_WIDTH, ATLAS_HEIGHT), (120, 60));

        for icon in SpaceIcon::ALL {
            let cell = icon_rgba(icon);
            let col = icon.index() % ATLAS_COLS;
            let row = icon.index() / ATLAS_COLS;
            for y in 0..ICON_SIZE {
                let src = y * ICON_SIZE * 4;
                let dst = ((row * ICON_SIZE + y) * ATLAS_WIDTH + col * ICON_SIZE) * 4;
                assert_eq!(
                    &first[dst..dst + ICON_SIZE * 4],
                    &cell[src..src + ICON_SIZE * 4],
                    "{} cell misaligned",
                    icon.id()
                );
            }
        }

        // Empty atlas corners stay transparent.
        assert_eq!(first[3], 0);
        assert_eq!(first[ATLAS_WIDTH * 4 - 1], 0);
        assert_eq!(first[(ATLAS_HEIGHT - 1) * ATLAS_WIDTH * 4 + 3], 0);
    }

    #[test]
    fn space_icon_texture_has_expected_size_and_uvs() {
        let ctx = egui::Context::default();
        let atlas = SpaceIconAtlas::build(&ctx);
        assert_eq!(atlas.texture().size(), [ATLAS_WIDTH, ATLAS_HEIGHT]);

        for icon in SpaceIcon::ALL {
            let uv = atlas.uv(icon);
            assert!(uv.min.x >= 0.0 && uv.min.y >= 0.0);
            assert!(uv.max.x <= 1.0 && uv.max.y <= 1.0);
            assert!((uv.width() - 1.0 / ATLAS_COLS as f32).abs() < 1e-6);
            assert!((uv.height() - 1.0 / ATLAS_ROWS as f32).abs() < 1e-6);
        }
        assert_eq!(atlas.uv(SpaceIcon::LandingPad).min, pos2(0.0, 0.0));
        assert_eq!(atlas.uv(SpaceIcon::BodyAsteroidBelt).max, pos2(1.0, 1.0));
    }

    #[test]
    fn space_icon_mappings_cover_every_sim_kind() {
        let bodies = [
            BodyKind::Star,
            BodyKind::Terrestrial,
            BodyKind::GasGiant,
            BodyKind::Moon,
            BodyKind::AsteroidBelt,
        ];
        let body_icons: BTreeSet<&str> = bodies
            .iter()
            .map(|k| SpaceIcon::for_body_kind(*k).id())
            .collect();
        assert_eq!(body_icons.len(), 5);
        assert!(body_icons.iter().all(|id| id.starts_with("space/body/")));

        let missions = [
            MissionKind::MoonOutpost,
            MissionKind::MarsColony,
            MissionKind::AsteroidMine,
            MissionKind::GasGiantStation,
            MissionKind::BodyOutpost,
            MissionKind::SupplyRun,
        ];
        let mission_icons: BTreeSet<&str> = missions
            .iter()
            .map(|k| SpaceIcon::for_mission_kind(*k).id())
            .collect();
        assert_eq!(mission_icons.len(), 6);
        assert!(mission_icons
            .iter()
            .all(|id| id.starts_with("space/mission/")));

        let colonies = [
            ColonyKind::Surface,
            ColonyKind::Aerostat,
            ColonyKind::MiningOutpost,
        ];
        let colony_icons: BTreeSet<&str> = colonies
            .iter()
            .map(|k| SpaceIcon::for_colony_kind(*k).id())
            .collect();
        assert_eq!(colony_icons.len(), 3);
        assert!(colony_icons
            .iter()
            .all(|id| id.starts_with("space/colony/")));

        let buildings = [
            OffworldBldKind::LandingPad,
            OffworldBldKind::Biodome,
            OffworldBldKind::TerraTower,
            OffworldBldKind::ResearchLab,
        ];
        let building_icons: BTreeSet<&str> = buildings
            .iter()
            .map(|k| SpaceIcon::for_offworld_building(*k).id())
            .collect();
        assert_eq!(building_icons.len(), 4);
        assert!(building_icons
            .iter()
            .all(|id| id.starts_with("space/building/")));
    }

    #[test]
    fn space_icon_falls_back_to_english_text() {
        assert_eq!(tooltip_or(None, "Unknown body"), "Unknown body");
        assert_eq!(
            tooltip_or(Some(SpaceIcon::BodyMoon), "Unknown body"),
            "Moon"
        );
        assert_eq!(
            tooltip_or(Some(SpaceIcon::MissionSupplyRun), "Unknown mission"),
            "Supply run"
        );
        for icon in SpaceIcon::ALL {
            let text = tooltip_or(Some(icon), "Unknown");
            assert_ne!(text, "Unknown");
            assert!(!text.trim().is_empty());
        }
    }
}
