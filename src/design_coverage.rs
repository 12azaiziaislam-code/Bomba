//! Design atlas coverage audit.
//!
//! Reads `design/atlas_manifest.json`, validates every entry against the
//! manifest's declared sheets, and cross-checks the inventoried axes against
//! the real packed-atlas constants in [`crate::ui::pixel_sprites`].
//!
//! The manifest is a *design inventory*: it reserves slots, including slots
//! with no art yet. This module therefore reports two different numbers:
//!
//! * design coverage - manifest entries/slots that have a packed or procedural
//!   implementation (`exists` + `procedural`), and
//! * runtime atlas alignment - whether the manifest's `atlas_index` values
//!   still address the cells the current renderer actually packs.
//!
//! The second check is intentionally allowed to report drift without failing
//! the schema validation, because a stale index is a documentation/planning
//! defect, not malformed JSON. The generated report records the drift so it is
//! not mistaken for real coverage.
//!
//! `docs/DESIGN_COVERAGE.md` and `design/atlas_coverage.json` are written by
//! `scripts/design_coverage.ps1` (or by running the `design_coverage` test with
//! `GENESIS_WRITE_DESIGN_COVERAGE=1`). Nothing here has a timestamp, so the
//! output is byte-for-byte reproducible.

#![allow(dead_code)]

use crate::sim::civilization::{CitizenRole, CultureStyle};
use crate::sim::tech::TechEra;
use crate::ui::livestock_sprites::{LIVESTOCK_COLS, LIVESTOCK_FRAMES, LIVESTOCK_ROWS};
use crate::ui::pixel_sprites::{
    humanoid_tool_slot, outfit_index, GroundDetail, WealthTier, BUILDING_OVERLAY_FRAMES,
    BUILDING_SHEET_COLS, BUILDING_SHEET_ROWS, BUILDING_VARIANT_FRAMES, CONSTRUCTION_SHEET_COLS,
    CONSTRUCTION_SHEET_ROWS, CONSTRUCTION_STAGE_FRAMES, DETAIL_SHEET_COLS, DETAIL_SHEET_ROWS,
    FIRE_SHEET_COLS, FIRE_SHEET_FRAMES, FIRE_SHEET_ROWS, HUMAN_AGE_BASE, HUMAN_BODY_FRAMES,
    HUMAN_DISASTER_BASE, HUMAN_DISASTER_FRAMES, HUMAN_GARMENT_BASE, HUMAN_HAIR_BASE,
    HUMAN_HAT_BASE, HUMAN_HEAD_BASE, HUMAN_SHEET_COLS, HUMAN_SHEET_FRAMES, HUMAN_SHEET_ROWS,
    HUMAN_TOOL_BASE, HUMAN_VIEW_COLS, HUMAN_VIEW_ROWS, HUMAN_VIEW_USED_FRAMES, HUMAN_WALK_FRAMES,
    REMNANT_FRAMES, REMNANT_SHEET_COLS, REMNANT_SHEET_ROWS, RUIN_FRAMES, WILDLIFE_SHEET_COLS,
    WILDLIFE_SHEET_FRAMES, WILDLIFE_SHEET_ROWS, WILDLIFE_WALK_FRAMES,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

pub const MANIFEST_REL: &str = "design/atlas_manifest.json";
pub const REPORT_JSON_REL: &str = "design/atlas_coverage.json";
pub const REPORT_MD_REL: &str = "docs/DESIGN_COVERAGE.md";
pub const GENERATED_BY: &str = "src/design_coverage.rs";

/// Minimum share of manifest design slots that must have a packed or
/// procedural implementation. The current manifest sits at 99.96%; 98.00%
/// leaves room for one small planned category to land while still failing on a
/// regression that removes real art.
pub const COVERAGE_MINIMUM_PERCENT: f64 = 98.0;

/// Category blocks in manifest generation order. `gen_atlas_manifest.py`
/// appends tools and hats after characters, so this is deliberately not the
/// alphabetical/schema category order.
pub const ENTRY_CATEGORY_ORDER: [&str; 14] = [
    "character",
    "tool",
    "hat",
    "animal",
    "building",
    "construction",
    "ruin",
    "fire",
    "terrain",
    "road",
    "bridge",
    "ui",
    "space",
    "effect",
];

/// Sheets the current renderer actually packs, for the manifest rows that
/// describe a packed sheet. Source: the `SpriteAtlas::build` calls and the
/// budget constants in `src/ui/pixel_sprites.rs`.
const RUNTIME_SHEET_NAMES: [&str; 9] = [
    "building_variants",
    "construction_stages",
    "remnants",
    "fire",
    "ground_details",
    "humanoid_parts",
    "humanoid_views",
    "wildlife",
    "livestock",
];

const RUNTIME_PACKED_FRAMES: usize = BUILDING_VARIANT_FRAMES
    + BUILDING_OVERLAY_FRAMES
    + CONSTRUCTION_STAGE_FRAMES
    + RUIN_FRAMES
    + REMNANT_FRAMES
    + FIRE_SHEET_FRAMES
    + GroundDetail::ALL.len()
    + HUMAN_SHEET_FRAMES
    + HUMAN_VIEW_USED_FRAMES
    + WILDLIFE_SHEET_FRAMES
    + LIVESTOCK_FRAMES;

// ---------------------------------------------------------------------------
// Manifest model
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct Manifest {
    pub schema_version: u32,
    pub generated_by: String,
    #[serde(default)]
    pub description: String,
    pub summary: Summary,
    pub sheets: Vec<Sheet>,
    pub entries: Vec<Entry>,
}

#[derive(Debug, Deserialize)]
pub struct Summary {
    pub entry_count: usize,
    pub slot_count: usize,
    #[serde(default)]
    pub alias_entry_count: usize,
    #[serde(default)]
    pub category_count: usize,
    #[serde(default)]
    pub sheet_count: usize,
    pub categories: BTreeMap<String, Counts>,
    pub statuses: BTreeMap<String, Counts>,
    pub sheets: BTreeMap<String, SheetUse>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct Counts {
    pub entries: usize,
    pub slots: usize,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct SheetUse {
    pub used: usize,
    pub capacity: usize,
}

#[derive(Debug, Deserialize)]
pub struct Sheet {
    pub name: String,
    pub cell: [u32; 2],
    pub cols: usize,
    pub rows: usize,
    pub capacity: usize,
    pub used: usize,
    pub free: usize,
    pub status: String,
    pub texture: String,
    pub note: String,
}

#[derive(Debug, Deserialize)]
pub struct Entry {
    pub id: String,
    pub category: String,
    pub size: [u32; 2],
    pub frames: usize,
    pub sheet: String,
    pub atlas_index: usize,
    pub status: String,
    pub source: String,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub alias_of: Option<String>,
}

// ---------------------------------------------------------------------------
// Generator / source inventory
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceKind {
    /// A generator whose output is packed into a real atlas sheet.
    Packed,
    /// A generator that draws an individual texture, primitive or shader.
    Runtime,
    /// A data/enum selector with no sprite generator of its own.
    None,
}

struct SourceSpec {
    source: &'static str,
    category: &'static str,
    kind: SourceKind,
    generator: &'static str,
}

const SOURCES: &[SourceSpec] = &[
    // Pixel sprite sheet generators.
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::humanoid_body",
        category: "character",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::humanoid_body -> packed_humanoid_parts",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::humanoid_head",
        category: "character",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::humanoid_head",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::humanoid_hair",
        category: "character",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::humanoid_hair",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::humanoid_age",
        category: "character",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::humanoid_age",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::humanoid_garment",
        category: "character",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::humanoid_garment",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::humanoid_disaster",
        category: "character",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::humanoid_disaster",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::humanoid_views",
        category: "character",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::humanoid_back_body / humanoid_side_body / humanoid_front_pose -> packed_humanoid_views",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::humanoid_tool",
        category: "tool",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::humanoid_tool",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::make_caravan_sprite",
        category: "tool",
        kind: SourceKind::Runtime,
        generator: "pixel_sprites::make_caravan_sprite",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::make_hauler_sprite",
        category: "tool",
        kind: SourceKind::Runtime,
        generator: "pixel_sprites::make_hauler_sprite",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::humanoid_hat",
        category: "hat",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::humanoid_hat",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::wildlife_tex",
        category: "animal",
        kind: SourceKind::Runtime,
        generator: "pixel_sprites::wildlife_tex + packed_wildlife_gait",
    },
    SourceSpec {
        source: "src/ui/livestock_sprites.rs::make_livestock_sprite",
        category: "animal",
        kind: SourceKind::Packed,
        generator: "livestock_sprites::make_livestock_sprite -> packed_livestock",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::building_variant_explicit",
        category: "building",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::building_variant_explicit -> packed_building_variants",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::building_overlay",
        category: "building",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::building_overlay",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::construction_frame",
        category: "construction",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::construction_frame -> packed_construction_stages",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::ruin_frame",
        category: "ruin",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::ruin_frame -> packed_remnants",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::remnant_frame",
        category: "ruin",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::remnant_frame",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::flame_frame",
        category: "fire",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::flame_frame -> packed_fire",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::crown_fire_frame",
        category: "fire",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::crown_fire_frame",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::ground_fire_frame",
        category: "fire",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::ground_fire_frame",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::ember_frame",
        category: "fire",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::ember_frame",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::smoke_frame",
        category: "fire",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::smoke_frame",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::ember_bed_frame",
        category: "fire",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::ember_bed_frame",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::char_overlay",
        category: "fire",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::char_overlay",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::ground_detail",
        category: "terrain",
        kind: SourceKind::Packed,
        generator: "pixel_sprites::ground_detail -> packed_ground_details",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::make_planet_sprite",
        category: "space",
        kind: SourceKind::Runtime,
        generator: "pixel_sprites::make_planet_sprite",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::make_mars_terra_sprite",
        category: "space",
        kind: SourceKind::Runtime,
        generator: "pixel_sprites::make_mars_terra_sprite",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::make_rocket_sprite",
        category: "space",
        kind: SourceKind::Runtime,
        generator: "pixel_sprites::make_rocket_sprite",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::emote_tex",
        category: "effect",
        kind: SourceKind::Runtime,
        generator: "pixel_sprites::emote_tex (individual 10x10 textures)",
    },
    SourceSpec {
        source: "src/ui/pixel_sprites.rs::ReactionEmote",
        category: "ui",
        kind: SourceKind::Runtime,
        generator: "pixel_sprites::emote_tex (runtime stand-in, no UI atlas icon)",
    },
    SourceSpec {
        source: "src/ui/icon_atlas.rs::render_icon",
        category: "ui",
        kind: SourceKind::Runtime,
        generator: "icon_atlas::render_icon -> IconAtlas (65 x 16x16 individual textures)",
    },
    SourceSpec {
        source: "src/ui/space_icons.rs::draw_icon",
        category: "space",
        kind: SourceKind::Runtime,
        generator: "space_icons::draw_icon -> packed 6x3 space_icons atlas (18 x 20x20 cells)",
    },
    // Runtime geometry / shader / map generators.
    SourceSpec {
        source: "src/ui/render_world.rs::draw_bridge_geometry",
        category: "bridge",
        kind: SourceKind::Runtime,
        generator: "render_world::draw_bridge_geometry",
    },
    SourceSpec {
        source: "src/ui/render_world.rs::draw_ground_ring",
        category: "effect",
        kind: SourceKind::Runtime,
        generator: "render_world::draw_ground_ring",
    },
    SourceSpec {
        source: "src/ui/render_world.rs::draw_terrain_25d",
        category: "terrain",
        kind: SourceKind::Runtime,
        generator: "render_world::draw_terrain_25d",
    },
    SourceSpec {
        source: "src/sim/planet.rs::classify_biome",
        category: "terrain",
        kind: SourceKind::Runtime,
        generator: "render_world::draw_terrain_25d (via biome)",
    },
    SourceSpec {
        source: "src/sim/terrain_25d.rs::HeightClass",
        category: "terrain",
        kind: SourceKind::Runtime,
        generator: "render_world::draw_terrain_25d (via height class)",
    },
    SourceSpec {
        source: "src/sim/terrain_25d.rs::ReliefClass",
        category: "terrain",
        kind: SourceKind::Runtime,
        generator: "render_world::draw_terrain_25d (via relief class)",
    },
    SourceSpec {
        source: "src/sim/planet.rs::RoadSurface",
        category: "road",
        kind: SourceKind::Runtime,
        generator: "map_screen::draw_roads (via RoadSurface)",
    },
    SourceSpec {
        source: "src/sim/hazards.rs::DisasterKind",
        category: "effect",
        kind: SourceKind::Runtime,
        generator: "render_world::draw_disasters (via DisasterKind)",
    },
    SourceSpec {
        source: "src/sim/weather.rs::EpisodeKind",
        category: "effect",
        kind: SourceKind::Runtime,
        generator: "render_world::draw_weather_overlay (via EpisodeKind)",
    },
    SourceSpec {
        source: "src/sim/planet.rs::TerraformStage",
        category: "space",
        kind: SourceKind::Runtime,
        generator: "render_world::draw_offworld_surface / planet::redraw_overlay",
    },
    SourceSpec {
        source: "src/sim/planetary_map.rs::SurfaceOverlay",
        category: "space",
        kind: SourceKind::Runtime,
        generator: "planetary_map::redraw_overlay",
    },
    // Selectors that are reserved but have no dedicated sprite generator yet.
    SourceSpec {
        source: "src/sim/space.rs::OffworldBldKind",
        category: "space",
        kind: SourceKind::None,
        generator: "",
    },
    SourceSpec {
        source: "src/sim/space.rs::ColonyKind",
        category: "space",
        kind: SourceKind::None,
        generator: "",
    },
    SourceSpec {
        source: "src/sim/space.rs::MissionKind",
        category: "space",
        kind: SourceKind::None,
        generator: "",
    },
    SourceSpec {
        source: "src/sim/solar_system.rs::BodyKind",
        category: "space",
        kind: SourceKind::None,
        generator: "",
    },
    SourceSpec {
        source: "src/ui/theme.rs::icon_button",
        category: "ui",
        kind: SourceKind::None,
        generator: "",
    },
    SourceSpec {
        source: "src/ui/mod.rs::ViewMode",
        category: "ui",
        kind: SourceKind::None,
        generator: "",
    },
    SourceSpec {
        source: "src/ui/mod.rs::InspectorTab",
        category: "ui",
        kind: SourceKind::None,
        generator: "",
    },
    SourceSpec {
        source: "src/ui/mod.rs::MenuIcon",
        category: "ui",
        kind: SourceKind::None,
        generator: "",
    },
    SourceSpec {
        source: "src/sim/civilization.rs::BuildingKind::key",
        category: "ui",
        kind: SourceKind::None,
        generator: "",
    },
    SourceSpec {
        source: "src/sim/economy.rs::ItemClass",
        category: "ui",
        kind: SourceKind::None,
        generator: "",
    },
    SourceSpec {
        source: "src/sim/planetary_map.rs::ResourceKind",
        category: "ui",
        kind: SourceKind::None,
        generator: "",
    },
    SourceSpec {
        source: "assets/data/goods.json",
        category: "ui",
        kind: SourceKind::None,
        generator: "",
    },
];

fn source_spec(source: &str) -> Option<&'static SourceSpec> {
    SOURCES.iter().find(|spec| spec.source == source)
}

struct CategorySpec {
    name: &'static str,
    generators: &'static [&'static str],
}

const CATEGORY_SPECS: [CategorySpec; 14] = [
    CategorySpec {
        name: "character",
        generators: &[
            "humanoid_body",
            "humanoid_head",
            "humanoid_hair",
            "humanoid_age",
            "humanoid_garment",
            "humanoid_disaster",
            "humanoid_back_body / humanoid_side_body / humanoid_front_pose",
            "appearance::agent_appearance",
        ],
    },
    CategorySpec {
        name: "animal",
        generators: &[
            "wildlife_tex / packed wildlife gait",
            "Species::ALL (14 x 4 frames)",
            "livestock_sprites::make_livestock_sprite -> packed_livestock",
            "LivestockKind::ALL (5 x 2 ages x 4 frames)",
        ],
    },
    CategorySpec {
        name: "building",
        generators: &[
            "building_variant_explicit",
            "building_overlay",
            "appearance::building_appearance",
        ],
    },
    CategorySpec {
        name: "construction",
        generators: &["construction_frame"],
    },
    CategorySpec {
        name: "ruin",
        generators: &["ruin_frame", "remnant_frame"],
    },
    CategorySpec {
        name: "fire",
        generators: &[
            "flame_frame",
            "crown_fire_frame",
            "ground_fire_frame",
            "ember_frame",
            "smoke_frame",
            "ember_bed_frame",
            "char_overlay",
        ],
    },
    CategorySpec {
        name: "terrain",
        generators: &["ground_detail", "draw_terrain_25d", "classify_biome"],
    },
    CategorySpec {
        name: "road",
        generators: &["map_screen::draw_roads / RoadSurface"],
    },
    CategorySpec {
        name: "bridge",
        generators: &["draw_bridge_geometry"],
    },
    CategorySpec {
        name: "tool",
        generators: &["humanoid_tool", "make_caravan_sprite", "make_hauler_sprite"],
    },
    CategorySpec {
        name: "hat",
        generators: &["humanoid_hat"],
    },
    CategorySpec {
        name: "ui",
        generators: &[
            "icon_atlas::render_icon (65 x 16x16)",
            "theme::icon_button",
            "ViewMode",
            "InspectorTab",
            "MenuIcon",
        ],
    },
    CategorySpec {
        name: "space",
        generators: &[
            "space_icons::draw_icon (18 x 20x20)",
            "make_planet_sprite",
            "make_mars_terra_sprite",
            "make_rocket_sprite",
            "draw_offworld_surface",
            "planet::redraw_overlay",
        ],
    },
    CategorySpec {
        name: "effect",
        generators: &[
            "emote_tex",
            "draw_weather_overlay",
            "draw_disasters",
            "draw_ground_ring",
        ],
    },
];

fn category_spec(name: &str) -> Option<&'static CategorySpec> {
    CATEGORY_SPECS.iter().find(|spec| spec.name == name)
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct Validation {
    pub errors: Vec<String>,
    pub duplicate_id_count: usize,
    pub duplicate_ids: Vec<String>,
    pub unknown_category_count: usize,
    pub unknown_categories: Vec<String>,
    pub unknown_source_count: usize,
    pub unknown_sources: Vec<String>,
    pub out_of_range_count: usize,
    pub overlap_count: usize,
    pub summary_mismatch_count: usize,
    pub ordering_ok: bool,
}

impl Validation {
    fn ok(&self) -> bool {
        self.errors.is_empty()
    }
}

fn validate_manifest(manifest: &Manifest) -> Validation {
    let mut errors = Vec::new();
    let mut duplicate_ids = Vec::new();
    let mut out_of_range_count = 0usize;
    let mut overlap_count = 0usize;
    let mut summary_mismatch_count = 0usize;

    if manifest.schema_version != 1 {
        errors.push(format!(
            "schema_version is {}, expected 1",
            manifest.schema_version
        ));
    }
    if manifest.generated_by.trim().is_empty() {
        errors.push("generated_by is empty".to_string());
    }
    if manifest.entries.len() < 5000 {
        errors.push(format!(
            "only {} entries; the design brief requires at least 5000",
            manifest.entries.len()
        ));
    }

    // Sheet table.
    let mut by_sheet: BTreeMap<&str, &Sheet> = BTreeMap::new();
    let mut sheet_names_sorted = true;
    let mut previous_name: Option<&str> = None;
    for sheet in &manifest.sheets {
        if let Some(prev) = previous_name {
            if sheet.name.as_str() < prev {
                sheet_names_sorted = false;
            }
        }
        previous_name = Some(sheet.name.as_str());
        if by_sheet.insert(sheet.name.as_str(), sheet).is_some() {
            errors.push(format!("duplicate sheet name: {}", sheet.name));
        }
        if sheet.cols == 0 || sheet.rows == 0 || sheet.cell[0] == 0 || sheet.cell[1] == 0 {
            errors.push(format!("sheet {} has a zero axis or cell", sheet.name));
        }
        if sheet.capacity != sheet.cols.saturating_mul(sheet.rows) {
            errors.push(format!(
                "sheet {} capacity {} != {}x{}",
                sheet.name, sheet.capacity, sheet.cols, sheet.rows
            ));
        }
        if sheet.used + sheet.free != sheet.capacity {
            errors.push(format!(
                "sheet {} used {} + free {} != capacity {}",
                sheet.name, sheet.used, sheet.free, sheet.capacity
            ));
        }
        if !matches!(sheet.status.as_str(), "exists" | "unpacked" | "planned") {
            errors.push(format!(
                "sheet {} has unknown status {}",
                sheet.name, sheet.status
            ));
        }
    }

    // Entry-level validation.
    let mut by_id: BTreeMap<&str, &Entry> = BTreeMap::new();
    let mut category_transitions: Vec<&str> = Vec::new();
    let mut occupied: BTreeMap<(&str, usize), &str> = BTreeMap::new();
    let mut owned_cells: BTreeMap<&str, BTreeSet<usize>> = BTreeMap::new();
    let mut unknown_category_seen: BTreeSet<String> = BTreeSet::new();
    let mut unknown_source_seen: BTreeSet<String> = BTreeSet::new();
    let mut duplicate_seen: BTreeSet<String> = BTreeSet::new();

    // Index ids first so alias targets may appear before or after the alias.
    for entry in &manifest.entries {
        if entry.id.trim().is_empty() {
            errors.push("entry has an empty id".to_string());
        }
        if by_id.insert(entry.id.as_str(), entry).is_some()
            && duplicate_seen.insert(entry.id.clone())
        {
            duplicate_ids.push(entry.id.clone());
        }
    }

    for entry in &manifest.entries {
        if category_spec(&entry.category).is_none() {
            unknown_category_seen.insert(entry.category.clone());
        }
        if let Some(last) = category_transitions.last() {
            if *last != entry.category.as_str() {
                category_transitions.push(entry.category.as_str());
            }
        } else {
            category_transitions.push(entry.category.as_str());
        }

        if !matches!(entry.status.as_str(), "exists" | "procedural" | "missing") {
            errors.push(format!("{}: unknown status {}", entry.id, entry.status));
        }

        let spec = match source_spec(&entry.source) {
            Some(spec) => {
                if spec.category != entry.category {
                    errors.push(format!(
                        "{}: source {} belongs to {}, not {}",
                        entry.id, entry.source, spec.category, entry.category
                    ));
                }
                spec
            }
            None => {
                unknown_source_seen.insert(entry.source.clone());
                errors.push(format!("{}: unknown source {}", entry.id, entry.source));
                continue;
            }
        };

        if entry.status != "missing" && spec.kind == SourceKind::None {
            errors.push(format!(
                "{}: status {} but source {} has no sprite generator",
                entry.id, entry.status, entry.source
            ));
        }

        let sheet = match by_sheet.get(entry.sheet.as_str()) {
            Some(sheet) => *sheet,
            None => {
                errors.push(format!("{}: unknown sheet {}", entry.id, entry.sheet));
                continue;
            }
        };
        if entry.status == "exists" && sheet.status != "exists" {
            errors.push(format!(
                "{}: status exists but sheet {} is {}",
                entry.id, sheet.name, sheet.status
            ));
        }
        if entry.size[0] == 0 || entry.size[1] == 0 {
            errors.push(format!("{}: zero size {:?}", entry.id, entry.size));
        }
        if entry.size[0] > sheet.cell[0] || entry.size[1] > sheet.cell[1] {
            errors.push(format!(
                "{}: size {:?} exceeds {} cell {:?}",
                entry.id, entry.size, sheet.name, sheet.cell
            ));
        }
        if entry.frames == 0 {
            errors.push(format!("{}: frames is zero", entry.id));
        }
        if entry.atlas_index.saturating_add(entry.frames) > sheet.capacity {
            out_of_range_count += 1;
            errors.push(format!(
                "{}: {} + {} exceeds {} capacity {}",
                entry.id, entry.atlas_index, entry.frames, sheet.name, sheet.capacity
            ));
        }

        if let Some(alias_of) = &entry.alias_of {
            match by_id.get(alias_of.as_str()) {
                Some(target) => {
                    if target.alias_of.is_some() {
                        errors.push(format!(
                            "{}: alias_of {} is itself an alias",
                            entry.id, alias_of
                        ));
                    }
                    if target.sheet != entry.sheet
                        || target.atlas_index != entry.atlas_index
                        || target.frames != entry.frames
                    {
                        errors.push(format!(
                            "{}: alias_of {} points at a different slot",
                            entry.id, alias_of
                        ));
                    }
                }
                None => errors.push(format!("{}: alias_of unknown id {}", entry.id, alias_of)),
            }
            continue;
        }

        let cells = owned_cells.entry(entry.sheet.as_str()).or_default();
        for frame in 0..entry.frames {
            let slot = entry.atlas_index + frame;
            cells.insert(slot);
            if let Some(owner) = occupied.insert((entry.sheet.as_str(), slot), entry.id.as_str()) {
                overlap_count += 1;
                errors.push(format!(
                    "{}: {}[{}] already owned by {}",
                    entry.id, entry.sheet, slot, owner
                ));
            }
        }
    }

    let runtime = runtime_sheets();
    for sheet in &manifest.sheets {
        let owned = owned_cells
            .get(sheet.name.as_str())
            .map(|set| set.len())
            .unwrap_or(0);
        match runtime.iter().find(|runtime| runtime.name == sheet.name) {
            Some(runtime) => {
                // Runtime-packed sheets may reserve cells that have no separate
                // design id (e.g. the no-tool half of the humanoid tool block).
                // The manifest's used count must equal what the renderer packs,
                // and every design cell must fall inside that used range.
                if sheet.cols != runtime.cols
                    || sheet.rows != runtime.rows
                    || sheet.capacity != runtime.capacity
                {
                    summary_mismatch_count += 1;
                    errors.push(format!(
                        "sheet {}: grid {}x{} ({} capacity) != runtime {}x{} ({} capacity)",
                        sheet.name,
                        sheet.cols,
                        sheet.rows,
                        sheet.capacity,
                        runtime.cols,
                        runtime.rows,
                        runtime.capacity
                    ));
                }
                if sheet.used != runtime.used {
                    summary_mismatch_count += 1;
                    errors.push(format!(
                        "sheet {}: used {} != runtime used {}",
                        sheet.name, sheet.used, runtime.used
                    ));
                }
                if owned > sheet.used {
                    summary_mismatch_count += 1;
                    errors.push(format!(
                        "sheet {}: entries own {} cells but sheet uses only {}",
                        sheet.name, owned, sheet.used
                    ));
                }
            }
            None => {
                if owned != sheet.used {
                    summary_mismatch_count += 1;
                    errors.push(format!(
                        "sheet {}: used {} but entries own {} cells",
                        sheet.name, sheet.used, owned
                    ));
                }
            }
        }
    }

    let mut expected_categories: BTreeMap<String, Counts> = BTreeMap::new();
    let mut expected_statuses: BTreeMap<String, Counts> = BTreeMap::new();
    for name in ENTRY_CATEGORY_ORDER {
        expected_categories.insert(name.to_string(), Counts::default());
    }
    for name in ["exists", "procedural", "missing"] {
        expected_statuses.insert(name.to_string(), Counts::default());
    }
    for entry in &manifest.entries {
        let cat = expected_categories
            .entry(entry.category.clone())
            .or_default();
        cat.entries += 1;
        let status = expected_statuses.entry(entry.status.clone()).or_default();
        status.entries += 1;
        if entry.alias_of.is_none() {
            cat.slots += entry.frames;
            status.slots += entry.frames;
        }
    }

    let computed_entries = manifest.entries.len();
    let computed_slots: usize = manifest
        .entries
        .iter()
        .filter(|entry| entry.alias_of.is_none())
        .map(|entry| entry.frames)
        .sum();
    let computed_aliases = manifest
        .entries
        .iter()
        .filter(|entry| entry.alias_of.is_some())
        .count();

    for (label, expected, actual) in [
        (
            "entry_count",
            manifest.summary.entry_count,
            computed_entries,
        ),
        ("slot_count", manifest.summary.slot_count, computed_slots),
        (
            "alias_entry_count",
            manifest.summary.alias_entry_count,
            computed_aliases,
        ),
        (
            "category_count",
            manifest.summary.category_count,
            ENTRY_CATEGORY_ORDER.len(),
        ),
        (
            "sheet_count",
            manifest.summary.sheet_count,
            manifest.sheets.len(),
        ),
    ] {
        if expected != actual {
            summary_mismatch_count += 1;
            errors.push(format!(
                "summary {label} is {expected}, recomputed {actual}"
            ));
        }
    }

    for name in ENTRY_CATEGORY_ORDER {
        let expected = expected_categories.get(name).copied().unwrap_or_default();
        match manifest.summary.categories.get(name) {
            Some(actual) if *actual == expected => {}
            Some(actual) => {
                summary_mismatch_count += 1;
                errors.push(format!(
                    "summary category {name}: expected {expected:?}, found {actual:?}"
                ));
            }
            None => {
                summary_mismatch_count += 1;
                errors.push(format!("summary category {name}: missing"));
            }
        }
    }
    for name in ["exists", "procedural", "missing"] {
        let expected = expected_statuses.get(name).copied().unwrap_or_default();
        match manifest.summary.statuses.get(name) {
            Some(actual) if *actual == expected => {}
            Some(actual) => {
                summary_mismatch_count += 1;
                errors.push(format!(
                    "summary status {name}: expected {expected:?}, found {actual:?}"
                ));
            }
            None => {
                summary_mismatch_count += 1;
                errors.push(format!("summary status {name}: missing"));
            }
        }
    }
    for sheet in &manifest.sheets {
        match manifest.summary.sheets.get(&sheet.name) {
            Some(usage) if usage.used == sheet.used && usage.capacity == sheet.capacity => {}
            Some(usage) => {
                summary_mismatch_count += 1;
                errors.push(format!(
                    "summary sheet {}: found used {} / capacity {}, expected {} / {}",
                    sheet.name, usage.used, usage.capacity, sheet.used, sheet.capacity
                ));
            }
            None => {
                summary_mismatch_count += 1;
                errors.push(format!("summary sheet {}: missing", sheet.name));
            }
        }
    }

    let ordering_ok = sheet_names_sorted
        && category_transitions == ENTRY_CATEGORY_ORDER.to_vec()
        && unknown_category_seen.is_empty();

    Validation {
        errors,
        duplicate_id_count: duplicate_ids.len(),
        duplicate_ids,
        unknown_category_count: unknown_category_seen.len(),
        unknown_categories: unknown_category_seen.into_iter().collect(),
        unknown_source_count: unknown_source_seen.len(),
        unknown_sources: unknown_source_seen.into_iter().collect(),
        out_of_range_count,
        overlap_count,
        summary_mismatch_count,
        ordering_ok,
    }
}

// ---------------------------------------------------------------------------
// Report model
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct CoverageReport {
    pub schema_version: u32,
    pub generated_by: &'static str,
    pub manifest: ManifestInfo,
    pub threshold: Threshold,
    pub totals: Totals,
    pub validation: Validation,
    pub categories: Vec<CategoryCoverage>,
    pub sheets: Vec<SheetCoverage>,
    pub gaps: Vec<GapRecord>,
    pub findings: Vec<Finding>,
    pub external_imports: ExternalImports,
}

#[derive(Debug, Serialize)]
pub struct ManifestInfo {
    pub path: &'static str,
    pub schema_version: u32,
    pub generated_by: String,
    pub description: String,
}

#[derive(Debug, Serialize)]
pub struct Threshold {
    pub minimum_percent: f64,
    pub implemented_percent: f64,
    pub passed: bool,
}

#[derive(Debug, Serialize)]
pub struct Totals {
    pub entries: usize,
    pub slots: usize,
    pub alias_entries: usize,
    pub categories: usize,
    pub sheets: usize,
    pub exists_entries: usize,
    pub exists_slots: usize,
    pub procedural_entries: usize,
    pub procedural_slots: usize,
    pub implemented_entries: usize,
    pub implemented_slots: usize,
    pub missing_entries: usize,
    pub missing_slots: usize,
    pub missing_with_stand_in: usize,
    pub missing_without_stand_in: usize,
    pub manifest_packed_cells: usize,
    pub runtime_packed_frames: usize,
    pub packed_delta: isize,
    pub stale_humanoid_entries: usize,
    pub stale_humanoid_start_indices: usize,
    pub stale_wildlife_entries: usize,
    pub stale_wildlife_start_indices: usize,
    pub humanoid_grid_ok: bool,
    pub wildlife_grid_ok: bool,
}

#[derive(Debug, Serialize)]
pub struct CategoryCoverage {
    pub category: String,
    pub entries: usize,
    pub slots: usize,
    pub exists_entries: usize,
    pub exists_slots: usize,
    pub procedural_entries: usize,
    pub procedural_slots: usize,
    pub missing_entries: usize,
    pub missing_slots: usize,
    pub coverage_percent: f64,
    pub generators: Vec<&'static str>,
    pub sheets: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct SheetCoverage {
    pub name: String,
    pub cell: [u32; 2],
    pub cols: usize,
    pub rows: usize,
    pub capacity: usize,
    pub used: usize,
    pub free: usize,
    pub status: String,
    pub texture: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime: Option<RuntimeSheet>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RuntimeSheet {
    pub name: &'static str,
    pub cols: usize,
    pub rows: usize,
    pub capacity: usize,
    pub used: usize,
}

#[derive(Debug, Serialize)]
pub struct GapRecord {
    pub category: String,
    pub id: String,
    pub sheet: String,
    pub atlas_index: usize,
    pub frames: usize,
    pub source: String,
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stand_in: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Finding {
    pub id: &'static str,
    pub severity: &'static str,
    pub summary: &'static str,
    pub details: String,
    pub entries_affected: usize,
    pub slots_affected: usize,
}

#[derive(Debug, Serialize)]
pub struct ExternalImports {
    pub imported_json_present: bool,
    pub png_files: usize,
    pub report_total: usize,
    pub report_ok: usize,
    pub report_error: usize,
    pub report_warn: usize,
    pub asset_ids: Vec<String>,
    pub bulk_pack_present: bool,
    pub bulk_pack_entries: usize,
    pub bulk_pack_bytes: u64,
    pub bulk_pack_warn: usize,
}

fn bulk_pack_summary(root: &Path) -> (bool, usize, u64, usize) {
    let path = root.join("assets/ai/bulk/checksums.json");
    let Ok(text) = std::fs::read_to_string(&path) else {
        return (false, 0, 0, 0);
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
        return (false, 0, 0, 0);
    };
    let entries = value["counts"]["total"].as_u64().unwrap_or(0) as usize;
    let bytes = value["pack"]["png_bytes"].as_u64().unwrap_or(0);
    let warn = value["counts"]["warn"].as_u64().unwrap_or(0) as usize;
    (entries > 0 && bytes > 0, entries, bytes, warn)
}

#[derive(Debug)]
pub struct Audit {
    pub manifest: Manifest,
    pub report: CoverageReport,
}

fn percentage(part: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        ((part as f64) * 10_000.0 / (total as f64)).round() / 100.0
    }
}

fn runtime_sheets() -> Vec<RuntimeSheet> {
    vec![
        RuntimeSheet {
            name: "building_variants",
            cols: BUILDING_SHEET_COLS,
            rows: BUILDING_SHEET_ROWS,
            capacity: BUILDING_SHEET_COLS * BUILDING_SHEET_ROWS,
            used: BUILDING_VARIANT_FRAMES + BUILDING_OVERLAY_FRAMES,
        },
        RuntimeSheet {
            name: "construction_stages",
            cols: CONSTRUCTION_SHEET_COLS,
            rows: CONSTRUCTION_SHEET_ROWS,
            capacity: CONSTRUCTION_SHEET_COLS * CONSTRUCTION_SHEET_ROWS,
            used: CONSTRUCTION_STAGE_FRAMES,
        },
        RuntimeSheet {
            name: "remnants",
            cols: REMNANT_SHEET_COLS,
            rows: REMNANT_SHEET_ROWS,
            capacity: REMNANT_SHEET_COLS * REMNANT_SHEET_ROWS,
            used: RUIN_FRAMES + REMNANT_FRAMES,
        },
        RuntimeSheet {
            name: "fire",
            cols: FIRE_SHEET_COLS,
            rows: FIRE_SHEET_ROWS,
            capacity: FIRE_SHEET_COLS * FIRE_SHEET_ROWS,
            used: FIRE_SHEET_FRAMES,
        },
        RuntimeSheet {
            name: "ground_details",
            cols: DETAIL_SHEET_COLS,
            rows: DETAIL_SHEET_ROWS,
            capacity: DETAIL_SHEET_COLS * DETAIL_SHEET_ROWS,
            used: GroundDetail::ALL.len(),
        },
        RuntimeSheet {
            name: "humanoid_parts",
            cols: HUMAN_SHEET_COLS,
            rows: HUMAN_SHEET_ROWS,
            capacity: HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS,
            used: HUMAN_SHEET_FRAMES,
        },
        RuntimeSheet {
            name: "humanoid_views",
            cols: HUMAN_VIEW_COLS,
            rows: HUMAN_VIEW_ROWS,
            capacity: HUMAN_VIEW_COLS * HUMAN_VIEW_ROWS,
            used: HUMAN_VIEW_USED_FRAMES,
        },
        RuntimeSheet {
            name: "wildlife",
            cols: WILDLIFE_SHEET_COLS,
            rows: WILDLIFE_SHEET_ROWS,
            capacity: WILDLIFE_SHEET_COLS * WILDLIFE_SHEET_ROWS,
            used: WILDLIFE_SHEET_FRAMES,
        },
        RuntimeSheet {
            name: "livestock",
            cols: LIVESTOCK_COLS,
            rows: LIVESTOCK_ROWS,
            capacity: LIVESTOCK_COLS * LIVESTOCK_ROWS,
            used: LIVESTOCK_FRAMES,
        },
    ]
}

fn category_counts(entries: &[Entry]) -> BTreeMap<String, Counts> {
    let mut counts: BTreeMap<String, Counts> = BTreeMap::new();
    for name in ENTRY_CATEGORY_ORDER {
        counts.insert(name.to_string(), Counts::default());
    }
    for entry in entries {
        let count = counts.entry(entry.category.clone()).or_default();
        count.entries += 1;
        if entry.alias_of.is_none() {
            count.slots += entry.frames;
        }
    }
    counts
}

fn parse_era(name: &str) -> Option<TechEra> {
    match name {
        "stone_and_fire" => Some(TechEra::StoneAndFire),
        "agriculture" => Some(TechEra::Agriculture),
        "metallurgy" => Some(TechEra::Metallurgy),
        "engineering" => Some(TechEra::Engineering),
        _ => None,
    }
}

fn parse_culture(name: &str) -> Option<CultureStyle> {
    match name {
        "timberland" => Some(CultureStyle::Timberland),
        "sunstone" => Some(CultureStyle::Sunstone),
        "verdant" => Some(CultureStyle::Verdant),
        "highland" => Some(CultureStyle::Highland),
        _ => None,
    }
}

fn parse_role(name: &str) -> Option<CitizenRole> {
    match name {
        "forager" => Some(CitizenRole::Forager),
        "builder" => Some(CitizenRole::Builder),
        "scholar" => Some(CitizenRole::Scholar),
        "healer" => Some(CitizenRole::Healer),
        _ => None,
    }
}

fn parse_wealth(name: &str) -> Option<WealthTier> {
    match name {
        "humble" => Some(WealthTier::Humble),
        "comfortable" => Some(WealthTier::Comfortable),
        "wealthy" => Some(WealthTier::Wealthy),
        _ => None,
    }
}

fn parse_outfit(id: &str) -> Option<(TechEra, CultureStyle, CitizenRole, WealthTier)> {
    let parts: Vec<&str> = id.split('/').collect();
    if parts.len() != 6 || parts[0] != "character" || parts[1] != "outfit" {
        return None;
    }
    Some((
        parse_era(parts[2])?,
        parse_culture(parts[3])?,
        parse_role(parts[4])?,
        parse_wealth(parts[5])?,
    ))
}

fn parse_tool(id: &str) -> Option<(TechEra, CitizenRole)> {
    let parts: Vec<&str> = id.split('/').collect();
    if parts.len() != 3 || parts[0] != "tool" {
        return None;
    }
    Some((parse_era(parts[1])?, parse_role(parts[2])?))
}

/// Slug order used by `design/atlas_manifest.json`, matching `Species::ALL`.
const WILDLIFE_SPECIES: [&str; 14] = [
    "deer", "bison", "boar", "wolf", "bear", "eagle", "fish", "hare", "elk", "fox", "cougar",
    "vulture", "seal", "crab",
];

fn head_style(id: &str) -> Option<usize> {
    let parts: Vec<&str> = id.split('/').collect();
    if parts.len() != 4 || parts[0] != "character" || parts[1] != "head" {
        return None;
    }
    let face = parts[2].strip_prefix("face_")?.parse::<usize>().ok()?;
    let beard = match parts[3] {
        "clean" => 0,
        "moustache" => 1,
        "full_beard" => 2,
        "long_beard" => 3,
        _ => return None,
    };
    Some(face * 4 + beard)
}

fn hair_style(id: &str) -> Option<usize> {
    let parts: Vec<&str> = id.split('/').collect();
    if parts.len() != 3 || parts[0] != "character" || parts[1] != "hair" {
        return None;
    }
    parts[2]
        .strip_prefix("style_")?
        .split('_')
        .next()?
        .parse()
        .ok()
}

fn age_index(id: &str) -> Option<usize> {
    match id {
        "character/overlay/age/child" => Some(0),
        "character/overlay/age/adult" => Some(1),
        "character/overlay/age/elder" => Some(2),
        _ => None,
    }
}

fn garment_index(id: &str) -> Option<usize> {
    let parts: Vec<&str> = id.split('/').collect();
    if parts.len() != 4 || parts[0] != "character" || parts[1] != "overlay" || parts[2] != "garment"
    {
        return None;
    }
    let season = match parts[3].split('_').next()? {
        "spring" => 0,
        "summer" => 1,
        "autumn" => 2,
        "winter" => 3,
        _ => return None,
    };
    let climate = match parts[3].rsplit('_').next()? {
        "desert" => 0,
        "temperate" => 1,
        "cold" => 2,
        "tropical" => 3,
        _ => return None,
    };
    Some(season * 4 + climate)
}

fn disaster_index(id: &str) -> Option<usize> {
    [
        "character/overlay/disaster/soot_ash",
        "character/overlay/disaster/flood_mud",
        "character/overlay/disaster/fire_scorch",
        "character/overlay/disaster/snowstorm_gear",
    ]
    .iter()
    .position(|candidate| *candidate == id)
}

fn hat_style(id: &str, by_id: &BTreeMap<&str, &Entry>) -> Option<usize> {
    if let Some(style) = id.strip_prefix("hat/style_") {
        return style.split('_').next()?.parse().ok();
    }
    let target = by_id.get(id)?.alias_of.as_deref()?;
    let style = by_id.get(target)?.id.strip_prefix("hat/style_")?;
    style.split('_').next()?.parse().ok()
}

fn humanoid_expected_start(entry: &Entry, by_id: &BTreeMap<&str, &Entry>) -> Option<usize> {
    if entry.id.starts_with("character/outfit/") {
        parse_outfit(&entry.id).map(|(era, culture, role, wealth)| {
            outfit_index(era, culture, role, wealth) * HUMAN_WALK_FRAMES
        })
    } else if entry.id.starts_with("character/head/") {
        head_style(&entry.id).map(|style| HUMAN_HEAD_BASE + style)
    } else if entry.id.starts_with("character/hair/") {
        hair_style(&entry.id).map(|style| HUMAN_HAIR_BASE + style)
    } else if entry.id.starts_with("character/overlay/age/") {
        age_index(&entry.id).map(|index| HUMAN_AGE_BASE + index)
    } else if entry.id.starts_with("character/overlay/garment/") {
        garment_index(&entry.id).map(|index| HUMAN_GARMENT_BASE + index)
    } else if entry.id.starts_with("character/overlay/disaster/") {
        disaster_index(&entry.id).map(|index| HUMAN_DISASTER_BASE + index)
    } else if entry.id.starts_with("tool/") {
        parse_tool(&entry.id)
            .map(|(era, role)| HUMAN_TOOL_BASE + humanoid_tool_slot(era, role, true))
    } else if entry.id.starts_with("hat/") {
        hat_style(&entry.id, by_id).map(|style| HUMAN_HAT_BASE + style)
    } else {
        None
    }
}

/// Count humanoid-sheet entries whose manifest coordinates no longer address
/// the current packed cell. Returns `(stale_entries, stale_start_indices)`.
fn humanoid_drift(manifest: &Manifest) -> (usize, usize) {
    let by_id: BTreeMap<&str, &Entry> = manifest
        .entries
        .iter()
        .map(|entry| (entry.id.as_str(), entry))
        .collect();
    let mut stale = 0usize;
    let mut starts = 0usize;
    for entry in manifest
        .entries
        .iter()
        .filter(|entry| entry.sheet == "humanoid_parts")
    {
        let expected_start = humanoid_expected_start(entry, &by_id);

        let expected_frames = if entry.id.starts_with("character/outfit/")
            || (entry.id.starts_with("tool/") && entry.sheet == "humanoid_parts")
        {
            HUMAN_WALK_FRAMES
        } else {
            1
        };

        let start_mismatch = expected_start
            .map(|start| start != entry.atlas_index)
            .unwrap_or(true);
        if start_mismatch {
            starts += 1;
        }
        if start_mismatch || entry.frames != expected_frames {
            stale += 1;
        }
    }
    (stale, starts)
}

/// Count wildlife entries whose atlas index is not `species_index * 4`.
fn wildlife_drift(manifest: &Manifest) -> (usize, usize) {
    let mut stale = 0usize;
    let mut starts = 0usize;
    for entry in manifest
        .entries
        .iter()
        .filter(|entry| entry.sheet == "wildlife")
    {
        let expected = entry
            .id
            .strip_prefix("animal/")
            .and_then(|slug| WILDLIFE_SPECIES.iter().position(|species| *species == slug))
            .map(|index| index * WILDLIFE_WALK_FRAMES);
        let start_mismatch = expected
            .map(|start| start != entry.atlas_index)
            .unwrap_or(true);
        if start_mismatch {
            starts += 1;
        }
        if start_mismatch || entry.frames != WILDLIFE_WALK_FRAMES {
            stale += 1;
        }
    }
    (stale, starts)
}

fn manifest_sheet<'a>(manifest: &'a Manifest, name: &str) -> Option<&'a Sheet> {
    manifest.sheets.iter().find(|sheet| sheet.name == name)
}

fn sheet_grid_matches(sheet: Option<&Sheet>, cols: usize, rows: usize, used: usize) -> bool {
    sheet
        .map(|sheet| {
            sheet.cols == cols
                && sheet.rows == rows
                && sheet.capacity == cols * rows
                && sheet.used == used
        })
        .unwrap_or(false)
}

fn gap_reason(entry: &Entry) -> (String, Option<String>) {
    match entry.category.as_str() {
        "animal" => (
            "No livestock sprite generator exists; the wildlife atlas only covers 14 Species."
                .to_string(),
            None,
        ),
        "hat" => (
            "Stone & Fire roles are deliberately bare-headed: humanoid_hat returns None and the renderer draws hair."
                .to_string(),
            Some("pixel_sprites::humanoid_hair".to_string()),
        ),
        _ => (
            "Reserved slot has no implementation.".to_string(),
            None,
        ),
    }
}

#[derive(Debug, Deserialize)]
struct ImportReport {
    #[serde(default)]
    counts: ImportCounts,
    #[serde(default)]
    assets: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Default, Deserialize)]
struct ImportCounts {
    #[serde(default)]
    total: usize,
    #[serde(default)]
    ok: usize,
    #[serde(default)]
    error: usize,
    #[serde(default)]
    warn: usize,
}

fn count_pngs(root: &Path) -> usize {
    fn walk(path: &Path, count: &mut usize) {
        let Ok(entries) = std::fs::read_dir(path) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                // The bulk pack is built on demand; its PNGs are summarized by
                // assets/ai/bulk/checksums.json and must not drift this count.
                if path.ends_with(Path::new("assets/ai/bulk")) {
                    continue;
                }
                walk(&path, count);
            } else if path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
            {
                *count += 1;
            }
        }
    }
    let mut count = 0;
    walk(&root.join("assets/ai"), &mut count);
    count
}

fn external_imports(root: &Path) -> ExternalImports {
    let path = root.join("assets/ai/imported.json");
    let png_files = count_pngs(root);
    let (bulk_pack_present, bulk_pack_entries, bulk_pack_bytes, bulk_pack_warn) =
        bulk_pack_summary(root);
    match std::fs::read_to_string(&path)
        .ok()
        .and_then(|raw| serde_json::from_str::<ImportReport>(&raw).ok())
    {
        Some(report) => ExternalImports {
            imported_json_present: true,
            png_files,
            report_total: report.counts.total,
            report_ok: report.counts.ok,
            report_error: report.counts.error,
            report_warn: report.counts.warn,
            asset_ids: report.assets.into_keys().collect(),
            bulk_pack_present,
            bulk_pack_entries,
            bulk_pack_bytes,
            bulk_pack_warn,
        },
        None => ExternalImports {
            imported_json_present: false,
            png_files,
            report_total: 0,
            report_ok: 0,
            report_error: 0,
            report_warn: 0,
            asset_ids: Vec::new(),
            bulk_pack_present,
            bulk_pack_entries,
            bulk_pack_bytes,
            bulk_pack_warn,
        },
    }
}

fn build_report(root: &Path, manifest: &Manifest, validation: Validation) -> CoverageReport {
    let by_category = category_counts(&manifest.entries);
    let mut categories = Vec::new();
    let mut exists_entries = 0usize;
    let mut exists_slots = 0usize;
    let mut procedural_entries = 0usize;
    let mut procedural_slots = 0usize;
    let mut missing_entries = 0usize;
    let mut missing_slots = 0usize;

    for name in ENTRY_CATEGORY_ORDER {
        let counts = by_category.get(name).copied().unwrap_or_default();
        let mut cat = CategoryCoverage {
            category: name.to_string(),
            entries: counts.entries,
            slots: counts.slots,
            exists_entries: 0,
            exists_slots: 0,
            procedural_entries: 0,
            procedural_slots: 0,
            missing_entries: 0,
            missing_slots: 0,
            coverage_percent: 0.0,
            generators: category_spec(name)
                .map(|spec| spec.generators.to_vec())
                .unwrap_or_default(),
            sheets: Vec::new(),
        };
        let mut sheets = BTreeSet::new();
        for entry in manifest
            .entries
            .iter()
            .filter(|entry| entry.category == name)
        {
            sheets.insert(entry.sheet.clone());
            match entry.status.as_str() {
                "exists" => {
                    cat.exists_entries += 1;
                    if entry.alias_of.is_none() {
                        cat.exists_slots += entry.frames;
                    }
                }
                "procedural" => {
                    cat.procedural_entries += 1;
                    if entry.alias_of.is_none() {
                        cat.procedural_slots += entry.frames;
                    }
                }
                "missing" => {
                    cat.missing_entries += 1;
                    if entry.alias_of.is_none() {
                        cat.missing_slots += entry.frames;
                    }
                }
                _ => {}
            }
        }
        cat.sheets = sheets.into_iter().collect();
        cat.coverage_percent = percentage(cat.slots.saturating_sub(cat.missing_slots), cat.slots);

        exists_entries += cat.exists_entries;
        exists_slots += cat.exists_slots;
        procedural_entries += cat.procedural_entries;
        procedural_slots += cat.procedural_slots;
        missing_entries += cat.missing_entries;
        missing_slots += cat.missing_slots;
        categories.push(cat);
    }

    let mut gaps = Vec::new();
    let mut missing_with_stand_in = 0usize;
    for entry in manifest
        .entries
        .iter()
        .filter(|entry| entry.status == "missing")
    {
        let (reason, stand_in) = gap_reason(entry);
        if stand_in.is_some() {
            missing_with_stand_in += 1;
        }
        gaps.push(GapRecord {
            category: entry.category.clone(),
            id: entry.id.clone(),
            sheet: entry.sheet.clone(),
            atlas_index: entry.atlas_index,
            frames: entry.frames,
            source: entry.source.clone(),
            reason,
            stand_in,
        });
    }

    let manifest_packed_cells: usize = manifest
        .sheets
        .iter()
        .filter(|sheet| RUNTIME_SHEET_NAMES.contains(&sheet.name.as_str()))
        .map(|sheet| sheet.used)
        .sum();

    let runtime = runtime_sheets();
    let sheets = manifest
        .sheets
        .iter()
        .map(|sheet| {
            let runtime_sheet = runtime
                .iter()
                .find(|candidate| candidate.name == sheet.name)
                .cloned();
            SheetCoverage {
                name: sheet.name.clone(),
                cell: sheet.cell,
                cols: sheet.cols,
                rows: sheet.rows,
                capacity: sheet.capacity,
                used: sheet.used,
                free: sheet.free,
                status: sheet.status.clone(),
                texture: sheet.texture.clone(),
                runtime: runtime_sheet,
            }
        })
        .collect();

    let (stale_humanoid_entries, stale_humanoid_start_indices) = humanoid_drift(manifest);
    let (stale_wildlife_entries, stale_wildlife_start_indices) = wildlife_drift(manifest);
    let humanoid_sheet = manifest_sheet(manifest, "humanoid_parts");
    let wildlife_sheet = manifest_sheet(manifest, "wildlife");
    let humanoid_grid_ok = sheet_grid_matches(
        humanoid_sheet,
        HUMAN_SHEET_COLS,
        HUMAN_SHEET_ROWS,
        HUMAN_SHEET_FRAMES,
    );
    let wildlife_grid_ok = sheet_grid_matches(
        wildlife_sheet,
        WILDLIFE_SHEET_COLS,
        WILDLIFE_SHEET_ROWS,
        WILDLIFE_SHEET_FRAMES,
    );
    let humanoid_entry_count = manifest
        .entries
        .iter()
        .filter(|entry| entry.sheet == "humanoid_parts" && entry.alias_of.is_none())
        .count();
    let humanoid_entry_slots: usize = manifest
        .entries
        .iter()
        .filter(|entry| entry.sheet == "humanoid_parts" && entry.alias_of.is_none())
        .map(|entry| entry.frames)
        .sum();
    let wildlife_entry_count = manifest
        .entries
        .iter()
        .filter(|entry| entry.sheet == "wildlife" && entry.alias_of.is_none())
        .count();

    let implemented_entries = exists_entries + procedural_entries;
    let implemented_slots = exists_slots + procedural_slots;
    let implemented_percent = percentage(implemented_slots, manifest.summary.slot_count);

    let packed_delta = RUNTIME_PACKED_FRAMES as isize - manifest_packed_cells as isize;
    let totals = Totals {
        entries: manifest.summary.entry_count,
        slots: manifest.summary.slot_count,
        alias_entries: manifest.summary.alias_entry_count,
        categories: manifest.summary.category_count,
        sheets: manifest.summary.sheet_count,
        exists_entries,
        exists_slots,
        procedural_entries,
        procedural_slots,
        implemented_entries,
        implemented_slots,
        missing_entries,
        missing_slots,
        missing_with_stand_in,
        missing_without_stand_in: missing_entries.saturating_sub(missing_with_stand_in),
        manifest_packed_cells,
        runtime_packed_frames: RUNTIME_PACKED_FRAMES,
        packed_delta,
        stale_humanoid_entries,
        stale_humanoid_start_indices,
        stale_wildlife_entries,
        stale_wildlife_start_indices,
        humanoid_grid_ok,
        wildlife_grid_ok,
    };

    let mut findings = Vec::new();
    if !humanoid_grid_ok {
        findings.push(Finding {
            id: "humanoid-sheet-grid",
            severity: "drift",
            summary: "humanoid_parts grid and used-cell count are stale",
            details: format!(
                "Manifest says cells={}x{} ({} capacity, {} used); \
                 pixel_sprites uses {}x{} ({} capacity, {} used).",
                humanoid_sheet.map(|sheet| sheet.cols).unwrap_or(0),
                humanoid_sheet.map(|sheet| sheet.rows).unwrap_or(0),
                humanoid_sheet.map(|sheet| sheet.capacity).unwrap_or(0),
                humanoid_sheet.map(|sheet| sheet.used).unwrap_or(0),
                HUMAN_SHEET_COLS,
                HUMAN_SHEET_ROWS,
                HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS,
                HUMAN_SHEET_FRAMES
            ),
            entries_affected: stale_humanoid_entries,
            slots_affected: humanoid_entry_slots,
        });
    }
    if stale_humanoid_entries > 0 || stale_humanoid_start_indices > 0 {
        findings.push(Finding {
            id: "humanoid-atlas-indices",
            severity: "drift",
            summary: "packed humanoid/tool/hat atlas indices do not address the current cells",
            details: format!(
                "{} humanoid-sheet entries are stale ({} have a different start index). \
                 Current blocks: body {}..{}, heads {}..{}, hair {}..{}, tools {}..{}, hats {}..{}, \
                 age {}..{}, garments {}..{}, disasters {}..{}.",
                stale_humanoid_entries,
                stale_humanoid_start_indices,
                HUMAN_HEAD_BASE - HUMAN_BODY_FRAMES,
                HUMAN_HEAD_BASE - 1,
                HUMAN_HEAD_BASE,
                HUMAN_HAIR_BASE - 1,
                HUMAN_HAIR_BASE,
                HUMAN_TOOL_BASE - 1,
                HUMAN_TOOL_BASE,
                HUMAN_HAT_BASE - 1,
                HUMAN_HAT_BASE,
                HUMAN_AGE_BASE - 1,
                HUMAN_AGE_BASE,
                HUMAN_GARMENT_BASE - 1,
                HUMAN_GARMENT_BASE,
                HUMAN_DISASTER_BASE - 1,
                HUMAN_DISASTER_BASE,
                HUMAN_DISASTER_BASE + HUMAN_DISASTER_FRAMES - 1
            ),
            entries_affected: stale_humanoid_entries,
            slots_affected: humanoid_entry_slots,
        });
    }
    if !wildlife_grid_ok || stale_wildlife_entries > 0 {
        findings.push(Finding {
            id: "wildlife-sheet-grid",
            severity: "drift",
            summary: "wildlife sheet does not match the runtime gait layout",
            details: format!(
                "Manifest says cells={}x{} ({} used); pixel_sprites packs {}x{} ({} used) \
                 for 14 species x {} gait frames. {} wildlife entries are stale ({} start indices); \
                 species cell = species_index * {} + frame.",
                wildlife_sheet.map(|sheet| sheet.cols).unwrap_or(0),
                wildlife_sheet.map(|sheet| sheet.rows).unwrap_or(0),
                wildlife_sheet.map(|sheet| sheet.used).unwrap_or(0),
                WILDLIFE_SHEET_COLS,
                WILDLIFE_SHEET_ROWS,
                WILDLIFE_SHEET_FRAMES,
                WILDLIFE_WALK_FRAMES,
                stale_wildlife_entries,
                stale_wildlife_start_indices,
                WILDLIFE_WALK_FRAMES
            ),
            entries_affected: stale_wildlife_entries,
            slots_affected: stale_wildlife_entries * WILDLIFE_WALK_FRAMES,
        });
    }
    if packed_delta != 0 {
        findings.push(Finding {
            id: "packed-frame-undercount",
            severity: "info",
            summary: "runtime packs a different frame count than the manifest inventories",
            details: format!(
                "Manifest cells on runtime-packed sheets: {}; current runtime packed frames: {}; \
                 difference: {:+}.",
                manifest_packed_cells, RUNTIME_PACKED_FRAMES, packed_delta
            ),
            entries_affected: 0,
            slots_affected: manifest_packed_cells,
        });
    }
    if findings.is_empty() {
        findings.push(Finding {
            id: "atlas-alignment",
            severity: "pass",
            summary: "packed atlas coordinates match the runtime renderer",
            details: format!(
                "humanoid_parts is {}x{} ({} capacity, {} used): body {}..{}, heads {}..{}, \
                 hair {}..{}, tools {}..{}, hats {}..{}, age {}..{}, garments {}..{}, \
                 disasters {}..{}. wildlife is {}x{} ({} capacity, {} used), species cell = \
                 species_index * {} + frame. {} non-alias humanoid-sheet entries ({} design slots) \
                 and {} wildlife entries address valid runtime cells; 0 stale humanoid and 0 stale \
                 wildlife entries.",
                HUMAN_SHEET_COLS,
                HUMAN_SHEET_ROWS,
                HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS,
                HUMAN_SHEET_FRAMES,
                HUMAN_HEAD_BASE - HUMAN_BODY_FRAMES,
                HUMAN_HEAD_BASE - 1,
                HUMAN_HEAD_BASE,
                HUMAN_HAIR_BASE - 1,
                HUMAN_HAIR_BASE,
                HUMAN_TOOL_BASE - 1,
                HUMAN_TOOL_BASE,
                HUMAN_HAT_BASE - 1,
                HUMAN_HAT_BASE,
                HUMAN_AGE_BASE - 1,
                HUMAN_AGE_BASE,
                HUMAN_GARMENT_BASE - 1,
                HUMAN_GARMENT_BASE,
                HUMAN_DISASTER_BASE - 1,
                HUMAN_DISASTER_BASE,
                HUMAN_DISASTER_BASE + HUMAN_DISASTER_FRAMES - 1,
                WILDLIFE_SHEET_COLS,
                WILDLIFE_SHEET_ROWS,
                WILDLIFE_SHEET_COLS * WILDLIFE_SHEET_ROWS,
                WILDLIFE_SHEET_FRAMES,
                WILDLIFE_WALK_FRAMES,
                humanoid_entry_count,
                humanoid_entry_slots,
                wildlife_entry_count
            ),
            entries_affected: 0,
            slots_affected: manifest_packed_cells,
        });
    }

    CoverageReport {
        schema_version: 1,
        generated_by: GENERATED_BY,
        manifest: ManifestInfo {
            path: MANIFEST_REL,
            schema_version: manifest.schema_version,
            generated_by: manifest.generated_by.clone(),
            description: manifest.description.clone(),
        },
        threshold: Threshold {
            minimum_percent: COVERAGE_MINIMUM_PERCENT,
            implemented_percent,
            passed: implemented_percent >= COVERAGE_MINIMUM_PERCENT && validation.ok(),
        },
        totals,
        validation,
        categories,
        sheets,
        gaps,
        findings,
        external_imports: external_imports(root),
    }
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

pub fn audit_repository(root: &Path) -> Result<Audit, String> {
    let path = root.join(MANIFEST_REL);
    let raw = std::fs::read_to_string(&path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    let manifest: Manifest = serde_json::from_str(&raw)
        .map_err(|error| format!("cannot parse {}: {error}", path.display()))?;
    let validation = validate_manifest(&manifest);
    let report = build_report(root, &manifest, validation);
    Ok(Audit { manifest, report })
}

pub fn render_json(report: &CoverageReport) -> String {
    serde_json::to_string_pretty(report).expect("coverage report is serializable") + "\n"
}

fn yes_no(value: bool) -> &'static str {
    if value {
        "yes"
    } else {
        "no"
    }
}

pub fn render_markdown(report: &CoverageReport) -> String {
    let mut out = String::new();
    let totals = &report.totals;

    writeln!(out, "# Design Atlas Coverage").unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "Generated by `{}` from `{}`. Regenerate with `scripts/design_coverage.ps1`; do not hand-edit.",
        report.generated_by, report.manifest.path
    )
    .unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "This is a source-level coverage audit, not a pixel-by-pixel art review. \
         The manifest is a design inventory: `exists` means a packed generator is present, \
         `procedural` means a runtime generator draws it, and `missing` means the slot is reserved \
         but no dedicated art exists."
    )
    .unwrap();
    writeln!(out).unwrap();

    writeln!(out, "## Verdict").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "| Check | Result |").unwrap();
    writeln!(out, "|---|---:|").unwrap();
    writeln!(out, "| Manifest entries | {} |", totals.entries).unwrap();
    writeln!(
        out,
        "| Design slots (non-alias frames) | {} |",
        totals.slots
    )
    .unwrap();
    writeln!(
        out,
        "| Packed art (`exists`) | {} entries / {} slots |",
        totals.exists_entries, totals.exists_slots
    )
    .unwrap();
    writeln!(
        out,
        "| Procedural runtime art (`procedural`) | {} entries / {} slots |",
        totals.procedural_entries, totals.procedural_slots
    )
    .unwrap();
    writeln!(
        out,
        "| No dedicated art (`missing`) | {} entries / {} slots |",
        totals.missing_entries, totals.missing_slots
    )
    .unwrap();
    writeln!(
        out,
        "| Implemented design coverage | {:.2}% (minimum {:.2}%): {} |",
        report.threshold.implemented_percent,
        report.threshold.minimum_percent,
        if report.threshold.passed {
            "PASS"
        } else {
            "FAIL"
        }
    )
    .unwrap();
    writeln!(
        out,
        "| Manifest validation | {} |",
        if report.validation.ok() {
            format!("PASS ({} errors)", report.validation.errors.len())
        } else {
            format!("FAIL ({} errors)", report.validation.errors.len())
        }
    )
    .unwrap();
    writeln!(
        out,
        "| Unique ids | {} of {} ({} duplicates) |",
        totals
            .entries
            .saturating_sub(report.validation.duplicate_id_count),
        totals.entries,
        report.validation.duplicate_id_count
    )
    .unwrap();
    writeln!(
        out,
        "| Unknown categories / sources | {} / {} |",
        report.validation.unknown_category_count, report.validation.unknown_source_count
    )
    .unwrap();
    writeln!(
        out,
        "| Out-of-range / overlapping slots | {} / {} |",
        report.validation.out_of_range_count, report.validation.overlap_count
    )
    .unwrap();
    writeln!(
        out,
        "| Deterministic category ordering | {} |",
        yes_no(report.validation.ordering_ok)
    )
    .unwrap();
    writeln!(
        out,
        "| Runtime packed frames | {} (manifest inventories {} on those sheets, +{}) |",
        totals.runtime_packed_frames, totals.manifest_packed_cells, totals.packed_delta
    )
    .unwrap();
    let aligned = totals.humanoid_grid_ok
        && totals.wildlife_grid_ok
        && totals.stale_humanoid_entries == 0
        && totals.stale_wildlife_entries == 0;
    writeln!(
        out,
        "| Packed atlas alignment | {} |",
        if aligned {
            "PASS: 0 stale humanoid and 0 stale wildlife entries; grids match runtime".to_string()
        } else {
            format!(
                "DRIFT: {} stale humanoid / {} stale wildlife entries; grids {} / {}",
                totals.stale_humanoid_entries,
                totals.stale_wildlife_entries,
                if totals.humanoid_grid_ok {
                    "match"
                } else {
                    "differ"
                },
                if totals.wildlife_grid_ok {
                    "match"
                } else {
                    "differ"
                }
            )
        }
    )
    .unwrap();
    writeln!(out).unwrap();

    writeln!(out, "## Coverage by category").unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "| Category | Entries | Slots | Packed | Procedural | Missing | Coverage | Generator(s) | Sheet(s) |"
    )
    .unwrap();
    writeln!(out, "|---|---:|---:|---:|---:|---:|---:|---|---|").unwrap();
    for category in &report.categories {
        writeln!(
            out,
            "| `{}` | {} | {} | {} | {} | {} | {:.2}% | {} | {} |",
            category.category,
            category.entries,
            category.slots,
            category.exists_entries,
            category.procedural_entries,
            category.missing_entries,
            category.coverage_percent,
            category.generators.join(", "),
            category
                .sheets
                .iter()
                .map(|sheet| format!("`{sheet}`"))
                .collect::<Vec<_>>()
                .join(", ")
        )
        .unwrap();
    }
    writeln!(
        out,
        "| **Total** | **{}** | **{}** | **{}** | **{}** | **{}** | **{:.2}%** | | |",
        totals.entries,
        totals.slots,
        totals.exists_entries,
        totals.procedural_entries,
        totals.missing_entries,
        report.threshold.implemented_percent
    )
    .unwrap();
    writeln!(out).unwrap();

    writeln!(out, "## What exists today").unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "The packed renderer is real, not a placeholder: `SpriteAtlas::build` packs nine sheets. \
         The current frame inventory is:"
    )
    .unwrap();
    writeln!(out).unwrap();
    writeln!(out, "| Runtime sheet | Grid | Used / Capacity |").unwrap();
    writeln!(out, "|---|---:|---:|").unwrap();
    for sheet in &report.sheets {
        if let Some(runtime) = &sheet.runtime {
            writeln!(
                out,
                "| `{}` | {}x{} | {} / {} |",
                runtime.name, runtime.cols, runtime.rows, runtime.used, runtime.capacity
            )
            .unwrap();
        }
    }
    writeln!(out).unwrap();
    writeln!(
        out,
        "In addition, these are drawn at runtime as individual textures, primitives, shaders or glyphs:"
    )
    .unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "- 14 wildlife species x 4 gait frames (plus legacy 2-frame inspector portraits)."
    )
    .unwrap();
    writeln!(
        out,
        "- 8 planets, the Mars terraforming overlay and 2 rockets."
    )
    .unwrap();
    writeln!(
        out,
        "- 65 UI atlas icons (16x16 individual textures) and 18 space-program icons \
         (20x20 cells packed into a 6x3 atlas)."
    )
    .unwrap();
    writeln!(
        out,
        "- 8 reaction-emote textures, 2 caravan frames and 8 hauler frames (4 transport modes)."
    )
    .unwrap();
    writeln!(
        out,
        "- 6 road surfaces x 16 four-bit autotile masks (geometry generated, not packed)."
    )
    .unwrap();
    writeln!(
        out,
        "- 4 crossing kinds x 3 spans x 2 axes of bridge geometry."
    )
    .unwrap();
    writeln!(
        out,
        "- 29 terrain tiles / walls through `draw_terrain_25d`."
    )
    .unwrap();
    writeln!(
        out,
        "- 22 weather, disaster and selection effects through geometry."
    )
    .unwrap();
    writeln!(
        out,
        "- 32 offworld terraform surfaces through `redraw_overlay`."
    )
    .unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "`assets/ai/imported.json` records {} sample override(s) ({} PNG file(s) on disk); these are importer \
         fixtures/overrides, not production art, and they do not change the manifest.",
        report.external_imports.report_total, report.external_imports.png_files
    )
    .unwrap();
    if report.external_imports.bulk_pack_present {
        writeln!(out).unwrap();
        writeln!(
            out,
            "A real bulk pipeline now exists: `src/bin/export_ai_assets.rs` renders every manifest id as a \
             category-specific PNG and `tools/import_assets.py` validates and ingests the whole pack. The \
             generated pack is not committed because it is about 30 MiB; `assets/ai/bulk/checksums.json` pins \
             {} entries, {} PNG bytes and {} accepted warning(s) (0 rejected). Build or verify it with \
             `scripts/build_bulk_assets.ps1` (or `python tools/build_bulk_assets.py --check`). The default \
             game build still prefers its procedural/packed art until the optional loader is pointed at a \
             built pack.",
            report.external_imports.bulk_pack_entries,
            report.external_imports.bulk_pack_bytes,
            report.external_imports.bulk_pack_warn
        )
        .unwrap();
    }
    if !report.external_imports.asset_ids.is_empty() {
        writeln!(out).unwrap();
        writeln!(
            out,
            "Imported override ids: {}.",
            report
                .external_imports
                .asset_ids
                .iter()
                .map(|id| format!("`{id}`"))
                .collect::<Vec<_>>()
                .join(", ")
        )
        .unwrap();
    }
    writeln!(out).unwrap();

    writeln!(out, "## Real gaps: designs with no dedicated art").unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "{} manifest entries ({} slots) are reserved but not implemented. {} have a runtime stand-in; \
         {} have no stand-in at all. A stand-in is not the missing slot: it is an existing texture or \
         primitive the game uses instead.",
        totals.missing_entries,
        totals.missing_slots,
        totals.missing_with_stand_in,
        totals.missing_without_stand_in
    )
    .unwrap();
    writeln!(out).unwrap();
    for category in &report.categories {
        if category.missing_entries == 0 {
            continue;
        }
        writeln!(
            out,
            "### `{}` - {} entries / {} slots",
            category.category, category.missing_entries, category.missing_slots
        )
        .unwrap();
        writeln!(out).unwrap();
        for gap in report
            .gaps
            .iter()
            .filter(|gap| gap.category == category.category)
        {
            write!(
                out,
                "- `{}` - `{}[{}]`, {} - {}",
                gap.id, gap.sheet, gap.atlas_index, gap.source, gap.reason
            )
            .unwrap();
            match &gap.stand_in {
                Some(stand_in) => writeln!(out, " Stand-in: `{stand_in}`.").unwrap(),
                None => writeln!(out, " Stand-in: none.").unwrap(),
            }
        }
        writeln!(out).unwrap();
    }

    writeln!(out, "## Packed atlas alignment").unwrap();
    writeln!(out).unwrap();
    let aligned = totals.humanoid_grid_ok
        && totals.wildlife_grid_ok
        && totals.stale_humanoid_entries == 0
        && totals.stale_wildlife_entries == 0;
    if aligned {
        writeln!(
            out,
            "The manifest's `atlas_index` values are checked against the packed sheets the renderer \
             builds from `src/ui/pixel_sprites.rs`. Every non-alias humanoid, tool, hat and wildlife \
             cell now addresses a real runtime frame:"
        )
        .unwrap();
    } else {
        writeln!(
            out,
            "Schema validation passes for the manifest as written, but the manifest's packed \
             `atlas_index` values do not fully match the current renderer layout:"
        )
        .unwrap();
    }
    writeln!(out).unwrap();
    for finding in &report.findings {
        writeln!(out, "### `{}` ({})", finding.id, finding.severity).unwrap();
        writeln!(out).unwrap();
        writeln!(out, "{}", finding.summary).unwrap();
        writeln!(out).unwrap();
        writeln!(out, "{}", finding.details).unwrap();
        writeln!(out).unwrap();
    }
    let aligned_rows: Vec<&SheetCoverage> = ["humanoid_parts", "humanoid_views", "wildlife"]
        .iter()
        .filter_map(|name| report.sheets.iter().find(|sheet| sheet.name == *name))
        .collect();
    if aligned_rows.len() == 3 {
        writeln!(
            out,
            "| Sheet | Manifest grid | Manifest used | Runtime grid | Runtime used |"
        )
        .unwrap();
        writeln!(out, "|---|---:|---:|---:|---:|").unwrap();
        for sheet in aligned_rows {
            let runtime = sheet.runtime.as_ref();
            writeln!(
                out,
                "| `{}` | {}x{} ({} capacity) | {} | {}x{} ({} capacity) | {} |",
                sheet.name,
                sheet.cols,
                sheet.rows,
                sheet.capacity,
                sheet.used,
                runtime.map(|r| r.cols).unwrap_or(0),
                runtime.map(|r| r.rows).unwrap_or(0),
                runtime.map(|r| r.capacity).unwrap_or(0),
                runtime.map(|r| r.used).unwrap_or(0)
            )
            .unwrap();
        }
        writeln!(out).unwrap();
    }
    if totals.humanoid_grid_ok && totals.wildlife_grid_ok {
        writeln!(
            out,
            "The `humanoid_parts`, `humanoid_views` and `wildlife` grids match the Rust constants \
             exactly, as do `building_variants` (32x36), `construction_stages` (48x46), `remnants` \
             (32x67), `fire` (8x6) and `ground_details` (16x4)."
        )
        .unwrap();
    } else {
        writeln!(
            out,
            "The rows above show the remaining grid drift. `building_variants` (32x36), \
             `construction_stages` (48x46), `remnants` (32x67), `fire` (8x6) and \
             `ground_details` (16x4) match the Rust constants exactly."
        )
        .unwrap();
    }
    writeln!(out).unwrap();

    writeln!(out, "## Threshold and reproduction").unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "The enforced threshold is **{:.2}% implemented design slots**. The current value is \
         **{:.2}%** ({} of {} slots). The test fails if coverage drops below the threshold, if a \
         manifest id/category/sheet/range is invalid, if summary totals drift, or if the committed \
         report is stale.",
        report.threshold.minimum_percent,
        report.threshold.implemented_percent,
        totals.implemented_slots,
        totals.slots
    )
    .unwrap();
    writeln!(out).unwrap();
    writeln!(out, "```powershell").unwrap();
    writeln!(
        out,
        "powershell -ExecutionPolicy Bypass -File scripts\\design_coverage.ps1"
    )
    .unwrap();
    writeln!(out, "```").unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "The audit checks: unique ids; known categories and sources; known sheets and cells; \
         in-range `atlas_index + frames`; no overlapping non-alias cells; alias targets; sheet \
         `used`/`free`; category/status/sheet summary totals; deterministic category-block ordering; \
         and the real Rust axis products (192 outfits, 1,068 building cells, 2,160 construction \
         frames, 2,125 ruin/remnant cells, 48 fire frames, 23 ground details, 14 species, etc.)."
    )
    .unwrap();
    writeln!(out).unwrap();
    writeln!(out, "## Known limitations").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "- The audit proves a generator and slot budget exist; it does not judge whether a sprite reads well at 8-14 px.").unwrap();
    writeln!(
        out,
        "- `exists` is a packed-sheet claim. Non-alias `atlas_index` values are verified against \
         the packed runtime grids; the {} `missing` entries remain reserved design slots.",
        totals.missing_entries
    )
    .unwrap();
    writeln!(
        out,
        "- The {} missing entries are honest reservations. The report does not invent art or \
         count the 3 sample importer PNGs or the on-demand bulk pack as packed-atlas completion.",
        totals.missing_entries
    )
    .unwrap();
    writeln!(
        out,
        "- No bulk PNG pack is committed to git; the procedural atlases remain the only default \
         shipped sprite source. `scripts/build_bulk_assets.ps1` renders and imports all 5,947 \
         external PNGs on demand, and `assets/ai/bulk/checksums.json` pins the result."
    )
    .unwrap();
    writeln!(out).unwrap();

    out
}

pub fn write_report(root: &Path, report: &CoverageReport) -> Result<(), String> {
    let md_path = root.join(REPORT_MD_REL);
    let json_path = root.join(REPORT_JSON_REL);
    if let Some(parent) = md_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("cannot create {}: {error}", parent.display()))?;
    }
    if let Some(parent) = json_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("cannot create {}: {error}", parent.display()))?;
    }
    std::fs::write(&md_path, render_markdown(report))
        .map_err(|error| format!("cannot write {}: {error}", md_path.display()))?;
    std::fs::write(&json_path, render_json(report))
        .map_err(|error| format!("cannot write {}: {error}", json_path.display()))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::civilization::BuildingKind;
    use crate::sim::fauna::Species;
    use crate::sim::planet::RoadSurface;
    use crate::ui::icon_atlas::{ICON_IDS, ICON_PX};
    use crate::ui::pixel_sprites::{
        building_atlas_index, BuildingMaterial, BuildingStage, RemnantSprite, RuinCause,
        ALL_CULTURES, CHAR_OVERLAY_BASE, CONSTRUCTION_CULTURES, CONSTRUCTION_FAMILIES,
        CONSTRUCTION_KINDS, CONSTRUCTION_WEALTHS, CROWN_FIRE_BASE, EMBER_BASE, EMBER_BED_BASE,
        FLAME_LARGE_BASE, FLAME_SMALL_BASE, GROUND_FIRE_BASE, HUMAN_AGE_FRAMES,
        HUMAN_GARMENT_FRAMES, HUMAN_HAIR_FRAMES, HUMAN_HAT_FRAMES, HUMAN_HEAD_FRAMES,
        HUMAN_TOOL_FRAMES, REMNANT_BASE, RUIN_CAUSES, RUIN_CULTURE_TONES, RUIN_DECAY_LEVELS,
        SMOKE_BASE,
    };
    use crate::ui::space_icons::{SpaceIcon, ICON_SIZE as SPACE_ICON_SIZE};
    use std::sync::OnceLock;

    fn root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
    }

    fn audit() -> &'static Audit {
        static AUDIT: OnceLock<Audit> = OnceLock::new();
        AUDIT.get_or_init(|| {
            audit_repository(root()).unwrap_or_else(|error| {
                panic!("design coverage audit could not load the manifest: {error}")
            })
        })
    }

    fn counts(manifest: &Manifest, status: &str) -> Counts {
        *manifest.summary.statuses.get(status).unwrap()
    }

    #[test]
    fn design_coverage_manifest_loads_and_validates() {
        let audit = audit();
        assert!(
            audit.report.validation.errors.is_empty(),
            "manifest validation failed:\n{}",
            audit.report.validation.errors.join("\n")
        );
        assert_eq!(audit.manifest.schema_version, 1);
        assert!(audit.manifest.entries.len() >= 5000);
        assert!(audit.report.validation.ordering_ok);
        assert_eq!(audit.report.validation.summary_mismatch_count, 0);
    }

    #[test]
    fn design_coverage_ids_are_unique_and_categories_known() {
        let audit = audit();
        assert_eq!(audit.report.validation.duplicate_id_count, 0);
        assert!(audit.report.validation.duplicate_ids.is_empty());
        assert_eq!(audit.report.validation.unknown_category_count, 0);
        assert!(audit.report.validation.unknown_categories.is_empty());
        assert_eq!(audit.report.validation.unknown_source_count, 0);
        assert!(audit.report.validation.unknown_sources.is_empty());

        let mut seen = BTreeSet::new();
        for entry in &audit.manifest.entries {
            assert!(
                seen.insert(entry.id.as_str()),
                "duplicate id in manifest: {}",
                entry.id
            );
            assert!(
                category_spec(&entry.category).is_some(),
                "unknown category {} on {}",
                entry.category,
                entry.id
            );
        }
    }

    fn parse_building_kind(name: &str) -> Option<BuildingKind> {
        match name {
            "hearth" => Some(BuildingKind::Hearth),
            "hut" => Some(BuildingKind::Hut),
            "house" => Some(BuildingKind::House),
            "estate" => Some(BuildingKind::Estate),
            "farm_plot" => Some(BuildingKind::FarmPlot),
            "barn" => Some(BuildingKind::Barn),
            "clinic" => Some(BuildingKind::Clinic),
            "academy" => Some(BuildingKind::Academy),
            "workshop" => Some(BuildingKind::Workshop),
            "lab" => Some(BuildingKind::Lab),
            "market" => Some(BuildingKind::Market),
            "launchpad" => Some(BuildingKind::Launchpad),
            _ => None,
        }
    }

    fn parse_material(name: &str) -> Option<BuildingMaterial> {
        match name {
            "hide" => Some(BuildingMaterial::Hide),
            "wattle" => Some(BuildingMaterial::Wattle),
            "thatch" => Some(BuildingMaterial::Thatch),
            "timber" => Some(BuildingMaterial::Timber),
            "stone" => Some(BuildingMaterial::Stone),
            "brick" => Some(BuildingMaterial::Brick),
            "concrete" => Some(BuildingMaterial::Concrete),
            "steel_glass" => Some(BuildingMaterial::SteelGlass),
            _ => None,
        }
    }

    /// Mirrors `pixel_sprites::building_kind_index`. Ruins and finished
    /// buildings share the 11-kind frame layout; Barn shares FarmPlot.
    fn building_kind_index(kind: BuildingKind) -> usize {
        match kind {
            BuildingKind::Hearth => 0,
            BuildingKind::Hut => 1,
            BuildingKind::House => 2,
            BuildingKind::Estate => 3,
            BuildingKind::FarmPlot | BuildingKind::Barn => 4,
            BuildingKind::Clinic => 5,
            BuildingKind::Academy => 6,
            BuildingKind::Workshop => 7,
            BuildingKind::Lab => 8,
            BuildingKind::Launchpad => 9,
            BuildingKind::Market => 10,
        }
    }

    fn construction_kind_index(name: &str) -> Option<usize> {
        const KINDS: [&str; 12] = [
            "hearth",
            "hut",
            "house",
            "estate",
            "farm_plot",
            "barn",
            "clinic",
            "academy",
            "workshop",
            "lab",
            "market",
            "launchpad",
        ];
        KINDS.iter().position(|kind| *kind == name)
    }

    fn family_index(name: &str) -> Option<usize> {
        match name {
            "wood" => Some(0),
            "masonry" => Some(1),
            "steel" => Some(2),
            _ => None,
        }
    }

    fn stage_index(name: &str) -> Option<usize> {
        match name {
            "plot" => Some(0),
            "foundation" => Some(1),
            "frame" => Some(2),
            "walls" => Some(3),
            "roof" => Some(4),
            _ => None,
        }
    }

    fn ruin_cause(name: &str) -> Option<RuinCause> {
        match name {
            "abandoned" => Some(RuinCause::Abandoned),
            "fire" => Some(RuinCause::Fire),
            "war" => Some(RuinCause::War),
            "plague" => Some(RuinCause::Plague),
            _ => None,
        }
    }

    fn fire_base(name: &str) -> Option<usize> {
        match name {
            "small_flame" => Some(FLAME_SMALL_BASE),
            "large_flame" => Some(FLAME_LARGE_BASE),
            "crown_fire" => Some(CROWN_FIRE_BASE),
            "ground_fire" => Some(GROUND_FIRE_BASE),
            "embers" => Some(EMBER_BASE),
            "smoke" => Some(SMOKE_BASE),
            "ember_bed" => Some(EMBER_BED_BASE),
            "char_overlay" => Some(CHAR_OVERLAY_BASE),
            _ => None,
        }
    }

    fn remnant_index(name: &str) -> Option<usize> {
        const REMNANTS: [&str; 13] = [
            "grave_single",
            "grave_row",
            "mass_grave",
            "grave_marker_wood",
            "grave_marker_stone",
            "corpse_shrouded",
            "bones",
            "bundle_pack",
            "sack_pile",
            "tipped_cart",
            "dropped_tools",
            "plague_totem",
            "plague_banner",
        ];
        REMNANTS.iter().position(|kind| *kind == name)
    }

    #[test]
    fn design_coverage_building_entries_map_to_real_atlas_indices() {
        let audit = audit();
        let mut checked = 0usize;
        for entry in audit.manifest.entries.iter().filter(|entry| {
            entry.category == "building" && !entry.id.starts_with("building/overlay/")
        }) {
            let parts: Vec<&str> = entry.id.split('/').collect();
            assert_eq!(parts.len(), 5, "unexpected building id {}", entry.id);
            let kind = parse_building_kind(parts[1])
                .unwrap_or_else(|| panic!("unknown building kind in {}", entry.id));
            let material = parse_material(parts[2])
                .unwrap_or_else(|| panic!("unknown building material in {}", entry.id));
            let culture = parse_culture(parts[3])
                .unwrap_or_else(|| panic!("unknown culture in {}", entry.id));
            let wealth = parse_wealth(parts[4])
                .unwrap_or_else(|| panic!("unknown wealth tier in {}", entry.id));
            assert_eq!(
                entry.atlas_index,
                building_atlas_index(kind, material, culture, wealth),
                "{} does not map to the real building atlas cell",
                entry.id
            );
            checked += 1;
        }
        assert_eq!(checked, 1056);
    }

    #[test]
    fn design_coverage_construction_ruin_fire_and_detail_entries_map_to_real_layouts() {
        let audit = audit();
        let mut construction_checked = 0usize;
        let mut ruin_checked = 0usize;
        let mut remnant_checked = 0usize;
        let mut fire_checked = 0usize;
        let mut detail_checked = 0usize;

        for entry in &audit.manifest.entries {
            match entry.category.as_str() {
                "construction" => {
                    let parts: Vec<&str> = entry.id.split('/').collect();
                    assert_eq!(parts.len(), 6, "unexpected construction id {}", entry.id);
                    let kind = construction_kind_index(parts[1])
                        .unwrap_or_else(|| panic!("unknown construction kind in {}", entry.id));
                    let family = family_index(parts[2])
                        .unwrap_or_else(|| panic!("unknown construction family in {}", entry.id));
                    let culture = parse_culture(parts[3])
                        .map(|culture| culture as usize)
                        .unwrap_or_else(|| panic!("unknown culture in {}", entry.id));
                    let wealth = parse_wealth(parts[4])
                        .map(|wealth| wealth.index())
                        .unwrap_or_else(|| panic!("unknown wealth tier in {}", entry.id));
                    let stage = stage_index(parts[5])
                        .unwrap_or_else(|| panic!("unknown construction stage in {}", entry.id));
                    let expected =
                        ((((stage * CONSTRUCTION_KINDS + kind) * CONSTRUCTION_FAMILIES + family)
                            * CONSTRUCTION_CULTURES
                            + culture)
                            * CONSTRUCTION_WEALTHS)
                            + wealth;
                    assert_eq!(
                        entry.atlas_index, expected,
                        "{} does not map to the real construction cell",
                        entry.id
                    );
                    construction_checked += 1;
                }
                "ruin" if entry.id.starts_with("ruin/remnant/") => {
                    let name = entry.id.trim_start_matches("ruin/remnant/");
                    let index = remnant_index(name)
                        .unwrap_or_else(|| panic!("unknown remnant in {}", entry.id));
                    assert_eq!(entry.atlas_index, REMNANT_BASE + index);
                    remnant_checked += 1;
                }
                "ruin" => {
                    let parts: Vec<&str> = entry.id.split('/').collect();
                    assert_eq!(parts.len(), 6, "unexpected ruin id {}", entry.id);
                    let kind = parse_building_kind(parts[1])
                        .unwrap_or_else(|| panic!("unknown ruin kind in {}", entry.id));
                    let material = parse_material(parts[2])
                        .unwrap_or_else(|| panic!("unknown ruin material in {}", entry.id));
                    let tone = match parts[3] {
                        "tone_warm" => 0usize,
                        "tone_cool" => 1usize,
                        _ => panic!("unknown ruin tone in {}", entry.id),
                    };
                    let cause = ruin_cause(parts[4])
                        .unwrap_or_else(|| panic!("unknown ruin cause in {}", entry.id));
                    let decay = parts[5]
                        .trim_start_matches("decay_")
                        .parse::<usize>()
                        .unwrap_or_else(|_| panic!("unknown ruin decay in {}", entry.id));
                    let expected = ((((building_kind_index(kind) * BuildingMaterial::ALL.len()
                        + material.index())
                        * RUIN_CULTURE_TONES
                        + tone)
                        * RUIN_CAUSES
                        + cause.index())
                        * RUIN_DECAY_LEVELS)
                        + decay;
                    assert_eq!(
                        entry.atlas_index, expected,
                        "{} does not map to the real ruin cell",
                        entry.id
                    );
                    ruin_checked += 1;
                }
                "fire" => {
                    let parts: Vec<&str> = entry.id.split('/').collect();
                    assert_eq!(parts.len(), 3, "unexpected fire id {}", entry.id);
                    let base = fire_base(parts[1])
                        .unwrap_or_else(|| panic!("unknown fire layer in {}", entry.id));
                    let frame = parts[2]
                        .parse::<usize>()
                        .unwrap_or_else(|_| panic!("unknown fire frame in {}", entry.id));
                    assert_eq!(entry.atlas_index, base + frame);
                    fire_checked += 1;
                }
                "terrain" if entry.sheet == "ground_details" => {
                    assert_eq!(
                        entry.atlas_index, detail_checked,
                        "{} does not follow GroundDetail::ALL order",
                        entry.id
                    );
                    detail_checked += 1;
                }
                _ => {}
            }
        }

        assert_eq!(construction_checked, 2160);
        assert_eq!(ruin_checked, 2112);
        assert_eq!(remnant_checked, 13);
        assert_eq!(fire_checked, 48);
        assert_eq!(detail_checked, 23);
    }

    #[test]
    fn design_coverage_inventory_totals_match() {
        let audit = audit();
        let report = &audit.report;
        let manifest = &audit.manifest;

        assert_eq!(report.totals.entries, manifest.entries.len());
        assert_eq!(report.totals.slots, manifest.summary.slot_count);
        assert_eq!(report.totals.entries, 5947);
        assert_eq!(report.totals.slots, 9971);
        assert_eq!(report.totals.alias_entries, 13);
        assert_eq!(report.totals.categories, 14);
        assert_eq!(report.totals.sheets, 21);

        assert_eq!(
            counts(manifest, "exists"),
            Counts {
                entries: 5705,
                slots: 9557
            }
        );
        assert_eq!(
            counts(manifest, "procedural"),
            Counts {
                entries: 239,
                slots: 411
            }
        );
        assert_eq!(
            counts(manifest, "missing"),
            Counts {
                entries: 3,
                slots: 3
            }
        );

        // Real Rust axis products the manifest claims to enumerate.
        assert_eq!(BUILDING_VARIANT_FRAMES + BUILDING_OVERLAY_FRAMES, 1068);
        assert_eq!(CONSTRUCTION_STAGE_FRAMES, 2160);
        assert_eq!(RUIN_FRAMES + REMNANT_FRAMES, 2125);
        assert_eq!(FIRE_SHEET_FRAMES, 48);
        assert_eq!(GroundDetail::ALL.len(), 23);
        assert_eq!(Species::ALL.len(), 14);
        assert_eq!(WILDLIFE_SHEET_FRAMES, 56);
        assert_eq!(LIVESTOCK_FRAMES, 40);
        assert_eq!(LIVESTOCK_COLS * LIVESTOCK_ROWS, LIVESTOCK_FRAMES);
        assert_eq!(RoadSurface::ALL.len(), 6);
        assert_eq!(BuildingMaterial::ALL.len(), 8);
        assert_eq!(ALL_CULTURES.len(), 4);
        assert_eq!(WealthTier::ALL.len(), 3);
        assert_eq!(BuildingStage::ART_STAGES, 5);
        assert_eq!(RuinCause::ALL.len(), 4);
        assert_eq!(RemnantSprite::ALL.len(), 13);

        // Current humanoid block. The manifest now mirrors these constants.
        assert_eq!(HUMAN_BODY_FRAMES, 768);
        assert_eq!(HUMAN_HEAD_FRAMES, 20);
        assert_eq!(HUMAN_HAIR_FRAMES, 12);
        assert_eq!(HUMAN_TOOL_FRAMES, 128);
        assert_eq!(HUMAN_HAT_FRAMES, 12);
        assert_eq!(HUMAN_SHEET_FRAMES, 963);
        assert_eq!(HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS, 1024);

        assert_eq!(HUMAN_VIEW_USED_FRAMES, 3250);
        assert_eq!(report.totals.manifest_packed_cells, 9733);
        assert_eq!(report.totals.runtime_packed_frames, 9733);
        assert_eq!(report.totals.packed_delta, 0);
        assert_eq!(report.totals.stale_humanoid_entries, 0);
        assert_eq!(report.totals.stale_humanoid_start_indices, 0);
        assert_eq!(report.totals.stale_wildlife_entries, 0);
        assert_eq!(report.totals.stale_wildlife_start_indices, 0);
        assert!(report.totals.humanoid_grid_ok);
        assert!(report.totals.wildlife_grid_ok);
    }

    #[test]
    fn design_coverage_manifest_cells_are_in_range_and_do_not_overlap() {
        let audit = audit();
        assert_eq!(audit.report.validation.out_of_range_count, 0);
        assert_eq!(audit.report.validation.overlap_count, 0);
        assert!(audit.report.validation.errors.is_empty());

        let mut occupied: BTreeMap<(&str, usize), &str> = BTreeMap::new();
        for entry in &audit.manifest.entries {
            let sheet = audit
                .manifest
                .sheets
                .iter()
                .find(|sheet| sheet.name == entry.sheet)
                .unwrap_or_else(|| panic!("{} references unknown sheet {}", entry.id, entry.sheet));
            let end = entry
                .atlas_index
                .checked_add(entry.frames)
                .unwrap_or_else(|| panic!("{} has an overflowing atlas range", entry.id));
            assert!(
                end <= sheet.capacity,
                "{}: cells {}..{} exceed {} capacity {}",
                entry.id,
                entry.atlas_index,
                end,
                sheet.name,
                sheet.capacity
            );
            if entry.alias_of.is_some() {
                continue;
            }
            for cell in entry.atlas_index..end {
                if let Some(owner) = occupied.insert((entry.sheet.as_str(), cell), &entry.id) {
                    panic!(
                        "{} and {} both own {}[{}]",
                        owner, entry.id, entry.sheet, cell
                    );
                }
            }
        }
    }

    #[test]
    fn design_coverage_humanoid_indices_match_runtime_blocks() {
        let audit = audit();
        let sheet = manifest_sheet(&audit.manifest, "humanoid_parts").expect("humanoid sheet");
        assert_eq!(sheet.cols, HUMAN_SHEET_COLS);
        assert_eq!(sheet.rows, HUMAN_SHEET_ROWS);
        assert_eq!(sheet.capacity, HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS);
        assert_eq!(sheet.used, HUMAN_SHEET_FRAMES);
        assert_eq!(sheet.free, sheet.capacity - sheet.used);

        let by_id: BTreeMap<&str, &Entry> = audit
            .manifest
            .entries
            .iter()
            .map(|entry| (entry.id.as_str(), entry))
            .collect();
        let mut checked = 0usize;
        for entry in audit
            .manifest
            .entries
            .iter()
            .filter(|entry| entry.sheet == "humanoid_parts")
        {
            let expected = humanoid_expected_start(entry, &by_id)
                .unwrap_or_else(|| panic!("{} has no runtime cell mapping", entry.id));
            assert_eq!(
                entry.atlas_index, expected,
                "{} does not address its runtime humanoid cell",
                entry.id
            );
            let (base, len) = if entry.id.starts_with("character/outfit/") {
                (0, HUMAN_BODY_FRAMES)
            } else if entry.id.starts_with("character/head/") {
                (HUMAN_HEAD_BASE, HUMAN_HEAD_FRAMES)
            } else if entry.id.starts_with("character/hair/") {
                (HUMAN_HAIR_BASE, HUMAN_HAIR_FRAMES)
            } else if entry.id.starts_with("tool/") {
                (HUMAN_TOOL_BASE, HUMAN_TOOL_FRAMES)
            } else if entry.id.starts_with("hat/") {
                (HUMAN_HAT_BASE, HUMAN_HAT_FRAMES)
            } else if entry.id.starts_with("character/overlay/age/") {
                (HUMAN_AGE_BASE, HUMAN_AGE_FRAMES)
            } else if entry.id.starts_with("character/overlay/garment/") {
                (HUMAN_GARMENT_BASE, HUMAN_GARMENT_FRAMES)
            } else if entry.id.starts_with("character/overlay/disaster/") {
                (HUMAN_DISASTER_BASE, HUMAN_DISASTER_FRAMES)
            } else {
                panic!("{} has an unknown humanoid block", entry.id)
            };
            assert!(
                entry.atlas_index >= base && entry.atlas_index + entry.frames <= base + len,
                "{} spans {}..{} outside block {}..{}",
                entry.id,
                entry.atlas_index,
                entry.atlas_index + entry.frames,
                base,
                base + len
            );
            assert_eq!(
                entry.frames,
                if entry.id.starts_with("character/outfit/") || entry.id.starts_with("tool/") {
                    HUMAN_WALK_FRAMES
                } else {
                    1
                }
            );
            checked += 1;
        }
        assert_eq!(checked, 272);
        assert_eq!(audit.report.totals.stale_humanoid_entries, 0);
        assert_eq!(audit.report.totals.stale_humanoid_start_indices, 0);
    }

    #[test]
    fn design_coverage_wildlife_indices_match_runtime_gait_sheet() {
        let audit = audit();
        let sheet = manifest_sheet(&audit.manifest, "wildlife").expect("wildlife sheet");
        assert_eq!(sheet.cols, WILDLIFE_SHEET_COLS);
        assert_eq!(sheet.rows, WILDLIFE_SHEET_ROWS);
        assert_eq!(sheet.capacity, WILDLIFE_SHEET_COLS * WILDLIFE_SHEET_ROWS);
        assert_eq!(sheet.used, WILDLIFE_SHEET_FRAMES);
        assert_eq!(sheet.texture, "packed_wildlife_gait");
        assert_eq!(WILDLIFE_SHEET_COLS, Species::ALL.len());
        assert_eq!(WILDLIFE_SHEET_ROWS, WILDLIFE_WALK_FRAMES);

        let species: Vec<String> = Species::ALL
            .iter()
            .map(|species| species.short_name().to_ascii_lowercase())
            .collect();
        assert_eq!(
            species,
            WILDLIFE_SPECIES
                .iter()
                .map(|slug| slug.to_string())
                .collect::<Vec<_>>()
        );

        let mut checked = 0usize;
        for (expected, entry) in audit
            .manifest
            .entries
            .iter()
            .filter(|entry| entry.sheet == "wildlife" && entry.alias_of.is_none())
            .enumerate()
        {
            let slug = entry.id.strip_prefix("animal/").unwrap();
            assert_eq!(slug, WILDLIFE_SPECIES[expected]);
            assert_eq!(entry.atlas_index, expected * WILDLIFE_WALK_FRAMES);
            assert_eq!(entry.frames, WILDLIFE_WALK_FRAMES);
            assert!(entry.atlas_index + entry.frames <= WILDLIFE_SHEET_FRAMES);
            checked += 1;
        }
        assert_eq!(checked, Species::ALL.len());
        assert_eq!(audit.report.totals.stale_wildlife_entries, 0);
        assert_eq!(audit.report.totals.stale_wildlife_start_indices, 0);
    }

    #[test]
    fn design_coverage_reports_no_atlas_drift() {
        let audit = audit();
        assert!(
            audit
                .report
                .findings
                .iter()
                .all(|finding| finding.severity != "drift"),
            "unexpected drift findings: {:?}",
            audit
                .report
                .findings
                .iter()
                .filter(|finding| finding.severity == "drift")
                .map(|finding| finding.id)
                .collect::<Vec<_>>()
        );
        assert!(audit.report.totals.humanoid_grid_ok);
        assert!(audit.report.totals.wildlife_grid_ok);
        assert_eq!(audit.report.totals.packed_delta, 0);
        assert!(audit
            .report
            .findings
            .iter()
            .any(|finding| finding.id == "atlas-alignment" && finding.severity == "pass"));
    }

    #[test]
    fn design_coverage_threshold_is_enforced() {
        let audit = audit();
        let report = &audit.report;
        assert_eq!(report.threshold.minimum_percent, 98.0);
        assert_eq!(report.totals.implemented_slots, 9968);
        assert_eq!(report.totals.implemented_entries, 5944);
        assert_eq!(report.threshold.implemented_percent, 99.97);
        assert!(
            report.threshold.passed,
            "coverage fell below the 98.00% floor"
        );
        assert_eq!(report.gaps.len(), 3);
        assert_eq!(report.totals.missing_with_stand_in, 3);
        assert_eq!(report.totals.missing_without_stand_in, 0);

        let gap_ids: BTreeSet<&str> = report.gaps.iter().map(|gap| gap.id.as_str()).collect();
        assert_eq!(gap_ids.len(), 3);
        assert_eq!(
            gap_ids,
            [
                "hat/stone_and_fire/forager",
                "hat/stone_and_fire/builder",
                "hat/stone_and_fire/scholar",
            ]
            .into_iter()
            .collect()
        );
        for entry in audit
            .manifest
            .entries
            .iter()
            .filter(|entry| entry.status == "missing")
        {
            assert!(gap_ids.contains(entry.id.as_str()));
        }
    }

    #[test]
    fn design_coverage_category_generators_are_real() {
        let audit = audit();
        for category in &audit.report.categories {
            let spec = category_spec(&category.category)
                .unwrap_or_else(|| panic!("missing category spec for {}", category.category));
            assert!(!spec.generators.is_empty());
            assert!(
                audit
                    .manifest
                    .entries
                    .iter()
                    .any(|entry| entry.category == category.category),
                "category {} has no manifest entries",
                category.category
            );
        }
        for entry in &audit.manifest.entries {
            let spec = source_spec(&entry.source)
                .unwrap_or_else(|| panic!("unknown source {} on {}", entry.source, entry.id));
            assert_eq!(spec.category, entry.category);
            if entry.status != "missing" {
                assert_ne!(
                    spec.kind,
                    SourceKind::None,
                    "{} claims {} but its source has no generator",
                    entry.id,
                    entry.status
                );
            }
        }
    }

    #[test]
    fn design_coverage_ui_and_space_icons_map_to_real_atlases() {
        let audit = audit();

        let ui_entries: Vec<&Entry> = audit
            .manifest
            .entries
            .iter()
            .filter(|entry| entry.category == "ui")
            .collect();
        assert_eq!(ui_entries.len(), ICON_IDS.len());
        assert_eq!(ui_entries.len(), 65);
        for (expected_index, (entry, icon_id)) in ui_entries.iter().zip(ICON_IDS.iter()).enumerate()
        {
            assert_eq!(
                entry.id, *icon_id,
                "UI manifest order must match icon_atlas::ICON_IDS"
            );
            assert_eq!(entry.status, "procedural", "{}", entry.id);
            assert_eq!(
                entry.source, "src/ui/icon_atlas.rs::render_icon",
                "{}",
                entry.id
            );
            let spec = source_spec(&entry.source).expect("known UI icon source");
            assert_eq!(spec.category, "ui");
            assert_eq!(spec.kind, SourceKind::Runtime);
            assert_eq!(entry.sheet, "ui_icons_planned");
            assert_eq!(entry.atlas_index, expected_index);
            assert_eq!(entry.size, [ICON_PX as u32, ICON_PX as u32]);
            let family = entry.id.split('/').nth(1).expect("UI icon family");
            assert!(
                entry.notes.contains(&format!("family={family}")),
                "{} notes should name its family",
                entry.id
            );
            assert!(
                entry.notes.contains(entry.id.as_str()),
                "{} notes should name the atlas id",
                entry.id
            );
        }

        let space_entries: Vec<&Entry> = audit
            .manifest
            .entries
            .iter()
            .filter(|entry| {
                entry.category == "space"
                    && SpaceIcon::ALL
                        .iter()
                        .any(|icon| icon.id() == entry.id.as_str())
            })
            .collect();
        assert_eq!(space_entries.len(), SpaceIcon::ALL.len());
        assert_eq!(space_entries.len(), 18);
        for icon in SpaceIcon::ALL {
            let entry = space_entries
                .iter()
                .find(|entry| entry.id == icon.id())
                .unwrap_or_else(|| panic!("{} missing from the manifest", icon.id()));
            assert_eq!(entry.status, "procedural", "{}", entry.id);
            assert_eq!(
                entry.source, "src/ui/space_icons.rs::draw_icon",
                "{}",
                entry.id
            );
            let spec = source_spec(&entry.source).expect("known space icon source");
            assert_eq!(spec.category, "space");
            assert_eq!(spec.kind, SourceKind::Runtime);
            assert_eq!(entry.sheet, "offworld_buildings");
            assert_eq!(entry.atlas_index, icon.index());
            assert_eq!(entry.size, [SPACE_ICON_SIZE as u32; 2]);
            assert!(
                entry.notes.contains(icon.id()),
                "{} notes should name the real icon id",
                entry.id
            );
            assert!(
                entry
                    .notes
                    .contains(&format!("offworld_buildings[{}]", icon.index())),
                "{} notes should name its atlas cell",
                entry.id
            );
        }

        assert!(
            !audit
                .manifest
                .entries
                .iter()
                .any(|entry| matches!(entry.category.as_str(), "ui" | "space")
                    && entry.status == "missing"),
            "UI and space icons are all authored now"
        );

        let missing_hats: Vec<&str> = audit
            .manifest
            .entries
            .iter()
            .filter(|entry| entry.category == "hat" && entry.status == "missing")
            .map(|entry| entry.id.as_str())
            .collect();
        assert_eq!(
            missing_hats,
            [
                "hat/stone_and_fire/forager",
                "hat/stone_and_fire/builder",
                "hat/stone_and_fire/scholar",
            ]
        );
    }

    #[test]
    fn design_coverage_report_is_deterministic_and_current() {
        let audit = audit();
        let report = &audit.report;
        let markdown = render_markdown(report);
        let json = render_json(report);
        assert_eq!(markdown, render_markdown(report));
        assert_eq!(json, render_json(report));

        if std::env::var("GENESIS_WRITE_DESIGN_COVERAGE").as_deref() == Ok("1") {
            write_report(root(), report).expect("write design coverage report");
        }

        let markdown_path = root().join(REPORT_MD_REL);
        let json_path = root().join(REPORT_JSON_REL);
        let committed_markdown = std::fs::read_to_string(&markdown_path).unwrap_or_else(|error| {
            panic!(
                "missing {} ({error}); run scripts/design_coverage.ps1",
                markdown_path.display()
            )
        });
        let committed_json = std::fs::read_to_string(&json_path).unwrap_or_else(|error| {
            panic!(
                "missing {} ({error}); run scripts/design_coverage.ps1",
                json_path.display()
            )
        });
        // Git may check out the committed reports with CRLF on Windows while
        // the generator writes LF. Compare content, not platform line endings.
        let normalize = |text: &str| text.replace("\r\n", "\n");
        assert_eq!(
            normalize(&committed_markdown),
            normalize(&markdown),
            "{} is stale; run scripts/design_coverage.ps1",
            markdown_path.display()
        );
        assert_eq!(
            normalize(&committed_json),
            normalize(&json),
            "{} is stale; run scripts/design_coverage.ps1",
            json_path.display()
        );
    }
}
